#!/usr/bin/env python3
"""
Script 2 - Extract full job details for every URL in job_urls.csv.

Reads job_urls.csv (produced by script_1_extract_urls.py), downloads each
job posting with plain `requests` (no browser), and writes one row per job
to jobs_details.csv.

Fields extracted (deterministically, from stable markup):
    - job_id, job_url, job_title        <- h1 span[itemprop="title"]
    - role, experience, location,
      employment_type                    <- <strong>Label:</strong> inside span.jobdescription
    - posted_location                    <- meta[itemprop="streetAddress"]
    - date_posted                        <- meta[itemprop="datePosted"]
    - hiring_org                         <- meta[itemprop="hiringOrganization"]
    - apply_url                          <- a.dialogApplyBtn[href]
    - description                        <- plain text of span.jobdescription

Failsafe / resume
-----------------
- details_checkpoint.json records completed job_ids. On restart those are
  skipped; failures are retried on the next run.
- jobs_details.csv is append-only and de-duplicated by job_id.
- A job is checkpointed only after its row is flushed to disk.

Usage
-----
    python script_2_extract_details.py
    python script_2_extract_details.py --limit 5            # smoke test
    python script_2_extract_details.py --workers 8
    python script_2_extract_details.py --retry-done
"""

from __future__ import annotations

import argparse
import csv
import html as html_mod
import json
import logging
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
INPUT_CSV = HERE / "job_urls.csv"
OUTPUT_CSV = HERE / "jobs_details.csv"
CHECKPOINT = HERE / "details_checkpoint.json"
LOG_FILE = HERE / "extract_details.log"

TIMEOUT = (15, 90)
MAX_RETRIES = 5
DEFAULT_WORKERS = 8

CSV_FIELDS = [
    "job_id",
    "job_url",
    "job_title",
    "role",
    "experience",
    "location",
    "employment_type",
    "requisition_id",
    "education",
    "reporting_to",
    "entity",
    "posted_location",
    "date_posted",
    "hiring_org",
    "apply_url",
    "description",
    "status",
    "scraped_at",
]

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)

# Labels we hunt for inside the job description block.
# Exact-match synonyms, derived from a survey of live postings. Exact matching
# matters: "Location and Way of Working" must NOT be read as a location, and
# "Role Purpose"/"Role Overview" are section headings, not the role field.
FIELD_SYNONYMS: dict[str, set[str]] = {
    "role": {
        "role", "position", "role title", "job title", "designation",
        "job role", "position title",
    },
    "experience": {
        "experience", "years of experience", "total experience",
        "experience required", "relevant experience", "experience level",
    },
    "location": {
        "location", "primary location", "work location", "job location",
        "base location", "office location",
    },
    "employment_type": {
        "employment type", "job type", "type of employment",
        "employment status", "schedule", "work schedule",
    },
    "requisition_id": {
        "job requisition id", "requisition id", "requisition",
        "job requisition number", "req id",
    },
    "education": {"education", "qualification", "educational qualification"},
    "reporting_to": {"reporting to", "reports to", "manager"},
    "entity": {"entity", "company", "business unit"},
}

# Hard ceiling on a label's length so random bolded prose is never a label.
MAX_LABEL_LEN = 45

# --------------------------------------------------------------------------
# Logging (thread-safe via logging module's own locking)
# --------------------------------------------------------------------------
def setup_logging() -> logging.Logger:
    logger = logging.getLogger("extract_details")
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()

    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-7s | %(message)s", "%Y-%m-%d %H:%M:%S"
    )

    fh = logging.FileHandler(LOG_FILE, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    return logger


log = setup_logging()


# --------------------------------------------------------------------------
# HTML parsing
# --------------------------------------------------------------------------
class JobPageParser(HTMLParser):
    """
    Single-pass stdlib parser that pulls out exactly the nodes we care about.

    Captures:
      * <meta itemprop=... content=...>
      * text inside <span itemprop="title">          (job title)
      * inner HTML of <span class="jobdescription">  (labelled fields + body)
      * href of <a class="...dialogApplyBtn...">
    """

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.meta: dict[str, str] = {}
        self.title = ""
        self.apply_url = ""
        self.description_html = ""

        self._in_title = False
        self._title_parts: list[str] = []
        self._desc_open = False       # inside .jobdescription
        self._span_depth = 0          # nested span nesting level
        self._desc_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs) -> None:
        a = dict(attrs)

        if tag == "meta":
            prop = a.get("itemprop")
            if prop and a.get("content"):
                self.meta.setdefault(prop, a["content"].strip())
            return

        if tag == "span" and a.get("itemprop") == "title" and not self.title:
            self._in_title = True
            self._title_parts = []
            return

        if tag == "span" and "jobdescription" in (a.get("class") or "") and not self._desc_open:
            # Outer boundary: do not emit the wrapper tag itself.
            self._desc_open = True
            self._span_depth = 1
            self._desc_parts = []
            return

        if tag == "a" and "dialogApplyBtn" in (a.get("class") or ""):
            if a.get("href"):
                self.apply_url = a["href"].strip()

        # Reconstruct raw HTML inside .jobdescription so <strong>Label:</strong>
        # survives for the field parser (handle_data alone would strip it).
        if self._desc_open:
            if tag == "span":
                self._span_depth += 1
            self._desc_parts.append(self.get_starttag_text() or f"<{tag}>")

    def handle_startendtag(self, tag: str, attrs) -> None:
        if self._desc_open:
            self._desc_parts.append(self.get_starttag_text() or f"<{tag}/>")

    def handle_endtag(self, tag: str) -> None:
        if tag == "span":
            if self._in_title:
                self._in_title = False
            if self._desc_open:
                self._desc_parts.append("</span>")
                self._span_depth -= 1
                if self._span_depth <= 0:
                    self._desc_open = False
            return

        if self._desc_open:
            self._desc_parts.append(f"</{tag}>")

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self._title_parts.append(data)
        if self._desc_open:
            self._desc_parts.append(data)

    def handle_entityref(self, name: str) -> None:
        if self._desc_open:
            self._desc_parts.append(f"&{name};")

    def handle_charref(self, name: str) -> None:
        if self._desc_open:
            self._desc_parts.append(f"&#{name};")

    # -- derived -----------------------------------------------------------
    @property
    def title_text(self) -> str:
        return clean(" ".join(self._title_parts))

    @property
    def description_html_raw(self) -> str:
        return "".join(self._desc_parts)


def clean(value: str | None) -> str:
    """Unescape entities and collapse whitespace."""
    if not value:
        return ""
    text = html_mod.unescape(str(value))
    text = text.replace("\xa0", " ").replace("\u200b", "")
    return re.sub(r"\s+", " ", text).strip()


def parse_description(desc_html: str) -> tuple[dict[str, str], str]:
    """
    From the description block, return ({field: value}, full_plain_text).

    Live postings use two distinct variants, so we run two passes:

      Pass A  <strong>Location : Bengaluru</strong>
              label AND value inside the same <strong>
      Pass B  <strong>Location:</strong> Bengaluru
              label bolded, value in the following siblings

    Labels are matched exactly against FIELD_SYNONYMS so that headings like
    "Location and Way of Working" or "Role Purpose" are not mistaken for data.
    """
    fields: dict[str, str] = {}

    # Normalise <b> -> <strong> so both tag styles match.
    normalised = re.sub(r"<b\b[^>]*>", "<strong>", desc_html, flags=re.I)
    normalised = re.sub(r"</b>", "</strong>", normalised, flags=re.I)

    def assign(label_text: str, value: str) -> None:
        label = clean(label_text).lower().rstrip(" :")
        if not label or len(label) > MAX_LABEL_LEN:
            return
        # Variant B hands us the raw tail, which may start with the separator
        # itself (": Bengaluru Eco space") - drop it before storing.
        value = strip_tags(value).lstrip(" \t:;,-\u2013\u2014\u2022\u00b7")
        if not value or len(value) > 300:
            return
        for field, synonyms in FIELD_SYNONYMS.items():
            if label in synonyms and not fields.get(field):
                fields[field] = value  # first occurrence in document order wins

    # ---- Single document-ordered pass over every <strong> run -------------
    # A posting can legitimately mention the same label twice (a header block
    # plus a section-specific repeat, e.g. "Location: Bengaluru Eco space" in
    # the header and "Location: PAN India" under a project list). Walking the
    # tags in document order makes the header - the first - win.
    strong_re = re.compile(r"<strong[^>]*>(.*?)</strong>", re.I | re.S)
    strongs = list(strong_re.finditer(normalised))

    for i, m in enumerate(strongs):
        inner = strip_tags(m.group(1))

        # Variant A: label AND value inside the same <strong>
        #           <strong>Location : Bengaluru</strong>
        # A trailing colon with no value (<strong>Role:</strong>) means the
        # value follows the tag, so fall through to variant B instead.
        label = inner
        if ":" in inner:
            possible_label, _, possible_value = inner.partition(":")
            if possible_value.strip():
                assign(possible_label, possible_value)
                continue
            label = possible_label

        # Variant B: <strong>Location</strong>: Bengaluru Eco space
        #            value = everything up to the next <strong>
        end = strongs[i + 1].start() if i + 1 < len(strongs) else len(normalised)
        # ...but never run past a block boundary, which would swallow the
        # whole rest of the description.
        tail = normalised[m.end():end]
        cut = re.search(r"</(?:p|div|li|h[1-6]|tr)\b|<br\s*/?>", tail, re.I)
        if cut:
            tail = tail[:cut.start()]
        assign(label, tail)

    # ---- Plain-text fallback for requisition id (often unbolded) ----------
    if not fields.get("requisition_id"):
        m = re.search(
            r"(?:job\s+requisition(?:\s+(?:id|number))?|requisition\s+id)"
            r"\s*[:\-]?\s*(\w[\w\-/]{1,30})",
            strip_tags(desc_html), re.I,
        )
        if m:
            fields["requisition_id"] = m.group(1)

    # ---- Pass C: line-anchored plain text (no bold at all) ----------------
    # Some postings write "· Location - Pan India" with no <strong> tag.
    # Block boundaries become newlines first, so we only ever match at the
    # start of a line - never mid-sentence, which keeps this deterministic.
    if not all(fields.get(f) for f in ("location", "role", "experience",
                                       "employment_type")):
        for line in _to_lines(desc_html):
            m = re.match(
                r"^\s*(?:[•·▪◦*\-–—]\s*)?"
                r"([A-Za-z][A-Za-z \t]{1," + str(MAX_LABEL_LEN - 1) + r"}?)"
                r"\s*[:\-–—]\s*(\S.*)$",
                line,
            )
            if not m:
                continue
            assign(m.group(1), m.group(2))

    full_text = strip_tags(desc_html)
    return fields, full_text


def _to_lines(desc_html: str) -> list[str]:
    """Description HTML -> list of plain-text lines (block tags become \\n).

    Deliberately avoids strip_tags()/clean(), which collapse all whitespace
    and would destroy the line boundaries this fallback depends on.
    """
    text = re.sub(
        r"</?(p|div|li|h[1-6]|tr|section|article)\b[^>]*>|<br\s*/?>",
        "\n", desc_html, flags=re.I,
    )
    text = re.sub(r"<(script|style)\b[^>]*>.*?</\1>", " ", text,
                  flags=re.I | re.S)
    text = re.sub(r"<[^>]+>", "", text)
    text = html_mod.unescape(text)
    text = text.replace("\xa0", " ").replace("\u200b", "")
    # Postings often pack several "Label : value" pairs onto one line as
    # "• Job requisition ID : 116318 • Location : X • Entity : Y".
    # Treating each bullet as a boundary lets every pair be line-anchored.
    text = re.sub(r"[•·▪◦]", "\n", text)
    return [ln.strip() for ln in text.splitlines() if ln.strip()]


def strip_tags(fragment: str) -> str:
    text = re.sub(r"<(script|style)\b[^>]*>.*?</\1>", " ", fragment,
                  flags=re.I | re.S)
    text = re.sub(r"<[^>]+>", " ", text)
    return clean(text)


def extract_job(page_html: str, job_url: str, job_id: str) -> dict:
    """Deterministically turn one job page's HTML into a flat record."""
    parser = JobPageParser()
    try:
        parser.feed(page_html)
        parser.close()
    except Exception:  # malformed HTML should not kill the run
        log.debug("parser hiccup on %s", job_url, exc_info=True)

    fields, full_desc = parse_description(parser.description_html_raw)

    # Fallback for the title if itemprop markup is missing.
    title = parser.title_text
    if not title:
        m = re.search(r"<h1[^>]*>(.*?)</h1>", page_html, re.S | re.I)
        title = strip_tags(m.group(1)) if m else ""

    apply_url = urljoin(job_url, parser.apply_url) if parser.apply_url else ""

    return {
        "job_id": job_id,
        "job_url": job_url,
        "job_title": title,
        "role": fields.get("role", ""),
        "experience": fields.get("experience", ""),
        "location": fields.get("location", ""),
        "employment_type": fields.get("employment_type", ""),
        "requisition_id": fields.get("requisition_id", ""),
        "education": fields.get("education", ""),
        "reporting_to": fields.get("reporting_to", ""),
        "entity": fields.get("entity", ""),
        "posted_location": clean(parser.meta.get("streetAddress")),
        "date_posted": clean(parser.meta.get("datePosted")),
        "hiring_org": clean(parser.meta.get("hiringOrganization")),
        "apply_url": apply_url,
        "description": full_desc,
        "status": "ok" if (title or full_desc) else "empty",
        "scraped_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }


# --------------------------------------------------------------------------
# HTTP
# --------------------------------------------------------------------------
def build_session() -> requests.Session:
    s = requests.Session()
    s.headers.update(
        {
            "User-Agent": USER_AGENT,
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
            "Accept-Encoding": "gzip, deflate",
            "Connection": "keep-alive",
        }
    )
    retry = Retry(
        total=MAX_RETRIES,
        connect=MAX_RETRIES,
        read=MAX_RETRIES,
        backoff_factor=2.0,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET",),
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=16, pool_maxsize=16)
    s.mount("https://", adapter)
    s.mount("http://", adapter)
    return s


def fetch(session: requests.Session, url: str) -> tuple[str | None, str]:
    """Return (html, error). html is None on permanent failure."""
    last = ""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            r = session.get(url, timeout=TIMEOUT)
            if r.status_code == 200:
                r.encoding = r.apparent_encoding or "utf-8"
                return r.text, ""
            last = f"HTTP {r.status_code}"
            if r.status_code in (404, 410):
                return None, last
        except requests.RequestException as exc:
            last = f"{type(exc).__name__}: {exc}"
        log.debug("retry %d/%d %s -> %s", attempt, MAX_RETRIES, url, last)
        time.sleep(min(2**attempt, 15))
    return None, last


# --------------------------------------------------------------------------
# Checkpoint / IO
# --------------------------------------------------------------------------
def load_checkpoint() -> set[str]:
    if not CHECKPOINT.exists():
        return set()
    try:
        data = json.loads(CHECKPOINT.read_text(encoding="utf-8"))
        return {str(x) for x in data.get("done_ids", [])}
    except (json.JSONDecodeError, OSError, ValueError, KeyError) as exc:
        log.warning("checkpoint unreadable (%s) - starting fresh", exc)
        return set()


_ckpt_lock = threading.Lock()


def save_checkpoint(done: set[str]) -> None:
    with _ckpt_lock:
        tmp = CHECKPOINT.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps(
                {"done_ids": sorted(done),
                 "updated": time.strftime("%Y-%m-%dT%H:%M:%S")},
                indent=1,
            ),
            encoding="utf-8",
        )
        tmp.replace(CHECKPOINT)


def load_jobs() -> list[dict]:
    if not INPUT_CSV.exists():
        sys.exit(f"ERROR: {INPUT_CSV.name} not found. Run script_1_extract_urls.py first.")
    with INPUT_CSV.open("r", encoding="utf-8-sig", newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r.get("job_url")]
    # de-dupe by job_id, keep first occurrence
    seen: set[str] = set()
    out = []
    for r in rows:
        jid = r.get("job_id") or r["job_url"].rstrip("/").split("/")[-1]
        if jid in seen:
            continue
        seen.add(jid)
        r["job_id"] = jid
        out.append(r)
    return out


def load_done_ids_from_csv() -> set[str]:
    if not OUTPUT_CSV.exists():
        return set()
    ids: set[str] = set()
    try:
        with OUTPUT_CSV.open("r", encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                if row.get("job_id"):
                    ids.add(row["job_id"])
    except (OSError, csv.Error) as exc:
        log.warning("could not read existing output CSV (%s)", exc)
    return ids


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description="Extract Deloitte job details")
    ap.add_argument("--limit", type=int, default=0,
                    help="only process N jobs (0 = all), for testing")
    ap.add_argument("--workers", type=int, default=DEFAULT_WORKERS,
                    help=f"concurrent downloads (default {DEFAULT_WORKERS})")
    ap.add_argument("--retry-done", action="store_true",
                    help="ignore checkpoint and re-scrape everything")
    args = ap.parse_args()

    jobs = load_jobs()
    done = set() if args.retry_done else load_checkpoint()
    done |= set() if args.retry_done else load_done_ids_from_csv()

    todo = [j for j in jobs if j["job_id"] not in done]
    if args.limit:
        todo = todo[: args.limit]

    log.info("=" * 70)
    log.info("Deloitte job detail extraction")
    log.info("jobs in input CSV : %d", len(jobs))
    log.info("already done       : %d", len(done))
    log.info("to process this run: %d", len(todo))
    log.info("workers           : %d", args.workers)
    log.info("=" * 70)

    if not todo:
        log.info("Nothing to do. Use --retry-done to force a re-run.")
        return 0

    if not OUTPUT_CSV.exists():
        with OUTPUT_CSV.open("w", encoding="utf-8", newline="") as fh:
            csv.DictWriter(fh, fieldnames=CSV_FIELDS).writeheader()
        log.info("created %s", OUTPUT_CSV.name)

    session = build_session()
    write_lock = threading.Lock()
    state = {"ok": 0, "fail": 0, "new": 0}
    failed: list[tuple[str, str]] = []

    def work(job: dict) -> tuple[dict | None, str]:
        html_text, err = fetch(session, job["job_url"])
        if html_text is None:
            return None, err
        return extract_job(html_text, job["job_url"], job["job_id"]), ""

    def handle_result(job: dict, record: dict | None, err: str) -> None:
        if record is None:
            state["fail"] += 1
            failed.append((job["job_id"], err))
            log.error("FAIL %s (%s) - %s", job["job_id"], err, job["job_url"][:90])
            return

        with write_lock:
            with OUTPUT_CSV.open("a", encoding="utf-8", newline="") as fh:
                csv.DictWriter(fh, fieldnames=CSV_FIELDS).writerow(record)
            done.add(job["job_id"])
            state["new"] += 1
            state["ok"] += 1

        save_checkpoint(done)
        log.info(
            "[%d/%d] ok %s | %s | %s | %s",
            state["ok"] + state["fail"], len(todo), job["job_id"],
            (record["job_title"] or "?")[:55],
            record["employment_type"] or "-",
            record["location"] or record["posted_location"] or "-",
        )

    start = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(work, j): j for j in todo}
        try:
            for fut in as_completed(futures):
                job = futures[fut]
                try:
                    record, err = fut.result()
                except Exception as exc:  # never let one job kill the run
                    record, err = None, f"{type(exc).__name__}: {exc}"
                handle_result(job, record, err)
        except KeyboardInterrupt:
            log.warning("interrupted - checkpoint saved, re-run to resume")
            pool.shutdown(wait=False, cancel_futures=True)

    elapsed = time.time() - start
    log.info("-" * 70)
    log.info("DONE in %.1fs | ok: %d | failed: %d | rows written: %d",
             elapsed, state["ok"], state["fail"], state["new"])

    if failed:
        log.error("failures (%d):", len(failed))
        for jid, err in failed[:20]:
            log.error("   %s -> %s", jid, err)
        if len(failed) > 20:
            log.error("   ... and %d more", len(failed) - 20)
        log.error("Re-run the same command to retry only the failures.")
        return 1

    log.info("All jobs succeeded.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
