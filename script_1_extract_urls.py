#!/usr/bin/env python3
"""
Script 1 - Extract all job URLs from the Deloitte India careers listing.

How it works
------------
1. Builds every paginated listing URL (page size = 25):
       https://southasiacareers.deloitte.com/go/Deloitte-India/718244/{offset}/?q=&sortColumn=referencedate&sortDirection=desc
   offsets = 0, 25, 50, ... 2350  (0 means the bare URL with no offset)
2. Downloads each page with plain `requests` (no browser).
3. Pulls every anchor whose href points at /job/ .../<id>/
4. Appends unique jobs to job_urls.csv.

Failsafe / resume
-----------------
- page_checkpoint.json records which page offsets are fully done. On restart,
  finished pages are skipped and unfinished ones are retried.
- job_urls.csv is append-only and de-duplicated by job_id, so re-running is safe.
- A page only gets marked "done" after its rows were flushed to disk.

Usage
-----
    python script_1_extract_urls.py
    python script_1_extract_urls.py --limit-pages 3     # smoke test
    python script_1_extract_urls.py --retry-done        # re-scrape everything
"""

from __future__ import annotations

import argparse
import csv
import html as html_mod
import json
import logging
import re
import sys
import time
from pathlib import Path
from urllib.parse import urljoin, urlparse

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------
BASE = "https://southasiacareers.deloitte.com/go/Deloitte-India/718244/"
QUERY = "?q=&sortColumn=referencedate&sortDirection=desc"
PAGE_SIZE = 25
TOTAL_JOBS = 2369  # reported by the site; used to compute the last offset

HERE = Path(__file__).resolve().parent
JOB_CSV = HERE / "job_urls.csv"
CHECKPOINT = HERE / "page_checkpoint.json"
LOG_FILE = HERE / "extract_urls.log"

TIMEOUT = (15, 90)  # (connect, read) seconds
MAX_RETRIES = 5
DELAY_BETWEEN_PAGES = 1.0  # politeness

CSV_FIELDS = [
    "job_id",
    "job_url",
    "job_title",
    "page_offset",
    "listing_url",
    "scraped_at",
]

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)

# --------------------------------------------------------------------------
# Logging
# --------------------------------------------------------------------------
def setup_logging() -> logging.Logger:
    logger = logging.getLogger("extract_urls")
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
# HTTP
# --------------------------------------------------------------------------
def build_session() -> requests.Session:
    """Session with automatic retry/backoff on transient failures."""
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
    adapter = HTTPAdapter(max_retries=retry, pool_connections=10, pool_maxsize=10)
    s.mount("https://", adapter)
    s.mount("http://", adapter)
    return s


def fetch(session: requests.Session, url: str, log: logging.Logger) -> str | None:
    """GET a page, retrying manually on timeout/connection errors."""
    last_err = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = session.get(url, timeout=TIMEOUT)
            if resp.status_code == 200:
                resp.encoding = resp.apparent_encoding or "utf-8"
                return resp.text
            last_err = f"HTTP {resp.status_code}"
            log.warning("attempt %d/%d for %s -> %s", attempt, MAX_RETRIES, url, last_err)
            if resp.status_code in (404, 410):
                return None  # gone, no point retrying
        except requests.RequestException as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            log.warning(
                "attempt %d/%d for %s -> %s", attempt, MAX_RETRIES, url, last_err
            )
        time.sleep(min(2**attempt, 20))
    log.error("giving up on %s (%s)", url, last_err)
    return None


# --------------------------------------------------------------------------
# URL building
# --------------------------------------------------------------------------
def page_url(offset: int) -> str:
    """0 -> bare URL, otherwise /25/ /50/ ..."""
    if offset == 0:
        return BASE + QUERY
    return f"{BASE}{offset}/{QUERY}"


def all_offsets() -> list[int]:
    last = ((TOTAL_JOBS - 1) // PAGE_SIZE) * PAGE_SIZE  # 2350
    return list(range(0, last + 1, PAGE_SIZE))


# --------------------------------------------------------------------------
# HTML parsing (pure regex, no browser)
# --------------------------------------------------------------------------
ANCHOR_RE = re.compile(r"<a\b([^>]*)>(.*?)</a>", re.I | re.S)
HREF_RE = re.compile(r"""href\s*=\s*["']([^"']+)["']""", re.I)
CLASS_RE = re.compile(r"""class\s*=\s*["']([^"']*)["']""", re.I)
JOB_ID_RE = re.compile(r"/(\d+)/\s*$")


def strip_tags(fragment: str) -> str:
    text = re.sub(r"<[^>]+>", " ", fragment)
    text = html_mod.unescape(text)
    return re.sub(r"\s+", " ", text).strip()


def extract_jobs(page_html: str, listing_url: str, offset: int) -> list[dict]:
    """Return de-duplicated job dicts found on one listing page."""
    jobs: dict[str, dict] = {}

    for attrs, inner in ANCHOR_RE.findall(page_html):
        href_m = HREF_RE.search(attrs)
        if not href_m:
            continue
        href = href_m.group(1).strip()
        if "/job/" not in href:
            continue

        full = urljoin(listing_url, href)
        id_m = JOB_ID_RE.search(urlparse(full).path)
        if not id_m:
            continue
        job_id = id_m.group(1)

        # Prefer the anchor that carries the real title (jobTitle-link).
        cls_m = CLASS_RE.search(attrs)
        classes = cls_m.group(1) if cls_m else ""
        title = strip_tags(inner)

        if job_id not in jobs:
            jobs[job_id] = {
                "job_id": job_id,
                "job_url": full,
                "job_title": title,
                "page_offset": offset,
                "listing_url": listing_url,
                "scraped_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            }
        elif "jobTitle-link" in classes and title and len(title) > len(
            jobs[job_id]["job_title"]
        ):
            jobs[job_id]["job_title"] = title

    return list(jobs.values())


# --------------------------------------------------------------------------
# Checkpoint (resume support)
# --------------------------------------------------------------------------
def load_checkpoint() -> set[int]:
    if not CHECKPOINT.exists():
        return set()
    try:
        data = json.loads(CHECKPOINT.read_text(encoding="utf-8"))
        return {int(x) for x in data.get("done_offsets", [])}
    except (json.JSONDecodeError, OSError, ValueError, KeyError) as exc:
        log.warning("checkpoint unreadable (%s) - starting fresh", exc)
        return set()


def save_checkpoint(done: set[int]) -> None:
    tmp = CHECKPOINT.with_suffix(".json.tmp")
    tmp.write_text(
        json.dumps(
            {"done_offsets": sorted(done), "updated": time.strftime("%Y-%m-%dT%H:%M:%S")},
            indent=2,
        ),
        encoding="utf-8",
    )
    tmp.replace(CHECKPOINT)


def load_known_ids() -> set[str]:
    if not JOB_CSV.exists():
        return set()
    known: set[str] = set()
    try:
        with JOB_CSV.open("r", encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                if row.get("job_id"):
                    known.add(row["job_id"])
    except (OSError, csv.Error) as exc:
        log.warning("could not read existing CSV (%s)", exc)
    return known


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description="Extract all Deloitte job URLs")
    ap.add_argument("--limit-pages", type=int, default=0,
                    help="only process N pages (0 = all), for testing")
    ap.add_argument("--retry-done", action="store_true",
                    help="ignore the checkpoint and re-scrape every page")
    args = ap.parse_args()

    offsets = all_offsets()
    if args.limit_pages:
        offsets = offsets[: args.limit_pages]

    done = set() if args.retry_done else load_checkpoint()
    known_ids = load_known_ids()

    todo = [o for o in offsets if o not in done]
    log.info("=" * 70)
    log.info("Deloitte job URL extraction")
    log.info("total pages known : %d (offsets 0..%d step %d)",
             len(all_offsets()), all_offsets()[-1], PAGE_SIZE)
    log.info("pages this run    : %d", len(todo))
    log.info("pages already done: %d", len(done))
    log.info("job ids already in CSV: %d", len(known_ids))
    log.info("=" * 70)

    if not todo:
        log.info("Nothing to do - all pages are checkpointed. "
                 "Use --retry-done to force a re-run.")
        return 0

    session = build_session()
    new_jobs = 0
    failed: list[int] = []

    # Create CSV with header if it doesn't exist yet.
    if not JOB_CSV.exists():
        with JOB_CSV.open("w", encoding="utf-8", newline="") as fh:
            csv.DictWriter(fh, fieldnames=CSV_FIELDS).writeheader()
        log.info("created %s", JOB_CSV.name)

    for i, offset in enumerate(todo, 1):
        url = page_url(offset)
        log.info("[%d/%d] GET offset=%s", i, len(todo), offset)

        page_html = fetch(session, url, log)
        if page_html is None:
            failed.append(offset)
            log.error("page offset=%s FAILED - will be retried on next run", offset)
            continue

        jobs = extract_jobs(page_html, url, offset)

        if not jobs:
            # A page with zero jobs is suspicious (could be a soft-block).
            if "jobTitle-link" not in page_html and "/job/" not in page_html:
                failed.append(offset)
                log.warning("offset=%s returned no job links - NOT checkpointed", offset)
                continue
            log.info("offset=%s legitimately has 0 jobs", offset)

        fresh = [j for j in jobs if j["job_id"] not in known_ids]
        if fresh:
            with JOB_CSV.open("a", encoding="utf-8", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
                w.writerows(fresh)
            known_ids.update(j["job_id"] for j in fresh)
            new_jobs += len(fresh)

        log.info(
            "offset=%s -> %d jobs (%d new, %d dup) | CSV total: %d",
            offset, len(jobs), len(fresh), len(jobs) - len(fresh), len(known_ids),
        )

        # Checkpoint only AFTER the data is safely on disk.
        done.add(offset)
        save_checkpoint(done)

        if i < len(todo):
            time.sleep(DELAY_BETWEEN_PAGES)

    log.info("-" * 70)
    log.info("DONE. new rows: %d | unique jobs in CSV: %d", new_jobs, len(known_ids))
    if failed:
        log.error("failed pages (%d): %s", len(failed), failed)
        log.error("Re-run the same command to retry only those pages.")
        return 1
    log.info("All pages succeeded.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
