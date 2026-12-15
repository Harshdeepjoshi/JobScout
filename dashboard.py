#!/usr/bin/env python3
"""
dashboard.py - build a self-contained HTML review dashboard for the scored jobs.

Reads   job_scores.csv   (rank, score, gate, bucket, family, apply_url, ...)
        markdown/*.md    (the full job description markdown)
        job_urls.csv     (cross-reference for the canonical job page URL)

Writes  dashboard.html   (one file, no server, no internet, no CDN)

Open it by double-clicking. Everything is embedded:
  - stats / charts on the home screen
  - filterable + sortable job table
  - full markdown rendered on the detail page, with a Raw tab so nothing is hidden
  - "Open job page" and "Apply now" links for every job

Usage
-----
    python dashboard.py                    # build dashboard.html
    python dashboard.py --limit 100        # quick build while iterating
    python dashboard.py --out my.html      # custom output path
    python dashboard.py --verify           # check an existing build, then exit
    python dashboard.py --no-docs          # metadata only (tiny file, no markdown)
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCORES_CSV = HERE / "job_scores.csv"
MD_DIR = HERE / "markdown"
JOBS_CSV = HERE / "job_urls.csv"
OUT_DEFAULT = HERE / "dashboard.html"
LOG_FILE = HERE / "dashboard.log"

SITE = "https://southasiacareers.deloitte.com"

# Deloitte's own palette - green accent, blue secondary
# (kept here only as documentation; the actual values live in the CSS below)


# --------------------------------------------------------------------------
# City normalisation
# --------------------------------------------------------------------------
# job_scores.csv has 69 raw location strings for what are really ~15 cities:
#   "Bengaluru" / "Bengaluru, IN" / "Bangalore" / "Hybrid - Bangalore"
#   "Bengaluru Eco space" / "Mumbai - Commerz III" / "Kolkata / Bengaluru / ..."
# These collapse into a single `city` so the location filter is usable.
_CITIES = [
    ("bangalore", "Bengaluru"),
    ("bengaluru", "Bengaluru"),
    ("gurgaon", "Gurugram"),
    ("gurugram", "Gurugram"),
    ("new delhi", "Delhi"),
    ("delhi", "Delhi"),
    ("noida", "Noida"),
    ("panchkula", "Panchkula"),
    ("mumbai", "Mumbai"),
    ("thane", "Mumbai"),
    ("pune", "Pune"),
    ("hyderabad", "Hyderabad"),
    ("secunderabad", "Hyderabad"),
    ("chennai", "Chennai"),
    ("madras", "Chennai"),
    ("kolkata", "Kolkata"),
    ("calcutta", "Kolkata"),
    ("coimbatore", "Coimbatore"),
    ("kochi", "Kochi"),
    ("lucknow", "Lucknow"),
    ("mangalore", "Mangaluru"),
    ("mangaluru", "Mangaluru"),
    ("bhubaneswar", "Bhubaneswar"),
]
_PAN_INDIA = re.compile(r"pan[\s\-]*india|anywhere|^any$|^gcc$|^in$", re.I)


def normalise_city(raw: str) -> str:
    s = (raw or "").strip()
    if not s:
        return "Unknown"
    if _PAN_INDIA.search(s):
        return "Pan India"

    # drop parentheticals ("Hybrid (3 days onsite...)") and the ", IN" suffix
    low = re.sub(r"\([^)]*\)", " ", s).lower()
    low = re.sub(r",\s*in\b", " ", low)
    low = re.sub(r"[^a-z\s/&(]", " ", low)

    found: list[str] = []
    for needle, canon in _CITIES:
        if re.search(r"\b" + re.escape(needle) + r"\b", low) and canon not in found:
            found.append(canon)

    if len(found) == 1:
        return found[0]
    if len(found) > 1:
        return "Multiple cities"
    return "Other India"


def parse_date(raw: str) -> str:
    """'Thu Nov 19 00:00:00 UTC 2026' -> ('2026-11-19', '19 Nov 2026')."""
    try:
        dt = datetime.strptime(raw or "", "%a %b %d %H:%M:%S UTC %Y")
    except ValueError:
        return "", (raw or "").strip()
    return dt.strftime("%Y-%m-%d"), dt.strftime("%d %b %Y")


def split_front_matter(text: str) -> tuple[dict[str, str], str]:
    m = re.match(r"^---\s*\n(.*?)\n---\s*\n?(.*)$", text, re.S)
    if not m:
        return {}, text
    meta: dict[str, str] = {}
    for line in m.group(1).splitlines():
        if ":" not in line:
            continue
        k, _, v = line.partition(":")
        meta[k.strip()] = v.strip().strip('"')
    return meta, m.group(2)


# --------------------------------------------------------------------------
# Data loading
# --------------------------------------------------------------------------
def load_job_pages() -> dict[str, str]:
    """job_id -> canonical job page URL (from job_urls.csv, entities unescaped)."""
    import html as htmllib

    out: dict[str, str] = {}
    if not JOBS_CSV.exists():
        return out
    with JOBS_CSV.open("r", encoding="utf-8-sig", newline="") as fh:
        for r in csv.DictReader(fh):
            jid, url = (r.get("job_id") or "").strip(), (r.get("job_url") or "").strip()
            if jid and url:
                out[jid] = htmllib.unescape(url).strip()
    return out


def load_jobs(limit: int = 0) -> list[dict]:
    if not SCORES_CSV.exists():
        sys.exit(f"ERROR: {SCORES_CSV.name} not found - run script_6_score_jobs.py first")
    if not MD_DIR.exists():
        sys.exit(f"ERROR: {MD_DIR.name}/ not found - run script_5_extract_markdown.py first")

    pages = load_job_pages()
    jobs: list[dict] = []

    with SCORES_CSV.open("r", encoding="utf-8-sig", newline="") as fh:
        for r in csv.DictReader(fh):
            jid = (r.get("job_id") or "").strip()
            if not jid:
                continue

            page_url = pages.get(jid, "")
            if not page_url:
                # job_scores.csv already carries the job page URL
                page_url = (r.get("apply_url") or "").strip()

            # the *direct* apply link lives in each markdown file's front matter
            apply_url = f"{SITE}/talentcommunity/apply/{jid}/?locale=en_US"

            iso, pretty = parse_date(r.get("date_posted", ""))
            years = (r.get("exp_years") or "").strip()

            jobs.append({
                "id": jid,
                "rank": int(r.get("rank") or 0),
                "score": float(r.get("score") or 0),
                "gate": (r.get("gate_pass") or "").strip() == "yes",
                "years": int(years) if years else None,
                "bucket": (r.get("exp_bucket") or "unspecified").strip(),
                "fam": (r.get("role_family") or "unknown").strip(),
                "title": (r.get("title") or "").strip(),
                "city": normalise_city(r.get("location", "")),
                "loc": (r.get("location") or "").strip(),
                "d": iso,
                "date": pretty,
                "url": page_url,
                "apply": apply_url,
                "chars": int(r.get("body_chars") or 0),
                "heads": int(r.get("headings") or 0),
                "md": f"markdown/{jid}.md",
            })
            if limit and len(jobs) >= limit:
                break

    jobs.sort(key=lambda j: j["rank"] or 10**9)
    return jobs


def load_docs(jobs: list[dict]) -> dict[str, str]:
    docs: dict[str, str] = {}
    for j in jobs:
        p = HERE / "markdown" / f"{j['id']}.md"
        try:
            docs[j["id"]] = p.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            print(f"WARN: cannot read {p.name}: {exc}", file=sys.stderr)
    return docs


def json_safe(obj) -> str:
    """Serialise for <script> embedding: no '</script>' breakout, compact."""
    s = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
    return s.replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")


# --------------------------------------------------------------------------
# Page template
# --------------------------------------------------------------------------
def build_html(jobs: list[dict], docs: dict[str, str]) -> str:
    meta = {
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total": len(jobs),
        "withDocs": len(docs),
        "scoresCsv": SCORES_CSV.name,
        "mdDir": MD_DIR.name + "/",
    }
    page = (HERE / "dashboard_template.html")
    if not page.exists():
        sys.exit(f"ERROR: {page.name} not found next to dashboard.py")

    tpl = page.read_text(encoding="utf-8")
    out = (tpl
           .replace("@@JOBS@@", json_safe(jobs))
           .replace("@@DOCS@@", json_safe(docs))
           .replace("@@META@@", json_safe(meta)))
    return out


def write_out(text: str, dest: Path) -> bool:
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    for attempt in range(5):
        try:
            tmp.write_text(text, encoding="utf-8")
            tmp.replace(dest)
            return True
        except OSError as exc:
            if attempt == 4:
                print(f"ERROR: cannot write {dest} ({type(exc).__name__}: {exc})",
                      file=sys.stderr)
                try:
                    tmp.unlink()
                except OSError:
                    pass
                return False
            time.sleep(0.15 * (attempt + 1))
    return False


# --------------------------------------------------------------------------
# --verify
# --------------------------------------------------------------------------
def cmd_verify(dest: Path, expect_jobs: int) -> int:
    if not dest.exists():
        print(f"FAIL: {dest} not found - run 'python dashboard.py' first")
        return 2
    size = dest.stat().st_size
    text = dest.read_text(encoding="utf-8", errors="replace")

    problems: list[str] = []
    for token in ("@@JOBS@@", "@@DOCS@@", "@@META@@"):
        if token in text:
            problems.append(f"unreplaced placeholder {token}")

    m = re.search(r'"total":(\d+)', text)
    embedded = int(m.group(1)) if m else -1
    if expect_jobs and embedded != expect_jobs:
        problems.append(f"embedded total={embedded}, expected {expect_jobs}")

    # rough sanity on the job array length
    ids = len(re.findall(r'"id":"\d+"', text))
    if expect_jobs and ids < expect_jobs:
        problems.append(f"only {ids} job objects found in array")

    for needle in ("renderMarkdown", "currentSet", "view-stats", "apply"):
        if needle not in text:
            problems.append(f"missing marker {needle}")

    print(f"VERIFY: {dest.name}  {size/1048576:.2f} MB  "
          f"jobs_embedded={embedded}  job_objects={ids}")
    if problems:
        for p in problems:
            print(f"  FAIL: {p}")
        return 1
    print("  OK - no placeholders left, all markers present")
    return 0


# --------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(
        description="Build an HTML review dashboard for the scored jobs")
    ap.add_argument("--out", default=str(OUT_DEFAULT), help="output html path")
    ap.add_argument("--limit", type=int, default=0,
                    help="only embed N jobs (for quick test builds)")
    ap.add_argument("--no-docs", action="store_true",
                    help="skip embedding markdown (tiny file, no description view)")
    ap.add_argument("--verify", action="store_true",
                    help="check an existing build, then exit")
    args = ap.parse_args()

    dest = Path(args.out).expanduser().resolve()

    if args.verify:
        jobs = [] if args.limit else load_jobs()
        return cmd_verify(dest, len(jobs))

    t0 = time.perf_counter()
    jobs = load_jobs(limit=args.limit)
    if not jobs:
        print("ERROR: no jobs loaded", file=sys.stderr)
        return 2
    print(f"loaded {len(jobs)} jobs from {SCORES_CSV.name}")

    docs: dict[str, str] = {}
    if not args.no_docs:
        docs = load_docs(jobs)
        missing = [j["id"] for j in jobs if j["id"] not in docs]
        print(f"loaded {len(docs)} markdown files"
              + (f" ({len(missing)} missing)" if missing else ""))

    html_text = build_html(jobs, docs)
    if not write_out(html_text, dest):
        return 1

    dt = time.perf_counter() - t0
    print(f"wrote {dest}  ({dest.stat().st_size/1048576:.2f} MB) in {dt:.1f}s")
    print(f"open it:  start {dest.name}   (or double-click the file)")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\ninterrupted")
        sys.exit(130)
