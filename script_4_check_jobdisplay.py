#!/usr/bin/env python3
"""
Script 4 - Audit the downloaded HTML pages.

For every file in html_pages/ this checks:
  1. is there a <div class="jobDisplay"> ?   (exact class token, so
     jobDisplayShell does NOT count as a match)
  2. if present, does it contain real content, or is it empty?

Results are logged to the console and to jobdisplay_check.log.

An empty jobDisplay means the page rendered but the job body never loaded,
so that file should be re-downloaded before any field extraction is attempted.

Usage
-----
    python script_4_check_jobdisplay.py
    python script_4_check_jobdisplay.py --limit 20          # sample first
    python script_4_check_jobdisplay.py --min-chars 250     # stricter bar
    python script_4_check_jobdisplay.py --verbose           # show every file
    python script_4_check_jobdisplay.py --list-failed       # print bad ids
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from html.parser import HTMLParser
from pathlib import Path

# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "html_pages"
LOG_FILE = HERE / "jobdisplay_check.log"

DEFAULT_MIN_CHARS = 100   # below this, the body is considered empty
TARGET_CLASS = "jobDisplay"

USER_REPORT_WIDTH = 100


# --------------------------------------------------------------------------
# Logging
# --------------------------------------------------------------------------
def setup_logging() -> logging.Logger:
    logger = logging.getLogger("check_jobdisplay")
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
# Parser: locate <div class="jobDisplay"> and capture its inner HTML
# --------------------------------------------------------------------------
class JobDisplayProbe(HTMLParser):
    """
    Finds the FIRST <div> whose class attribute contains the exact token
    'jobDisplay' and captures everything inside it.

    Exact token matching matters: the page also has class="jobDisplayShell",
    which is a different element and must not be mistaken for our target.
    """

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.found = False
        self._inside = False
        self._depth = 0
        self._parts: list[str] = []

    def handle_starttag(self, tag: str, attrs) -> None:
        if self._inside:
            if tag == "div":
                self._depth += 1
            self._parts.append(self.get_starttag_text() or f"<{tag}>")
            return

        if tag != "div":
            return
        classes = (dict(attrs).get("class") or "").split()
        if TARGET_CLASS in classes:
            self.found = True
            self._inside = True
            self._depth = 1
            self._parts = []

    def handle_startendtag(self, tag: str, attrs) -> None:
        if self._inside:
            self._parts.append(self.get_starttag_text() or f"<{tag}/>")

    def handle_endtag(self, tag: str) -> None:
        if not self._inside:
            return
        if tag == "div":
            self._parts.append("</div>")
            self._depth -= 1
            if self._depth <= 0:
                self._inside = False
            return
        self._parts.append(f"</{tag}>")

    def handle_data(self, data: str) -> None:
        if self._inside:
            self._parts.append(data)

    # -- derived -----------------------------------------------------------
    @property
    def inner_html(self) -> str:
        return "".join(self._parts)

    @property
    def text(self) -> str:
        return clean_text(self.inner_html)


def strip_tags(fragment: str) -> str:
    """Plain text from an HTML fragment (script/style removed first)."""
    import re
    import html as html_mod

    text = re.sub(r"<(script|style)\b[^>]*>.*?</\1>", " ", fragment,
                  flags=re.I | re.S)
    text = re.sub(r"<[^>]+>", " ", text)
    text = html_mod.unescape(text)
    return text


def clean_text(fragment: str) -> str:
    import re

    text = strip_tags(fragment)
    text = text.replace("\xa0", " ").replace("\u200b", "")
    return re.sub(r"\s+", " ", text).strip()


def check_file(path: Path, min_chars: int) -> dict:
    """Return a result dict for one HTML file. Never raises."""
    result = {
        "file": path.name,
        "job_id": path.stem,
        "bytes": 0,
        "found": False,
        "text_len": 0,
        "text": "",
        "status": "",
        "error": "",
    }

    try:
        raw = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        result["status"] = "read_error"
        result["error"] = f"{type(exc).__name__}: {exc}"
        return result

    result["bytes"] = len(raw)

    if not raw.strip():
        result["status"] = "empty_file"
        return result

    probe = JobDisplayProbe()
    try:
        probe.feed(raw)
        probe.close()
    except Exception as exc:  # noqa: BLE001 - keep the audit going
        result["status"] = "parse_error"
        result["error"] = f"{type(exc).__name__}: {exc}"
        return result

    if not probe.found:
        result["status"] = "missing_jobDisplay"
        return result

    result["found"] = True
    text = probe.text
    result["text_len"] = len(text)
    result["text"] = text[:200]

    if not text:
        result["status"] = "empty_content"
    elif len(text) < min_chars:
        result["status"] = "thin_content"
    else:
        result["status"] = "ok"

    return result


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(
        description="Check that every downloaded page has a populated "
                    "div.jobDisplay")
    ap.add_argument("--dir", default=str(OUT_DIR),
                    help=f"folder of HTML files (default {OUT_DIR.name})")
    ap.add_argument("--limit", type=int, default=0,
                    help="only check N files (0 = all)")
    ap.add_argument("--min-chars", type=int, default=DEFAULT_MIN_CHARS,
                    help=f"min visible chars to count as content "
                         f"(default {DEFAULT_MIN_CHARS})")
    ap.add_argument("--verbose", action="store_true",
                    help="log a line for every file, not just problems")
    ap.add_argument("--list-failed", action="store_true",
                    help="print the job_id of every non-ok file at the end")
    args = ap.parse_args()

    folder = Path(args.dir)
    if not folder.exists():
        log.error("folder not found: %s", folder)
        return 2

    files = sorted(folder.glob("*.html"))
    if args.limit:
        files = files[: args.limit]

    log.info("=" * USER_REPORT_WIDTH)
    log.info("jobDisplay audit")
    log.info("folder            : %s", folder)
    log.info("files to check    : %d", len(files))
    log.info("min content chars : %d", args.min_chars)
    log.info("=" * USER_REPORT_WIDTH)

    if not files:
        log.error("no .html files found in %s", folder)
        return 2

    results: list[dict] = []
    counts: dict[str, int] = {}
    lengths: list[int] = []
    start = time.time()

    for i, path in enumerate(files, 1):
        r = check_file(path, args.min_chars)
        results.append(r)
        counts[r["status"]] = counts.get(r["status"], 0) + 1

        if r["status"] == "ok":
            lengths.append(r["text_len"])

        bad = r["status"] != "ok"
        if bad or args.verbose:
            if bad:
                log.warning("[%d/%d] %-18s %-18s bytes=%d chars=%d %s",
                            i, len(files), r["file"], r["status"],
                            r["bytes"], r["text_len"], r["error"])
            else:
                log.info("[%d/%d] %-18s %-18s bytes=%d chars=%d",
                         i, len(files), r["file"], r["status"],
                         r["bytes"], r["text_len"])

        # Progress heartbeat on long runs so the console is not silent.
        if not bad and i % 500 == 0:
            log.info("...progress %d/%d checked", i, len(files))

    elapsed = time.time() - start

    # ------------------------------------------------------------------ #
    # Summary
    # ------------------------------------------------------------------ #
    total = len(results)
    ok = counts.get("ok", 0)
    found = sum(1 for r in results if r["found"])
    missing = counts.get("missing_jobDisplay", 0)
    empty = counts.get("empty_content", 0)
    thin = counts.get("thin_content", 0)
    errors = counts.get("read_error", 0) + counts.get("parse_error", 0) \
        + counts.get("empty_file", 0)
    failed = total - ok

    log.info("-" * USER_REPORT_WIDTH)
    log.info("SUMMARY (checked %d files in %.1fs)", total, elapsed)
    log.info("-" * USER_REPORT_WIDTH)
    log.info("div.jobDisplay PRESENT : %d / %d  (%.1f%%)",
             found, total, 100.0 * found / total)
    log.info("div.jobDisplay MISSING : %d", missing)
    log.info("-" * USER_REPORT_WIDTH)
    log.info("  ok (has content)     : %d", ok)
    log.info("  empty_content        : %d   <- element exists, nothing inside",
             empty)
    log.info("  thin_content (<%d ch): %d   <- suspiciously little text",
             args.min_chars, thin)
    log.info("  read/parse/empty file: %d", errors)
    log.info("-" * USER_REPORT_WIDTH)
    log.info("PROBLEMS: %d of %d (%.1f%%)", failed, total,
             100.0 * failed / total)

    if lengths:
        lengths.sort()
        log.info("content chars  min=%d  median=%d  max=%d  mean=%d",
                 lengths[0], lengths[len(lengths) // 2], lengths[-1],
                 sum(lengths) // len(lengths))

    if missing or empty or thin:
        log.warning("Re-download affected files with: "
                    "python script_3_download_html.py --retry-done")

    if args.list_failed and failed:
        bad_ids = [r["job_id"] for r in results if r["status"] != "ok"]
        log.info("FAILED job_ids (%d):", len(bad_ids))
        for jid in bad_ids:
            log.info("   %s", jid)

    log.info("=" * USER_REPORT_WIDTH)
    log.info("log written to %s", LOG_FILE.name)

    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
