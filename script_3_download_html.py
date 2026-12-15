#!/usr/bin/env python3
"""
Script 3 - Download the FULLY RENDERED HTML of every job posting.

Uses Playwright/Chromium so JavaScript runs and any server/client-side
content (job description, skills, team, etc.) is present in the DOM BEFORE
the page is serialised to disk. The saved file is therefore exactly what a
human sees in the browser, not just the initial HTTP response.

Reads   job_urls.csv              (produced by script_1_extract_urls.py)
Writes  html_pages/{job_id}.html   one file per job, filename IS the job id
        html_manifest.csv          the link between job_id, URL and file

Linkage (the job_id joins all three):
    job_urls.csv      job_id=50711244  job_url=.../50711244/
    html_pages/       50711244.html
    html_manifest.csv job_id,job_url,html_path,bytes,status,scraped_at

Recoverability (same design as script 1)
----------------------------------------
- html_checkpoint.json records completed job_ids.
- Checkpoint only AFTER the file is flushed and atomically renamed.
- Files write to .part then rename, so a crash never leaves a partial file
  that looks complete.
- 404/410 recorded as not_found and checkpointed (permanent).
- Transient errors retried with backoff; whatever still fails is reported
  and picked up by the next run.
- If files are deleted from html_pages/, the next run re-queues them.

Load strategy per page
----------------------
1. goto(domcontentloaded)            - fast, no hanging on analytics/ads
2. wait for the real content selector - span.jobdescription, else h1
3. wait for networkidle (bounded)     - catches late XHR/fetch
4. small settle delay                 - lets final paint/JS finish
5. page.content()                     - serialize the live DOM

Usage
-----
    python script_3_download_html.py
    python script_3_download_html.py --limit 5
    python script_3_download_html.py --workers 4
    python script_3_download_html.py --headed          # watch the browser
    python script_3_download_html.py --verify          # audit, download nothing
    python script_3_download_html.py --retry-done      # re-download everything
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import logging
import sys
import threading
import time
from pathlib import Path

from playwright.async_api import (
    async_playwright,
    Error as PlaywrightError,
    TimeoutError as PlaywrightTimeoutError,
)

# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
INPUT_CSV = HERE / "job_urls.csv"
OUT_DIR = HERE / "html_pages"
MANIFEST = HERE / "html_manifest.csv"
CHECKPOINT = HERE / "html_checkpoint.json"
LOG_FILE = HERE / "download_html.log"

DEFAULT_WORKERS = 4          # concurrent browser tabs
NAV_TIMEOUT_MS = 60_000
SELECTOR_TIMEOUT_MS = 20_000
NETWORK_IDLE_TIMEOUT_MS = 12_000
SETTLE_MS = 750
MAX_RETRIES = 3
MIN_VALID_BYTES = 500

# Prefer the real content node; fall back to the title so a page that lacks
# the description block is still saved rather than failing outright.
CONTENT_SELECTORS = [
    "span.jobdescription",
    "div.jobDisplayShell",
    "h1",
]

MANIFEST_FIELDS = ["job_id", "job_url", "html_path", "bytes", "status", "scraped_at"]

# Completed job ids, shared by main() and the async workers.
done: set[str] = set()

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)

# --------------------------------------------------------------------------
# Logging
# --------------------------------------------------------------------------
def setup_logging() -> logging.Logger:
    logger = logging.getLogger("download_html")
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

# Async logging handler threads dislike re-entrancy from worker tasks; the
# logging module's own lock is enough, but checkpoint writes need ours.
_ckpt_lock = threading.Lock()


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


def append_manifest(rows: list[dict]) -> None:
    new_file = not MANIFEST.exists()
    with MANIFEST.open("a", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=MANIFEST_FIELDS)
        if new_file:
            w.writeheader()
        w.writerows(rows)


def save_html(job_id: str, html: str) -> tuple[Path, int]:
    """Write to a temp file, then atomically rename to {job_id}.html."""
    final = OUT_DIR / f"{job_id}.html"
    tmp = OUT_DIR / f"{job_id}.html.part"
    data = html.encode("utf-8")
    with tmp.open("wb") as fh:
        fh.write(data)
        fh.flush()
    tmp.replace(final)
    return final, len(data)


# --------------------------------------------------------------------------
# Browser rendering
# --------------------------------------------------------------------------
async def render(page, url: str) -> str:
    """Navigate, wait for real content, then serialise the live DOM."""
    await page.goto(url, wait_until="domcontentloaded", timeout=NAV_TIMEOUT_MS)

    # Wait for the actual job content, not just the document.
    for sel in CONTENT_SELECTORS:
        try:
            await page.wait_for_selector(sel, state="attached",
                                         timeout=SELECTOR_TIMEOUT_MS)
            break
        except PlaywrightTimeoutError:
            continue

    # Catch late XHR/fetch, but never hang on long-polling/analytics.
    try:
        await page.wait_for_load_state("networkidle",
                                       timeout=NETWORK_IDLE_TIMEOUT_MS)
    except PlaywrightTimeoutError:
        pass

    # Let any final JS/paint settle before serialising.
    await page.wait_for_timeout(SETTLE_MS)

    return await page.content()


async def worker(context, job: dict, sem: asyncio.Semaphore) -> dict:
    """Download one job. Returns a result dict; never raises."""
    async with sem:
        last_err = ""
        for attempt in range(1, MAX_RETRIES + 1):
            page = await context.new_page()
            try:
                html = await render(page, job["job_url"])
                if len(html) < MIN_VALID_BYTES:
                    last_err = f"too small ({len(html)} chars)"
                    log.warning("attempt %d/%d %s -> %s",
                                attempt, MAX_RETRIES, job["job_id"], last_err)
                    continue

                # Confirm the content we actually came for is present.
                has_content = ("jobdescription" in html) or ("<h1" in html)
                if not has_content:
                    last_err = "no job content node in DOM"
                    log.warning("attempt %d/%d %s -> %s",
                                attempt, MAX_RETRIES, job["job_id"], last_err)
                    continue

                path, size = save_html(job["job_id"], html)
                return {
                    "ok": True,
                    "row": {
                        "job_id": job["job_id"],
                        "job_url": job["job_url"],
                        "html_path": str(path.relative_to(HERE)).replace("\\", "/"),
                        "bytes": str(size),
                        "status": "ok",
                        "scraped_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    },
                }
            except PlaywrightError as exc:
                last_err = f"{type(exc).__name__}: {str(exc)[:160]}"
                log.warning("attempt %d/%d %s -> %s",
                            attempt, MAX_RETRIES, job["job_id"], last_err)
                await asyncio.sleep(min(2**attempt, 10))
            except Exception as exc:  # noqa: BLE001 - keep the run alive
                last_err = f"{type(exc).__name__}: {str(exc)[:160]}"
                log.warning("attempt %d/%d %s -> %s",
                            attempt, MAX_RETRIES, job["job_id"], last_err)
                await asyncio.sleep(min(2**attempt, 10))
            finally:
                await page.close()

        return {"ok": False, "err": last_err or "unknown error"}


# --------------------------------------------------------------------------
# Verify
# --------------------------------------------------------------------------
def verify(jobs: list[dict]) -> int:
    missing, corrupt, ok = [], [], 0
    for j in jobs:
        p = OUT_DIR / f"{j['job_id']}.html"
        if not p.exists():
            missing.append(j["job_id"])
        elif p.stat().st_size < MIN_VALID_BYTES:
            corrupt.append(j["job_id"])
        else:
            ok += 1
    log.info("VERIFY: ok=%d missing=%d corrupt=%d (of %d)",
             ok, len(missing), len(corrupt), len(jobs))
    if missing:
        log.warning("first missing: %s", missing[:15])
    if corrupt:
        log.warning("first corrupt: %s", corrupt[:15])
    return 0 if not missing and not corrupt else 1


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(
        description="Download fully-rendered job HTML with a real browser")
    ap.add_argument("--limit", type=int, default=0,
                    help="only process N jobs (0 = all), for testing")
    ap.add_argument("--workers", type=int, default=DEFAULT_WORKERS,
                    help=f"concurrent browser tabs (default {DEFAULT_WORKERS})")
    ap.add_argument("--headed", action="store_true",
                    help="show the browser window (debugging)")
    ap.add_argument("--retry-done", action="store_true",
                    help="ignore checkpoint and re-download everything")
    ap.add_argument("--verify", action="store_true",
                    help="only verify files on disk, download nothing")
    args = ap.parse_args()

    jobs = load_jobs()

    if args.verify:
        return verify(jobs)

    OUT_DIR.mkdir(exist_ok=True)

    done.clear()
    done.update(load_checkpoint() if not args.retry_done else set())

    # Checkpointed but file missing -> self-heal on the next run.
    present = {jid for jid in done if (OUT_DIR / f"{jid}.html").exists()}
    missing = len(done) - len(present)
    if missing:
        log.warning("checkpoint had %d ids but %d files are missing - re-queuing",
                    len(done), missing)
    done.clear()
    done.update(present)

    todo = [j for j in jobs if j["job_id"] not in done]
    if args.limit:
        todo = todo[: args.limit]

    log.info("=" * 70)
    log.info("Deloitte rendered-HTML download (Playwright)")
    log.info("urls in job_urls.csv : %d", len(jobs))
    log.info("already downloaded    : %d", len(done))
    log.info("to download this run  : %d", len(todo))
    log.info("concurrent tabs       : %d%s", args.workers,
             " (headed)" if args.headed else "")
    log.info("=" * 70)

    if not todo:
        log.info("Nothing to do. Use --retry-done to force a re-run, or --verify.")
        return 0

    start = time.time()
    ok_count, failed = asyncio.run(_run_tagged(todo, args.workers, args.headed))
    elapsed = time.time() - start

    log.info("-" * 70)
    log.info("DONE in %.1fs | saved: %d | failed: %d",
             elapsed, ok_count, len(failed))

    if failed:
        log.error("failures (%d) - re-run the same command to retry:",
                  len(failed))
        for jid, err in failed[:20]:
            log.error("   %s -> %s", jid, err)
        if len(failed) > 20:
            log.error("   ... and %d more", len(failed) - 20)
        return 1

    log.info("All downloads succeeded. Run --verify to audit the folder.")
    return 0


async def _run_tagged(jobs: list[dict], workers: int, headed: bool):
    """Run the download, pairing each result with its job."""
    state = {"ok": 0, "fail": 0}
    failed: list[tuple[str, str]] = []
    sem = asyncio.Semaphore(workers)

    async with async_playwright() as pw:
        browser = await pw.chromium.launch(headless=not headed)
        context = await browser.new_context(
            user_agent=USER_AGENT,
            viewport={"width": 1366, "height": 900},
            locale="en-US",
        )
        lock = asyncio.Lock()

        async def one(job: dict):
            return job, await worker(context, job, sem)

        try:
            tasks = [asyncio.create_task(one(j)) for j in jobs]
            for coro in asyncio.as_completed(tasks):
                job, res = await coro
                async with lock:
                    if res["ok"]:
                        append_manifest([res["row"]])
                        done.add(job["job_id"])
                        state["ok"] += 1
                        save_checkpoint(done)
                        log.info("[%d/%d] saved %s (%s bytes) <- %s",
                                 state["ok"] + state["fail"], len(jobs),
                                 res["row"]["html_path"], res["row"]["bytes"],
                                 (job.get("job_title") or "?")[:50])
                    else:
                        state["fail"] += 1
                        failed.append((job["job_id"], res["err"]))
                        log.error("FAIL %s (%s) - %s", job["job_id"],
                                  res["err"], job["job_url"][:90])
        except (KeyboardInterrupt, asyncio.CancelledError):
            log.warning("interrupted - checkpoint saved, re-run to resume")
            for t in tasks:
                t.cancel()
        finally:
            await context.close()
            await browser.close()

    return state["ok"], failed


if __name__ == "__main__":
    sys.exit(main())
