#!/usr/bin/env python3
"""
Script 6 - Rank every job posting against your resume.

Uses Qwen3-Reranker-0.6B (local, GPU) to score how well each of the 2,319
downloaded jobs matches your resume, then exports a ranked CSV plus a
shortlist of Markdown files.

Pipeline
--------
  1. resume    PDF -> resume.txt (cached)
  2. jobs      markdown/{job_id}.md -> title + body (YAML front matter stripped)
  3. score     CrossEncoder(resume, job) over EVERY job - no pre-filter, so
               keyword rules can never silently drop a good match
  4. annotate  experience requirement -> exp_years / exp_bucket
               role family -> swe / devops_cloud / data_ml / qa / other_tech / non_tech
  5. gate      default keeps fresher + 0-2y + unspecified (tunable --max-years)
  6. export    job_scores.csv (all jobs, sorted by score)
               shortlist/  top-N Markdown copies of the best matches

Why an experience gate at all
-----------------------------
Deloitte India job TITLES are grades, not seniority: "Associate ->
Assistant Manager -> Manager", "Senior Consultant". Filtering on the title
would wrongly discard 95.9% of the corpus. Seniority only appears in the
body text ("Experience: 4-8 Years"), so that is where it is read from.

Recoverability (same design as scripts 1-5)
-------------------------------------------
- scores_checkpoint.json records every job_id already scored.
- Scores are flushed every CHUNK jobs, so Ctrl-C costs at most one chunk.
- job_scores.csv and shortlist/ are written atomically (.part -> rename).
- Re-running skips already-scored jobs; --retry-done rescores everything.

Usage
-----
    python script_6_score_jobs.py                  # score everything, then export
    python script_6_score_jobs.py --limit 50       # smoke test
    python script_6_score_jobs.py --status         # scoring progress
    python script_6_score_jobs.py --verify         # check outputs
    python script_6_score_jobs.py --top 30         # shortlist size
    python script_6_score_jobs.py --max-years 3    # looser experience gate
    python script_6_score_jobs.py --retry-done     # rescore everything
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import logging
import re
import sys
import time
from pathlib import Path

# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
MD_DIR = HERE / "markdown"
MODEL_DIR = HERE / "models" / "Qwen3-Reranker-0.6B"
JOBS_CSV = HERE / "job_urls.csv"
MANIFEST_CSV = HERE / "markdown_manifest.csv"
RESUME_TXT = HERE / "resume.txt"
SCORES_CSV = HERE / "job_scores.csv"
SHORTLIST_DIR = HERE / "shortlist"
CHECKPOINT = HERE / "scores_checkpoint.json"
LOG_FILE = HERE / "score_jobs.log"

CHUNK = 100                 # jobs per checkpoint flush
DEFAULT_BATCH = 8           # measured by bench_rerank.py (bigger = slower here)
DEFAULT_MAX_LENGTH = 4096   # observed real max is ~2124 tokens; this only caps
DEFAULT_TOP = 50
DEFAULT_MAX_YEARS = 2       # gate keeps fresher / 0-2y / unspecified

SCORE_FIELDS = [
    "rank", "score", "gate_pass", "exp_years", "exp_bucket", "role_family",
    "job_id", "title", "location", "date_posted", "apply_url", "md_path",
    "body_chars", "headings",
]

log = logging.getLogger("score_jobs")
log.addHandler(logging.NullHandler())


def setup_logging() -> None:
    log.setLevel(logging.DEBUG)
    log.handlers.clear()
    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-7s | %(message)s", "%Y-%m-%d %H:%M:%S"
    )
    fh = logging.FileHandler(LOG_FILE, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    log.addHandler(fh)
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    log.addHandler(ch)


# --------------------------------------------------------------------------
# Text helpers
# --------------------------------------------------------------------------
def norm_space(s: str) -> str:
    s = (s or "").replace("\xa0", " ").replace("\u200b", "")
    return re.sub(r"\s+", " ", s).strip()


def split_front_matter(text: str) -> tuple[dict[str, str], str]:
    """Split the YAML block script_5 wrote. Returns (meta, body)."""
    if not text.startswith("---"):
        return {}, text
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
# Experience extraction
# --------------------------------------------------------------------------
# "0-2 years" / "1 to 2 years" / "5+ years" / "3 years" / "8 years of experience"
_YEAR = re.compile(
    r"(\d{1,2})\s*(?:[-\u2013\u2014]|to)\s*(\d{1,2})\s*(?:years?|yrs?)"
    r"|(\d{1,2})\s*\+\s*(?:years?|yrs?)"
    r"|(\d{1,2})\s*(?:years?|yrs?)",
    re.I,
)
_FRESHER = re.compile(
    r"\bfresher|\bfreshers|fresh\s+graduate|entry[\s\-]?level"
    r"|no\s+prior\s+experience|immediate\s+joiner",
    re.I,
)
_LABELLED = re.compile(r"experience|\bexp\b|years?\s+of|\byrs?\b", re.I)


def parse_experience(text: str) -> tuple[int | None, str]:
    """Return (max_years_required, bucket).

    bucket: fresher | 0-2y | 3y | 4-5y | 6y+ | unspecified

    Preference order: the first year figure that sits in an "experience"
    context (usually the header line), else the first year figure anywhere.
    The UPPER bound of a range is used, so "2-4 years" counts as 4 - a job
    asking 2-4 is not a 1-2 year job.
    """
    labelled: tuple[int, int] | None = None
    first: tuple[int, int] | None = None

    for m in _YEAR.finditer(text):
        if m.group(1) is not None and m.group(2) is not None:
            a, b = int(m.group(1)), int(m.group(2))
        elif m.group(3) is not None:
            a = b = int(m.group(3))
        else:
            a = b = int(m.group(4))
        if a > 30 or b > 30:              # "2026 years" / dates, not experience
            continue
        lo, hi = min(a, b), max(a, b)
        if first is None:
            first = (lo, hi)
        if labelled is None:
            ctx = text[max(0, m.start() - 80):m.start()]
            if _LABELLED.search(ctx):
                labelled = (lo, hi)

    pick = labelled or first
    years = pick[1] if pick else None

    if _FRESHER.search(text) and (years is None or years <= 2):
        return 0, "fresher"
    if years is None:
        return None, "unspecified"
    if years <= 2:
        return years, "0-2y"
    if years == 3:
        return years, "3y"
    if years <= 5:
        return years, "4-5y"
    return years, "6y+"


# --------------------------------------------------------------------------
# Role family tagging (informational - not used as a gate)
# --------------------------------------------------------------------------
# The TITLE is authoritative. Deloitte titles are "Grade | Skill | City |
# Domain", so the skill segment is what identifies the family.
#
# The first version tagged on title+body, which let incidental body mentions
# hijack the result:
#     "Java Backend Developer"        -> devops_cloud   (body said "cloud")
#     "Full Stack - Java + React"     -> data_ml        (body said "data")
#     "Senior Associate | DevOps"     -> qa             (body said "QA")
# Measured on the 488 titles carrying an obvious signal: 46% were mis-tagged.
# The body is now consulted only when the title carries no signal at all.
_QA = re.compile(
    r"\bqa\b|\bsdet\b|test automation|testing automation|quality assurance"
    r"|quality automation|quality engineer|automation tester|test engineer", re.I)
_DATA = re.compile(
    r"data engineer|data scientist|machine learning|\bml\b|deep learning"
    r"|analytics|\betl\b|\bspark\b|power bi|tableau|databricks|\bdbt\b"
    r"|data warehouse|data platform", re.I)
# strong, unambiguous development signals - safe in a title AND a body
_SWE_CORE = re.compile(
    r"full[\s\-]*stack|back[\s\-]*end|front[\s\-]*end|\bjava\b|\bpython\b"
    r"|\breact\b|\bnode\b|\.net|\bkotlin\b|angular|springboot|spring boot"
    r"|microservices|\bapi\b|golang|\bgo\b|\bphp\b|\bruby\b|\bscala\b"
    r"|software engineer|application developer|mobile|android|\bios\b"
    r"|programming|\buis?\b|vue\b|flutter", re.I)
# weak words: fine in a title, far too noisy inside a whole job description
_SWE_GENERIC = re.compile(r"\bdeveloper\b|\bprogrammer\b|\bsde\b", re.I)
_SECURITY = re.compile(
    r"\bcyber\b|security|threat intelligence|\bgrc\b|penetration", re.I)
_DEVOPS = re.compile(
    r"\bdevops\b|\bsre\b|\baws\b|\bazure\b|kubernetes|terraform|\bcloud\b"
    r"|infrastructure|\boci\b|site reliability|hybrid cloud|platform engineer"
    r"|ci/cd", re.I)
_OTHER_TECH = re.compile(
    r"engineer|technical|\btech\b|abap|architect|sap btp|integration", re.I)
# NB: no bare "consulting"/"advisory" here - at Deloitte those words appear
# in nearly every title and would swallow genuine technical roles.
_NON_TECH = re.compile(
    r"\bsap\b|\btax\b|\baudit\b|actuarial|\bhr\b|human resources|marketing"
    r"|finance|accounting|strategy|compliance|\brisk\b|recruitment"
    r"|\btalent\b|anaplan|legal|\bbanking\b|insurance", re.I)


def tag_role_family(text: str) -> str:
    title, _sep, body = text.partition("\n")

    # 1) title first, allowing weak words
    for pat, name in ((_QA, "qa"), (_DATA, "data_ml"), (_SWE_CORE, "swe"),
                      (_SWE_GENERIC, "swe"), (_SECURITY, "other_tech"),
                      (_DEVOPS, "devops_cloud"), (_NON_TECH, "non_tech"),
                      (_OTHER_TECH, "other_tech")):
        if pat.search(title):
            return name

    # 2) body fallback - strong signals only, so "we work with developers"
    #    or "the cloud team" cannot promote an unrelated role
    for pat, name in ((_QA, "qa"), (_DATA, "data_ml"), (_SWE_CORE, "swe"),
                      (_SECURITY, "other_tech"), (_DEVOPS, "devops_cloud"),
                      (_NON_TECH, "non_tech"), (_OTHER_TECH, "other_tech")):
        if pat.search(body):
            return name
    return "unknown"


# --------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------
def load_resume(force: bool = False) -> str:
    """PDF -> plain text, cached in resume.txt so the PDF is read once."""
    if RESUME_TXT.exists() and not force:
        cached = RESUME_TXT.read_text(encoding="utf-8", errors="replace")
        if cached.strip():
            return cached

    pdfs = sorted(HERE.glob("*resume*.pdf")) + sorted(HERE.glob("*cv*.pdf"))
    if not pdfs:
        sys.exit(f"ERROR: no resume PDF found in {HERE}")
    try:
        from pypdf import PdfReader
    except ImportError:
        sys.exit("ERROR: pypdf is required - pip install pypdf")

    text = "\n".join(
        (p.extract_text() or "") for p in PdfReader(str(pdfs[0])).pages
    )
    text = norm_space(text) if False else re.sub(r"[ \t]+", " ", text)
    if len(text) < 100:
        sys.exit(f"ERROR: extracted only {len(text)} chars from {pdfs[0].name}")

    tmp = RESUME_TXT.with_suffix(".txt.part")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(RESUME_TXT)
    log.info("resume extracted: %s (%d chars)", pdfs[0].name, len(text))
    return text


def load_jobs() -> list[dict]:
    """Read markdown/*.md plus job_urls.csv (for the real apply URL)."""
    if not MD_DIR.exists():
        sys.exit(f"ERROR: {MD_DIR} not found - run script_5 first")

    urls: dict[str, str] = {}
    if JOBS_CSV.exists():
        with JOBS_CSV.open("r", encoding="utf-8-sig", newline="") as fh:
            for r in csv.DictReader(fh):
                if r.get("job_id") and r.get("job_url"):
                    # job_urls.csv was written straight from HTML attributes,
                    # so 1,315 of 2,319 URLs still carry &amp; which would
                    # produce broken links if not unescaped here.
                    urls[r["job_id"]] = html.unescape(r["job_url"]).strip()

    jobs: list[dict] = []
    for p in sorted(MD_DIR.glob("*.md")):
        try:
            raw = p.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            log.warning("cannot read %s: %s", p.name, exc)
            continue
        meta, body = split_front_matter(raw)
        title = meta.get("title") or ""
        if not title:
            m = re.search(r"(?m)^#\s+(.*)$", body)
            title = m.group(1).strip() if m else p.stem

        jobs.append({
            "job_id": meta.get("job_id") or p.stem,
            "title": title,
            "location": meta.get("location_header")
                        or meta.get("posted_location") or "",
            "date_posted": meta.get("date_posted", ""),
            "apply_url": urls.get(p.stem, ""),
            "md_path": f"markdown/{p.name}",
            "body_chars": len(body),
            "headings": len(re.findall(r"(?m)^## ", body)),
            # what the reranker actually sees
            "text": f"{title}\n{body}",
            "body": body,
        })
    return jobs


# --------------------------------------------------------------------------
# Checkpoint
# --------------------------------------------------------------------------
def load_scores() -> dict[str, float]:
    if not CHECKPOINT.exists():
        return {}
    try:
        data = json.loads(CHECKPOINT.read_text(encoding="utf-8"))
        return {str(k): float(v) for k, v in data.get("scores", {}).items()}
    except (json.JSONDecodeError, OSError, TypeError, ValueError) as exc:
        log.warning("score checkpoint unreadable (%s) - starting fresh", exc)
        return {}


def save_scores(scores: dict[str, float]) -> bool:
    payload = json.dumps(
        {"scores": scores, "updated": time.strftime("%Y-%m-%dT%H:%M:%S")},
        ensure_ascii=False,
    )
    tmp = CHECKPOINT.with_suffix(".json.tmp")
    for attempt in range(5):
        try:
            tmp.write_text(payload, encoding="utf-8")
            tmp.replace(CHECKPOINT)
            return True
        except OSError as exc:
            if attempt == 4:
                log.warning("checkpoint not saved (%s: %s)", type(exc).__name__,
                            exc)
                try:
                    tmp.unlink()
                except OSError:
                    pass
                return False
            time.sleep(0.15 * (attempt + 1))
    return False


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------
def build_model(device: str, max_length: int):
    try:
        import torch
        from sentence_transformers import CrossEncoder
    except ImportError as exc:
        sys.exit(f"ERROR: missing dependency ({exc}) - "
                 "pip install sentence-transformers torch")

    if not MODEL_DIR.exists():
        sys.exit(f"ERROR: model not found at {MODEL_DIR}")

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        log.warning("CUDA requested but unavailable - falling back to CPU")
        device = "cpu"

    log.info("loading model from %s (device=%s, max_length=%d) ...",
             MODEL_DIR.name, device, max_length)
    t0 = time.perf_counter()
    model = CrossEncoder(str(MODEL_DIR), device=device,
                         max_length=max_length, trust_remote_code=True)
    log.info("model loaded in %.2fs", time.perf_counter() - t0)
    if device == "cuda":
        log.info("gpu: %s", torch.cuda.get_device_name(0))
    return model


def score_jobs(model, resume: str, jobs: list[dict], scores: dict[str, float],
               batch_size: int, limit: int, device: str) -> tuple[dict, int]:
    """Score every job not already in `scores`. Resumable by chunk."""
    todo = [j for j in jobs if j["job_id"] not in scores]
    if limit:
        todo = todo[:limit]

    if not todo:
        return scores, 0

    log.info("to score now: %d  (already scored: %d)", len(todo), len(scores))
    start = time.time()
    done = 0
    bs = batch_size

    for i in range(0, len(todo), CHUNK):
        chunk = todo[i:i + CHUNK]
        pairs = [(resume, j["text"]) for j in chunk]

        while True:
            try:
                t0 = time.perf_counter()
                out = model.predict(pairs, batch_size=bs,
                                    show_progress_bar=False)
                break
            except Exception as exc:                       # noqa: BLE001
                # CUDA OOM - halve the batch and retry this chunk
                if "out of memory" in str(exc).lower() and bs > 1:
                    bs = max(1, bs // 2)
                    log.warning("OOM - retrying chunk with batch_size=%d", bs)
                    try:
                        import torch
                        torch.cuda.empty_cache()
                    except Exception:                      # noqa: BLE001
                        pass
                    continue
                raise

        elapsed = time.perf_counter() - t0
        for j, s in zip(chunk, out):
            scores[j["job_id"]] = float(s)
        done += len(chunk)

        save_scores(scores)
        rate = done / max(time.time() - start, 1e-9)
        eta = (len(todo) - done) / max(rate, 1e-9)
        log.info("[%d/%d] chunk scored in %.1fs | %.1f jobs/s | ETA %.0fs",
                 done, len(todo), elapsed, rate, eta)

    log.info("scored %d jobs in %.1fs", done, time.time() - start)
    return scores, done


# --------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------
def gate_pass(bucket: str, max_years: int) -> bool:
    if bucket in ("fresher", "0-2y", "unspecified"):
        return True
    if bucket == "3y":
        return max_years >= 3
    return False


def build_rows(jobs: list[dict], scores: dict[str, float],
               max_years: int) -> list[dict]:
    rows: list[dict] = []
    for j in jobs:
        s = scores.get(j["job_id"])
        if s is None:
            continue
        years, bucket = parse_experience(j["body"])
        family = tag_role_family(f"{j['title']}\n{j['body']}")
        rows.append({
            "job_id": j["job_id"],
            "score": round(s, 5),
            "gate_pass": "yes" if gate_pass(bucket, max_years) else "no",
            "exp_years": "" if years is None else years,
            "exp_bucket": bucket,
            "role_family": family,
            "title": j["title"],
            "location": j["location"],
            "date_posted": j["date_posted"],
            "apply_url": j["apply_url"],
            "md_path": j["md_path"],
            "body_chars": j["body_chars"],
            "headings": j["headings"],
        })

    rows.sort(key=lambda r: r["score"], reverse=True)
    for i, r in enumerate(rows, 1):
        r["rank"] = i
    return rows


def write_csv(rows: list[dict]) -> bool:
    tmp = SCORES_CSV.with_suffix(".csv.tmp")
    for attempt in range(5):
        try:
            with tmp.open("w", encoding="utf-8", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=SCORE_FIELDS)
                w.writeheader()
                for r in rows:
                    w.writerow({k: r.get(k, "") for k in SCORE_FIELDS})
            tmp.replace(SCORES_CSV)
            return True
        except OSError as exc:
            if attempt == 4:
                log.error("could not write %s (%s: %s)", SCORES_CSV.name,
                          type(exc).__name__, exc)
                try:
                    tmp.unlink()
                except OSError:
                    pass
                return False
            time.sleep(0.15 * (attempt + 1))
    return False


def write_shortlist(rows: list[dict], top: int) -> int:
    """Copy the top-N gate-passing Markdown files into shortlist/."""
    picks = [r for r in rows if r["gate_pass"] == "yes"][:top]
    SHORTLIST_DIR.mkdir(exist_ok=True)

    # clear previous shortlist so a re-run cannot leave stale entries
    for old in SHORTLIST_DIR.glob("*.md"):
        try:
            old.unlink()
        except OSError:
            pass

    copied = 0
    for r in picks:
        src = HERE / r["md_path"]
        if not src.exists():
            continue
        dst = SHORTLIST_DIR / f"{r['rank']:03d}_{r['job_id']}.md"
        try:
            tmp = dst.with_suffix(".md.part")
            tmp.write_bytes(src.read_bytes())
            tmp.replace(dst)
            copied += 1
        except OSError as exc:
            log.warning("could not copy %s: %s", r["job_id"], exc)
    return copied


def print_report(rows: list[dict], top: int) -> None:
    total = len(rows)
    if not total:
        log.error("no scored jobs to report")
        return

    passing = [r for r in rows if r["gate_pass"] == "yes"]

    log.info("=" * 78)
    log.info("RESULTS (%d jobs scored)", total)
    log.info("=" * 78)

    buckets: dict[str, int] = {}
    families: dict[str, int] = {}
    for r in rows:
        buckets[r["exp_bucket"]] = buckets.get(r["exp_bucket"], 0) + 1
        families[r["role_family"]] = families.get(r["role_family"], 0) + 1

    log.info("experience buckets:")
    for k in ("fresher", "0-2y", "unspecified", "3y", "4-5y", "6y+"):
        if k in buckets:
            log.info("   %-13s %5d  (%.1f%%)", k, buckets[k],
                     100.0 * buckets[k] / total)
    log.info("role families:")
    for k, v in sorted(families.items(), key=lambda x: -x[1]):
        log.info("   %-13s %5d  (%.1f%%)", k, v, 100.0 * v / total)

    log.info("-" * 78)
    log.info("passing experience gate : %d  (%.1f%%)",
             len(passing), 100.0 * len(passing) / total)
    log.info("output                  : %s", SCORES_CSV)
    log.info("shortlist               : %s (%d files, top %d)",
             SHORTLIST_DIR, min(len(passing), top), top)
    log.info("-" * 78)
    log.info("TOP %d MATCHES", min(top, len(passing)))
    for r in passing[:top]:
        log.info("  %3d. %+8.3f  [%-9s %-6s] %s",
                 r["rank"], r["score"], r["exp_bucket"], r["role_family"],
                 r["title"][:64])
    log.info("=" * 78)


# --------------------------------------------------------------------------
# --verify / --status
# --------------------------------------------------------------------------
def cmd_verify(jobs: list[dict]) -> int:
    if not SCORES_CSV.exists():
        log.error("%s not found - run the scoring first", SCORES_CSV)
        return 2
    with SCORES_CSV.open("r", encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    missing = [j["job_id"] for j in jobs
               if not (HERE / j["md_path"]).exists()]
    unscored = len(jobs) - len(rows)
    log.info("VERIFY: csv rows=%d  expected=%d  missing_md=%d",
             len(rows), len(jobs), len(missing))
    if unscored:
        log.warning("%d jobs not yet scored", unscored)
    if missing:
        log.warning("first missing md: %s", missing[:10])
    return 0 if unscored == 0 and not missing else 1


def cmd_status(jobs: list[dict]) -> int:
    scores = load_scores()
    total = len(jobs)
    have = sum(1 for j in jobs if j["job_id"] in scores)
    log.info("=" * 70)
    log.info("scoring status")
    log.info("  jobs known   : %d", total)
    log.info("  scored       : %d  (%.1f%%)", have, 100.0 * have / total)
    log.info("  remaining    : %d", total - have)
    if scores:
        vals = sorted(scores.values())
        log.info("  score range  : %.3f .. %.3f  (median %.3f)",
                 vals[0], vals[-1], vals[len(vals) // 2])
    if SCORES_CSV.exists():
        with SCORES_CSV.open("r", encoding="utf-8-sig", newline="") as fh:
            n = sum(1 for _ in csv.DictReader(fh))
        log.info("  csv rows     : %d  (%s)", n, SCORES_CSV.name)
    else:
        log.info("  csv rows     : not written yet")
    log.info("=" * 70)
    return 0


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(
        description="Rank Deloitte job postings against your resume")
    ap.add_argument("--limit", type=int, default=0,
                    help="only score N jobs (0 = all), for testing")
    ap.add_argument("--batch-size", type=int, default=DEFAULT_BATCH,
                    help=f"GPU batch size (default {DEFAULT_BATCH}; bench_rerank.py "
                         "showed bigger batches are SLOWER here)")
    ap.add_argument("--max-length", type=int, default=DEFAULT_MAX_LENGTH,
                    help=f"tokenizer truncation cap (default {DEFAULT_MAX_LENGTH})")
    ap.add_argument("--top", type=int, default=DEFAULT_TOP,
                    help=f"shortlist size (default {DEFAULT_TOP})")
    ap.add_argument("--max-years", type=int, default=DEFAULT_MAX_YEARS,
                    help="experience gate: keep jobs needing <= this many "
                         f"years, plus unspecified (default {DEFAULT_MAX_YEARS})")
    ap.add_argument("--device", default="auto",
                    choices=["auto", "cuda", "cpu"], help="inference device")
    ap.add_argument("--retry-done", action="store_true",
                    help="ignore score checkpoint and rescore everything")
    ap.add_argument("--fresh-resume", action="store_true",
                    help="re-extract resume.txt from the PDF")
    ap.add_argument("--verify", action="store_true",
                    help="check outputs, then exit")
    ap.add_argument("--status", action="store_true",
                    help="print scoring progress, then exit")
    ap.add_argument("--no-shortlist", action="store_true",
                    help="skip writing shortlist/")
    args = ap.parse_args()

    setup_logging()

    jobs = load_jobs()
    if not jobs:
        log.error("no jobs found - run script_5_extract_markdown.py first")
        return 2

    if args.status:
        return cmd_status(jobs)
    if args.verify:
        return cmd_verify(jobs)

    resume = load_resume(force=args.fresh_resume)
    scores: dict[str, float] = {} if args.retry_done else load_scores()

    # drop checkpoint entries whose .md disappeared
    known = {j["job_id"] for j in jobs}
    stale = [k for k in scores if k not in known]
    if stale:
        log.warning("dropping %d checkpoint ids with no markdown file",
                    len(stale))
        for k in stale:
            scores.pop(k, None)

    log.info("=" * 78)
    log.info("Job scoring - resume vs %d jobs", len(jobs))
    log.info("  resume        : %d chars", len(resume))
    log.info("  already scored: %d", len(scores))
    log.info("  batch size    : %d", args.batch_size)
    log.info("  max_length    : %d", args.max_length)
    log.info("  gate          : fresher / 0-%dy / unspecified" % args.max_years)
    log.info("  model         : %s", MODEL_DIR)
    log.info("=" * 78)

    model = build_model(args.device, args.max_length)
    scores, _ = score_jobs(model, resume, jobs, scores,
                           args.batch_size, args.limit, args.device)

    scored_jobs = [j for j in jobs if j["job_id"] in scores]
    rows = build_rows(scored_jobs, scores, args.max_years)

    if args.limit:
        log.info("--limit %d given: writing CSV for %d scored jobs "
                 "(run without --limit for the full export)",
                 args.limit, len(rows))

    if not write_csv(rows):
        return 1
    log.info("wrote %s (%d rows)", SCORES_CSV.name, len(rows))

    if not args.no_shortlist:
        n = write_shortlist(rows, args.top)
        log.info("wrote %d files to %s/", n, SHORTLIST_DIR.name)

    print_report(rows, args.top)

    remaining = len(jobs) - len(scores)
    if remaining:
        log.warning("%d jobs still unscored - re-run to continue", remaining)
        return 1
    log.info("All jobs scored.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        log.warning("interrupted - scores checkpointed, re-run to resume")
        sys.exit(130)
