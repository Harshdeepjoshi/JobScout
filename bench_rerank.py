"""
bench_rerank.py - find the fastest batch size / max_length for scoring jobs.

Read-only: loads Qwen3-Reranker-0.6B, scores 120 real jobs from markdown/,
and reports steady-state throughput projected to the full 2,319-job corpus.

Run:
    python bench_rerank.py

What to read from the output
----------------------------
  -> 2319 jobs = X min   ... the number that matters (projected full-run time)
  peakVRAM=...GB         ... must stay under your GPU's 7.93 GB; "OOM" = too big
  pair token lengths     ... if max is well under 4096, max_length can be cut
"""
import re
import sys
import time
from pathlib import Path

PROJ = Path(__file__).resolve().parent
sys.stdout.reconfigure(encoding="utf-8")

import torch
from pypdf import PdfReader
from sentence_transformers import CrossEncoder

MODEL = str(PROJ / "models" / "Qwen3-Reranker-0.6B")
MD_DIR = PROJ / "markdown"
N_PAIRS = 120
FULL_CORPUS = 2319


def load_resume() -> str:
    pdfs = sorted(PROJ.glob("*resume*.pdf")) + sorted(PROJ.glob("*cv*.pdf"))
    if not pdfs:
        sys.exit("No resume PDF found in " + str(PROJ))
    text = "\n".join((p.extract_text() or "") for p in PdfReader(str(pdfs[0])).pages)
    text = re.sub(r"[ \t]+", " ", text).strip()
    if not text:
        sys.exit(f"Could not extract text from {pdfs[0].name}")
    print(f"resume : {len(text):,} chars  ({pdfs[0].name})")
    return text


def body_of(p: Path) -> str:
    """Markdown body without the YAML front matter (that part is noise)."""
    t = p.read_text(encoding="utf-8", errors="replace")
    return t.split("---", 2)[-1] if t.startswith("---") else t


def main() -> int:
    if not torch.cuda.is_available():
        print("WARNING: no CUDA GPU - benchmark will be CPU-only and very slow")
    else:
        print(f"gpu    : {torch.cuda.get_device_name(0)}  "
              f"({torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB)")

    if not Path(MODEL).exists():
        sys.exit(f"Model not found: {MODEL}")

    resume = load_resume()

    if not MD_DIR.exists():
        sys.exit(f"{MD_DIR} not found - run script_5_extract_markdown.py first")

    files = sorted(MD_DIR.glob("*.md"))[:N_PAIRS]
    if not files:
        sys.exit(f"No .md files in {MD_DIR}")
    print(f"jobs   : {len(files)} sampled of {FULL_CORPUS}")

    print("\nloading model ...")
    t0 = time.perf_counter()
    model = CrossEncoder(MODEL, device="cuda", max_length=4096,
                         trust_remote_code=True)
    print(f"loaded in {time.perf_counter() - t0:.2f}s | device={model.model.device} "
          f"| dtype={next(model.model.parameters()).dtype}")

    pairs = [(resume, body_of(p)) for p in files]

    # --- how long are the sequences really? ------------------------------
    try:
        tok = model.tokenizer
        lens = sorted(
            len(tok.encode(a, add_special_tokens=False)) +
            len(tok.encode(b, add_special_tokens=False))
            for a, b in pairs[:30]
        )
        print(f"pair token lengths: min={lens[0]} "
              f"median={lens[len(lens) // 2]} max={lens[-1]}")
        print("  (if max << 4096, the max_length sweep below should show a gain)")
    except Exception as exc:                                    # noqa: BLE001
        print(f"token count skipped: {type(exc).__name__}: {exc}")

    # --- warmup so the first timed batch is not CUDA-startup-dominated ---
    print("\nwarming up ...")
    _ = model.predict(pairs[:8], batch_size=8, show_progress_bar=False)
    torch.cuda.synchronize()

    # --- batch size sweep ----------------------------------------------
    print("\n--- batch size sweep (steady state) ---")
    print(f"  {'batch':<7}{'time':>8}{'pairs/s':>10}{'2319 jobs':>12}{'peakVRAM':>10}")
    best_rate, best_bs = 0.0, None
    for bs in (8, 16, 32, 64):
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        try:
            model.predict(pairs, batch_size=bs, show_progress_bar=False)
            torch.cuda.synchronize()
        except torch.cuda.OutOfMemoryError:
            print(f"  {bs:<7}{'OOM':>8}   (too big for this GPU)")
            torch.cuda.empty_cache()
            break
        dt = time.perf_counter() - t0
        rate = len(pairs) / dt
        vram = torch.cuda.max_memory_allocated() / 1024**3
        print(f"  {bs:<7}{dt:>7.2f}s{rate:>10.1f}"
              f"{FULL_CORPUS / rate / 60:>11.1f}m{vram:>9.2f}G")
        if rate > best_rate:
            best_rate, best_bs = rate, bs

    if best_bs is None:
        return 1

    # --- max_length sweep at the winning batch size ---------------------
    print(f"\n--- max_length sweep at batch={best_bs} ---")
    print(f"  {'max_len':<9}{'time':>8}{'pairs/s':>10}{'2319 jobs':>12}")
    original = model.max_length
    for ml in (4096, 3072, 2048, 1536):
        model.max_length = ml
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        try:
            model.predict(pairs, batch_size=best_bs, show_progress_bar=False)
            torch.cuda.synchronize()
        except torch.cuda.OutOfMemoryError:
            print(f"  {ml:<9}{'OOM':>8}")
            torch.cuda.empty_cache()
            continue
        dt = time.perf_counter() - t0
        rate = len(pairs) / dt
        print(f"  {ml:<9}{dt:>7.2f}s{rate:>10.1f}"
              f"{FULL_CORPUS / rate / 60:>11.1f}m")
    model.max_length = original

    print("\n" + "=" * 62)
    print(f"RECOMMENDATION: batch_size={best_bs}, "
          f"throughput={best_rate:.1f} pairs/s, "
          f"full run ~{FULL_CORPUS / best_rate / 60:.1f} min")
    print("Use these in script_6_score_jobs.py:")
    print(f"    python script_6_score_jobs.py --batch-size {best_bs}")
    print("=" * 62)
    return 0


if __name__ == "__main__":
    sys.exit(main())
