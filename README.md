# Deloitte India Job Scraper & Local AI Resume Ranker

Scrapes **every** job posting from
[southasiacareers.deloitte.com](https://southasiacareers.deloitte.com/),
turns each one into clean Markdown, then ranks all of them against a resume
using a **locally-run** reranker model — so you can see exactly which roles
you can actually apply to.

> **Everything runs on your own machine.** The resume is read from a PDF on
> disk and never sent anywhere. No API keys, no cloud calls, no telemetry.

```
95 listing pages
      │  script_1
      ▼
 job_urls.csv ──────────────── 2,319 job URLs
      │  script_2                        │  script_3
      ▼                                 ▼
 jobs_details.csv               html_pages/*.html  (2,319)
                                         │  script_4  (audit)
                                         │  script_5
                                         ▼
                                 markdown/*.md      (2,319)
                                         │  script_6  ← Qwen3-Reranker-0.6B
                                         ▼
                                 job_scores.csv     (ranked, all 2,319)
                                         │  dashboard.py
                                         ▼
                                 dashboard.html     (single file, offline)
```

---

## Requirements

* **Python 3.10+** (developed on 3.14)
* ~2 GB free disk (the model is 1.2 GB; the scraped HTML/Markdown is ~10 MB)
* Optional: an NVIDIA GPU with CUDA for fast scoring. CPU works but is slow.

### Install dependencies

```bash
# 1. scraper + markdown extraction
pip install requests beautifulsoup4 lxml urllib3

# 2. resume PDF reading
pip install pypdf

# 3. the reranker (GPU build shown; see below for CPU-only)
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install transformers sentence-transformers numpy

# 4. OPTIONAL — only needed for script_3 / structure discovery
pip install playwright
playwright install chromium
```

**CPU-only** (no NVIDIA GPU) — replace step 3's first line with:

```bash
pip install torch
```

**Verified versions:**

| Package | Version |
|---|---|
| requests | 2.34.2 |
| beautifulsoup4 | 4.15.0 |
| lxml | 6.1.3 |
| pypdf | 6.19.0 |
| torch | 2.11.0+cu128 |
| transformers | 5.27.1 |
| sentence-transformers | 6.3.0 |
| playwright | 1.65.3 |

---

## Download the model

Script 6 needs a reranker model at `models/Qwen3-Reranker-0.6B/` (≈1.2 GB,
Apache-2.0).

```bash
pip install -U huggingface_hub
huggingface-cli download Qwen/Qwen3-Reranker-0.6B \
    --local-dir models/Qwen3-Reranker-0.6B
```

Or with Python:

```python
from huggingface_hub import snapshot_download
snapshot_download("Qwen/Qwen3-Reranker-0.6B",
                  local_dir="models/Qwen3-Reranker-0.6B")
```

Only scripts 6 and `bench_rerank.py` need it — you can scrape and extract
Markdown without it.

---

## Add your resume

Script 6 is the only step that needs it. **Put your resume PDF in the project
root** — the same folder that contains `script_6_score_jobs.py`:

```
your-project/
├── script_6_score_jobs.py
├── resume.pdf            ← put it here
├── markdown/
└── ...
```

### Naming

It does **not** have to be called `resume.pdf`. The script picks up the first
file matching either pattern:

```python
# script_6_score_jobs.py, line 267
pdfs = sorted(HERE.glob("*resume*.pdf")) + sorted(HERE.glob("*cv*.pdf"))
```

So any of these work:

| Filename | Found? |
|---|---|
| `resume.pdf` | ✅ |
| `Harshdeep_Joshi sde1 resume.pdf` | ✅ (contains "resume") |
| `my_cv_2026.pdf` | ✅ |
| `Harshdeep_Joshi.pdf` | ❌ — no `resume` or `cv` in the name |
| `cv_screening_notes.pdf` | ⚠️ matches — see below |

**Precedence:** every `*resume*.pdf` is tried before any `*cv*.pdf`, and
within each group the alphabetically first match wins. So a file named
`cv_screening_notes.pdf` sitting next to `my_resume.pdf` is harmless — but if
you *only* have oddly-named PDFs, the wrong one can be picked. Keep exactly
one obvious resume in the folder. Your chosen file is always printed in the
log as:

```
resume extracted: <filename> (3708 chars)
```

If no file matches, the script stops with:

```
ERROR: no resume PDF found in <project folder>
```

### After you change your resume

The extracted text is cached as **`resume.txt`** in the same folder, so the
PDF is only read once. If you edit or replace the PDF, either delete
`resume.txt` or re-extract with:

```bash
python script_6_score_jobs.py --fresh-resume
```

Because scores are checkpointed separately (`scores_checkpoint.json`), a
changed resume will **not** rescore anything by itself — add `--retry-done`
if you want the new resume to re-rank every job:

```bash
python script_6_score_jobs.py --fresh-resume --retry-done
```

### Tips

* Use a **text-based** PDF (exported from a Word/Google/LaTeX original).
  A scanned image PDF yields little or no text and the script will stop with
  `ERROR: extracted only N chars`.
* Aim for one page — it keeps each pair shorter and the run faster.
* `resume.pdf` and `resume.txt` are both **gitignored**, so your personal
  data never gets committed.

---

## Quick start

Run the scripts **in order**. Every one is checkpointed and safe to Ctrl-C
and re-run.

> **Before step 6:** drop your resume PDF into this folder — see
> [Add your resume](#add-your-resume).

```bash
python script_1_extract_urls.py          # → job_urls.csv
python script_2_extract_details.py       # → jobs_details.csv
python script_3_download_html.py         # → html_pages/ (needs Playwright)
python script_4_check_jobdisplay.py      # audit: find empty pages
python script_5_extract_markdown.py      # → markdown/  (8 workers)
python script_6_score_jobs.py            # → job_scores.csv  (~6 min on GPU)
python dashboard.py                      # → dashboard.html
```

Then open `dashboard.html` in any browser — double-click, no server needed.

---

## Scripts

### 1. `script_1_extract_urls.py` — listing → `job_urls.csv`

Builds every paginated listing URL, downloads it, and extracts job links.

| | |
|---|---|
| Output | `job_urls.csv` (`job_id`, `job_url`, `job_title`, `page_offset`, `listing_url`, `scraped_at`) |
| Checkpoint | `page_checkpoint.json` |
| Log | `extract_urls.log` |

```bash
python script_1_extract_urls.py                  # full run (95 pages)
python script_1_extract_urls.py --limit-pages 3  # smoke test
python script_1_extract_urls.py --retry-done     # ignore checkpoint, redo all
```

### 2. `script_2_extract_details.py` — `job_urls.csv` → `jobs_details.csv`

Reads the URLs from script 1 and extracts every field from each posting.

| | |
|---|---|
| Input | `job_urls.csv` |
| Output | `jobs_details.csv` |
| Checkpoint | `details_checkpoint.json` |
| Log | `extract_details.log` |

```bash
python script_2_extract_details.py                  # full run
python script_2_extract_details.py --limit 5        # smoke test
python script_2_extract_details.py --workers 12     # more concurrency
python script_2_extract_details.py --retry-done     # ignore checkpoint, redo all
```

### 3. `script_3_download_html.py` — raw HTML archive

Downloads the **entire page** for every job so parsing can be re-run offline
and improved later without re-hitting the site.

| | |
|---|---|
| Input | `job_urls.csv` |
| Output | `html_pages/{job_id}.html` — filename **is** the job id |
| Link | `html_manifest.csv` (`job_id`, `job_url`, `html_path`, `bytes`, `status`, `scraped_at`) |
| Checkpoint | `html_checkpoint.json` |
| Log | `download_html.log` |

```bash
python script_3_download_html.py                  # full run
python script_3_download_html.py --limit 5        # smoke test
python script_3_download_html.py --workers 12
python script_3_download_html.py --verify         # audit folder, downloads nothing
python script_3_download_html.py --retry-done     # re-download everything
```

The three files join on `job_id`:

```
job_urls.csv      job_id=50711244  job_url=.../50711244/
html_pages/       50711244.html
html_manifest.csv job_id=50711244  html_path=html_pages/50711244.html
```

Bytes are stored verbatim (no decoding), written to `.part` and atomically
renamed, so a crash can never leave a file that looks complete but isn't.

### 4. `script_4_check_jobdisplay.py` — HTML audit

For every file in `html_pages/`, checks that a `<div class="jobDisplay">`
exists **and** contains real content (an empty one means the job body never
rendered and that page should be re-downloaded before parsing).

```bash
python script_4_check_jobdisplay.py
python script_4_check_jobdisplay.py --limit 20          # sample first
python script_4_check_jobdisplay.py --min-chars 250     # stricter bar
python script_4_check_jobdisplay.py --verbose           # show every file
python script_4_check_jobdisplay.py --list-failed       # print bad ids
```

| | |
|---|---|
| Log | `jobdisplay_check.log` |

### 5. `script_5_extract_markdown.py` — HTML → Markdown

Reads `html_pages/{job_id}.html`, writes `markdown/{job_id}.md` plus
`markdown_manifest.csv`. This is the text the reranker actually consumes.

```bash
python script_5_extract_markdown.py                  # 8 workers (CPU-bound)
python script_5_extract_markdown.py --limit 10       # smoke test
python script_5_extract_markdown.py --workers 4      # fewer cores
python script_5_extract_markdown.py --verify         # audit only, extracts nothing
python script_5_extract_markdown.py --status         # progress
python script_5_extract_markdown.py --rebuild-manifest
python script_5_extract_markdown.py --retry-done
```

Each file contains YAML front matter, an `# H1` title, `## H2` headings and
nested bullet lists — **everything** inside `span.jobdescription`, in the
original order.

Verified output: **2,319 / 2,319 files, 100% of description words present in
order, 0 missing, 0 empty.**

### 6. `script_6_score_jobs.py` — rank every job against your resume

The interesting one. Loads the resume PDF, scores **all 2,319** jobs with the
reranker, applies an experience gate, and exports a ranked CSV plus a
shortlist.

| | |
|---|---|
| Input | `resume.txt` (auto-created from `*resume*.pdf`), `markdown/*.md` |
| Output | `job_scores.csv`, `shortlist/*.md` |
| Checkpoint | `scores_checkpoint.json` |
| Log | `score_jobs.log` |

```bash
python script_6_score_jobs.py                     # full run (~6 min on GPU)
python script_6_score_jobs.py --limit 20          # smoke test
python script_6_score_jobs.py --status            # scoring progress
python script_6_score_jobs.py --verify            # check outputs
python script_6_score_jobs.py --top 100           # shortlist size (default 50)
python script_6_score_jobs.py --max-years 3       # looser experience gate
python script_6_score_jobs.py --batch-size 8      # GPU batch (default 8)
python script_6_score_jobs.py --device cpu        # force CPU
python script_6_score_jobs.py --retry-done        # rescore everything
```

**Columns in `job_scores.csv`:**

| Column | Meaning |
|---|---|
| `rank` | 1 = best match across all 2,319 |
| `score` | raw reranker logit (roughly −14 … −2). **Only the order matters** — not a probability |
| `gate_pass` | `yes` if the experience requirement is fresher / 0–2 yrs / unspecified |
| `exp_years`, `exp_bucket` | requirement parsed from the job body (`fresher`, `0-2y`, `3y`, `4-5y`, `6y+`, `unspecified`) |
| `role_family` | `swe`, `devops_cloud`, `data_ml`, `qa`, `other_tech`, `non_tech`, `unknown` |
| `apply_url` | job page URL, ready to open |
| `md_path` | which Markdown file this came from |

### `dashboard.py` — one-file review dashboard

Renders the whole ranking as a single self-contained HTML page: charts,
filters, the full job description for any posting, and apply links. No
server, no CDN, no internet — it works from `file://`.

```bash
python dashboard.py                  # → dashboard.html (~9.4 MB)
python dashboard.py --verify         # check an existing build
python dashboard.py --limit 100      # small test build
python dashboard.py --no-docs        # metadata only (tiny file)
python dashboard.py --out other.html # custom output path
```

Requires `job_scores.csv` (script 6) and `markdown/` (script 5).

---

## How the ranking works

1. **No keyword pre-filter.** Every job is scored, so a keyword rule can
   never silently drop a good match.
2. **The pair** fed to the model is `(resume_text, job_title + job_body)`.
   `CrossEncoder.predict()` returns a raw logit — good for ordering, not for
   interpretation as a percentage.
3. **Experience gate.** Deloitte India job *titles* are grades
   (`Associate → Assistant Manager → Manager`, `Senior Consultant`), not
   seniority — 95.9% contain senior/lead/manager words. Filtering on the
   title would discard almost everything, so seniority is read from the body
   (`Experience: 4–8 Years`, `8–10 years of IT experience`, or absent).
4. **Role family** is tagged from the **title** first (Deloitte titles are
   `Grade | Skill | City | Domain`, so the skill segment is authoritative),
   falling back to the body only for strong signals. Tagging against the full
   body was measured at **46% wrong** — `Java Backend Developer` came out as
   *DevOps* because the word "cloud" appeared somewhere. Title-first scoring
   is **94.4%** accurate.

### Benchmark note

Bigger batches are **slower** here, which is worth knowing before you tune it:

| batch size | throughput |
|---|---|
| 8 | 6.5 jobs/s (best) |
| 16 | 6.1 jobs/s |
| 32 | 5.5 jobs/s |
| 64 | 0.4 jobs/s |

Pairs are ~1,532 tokens at the median, so the 0.6B model is **compute-bound**
— a larger batch just means more work per step, and a laptop GPU throttles
under sustained load. Benchmark with `bench_rerank.py` rather than assuming.

---

## Files

| File | Purpose |
|---|---|
| `script_1_extract_urls.py` … `script_6_score_jobs.py` | the pipeline |
| `dashboard.py` + `dashboard_template.html` | dashboard generator + UI |
| `bench_rerank.py` | throughput benchmark for batch size / `max_length` |
| `reranker_test.py` | minimal model smoke test |
| `inspect_pages.py`, `_test_parse.py` | structure discovery + parser tests |
| `job_urls.csv`, `jobs_details.csv` | scraped data (script 1, 2) |
| `job_scores.csv` | final ranking (script 6) |
| `html_pages/`, `markdown/`, `shortlist/` | generated content |
| `dashboard.html` | generated dashboard |
| `*_checkpoint.json` | resume state for each script |
| `*.log` | full logs incl. retries |

Scratch/probe files (`_*.py`, except `_test_parse.py`) are development
leftovers and are gitignored — they are not needed to run anything.

**Nothing generated is committed**: the model, scraped HTML/Markdown, CSVs,
logs, checkpoints, dashboard and your resume are all in `.gitignore`.

---

## Page structure (discovered with Playwright)

**Listing** — page size 25, offsets `0, 25, 50, … 2350` (95 pages):

```
https://southasiacareers.deloitte.com/go/Deloitte-India/718244/{offset}/?q=&sortColumn=referencedate&sortDirection=desc
```

- Offset `0` = the bare URL with no offset.
- Job links are `<a class="jobTitle-link">`; each posting appears **twice**
  (`hidden-phone` + `visible-phone` variants), so results are de-duplicated by
  job id.
- Each page shows 26 anchors: 25 real jobs + 1 recurring promo link
  (`/job/Returnship/58332844/`, "Click here to view the jobs").

**Detail page** — schema.org microdata plus a labelled description block:

```html
<div class="jobDisplayShell" itemscope itemtype="http://schema.org/JobPosting">
  <meta itemprop="datePosted" content="Mon Dec 14 02:00:00 UTC 2026">
  <span itemprop="jobLocation">…<meta itemprop="streetAddress" content="Bengaluru, IN">
  <h1><span itemprop="title">Senior Associate | …</span></h1>
  <span class="jobdescription">
    <p><strong>Role:</strong> Java Full Stack Developer</p>
    <p><strong>Experience:</strong> 4–8 Years</p>
    <p><strong>Location:</strong> Hybrid - Bangalore</p>
    <p><strong>Employment Type:</strong> Full-time</p>
  </span>
</div>
```

The parser handles three real-world label variants:

1. `<strong>Role:</strong> value` — label bolded, value after it
2. `<strong>Location : Bengaluru</strong>` — label *and* value inside the tag
3. `· Location - Pan India` — plain text, no markup (line-anchored)

Labels are matched **exactly** against a synonym list so headings such as
`Location and Way of Working` or `Role Purpose` are not mistaken for data.

---

## Columns in `jobs_details.csv`

| Column | Source | Notes |
|---|---|---|
| `job_id` | URL | |
| `job_url` | listing page | |
| `job_title` | `h1 > span[itemprop="title"]` | |
| `role` | description label | `Role`, `Position`, `Role Title`, `Designation` |
| `experience` | description label | e.g. `4–8 Years` |
| `location` | description label | free text, e.g. `Hybrid - Bangalore` |
| `employment_type` | description label | e.g. `Full-time` |
| `requisition_id` | description | |
| `education`, `reporting_to`, `entity` | description labels | |
| `posted_location` | `meta[itemprop="streetAddress"]` | e.g. `Bengaluru, IN` — always present |
| `date_posted` | `meta[itemprop="datePosted"]` | |
| `hiring_org` | `meta[itemprop="hiringOrganization"]` | |
| `apply_url` | `a.dialogApplyBtn` | |
| `description` | `span.jobdescription` | full plain text, nothing lost |
| `status` | derived | `ok` / `empty` |

> **Why some fields are blank:** not every Deloitte posting contains the
> `Role / Experience / Location / Employment Type` header block — many only
> have a free-form description. `job_title`, `posted_location`, `date_posted`,
> `apply_url` and `description` are populated for **every** job, so nothing is
> ever lost. When a labelled field is blank, the raw text is still in
> `description`.

---

## Notes

* **Be a good citizen.** These scripts are polite by design (rate-limited,
  resumable, single-threaded defaults). Keep `--workers` modest and don't
  hammer the site.
* **Re-scrape before relying on old data.** Job postings change daily; the
  ranking reflects whatever was live when you scraped.
* **Your resume is gitignored** (`*.pdf`, `resume.txt`), as is everything the
  scripts generate. Check `git status` before your first commit.
* **Troubleshooting** — every script writes a `.log` and supports `--status`
  and `--verify`. Start there before re-running from scratch; checkpoints make
  a full restart unnecessary in almost every case.

## License

Code is yours to use. The model `Qwen/Qwen3-Reranker-0.6B` is
Apache-2.0. Scraped job postings belong to Deloitte and are **not** included
in this repository — the `.gitignore` keeps them out.
