#!/usr/bin/env python3
"""
Script 5 - Convert every downloaded job page into structured Markdown.

Reads   html_pages/{job_id}.html   (produced by script_3_download_html.py)
Writes  markdown/{job_id}.md       filename IS the job id, same linkage rule
        markdown_manifest.csv      job_id, md_path, chars, headings, lists, status

What it extracts
----------------
From div.jobDisplayShell / div.jobDisplay / span.jobdescription:

  YAML front matter   job_id, title, requisition_id, location_header, entity,
                      role, experience, employment_type, posted_location,
                      date_posted, apply_url, source, extracted_at
  # H1                the job title
  ## H2 headings      "The team", "Your work profile", "Key skills required" ...
  - bullet lists      <ul>/<ol>, nested lists indented 2 spaces
  paragraphs          everything else

Heading detection handles BOTH live templates:
  A: <p style><strong><span style="color:#92d050">The team</span></strong></p>
  B: <p><strong>The Team</strong></p>  /  <p><a name=..></a><strong>Your work profile:</strong></p>

Recoverability (same design as scripts 1-3)
-------------------------------------------
- markdown_checkpoint.json records completed job_ids.
- Checkpoint only AFTER the .part file is renamed into place.
- .part -> atomic rename, so a crash never leaves a partial file.
- Checkpointed-but-file-missing is detected and re-queued.
- 6 files audited as thin_content are written with status=thin, not dropped.

Concurrency
-----------
ProcessPoolExecutor (default 8). Parsing is CPU-bound, so real processes are
needed for genuine parallelism - threads would serialise under the GIL.
Workers only return data; ALL logging, manifest and checkpoint writes happen
in the parent, so there is no file contention between processes.

Usage
-----
    python script_5_extract_markdown.py
    python script_5_extract_markdown.py --limit 20
    python script_5_extract_markdown.py --workers 8
    python script_5_extract_markdown.py --verify
    python script_5_extract_markdown.py --status
    python script_5_extract_markdown.py --retry-done
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from html.parser import HTMLParser
from pathlib import Path

# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
HTML_DIR = HERE / "html_pages"
OUT_DIR = HERE / "markdown"
INPUT_CSV = HERE / "job_urls.csv"
MANIFEST = HERE / "markdown_manifest.csv"
CHECKPOINT = HERE / "markdown_checkpoint.json"
LOG_FILE = HERE / "extract_markdown.log"

DEFAULT_WORKERS = 8
MAX_HEADING_LEN = 60
MIN_THIN_CHARS = 100          # matches script 4's thin_content threshold
MANIFEST_FIELDS = [
    "job_id", "md_path", "chars", "headings", "lists", "status", "extracted_at",
]

# Label seen in the header block -> front-matter key
LABEL_MAP = {
    "job requisition id": "requisition_id",
    "requisition id": "requisition_id",
    "requisition": "requisition_id",
    "req id": "requisition_id",
    "location": "location_header",
    "primary location": "location_header",
    "entity": "entity",
    "company": "entity",
    "role": "role",
    "position": "role",
    "role title": "role",
    "designation": "designation",
    "job title": "role",
    "experience": "experience",
    "years of experience": "experience",
    "employment type": "employment_type",
    "job type": "employment_type",
    "type of employment": "employment_type",
    "education": "education",
    "qualification": "education",
}

# --------------------------------------------------------------------------
# Logging - handlers are only installed by main(); workers stay silent so
# eight child processes never fight over the same log file.
# --------------------------------------------------------------------------
log = logging.getLogger("extract_markdown")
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
# Small text helpers
# --------------------------------------------------------------------------
def strip_tags(fragment: str) -> str:
    import html as html_mod

    text = re.sub(r"<(script|style)\b[^>]*>.*?</\1>", " ", fragment,
                  flags=re.I | re.S)
    text = re.sub(r"<[^>]+>", " ", text)
    return html_mod.unescape(text)


def norm_space(s: str) -> str:
    """Collapse runs of whitespace, keep it on one line."""
    s = s.replace("\xa0", " ").replace("\u200b", "")
    return re.sub(r"\s+", " ", s).strip()


def norm_lines(s: str) -> str:
    """Whitespace-normalise per line, drop blank lines, keep line breaks."""
    s = s.replace("\xa0", " ").replace("\u200b", "")
    out = []
    for ln in s.splitlines():
        ln = re.sub(r"[ \t]+", " ", ln).strip()
        if ln:
            out.append(ln)
    return "\n".join(out)


def esc_md(line: str) -> str:
    """Stop content lines from being read as Markdown block syntax.

    Only markers that would actually OPEN a block are escaped (heading,
    bullet, blockquote). Our own **bold** markers are left intact - escaping
    them would render literally as \\**Role:** instead of **Role:**.
    """
    line = re.sub(r"^(#{1,6})(\s)", r"\\\1\2", line)
    line = re.sub(r"^(\s*)([-+*])(\s)", r"\1\\\2\3", line)
    line = re.sub(r"^(\s*)(>)(\s)", r"\1\\\2\3", line)
    return line


def yaml_quote(v: str) -> str:
    v = norm_space(str(v))
    return '"' + v.replace("\\", "\\\\").replace('"', '\\"') + '"'


# --------------------------------------------------------------------------
# Page parser: microdata + title + apply link + raw description HTML
# --------------------------------------------------------------------------
class PageParser(HTMLParser):
    """Pulls the structured bits out of one job page.

    The description is captured as RAW HTML (not just text) so the block
    parser downstream can still see <strong>, <ul>, <br> and friends.
    """

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.meta: dict[str, str] = {}
        self.title = ""
        self.apply_url = ""

        self._in_title = False
        self._title_parts: list[str] = []
        self._desc_open = False
        self._span_depth = 0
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

        if (tag == "span" and "jobdescription" in (a.get("class") or "")
                and not self._desc_open):
            self._desc_open = True
            self._span_depth = 1
            self._desc_parts = []
            return

        if tag == "a" and "dialogApplyBtn" in (a.get("class") or ""):
            if a.get("href"):
                self.apply_url = a["href"].strip()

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

    # -- derived -----------------------------------------------------------
    @property
    def title_text(self) -> str:
        return norm_space(" ".join(self._title_parts))

    @property
    def desc_html(self) -> str:
        return "".join(self._desc_parts)


# --------------------------------------------------------------------------
# Block parser: description HTML -> ordered blocks
# --------------------------------------------------------------------------
BLOCK_TAGS = {
    "p", "div", "li", "h1", "h2", "h3", "h4", "h5", "h6",
    "blockquote", "pre", "tr", "section", "article", "table",
}

# Container tags have a matching end tag, so skip scope is tracked by depth.
SKIP_CONTAINERS = {
    "script", "style", "svg", "noscript", "object", "iframe",
    "template", "canvas", "video", "audio",
}

# VOID tags never receive an end tag. They must be dropped individually and
# must NOT open a skip scope - otherwise the counter never unwinds and every
# tag after the first <img> is silently swallowed. (That exact bug truncated
# each description at its first inline spacer image.)
SKIP_VOID = {
    "img", "input", "meta", "link", "hr", "source", "embed",
    "area", "base", "col", "track", "wbr", "param",
}


class DescriptionParser(HTMLParser):
    """
    Emits an ordered list of blocks:
        {"kind": "p"|"li", "depth": int, "raw": str, "text": str}

    raw  = inner HTML (for heading detection)
    text = plain text with **bold** and [text](url) markers (for output)
    """

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.blocks: list[dict] = []
        self._cur: dict | None = None
        self._list_depth = 0
        self._in_li = 0
        self._skip_depth = 0
        self._links: list[tuple[str | None, int]] = []

    # -- internals ---------------------------------------------------------
    def _flush(self) -> None:
        if self._cur:
            self.blocks.append(self._cur)
            self._cur = None

    def _open(self, kind: str, depth: int = 0) -> None:
        self._flush()
        self._cur = {"kind": kind, "depth": depth, "raw": "", "text": ""}

    # -- events ------------------------------------------------------------
    def handle_starttag(self, tag: str, attrs) -> None:
        if self._skip_depth:
            if tag in SKIP_CONTAINERS:
                self._skip_depth += 1
            return
        if tag in SKIP_VOID:
            return                      # drop just this tag, keep parsing
        if tag in SKIP_CONTAINERS:
            self._skip_depth = 1
            return

        if tag == "br":
            if self._cur:
                self._cur["raw"] += "<br>"
                self._cur["text"] += "\n"
            return

        if tag in ("ul", "ol"):
            self._flush()
            self._list_depth += 1
            return

        if tag == "li":
            self._in_li += 1
            self._open("li", max(1, self._list_depth))
            return

        if tag in BLOCK_TAGS:
            # <p> inside <li> continues that item rather than closing it.
            if self._in_li and tag == "p":
                if self._cur is None:
                    self._open("li", max(1, self._list_depth))
                else:
                    self._cur["raw"] += " "
                    self._cur["text"] += "\n"
                return
            self._open("p")
            return

        # ---- inline ----
        if self._cur is None:
            self._open("p")

        if tag in ("strong", "b"):
            self._cur["raw"] += self.get_starttag_text() or f"<{tag}>"
            self._cur["text"] += "**"
            return

        if tag == "a":
            href = (dict(attrs).get("href") or "").strip()
            self._cur["raw"] += self.get_starttag_text() or "<a>"
            if href.startswith("http"):
                self._links.append((href, len(self._cur["text"])))
                self._cur["text"] += "["
            else:
                self._links.append((None, len(self._cur["text"])))
            return

        # spans, fonts, styles ... transparent for text, real tag for raw
        self._cur["raw"] += self.get_starttag_text() or f"<{tag}>"

    def handle_startendtag(self, tag: str, attrs) -> None:
        if self._skip_depth or tag in SKIP_VOID or tag in SKIP_CONTAINERS:
            return
        if self._cur is None:
            return
        self._cur["raw"] += self.get_starttag_text() or f"<{tag}/>"

    def handle_endtag(self, tag: str) -> None:
        if self._skip_depth:
            if tag in SKIP_CONTAINERS:
                self._skip_depth -= 1
            return

        if tag in ("ul", "ol"):
            self._flush()
            self._list_depth = max(0, self._list_depth - 1)
            return

        if tag == "li":
            self._flush()
            self._in_li = max(0, self._in_li - 1)
            return

        if tag in BLOCK_TAGS:
            if self._in_li and tag == "p":
                return
            self._flush()
            return

        if self._cur is None:
            return

        if tag == "a" and self._links:
            href, mark = self._links.pop()
            t = self._cur["text"]
            if href and len(t) > mark + 1:
                self._cur["text"] = t + f"]({href})"
            elif href:
                self._cur["text"] = t[:mark]
            # raw MUST get the closing tag too. Without it, raw becomes
            # "<a name=x><strong>Heading" and both the anchor-stripping and
            # the "one bold run" heading test fail - which silently turned
            # every ## heading into a bold paragraph.
            self._cur["raw"] += "</a>"
            return

        if tag in ("strong", "b"):
            self._cur["raw"] += f"</{tag}>"
            self._cur["text"] += "**"
            return

        self._cur["raw"] += f"</{tag}>"

    def handle_data(self, data: str) -> None:
        if self._skip_depth:
            return
        if self._cur is None:
            self._open("p")
        self._cur["raw"] += data
        self._cur["text"] += data

    def close(self) -> None:
        super().close()
        self._flush()


# --------------------------------------------------------------------------
# Detection rules
# --------------------------------------------------------------------------
BOLD_OPEN = r"<(?:strong|b)(?:\s[^>]*)?>"
BOLD_CLOSE = r"</(?:strong|b)>"


def _heading_shaped(text: str) -> bool:
    """A short, multi-word label that is not a sentence."""
    if not text or len(text) > MAX_HEADING_LEN:
        return False
    # A sentence is a paragraph, not a heading.
    if text.endswith((".", ";", ",")):
        return False
    # Single-word bold runs are inline emphasis / skill names
    # (e.g. <p><strong>Docker</strong></p>), never section headings.
    if not re.search(r"\s", text):
        return False
    # Leading digit = a numbered list item or an experience value
    # ("1. Business Analysis", "3.5+ Years", "4-9 Years"), not a title.
    if text[0].isdigit():
        return False
    # A pipe means this line is a job-title variant, not a section title
    # ("AM | Tax-Direct Tax| Income Tax Laws").
    if "|" in text:
        return False
    return True


# Leading characters that mark a bullet rather than a section title.
BULLET_LEAD = "\u25cf\u2022\u00b7\u25aa\u25b8\u25ba-*+\u2713\u2714\u2705\U0001f4cd\U0001f3e2"


def _plain_heading(text: str) -> str | None:
    """Template 5: a section title exported with NO <strong> at all.

    Guarded tightly, because the same shape also matches short prose
    ("any graduate"), skill names ("SAP IBP", "SAP S/4HANA PP/DS") and
    metadata rows ("Experience: 3-5 Years", "Education: BE / BTech").
    """
    if not _heading_shaped(text):
        return None
    if not text[0].isupper() or text[0] in BULLET_LEAD:
        return None                      # lowercase prose / bullet item
    # "label: value" is a metadata row, not a section title.
    # ("Key Responsibilities:" - colon at the END - still passes.)
    if re.match(r".{1,45}:\s*\S", text):
        return None
    # Needs at least one lowercase word, so acronym runs are rejected.
    if not re.search(r"[a-z]{2,}", text):
        return None
    return text


def detect_heading(raw: str) -> str | None:
    """A paragraph whose entire content is ONE bolded run.

    Live templates handled:
      1. <strong>The Team</strong>
      2. <strong><span style="...color:#92d050">The team</span></strong>
      3. <span style="..."><strong>Cost &amp; Cash Management:</strong></span>
         - wrapper span left over from the Word->HTML export. The old test
           required the closing </strong> to be the LAST thing in the block,
           so every one of these was rejected: 1,683 blocks / 377 files.
      4. <strong>The Team<br></strong>The body text...
         - heading and body share one <p>, split by <br>.
    """
    inner = raw.strip()
    if not inner:
        return None

    # Word bookmark anchors carry no text; drop them before testing.
    inner = re.sub(r"<a\b[^>]*>\s*</a>", "", inner, flags=re.I).strip()
    if not inner:
        return None

    # Exactly one bold element, otherwise it is inline emphasis.
    n_bold = len(re.findall(BOLD_OPEN, inner, flags=re.I))

    # Template 5: the export sometimes drops <strong> from section titles
    # entirely ("About the Role", "Key Responsibilities", "Job Summary").
    if n_bold == 0:
        return _plain_heading(norm_space(strip_tags(inner)))

    if n_bold != 1:
        return None

    m = re.search(BOLD_OPEN + r"(.*?)" + BOLD_CLOSE, inner, flags=re.I | re.S)
    if not m:
        return None
    inner_bold = m.group(1)

    # Template 4: <br> immediately before </strong> = heading line, then body.
    if re.search(r"<br\s*/?>\s*$", inner_bold, flags=re.I):
        first = norm_space(
            strip_tags(re.split(r"<br\s*/?>", inner_bold, flags=re.I)[0])
        )
        return first if _heading_shaped(first) else None

    # Templates 1-3: the bold run must BE the whole block content.
    # Compare rendered TEXT rather than raw HTML so a trailing wrapper tag
    # cannot defeat the test.
    bold_text = norm_space(strip_tags(inner_bold))
    full_text = norm_space(strip_tags(inner))
    if not bold_text or bold_text != full_text:
        return None                      # bold is only PART -> inline emphasis
    return bold_text if _heading_shaped(bold_text) else None


def _precedes_list(blocks: list[dict], i: int) -> bool:
    """True when the next non-empty block after i is a list item."""
    for j in range(i + 1, min(i + 3, len(blocks))):
        if blocks[j]["kind"] == "li":
            return True
        if norm_lines(blocks[j]["text"]):
            return False                # prose in between -> not a heading
    return False


def heading_candidates(blocks: list[dict]) -> list[str | None]:
    cands: list[str | None] = [
        detect_heading(b["raw"]) if b["kind"] == "p" else None
        for b in blocks
    ]

    # A run of consecutive candidates is a list of bolded items, not sections.
    i = 0
    while i < len(cands):
        if not cands[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(cands) and cands[j + 1]:
            j += 1
        if j > i:
            for k in range(i, j + 1):
                cands[k] = None
        i = j + 1

    # Promotion runs AFTER the run-killer. A lone bolded word sitting directly
    # in front of a list is a one-word section title - "Responsibilities",
    # "Education", "Qualifications" - not prose. Requiring the list is what
    # keeps bare skill names like <p><strong>Docker</strong></p> from being
    # promoted. Because the next block is always a <li> (which is never a
    # candidate), these can never form a consecutive run either.
    for i, b in enumerate(blocks):
        if cands[i] or b["kind"] != "p":
            continue
        raw = b["raw"].strip()
        if not raw or len(re.findall(BOLD_OPEN, raw, flags=re.I)) != 1:
            continue
        t = norm_space(strip_tags(raw))
        if not t or " " in t or t.endswith((".", ":", ";", ",")):
            continue                    # multi-word / punctuated / prose
        if _precedes_list(blocks, i):
            cands[i] = t

    return cands


def parse_header_block(raw: str) -> list[tuple[str, str]]:
    """The '• Job requisition ID : 123 • Location : X • Entity : Y' block.

    It is one <p> split by <br>, each segment a bullet pair.
    Returns [] when this is an ordinary paragraph.
    """
    segs = [s for s in re.split(r"<br\s*/?>", raw, flags=re.I)]
    if len(segs) < 3:
        return []

    pairs: list[tuple[str, str]] = []
    for seg in segs[1:]:          # segment 0 is the job title line
        t = norm_space(strip_tags(seg))
        if not t:
            continue
        t = t.lstrip("\u2022\u00b7\u25aa\u25e6-* \u2013\u2014").strip()
        if ":" not in t:
            continue
        label, _, value = t.partition(":")
        label = norm_space(label).lower()
        value = norm_space(value)
        if not label or not value or len(label) > 45:
            continue
        pairs.append((label, value))

    return pairs if len(pairs) >= 2 else []


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------
def parse_label_paragraph(raw: str) -> tuple[str, str] | None:
    """Read a 'Label: value' paragraph.

    Handles both shapes found in the wild:
        <strong>Role:</strong> Java Full Stack Developer
        <strong>Location</strong>: Bengaluru

    Returns None for ordinary prose and for section headings, so those are
    never mistaken for metadata.
    """
    inner = re.sub(r"<a\b[^>]*>\s*</a>", "", raw.strip(), flags=re.I).strip()
    if not inner:
        return None
    # Two or more bold runs means inline emphasis, not a single label.
    if len(re.findall(r"<(?:strong|b)(?:\s[^>]*)?>", inner, flags=re.I)) != 1:
        return None

    def ok(label: str, value: str) -> tuple[str, str] | None:
        label = norm_space(label).lower().rstrip(":")
        value = norm_space(value)
        if label and value and len(label) <= 45:
            return label, value
        return None

    # Variant A: label AND value inside the one bold run
    #           <strong>Location : Bengaluru</strong>
    m = re.match(r"<(?:strong|b)(?:\s[^>]*)?>(.*)</(?:strong|b)>\s*$",
                 inner, flags=re.I | re.S)
    if m:
        txt = strip_tags(m.group(1))
        if ":" in txt:
            label, _, value = txt.partition(":")
            pair = ok(label, value)
            if pair:
                return pair
        # NOTE: do NOT return None here. In '<strong>Role:</strong> Java ...'
        # variant A still matches, because \s* swallows the trailing nbsp and
        # leaves an empty value - so bailing out dropped every label written
        # in that shape. Fall through to variant B instead.

    # Variant B: <strong>Role:</strong> Java Full Stack Developer
    m = re.match(
        r"<(?:strong|b)(?:\s[^>]*)?>([^<]{1,45}?)\s*:?\s*</(?:strong|b)>"
        r"\s*[:\-]?\s*(.+)$",
        inner, flags=re.I | re.S,
    )
    if m:
        return ok(strip_tags(m.group(1)), strip_tags(m.group(2)))
    return None


def render(blocks: list[dict], page: PageParser, job: dict) -> tuple[dict, str, dict]:
    """Return (front_matter_dict, body_markdown, stats).

    NOTHING is removed from the body: the user's requirement is that the
    Markdown contains everything inside span.jobdescription. Front matter is
    purely additive, so metadata is available both machine-readably and in
    the readable body.
    """
    cands = heading_candidates(blocks)

    meta: dict[str, str] = {
        "job_id": job.get("job_id", ""),
        "title": page.title_text or job.get("job_title", ""),
        "posted_location": norm_space(page.meta.get("streetAddress", "")),
        "date_posted": norm_space(page.meta.get("datePosted", "")),
        "hiring_org": norm_space(page.meta.get("hiringOrganization", "")),
        "apply_url": page.apply_url,
        "source": f"html_pages/{job.get('job_id', '')}.html",
        "extracted_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }

    def put(key: str, value: str) -> None:
        if key and value and not meta.get(key):
            meta[key] = value

    # The job title is repeated as the first paragraph of the description.
    # It must not be promoted to a ## section sitting right under the H1.
    title_l = norm_space(meta.get("title", "")).lower()
    if title_l:
        for i, c in enumerate(cands):
            if not c or len(c) < 5:
                continue
            cl = c.lower()
            if cl in title_l or (len(cl) >= 8 and title_l in cl):
                cands[i] = None

    # Source 1: the "• Job requisition ID : x • Location : y" header block
    for b in blocks:
        if b["kind"] != "p":
            continue
        for label, value in parse_header_block(b["raw"]):
            put(LABEL_MAP.get(label, ""), value)

    # Source 2: plain "Role: value" / "Location: value" paragraphs
    for b in blocks:
        if b["kind"] != "p":
            continue
        pair = parse_label_paragraph(b["raw"])
        if pair and pair[0] in LABEL_MAP:
            put(LABEL_MAP[pair[0]], pair[1])

    # ------------------------------------------------------------------ body
    lines: list[str] = []
    headings = lists = paras = 0

    for i, b in enumerate(blocks):
        text = norm_lines(b["text"])
        # Drop empty bold spacers: <p><strong>&nbsp;</strong></p> renders as
        # a bare "** **" line, which is noise rather than content.
        if not text or re.fullmatch(r"[*\s]+", text):
            continue

        if cands[i]:
            lines += ["", f"## {esc_md(cands[i])}", ""]
            headings += 1
            # Template 4 shares one <p> between the heading and its body:
            #   <strong>The Team<br></strong>The Deloitte India Finance Team...
            # Keep that body instead of losing it behind the heading.
            tl = text.split("\n")
            if len(tl) > 1 and tl[0].strip("* ").strip() == cands[i]:
                rest = [x.strip() for x in tl[1:]]
                rest[0] = rest[0].lstrip("*").strip()
                rest[-1] = rest[-1].rstrip("*").strip()
                rest = [x for x in rest if x]
                if rest:
                    para = "  \n".join(esc_md(ln) for ln in rest)
                    lines += [para, ""]
                    paras += 1
            continue

        if b["kind"] == "li":
            indent = "  " * max(0, b["depth"] - 1)
            item = text.split("\n")
            lines.append(f"{indent}- {esc_md(item[0])}")
            for extra in item[1:]:
                lines.append(f"{indent}  {esc_md(extra)}")
            lists += 1
            continue

        paras += 1
        para = "  \n".join(esc_md(ln) for ln in text.split("\n"))
        lines += ["", para, ""]

    body = "\n".join(lines)
    body = re.sub(r"\n{3,}", "\n\n", body).strip()

    stats = {"headings": headings, "lists": lists, "paragraphs": paras}
    return meta, body, stats


def build_document(meta: dict, body: str) -> str:
    order = [
        "job_id", "title", "requisition_id", "role", "designation",
        "experience", "location_header", "entity", "employment_type",
        "education", "posted_location", "date_posted", "hiring_org",
        "apply_url", "source", "extracted_at",
    ]
    fm = ["---"]
    seen = set()
    for key in order:
        if key in meta and norm_space(str(meta[key])):
            fm.append(f"{key}: {yaml_quote(meta[key])}")
            seen.add(key)
    for key, val in meta.items():          # anything not in the fixed order
        if key not in seen and norm_space(str(val)):
            fm.append(f"{key}: {yaml_quote(val)}")
    fm.append("---")

    title = meta.get("title") or meta.get("job_id") or "Untitled"
    doc = "\n".join(fm) + f"\n\n# {esc_md(title)}\n"
    if body:
        doc += "\n" + body + "\n"
    else:
        doc += "\n_No description content found._\n"
    return doc


# --------------------------------------------------------------------------
# Worker - runs in a subprocess, returns data only (never logs / writes shared state)
# --------------------------------------------------------------------------
def process_one(job: dict) -> dict:
    job_id = job.get("job_id", "")
    src = HTML_DIR / f"{job_id}.html"
    out = OUT_DIR / f"{job_id}.md"

    try:
        raw = src.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return {"ok": False, "job_id": job_id,
                "err": f"read {type(exc).__name__}: {exc}"}

    if not raw.strip():
        return {"ok": False, "job_id": job_id, "err": "empty file"}

    page = PageParser()
    try:
        page.feed(raw)
        page.close()
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "job_id": job_id,
                "err": f"page parse {type(exc).__name__}: {exc}"}

    desc = page.desc_html
    if not desc:
        return {"ok": False, "job_id": job_id, "err": "no span.jobdescription"}

    dp = DescriptionParser()
    try:
        dp.feed(desc)
        dp.close()
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "job_id": job_id,
                "err": f"block parse {type(exc).__name__}: {exc}"}

    try:
        meta, body, stats = render(dp.blocks, page, job)
        doc = build_document(meta, body)
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "job_id": job_id,
                "err": f"render {type(exc).__name__}: {exc}"}

    chars = len(doc)
    status = "thin" if chars < MIN_THIN_CHARS else "ok"

    try:
        tmp = OUT_DIR / f"{job_id}.md.part"
        tmp.write_text(doc, encoding="utf-8")
        tmp.replace(out)                      # atomic
    except OSError as exc:
        return {"ok": False, "job_id": job_id,
                "err": f"write {type(exc).__name__}: {exc}"}

    return {
        "ok": True,
        "job_id": job_id,
        "row": {
            "job_id": job_id,
            "md_path": f"markdown/{job_id}.md",
            "chars": str(chars),
            "headings": str(stats["headings"]),
            "lists": str(stats["lists"]),
            "status": status,
            "extracted_at": meta.get("extracted_at", ""),
        },
        "status": status,
        "headings": stats["headings"],
        "lists": stats["lists"],
        "chars": chars,
    }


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


def save_checkpoint(done: set[str]) -> bool:
    """Atomically persist resume state.

    Windows makes this genuinely failure-prone: Windows Defender, OneDrive /
    Desktop sync and search indexers briefly hold the destination file, and
    os.replace() then raises PermissionError (WinError 5). Writing the
    checkpoint used to happen once per job - 2,299 chances to hit such a
    hiccup - and ANY failure aborted the whole run. So now:

      * the write+rename is retried with a short backoff, and
      * total failure only logs a warning. The .md files are already on disk
        atomically, so lost resume state costs a little rework, never the run.
    """
    payload = json.dumps({"done_ids": sorted(done),
                          "updated": time.strftime("%Y-%m-%dT%H:%M:%S")},
                         indent=1)
    tmp = CHECKPOINT.with_suffix(".json.tmp")
    for attempt in range(5):
        try:
            tmp.write_text(payload, encoding="utf-8")
            tmp.replace(CHECKPOINT)
            return True
        except OSError as exc:
            if attempt == 4:
                log.warning("checkpoint not saved (%s: %s) - run continues, "
                            "resume state may lag",
                            type(exc).__name__, exc)
                try:
                    tmp.unlink()
                except OSError:
                    pass
                return False
            time.sleep(0.15 * (attempt + 1))
    return False


def load_jobs() -> list[dict]:
    """Prefer job_urls.csv; fall back to whatever HTML files exist."""
    rows: list[dict] = []
    if INPUT_CSV.exists():
        with INPUT_CSV.open("r", encoding="utf-8-sig", newline="") as fh:
            rows = [r for r in csv.DictReader(fh) if r.get("job_url")]
    if not rows and HTML_DIR.exists():
        rows = [{"job_id": p.stem, "job_url": "", "job_title": ""}
                for p in sorted(HTML_DIR.glob("*.html"))]

    seen: set[str] = set()
    out = []
    for r in rows:
        jid = r.get("job_id") or (r.get("job_url") or "").rstrip("/").split("/")[-1]
        if not jid or jid in seen:
            continue
        seen.add(jid)
        r["job_id"] = jid
        out.append(r)
    return out


def append_manifest(rows: list[dict]) -> bool:
    """Append result rows to the manifest.

    Same Windows locking caveats as save_checkpoint: retried with backoff,
    and never fatal - a lost row can always be regenerated with
    --rebuild-manifest from the .md files that are already on disk.
    """
    for attempt in range(5):
        try:
            new_file = not MANIFEST.exists()
            with MANIFEST.open("a", encoding="utf-8", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=MANIFEST_FIELDS)
                if new_file:
                    w.writeheader()
                w.writerows(rows)
            return True
        except OSError as exc:
            if attempt == 4:
                log.warning("manifest append failed (%s: %s) - run continues; "
                            "use --rebuild-manifest to regenerate it",
                            type(exc).__name__, exc)
                return False
            time.sleep(0.15 * (attempt + 1))
    return False


def write_manifest_atomic(rows: list[dict]) -> bool:
    """Rewrite the whole manifest in one shot (used by --rebuild-manifest)."""
    tmp = MANIFEST.with_suffix(".csv.tmp")
    for attempt in range(5):
        try:
            with tmp.open("w", encoding="utf-8", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=MANIFEST_FIELDS)
                w.writeheader()
                w.writerows(rows)
            tmp.replace(MANIFEST)
            return True
        except OSError as exc:
            if attempt == 4:
                log.error("could not write manifest (%s: %s)",
                          type(exc).__name__, exc)
                try:
                    tmp.unlink()
                except OSError:
                    pass
                return False
            time.sleep(0.15 * (attempt + 1))
    return False


# --------------------------------------------------------------------------
# --verify / --status
# --------------------------------------------------------------------------
def cmd_verify(jobs: list[dict]) -> int:
    missing, empty, ok = [], [], 0
    for j in jobs:
        p = OUT_DIR / f"{j['job_id']}.md"
        if not p.exists():
            missing.append(j["job_id"])
        elif p.stat().st_size == 0:
            empty.append(j["job_id"])
        else:
            ok += 1
    log.info("VERIFY: ok=%d missing=%d empty=%d (of %d)",
             ok, len(missing), len(empty), len(jobs))
    if missing:
        log.warning("first missing: %s", missing[:15])
    if empty:
        log.warning("first empty: %s", empty[:15])
    return 0 if not missing and not empty else 1


def cmd_status(jobs: list[dict]) -> int:
    files = sorted(OUT_DIR.glob("*.md"))
    if not files:
        log.error("no .md files in %s - run the extraction first", OUT_DIR)
        return 2

    total = len(files)
    with_h2 = with_list = no_body = thin = 0
    h2_total = list_total = 0
    field_hits: dict[str, int] = {}
    required = ["requisition_id", "location_header", "entity",
                "posted_location", "date_posted", "apply_url"]
    for k in required:
        field_hits[k] = 0

    for p in files:
        try:
            txt = p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        h2 = len(re.findall(r"(?m)^## ", txt))
        li = len(re.findall(r"(?m)^\s*- ", txt))
        h2_total += h2
        list_total += li
        if h2:
            with_h2 += 1
        if li:
            with_list += 1
        if "_No description content found._" in txt:
            no_body += 1
        if len(txt) < MIN_THIN_CHARS:
            thin += 1
        for k in required:
            if re.search(rf"(?m)^{k}: \"[^\"]+\"", txt):
                field_hits[k] += 1

    log.info("=" * 70)
    log.info("markdown status (%d files)", total)
    log.info("=" * 70)
    log.info("with >=1 heading      : %d  (%.1f%%)", with_h2,
             100.0 * with_h2 / total)
    log.info("with >=1 list item    : %d  (%.1f%%)", with_list,
             100.0 * with_list / total)
    log.info("no description body   : %d", no_body)
    log.info("thin (<%d chars)      : %d", MIN_THIN_CHARS, thin)
    log.info("total ## headings     : %d", h2_total)
    log.info("total list items      : %d", list_total)
    log.info("-" * 70)
    log.info("front-matter coverage (of %d):", total)
    for k in required:
        log.info("   %-18s %d  (%.1f%%)", k, field_hits[k],
                 100.0 * field_hits[k] / total)
    log.info("=" * 70)
    return 0


def cmd_rebuild_manifest(jobs: list[dict]) -> int:
    """Regenerate markdown_manifest.csv + checkpoint from the .md files.

    Recovery path for a run whose bookkeeping was lost (crash, PermissionError
    on the checkpoint, Ctrl-C) while the .md files themselves survived - they
    are written atomically, so they remain the source of truth.
    """
    if not OUT_DIR.exists():
        log.error("%s does not exist - nothing to rebuild", OUT_DIR)
        return 2

    rows: list[dict] = []
    missing: list[str] = []
    for j in jobs:
        jid = j["job_id"]
        p = OUT_DIR / f"{jid}.md"
        if not p.exists() or p.stat().st_size == 0:
            missing.append(jid)
            continue
        try:
            txt = p.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            log.warning("could not read %s: %s", p.name, exc)
            missing.append(jid)
            continue
        rows.append({
            "job_id": jid,
            "md_path": f"markdown/{jid}.md",
            "chars": str(len(txt)),
            "headings": str(len(re.findall(r"(?m)^## ", txt))),
            "lists": str(len(re.findall(r"(?m)^\s*- ", txt))),
            "status": "thin" if len(txt) < MIN_THIN_CHARS else "ok",
            "extracted_at": time.strftime("%Y-%m-%dT%H:%M:%S",
                                          time.localtime(p.stat().st_mtime)),
        })

    if not rows:
        log.error("no usable .md files found in %s", OUT_DIR)
        return 2

    if not write_manifest_atomic(rows):
        return 1

    # Bring the checkpoint back in step with disk so the next run reports
    # "already extracted" correctly.
    save_checkpoint({r["job_id"] for r in rows})

    thin = sum(1 for r in rows if r["status"] == "thin")
    h2 = sum(int(r["headings"]) for r in rows)
    li = sum(int(r["lists"]) for r in rows)
    log.info("=" * 70)
    log.info("manifest rebuilt from %s", OUT_DIR)
    log.info("  rows written      : %d", len(rows))
    log.info("  missing .md       : %d", len(missing))
    log.info("  thin              : %d", thin)
    log.info("  total ## headings : %d", h2)
    log.info("  total list items  : %d", li)
    if missing:
        log.warning("  missing ids (first 20): %s", missing[:20])
    log.info("=" * 70)
    return 1 if missing else 0


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(
        description="Convert downloaded job HTML into structured Markdown")
    ap.add_argument("--limit", type=int, default=0,
                    help="only process N jobs (0 = all), for testing")
    ap.add_argument("--workers", type=int, default=DEFAULT_WORKERS,
                    help=f"parallel processes (default {DEFAULT_WORKERS})")
    ap.add_argument("--retry-done", action="store_true",
                    help="ignore checkpoint and re-extract everything")
    ap.add_argument("--verify", action="store_true",
                    help="check every job has a .md file, then exit")
    ap.add_argument("--status", action="store_true",
                    help="print extraction coverage report, then exit")
    ap.add_argument("--rebuild-manifest", action="store_true",
                    help="regenerate manifest + checkpoint from existing .md "
                         "files (recovery after a crashed run)")
    args = ap.parse_args()

    setup_logging()

    jobs = load_jobs()
    if not jobs:
        log.error("no jobs found - run script_1 and script_3 first")
        return 2

    if args.verify:
        return cmd_verify(jobs)
    if args.status:
        return cmd_status(jobs)
    if args.rebuild_manifest:
        return cmd_rebuild_manifest(jobs)

    OUT_DIR.mkdir(exist_ok=True)

    # The .md files on disk are the authoritative record: they are written
    # via .part + atomic rename, so an existing non-empty file means that
    # job really finished. Deriving `done` from disk (rather than trusting
    # the checkpoint) means a stale or lost checkpoint - like the one a
    # PermissionError left behind - never causes work to be redone or
    # wrongly skipped.
    done: set[str] = set()
    if not args.retry_done:
        done = {p.stem for p in OUT_DIR.glob("*.md") if p.stat().st_size > 0}
        ckpt = load_checkpoint()
        orphan = ckpt - done
        if orphan:
            log.warning("checkpoint lists %d jobs with no .md file - re-queuing",
                        len(orphan))
        stale_tmp = CHECKPOINT.with_suffix(".json.tmp")
        if stale_tmp.exists():
            try:
                stale_tmp.unlink()
                log.info("removed stale %s from an interrupted run",
                         stale_tmp.name)
            except OSError as exc:
                log.warning("could not remove %s: %s", stale_tmp.name, exc)

    todo = [j for j in jobs if j["job_id"] not in done]
    if args.limit:
        todo = todo[: args.limit]

    log.info("=" * 70)
    log.info("HTML -> Markdown extraction")
    log.info("jobs known        : %d", len(jobs))
    log.info("already extracted : %d", len(done))
    log.info("to extract now    : %d", len(todo))
    log.info("workers          : %d", args.workers)
    log.info("output           : %s", OUT_DIR)
    log.info("=" * 70)

    if not todo:
        log.info("Nothing to do. Use --retry-done to redo, or --status to report.")
        return 0

    counts: dict[str, int] = {}
    failed: list[tuple[str, str]] = []
    h2_total = list_total = 0
    processed = 0
    pending: list[dict] = []
    manifest_failures = 0
    start = time.time()

    try:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(process_one, j): j for j in todo}
            for fut in as_completed(futures):
                job = futures[fut]
                try:
                    res = fut.result()
                except Exception as exc:  # noqa: BLE001
                    res = {"ok": False, "job_id": job.get("job_id", ""),
                           "err": f"{type(exc).__name__}: {exc}"}

                if not res.get("ok"):
                    counts["error"] = counts.get("error", 0) + 1
                    failed.append((res.get("job_id", "?"), res.get("err", "?")))
                    log.error("FAIL %s - %s", res.get("job_id"), res.get("err"))
                    continue

                st = res["status"]
                counts[st] = counts.get(st, 0) + 1
                h2_total += res["headings"]
                list_total += res["lists"]
                done.add(res["job_id"])
                pending.append(res["row"])
                processed += 1

                # Batch the bookkeeping. Writing these once per job meant
                # 2,299 separate file creations per run - each one a chance
                # for an AV/indexer/sync lock to abort us. Every 25 keeps
                # resume state fresh while cutting lock exposure ~25x.
                if len(pending) >= 25:
                    if not append_manifest(pending):
                        manifest_failures += len(pending)
                    pending.clear()
                    save_checkpoint(done)

                if st == "thin":
                    log.warning("[%d/%d] thin %s | h2=%d list=%d chars=%d",
                                processed, len(todo), res["job_id"],
                                res["headings"], res["lists"], res["chars"])
                else:
                    log.info("[%d/%d] %s | h2=%d list=%d chars=%d",
                             processed, len(todo), res["job_id"],
                             res["headings"], res["lists"], res["chars"])

                if processed % 500 == 0:
                    log.info("...progress %d/%d extracted", processed, len(todo))
    except (KeyboardInterrupt, SystemExit):
        # Flush what is buffered so resume state matches the disk as closely
        # as possible. Note the pool's shutdown() waits for queued tasks, so
        # most .md files will already exist; anything the loop had not seen
        # is picked up automatically next run, because `done` is derived
        # from the files on disk rather than from this checkpoint.
        if pending:
            if not append_manifest(pending):
                manifest_failures += len(pending)
            pending.clear()
        save_checkpoint(done)
        log.warning("interrupted - %d jobs recorded; re-run to resume "
                    "(self-heals from the .md files on disk)", len(done))
        return 130

    # Normal exit: flush the tail of the batch.
    if pending:
        if not append_manifest(pending):
            manifest_failures += len(pending)
        pending.clear()
    save_checkpoint(done)

    elapsed = time.time() - start
    ok = counts.get("ok", 0)
    thin = counts.get("thin", 0)
    err = counts.get("error", 0)

    log.info("-" * 70)
    log.info("DONE in %.1fs", elapsed)
    log.info("  ok    : %d", ok)
    log.info("  thin  : %d   (<%d chars)", thin, MIN_THIN_CHARS)
    log.info("  error : %d", err)
    log.info("  total ## headings : %d", h2_total)
    log.info("  total list items  : %d", list_total)
    if manifest_failures:
        log.warning("  manifest rows lost : %d - run --rebuild-manifest",
                    manifest_failures)
    log.info("-" * 70)

    if failed:
        log.error("failures (%d) - re-run the same command to retry:", len(failed))
        for jid, err in failed[:20]:
            log.error("   %s -> %s", jid, err)
        if len(failed) > 20:
            log.error("   ... and %d more", len(failed) - 20)

    if err:
        return 1

    log.info("All done. Run --status for a coverage report.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
