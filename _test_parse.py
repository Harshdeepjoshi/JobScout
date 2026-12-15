"""Unit tests for the description field parser."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.stdout.reconfigure(encoding="utf-8")

import script_2_extract_details as m

cases = [
    # (name, html, expected_field, expected_value_or_None)
    (
        "B: label bolded, value outside",
        "<p><strong>Role:</strong>&nbsp;Java Full Stack Developer</p>",
        "role", "Java Full Stack Developer",
    ),
    (
        "B: experience with en-dash",
        "<p><strong>Experience:</strong>4\u20138 Years</p>",
        "experience", "4\u20138 Years",
    ),
    (
        "A: label AND value inside one strong",
        "<p><strong>Location\u00a0 \u00a0 \u00a0 \u00a0:\u00a0Bengaluru</strong></p>",
        "location", "Bengaluru",
    ),
    (
        "A: designation variant",
        "<p><strong>Designation :\u00a0\u00a0Assistant Manager</strong></p>",
        "role", "Assistant Manager",
    ),
    (
        "C: plain bullet, no bold",
        "<p>\u00b7 Location- Pan India</p>",
        "location", "Pan India",
    ),
    (
        "C: employment type plain",
        "<p>Employment Type: Full-time</p>",
        "employment_type", "Full-time",
    ),
    # --- negatives: must NOT be captured ---
    (
        "NEG: 'Location and Way of Working' is a heading, not a location",
        "<p><strong>Location and Way of Working:</strong> hybrid</p>",
        "location", None,
    ),
    (
        "NEG: 'Role Purpose' is a heading, not the role",
        "<p><strong>Role Purpose</strong> drive revenue</p>",
        "role", None,
    ),
    (
        "NEG: bolded skill list must not become a label",
        "<p><strong>ReactJS</strong> and <strong>Docker</strong></p>",
        "role", None,
    ),
    # --- real-world sample from a live page ---
    (
        "real: bullet header block",
        "<p>\u2022 Job requisition ID : 116318 \u2022 Location : Bengaluru Eco space "
        "\u2022 Entity : Deloitte South Asia LLP</p>",
        "location", "Bengaluru Eco space",
    ),
    (
        "REGRESSION: header location must beat a later section repeat",
        '<span>\u2022 <strong>Location</strong>: Bengaluru Eco space </span><br>'
        "<ul><li><strong>Location: PAN India</strong></li></ul>",
        "location", "Bengaluru Eco space",
    ),
    (
        "REGRESSION: <strong>Role:</strong> value must still be read",
        "<p><strong>Role:</strong> Java Full Stack Developer</p>",
        "role", "Java Full Stack Developer",
    ),
]

fails = 0
for name, html, field, expected in cases:
    fields, _ = m.parse_description(html)
    got = fields.get(field)
    ok = (got == expected) or (expected is None and not got)
    if not ok:
        fails += 1
    mark = "PASS" if ok else "FAIL"
    print(f"[{mark}] {name}")
    if not ok:
        print(f"         expected {expected!r} got {got!r}  all={fields}")

print()
# requisition id plain-text fallback
f, _ = m.parse_description("<p>\u2022 Job requisition ID : 116318 \u2022 Location : X</p>")
print("requisition_id ->", repr(f.get("requisition_id")))

# full offline parse of the saved real page
html_text = Path("_inspection/job.html").read_text(encoding="utf-8")
rec = m.extract_job(html_text, "https://x/job/50711244/", "50711244")
print("\nreal page:")
for k in ("job_title", "role", "experience", "location", "employment_type",
          "requisition_id", "posted_location", "date_posted", "apply_url"):
    print(f"   {k:16}: {rec[k]!r}")

print(f"\n{len(cases) - fails}/{len(cases)} assertions passed")
sys.exit(1 if fails else 0)
