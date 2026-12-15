"""One-off inspection script: understand listing + job detail page structure."""

from pathlib import Path
from playwright.sync_api import sync_playwright

OUT = Path(__file__).parent / "_inspection"
OUT.mkdir(exist_ok=True)

LISTING_URL = (
    "https://southasiacareers.deloitte.com/go/Deloitte-India/718244/25/"
    "?q=&sortColumn=referencedate&sortDirection=desc"
)
JOB_URL = (
    "https://southasiacareers.deloitte.com/job/Bengaluru-Senior-Associate-Engineering-"
    "Foundry-&-Managed-Services-Bengaluru-Engineering-as-a-Service-Op/50711244/"
)


def dump(page, name):
    html = page.content()
    (OUT / f"{name}.html").write_text(html, encoding="utf-8")
    print(f"saved {name}.html ({len(html)} chars)")


with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    ctx = browser.new_context(
        user_agent=(
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
        ),
        viewport={"width": 1366, "height": 900},
    )
    page = ctx.new_page()

    # ---------- LISTING PAGE ----------
    print("=== listing page ===")
    page.goto(LISTING_URL, wait_until="networkidle", timeout=60000)
    page.wait_for_timeout(2000)
    dump(page, "listing")

    # Anchor inventory: which anchors point at /job/ paths?
    anchors = page.eval_on_selector_all(
        "a",
        """els => els.map(a => ({href: a.href, text: (a.innerText||'').trim().slice(0,80),
                                cls: a.className, parent: a.parentElement ? a.parentElement.className : ''}))"""
    )
    job_anchors = [a for a in anchors if "/job/" in a["href"]]
    print(f"total anchors: {len(anchors)}, job anchors: {len(job_anchors)}")
    for a in job_anchors[:10]:
        print("  ", a)

    # How many job cards / result rows?
    for sel in [
        "li.job-tile", ".job-tile", "li[data-job-id]", ".search-result",
        ".job-result", "tr.job", ".card", "ul.jobs li", ".jobListing",
    ]:
        n = page.locator(sel).count()
        if n:
            print(f"  selector {sel!r} -> {n}")

    # Pagination controls
    pag = page.eval_on_selector_all(
        "a, button",
        """els => els.map(e => ({tag: e.tagName, text: (e.innerText||'').trim().slice(0,30),
                                href: e.href || '', cls: (e.className||'').toString().slice(0,60)}))
           .filter(o => /next|prev|page|\\d+|›|»|→/i.test(o.text + ' ' + o.cls))""",
    )
    print("pagination-ish elements:")
    for o in pag[:25]:
        print("  ", o)

    # Any total-count text?
    body_text = page.inner_text("body")
    (OUT / "listing.txt").write_text(body_text, encoding="utf-8")
    for line in body_text.splitlines():
        if any(k in line.lower() for k in ["result", "job", "opening", "of "]):
            t = line.strip()
            if t and len(t) < 120:
                print("  text:", t)

    # ---------- JOB DETAIL PAGE ----------
    print("\n=== job detail page ===")
    page.goto(JOB_URL, wait_until="networkidle", timeout=60000)
    page.wait_for_timeout(2000)
    dump(page, "job")
    (OUT / "job.txt").write_text(page.inner_text("body"), encoding="utf-8")

    # Try known job-board field labels
    for label in ["Location", "Experience", "Employment Type", "Job Type",
                  "Requisition", "Primary Location", "Schedule", "Degree"]:
        loc = page.get_by_text(label, exact=False)
        print(f"  label {label!r}: {loc.count()} match(es)")

    # Definition lists / tables / labelled divs
    dl = page.eval_on_selector_all(
        "dl, table tr, .job-details div, [class*=detail] div",
        """els => els.slice(0, 40).map(e => (e.innerText||'').trim().replace(/\\s+/g,' ').slice(0,140))""",
    )
    print("detail-ish blocks:")
    for d in dl[:30]:
        if d:
            print("   -", d)

    browser.close()

print("\ndone ->", OUT)
