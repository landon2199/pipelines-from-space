"""One-page instructions for the width check's ArcGIS Pro kit (HTML printed to PDF by Chrome).

Writes "How to measure in ArcGIS Pro.pdf" into outputs/checks/width_check/ArcGIS Pro kit/ and into each booklet
folder, with a real view from the kit (_staging/example_view.png, exported from Booklet A1's project).
Usage: python geoai/width_kit_guide.py
"""

import base64
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import width_check as wc  # noqa: E402

KIT = wc.OUT / "ArcGIS Pro kit"
NAME = "How to measure in ArcGIS Pro.pdf"
CHROME = next(
    (
        p
        for p in [
            Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
            Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        ]
        if p.exists()
    ),
    None,
)

STEPS = [
    (
        "Before you start (about 5 minutes)",
        [
            "Copy your folder (<b>Booklet A1</b>, <b>A2</b> or <b>A3</b>) from <i>projects › outputs › checks › width_check › "
            "ArcGIS Pro kit</i> to your computer, for example to Documents. Work on that copy, not inside Google Drive: a "
            "geodatabase can break if Drive syncs it while you edit.",
            "Double-click <b>Width check A1.aprx</b> (A2, A3) to open it in ArcGIS Pro, signed in with your TAMU account.",
            "Turn on snapping so your clicks land exactly on the line: <b>Edit</b> tab › <b>Snapping</b>: snapping on, "
            "and <b>Edge</b> checked.",
            "<b>Map</b> tab › <b>Bookmarks</b>: the list (W237, W060, …) is your booklet's order.",
        ],
    ),
    (
        "For each strip (about 30 seconds)",
        [
            "Click the next bookmark. The <b>cyan line</b>, labeled with the strip's ID, is where you measure. The dashed "
            "yellow line is the mapped pipeline.",
            "<b>Edit</b> tab › <b>Create</b> › <b>Edges (click here)</b> › Point. Click the strip's two edges on the cyan "
            "line, in either order. Edge rule: the edge of the tree and shrub crowns, not their shadows; ignore a lone bush "
            "inside the strip.",
            "Answer the questions: right-click <b>Transects (measure here)</b> › <b>Attribute Table</b>, find the strip's "
            "ID and pick <b>Cleared strip?</b> (Yes / No / Unsure), <b>How sure?</b> and <b>Notes</b>. No strip, or "
            "can't tell? Answer No or Unsure and place no points.",
            "A mistake? <b>Ctrl+Z</b> undoes it, or select the point (<b>Edit</b> › <b>Select</b>) and press "
            "<b>Delete</b>. Save often: <b>Edit</b> tab › <b>Save</b>.",
        ],
    ),
    (
        "When you're done",
        [
            "Save, close ArcGIS Pro, right-click <b>Width check A1.gdb</b> › <b>Send to</b> › <b>Compressed (zipped) "
            "folder</b>, and email the zip to the project lead. The widths are worked out from your points "
            "automatically; nothing to type.",
        ],
    ),
]

HTML = """<!doctype html><html><head><meta charset="utf-8"><style>
@page {{ size: letter; margin: 0.5in 0.6in; }}
body {{ font-family: "Segoe UI", Arial, sans-serif; color: #1b1b1b; font-size: 10pt; line-height: 1.38; margin: 0; }}
h1 {{ font-size: 20pt; margin: 0 0 2pt; }}
.dek {{ color: #5f5f5f; font-size: 10.5pt; margin: 0 0 8pt; border-bottom: 2.5pt solid #500000; padding-bottom: 6pt; }}
h2 {{ font-size: 12pt; color: #500000; margin: 9pt 0 3pt; }}
ol {{ margin: 0; padding-left: 18pt; }}
li {{ margin-bottom: 3.5pt; }}
.row {{ display: grid; grid-template-columns: 1fr 2.55in; gap: 14pt; align-items: start; }}
.row img {{ width: 100%; border: 1pt solid #ccc; }}
.cap {{ font-size: 8pt; color: #5f5f5f; margin-top: 2pt; }}
.note {{ background: #f6f2ee; border-left: 3pt solid #500000; padding: 6pt 9pt; margin-top: 10pt; font-size: 9.5pt; }}
</style></head><body>
<h1>Width check in ArcGIS Pro</h1>
<p class="dek">The same strips and the same rules as your PDF booklet, measured on screen with snapping instead of
reading the printed scale. Use this or the booklet, not both. GEOG 392 Group 10.</p>
<div class="row"><div>{first}</div><div><img src="{img}"><div class="cap">What a bookmark shows: the strip's NAIP photo,
the cyan transect where you measure (W131 here), and the mapped pipeline, dashed yellow.</div></div></div>
{rest}
<div class="note"><b>Same rules as the booklet.</b> Page 1 of your PDF booklet says what a cleared strip looks like
and what to do when it isn't clear (two strips, a road or fence, a field edge, off the photo). Each transect runs
120 m either side of the mapped line, like the booklet's scale. ArcGIS Pro runs on Windows: on a Mac, use the booklet
or a campus lab computer.</div>
</body></html>"""


def section(title, items, start):
    lis = "".join(f"<li>{s}</li>" for s in items)
    return f'<h2>{title}</h2><ol start="{start}">{lis}</ol>', start + len(items)


def main():
    img = "data:image/png;base64," + base64.b64encode((KIT / "_staging" / "example_view.png").read_bytes()).decode()
    first, n = section(*STEPS[0], 1)
    rest = ""
    for title, items in STEPS[1:]:
        s, n = section(title, items, n)
        rest += s
    src = Path(tempfile.gettempdir()) / "geog392_width_kit_guide.html"
    src.write_text(HTML.format(first=first, rest=rest, img=img), encoding="utf-8")
    pdf = KIT / NAME
    before = pdf.stat().st_mtime if pdf.exists() else 0
    profile = Path(tempfile.gettempdir()) / "geog392_chrome_print"
    subprocess.run(
        [
            str(CHROME),
            "--headless=new",
            "--disable-gpu",
            "--no-pdf-header-footer",
            f"--user-data-dir={profile}",
            f"--print-to-pdf={pdf}",
            src.as_uri(),
        ],
        check=True,
        capture_output=True,
        timeout=180,
    )
    if not pdf.exists() or pdf.stat().st_mtime <= before:
        raise SystemExit(f"Chrome did not write {pdf}")
    for folder in sorted(KIT.glob("Booklet A*")):
        shutil.copy(pdf, folder / NAME)
    print(pdf)


if __name__ == "__main__":
    from common.config import retired

    retired(
        "geoai/width_kit_guide.py",
        "The width check is closed (Nov 8): the cleared-strip figure (about 9%) it calibrated is no longer used, and its files were taken out of the shared folder on Nov 14.",
        "nothing replaces it; the headline is per km of corridor ground (analysis/ecoregion_bootstrap.py --corridor)",
    )
    main()
