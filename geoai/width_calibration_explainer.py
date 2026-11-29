"""One page for Group A: what the width check calibrates, shown on a real aerial photo (HTML printed to PDF by Chrome).

Oct 13: show the team the imagery and the calibration work they will do. The page shows one confirmed
cleared strip (the Results at a glance example, a gas line through East Texas pine forest) three ways: the 0.6 m NAIP
photo they measure, and the same photo averaged into 10 m and 30 m squares, roughly what one Sentinel-2 and one Landsat
pixel see (band averages, then NDVI). Then the plant cover across the pipe at each scale, and the arithmetic of plan
D28: the satellites measure a 100 m band; the strip's width says what share of the band is cleared; the band's
difference divided by that share is the strip's own (clearing_calibration). Every number is read from the results.
Writes outputs/checks/width_check/What your widths calibrate.pdf.
Usage: python geoai/width_calibration_explainer.py
"""

import base64
import io
import subprocess
import sys
import tempfile
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import rasterio  # noqa: E402
import shapely  # noqa: E402
from rasterio.enums import Resampling  # noqa: E402
from rasterio.transform import from_origin  # noqa: E402
from rasterio.warp import reproject  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import row_finder as rf  # noqa: E402
from common.config import P, R  # noqa: E402

EXAMPLE = "373-000942-35-0-11"  # the Results at a glance example: a confirmed strip through pine forest
CHIPS = P / "outputs" / "geoai" / "row_survey" / "chips"
OUT = P / "outputs" / "checks" / "width_check" / "What your widths calibrate.pdf"
VIEW = 160  # half-width of the view, m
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
DATA, MUTED = "#a3262a", "#5f5f5f"
plt.rcParams.update({"font.family": "Arial", "font.size": 9, "svg.fonttype": "none", "axes.edgecolor": "#9a9a9a"})


def uri(fig, dpi=220) -> str:
    b = io.BytesIO()
    fig.savefig(b, format="png", dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()


def averaged(img, transform, crs, size):
    """The photo's bands averaged into size x size m squares (the chip's own origin), then NDVI."""
    h, w = img.shape[1:]
    left, top = transform.c, transform.f
    cols, rows = int(np.ceil(w * transform.a / size)), int(np.ceil(h * -transform.e / size))
    dst = np.zeros((2, rows, cols), "float32")
    to = from_origin(left, top, size, size)
    for k, b in enumerate((0, 3)):  # red, near infrared
        reproject(
            img[b],
            dst[k],
            src_transform=transform,
            src_crs=crs,
            dst_transform=to,
            dst_crs=crs,
            resampling=Resampling.average,
        )
    ndvi = (dst[1] - dst[0]) / np.maximum(dst[1] + dst[0], 1)
    return ndvi, to


def panels():
    seg = gpd.read_file(
        P / "outputs" / "zones" / "sample_v1" / "sample.gpkg", layer="segments", where=f"segment_id = '{EXAMPLE}'"
    )
    line = seg.geometry.iloc[0]
    line = shapely.line_merge(line) if line.geom_type == "MultiLineString" else line
    with rasterio.open(CHIPS / f"{EXAMPLE}.tif") as src:
        img, tr, crs = src.read().astype("float32"), src.transform, src.crs
    off, along, middle = rf.line_frame(line, img.shape[1:], tr)
    res, prof = rf.ndvi_profile(img, off, middle)
    with rasterio.open(CHIPS / f"{EXAMPLE}_rgb.tif") as src:
        rgb = np.moveaxis(src.read(), 0, -1)
        b = src.bounds
    mid = line.interpolate(0.5, normalized=True)
    ext = (mid.x - VIEW, mid.x + VIEW, mid.y - VIEW, mid.y + VIEW)
    edges = {d: line.offset_curve(d) for d in (-50, 50)}
    strip = [line.offset_curve(res["ndvi_offset_m"] + s * res["ndvi_width_m"] / 2) for s in (-1, 1)]

    def frame(ax, title):
        ax.set_xlim(ext[0], ext[1])
        ax.set_ylim(ext[2], ext[3])
        for g in edges.values():
            ax.plot(*np.asarray(g.coords)[:, :2].T, color="white", lw=0.9, ls=(0, (2, 2)))
        ax.plot(*np.asarray(line.coords)[:, :2].T, color="#ffd23f", lw=0.8, ls=(0, (5, 3)))
        ax.set_axis_off()

    figs = []
    fig, ax = plt.subplots(figsize=(2.1, 2.1))
    ax.imshow(rgb, extent=(b.left, b.right, b.bottom, b.top))
    for g in strip:
        ax.plot(*np.asarray(g.coords)[:, :2].T, color="#ff5a4e", lw=1.1)
    ax.plot([ext[1] - 120, ext[1] - 20], [ext[2] + 18] * 2, color="white", lw=2)
    ax.text(ext[1] - 70, ext[2] + 26, "100 m", color="white", fontsize=8.5, ha="center", va="bottom", fontweight="bold")
    frame(ax, "")
    figs.append(uri(fig))
    scaled = {}
    for size, name in ((10, "10 m squares: one Sentinel-2 pixel"), (30, "30 m squares: one Landsat pixel")):
        ndvi, to = averaged(img, tr, crs, size)
        scaled[size] = (ndvi, to)
        fig, ax = plt.subplots(figsize=(2.1, 2.1))
        h, w = ndvi.shape
        ax.imshow(
            ndvi,
            extent=(to.c, to.c + w * size, to.f - h * size, to.f),
            cmap="YlGn",
            vmin=0.0,
            vmax=0.55,
            interpolation="nearest",
        )
        frame(ax, name)
        figs.append(uri(fig))

    fig, ax = plt.subplots(figsize=(3.9, 1.55))
    ax.axvspan(-50, 50, color="#f3eee9", lw=0, zorder=0)
    p = prof.dropna()
    ax.plot(p.index, p.values, color="#2f6b3a", lw=1.1, label="photo, 0.6 m")
    step = float(np.median(np.diff(p.index)))  # the profile's 2 m bins
    for size, c, ls in ((10, "#c47c2b", "-"), (30, "#4a6f8f", "--")):
        blur = p.rolling(int(round(size / step)), center=True, min_periods=1).mean()  # one pixel's width, averaged
        ax.plot(blur.index, blur.values, color=c, lw=1.5, ls=ls, label=f"one {size} m pixel")
    lo, hi = res["ndvi_offset_m"] - res["ndvi_width_m"] / 2, res["ndvi_offset_m"] + res["ndvi_width_m"] / 2
    ax.axvspan(lo, hi, color=DATA, alpha=0.16, lw=0)
    ax.text(
        0, ax.get_ylim()[1], "the 100 m band the satellites measure", ha="center", va="top", fontsize=8, color=MUTED
    )
    ax.annotate(
        f"cleared strip, {res['ndvi_width_m']:.0f} m",
        ((lo + hi) / 2, p.min()),
        xytext=(70, p.min()),
        fontsize=8.5,
        color=DATA,
        va="center",
        arrowprops=dict(arrowstyle="-", color=DATA, lw=0.6),
    )
    ax.set_xlim(-160, 160)
    ax.set_xlabel("Across the pipeline (m)", fontsize=8.5)
    ax.set_ylabel("Plant cover (NDVI)", fontsize=8.5)
    ax.tick_params(labelsize=8)
    ax.legend(fontsize=8, frameon=False, loc="lower left")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    return figs, uri(fig), res


def numbers(res) -> dict:
    cal = R / "clearing_calibration"
    w = pd.read_csv(cal / "widths.csv", index_col=0)
    c = pd.read_csv(cal / "calibrated.csv")
    row = c[(c["measure"] == "same land cover") & (c["scope"] == "pipe size") & (c["group"] == "4.5-8.6 in")].iloc[0]
    comparison = row["calibrated_gap"] / row["pct_of_comparison_ndvi"] * 100  # nearby land's NDVI
    width = w.loc["4.5-8.6 in", "cleared_width_m"]
    eb = pd.read_csv(R / "every_pipeline_record" / "ecoregion_bootstrap" / "by_ecoregion.csv")
    tx = eb[(eb["clusters"] == "T-4 permit (pipeline system)") & (eb["ecoregion"] == "Texas")].iloc[0]
    n_seg = sum(
        len(pd.read_csv(f))
        for f in (P / "outputs" / "geoai" / s / "results.csv" for s in ("row_survey", "width_survey"))
        if f.exists()
    )
    fp = pd.read_csv(cal / "footprint.csv")
    rows = "".join(
        f"<tr><td>{x:.0f} m</td><td>{x:.0f}%</td><td>{row['band_gap'] / (x / 100):+.3f}</td>"
        f"<td>{abs(row['band_gap'] / (x / 100) / comparison * 100):.0f}%</td></tr>".replace("-", "−")
        for x in (width - 5, width, width + 5)
    )
    return {
        "net_pct": f"{tx['pct_less']:.1f}",
        "band_gap": f"{row['band_gap']:+.4f}".replace("-", "−"),
        "width": f"{width:.0f}",
        "strip_gap": f"{row['band_gap'] / (width / 100):+.3f}".replace("-", "−"),
        "strip_pct": f"{abs(row['band_gap'] / (width / 100) / comparison * 100):.0f}",
        "rows": rows,
        "n_conf": int(w["confirmed_strips"].sum()),
        "n_seg": n_seg,
        "area_lo": f"{round(fp['area_km2'].iloc[1], -2):,.0f}",
        "area_hi": f"{round(fp['area_km2'].iloc[0], -2):,.0f}",
        "ex_width": f"{res['ndvi_width_m']:.0f}",
    }


HTML = """<!doctype html><html><head><meta charset="utf-8"><title>What your widths calibrate</title><style>
@page {{ size: letter; margin: 0.4in 0.55in; }}
body {{ font-family: "Segoe UI", Arial, sans-serif; color: #1b1b1b; font-size: 9.6pt; line-height: 1.36; margin: 0; }}
header {{ border-bottom: 2.5pt solid #500000; padding-bottom: 5pt; margin-bottom: 6pt; }}
.kicker {{ font-size: 8pt; letter-spacing: .08em; text-transform: uppercase; color: #500000; font-weight: 700; }}
h1 {{ font-size: 22pt; margin: 2pt 0 3pt; line-height: 1.1; }}
.dek {{ font-size: 10.3pt; color: #5f5f5f; margin: 0; }}
h2 {{ font-size: 12pt; margin: 0 0 3pt; }}
p {{ margin: 0 0 4pt; }}
.three {{ display: grid; grid-template-columns: repeat(3, 1.85in); justify-content: space-between; }}
.three img, .wide img {{ width: 100%; }}
.note {{ font-size: 8pt; color: #5f5f5f; }}
.cap {{ font-size: 8.4pt; font-weight: 600; margin-bottom: 2pt; }}
.two {{ display: grid; grid-template-columns: 1.25fr 1fr; gap: 14pt; margin-top: 4pt; align-items: start; }}
.steps {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 6pt; margin-top: 4pt; }}
.step {{ background: #f6f2ee; border-top: 3pt solid #500000; padding: 6pt 8pt; font-size: 8.6pt; line-height: 1.3; }}
.step.you {{ background: #f3e4e2; }}
.step i {{ display: block; color: #500000; font-style: normal; font-weight: 700; font-size: 8pt; }}
.step b.big {{ display: block; font-size: 17pt; color: #a3262a; line-height: 1.1; margin: 2pt 0; }}
table {{ border-collapse: collapse; width: 100%; font-size: 8.6pt; margin-top: 3pt; }}
th {{ text-align: left; color: #5f5f5f; font-weight: 600; border-bottom: 1pt solid #dcd6cf; padding: 2pt 4pt; }}
td {{ border-bottom: 1pt solid #eee9e3; padding: 2.5pt 4pt; }}
td:last-child {{ font-weight: 700; color: #a3262a; }}
.box {{ background: #f6f2ee; border-left: 3pt solid #500000; padding: 6pt 10pt; margin-top: 6pt; font-size: 8.6pt; }}
.box ul {{ margin: 3pt 0 0; padding-left: 14pt; }}
.box li {{ margin-bottom: 2pt; }}
footer {{ margin-top: 8pt; font-size: 7.4pt; color: #5f5f5f; border-top: 1pt solid #dcd6cf; padding-top: 4pt; }}
</style></head><body>
<header>
  <div class="kicker">Width check · Group A · GEOG 392 Group 10</div>
  <h1>What your measurements calibrate</h1>
  <p class="dek">The satellites can't see a pipeline clearing; they see a 100 m band around the pipe. Your widths tell us how
  much of that band is the clearing, and that turns the satellite result into the strip's own.</p>
</header>
<div class="three"><div><div class="cap">The photo you measure (0.6 m)</div><img src="{p0}"></div><div><div class="cap">10 m squares: one Sentinel-2 pixel</div><img src="{p1}"></div><div><div class="cap">30 m squares: one Landsat pixel</div><img src="{p2}"></div></div>
<p class="note" style="margin-top:3pt">One place, three ways: a natural gas line through East Texas pine forest (USDA NAIP photo,
0.6 m). Yellow dashes: the mapped pipe. White dashes: the 0–50 m band on each side, the part the satellites measure. Red
lines: the cleared strip, about {ex_width} m wide. Middle and right: the same photo averaged into 10 m and 30 m squares,
roughly what one Sentinel-2 and one Landsat pixel see (darker green = more plant cover). The strip is sharp in the photo,
blurred in the squares.</p>
<div class="two">
  <div class="wide">
    <h2>Across the pipe: the strip is a small part of the band</h2>
    <img src="{profile}">
    <p class="note">Plant cover across the pipeline in the photo, and averaged over one pixel's width. The satellites average the
    whole shaded band; the clearing (red) is only part of it, so the band's difference is smaller than the strip's.</p>
  </div>
  <div>
    <h2>Why each meter matters</h2>
    <p>For a 6-inch line, the band is {band_gap} NDVI less green than nearby land. Divided by the share of the band the
    strip fills:</p>
    <table><tr><th>Strip width</th><th>Share of the band</th><th>Strip's own difference</th><th>Less plant cover</th></tr>{rows}</table>
    <p class="note" style="margin-top:4pt">A 5 m difference in width moves the strip's estimate by a couple of points, and
    the statewide footprint of cleared land ({area_lo}–{area_hi} km²) with it. That's why the edge rule is strict.</p>
  </div>
</div>
<div class="steps">
  <div class="step"><i>1 · The satellites</i>measure the band: on every pipeline in open country, plant cover within 50 m of
  the pipe is<b class="big">{net_pct}% less</b>than on the same kind of land 500–1,000 m away.</div>
  <div class="step you"><i>2 · You</i>measure the strip in the aerial photo: for a 6-inch line, about<b class="big">{width} m</b>of the
  band's 100 m, so the band shows only about {width}% of the strip's own difference.</div>
  <div class="step"><i>3 · The calibration</i>divides: {band_gap} ÷ {width}% = {strip_gap} NDVI, about<b class="big">{strip_pct}% less</b>plant
  cover in the strip itself, if the whole difference sits inside it.</div>
</div>
<div class="box"><b>Right now the widths are thin evidence.</b> Two automatic methods (an AI image tool, SAM 2, and the dip in
plant cover) agree on only {n_conf} of {n_seg} strips. Your {n_seg} hand measurements replace that, check the AI tool, and
set the strip estimate and the footprint. To measure well:
<ul>
<li><b>Measure at the triangles,</b> straight across the strip, on the meter scale (booklet) or by clicking both edges (ArcGIS Pro).</li>
<li><b>The edge is where the tree and shrub crowns stop,</b> not their shadows; ignore a lone bush inside the strip.</li>
<li><b>Round to the nearest meter.</b> No strip, or can't tell? "No" and "Unsure" are useful answers.</li>
</ul></div>
<footer>GEOG 392/676 Group 10 · plan decision D28 · numbers read from the project's results folders · imagery: USDA NAIP · first results, not findings.</footer>
</body></html>"""


def main():
    figs, profile, res = panels()
    html = HTML.format(p0=figs[0], p1=figs[1], p2=figs[2], profile=profile, **numbers(res))
    src = Path(tempfile.gettempdir()) / "geog392_width_explainer.html"
    src.write_text(html, encoding="utf-8")
    before = OUT.stat().st_mtime if OUT.exists() else 0
    profile_dir = Path(tempfile.gettempdir()) / "geog392_chrome_print"
    subprocess.run(
        [
            str(CHROME),
            "--headless=new",
            "--disable-gpu",
            "--no-pdf-header-footer",
            f"--user-data-dir={profile_dir}",
            f"--print-to-pdf={OUT}",
            src.as_uri(),
        ],
        check=True,
        capture_output=True,
        timeout=180,
    )
    if not OUT.exists() or OUT.stat().st_mtime <= before:
        raise SystemExit(f"Chrome did not write {OUT}")
    print(OUT)


if __name__ == "__main__":
    from common.config import retired

    retired(
        "geoai/width_calibration_explainer.py",
        "The width check is closed (Nov 8): the cleared-strip figure (about 9%) it calibrated is no longer used, and its files were taken out of the shared folder on Nov 14.",
        "nothing replaces it; the headline is per km of corridor ground (analysis/ecoregion_bootstrap.py --corridor)",
    )
    main()
