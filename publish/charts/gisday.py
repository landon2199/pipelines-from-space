"""Charts for the GIS Day talk deck (Nov 17, 2026): ecoregion map, spill chart, title-slide map, backup histogram.

Every plotted value is read from a results file at run time; nothing is typed in. The spill chart reads the same rows
as class_deck.py (class deck). The ecoregion map reads the D50 per-km headline, the same file as the class deck chart.

Look (Nov 14 redesign; same rows, same values): transparent background so the charts sit on the deck page (#FAF8F5),
Calibri labels sized for the slide box they are placed in (figure inches = slide inches, so 16 pt here is 16 pt on the
slide), maroon only, no top or right spines, values written at the marks, no colour bar on the map. Two existing
images are also given the page colour (multiply blend: white becomes #FAF8F5, nothing else is redrawn): the pipeline
map for the title slide (its baked-in caption is cut off and the empty margin trimmed) and the data-look histogram.

Inputs (read only):
  outputs/results/every_pipeline_record/headline_D50/headline.csv, h2_sentinel2_v2/SUMMARY.md, h2_landsat_v2/SUMMARY.md
  data/statewide/ecoregions_epa_l3_texas.gpkg
  outputs/maps/Talk and web map pack/figures/map_network_2026.png - the measured pipelines, spring 2026, made by
    publish/charts/network_map.py (pixel-identical to the Oct 22 file, checked Nov 27, 2026); run that first.
  data_look_gap_histogram.png (--histogram) - made by publish/charts/data_look.py; run that first.
Outputs, in --out (default outputs/figures/presentations/gisday): ecoregion_map.png, spills.png, title_map.png,
  backup_histogram.png and chart_values.csv.
Usage: python publish/charts/gisday.py [--out FOLDER] [--histogram FILE]   (env geog392-geoai; about 20 s)
Fonts: Calibri and Georgia (Windows); matplotlib falls back to its default font where they are missing.
"""

import argparse
import re
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize
from PIL import Image, ImageChops

matplotlib.use("Agg")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # the repository
from common.config import ECOREGIONS, P, R  # noqa: E402

FIGS = P / "outputs" / "figures" / "presentations"
ap = argparse.ArgumentParser(description="Charts for the GIS Day talk deck.")
ap.add_argument("--out", type=Path, default=FIGS / "gisday", metavar="FOLDER")
ap.add_argument(
    "--histogram",
    type=Path,
    default=FIGS / "class_deck" / "data_look_gap_histogram.png",
    metavar="FILE",
    help="the data-look histogram made by data_look.py",
)
args = ap.parse_args()
OUT = args.out
OUT.mkdir(parents=True, exist_ok=True)
PACK = P / "outputs" / "maps" / "Talk and web map pack" / "figures"
HIST = args.histogram
INK, MUTED, MAROON, RULE, PAGE = "#1F1B1A", "#6B6461", "#500000", "#D6D3D1", "#FAF8F5"
plt.rcParams.update(
    {
        "font.family": "Calibri",
        "font.size": 16,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "savefig.dpi": 250,
        "savefig.transparent": True,
    }
)

# Same selection as make_charts_v6.py section 1: per km of corridor ground, the wider interval
h = pd.read_csv(f"{R}/every_pipeline_record/headline_D50/headline.csv")
h = h[h.estimand == "per km of corridor ground"]
h = h[h.clusters == h.headline_interval_from]
g = h.groupby("group").agg(pct=("pct_less", "first"), lo=("pct_lo95", "first"), hi=("pct_hi95", "first")).reset_index()

eco = gpd.read_file(ECOREGIONS).to_crs(6579).dissolve("us_l3name").reset_index()
eco = eco.merge(g, left_on="us_l3name", right_on="group", how="left")
# One-hue ramp, pale warm to Texas A&M maroon; regions without a value stay page-light
cmap, norm = LinearSegmentedColormap.from_list("maroon", ["#EBDAD5", "#A5675E", MAROON]), Normalize(0, 5.5)
fig, ax = plt.subplots(figsize=(6.3, 5.9))
eco.plot(
    ax=ax,
    color=[matplotlib.colors.to_hex(cmap(norm(v))) if pd.notna(v) else "#EEEAE6" for v in eco.pct],
    edgecolor=PAGE,
    lw=1.6,
)
from shapely.geometry import Point

# Label spots (lon, lat) placed by hand where the automatic spot is on a border or too tight for 16 pt text.
# Values in thin regions sit just outside Texas with a short leader line (lab = label spot, pt = point inside).
place = {
    "Western Gulf Coastal Plain": (-96.0, 29.25),
    "East Central Texas Plains": (-96.55, 30.75),
    "Cross Timbers": (-98.15, 32.55),
    "Central Great Plains": (-99.45, 33.65),
    "Edwards Plateau": (-100.2, 30.65),
    "South Central Plains": (-94.6, 31.7),
    "Southern Texas Plains": (-98.9, 28.0),
    "Chihuahuan Deserts": (-103.6, 30.6),
    "High Plains": (-102.1, 34.3),
}
leader = {
    "Texas Blackland Prairies": ((-96.55, 32.6), (-95.25, 33.1)),
    "Southwestern Tablelands": ((-100.45, 35.0), (-99.6, 35.45)),
}  # (point inside the strip, label spot)
to_m = lambda lonlat: gpd.GeoSeries([Point(*lonlat)], crs=4326).to_crs(6579).iloc[0]
for _, r in eco[eco.pct.notna()].iterrows():
    dark = r.pct >= 3.0
    txt = f"{r.pct:.1f}%"
    if r.us_l3name in leader:
        a, b = (to_m(v) for v in leader[r.us_l3name])
        ax.plot([a.x, b.x], [a.y, b.y], color=INK, lw=1.2, solid_capstyle="round")
        ax.text(b.x, b.y, " " + txt, ha="left", va="center", fontsize=17, fontweight="bold", color=INK)
        continue
    geom = r.geometry
    part = max(geom.geoms, key=lambda p: p.area) if geom.geom_type == "MultiPolygon" else geom
    pt = to_m(place[r.us_l3name]) if r.us_l3name in place else part.representative_point()
    ax.text(pt.x, pt.y, txt, ha="center", va="center", fontsize=17, fontweight="bold", color="white" if dark else INK)
ax.set_axis_off()
ax.set_aspect("equal")
fig.savefig(f"{OUT}/ecoregion_map.png", bbox_inches="tight", pad_inches=0.02)
plt.close(fig)


# Spills, first spring after (E1), all spills: the same rows as make_charts_v6.py section 5
def spill_row(path, lineno):
    ln = open(path, encoding="utf-8").read().splitlines()[lineno - 1]
    c = [x.strip() for x in ln.split("|")]
    assert c[1] == "NDVI" and c[2] == "all spills" and c[3] == "E1", c[:4]
    m = re.search(r"mean ([+-]?[\d.]+)% \[([+-]?[\d.]+), ([+-]?[\d.]+)\]", c[7])
    p = re.match(r"([<\d. ]+)", c[10])[1].strip()
    return int(c[4]), float(m[1]), float(m[2]), float(m[3]), p


sp = [
    ("Sentinel-2 (10-20 m)",) + spill_row(f"{R}/h2_sentinel2_v2/SUMMARY.md", 17),
    ("Landsat (30 m)",) + spill_row(f"{R}/h2_landsat_v2/SUMMARY.md", 19),
]
plt.rcParams.update(
    {
        "axes.edgecolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.facecolor": "none",
    }
)
fig, ax = plt.subplots(figsize=(7.2, 4.5))
ax.axvline(0, color=INK, lw=1.4)
ax.text(0.6, 1.62, "no difference", ha="left", va="center", fontsize=15, color=MUTED)
fmt = lambda v: f"{v:.1f}".replace("-", "\u2212")
for yi, (lab, n, mean, lo, hi, p) in enumerate(sp):
    ax.plot([lo, hi], [yi, yi], color=MAROON, lw=4, solid_capstyle="butt")
    for x in (lo, hi):
        ax.plot([x, x], [yi - 0.09, yi + 0.09], color=MAROON, lw=3)
    ax.plot([mean], [yi], "o", color=MAROON, ms=17, mec=PAGE, mew=2.5)
    ax.text(
        mean,
        yi + 0.36,
        f"{fmt(mean)}%",
        ha="center",
        va="center",
        fontsize=24,
        fontweight="bold",
        color=MAROON,
        family="Georgia",
    )
    ax.text(mean, yi - 0.33, f"[{fmt(lo)}, {fmt(hi)}]   {n} spills", ha="center", va="center", fontsize=16, color=INK)
ax.set_yticks([0, 1])
ax.set_yticklabels(["Sentinel-2\n(10\u201320 m)", "Landsat\n(30 m)"], fontsize=18)
ax.tick_params(axis="y", length=0, pad=10)
ax.tick_params(axis="x", labelsize=16, length=5, width=1.2)
ax.set_ylim(-0.6, 1.75)
ax.set_xlim(-40, 10)
ax.set_xticks([-40, -30, -20, -10, 0, 10])
ax.set_xticklabels([str(v).replace("-", "−") for v in [-40, -30, -20, -10, 0, 10]])
ax.set_xlabel(
    "Change at the spill site against matched spots, %\n(first spring after vs springs before; mean and 95% interval)",
    fontsize=16,
    labelpad=10,
)
fig.savefig(f"{OUT}/spills.png", bbox_inches="tight", pad_inches=0.05)
plt.close(fig)

# Existing images given the page colour (multiply: white -> #FAF8F5). Nothing in them is redrawn.
page_rgb = tuple(int(PAGE[i : i + 2], 16) for i in (1, 3, 5))


def on_page(src, dst, blank=None):
    im = Image.open(src).convert("RGBA")
    bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
    im = Image.alpha_composite(bg, im).convert("RGB")
    if blank:  # paint a box white (removes a baked-in caption)
        im.paste((255, 255, 255), blank)
    bbox = ImageChops.difference(im, Image.new("RGB", im.size, (255, 255, 255))).getbbox()
    im = im.crop(bbox)
    ImageChops.multiply(im, Image.new("RGB", im.size, page_rgb)).save(dst)
    print(dst, im.size)


# Title-slide map: the caption "Pipelines measured, spring 2026" sits in the empty lower-left corner (x < 800, y > 2350)
on_page(f"{PACK}/map_network_2026.png", f"{OUT}/title_map.png", blank=(0, 2350, 800, 2707))
on_page(HIST, f"{OUT}/backup_histogram.png")

vals = [
    (
        "ecoregion_map",
        r.group,
        round(r.pct, 2),
        round(r.lo, 2),
        round(r.hi, 2),
        "every_pipeline_record/headline_D50/headline.csv",
    )
    for r in g.itertuples()
]
vals += [("spills", r[0], r[2], r[3], r[4], f"n={r[1]}; randomization p={r[5]}") for r in sp]
pd.DataFrame(vals, columns=["chart", "item", "value", "lo", "hi", "source"]).to_csv(
    f"{OUT}/chart_values.csv", index=False
)
print(g.to_string())
