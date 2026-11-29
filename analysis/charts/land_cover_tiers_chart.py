"""Land cover tiers: % less green than nearby land by NLCD class, with each class's 95% interval, colored by what the
paired class test (analysis/landcover_class_test.py, Holm over 66 pairs) can separate. Nov 16, 2026.

The numbers are read from the D50 land-cover table (landcover_d50_table.csv, made by analysis/landcover_d50_table.py:
per km of corridor ground, rule 1, classes with 1,000+ segments, headline basis), rounded to two decimals. Two interval
ends are 0.01 lower than in the Nov 16 figure (cultivated crops lower end 1.04, deciduous forest upper end 1.26): that
figure used values rounded a second time (1.0446 -> 1.05, 1.2645 -> 1.27). Only the class labels and the three groups
are set here, by hand, from the paired class test:
  - group colors and the notes under the chart: analysis/landcover_class_test.py (landcover_class_test.csv, Holm over
    66 pairs; shrub minus evergreen forest +0.39, 0.05 to 0.76, p_holm 0.67; both top classes beat every class
    below them; woody wetlands and mixed forest beat grassland and pasture only). Checked Nov 27.
  - not shown: herbaceous wetlands (-0.08%) and barren (-0.43%), whose intervals include 0.
Usage: python analysis/charts/land_cover_tiers_chart.py [--table FILE] [--out FILE]   (env geog392-geoai)
Writes outputs/figures/charts/Land cover tiers.png under the project folder unless --out names another file."""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # the repository
from common.config import P, R  # noqa: E402  the project folder
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ap = argparse.ArgumentParser(description="Land cover tiers chart.")
ap.add_argument(
    "--table",
    type=Path,
    default=R / "landcover_class_test_2026-11-16" / "landcover_d50_table.csv",
    metavar="FILE",
    help="the D50 land-cover table made by analysis/landcover_d50_table.py",
)
ap.add_argument(
    "--out", type=Path, default=P / "outputs" / "figures" / "charts" / "Land cover tiers.png", metavar="FILE"
)
args = ap.parse_args()
OUT = args.out
OUT.parent.mkdir(parents=True, exist_ok=True)
BROWN, TAN, TEAL, INK, MUTED, GRID = "#8C510A", "#D8B365", "#2A8279", "#1F2328", "#5F6670", "#E3E5E8"
# class in the table -> label on the chart, group. Herbaceous wetlands and barren are not drawn (intervals include 0).
CLASSES = {
    "Shrub/scrub": ("Shrub / scrub", "top"),
    "Evergreen forest": ("Evergreen forest", "top"),
    "Woody wetlands": ("Woody wetlands", "mid"),
    "Mixed forest": ("Mixed forest", "mid"),
    "Developed, open space": ("Developed, open space", "low"),
    "Cultivated crops": ("Cultivated crops", "low"),
    "Deciduous forest": ("Deciduous forest", "low"),
    "Grassland/herbaceous": ("Grassland", "low"),
    "Developed, low": ("Developed, low", "low"),
    "Pasture/hay": ("Pasture / hay", "low"),
}
tab = pd.read_csv(args.table).set_index("landcover").loc[list(CLASSES)].sort_values("pct_less", ascending=False)
# class, % less, lo95, hi95, group
ROWS = [
    (CLASSES[k][0], round(r.pct_less, 2), round(r.lo95, 2), round(r.hi95, 2), CLASSES[k][1]) for k, r in tab.iterrows()
]
COL = {"top": BROWN, "mid": TAN, "low": TEAL}

plt.rcParams.update({"font.family": "Segoe UI", "font.size": 10})
fig, ax = plt.subplots(figsize=(8, 5.6), dpi=220)
fig.subplots_adjust(left=0.27, right=0.95, top=0.8, bottom=0.23)
y = list(range(len(ROWS)))[::-1]
for yi, (name, v, lo, hi, g) in zip(y, ROWS):
    ax.barh(yi, v, height=0.62, color=COL[g], edgecolor="white", linewidth=2, zorder=2)
    ax.plot([lo, hi], [yi, yi], color=INK, lw=1.6, zorder=4, solid_capstyle="butt")
    for x in (lo, hi):
        ax.plot([x, x], [yi - 0.14, yi + 0.14], color=INK, lw=1.6, zorder=4)
    ax.text(hi + 0.06, yi, f"{v:.2f}%", va="center", ha="left", color=INK, fontsize=9)
ax.set_yticks(y, [r[0] for r in ROWS], color=INK)
ax.set_xlim(0, 3.75)
ax.set_xticks([0, 1, 2, 3], ["0%", "1%", "2%", "3%"])
ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)
ax.set_axisbelow(True)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color(MUTED)
ax.tick_params(colors=MUTED, length=0)
ax.tick_params(axis="y", colors=INK)
ax.set_xlabel("Less green than nearby land of the same type (black line = 95% interval)", color=MUTED, fontsize=9)
ax.legend(
    handles=[
        Patch(color=BROWN, label="Biggest: larger than every class below"),
        Patch(color=TAN, label="Middle: larger than grassland and pasture"),
        Patch(color=TEAL, label="Lower group: mostly cannot be told apart"),
    ],
    loc="lower right",
    frameon=False,
    fontsize=8.5,
    labelcolor=INK,
)

fig.text(
    0.03,
    0.94,
    "Shrub and evergreen forest show the biggest gaps beside pipelines",
    fontsize=13,
    fontweight="bold",
    color=INK,
)
fig.text(
    0.03,
    0.885,
    "Pasture, low-density developed land and grassland the smallest. Colors show which classes a paired test can tell apart.",
    fontsize=9.5,
    color=MUTED,
)
NOTES = [
    "Paired bootstrap over whole pipeline systems and 25 km blocks, Holm-corrected over 66 pairs. Shrub vs evergreen +0.39 points (0.05 to 0.76)",
    "does not survive the correction. The middle pair is not separated from crops or developed land; in the lower group only developed open",
    "and crops sit clearly above pasture. Not shown: herbaceous wetlands (-0.08%) and barren (-0.43%), intervals include 0.",
    "0-50 m band vs clean land 500-1,000 m away, Sentinel-2 springs 2018-2026, per km of corridor ground. First results; an association, not a cause.",
]
for k, line in enumerate(NOTES):
    fig.text(0.03, 0.105 - 0.027 * k, line, fontsize=7.5, color=MUTED)
fig.savefig(OUT, metadata={"Author": "Landon Melesky", "Software": None})
print("saved", OUT)
