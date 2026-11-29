"""Three small charts for the deck's "Look at the data first" slide (Nov 8, 2026), in the deck's colours.

Every value is read from outputs/results/data_look_2026-11-08 (made by analysis/data_look.py); nothing is typed in.
Inputs (read only): fig1_gap_histogram.csv, fig1_gap_histogram_stats.csv, fig3a_gap_vs_predictors.csv,
  fig3_predictor_summary.csv, fig3b_predictor_correlations.csv.
Outputs, in --out (default outputs/figures/presentations/class_deck): data_look_gap_histogram.png,
  data_look_gap_vs_drought.png, data_look_nearby_ndvi_vs_ndre.png and data_look_values.csv (every number shown, with
  its source). publish/charts/gisday.py reads data_look_gap_histogram.png from the same folder.
Usage: python publish/charts/data_look.py [--out FOLDER]   (env geog392-geoai; a few seconds)
"""

import argparse
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

matplotlib.use("Agg")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # the repository
from common.config import P, R  # noqa: E402

ap = argparse.ArgumentParser(description="Charts for the data-look slide.")
ap.add_argument(
    "--out", type=Path, default=P / "outputs" / "figures" / "presentations" / "class_deck", metavar="FOLDER"
)
OUT = ap.parse_args().out
OUT.mkdir(parents=True, exist_ok=True)
D = R / "data_look_2026-11-08"
MAROON, GRAY, LIGHT, INK = "#500000", "#8C8C8C", "#D9D9D9", "#1B1B1B"
plt.rcParams.update(
    {
        "font.family": "Arial",
        "font.size": 13,
        "axes.edgecolor": GRAY,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.dpi": 220,
        "savefig.bbox": "tight",
    }
)
vals = []


def keep(name, value, source):
    vals.append({"chart": name, "value_name": source[0], "value": value, "source": source[1]})


# 1. Histogram of the per-segment gap with the median
hist = pd.read_csv(f"{D}/fig1_gap_histogram.csv")
st = pd.read_csv(f"{D}/fig1_gap_histogram_stats.csv", index_col=0)["value"]
med, sd = st["length_weighted_median"], st["sd"]
fig, ax = plt.subplots(figsize=(5, 3.6))
ax.bar(
    hist["bin_lo"],
    hist["segments"] / 1000,
    width=hist["bin_hi"] - hist["bin_lo"],
    align="edge",
    color=GRAY,
    edgecolor="white",
    linewidth=0.3,
)
ax.axvline(0, color=INK, lw=0.8, ls=":")
ax.axvline(med, color=MAROON, lw=2.2)
ax.text(
    med - 0.004,
    ax.get_ylim()[1] * 0.97,
    f"median\n{med:+.4f}",
    ha="right",
    va="top",
    color=MAROON,
    fontsize=12,
    fontweight="bold",
)
ax.set_xlabel("Gap per segment (NDVI)")
ax.set_ylabel("Thousand segments")
fig.savefig(f"{OUT}/data_look_gap_histogram.png", facecolor="white")
plt.close(fig)
keep("gap", med, ("median gap", "fig1_gap_histogram_stats.csv length_weighted_median"))
keep("gap", sd, ("standard deviation", "fig1_gap_histogram_stats.csv sd"))
keep("gap", abs(sd / med), ("sd / |median|", "computed from the two rows above"))
keep("gap", int(st["segments"]), ("segments", "fig1_gap_histogram_stats.csv segments"))

# 2. Gap against drought
sc = pd.read_csv(f"{D}/fig3a_gap_vs_predictors.csv")
pt = pd.read_csv(f"{D}/fig3_predictor_summary.csv", index_col=0)
lo, hi = np.percentile(sc["gap_ndvi"], [0.5, 99.5])
fig, ax = plt.subplots(figsize=(5, 3.6))
ax.scatter(sc["drought_spei90d"], sc["gap_ndvi"], s=7, color=MAROON, alpha=0.3, linewidths=0)
ax.axhline(0, color=INK, lw=0.8, ls=":")
ax.set_ylim(lo, hi)
ax.set_xlabel("Drought index (SPEI 90-day; lower = drier)")
ax.set_ylabel("Gap per segment (NDVI)")
ax.text(
    0.98,
    0.04,
    f"r = {pt.loc['drought_spei90d', 'r_with_gap']:+.2f}",
    transform=ax.transAxes,
    ha="right",
    fontsize=13,
    fontweight="bold",
)
fig.savefig(f"{OUT}/data_look_gap_vs_drought.png", facecolor="white")
plt.close(fig)
keep("drought", pt.loc["drought_spei90d", "r_with_gap"], ("Pearson r, gap vs drought", "fig3_predictor_summary.csv"))
keep("drought", int(sc["drought_spei90d"].notna().sum()), ("segments plotted", "fig3a_gap_vs_predictors.csv"))

# 3. Nearby NDVI against nearby NDRE (the VIF overlap)
cor = pd.read_csv(f"{D}/fig3b_predictor_correlations.csv", index_col=0)
fig, ax = plt.subplots(figsize=(5, 3.6))
ax.scatter(sc["nearby_NDVI"], sc["nearby_NDRE"], s=7, color=MAROON, alpha=0.3, linewidths=0)
ax.set_xlabel("Nearby greenness (NDVI)")
ax.set_ylabel("Nearby red-edge (NDRE)")
r = cor.loc["nearby_NDVI", "nearby_NDRE"]
ax.text(
    0.04,
    0.96,
    f"r = {r:.3f}\nVIF {pt.loc['nearby_NDVI', 'vif']:.0f} and {pt.loc['nearby_NDRE', 'vif']:.0f}",
    transform=ax.transAxes,
    va="top",
    fontsize=13,
    fontweight="bold",
)
fig.savefig(f"{OUT}/data_look_nearby_ndvi_vs_ndre.png", facecolor="white")
plt.close(fig)
keep("overlap", r, ("Pearson r, nearby NDVI vs NDRE", "fig3b_predictor_correlations.csv"))
keep("overlap", pt.loc["nearby_NDVI", "vif"], ("VIF nearby NDVI", "fig3_predictor_summary.csv"))
keep("overlap", pt.loc["nearby_NDRE", "vif"], ("VIF nearby NDRE", "fig3_predictor_summary.csv"))
keep("overlap", len(sc), ("segments", "fig3a_gap_vs_predictors.csv"))

pd.DataFrame(vals).to_csv(f"{OUT}/data_look_values.csv", index=False)
print(pd.DataFrame(vals).to_string(index=False))
