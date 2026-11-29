"""Annual NDVI gap, every Texas pipeline with clean comparison land, springs 2008-2026 (Nov 16, 2026).
Values: read from outputs/agent/network_record.parquet, column gap_ground_rule1 (per km of corridor ground, the headline weighting);
(The hard-coded list this replaced matched the table 19 of 19 on Nov 17, 2026.)
The footnote trends are Theil-Sen slopes with 95% intervals on the plotted values, computed below (not in trends.csv). Env geog392-geoai. Writes outputs/figures/charts/ in the project folder."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # the repository
from common.config import P  # noqa: E402  the project folder
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from scipy.stats import theilslopes

OUT = P / "outputs" / "figures" / "charts" / "Annual NDVI gap 2008-2026.png"
OUT.parent.mkdir(parents=True, exist_ok=True)
import pandas as pd  # noqa: E402

REC = pd.read_parquet(
    P / "outputs" / "agent" / "network_record.parquet", columns=["year", "gap_ground_rule1"]
).sort_values("year")
YEARS = REC.year.astype(int).tolist()
GAP = REC.gap_ground_rule1.tolist()
assert YEARS == list(range(2008, 2027)), YEARS
BROWN, INK, MUTED, GRID, ERA = "#8C510A", "#1F2328", "#5F6670", "#E3E5E8", "#F3F4F6"

plt.rcParams.update({"font.family": "Segoe UI", "font.size": 10})
fig, ax = plt.subplots(figsize=(8, 4.6), dpi=220)
fig.subplots_adjust(left=0.1, right=0.97, top=0.8, bottom=0.2)

ax.axvspan(2007.5, 2017.5, color=ERA, zorder=0)
ax.text(2012.5, -0.0006, "Landsat (adjusted to the Sentinel-2 scale)", ha="center", va="top", color=MUTED, fontsize=8.5)
ax.text(2022, -0.0006, "Sentinel-2", ha="center", va="top", color=MUTED, fontsize=8.5)
ax.axhline(0, color=MUTED, lw=1)
ax.text(2026.4, 0.0002, "0 = as green as nearby land", ha="right", va="bottom", color=MUTED, fontsize=8)

ax.plot(YEARS, GAP, color=BROWN, lw=2, zorder=3, solid_capstyle="round")
ax.scatter(YEARS, GAP, s=22, color=BROWN, edgecolor="white", linewidth=1.2, zorder=4)
for yr, dy, va in [(2008, 0.0006, "bottom"), (2020, -0.0006, "top"), (2026, 0.0006, "bottom")]:
    v = GAP[YEARS.index(yr)]
    ax.annotate(f"{v:.4f}".replace("-", "\u2212"), (yr, v), (yr, v + dy), ha="center", va=va, color=INK, fontsize=8.5)

ax.set_xlim(2007.5, 2026.6)
ax.set_ylim(-0.012, 0.0012)
ax.set_xticks([2008, 2010, 2012, 2014, 2016, 2018, 2020, 2022, 2024, 2026])
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.3f}".replace("-", "\u2212") if v else "0"))
ax.set_yticks([0, -0.004, -0.008, -0.012])
ax.grid(axis="y", color=GRID, lw=0.8, zorder=1)
ax.set_axisbelow(True)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color(MUTED)
ax.tick_params(colors=MUTED, length=0)
ax.set_ylabel("NDVI gap", color=MUTED)

fig.text(
    0.1,
    0.94,
    "Pipeline strips were less green than nearby land in every spring, 2008\u20132026",
    fontsize=13,
    fontweight="bold",
    color=INK,
)
fig.text(
    0.1,
    0.875,
    "NDVI gap: the 0\u201350 m strip minus clean land 500\u20131,000 m away, same land cover. Below 0 = less green.",
    fontsize=9.5,
    color=MUTED,
)


def decade_trend(y0, y1):
    """Theil-Sen slope per decade with its 95% interval, on the plotted values for springs y0 to y1."""
    i, j = YEARS.index(y0), YEARS.index(y1) + 1
    slope, _, lo, hi = theilslopes(GAP[i:j], YEARS[i:j], alpha=0.95)
    return [f"{10 * v:+.4f}".replace("-", "\u2212") for v in (slope, lo, hi)]


(a, alo, ahi), (b, blo, bhi) = decade_trend(2008, 2017), decade_trend(2018, 2026)
print(ascii(("trends per decade", a, alo, ahi, b, blo, bhi)))
fig.text(
    0.1,
    0.075,
    f"Trend per decade: 2008\u20132017 {a} (95% {alo} to {ahi}), the gap widened; "
    f"2018\u20132026 {b} (95% {blo} to {bhi}), no clear trend.",
    fontsize=8,
    color=MUTED,
)
fig.text(
    0.1,
    0.035,
    "Every Texas pipeline with clean comparison land (241,000 to 293,000 1 km segments a spring), per km "
    "of corridor ground. First results.",
    fontsize=8,
    color=MUTED,
)
fig.savefig(OUT, metadata={"Author": "Landon Melesky", "Software": None})
print("saved", OUT)
