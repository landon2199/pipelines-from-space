"""Charts for the 10-slide class deck (Nov 8, 2026): ecoregion gaps, distance profile, spring series, drivers, spills.

Every plotted value is read from a results file at run time (path in the source column of chart_values.csv); nothing
is typed in. The model-D line in the spring chart is refit here from the series (OLS, HC3).

Inputs (read only, under outputs/results):
  every_pipeline_record/headline_D50/headline.csv, corridor_sample_v1_9springs_pooled/SUMMARY.md,
  models_2026-11/trend_sensor_break/series.csv, indices_2026-11-07/ml_a_permutation_importance.csv,
  h2_sentinel2_v2/SUMMARY.md (line 17) and h2_landsat_v2/SUMMARY.md (line 19).
Outputs, in --out (default outputs/figures/presentations/class_deck): ecoregions.png, distance.png, springs.png,
  drivers.png, spills.png and chart_values.csv (every plotted number with its source).
Usage: python publish/charts/class_deck.py [--out FOLDER]   (env geog392-geoai; a few seconds)
"""

import argparse
import re
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import statsmodels.formula.api as smf

matplotlib.use("Agg")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # the repository
from common.config import P, R  # noqa: E402

ap = argparse.ArgumentParser(description="Charts for the class deck.")
ap.add_argument(
    "--out", type=Path, default=P / "outputs" / "figures" / "presentations" / "class_deck", metavar="FOLDER"
)
OUT = ap.parse_args().out
OUT.mkdir(parents=True, exist_ok=True)
MAROON, RED, GRAY, LIGHT, INK = "#500000", "#A3262A", "#8C8C8C", "#D9D9D9", "#1B1B1B"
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


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.png", facecolor="white")
    plt.close(fig)


# 1. Headline and ecoregions: per km of corridor ground; headline interval = wider of permit and 25 km block intervals
h = pd.read_csv(f"{R}/every_pipeline_record/headline_D50/headline.csv")
h = h[h.estimand == "per km of corridor ground"]
h = h[h.clusters == h.headline_interval_from]  # the wider of the permit and 25 km block intervals, as in SUMMARY.md
g = h.groupby("group").agg(pct=("pct_less", "first"), lo=("pct_lo95", "first"), hi=("pct_hi95", "first")).reset_index()
eco = g[~g.group.isin(["Texas", "Texas, lone pipes", "Texas, shared corridors"])].sort_values("pct")
tx = g[g.group == "Texas"].iloc[0]
fig, ax = plt.subplots(figsize=(7.4, 5.0))
y = list(range(len(eco)))
ax.barh(y, eco.pct, color=MAROON, height=0.62)
ax.errorbar(eco.pct, y, xerr=[eco.pct - eco.lo, eco.hi - eco.pct], fmt="none", ecolor=INK, elinewidth=1.2, capsize=3)
ax.axvline(tx.pct, color=RED, ls="--", lw=1.4)
ax.text(tx.pct + 0.08, len(eco) - 0.45, f"All Texas {tx.pct:.2f}%", color=RED, fontsize=12, va="center")
ax.set_yticks(y)
ax.set_yticklabels(eco.group, fontsize=12)
for yi, (p, hi) in enumerate(zip(eco.pct, eco.hi)):
    ax.text(
        hi + 0.08,
        yi,
        f"{p:.2f}%",
        va="center",
        fontsize=11,
        color=INK,
        bbox=dict(facecolor="white", edgecolor="none", pad=1.2),
        zorder=5,
    )
ax.set_xlabel("Percent less green than matched land 500-1,000 m away (95% interval)")
ax.set_xlim(0, 7)
save(fig, "ecoregions")
for _, r in g.iterrows():
    vals.append(
        (
            "ecoregions",
            r.group,
            round(r.pct, 2),
            round(r.lo, 2),
            round(r.hi, 2),
            "every_pipeline_record/headline_D50/headline.csv",
        )
    )

# 2. Distance profile: NDVI, same land cover, Sentinel-2 sample (SUMMARY lines 7-10)
lines = open(f"{R}/corridor_sample_v1_9springs_pooled/SUMMARY.md", encoding="utf-8").read().splitlines()
hdr_i = next(i for i, ln in enumerate(lines) if ln.startswith("| ring |"))
hdr = [c.strip() for c in lines[hdr_i].split("|")]
col = hdr.index("NDVI (same land cover)")
rows = []
for ln in lines[hdr_i + 2 : hdr_i + 6]:
    c = [x.strip() for x in ln.split("|")]
    m = re.match(r"([+-][\d.]+) \[([+-][\d.]+), ([+-][\d.]+)\] n=(\d+)", c[col])
    rows.append((c[1], float(m[1]), float(m[2]), float(m[3]), int(m[4])))
d = pd.DataFrame(rows, columns=["band", "gap", "lo", "hi", "n"])
fig, ax = plt.subplots(figsize=(7.4, 4.6))
x = list(range(len(d)))
ax.axhline(0, color=GRAY, lw=1)
ax.errorbar(x, d.gap, yerr=[d.gap - d.lo, d.hi - d.gap], fmt="o", color=MAROON, ms=10, elinewidth=2, capsize=5)
for xi, gp in enumerate(d.gap):
    ax.text(xi + 0.12, gp, f"{gp:+.4f}", va="center", fontsize=12, color=INK)
ax.set_xticks(x)
ax.set_xticklabels([b.replace("-", "\u2013") for b in d.band], fontsize=13)
ax.set_xlabel("Distance from the pipeline")
ax.set_ylabel("NDVI gap against matched land\n500-1,000 m away (95% interval)")
ax.set_xlim(-0.4, len(d) - 0.4)
save(fig, "distance")
for r in d.itertuples():
    vals.append(
        (
            "distance",
            r.band,
            r.gap,
            r.lo,
            r.hi,
            f"corridor_sample_v1_9springs_pooled/SUMMARY.md line {hdr_i + 3 + r.Index}; n={r.n}",
        )
    )

# 3. Every spring 2008-2026 with model D (OLS, HC3): gap ~ dec + s2 + statewide_departure
s = pd.read_csv(f"{R}/models_2026-11/trend_sensor_break/series.csv")
fit = smf.ols("gap ~ dec + s2 + statewide_departure", data=s).fit(cov_type="HC3", use_t=True)
s["fitted"] = fit.fittedvalues
fig, ax = plt.subplots(figsize=(7.6, 4.6))
ls_, s2_ = s[s.s2 == 0], s[s.s2 == 1]
ax.axhline(0, color=GRAY, lw=1)
ax.bar(ls_.year, ls_.gap, color="#B5B5B5", width=0.7, label="Landsat, put on the Sentinel-2 scale")
ax.bar(s2_.year, s2_.gap, color=MAROON, width=0.7, label="Sentinel-2")
ax.plot(s.year, s.fitted, color=INK, marker="o", ms=4, lw=1.6, label="Model fit: time + sensor + statewide greenness")
ax.set_ylabel("NDVI gap, 0-50 m minus matched land")
ax.set_xticks([2008, 2011, 2014, 2017, 2020, 2023, 2026])
ax.set_ylim(-0.0145, 0.001)
ax.legend(frameon=False, fontsize=11, loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=2)
save(fig, "springs")
for r in s.itertuples():
    vals.append(
        (
            "springs",
            r.year,
            round(r.gap, 5),
            round(r.fitted, 5),
            "",
            "models_2026-11/trend_sensor_break/series.csv; model D refit",
        )
    )
vals.append(("springs", "model D adj R2", round(fit.rsquared_adj, 3), "", "", "refit here; models.csv"))
for t in fit.params.index:
    vals.append(("springs", f"D {t}", fit.params[t], fit.pvalues[t], "", "refit here; models.csv"))

# 4. Drivers: random forest permutation importance, NDVI gap (ML(a), 1,915 segments, permit-grouped 5-fold)
imp = pd.read_csv(f"{R}/indices_2026-11-07/ml_a_permutation_importance.csv")
imp = imp[(imp.outcome == "NDVI gap") & (imp.model == "random forest")]
imp = imp.sort_values("importance_mean", ascending=False).head(5).iloc[::-1]
names = {
    "drought_spei90d": "Drought index (90-day SPEI)",
    "nearby_NDVI": "Greenness of the nearby land",
    "share_forest": "Forest share",
    "ecoregion": "Ecoregion",
    "diameter_in": "Pipe diameter",
    "share_shrub": "Shrub share",
    "slope_deg": "Slope",
    "elevation_m": "Elevation",
    "twi": "Wetness index (TWI)",
    "hand_m": "Height above drainage",
}
fig, ax = plt.subplots(figsize=(7.0, 4.4))
ax.barh([names.get(f, f) for f in imp.feature], imp.importance_mean, color=MAROON, height=0.6)
for yi, v in enumerate(imp.importance_mean):
    ax.text(v + 0.0015, yi, f"{v:.3f}", va="center", fontsize=12)
ax.set_xlabel("Drop in held-out R\u00b2 when the feature is shuffled")
ax.set_xlim(0, imp.importance_mean.max() * 1.25)
save(fig, "drivers")
for r in imp.itertuples():
    vals.append(
        (
            "drivers",
            r.feature,
            r.importance_mean,
            r.importance_min_fold,
            r.folds_positive,
            "indices_2026-11-07/ml_a_permutation_importance.csv",
        )
    )


# 5. Spills, first spring after (E1), all spills: mean % against matched spots [95% t], randomization p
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
fig, ax = plt.subplots(figsize=(7.4, 3.2))
ax.axvline(0, color=GRAY, lw=1)
for yi, (lab, n, mean, lo, hi, p) in enumerate(sp):
    ax.errorbar([mean], [yi], xerr=[[mean - lo], [hi - mean]], fmt="o", color=MAROON, ms=11, elinewidth=2.2, capsize=6)
    ax.text(hi + 1.2, yi, f"{mean:.1f}%  [{lo:.1f}, {hi:.1f}]   {n} spills", va="center", fontsize=12)
ax.set_yticks([0, 1])
ax.set_yticklabels([r[0] for r in sp], fontsize=13)
ax.set_ylim(-0.6, 1.6)
ax.set_xlim(-36, 26)
ax.set_xlabel(
    "Change at the spill site against matched spots on the same pipeline,\nfirst spring after vs springs before (% of the spots' greenness; mean, 95% interval)"
)
save(fig, "spills")
for r in sp:
    vals.append(("spills", r[0], r[2], r[3], r[4], f"n={r[1]}; randomization p={r[5]}"))

pd.DataFrame(vals, columns=["chart", "item", "value", "lo_or_fitted_or_p", "hi_or_extra", "source"]).to_csv(
    f"{OUT}/chart_values.csv", index=False
)
print(fit.summary().tables[1])
print("adj R2", round(fit.rsquared_adj, 3))
print(sp)
print(d)
print(eco[["group", "pct", "lo", "hi"]].to_string(index=False))
