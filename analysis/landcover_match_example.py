"""Worked example of the like-for-like land-cover match on the segment drawn on the design slide
(373-000942-35-0-11, South Central Plains; the photo is projects/presentations/assets/buffers_map.png, made by
code/docs/handout.py slide_maps). Recomputes the matched gap with the same formula as
analysis/every_pipeline_record.py gap_and_comparison() from the census exports, next to the all-ground gap, and checks it
against every_pipeline_record/segment_spring.parquet. Writes beside itself.
Run: python analysis/landcover_match_example.py (the repo venv)"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the repository
from common.config import P  # noqa: E402  the project folder

HERE = P / "outputs/results/models_2026-11/slide3_landcover_match"
O = P / "outputs"
HERE.mkdir(parents=True, exist_ok=True)  # a clean project folder has no results folder yet
SEG = "373-000942-35-0-11"
NAMES = {21: "Developed, open space", 22: "Developed, low", 42: "Evergreen forest", 52: "Shrub/scrub", 71: "Grassland"}
census = pd.read_parquet(O / "results/every_pipeline_record/segment_spring.parquet").set_index("segment_id").loc[SEG]
rows, cls = [], []
for y in range(2018, 2027):
    d = pd.read_csv(
        O / f"geog392_zone_stats/wall_35_south_central_plains_wall_{y}.csv",
        usecols=["zone_id", "landcover", "NDVI_mean", "NDVI_count"],
    )
    d = d[d.zone_id.str.startswith(SEG + "_r0-50") | d.zone_id.str.startswith(SEG + "_r500-1000")].copy()
    d["which"] = np.where(d.zone_id.str.endswith("_r0-50"), "band", "comparison")
    w = d.pivot_table(index="landcover", columns="which", values=["NDVI_mean", "NDVI_count"], aggfunc="first")
    both = w.dropna()
    wt = np.minimum(both[("NDVI_count", "band")], both[("NDVI_count", "comparison")])
    matched = float(((both[("NDVI_mean", "band")] - both[("NDVI_mean", "comparison")]) * wt).sum() / wt.sum())
    b, c = d[d.which == "band"], d[d.which == "comparison"]
    allg = float(
        (b.NDVI_mean * b.NDVI_count).sum() / b.NDVI_count.sum()
        - (c.NDVI_mean * c.NDVI_count).sum() / c.NDVI_count.sum()
    )
    rows.append(
        {
            "spring": y,
            "matched_gap": matched,
            "all_ground_gap": allg,
            "matched_pixels": int(wt.sum()),
            "census_value": float(census[f"S{y}"]),
            "same_as_census": bool(np.isclose(matched, census[f"S{y}"], atol=1e-12)),
        }
    )
    for lc_, r in w.iterrows():
        cls.append(
            {
                "spring": y,
                "landcover": int(lc_),
                "class": NAMES.get(int(lc_), str(lc_)),
                "band_pixels": r[("NDVI_count", "band")],
                "comparison_pixels": r[("NDVI_count", "comparison")],
                "band_ndvi": r[("NDVI_mean", "band")],
                "comparison_ndvi": r[("NDVI_mean", "comparison")],
                "used": bool(pd.notna(r[("NDVI_count", "band")]) and pd.notna(r[("NDVI_count", "comparison")])),
            }
        )
g, k = pd.DataFrame(rows), pd.DataFrame(cls)
g.to_csv(HERE / "gaps_by_spring.csv", index=False)
k.to_csv(HERE / "classes_by_spring.csv", index=False)
print(g.round(4).to_string(index=False))
print(k[k.spring == 2024].round(3).to_string(index=False))
print("medians 2018-2026: matched", round(g.matched_gap.median(), 4), "all ground", round(g.all_ground_gap.median(), 4))

# chart: spring 2024 per class, band vs comparison NDVI; classes with no partner greyed
t = k[k.spring == 2024].set_index("landcover").loc[[42, 52, 71, 21, 22]]
fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=200)
x = np.arange(len(t))
wd = 0.38
ax.bar(x - wd / 2, t.band_ndvi, wd, color=["#a33a3a" if u else "#bbbbbb" for u in t.used], label="0-50 m band")
ax.bar(x + wd / 2, t.comparison_ndvi.fillna(0), wd, color="#4f8a4f", label="Comparison ring, 500-1,000 m")
for i, (lc_, r) in enumerate(t.iterrows()):
    ax.text(i - wd / 2, r.band_ndvi + 0.015, f"{int(r.band_pixels)} px", ha="center", fontsize=7.5)
    ax.text(
        i + wd / 2,
        (0 if pd.isna(r.comparison_ndvi) else r.comparison_ndvi) + 0.015,
        "none" if pd.isna(r.comparison_pixels) else f"{int(r.comparison_pixels)} px",
        ha="center",
        fontsize=7.5,
    )
ax.set_xticks(x, [NAMES[i].replace(", ", ",\n") for i in t.index], fontsize=8)
ax.set_ylabel("NDVI, spring 2024", fontsize=9)
ax.set_ylim(0, 0.95)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(fontsize=8, frameon=False, loc="upper right")
ax.text(3.5, 0.62, "No partner in the ring:\nleft out", ha="center", fontsize=8, color="#666666")
fig.tight_layout()
fig.savefig(HERE / "classes_2024.png")
print("wrote classes_2024.png")
