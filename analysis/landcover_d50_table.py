"""Land-cover D50 table: % less green than nearby land by NLCD class, on the headline basis (Nov 15, 2026).

For each NLCD 2021 class: the weighted median gap (0-50 m band minus the 500-1,000 m comparison ring, same class in
both) over the weighted median nearby NDVI, times 100. Each segment-class counts ring pixels x ground weight (ground
weight = 1 / measured lines within 50 m); springs before the strip appeared are dropped (rule 1); a segment-class needs
3+ springs; classes with 1,000+ segments. Intervals: 1,000 draws each of two resamplings, whole T-4 permits and 25 km
blocks, seed 392; the one shown is the wider, as the headline does.
Checks printed along the way: (a) the Oct 12 table reproduced (all springs, weight ring_px, permit resampling only) and
compared with exploration_2026-10-12/3_landcover.csv and its segment-class cache; (b) sensitivity of the point
estimates to the weights and to rule 1; (c) the statewide headline recomputed from network_segments.parquet and the
class rows pooled with the same weights (1.76% on the D50 weights).

Inputs (read only):
  the spring-level class table (--cache; default landcover_class_springs.parquet in the default output folder), made
    by analysis/landcover_class_springs.py (run that first)
  outputs/agent/network_segments.parquet, outputs/results/every_pipeline_record/headline_D50/sharing.csv,
  outputs/results/exploration_2026-10-12/3_segment_class.parquet and 3_landcover.csv (for check a)
Outputs, in --out (default outputs/results/landcover_class_test_2026-11-16):
  landcover_d50_table.csv (the table: landcover, nlcd, segments, gap, comparison_ndvi, pct_less, lo95, hi95,
    interval_from, permit_lo/hi, block_lo/hi), landcover_oct12_reproduced.csv, landcover_d50_sensitivity.csv.
  analysis/charts/land_cover_tiers_chart.py reads landcover_d50_table.csv.
Usage: python analysis/landcover_d50_table.py [--out FOLDER] [--cache FILE]   (env geog392-geoai; about 1 minute)
Recovered on Nov 27, 2026 from the scratch script that made the Nov 15 table (second half; the first half is
landcover_class_springs.py). The table reproduces the Nov 15 values (shrub 2.95, evergreen forest 2.57 ... barren
-0.43) with two exceptions in the Nov 15 write-up, which rounded the printed three-decimal values a second time:
cultivated crops lower end 1.0446 (written 1.05) and deciduous forest upper end 1.2645 (written 1.27).
"""

import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the repository
from common.config import AGENT, R  # noqa: E402

warnings.simplefilter("ignore", RuntimeWarning)
OLD = R / "exploration_2026-10-12"
D50 = R / "every_pipeline_record" / "headline_D50"
OUT = R / "landcover_class_test_2026-11-16"
CACHE = OUT / "landcover_class_springs.parquet"
NLCD = {
    11: "Open water",
    21: "Developed, open space",
    22: "Developed, low",
    31: "Barren",
    41: "Deciduous forest",
    42: "Evergreen forest",
    43: "Mixed forest",
    52: "Shrub/scrub",
    71: "Grassland/herbaceous",
    81: "Pasture/hay",
    82: "Cultivated crops",
    90: "Woody wetlands",
    95: "Herbaceous wetlands",
}
DRAWS = 1000
BLOCK_M = 25_000


def wmedian(v, w):
    o = np.argsort(v)
    c = np.cumsum(w[o])
    return float(v[o][np.searchsorted(c, c[-1] / 2)])


def per_segment_class(sp, seg, rule1):
    s = sp
    if rule1:
        s = s.merge(seg[["segment_id", "strip_appeared"]], on="segment_id", how="inner")
        s = s[~(s["strip_appeared"].notna() & (s["year"] < s["strip_appeared"]))]
    c = (
        s.groupby(["segment_id", "landcover"])
        .agg(
            diff=("diff", "median"),
            comp=("NDVI_mean_comp", "median"),
            ring_px=("NDVI_count_ring", "median"),
            springs=("year", "size"),
        )
        .reset_index()
    )
    return c[c["springs"] >= 3]


# ---------------- estimation ------------------------------------------------------------------------------------------
class Med:
    def __init__(self, v):
        self.o = np.argsort(v, kind="stable")
        self.sv = v[self.o]

    def __call__(self, w):
        c = np.cumsum(w[self.o])
        return self.sv[min(np.searchsorted(c, c[-1] / 2), len(self.sv) - 1)]


def pct_ci(v, cp, w, clusters, rng):
    mg, mc = Med(v), Med(cp)
    est = -mg(w) / mc(w) * 100
    out = {}
    for name, key in clusters.items():
        codes, uniq = pd.factorize(key)
        n = len(uniq)
        d = np.empty(DRAWS)
        for b in range(DRAWS):
            ww = w * np.bincount(rng.integers(0, n, n), minlength=n)[codes]
            d[b] = -mg(ww) / mc(ww) * 100 if ww.sum() > 0 else np.nan
        out[name] = tuple(np.nanpercentile(d, [2.5, 97.5]))
    return est, mg(w), mc(w), out


def table(c, wcol, min_seg, clusters_for, rng, wfun=None):
    rows = []
    for lc, part in c.groupby("landcover"):
        if lc not in NLCD or len(part) < min_seg:
            continue
        v, cp = part["diff"].to_numpy(float), part["comp"].to_numpy(float)
        w = wfun(part)
        est, gap, comp, ci = pct_ci(v, cp, w, clusters_for(part), rng)
        widest = max(ci, key=lambda k: ci[k][1] - ci[k][0])
        rows.append(
            {
                "landcover": NLCD[lc],
                "nlcd": lc,
                "segments": len(part),
                "gap": gap,
                "comparison_ndvi": comp,
                "pct_less": est,
                "lo95": ci[widest][0],
                "hi95": ci[widest][1],
                "interval_from": widest,
                **{f"{k}_lo": ci[k][0] for k in ci},
                **{f"{k}_hi": ci[k][1] for k in ci},
            }
        )
    return pd.DataFrame(rows).sort_values("pct_less", ascending=False).reset_index(drop=True)


def main(out=OUT, cache=CACHE):
    t0 = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    seg = pd.read_parquet(
        AGENT / "network_segments.parquet",
        columns=[
            "segment_id",
            "T4PERMIT",
            "strip_appeared",
            "ground_weight",
            "ground_m",
            "piece_m",
            "gap_s2",
            "comparison_ndvi",
            "ecoregion",
        ],
    )
    shr = pd.read_csv(D50 / "sharing.csv", usecols=["segment_id", "x", "y"])
    seg = seg.merge(shr, on="segment_id", how="left")
    assert seg["x"].notna().all()
    seg["block"] = (
        np.floor(seg["x"] / BLOCK_M).astype(int).astype(str)
        + "_"
        + np.floor(seg["y"] / BLOCK_M).astype(int).astype(str)
    )
    seg["permit"] = seg["T4PERMIT"].fillna("(none)").where(seg["T4PERMIT"].astype(str).str.strip() != "", "(none)")
    sp = pd.read_parquet(cache)
    print(f"springs table {sp.shape} {time.time() - t0:.0f}s", flush=True)

    # --- (a) reproduce Oct 12: all springs, weight ring_px, permit resample ---
    rng = np.random.default_rng(392)
    c_all = per_segment_class(sp, seg, rule1=False)
    old_cache = pd.read_parquet(OLD / "3_segment_class.parquet")
    chk = old_cache.merge(c_all, on=["segment_id", "landcover"], how="outer", suffixes=("_old", "_new"), indicator=True)
    print("cache rows old/new:", len(old_cache), len(c_all), "both:", (chk["_merge"] == "both").sum())
    b = chk[chk["_merge"] == "both"]
    print(
        "max |diff| cache vs rebuilt: diff",
        np.abs(b["diff_old"] - b["diff_new"]).max(),
        "comp",
        np.abs(b["comp_old"] - b["comp_new"]).max(),
    )
    c1 = c_all.merge(seg[["segment_id", "T4PERMIT", "permit", "block", "ground_weight", "piece_m"]], on="segment_id")
    t_old = table(
        c1,
        "ring_px",
        300,
        lambda p: {"permit": p["permit"].to_numpy()},
        rng,
        wfun=lambda p: p["ring_px"].to_numpy(float),
    )
    ref = pd.read_csv(OLD / "3_landcover.csv")
    cmp_old = t_old.merge(ref, on="nlcd", suffixes=("_re", "_ref"))
    cmp_old["d_pct"] = cmp_old["pct_less_re"] - cmp_old["pct_less_ref"]
    print(
        cmp_old[
            [
                "landcover_re",
                "segments_re",
                "segments_ref",
                "pct_less_re",
                "pct_less_ref",
                "d_pct",
                "lo95_re",
                "lo95_ref",
                "hi95_re",
                "hi95_ref",
            ]
        ]
        .round(3)
        .to_string()
    )
    t_old.to_csv(out / "landcover_oct12_reproduced.csv", index=False)

    # --- (b) D50 ---
    clusters = lambda p: {"permit": p["permit"].to_numpy(), "block": p["block"].to_numpy()}
    rng = np.random.default_rng(392)
    c_r1 = per_segment_class(sp, seg, rule1=True).merge(
        seg[["segment_id", "T4PERMIT", "permit", "block", "ground_weight", "piece_m"]], on="segment_id"
    )
    print("segments x class after rule 1:", len(c_r1), "vs all springs:", len(c1))
    wB = lambda p: p["ring_px"].to_numpy(float) * p["ground_weight"].to_numpy(float)
    wC = lambda p: p["piece_m"].to_numpy(float) * p["ground_weight"].to_numpy(float)
    primary = table(c_r1, "ring_px*gw", 1000, clusters, rng, wfun=wB)
    primary.to_csv(out / "landcover_d50_table.csv", index=False)
    print(primary.round(3).to_string())

    # sensitivity: point estimates only (no bootstrap) for other choices
    def pts(c, wf):
        out = {}
        for lc, part in c.groupby("landcover"):
            if lc in NLCD and len(part) >= 1000:
                v, cp, w = part["diff"].to_numpy(float), part["comp"].to_numpy(float), wf(part)
                out[NLCD[lc]] = -wmedian(v, w) / wmedian(cp, w) * 100
        return pd.Series(out)

    sens = pd.DataFrame(
        {
            "oct12_weights_all_springs": pts(c1, lambda p: p["ring_px"].to_numpy(float)),
            "oct12_weights_rule1": pts(c_r1, lambda p: p["ring_px"].to_numpy(float)),
            "D50_all_springs": pts(c1, wB),
            "D50_rule1_primary": pts(c_r1, wB),
            "D50_rule1_km_x_gw": pts(c_r1, wC),
            "D50_rule1_km_x_gw_equal_seg": pts(c_r1, lambda p: p["ground_weight"].to_numpy(float)),
        }
    )
    print(sens.round(2).to_string())
    sens.to_csv(out / "landcover_d50_sensitivity.csv")

    # --- (c) statewide ---
    h = seg.dropna(subset=["gap_s2", "comparison_ndvi"])
    print(
        "headline recompute: segments",
        len(h),
        "pct",
        -wmedian(h["gap_s2"].to_numpy(float), h["ground_m"].to_numpy(float))
        / wmedian(h["comparison_ndvi"].to_numpy(float), h["ground_m"].to_numpy(float))
        * 100,
    )
    print(
        "headline per km mapped pipe (no twin drop):",
        -wmedian(h["gap_s2"].to_numpy(float), h["piece_m"].to_numpy(float))
        / wmedian(h["comparison_ndvi"].to_numpy(float), h["piece_m"].to_numpy(float))
        * 100,
    )
    for name, c, wf in [
        ("class rows, Oct12 weights, all springs", c1, lambda p: p["ring_px"].to_numpy(float)),
        ("class rows, D50 primary weights, rule 1", c_r1, wB),
        ("class rows, D50 km x gw, rule 1", c_r1, wC),
    ]:
        v, cp, w = c["diff"].to_numpy(float), c["comp"].to_numpy(float), wf(c)
        print(
            f"statewide pooled {name}: rows {len(c)}, gap {wmedian(v, w):+.4f}, comp {wmedian(cp, w):.3f}, pct {-wmedian(v, w) / wmedian(cp, w) * 100:.2f}"
        )
    # pooled with the same interval method
    rng = np.random.default_rng(392)
    v, cp, w = c_r1["diff"].to_numpy(float), c_r1["comp"].to_numpy(float), wB(c_r1)
    est, g, cc, ci = pct_ci(v, cp, w, {"permit": c_r1["permit"].to_numpy(), "block": c_r1["block"].to_numpy()}, rng)
    print("pooled D50 interval:", est, ci)
    # share of rows by class and the number of classes per segment
    print("classes per segment (rule 1 table):", c_r1.groupby("segment_id").size().describe().round(2).to_dict())
    print("segments in table:", c_r1["segment_id"].nunique(), "of", len(h))
    print(
        "class share of D50 weight:\n",
        (c_r1.assign(w=wB(c_r1)).groupby("landcover")["w"].sum() / wB(c_r1).sum())
        .round(3)
        .rename(index=NLCD)
        .sort_values(ascending=False)
        .head(8),
    )
    print(f"done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=OUT, metavar="FOLDER", help="folder for the output CSVs")
    ap.add_argument("--cache", type=Path, default=CACHE, metavar="FILE", help="the spring-level class table (parquet)")
    a = ap.parse_args()
    main(a.out, a.cache)
