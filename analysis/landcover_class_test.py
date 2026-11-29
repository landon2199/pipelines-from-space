"""Paired test of the land-cover class differences on the headline basis (D50), Nov 16, 2026.

Same classes, weights and rule 1 as the D50 land-cover table of Nov 15 (ring pixels x ground weight; springs before
the strip appeared dropped; segment-class needs 3+ springs; classes with 1,000+ segments). For every pair of classes
A and B the difference is (% less in A) - (% less in B). Each bootstrap draw resamples whole T-4 permits (and,
separately, 25 km blocks) ONCE and applies the same draw to every class, so a segment that sits in two classes moves
with both (paired). Interval shown: the wider of the two resamplings, as the headline does. p: two-sided bootstrap p,
the larger of the two. Holm correction over all pairs (family-wise 5%). Seed 392, 10,000 draws.

Inputs (read only):
  outputs/agent/network_segments.parquet                   segment_id, T4PERMIT, strip_appeared, ground_weight
  outputs/results/every_pipeline_record/headline_D50/sharing.csv   segment_id, x, y (EPSG:6579, for the 25 km blocks)
  the spring-level class table (--cache; default: landcover_class_springs.parquet in the default output folder below),
    made by analysis/landcover_class_springs.py from the Sentinel-2 wall exports (run that first)
Output: landcover_class_test.csv (66 pairs) in --out (default outputs/results/landcover_class_test_2026-11-16).
Check: the printed class estimates must be the D50 table: shrub 2.95, evergreen forest 2.57, woody wetlands 1.60 ...
barren -0.43; the run printed 28 of 66 pairs differing after Holm.
Usage: python analysis/landcover_class_test.py [--out FOLDER] [--cache FILE]   (env geog392-geoai; about 90 s, under 2 GB)
"""

import argparse
import itertools
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the repository
from common.config import AGENT, R  # noqa: E402

D50 = R / "every_pipeline_record" / "headline_D50"
OUT = R / "landcover_class_test_2026-11-16"
CACHE = OUT / "landcover_class_springs.parquet"
NLCD = {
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
DRAWS, BLOCK_M, SEED = 10_000, 25_000, 392


class Med:
    """Weighted median with the sort done once (same rule as landcover_d50.py)."""

    def __init__(self, v):
        self.o = np.argsort(v, kind="stable")
        self.sv = v[self.o]

    def __call__(self, w):
        c = np.cumsum(w[self.o])
        return self.sv[min(np.searchsorted(c, c[-1] / 2), len(self.sv) - 1)]


def main(out=OUT, cache=CACHE):
    t0 = time.time()
    seg = pd.read_parquet(
        AGENT / "network_segments.parquet", columns=["segment_id", "T4PERMIT", "strip_appeared", "ground_weight"]
    )
    seg = seg.merge(pd.read_csv(D50 / "sharing.csv", usecols=["segment_id", "x", "y"]), on="segment_id", how="left")
    assert seg["x"].notna().all()
    seg["block"] = (
        np.floor(seg["x"] / BLOCK_M).astype(int).astype(str)
        + "_"
        + np.floor(seg["y"] / BLOCK_M).astype(int).astype(str)
    )
    seg["permit"] = seg["T4PERMIT"].fillna("(none)").where(seg["T4PERMIT"].astype(str).str.strip() != "", "(none)")

    s = pd.read_parquet(cache).merge(seg[["segment_id", "strip_appeared"]], on="segment_id", how="inner")
    s = s[~(s["strip_appeared"].notna() & (s["year"] < s["strip_appeared"]))]  # rule 1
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
    c = c[c["springs"] >= 3].merge(seg[["segment_id", "permit", "block", "ground_weight"]], on="segment_id")
    n_seg = c.groupby("landcover").size()
    classes = [lc for lc in NLCD if n_seg.get(lc, 0) >= 1000]
    print(f"rows {len(c):,}; classes {len(classes)}; {time.time() - t0:.0f}s", flush=True)

    codes = {k: pd.factorize(c[k])[0] for k in ("permit", "block")}
    parts = {}
    for lc in classes:
        m = (c["landcover"] == lc).to_numpy()
        w = (c["ring_px"] * c["ground_weight"]).to_numpy(float)[m]
        parts[lc] = (
            Med(c["diff"].to_numpy(float)[m]),
            Med(c["comp"].to_numpy(float)[m]),
            w,
            {k: v[m] for k, v in codes.items()},
        )
    est = {lc: -g(w) / cp(w) * 100 for lc, (g, cp, w, _) in parts.items()}

    draws = {}
    for k in ("permit", "block"):
        rng = np.random.default_rng(SEED)
        n = codes[k].max() + 1
        d = np.empty((len(classes), DRAWS))
        for b in range(DRAWS):
            mult = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)  # one draw, shared by every class
            for i, lc in enumerate(classes):
                g, cp, w, cc = parts[lc]
                ww = w * mult[cc[k]]
                d[i, b] = -g(ww) / cp(ww) * 100 if ww.sum() > 0 else np.nan
            if b % 2000 == 0:
                print(f"  {k} draw {b} {time.time() - t0:.0f}s", flush=True)
        draws[k] = d

    rows = []
    for (i, a), (j, bb) in itertools.combinations(enumerate(classes), 2):
        if est[a] < est[bb]:
            (i, a), (j, bb) = (j, bb), (i, a)  # bigger gap first
        r = {"class_a": NLCD[a], "class_b": NLCD[bb], "pct_a": est[a], "pct_b": est[bb], "difference": est[a] - est[bb]}
        ps = {}
        for k, d in draws.items():
            dd = d[i] - d[j]
            dd = dd[~np.isnan(dd)]
            r[f"{k}_lo"], r[f"{k}_hi"] = np.percentile(dd, [2.5, 97.5])
            ps[k] = min(1.0, 2 * min((dd <= 0).mean(), (dd >= 0).mean()))
        wide = max(("permit", "block"), key=lambda k: r[f"{k}_hi"] - r[f"{k}_lo"])
        r.update(lo95=r[f"{wide}_lo"], hi95=r[f"{wide}_hi"], interval_from=wide, p=max(ps.values()))
        rows.append(r)
    t = pd.DataFrame(rows).sort_values("p", kind="stable").reset_index(drop=True)
    m = len(t)
    adj = np.maximum.accumulate([min(1.0, (m - k) * p) for k, p in enumerate(t["p"])])  # Holm step-down
    t["p_holm"] = adj
    t["differs_holm_5pct"] = t["p_holm"] < 0.05
    t = t.sort_values(["pct_a", "pct_b"], ascending=False).reset_index(drop=True)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    t.to_csv(out / "landcover_class_test.csv", index=False)
    print("\nclass estimates (must match the D50 land-cover table of Nov 15):")
    for lc in sorted(classes, key=lambda x: -est[x]):
        print(f"  {NLCD[lc]:24s} {est[lc]:6.2f}  segments {n_seg[lc]:,}")
    pd.set_option("display.width", 250)
    print(
        t[["class_a", "class_b", "difference", "lo95", "hi95", "p", "p_holm", "differs_holm_5pct"]].round(3).to_string()
    )
    print(f"pairs {m}; differ after Holm {int(t['differs_holm_5pct'].sum())}; done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=OUT, metavar="FOLDER", help="folder for landcover_class_test.csv")
    ap.add_argument("--cache", type=Path, default=CACHE, metavar="FILE", help="the spring-level class table (parquet)")
    a = ap.parse_args()
    main(a.out, a.cache)
