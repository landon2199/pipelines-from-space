"""Plan D34 (2): Landsat put on the Sentinel-2 scale, and the land beside pipelines every spring from 2008 to 2026.

Reads two corridor.py runs on the same 3,499 sample segments: Sentinel-2 (CORRIDOR, springs 2018-2026) and Landsat
(corridor_sample_v1_landsat_19springs, springs 2008-2026, made by
  python corridor.py --results <stats folder> --pattern "sample_v1_landsat_per_image_*.csv" --sample <sample_v1>
                     --out <results>/corridor_sample_v1_landsat_19springs --indices NDVI NDMI SAVI MNDWI BSI)
and, for each index both satellites measure (NDVI, NDMI, SAVI, MNDWI, BSI) and the 0-50 m band's like-for-like gap:
  1. the fit: in the nine springs both measured, every segment-spring's Landsat gap against its Sentinel-2 gap, a
     reduced major axis line (both carry noise; slope = sign(r) x SD(Sentinel-2) / SD(Landsat), design-weighted), with
     a stratified bootstrap over segments;
  2. the scaled series: every Landsat segment-spring put on the Sentinel-2 scale with that line; per spring, the
     statewide weighted median of the raw Landsat gaps, the scaled ones and (2018-2026) the Sentinel-2 ones, with
     stratified bootstrap intervals;
  3. the trend: the Theil-Sen slope of the scaled statewide series over 2008-2026 per decade, with Kendall's tau.
Both the raw and the scaled Landsat values are kept. Plan D37's rule 1 applies (data_rules.py): a segment's springs
before its cleared strip appeared are left out. Writes outputs/results/landsat_scaling/: fit.csv, by_spring.csv,
trend.csv, figure_<index>.png and SUMMARY.md.
Usage: python landsat_scaling.py [--landsat <segment_spring.csv>] [--boot 500]
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import data_rules  # noqa: E402
from common.config import CORRIDOR, R  # noqa: E402
from common.gaps import read_ring  # noqa: E402
from common.stats import bootstrap, strata_groups, wmedian  # noqa: E402

OUT = R / "landsat_scaling"
LANDSAT = R / "corridor_sample_v1_landsat_19springs" / "segment_spring.csv"
INDICES = ["NDVI", "NDMI", "SAVI", "MNDWI", "BSI"]
OVERLAP = range(2018, 2027)
COLS = ["segment_id", "year", "ring", "index", "diff_same_lc", "stratum", "weight"]


def wstats(x, y, w):
    w = w / w.sum()
    mx, my = (w * x).sum(), (w * y).sum()
    sx, sy = np.sqrt((w * (x - mx) ** 2).sum()), np.sqrt((w * (y - my) ** 2).sum())
    r = (w * (x - mx) * (y - my)).sum() / (sx * sy)
    slope = np.sign(r) * sy / sx
    return slope, my - slope * mx, r


def fit(pairs: pd.DataFrame, rng, boot: int) -> dict:
    """Reduced major axis of Sentinel-2 (y) on Landsat (x), with a stratified bootstrap over segments."""
    x, y, w = pairs["landsat"].to_numpy(), pairs["s2"].to_numpy(), pairs["weight"].to_numpy()
    slope, icpt, r = wstats(x, y, w)
    segs = pairs.drop_duplicates("segment_id")
    rows_of = pairs.groupby("segment_id").indices
    groups = strata_groups(segs["stratum"])
    ids = segs["segment_id"].to_numpy()

    def one(pick):
        k = np.concatenate([rows_of[s] for s in ids[pick]])
        return wstats(x[k], y[k], w[k])[:2]

    draws = np.array(bootstrap(one, groups, boot, rng))
    lo, hi = np.percentile(draws, [2.5, 97.5], axis=0)
    return {
        "slope": slope,
        "slope_lo": lo[0],
        "slope_hi": hi[0],
        "intercept": icpt,
        "intercept_lo": lo[1],
        "intercept_hi": hi[1],
        "r": r,
        "pairs": len(pairs),
        "segments": len(segs),
    }


def statewide(d: pd.DataFrame, value: str, rng, boot: int) -> tuple[float, float, float]:
    d = d.dropna(subset=[value])
    v, w = d[value].to_numpy(float), d["weight"].to_numpy(float)
    est = wmedian(v, w)
    draws = bootstrap(lambda k: wmedian(v[k], w[k]), strata_groups(d["stratum"]), boot, rng)
    return est, *np.percentile(draws, [2.5, 97.5])


def figure(t: pd.DataFrame, index: str, path: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 3.4), dpi=200)
    ax.axhline(0, color="#999999", lw=0.8)
    for col, label, color, ls in [
        ("landsat_raw", "Landsat, raw (30 m)", "#bdbdbd", "--"),
        ("landsat_scaled", "Landsat, on the Sentinel-2 scale", "#2166ac", "-"),
        ("s2", "Sentinel-2 (10-20 m)", "#b2182b", "-"),
    ]:
        s = t.dropna(subset=[col])
        ax.plot(s["year"], s[col], ls, color=color, lw=1.6, marker="o", ms=3, label=label)
        if f"{col}_lo" in s:
            ax.fill_between(s["year"], s[f"{col}_lo"], s[f"{col}_hi"], color=color, alpha=0.15, lw=0)
    ax.set_xticks(range(2008, 2027, 2))
    ax.set_ylabel(f"0-50 m band minus nearby land ({index})")
    ax.set_title(f"Land beside Texas pipelines, every spring 2008-2026 ({index}, statewide, 95% intervals)", fontsize=9)
    ax.legend(fontsize=7, frameon=False)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def main(a):
    rng = np.random.default_rng(392)
    OUT.mkdir(parents=True, exist_ok=True)
    strips = data_rules.load_strips()  # plan D37 rule 1: no pipeline, no measurement
    s2 = data_rules.before_strip_removed(read_ring(CORRIDOR / "segment_spring.csv", "0-50 m", INDICES, COLS), strips)
    ls = data_rules.before_strip_removed(read_ring(a.landsat, "0-50 m", INDICES, COLS), strips)
    fits, springs, trends = [], [], []
    for index in INDICES:
        si, li = s2[s2["index"] == index], ls[ls["index"] == index]
        if si.empty or li.empty:
            continue
        pairs = li.merge(si[["segment_id", "year", "diff_same_lc"]], on=["segment_id", "year"], suffixes=("", "_s2"))
        pairs = pairs[pairs["year"].isin(OVERLAP)].rename(columns={"diff_same_lc": "landsat", "diff_same_lc_s2": "s2"})
        pairs = pairs.dropna(subset=["landsat", "s2"])
        f = fit(pairs, rng, a.boot)
        fits.append({"index": index, **f})
        li = li.assign(scaled=f["intercept"] + f["slope"] * li["diff_same_lc"])
        for year in sorted(set(li["year"]) | set(si["year"])):
            row = {"index": index, "year": int(year)}
            ly = li[li["year"] == year]
            for col, d, value in [
                ("landsat_raw", ly, "diff_same_lc"),
                ("landsat_scaled", ly, "scaled"),
                ("s2", si[si["year"] == year], "diff_same_lc"),
            ]:
                if len(d.dropna(subset=[value])):
                    row[col], row[f"{col}_lo"], row[f"{col}_hi"] = statewide(d, value, rng, a.boot)
            springs.append(row)
        t = pd.DataFrame([r for r in springs if r["index"] == index]).sort_values("year")
        figure(t, index, OUT / f"figure_{index}.png")
        sc = t.dropna(subset=["landsat_scaled"])
        if len(sc) >= 5:
            ts = stats.theilslopes(sc["landsat_scaled"], sc["year"])
            tau = stats.kendalltau(sc["year"], sc["landsat_scaled"])
            trends.append(
                {
                    "index": index,
                    "springs": len(sc),
                    "first": int(sc["year"].min()),
                    "last": int(sc["year"].max()),
                    "slope_per_decade": ts.slope * 10,
                    "lo": ts.low_slope * 10,
                    "hi": ts.high_slope * 10,
                    "kendall_tau": tau.statistic,
                    "p": tau.pvalue,
                }
            )
    fits, springs, trends = pd.DataFrame(fits), pd.DataFrame(springs), pd.DataFrame(trends)
    fits.to_csv(OUT / "fit.csv", index=False)
    springs.to_csv(OUT / "by_spring.csv", index=False)
    trends.to_csv(OUT / "trend.csv", index=False)
    L = [
        f"# Every spring 2008-2026: Landsat on the Sentinel-2 scale (plan D34; {pd.Timestamp.today():%Y-%m-%d})",
        "",
        "The 0-50 m band minus nearby land (same land cover), the 3,499 sample segments, design-weighted. The fit uses the "
        "springs both satellites measured (2018-2026). Plan D37's rule 1 applies: a segment's springs before its "
        "cleared strip appeared are left out (outputs/results/data_rules). First results, not findings.",
        "",
        "| Index | Segment-springs in the fit | r | Slope [95%] | Intercept [95%] |",
        "|---|---|---|---|---|",
    ]
    for r in fits.itertuples():
        L.append(
            f"| {r.index} | {r.pairs:,} | {r.r:.2f} | {r.slope:.2f} [{r.slope_lo:.2f}, {r.slope_hi:.2f}] | "
            f"{r.intercept:+.4f} [{r.intercept_lo:+.4f}, {r.intercept_hi:+.4f}] |"
        )
    both = springs.dropna(subset=["landsat_scaled", "s2"]) if len(springs) else springs
    if len(both):
        L += [
            "",
            "Check of the scaling where both satellites measured: each spring's statewide value, scaled Landsat minus "
            "Sentinel-2.",
            "",
            "| Index | Springs | Mean difference | Largest difference |",
            "|---|---|---|---|",
        ]
        for index, g in both.assign(dif=both["landsat_scaled"] - both["s2"]).groupby("index", sort=False):
            L.append(f"| {index} | {len(g)} | {g['dif'].mean():+.4f} | {g['dif'].abs().max():.4f} |")
    if len(trends):
        L += ["", "| Index | Springs | Trend per decade, scaled [95%] | Kendall's tau (p) |", "|---|---|---|---|"]
        for r in trends.itertuples():
            L.append(
                f"| {r.index} | {r.springs} ({r.first}-{r.last}) | {r.slope_per_decade:+.4f} [{r.lo:+.4f}, {r.hi:+.4f}] | "
                f"{r.kendall_tau:+.2f} ({r.p:.3f}) |"
            )
    L += [
        "",
        "Spring by spring (raw Landsat, scaled Landsat and Sentinel-2, with intervals): by_spring.csv and "
        "figure_<index>.png. Landsat 7's scan-line gaps (2012, and part of the record from 2003) are left as missing "
        "pixels; Landsat has no red-edge band.",
    ]
    (OUT / "SUMMARY.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--landsat", type=Path, default=LANDSAT, help="the Landsat corridor run's segment_spring.csv")
    ap.add_argument("--boot", type=int, default=500)
    main(ap.parse_args())
