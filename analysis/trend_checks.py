"""Plan D34 follow-up: two checks on the 2008-2026 trend in the land beside pipelines, and the trend by ecoregion.

The 0-50 m band's NDVI gap (same land cover) grew from about -0.004 (2008-2012) to about -0.008 (2021-2026)
(landsat_scaling.py). Before calling that a change on the ground, two other causes are checked:
  A. The satellites. Landsat 8 arrived in 2013, when the gap stepped. (1) Landsat 7 imaged every spring 2008-2023, so
     its own series crosses the switch on one sensor: the step (2013-2017 minus 2008-2012) and the trend in Landsat 7
     alone against all Landsat. (2) In springs two sensors share (Landsat 5 and 7 in 2008-2011, 7 and 8 in 2013-2023, 8
     and 9 in 2022-2026), the same segment in the same spring measured by each: does one read a bigger gap?
  B. Only where a pipeline existed (no pipeline, no measurement). The sample is
     today's network, so a line dug in 2019 counted as "pipeline" in 2008. Plan D37's rule 1 (data_rules.py) leaves out
     a segment's springs before its strip appeared. The trend three ways: every segment-spring (before the rule); the
     network as it stood each spring (the rule); and only pipelines there the whole record (segments whose strip
     appeared during the record left out entirely): the cleanest test of whether land beside existing pipelines changed.
  C. Ecoregions. Vegetation differs across Texas, so each ecoregion gets its own gap (Sentinel-2, 2018-2026), its own
     Landsat-to-Sentinel-2 line (reduced major axis, as in landsat_scaling.py) and its own trend 2008-2026.
A and C use the data after rule 1 as well.
Trends are Theil-Sen slopes of the yearly design-weighted medians, per decade, with Kendall's tau, as in
landsat_scaling.py; steps and sensor differences have 95% stratified-bootstrap intervals over segments.
Writes outputs/results/trend_checks/. The per-sensor pairing of the per-image exports is cached in
segment_spring_by_spacecraft.csv (rebuild with --rebuild).
Usage: python trend_checks.py [--boot 500] [--rebuild]
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import corridor  # noqa: E402
import data_rules  # noqa: E402
import landsat_scaling  # noqa: E402
from common.config import CORRIDOR, R, SAMPLE, STATS  # noqa: E402
from common.gaps import read_ring  # noqa: E402
from common.rings import label  # noqa: E402
from common.stats import bootstrap, strata_groups, wmedian  # noqa: E402

OUT = R / "trend_checks"
LANDSAT = R / "corridor_sample_v1_landsat_19springs" / "segment_spring.csv"
COLS = ["segment_id", "year", "ring", "index", "diff_same_lc"]
SENSORS = {"LANDSAT_5": "Landsat 5", "LANDSAT_7": "Landsat 7", "LANDSAT_8": "Landsat 8", "LANDSAT_9": "Landsat 9"}
PAIRS = [
    ("LANDSAT_5", "LANDSAT_7", "2008-2011"),
    ("LANDSAT_8", "LANDSAT_7", "2013-2017"),
    ("LANDSAT_8", "LANDSAT_7", "2018-2023"),
    ("LANDSAT_9", "LANDSAT_8", "2022-2026"),
]


# ---- data ----------------------------------------------------------------------------------------------------------
def by_spacecraft(rebuild: bool) -> pd.DataFrame:
    """Each segment's 0-50 m NDVI gap per spring, measured by each Landsat separately (corridor.py's pairing, run on
    one spacecraft's images at a time)."""
    path = OUT / "segment_spring_by_spacecraft.csv"
    if path.exists() and not rebuild:
        return pd.read_csv(path)
    tables = []
    for f in sorted(STATS.glob("sample_v1_landsat_per_image_*.csv")):
        d = corridor.load_results(STATS, f.name, ["NDVI"], files=[f], extra=["spacecraft"])
        rings = [r for r in corridor.rings_in(d) if label(r) == "0-50 m"]
        for sc, part in d.groupby("spacecraft"):
            t = corridor.paired(part, "NDVI", 20, rings)
            if len(t):
                tables.append(t.assign(spacecraft=sc)[["segment_id", "year", "spacecraft", "diff_same_lc", "passes"]])
    out = pd.concat(tables, ignore_index=True)
    out.to_csv(path, index=False)
    return out


def attrs() -> pd.DataFrame:
    return pd.read_csv(SAMPLE / "sample_segments.csv", usecols=["segment_id", "stratum", "weight", "ecoregion"])


def panel(d: pd.DataFrame, value: str = "diff_same_lc"):
    """Segments x springs matrix of one value, with each segment's weight and stratum (for the bootstrap)."""
    m = d.pivot_table(index="segment_id", columns="year", values=value, aggfunc="first")
    a = attrs().set_index("segment_id").reindex(m.index)
    ok = a["weight"].notna()
    m, a = m[ok.to_numpy()], a[ok]
    return m.to_numpy(float), np.array(m.columns, int), a["weight"].to_numpy(float), a["stratum"].to_numpy(str)


def yearly(mat, w, rows=None) -> np.ndarray:
    """The design-weighted median of every spring (column), over the given rows (segments)."""
    m, ww = (mat, w) if rows is None else (mat[rows], w[rows])
    out = np.full(m.shape[1], np.nan)
    for j in range(m.shape[1]):
        ok = np.isfinite(m[:, j])
        if ok.sum() >= 10:
            out[j] = wmedian(m[ok, j], ww[ok])
    return out


def trend(years, series, first=None, last=None) -> dict:
    keep = np.isfinite(series) & (years >= (first or years.min())) & (years <= (last or years.max()))
    y, s = years[keep], series[keep]
    if len(y) < 5:
        return {"springs": len(y)}
    ts, tau = sps.theilslopes(s, y), sps.kendalltau(y, s)
    return {
        "springs": len(y),
        "first": int(y.min()),
        "last": int(y.max()),
        "per_decade": ts.slope * 10,
        "lo": ts.low_slope * 10,
        "hi": ts.high_slope * 10,
        "tau": tau.statistic,
        "p": tau.pvalue,
    }


def step(years, series) -> float:
    """Mean of the 2013-2017 springs minus mean of the 2008-2012 springs (the Landsat 8 switch is in 2013)."""
    return np.nanmean(series[(years >= 2013) & (years <= 2017)]) - np.nanmean(series[(years >= 2008) & (years <= 2012)])


def with_interval(stat, mat, w, strata, boot, rng):
    est = stat(None)
    draws = np.array(bootstrap(stat, strata_groups(strata), boot, rng), float)
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    return est, lo, hi


# ---- A: the satellites ---------------------------------------------------------------------------------------------
def check_a(sc: pd.DataFrame, allls: pd.DataFrame, boot, rng):
    rows, series = [], {}
    for name, d in [("All Landsat", allls), ("Landsat 7 only", sc[sc["spacecraft"] == "LANDSAT_7"])]:
        mat, years, w, strata = panel(d)
        s = yearly(mat, w)
        series[name] = pd.Series(s, index=years)
        est, lo, hi = with_interval(lambda k: step(years, yearly(mat, w, k)), mat, w, strata, boot, rng)
        rows.append(
            {
                "record": name,
                "step_2013": est,
                "step_lo": lo,
                "step_hi": hi,
                **{f"trend_2008_2017_{k}": v for k, v in trend(years, s, 2008, 2017).items()},
                **{f"trend_all_{k}": v for k, v in trend(years, s).items()},
            }
        )
    pairs = []
    for a_sc, b_sc, span in PAIRS:
        y0, y1 = map(int, span.split("-"))
        d = sc[sc["year"].between(y0, y1)]
        both = d[d["spacecraft"] == a_sc].merge(
            d[d["spacecraft"] == b_sc], on=["segment_id", "year"], suffixes=("_a", "_b")
        )
        both = both.assign(dif=both["diff_same_lc_a"] - both["diff_same_lc_b"]).dropna(subset=["dif"])
        both = both.merge(attrs(), on="segment_id")
        v, w = both["dif"].to_numpy(float), both["weight"].to_numpy(float)
        seg_rows = both.groupby("segment_id").indices
        segs = both.drop_duplicates("segment_id")
        ids = segs["segment_id"].to_numpy()

        def stat(k):
            if k is None:
                return wmedian(v, w)
            r = np.concatenate([seg_rows[s] for s in ids[k]])
            return wmedian(v[r], w[r])

        est = stat(None)
        draws = bootstrap(stat, strata_groups(segs["stratum"]), boot, rng)
        lo, hi = np.percentile(draws, [2.5, 97.5])
        pairs.append(
            {
                "sensors": f"{SENSORS[a_sc]} minus {SENSORS[b_sc]}",
                "springs": span,
                "segment_springs": len(both),
                "segments": len(ids),
                "median_difference": est,
                "lo": lo,
                "hi": hi,
            }
        )
    return pd.DataFrame(rows), pd.DataFrame(pairs), pd.DataFrame(series)


# ---- B: only where a pipeline existed ------------------------------------------------------------------------------
B_RECORDS = [
    "Every segment-spring (before the rule)",
    "Network as it stood each spring (D37 rule 1)",
    "Only pipelines there the whole record",
]


def check_b(raw: pd.DataFrame, kept: pd.DataFrame, strips: pd.DataFrame, line: tuple[float, float], boot, rng):
    icpt, slope = line
    new = set(strips.loc[strips["appeared"].notna(), "segment_id"])
    rows, series = [], {}
    for name, d in zip(B_RECORDS, [raw, kept, raw[~raw["segment_id"].isin(new)]]):
        mat, years, w, strata = panel(d)
        scaled = icpt + slope * mat
        s = yearly(scaled, w)
        series[name] = pd.Series(s, index=years)
        est, lo, hi = with_interval(lambda k: step(years, yearly(scaled, w, k)), scaled, w, strata, boot, rng)
        rows.append(
            {
                "record": name,
                "segments": mat.shape[0],
                "segment_springs": int(np.isfinite(mat).sum()),
                "step_2013": est,
                "step_lo": lo,
                "step_hi": hi,
                **{f"trend_{k}": v for k, v in trend(years, s).items()},
            }
        )
    return pd.DataFrame(rows), pd.DataFrame(series)


# ---- C: ecoregions -------------------------------------------------------------------------------------------------
def check_c(allls: pd.DataFrame, s2: pd.DataFrame, line: tuple[float, float], boot, rng):
    a = attrs()
    ls, s2 = allls.merge(a, on="segment_id"), s2.merge(a, on="segment_id")
    rows, series = [], {}
    for eco in a.groupby("ecoregion")["weight"].sum().sort_values(ascending=False).index:
        le, se = ls[ls["ecoregion"] == eco], s2[s2["ecoregion"] == eco]
        seg = (
            se.groupby("segment_id")
            .agg(v=("diff_same_lc", "median"), w=("weight", "first"), st=("stratum", "first"))
            .dropna()
        )
        v, w = seg["v"].to_numpy(float), seg["w"].to_numpy(float)
        draws = bootstrap(lambda k: wmedian(v[k], w[k]), strata_groups(seg["st"]), boot, rng)
        gap_lo, gap_hi = np.percentile(draws, [2.5, 97.5])
        pairs = le.merge(se[["segment_id", "year", "diff_same_lc"]], on=["segment_id", "year"], suffixes=("", "_s2"))
        pairs = pairs[pairs["year"].between(2018, 2026)].rename(
            columns={"diff_same_lc": "landsat", "diff_same_lc_s2": "s2"}
        )
        f = landsat_scaling.fit(pairs.dropna(subset=["landsat", "s2"]), rng, min(boot, 200))
        mat, years, ww, _ = panel(le)
        own = yearly(f["intercept"] + f["slope"] * mat, ww)
        state = yearly(line[0] + line[1] * mat, ww)
        series[eco] = pd.Series(own, index=years)
        t_own, t_state = trend(years, own), trend(years, state)
        rows.append(
            {
                "ecoregion": eco,
                "segments": len(seg),
                "gap_s2_2018_2026": wmedian(v, w),
                "gap_lo": gap_lo,
                "gap_hi": gap_hi,
                "line_slope": f["slope"],
                "line_slope_lo": f["slope_lo"],
                "line_slope_hi": f["slope_hi"],
                "line_intercept": f["intercept"],
                "line_r": f["r"],
                **{f"trend_{k}": v_ for k, v_ in t_own.items()},
                "trend_statewide_line_per_decade": t_state.get("per_decade"),
            }
        )
    return pd.DataFrame(rows), pd.DataFrame(series)


# ---- figures and summary -------------------------------------------------------------------------------------------
def figures(series_a, series_b, series_c):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), dpi=200)
    for ax, s, title in [
        (axes[0], series_a, "A. Landsat 7 alone vs all Landsat (raw NDVI gap)"),
        (axes[1], series_b, "B. Only where a pipeline existed (Sentinel-2 scale)"),
    ]:
        ax.axhline(0, color="#999999", lw=0.8)
        for col, color in zip(
            s.columns, ["#bdbdbd", "#2166ac", "#b2182b"] if ax is axes[1] else ["#2166ac", "#b2182b"]
        ):
            ax.plot(s.index, s[col], "-o", ms=3, lw=1.4, color=color, label=col)
        ax.axvline(2012.5, color="#bbbbbb", ls=":", lw=1)
        ax.set_title(title, fontsize=9)
        ax.set_xticks(range(2008, 2027, 2))
        ax.tick_params(labelsize=7)
        ax.legend(fontsize=7, frameon=False, loc="lower left")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel("0-50 m band minus nearby land (NDVI)", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "figure_checks.png", facecolor="white")
    plt.close(fig)

    n = len(series_c.columns)
    fig, axes = plt.subplots(3, 4, figsize=(11, 7), dpi=200, sharex=True)
    lo, hi = np.nanmin(series_c.to_numpy()), np.nanmax(series_c.to_numpy())
    for ax, eco in zip(axes.flat, series_c.columns):
        ax.axhline(0, color="#999999", lw=0.8)
        ax.plot(series_c.index, series_c[eco], "-o", ms=2, lw=1.2, color="#2166ac")
        ax.set_title(eco, fontsize=8)
        ax.set_ylim(min(lo, -0.001) * 1.05, max(hi, 0.001) * 1.05)
        ax.set_xticks(range(2008, 2027, 4))
        ax.tick_params(labelsize=6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    fig.suptitle(
        "NDVI gap beside pipelines by ecoregion, 2008-2026 (Landsat on each ecoregion's Sentinel-2 scale)", fontsize=9
    )
    fig.tight_layout()
    fig.savefig(OUT / "figure_ecoregions.png", facecolor="white")
    plt.close(fig)


def fmt(x, nd=4):
    return "" if pd.isna(x) else f"{x:+.{nd}f}"


def summary(a, pairs, b, c):
    L = [
        f"# Checks on the 2008-2026 trend, and the trend by ecoregion (plan D36; {pd.Timestamp.today():%Y-%m-%d})",
        "",
        "NDVI, 0-50 m band minus nearby land of the same land cover, the 3,499 sample segments, design-weighted. "
        "Plan D37's rule 1 applies (a segment's springs before its strip appeared are left out). Trends: Theil-Sen per "
        "decade [95%], Kendall's tau (p). First results, not findings.",
        "",
        "## A. Is the 2013 step the switch to Landsat 8?",
        "",
        "| Record | Step, 2013-17 minus 2008-12 [95%] | Trend 2008-2017 per decade | Trend, all its springs |",
        "|---|---|---|---|",
    ]
    for r in a.itertuples():
        L.append(
            f"| {r.record} | {fmt(r.step_2013)} [{fmt(r.step_lo)}, {fmt(r.step_hi)}] | "
            f"{fmt(r.trend_2008_2017_per_decade)} (tau {r.trend_2008_2017_tau:+.2f}, p {r.trend_2008_2017_p:.3f}) | "
            f"{fmt(r.trend_all_per_decade)} ({r.trend_all_first}-{r.trend_all_last}; p {r.trend_all_p:.3f}) |"
        )
    L += [
        "",
        "Same segment, same spring, two sensors (median difference in the gap):",
        "",
        "| Sensors | Springs | Segment-springs | Difference [95%] |",
        "|---|---|---|---|",
    ]
    for r in pairs.itertuples():
        L.append(
            f"| {r.sensors} | {r.springs} | {r.segment_springs:,} | {fmt(r.median_difference)} [{fmt(r.lo)}, {fmt(r.hi)}] |"
        )
    L += [
        "",
        "## B. Only where a pipeline existed",
        "",
        "Sentinel-2 scale. When each strip appeared, by spring and ecoregion: outputs/results/data_rules.",
        "",
        "| Record | Segments | Segment-springs | Trend 2008-2026 per decade [95%] | tau (p) | Step, 2013-17 minus 2008-12 [95%] |",
        "|---|---|---|---|---|---|",
    ]
    for r in b.itertuples():
        L.append(
            f"| {r.record} | {r.segments:,} | {r.segment_springs:,} | {fmt(r.trend_per_decade)} [{fmt(r.trend_lo)}, "
            f"{fmt(r.trend_hi)}] | {r.trend_tau:+.2f} ({r.trend_p:.3f}) | {fmt(r.step_2013)} [{fmt(r.step_lo)}, {fmt(r.step_hi)}] |"
        )
    L += [
        "",
        "## C. By ecoregion",
        "",
        "Each ecoregion's gap in Sentinel-2 (2018-2026, each segment's median spring), its own Landsat-to-Sentinel-2 "
        "line, and its trend 2008-2026 with that line (and with the statewide line). 11 ecoregions are tested, so "
        "about one p below 0.05 is expected by chance.",
        "",
        "| Ecoregion | Segments | Gap, Sentinel-2 [95%] | Line slope [95%] (r) | Trend per decade [95%] | tau (p) | With statewide line |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in c.itertuples():
        L.append(
            f"| {r.ecoregion} | {r.segments} | {fmt(r.gap_s2_2018_2026)} [{fmt(r.gap_lo)}, {fmt(r.gap_hi)}] | "
            f"{r.line_slope:.2f} [{r.line_slope_lo:.2f}, {r.line_slope_hi:.2f}] ({r.line_r:.2f}) | "
            f"{fmt(r.trend_per_decade)} [{fmt(r.trend_lo)}, {fmt(r.trend_hi)}] | {r.trend_tau:+.2f} ({r.trend_p:.3f}) | "
            f"{fmt(r.trend_statewide_line_per_decade)} |"
        )
    L += [
        "",
        "Files: checks_a_sensors.csv, checks_a_pairs.csv, checks_b_existing.csv, checks_c_ecoregions.csv, "
        "series_*.csv, figure_checks.png, figure_ecoregions.png.",
    ]
    return L


def main(a):
    rng = np.random.default_rng(392)
    OUT.mkdir(parents=True, exist_ok=True)
    strips = data_rules.load_strips()
    raw = read_ring(LANDSAT, "0-50 m", ["NDVI"], COLS)
    allls = data_rules.before_strip_removed(raw, strips)
    s2 = data_rules.before_strip_removed(read_ring(CORRIDOR / "segment_spring.csv", "0-50 m", ["NDVI"], COLS), strips)
    fit = pd.read_csv(R / "landsat_scaling" / "fit.csv").set_index("index").loc["NDVI"]
    line = (float(fit["intercept"]), float(fit["slope"]))
    sc = data_rules.before_strip_removed(by_spacecraft(a.rebuild), strips)
    print(f"per-sensor gaps: {len(sc):,} segment-springs; {sc.groupby('spacecraft').size().to_dict()}", flush=True)
    res_a, pairs, ser_a = check_a(sc, allls, a.boot, rng)
    res_b, ser_b = check_b(raw, allls, strips, line, a.boot, rng)
    res_c, ser_c = check_c(allls, s2, line, a.boot, rng)
    res_a.to_csv(OUT / "checks_a_sensors.csv", index=False)
    pairs.to_csv(OUT / "checks_a_pairs.csv", index=False)
    res_b.to_csv(OUT / "checks_b_existing.csv", index=False)
    res_c.to_csv(OUT / "checks_c_ecoregions.csv", index=False)
    for old in ("checks_b_early_strip.csv", "checks_b_new_strips.csv"):  # replaced by D37 (kept in zz old)
        (OUT / old).unlink(missing_ok=True)
    for name, s in [("a", ser_a), ("b", ser_b), ("c", ser_c)]:
        s.rename_axis("year").to_csv(OUT / f"series_{name}.csv")
    figures(ser_a, ser_b, ser_c)
    L = summary(res_a, pairs, res_b, res_c)
    (OUT / "SUMMARY.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--boot", type=int, default=500)
    ap.add_argument("--rebuild", action="store_true", help="pair the per-image exports by sensor again")
    main(ap.parse_args())
