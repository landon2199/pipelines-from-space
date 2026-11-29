"""Every pipeline, every spring 2008-2026: the corridor statistics on the whole mapped network, not the sample.

Added Oct 12, so statistics are not run on samples only. The wall-to-wall exports
(extract/run_wall_to_wall.py, one median composite per spring) cover every measured 1 km segment in every spring:
Landsat 2008-2017 and 2026, Sentinel-2 2018-2026. This script computes on all of them what the sample's record
(landsat_scaling.py) and trend checks (trend_checks.py, part B) compute on 3,499 segments:
  - each segment's 0-50 m NDVI gap per spring: the band minus its comparison ring, same NLCD land cover, at least 20
    pixels in each (strip_diagram.gaps, as on the maps); segments with a clean comparison ring only; and the
    comparison ring's NDVI with the same weights, so the gap can be read as a percent of nearby land;
  - Landsat put on the Sentinel-2 scale with its ecoregion's own map line (map_conversion.py, spring 2026), as on the
    maps; the raw Landsat values are kept;
  - D37 rule 1 on every segment, with its crop filter (no strip dated where the band is mostly crops or hay):
    strip_appeared's test (data_rules.py) on each segment's own record (Landsat 2008-2017
    and Sentinel-2 2018-2026, Sentinel-2 scale), its thresholds moved to that scale with the sample's line;
  - per spring, the length-weighted median gap three ways (every segment; the network as it stood that spring; only
    pipelines there the whole record), statewide and by ecoregion, and the trend (Theil-Sen per decade with Kendall's
    tau, trend_checks.trend);
  - beside each spring, the sample's estimate and 95% interval (after rule 1, as in landsat_scaling.py; raw Landsat
    against raw Landsat), and whether the whole-network value falls inside it.
This is a census of the mapped network: there is no sampling error, so no sampling interval. The measure differs from
the sample's (one composite per spring, not image by image), which is why the two are compared spring by spring.
Writes outputs/results/every_pipeline_record/: segment_spring.parquet, strips.csv, by_spring.csv,
by_ecoregion_spring.csv, trends.csv, figure_record.png, SUMMARY.md.
--compare-statistics re-estimates the 2.2% every defensible way (outputs/results/statistics_comparison); --vulnerability
sets the land beside the pipe against the census tract's SVI 2022 (outputs/results/vulnerability). Both after main and
ecoregion_bootstrap.py.
Usage: python every_pipeline_record.py [--compare-statistics | --vulnerability] [--draws N]
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyogrio

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import data_rules  # noqa: E402
from common.config import P, R, S, STATS  # noqa: E402
from common.land_cover import read_export  # noqa: E402
from common.rings import segment_of  # noqa: E402
from common.stats import wmedian  # noqa: E402
from strip_diagram import COMP  # noqa: E402
from trend_checks import trend  # noqa: E402

OUT = R / "every_pipeline_record"
LANDSAT_YEARS, S2_YEARS = list(range(2008, 2018)), list(range(2018, 2027))
YEARS = np.array(LANDSAT_YEARS + S2_YEARS)
MIN_PX = 20
FIT = pd.read_csv(R / "landsat_scaling" / "fit.csv", index_col="index").loc["NDVI"]
DROP = FIT["slope"] * data_rules.DROP  # rule 1 thresholds on the Sentinel-2 scale
NO_STRIP = FIT["intercept"] + FIT["slope"] * data_rules.NO_STRIP
RECORDS = [
    "Every segment (today's map)",
    "Network as it stood each spring (D37 rule 1)",
    "Only pipelines there the whole record",
]


def gap_and_comparison(f: Path, idx: str = "NDVI") -> pd.DataFrame:
    """strip_diagram.gaps for one index (NDVI unless asked), plus the comparison ring's value with the same land-cover
    weights. A segment needs MIN_PX like-for-like pixels: the land-cover weights (each class's smaller pixel count of
    ring and comparison) must add up to MIN_PX, not just each side's total (plan D50; before Oct 22, 1-4% of segments
    rested on fewer matched pixels)."""
    m, n = f"{idx}_mean", f"{idx}_count"
    d = read_export(f, ["zone_id", "landcover", m, n])
    d = d.assign(segment_id=segment_of(d["zone_id"]), which=np.where(d["zone_id"].str.endswith(COMP), "comp", "ring"))
    w = d.pivot_table(index=["segment_id", "landcover"], columns="which", values=[m, n], aggfunc="first")
    both = w.dropna()
    wt = np.minimum(both[(n, "ring")], both[(n, "comp")])
    den = wt.groupby(level=0).sum()
    ok = den.index[den >= MIN_PX]
    gap = ((both[(m, "ring")] - both[(m, "comp")]) * wt).groupby(level=0).sum() / den
    comp = (both[(m, "comp")] * wt).groupby(level=0).sum() / den
    return pd.DataFrame({"gap": gap, "comp": comp}).reindex(ok)


CACHE_RULE = f"matched pixels >= {MIN_PX} (D50)"


def exports() -> list[Path]:
    """The composite exports load() reads (Landsat 2008-2017 and 2026, Sentinel-2 2018-2026, every region)."""
    return sorted(STATS.glob("wall_*_wall_20[0-9][0-9].csv"))


def fresh(path: Path) -> bool:
    """A cached table is reused only if it was built under today's pixel rule and after the newest export it reads."""
    tag = path.with_suffix(".json")
    if not (path.exists() and tag.exists()):
        return False
    import json

    newest = max(f.stat().st_mtime for f in exports())
    return json.loads(tag.read_text()).get("rule") == CACHE_RULE and path.stat().st_mtime >= newest


def stamp(path: Path):
    import json

    path.with_suffix(".json").write_text(json.dumps({"rule": CACHE_RULE}))


def load() -> pd.DataFrame:
    """One row per segment: raw gaps per sensor and spring, comparison NDVI per spring, segment attributes."""
    path = OUT / "segment_spring.parquet"
    if fresh(path):
        return pd.read_parquet(path)
    regions = sorted(
        f.name[len("wall_") : -len("_wall_2026.csv")]
        for f in STATS.glob("wall_*_wall_2026.csv")
        if "_landsat_wall_" not in f.name
    )
    parts = []
    for r in regions:
        seg = pyogrio.read_dataframe(
            S / f"{r}.gpkg",
            layer="segments",
            read_geometry=False,
            where="has_zones = 1",
            columns=["segment_id", "line_uid", "ecoregion", "piece_m", "has_comparison"],
        )
        seg = seg[seg["has_comparison"].astype(bool)].set_index("segment_id")
        cols = {}
        for sensor, years, suffix in [
            ("L", LANDSAT_YEARS + [2026], "_landsat_wall_{}.csv"),
            ("S", S2_YEARS, "_wall_{}.csv"),
        ]:
            for y in years:
                f = STATS / f"wall_{r}{suffix.format(y)}"
                if not f.exists():
                    raise SystemExit(f"missing {f.name}")
                g = gap_and_comparison(f)
                cols[f"{sensor}{y}"] = g["gap"]
                cols[f"{sensor}{y}_comp"] = g["comp"]
        seg = seg.join(pd.DataFrame(cols), how="left").assign(region=r)
        parts.append(seg.reset_index())
        print(f"  {r}: {len(seg):,} segments", flush=True)
    d = pd.concat(parts, ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    d.to_parquet(path, index=False)
    stamp(path)
    return d


def on_s2_scale(d: pd.DataFrame) -> np.ndarray:
    """Segments x springs 2008-2026 on the Sentinel-2 scale: Landsat through 2017 by its ecoregion's map line."""
    line = pd.read_csv(R / "map_conversion" / "by_region_spring.csv")
    line = line[line["spring"] == 2026].set_index("region")
    a, b = d["region"].map(line["intercept"]).to_numpy(), d["region"].map(line["slope"]).to_numpy()
    ls = np.column_stack([a + b * d[f"L{y}"].to_numpy(float) for y in LANDSAT_YEARS])
    s2 = np.column_stack([d[f"S{y}"].to_numpy(float) for y in S2_YEARS])
    return np.hstack([ls, s2])


def strips(m: np.ndarray) -> pd.DataFrame:
    """data_rules.strip_appeared, vectorized over every segment: the split (a spring the segment has) with the largest
    lasting drop, at least 3 springs each side; it counts if the drop is 0.03 or more (Sentinel-2 scale), 3 spreads or
    more, from no visible strip before."""
    fin = np.isfinite(m)
    n, t = m.shape
    best, at, pre = np.full(n, np.inf), np.full(n, -1), np.full(n, np.nan)
    with np.errstate(all="ignore"):
        import warnings

        warnings.simplefilter("ignore", RuntimeWarning)
        for j in range(1, t):
            ok = fin[:, j] & (fin[:, :j].sum(1) >= data_rules.SIDE) & (fin[:, j:].sum(1) >= data_rules.SIDE)
            mb, ma = np.nanmedian(m[:, :j], 1), np.nanmedian(m[:, j:], 1)
            drop = ma - mb
            better = ok & (drop < best)
            best[better], at[better], pre[better] = drop[better], j, mb[better]
        spread = np.full(n, np.nan)
        for j in np.unique(at[at > 0]):
            rows = np.flatnonzero(at == j)
            x = m[rows]
            res = np.hstack(
                [x[:, :j] - np.nanmedian(x[:, :j], 1)[:, None], x[:, j:] - np.nanmedian(x[:, j:], 1)[:, None]]
            )
            spread[rows] = 1.4826 * np.nanmedian(np.abs(res), 1)
        score = np.where(spread > 0, best / spread, np.nan)
    has = at > 0
    hit = has & (best <= DROP) & (score <= data_rules.SPREADS) & (pre > NO_STRIP)
    return pd.DataFrame(
        {
            "largest_drop_spring": np.where(has, YEARS[np.maximum(at, 0)], np.nan),
            "drop": np.where(has, best, np.nan),
            "before": pre,
            "score": score,
            "appeared": np.where(hit, YEARS[np.maximum(at, 0)], np.nan),
        }
    )


def yearly(m: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Length-weighted median of every spring (column) and the segments it used."""
    est, n = np.full(m.shape[1], np.nan), np.zeros(m.shape[1], int)
    for j in range(m.shape[1]):
        ok = np.isfinite(m[:, j])
        n[j] = ok.sum()
        if n[j] >= 10:
            est[j] = wmedian(m[ok, j], w[ok])
    return est, n


def main():
    d = load()
    w = d["piece_m"].to_numpy(float)
    rec = on_s2_scale(d)
    raw = np.hstack(
        [
            np.column_stack([d[f"L{y}"].to_numpy(float) for y in LANDSAT_YEARS]),
            np.column_stack([d[f"S{y}"].to_numpy(float) for y in S2_YEARS]),
        ]
    )
    comp = np.hstack(
        [
            np.column_stack([d[f"L{y}_comp"].to_numpy(float) for y in LANDSAT_YEARS]),
            np.column_stack([d[f"S{y}_comp"].to_numpy(float) for y in S2_YEARS]),
        ]
    )
    st = strips(rec).assign(segment_id=d["segment_id"].to_numpy(), ecoregion=d["ecoregion"].to_numpy(), km=w / 1000)
    st = data_rules.no_dates_in_cropland(st)  # rule 1's crop filter (Oct 12)
    st.to_csv(OUT / "strips.csv", index=False)
    appeared = st["appeared"].to_numpy(float)
    before = np.isfinite(appeared)[:, None] & (YEARS[None, :] < appeared[:, None])
    kept = np.where(before, np.nan, rec)
    new = np.isfinite(appeared)
    mats = {RECORDS[0]: rec, RECORDS[1]: kept, RECORDS[2]: np.where(new[:, None], np.nan, rec)}

    # by spring, statewide
    sample = pd.read_csv(R / "landsat_scaling" / "by_spring.csv")
    sample = sample[sample["index"] == "NDVI"].set_index("year")
    raw_kept = np.where(before, np.nan, raw)
    rows = []
    series = {k: yearly(m, w) for k, m in mats.items()}
    raw_est, _ = yearly(raw_kept, w)
    comp_est, _ = yearly(comp, w)
    import ecoregion_bootstrap as eb  # D50: also per km of corridor ground, the headline's

    wg = w / d["segment_id"].map(eb.sharing().set_index("segment_id")["n_census"]).fillna(1).to_numpy(float)
    ground_est, _ = yearly(kept, wg)
    ground_comp, _ = yearly(comp, wg)
    for j, y in enumerate(YEARS):
        s = sample.loc[y] if y in sample.index else None
        if y <= 2017:
            sv, lo, hi = (
                (s["landsat_raw"], s["landsat_raw_lo"], s["landsat_raw_hi"]) if s is not None else (np.nan,) * 3
            )
        else:
            sv, lo, hi = (s["s2"], s["s2_lo"], s["s2_hi"]) if s is not None else (np.nan,) * 3
        rows.append(
            {
                "year": int(y),
                "sensor": "Landsat" if y <= 2017 else "Sentinel-2",
                **{f"gap: {k}": series[k][0][j] for k in RECORDS},
                **{f"segments: {k}": int(series[k][1][j]) for k in RECORDS},
                "comparison_ndvi": comp_est[j],
                "gap_as_measured_after_rule1": raw_est[j],
                f"gap ground: {RECORDS[1]}": ground_est[j],
                "comparison_ndvi_ground": ground_comp[j],
                "sample_as_measured": sv,
                "sample_lo95": lo,
                "sample_hi95": hi,
                "inside_sample_interval": bool(lo <= raw_est[j] <= hi) if np.isfinite(lo) else None,
            }
        )
    by = pd.DataFrame(rows)
    by.to_csv(OUT / "by_spring.csv", index=False)

    # by ecoregion and spring (rule 1)
    eco = []
    for e, idx in d.groupby("ecoregion").indices.items():
        est, n = yearly(kept[idx], w[idx])
        eco += [
            {"ecoregion": e, "year": int(y), "gap_rule1": est[j], "segments": int(n[j])} for j, y in enumerate(YEARS)
        ]
    pd.DataFrame(eco).to_csv(OUT / "by_ecoregion_spring.csv", index=False)

    # trends 2008-2026 and within each satellite
    tr = []
    for k in RECORDS:
        for first, last in [(2008, 2026), (2008, 2017), (2018, 2026)]:
            tr.append({"record": k, **trend(YEARS, series[k][0], first, last)})
    trends = pd.DataFrame(tr)
    trends.to_csv(OUT / "trends.csv", index=False)

    # Sentinel-2 years pooled: each segment's median over its springs, then the length-weighted median (as corridor.py)
    s2 = slice(len(LANDSAT_YEARS), None)
    with np.errstate(all="ignore"):
        import warnings

        warnings.simplefilter("ignore", RuntimeWarning)
        seg_gap, seg_comp = np.nanmedian(kept[:, s2], 1), np.nanmedian(np.where(before, np.nan, comp)[:, s2], 1)
    ok = np.isfinite(seg_gap)
    pooled_gap, pooled_comp = wmedian(seg_gap[ok], w[ok]), wmedian(seg_comp[ok], w[ok])
    km_s2 = w[ok].sum() / 1000
    nc = ok & ~st["mostly_crops"].fillna(False).to_numpy(bool)  # sensitivity: bands that are not mostly crops or hay
    no_crops = (wmedian(seg_gap[nc], w[nc]), wmedian(seg_comp[nc], w[nc]), w[nc].sum() / 1000)

    # by ecoregion: the Sentinel-2 years pooled as above, and the 2008-2026 trend of the rule 1 record, beside the
    # sample's own ecoregion estimates (trend_checks.py, part C: after rule 1, own Landsat line per ecoregion)
    eco = pd.DataFrame(eco)
    smp = pd.read_csv(R / "trend_checks" / "checks_c_ecoregions.csv").set_index("ecoregion")
    erows = []
    for e, idx in d.groupby("ecoregion").indices.items():
        k = idx[ok[idx]]
        gap_e, comp_e = wmedian(seg_gap[k], w[k]), wmedian(seg_comp[k], w[k])
        s = eco[eco["ecoregion"] == e].sort_values("year")
        t = trend(s["year"].to_numpy(), s["gap_rule1"].to_numpy(float))
        r = smp.loc[e] if e in smp.index else pd.Series(dtype=float)
        lo, hi = r.get("gap_lo", np.nan), r.get("gap_hi", np.nan)
        erows.append(
            {
                "ecoregion": e,
                "segments": len(k),
                "km": w[k].sum() / 1000,
                "gap_s2_2018_2026": gap_e,
                "comparison_ndvi": comp_e,
                "pct_less": -gap_e / comp_e * 100,
                "trend_per_decade": t.get("per_decade"),
                "trend_lo": t.get("lo"),
                "trend_hi": t.get("hi"),
                "trend_p": t.get("p"),
                "sample_gap": r.get("gap_s2_2018_2026", np.nan),
                "sample_lo95": lo,
                "sample_hi95": hi,
                "inside_sample_interval": bool(lo <= gap_e <= hi) if np.isfinite(lo) else None,
                "sample_trend_per_decade": r.get("trend_per_decade", np.nan),
                "sample_trend_p": r.get("trend_p", np.nan),
            }
        )
    by_eco = pd.DataFrame(erows).sort_values("km", ascending=False)
    by_eco.to_csv(OUT / "by_ecoregion.csv", index=False)

    figure(by)
    summary(d, st, by, trends, pooled_gap, pooled_comp, km_s2, ok.sum(), by_eco, no_crops)


def figure(by: pd.DataFrame):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.5, 3.8), dpi=200)
    ax.axhline(0, color="#9a9a9a", lw=0.8)
    for k, c in zip(RECORDS, ["#bdbdbd", "#500000", "#4a7fb0"]):
        ax.plot(
            by["year"], by[f"gap: {k}"], "-o", ms=3, lw=1.5, color=c, label=f"Every pipeline: {k[0].lower() + k[1:]}"
        )
    l, s = by["year"] <= 2017, by["year"] >= 2018
    ax.errorbar(
        by.loc[s, "year"] + 0.2,
        by.loc[s, "sample_as_measured"],
        yerr=[
            by.loc[s, "sample_as_measured"] - by.loc[s, "sample_lo95"],
            by.loc[s, "sample_hi95"] - by.loc[s, "sample_as_measured"],
        ],
        fmt="s",
        ms=3,
        color="#2b2b2b",
        elinewidth=0.8,
        label="Sample of 3,499, Sentinel-2, 95% interval",
    )
    ax.set_xticks(range(2008, 2027, 2))
    ax.set_ylabel("0-50 m NDVI gap\n(Sentinel-2 scale)")
    ax.set_title(
        "Every mapped pipeline segment, every spring (Landsat 2008-2017 on the Sentinel-2 scale; Sentinel-2 2018-2026)",
        fontsize=8.5,
        loc="left",
    )
    ax.legend(fontsize=7, frameon=False, loc="lower left")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.savefig(OUT / "figure_record.png", facecolor="white", bbox_inches="tight")
    plt.close(fig)


def summary(d, st, by, trends, pooled_gap, pooled_comp, km_s2, n_s2, by_eco, no_crops):
    new = st["appeared"].notna()
    cropped = st["appeared_before_crop_filter"].notna() & st["mostly_crops"]
    yrs = st.loc[new, "appeared"].astype(int).value_counts().sort_index()
    t = trends.set_index(["record", "first", "last"])

    def tline(k, a, b):
        r = t.loc[(k, a, b)]
        return (
            f"{r['per_decade']:+.4f} per decade [{r['lo']:+.4f}, {r['hi']:+.4f}], tau {r['tau']:+.2f} (p {r['p']:.3f})"
        )

    inside = by["inside_sample_interval"].dropna()
    L = [
        f"# Every pipeline, every spring 2008-2026 ({pd.Timestamp.today():%Y-%m-%d})",
        "",
        "The corridor statistics on the whole mapped network with a clean comparison ring, not the sample: "
        f"{len(d):,} segments ({d['piece_m'].sum() / 1000:,.0f} km). One median composite per spring (Landsat 2008-2017, "
        "Sentinel-2 2018-2026); Landsat on the Sentinel-2 scale by its ecoregion's map line. A census: no sampling "
        "interval. First results, not findings.",
        "",
        "## Headline, Sentinel-2 2018-2026 (rule 1 applied)",
        "",
        f"Each segment's median over its Sentinel-2 springs, then the length-weighted median over {n_s2:,} segments "
        f"({km_s2:,.0f} km): gap **{pooled_gap:+.4f}** NDVI against nearby land at {pooled_comp:.3f}, "
        f"so the median gap is **{-pooled_gap / pooled_comp * 100:.1f}%** of the median nearby greenness (less green "
        f"within 50 m of the pipe when positive). Without the segments whose band is mostly crops or hay "
        f"({no_crops[2]:,.0f} km left): gap {no_crops[0]:+.4f} against {no_crops[1]:.3f}, "
        f"{-no_crops[0] / no_crops[1] * 100:.1f}%.",
        "",
        "## Rule 1 on every segment",
        "",
        f"Strips that appeared during the record: {int(new.sum()):,} segments ({new.mean():.1%}; "
        f"{st.loc[new, 'km'].sum():,.0f} km). By spring: " + ", ".join(f"{y}: {n:,}" for y, n in yrs.items()) + ".",
        f"Crop filter: {int(cropped.sum()):,} more drops would have dated a strip in a band that is mostly crops or hay "
        f"({', '.join(f'{e} {n:,}' for e, n in st.loc[cropped, 'ecoregion'].value_counts().head(4).items())}); no strip "
        "is dated there and those segments stay in every spring.",
        "A spike at 2018 would point to the switch from Landsat to Sentinel-2, not new pipe; read it with that in mind.",
        "",
        "## Every spring",
        "",
        "| Spring | Satellite | Every segment | As it stood (rule 1) | There the whole record | Segments (rule 1) | "
        "As measured, rule 1 | Sample, as measured [95%] | Inside? |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for v in by.to_dict("records"):
        smp = (
            f"{v['sample_as_measured']:+.4f} [{v['sample_lo95']:+.4f}, {v['sample_hi95']:+.4f}]"
            if np.isfinite(v["sample_lo95"])
            else "-"
        )
        ins = {True: "yes", False: "no"}.get(v["inside_sample_interval"], "-")
        L.append(
            f"| {v['year']} | {v['sensor']} | {v[f'gap: {RECORDS[0]}']:+.4f} | {v[f'gap: {RECORDS[1]}']:+.4f} | "
            f"{v[f'gap: {RECORDS[2]}']:+.4f} | {v[f'segments: {RECORDS[1]}']:,} | {v['gap_as_measured_after_rule1']:+.4f} | {smp} | {ins} |"
        )
    g = f"gap ground: {RECORDS[1]}"
    if g in by:  # D50: per km of corridor ground, as % of one fixed baseline
        base = by.loc[by["year"] >= 2018, "comparison_ndvi_ground"].mean()
        pct = -100 * by[g] / base
        L += [
            "",
            f"Per km of corridor ground (D50, rule 1), each spring's gap as % of one fixed baseline (the mean "
            f"nearby NDVI of 2018-2026, {base:.3f}; less green when positive): "
            + ", ".join(f"{y} {v:.2f}%" for y, v in zip(by["year"], pct))
            + f". Range {pct.min():.1f} to {pct.max():.1f}%.",
        ]
    L += [
        "",
        f"The whole-network value falls inside the sample's 95% interval in {int(inside.sum())} of {len(inside)} springs "
        "(raw Landsat against raw Landsat, Sentinel-2 against Sentinel-2, both after rule 1).",
        "",
        "## Trends (Theil-Sen of the yearly medians, Sentinel-2 scale)",
        "",
    ]
    for k in RECORDS:
        L.append(
            f"- {k}: 2008-2026 {tline(k, 2008, 2026)}; Landsat years 2008-2017 {tline(k, 2008, 2017)}; "
            f"Sentinel-2 years 2018-2026 {tline(k, 2018, 2026)}."
        )
    L += [
        "",
        "## By ecoregion (rule 1 applied)",
        "",
        "Sentinel-2 2018-2026 pooled as in the headline; trend 2008-2026 of the yearly medians (Landsat years on the "
        "Sentinel-2 scale by the ecoregion's map line). The sample's columns are trend_checks.py part C.",
        "",
        "| Ecoregion | km | Gap, every pipeline | % less | Sample [95%] | Inside? | Trend per decade, every pipeline [95%] (p) | Sample's trend (p) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for v in by_eco.to_dict("records"):
        smp = (
            f"{v['sample_gap']:+.4f} [{v['sample_lo95']:+.4f}, {v['sample_hi95']:+.4f}]"
            if np.isfinite(v["sample_lo95"])
            else "-"
        )
        ins = {True: "yes", False: "no"}.get(v["inside_sample_interval"], "-")
        L.append(
            f"| {v['ecoregion']} | {v['km']:,.0f} | {v['gap_s2_2018_2026']:+.4f} | {v['pct_less']:.1f}% | {smp} | {ins} | "
            f"{v['trend_per_decade']:+.4f} [{v['trend_lo']:+.4f}, {v['trend_hi']:+.4f}] ({v['trend_p']:.3f}) | "
            f"{v['sample_trend_per_decade']:+.4f} ({v['sample_trend_p']:.3f}) |"
        )
    L += [
        "",
        "Files: segment_spring.parquet (every segment, raw gaps and comparison NDVI per sensor and spring), strips.csv "
        "(rule 1 per segment), by_spring.csv, by_ecoregion_spring.csv, by_ecoregion.csv, trends.csv, figure_record.png.",
    ]
    (OUT / "SUMMARY.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


# ---- Comparing statistics (Oct 21): every defensible estimator, no new Earth Engine work ---------------------------
COMPARE_OUT = R / "statistics_comparison"
TEXAS_STATS = [
    "length-weighted median",
    "unweighted median",
    "length-weighted mean",
    "length-weighted 10% trimmed mean",
    "length-weighted Huber",
    "two-stage: median per pipeline system, then of systems",
]


def permit_codes(d: pd.DataFrame) -> np.ndarray:
    """Each segment's pipeline system as an integer, the clusters of every bootstrap here: its T-4 permit, or the
    segment alone if it has none (as ecoregion_bootstrap.py)."""
    permits = pd.concat(
        [
            pyogrio.read_dataframe(
                f, layer="segments", read_geometry=False, columns=["segment_id", "T4PERMIT"], where="has_comparison = 1"
            )
            for f in sorted(S.glob("[0-9][0-9]_*.gpkg"))
        ]
    )
    permit = d["segment_id"].map(permits.drop_duplicates("segment_id").set_index("segment_id")["T4PERMIT"])
    permit = permit.where(permit.notna() & (permit.astype(str).str.strip() != ""), "segment " + d["segment_id"])
    return pd.factorize(permit)[0]


def _sorted_wmedian(vs: np.ndarray, ws: np.ndarray) -> float:
    """wmedian for values already sorted (weights in the same order): one cumulative sum, no sort."""
    c = np.cumsum(ws)
    return float(vs[min(np.searchsorted(c, c[-1] / 2), len(vs) - 1)])


def ndmi_spring(d: pd.DataFrame) -> pd.DataFrame:
    """Every segment's Sentinel-2 NDMI gap and comparison NDMI per spring, from the same composite exports and the same
    pairing as NDVI (gap_and_comparison), cached as OUT/segment_spring_ndmi.parquet."""
    path = OUT / "segment_spring_ndmi.parquet"
    if fresh(path):
        return pd.read_parquet(path).set_index("segment_id").reindex(d["segment_id"])
    parts = []
    for r in sorted(d["region"].unique()):
        cols = {}
        for y in S2_YEARS:
            g = gap_and_comparison(STATS / f"wall_{r}_wall_{y}.csv", "NDMI")
            cols[f"S{y}"], cols[f"S{y}_comp"] = g["gap"], g["comp"]
        parts.append(pd.DataFrame(cols))
        print(f"  NDMI {r}", flush=True)
    out = pd.concat(parts)
    out.index.name = "segment_id"
    out.reset_index().to_parquet(path, index=False)
    stamp(path)
    return out.reindex(d["segment_id"])


def compare_statistics(draws: int = 200):
    """The 2.2% re-estimated every defensible way from the census tables (one median composite per spring, every
    segment), for NDVI (both satellites) and NDMI (Sentinel-2): each step that takes a median is swapped for its
    alternatives (a multiverse or specification-curve analysis; Steegen et al. 2016, Simonsohn et al. 2020). The main
    path is the one the plan fixed in advance and gives the 2.2% exactly (checked against ecoregion_bootstrap.data):
      D37 rule 1 (springs before a strip appeared left out): on (main) | off
      springs -> segment: median (main) | mean | 20% trimmed mean
      segments -> Texas: TEXAS_STATS, length-weighted median first (main)
      satellite era (NDVI only): Sentinel-2 2018-2026 (main) | Landsat 2008-2017 on the Sentinel-2 scale
    The within-spring step (each pixel's median over the spring's images) is fixed in these exports; the sample
    (corridor.py --compare-statistics) varies it. NDVI is also given as % less green over the main baseline (the
    length-weighted median comparison NDVI, redrawn in every bootstrap draw). 95% intervals: the bootstrap of
    ecoregion_bootstrap.py, whole pipeline systems (T-4 permits) drawn with replacement, `draws` times.
    Writes COMPARE_OUT/census.csv, then summarize_comparison() (with the sample's results if they are there)."""
    import warnings
    import ecoregion_bootstrap as eb
    from common.stats import row_trimmed, wmean, whuber, wtrimmed

    d = load()
    codes = permit_codes(d)
    w = d["piece_m"].to_numpy(float)
    appeared = d["segment_id"].map(pd.read_csv(OUT / "strips.csv").set_index("segment_id")["appeared"]).to_numpy(float)
    s2 = np.array(S2_YEARS)
    ndvi_all = on_s2_scale(d)  # Landsat 2008-2017 then Sentinel-2 2018-2026
    nd = ndmi_spring(d)
    series = {
        ("NDVI", "Sentinel-2 2018-2026"): (ndvi_all[:, len(LANDSAT_YEARS) :], s2),
        ("NDVI", "Landsat 2008-2017 (Sentinel-2 scale)"): (ndvi_all[:, : len(LANDSAT_YEARS)], np.array(LANDSAT_YEARS)),
        ("NDMI", "Sentinel-2 2018-2026"): (nd[[f"S{y}" for y in S2_YEARS]].to_numpy(float), s2),
    }
    comp = np.column_stack([d[f"S{y}_comp"].to_numpy(float) for y in S2_YEARS])
    before = np.isfinite(appeared)[:, None] & (s2[None, :] < appeared[:, None])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        comp_main = np.nanmedian(np.where(before, np.nan, comp), 1)
    rng = np.random.default_rng(392)
    mult = [
        np.bincount(rng.integers(0, codes.max() + 1, codes.max() + 1), minlength=codes.max() + 1) for _ in range(draws)
    ]
    e = eb.data()
    # D50: each estimate per km of mapped pipe (the old 2.2%) and per km of corridor ground (the new headline: a
    # segment counts 1 / the measured lines within 50 m, ecoregion_bootstrap.sharing)
    sh = eb.sharing().set_index("segment_id")
    n_census = d["segment_id"].map(sh["n_census"]).fillna(1).to_numpy(float)
    twin = d["segment_id"].map(sh["twin"]).fillna(False).to_numpy(bool)  # as ecoregion_bootstrap.corridor
    weightings = {"per km of corridor ground": w / n_census, "per km of mapped pipe": np.where(twin, 0.0, w)}
    headline = pd.read_csv(eb.D50 / "headline.csv").set_index(["estimand", "clusters", "group"])["gap"]
    rows = []
    for weighting, w in weightings.items():
        okc = np.isfinite(comp_main)
        oc = np.argsort(comp_main[okc])
        base = _sorted_wmedian(comp_main[okc][oc], w[okc][oc])
        base_draws = np.array([_sorted_wmedian(comp_main[okc][oc], (w * m[codes])[okc][oc]) for m in mult])
        for (idx, era), (m, years) in series.items():
            for rule in (True, False):
                mm = m.copy()
                if rule:
                    mm[np.isfinite(appeared)[:, None] & (years[None, :] < appeared[:, None])] = np.nan
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    seg = {
                        "median": np.nanmedian(mm, 1),
                        "mean": np.nanmean(mm, 1),
                        "20% trimmed mean": row_trimmed(mm),
                    }
                for step, v in seg.items():
                    ok = np.isfinite(v) & (w > 0)  # per km of mapped pipe leaves the same-trench twins out
                    vv, ww, cc = v[ok], w[ok], codes[ok]
                    o = np.argsort(vv)
                    vs = vv[o]
                    sys_v = pd.Series(vv).groupby(cc).apply(lambda x: wmedian(x.to_numpy(), ww[x.index.to_numpy()]))
                    sys_w = pd.Series(ww).groupby(cc).sum().reindex(sys_v.index)
                    so = np.argsort(sys_v.to_numpy())
                    sys_vs, sys_ws, sys_codes = sys_v.to_numpy()[so], sys_w.to_numpy()[so], sys_v.index.to_numpy()[so]
                    fns = {
                        TEXAS_STATS[0]: lambda wt: _sorted_wmedian(vs, wt[o]),
                        TEXAS_STATS[1]: lambda wt: _sorted_wmedian(vs, (wt / ww)[o]),
                        TEXAS_STATS[2]: lambda wt: wmean(vv, wt),
                        TEXAS_STATS[3]: lambda wt: wtrimmed(vv, wt),
                        TEXAS_STATS[4]: lambda wt: whuber(vv, wt),
                    }
                    for name in TEXAS_STATS:
                        if name.startswith("two-stage"):
                            est = _sorted_wmedian(sys_vs, sys_ws)
                            boots = np.array([_sorted_wmedian(sys_vs, sys_ws * mu[sys_codes]) for mu in mult])
                        else:
                            est = fns[name](ww)
                            boots = np.array([fns[name](ww * mu[cc]) for mu in mult])
                        path_d50 = rule and step == "median" and name == TEXAS_STATS[0] and era.startswith("Sentinel")
                        main = path_d50 and weighting == "per km of corridor ground"  # the D50 headline
                        if path_d50 and idx == "NDVI":
                            ref = headline[(weighting, "T-4 permit (pipeline system)", "Texas")]
                            assert abs(est - ref) < 1e-9, f"{weighting}: main path != the D50 headline table"
                        row = {
                            "data": "census (composite of each zone)",
                            "weighting": weighting,
                            "index": idx,
                            "era": era,
                            "rule_1": "on" if rule else "off",
                            "springs_to_segment": step,
                            "to_texas": name,
                            "segments": int(ok.sum()),
                            "estimate": est,
                            "lo95": float(np.quantile(boots, 0.025)),
                            "hi95": float(np.quantile(boots, 0.975)),
                            "main": main,
                        }
                        if idx == "NDVI":
                            p = -100 * boots / base_draws
                            row.update(
                                pct=-100 * est / base,
                                pct_lo95=float(np.quantile(p, 0.025)),
                                pct_hi95=float(np.quantile(p, 0.975)),
                            )
                        rows.append(row)
                print(f"  {idx} {era} rule 1 {'on' if rule else 'off'}: done", flush=True)
    out = pd.DataFrame(rows)
    COMPARE_OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(COMPARE_OUT / "census.csv", index=False)
    percent_forms(e, n_census, twin, d, codes, mult)
    summarize_comparison()


def percent_forms(
    e: pd.DataFrame, n_census: np.ndarray, twin: np.ndarray, d: pd.DataFrame, codes: np.ndarray, mult: list
):
    """How the % is formed (D50, audit: "2.2% is a ratio of medians"), Sentinel-2 2018-2026, rule 1, both weightings:
    the median gap over the median nearby NDVI (main), the median of each segment's own gap / nearby NDVI (segments
    with nearby NDVI above 0.05), and the weighted mean gap over the weighted mean nearby NDVI. Same permit bootstrap.
    Writes COMPARE_OUT/percent_forms.csv."""
    from common.stats import wmean

    code = e["segment_id"].map(pd.Series(codes, index=d["segment_id"])).to_numpy()
    nc = e["segment_id"].map(pd.Series(n_census, index=d["segment_id"])).to_numpy(float)
    tw = e["segment_id"].map(pd.Series(twin, index=d["segment_id"])).to_numpy(bool)
    gap, comp, length = e["gap"].to_numpy(float), e["comp"].to_numpy(float), e["piece_m"].to_numpy(float)
    ok = comp > 0.05
    ratio = -100 * gap[ok] / comp[ok]
    rows = []
    for weighting, w in {
        "per km of corridor ground": length / nc,
        "per km of mapped pipe": np.where(tw, 0.0, length),
    }.items():
        forms = {
            "median gap / median nearby NDVI (main)": lambda wt: -100 * wmedian(gap, wt) / wmedian(comp, wt),
            "median of each segment's own %": lambda wt: wmedian(ratio, wt[ok]),
            "mean gap / mean nearby NDVI": lambda wt: -100 * wmean(gap, wt) / wmean(comp, wt),
        }
        for name, f in forms.items():
            boots = np.array([f(w * mu[code]) for mu in mult])
            rows.append(
                {
                    "weighting": weighting,
                    "form": name,
                    "pct": f(w),
                    "pct_lo95": np.quantile(boots, 0.025),
                    "pct_hi95": np.quantile(boots, 0.975),
                }
            )
    pd.DataFrame(rows).to_csv(COMPARE_OUT / "percent_forms.csv", index=False)


def summarize_comparison():
    """COMPARE_OUT/SUMMARY.md and figure.png from census.csv and (if there) the sample's sample.csv."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    c = pd.read_csv(COMPARE_OUT / "census.csv")
    sp = COMPARE_OUT / "sample.csv"
    s = pd.read_csv(sp) if sp.exists() else None
    L = [
        "# Comparing statistics: is the headline robust to how we summarize?",
        "",
        "Every defensible way of taking the medians in our method, run on the data we already have (no new Earth Engine "
        "work): a multiverse / specification-curve analysis (Steegen et al. 2016; Simonsohn, Simmons and Nelson 2020). "
        "The main path is per km of corridor ground (since D50, Oct 22). It was not fixed before the results: the "
        "headline weighting changed from per km of mapped pipe after first results (only the H4 and H5 rules were "
        "written down before they ran, in their FREEZE files). The others show how much the choice matters, "
        "including the old per-km-of-mapped-pipe weighting. "
        "Negative NDVI or NDRE = less green beside the pipe; % less green is positive.",
        "",
    ]

    def block(t, title, unit):
        ref = t[t["main"]]
        if ref.empty:  # another era: the main path's choices, in that era
            ref = t[(t["rule_1"] == "on") & (t["springs_to_segment"] == "median") & (t["to_texas"] == TEXAS_STATS[0])]
        m = ref.iloc[0]
        same = np.sign(t["estimate"]) == np.sign(m["estimate"])
        excl = (np.sign(t["lo95"]) == np.sign(t["hi95"])) & same
        return (
            f"| {title} | {len(t)} | {m['estimate']:{unit}} [{m['lo95']:{unit}}, {m['hi95']:{unit}}] | "
            f"{t['estimate'].min():{unit}} to {t['estimate'].max():{unit}} | {same.mean():.0%} | {excl.mean():.0%} |"
        )

    L += [
        "## Census: every segment, one median composite per spring",
        "",
        "| Index, era | Estimates | Main [95%] | Range of all estimates | Same sign as main | Interval excludes 0, same sign |",
        "|---|---|---|---|---|---|",
    ]
    for (idx, era), t in c.groupby(["index", "era"], sort=False):
        L.append(block(t, f"{idx}, {era}", "+.4f"))
    pc = c[(c["index"] == "NDVI") & c["era"].str.startswith("Sentinel")].copy()
    pc = pc.assign(estimate=pc["pct"], lo95=pc["pct_lo95"], hi95=pc["pct_hi95"])
    L.append(block(pc, "NDVI, Sentinel-2, as % less green", ".2f"))
    L += [
        "",
        "### NDVI, Sentinel-2, % less green: every choice (95% interval)",
        "",
        "| Weighting | Rule 1 | Springs -> segment | Segments -> Texas | % less green [95%] |",
        "|---|---|---|---|---|",
    ]
    for _, x in pc.sort_values("pct").iterrows():
        L.append(
            f"| {x.get('weighting', 'per km of mapped pipe')} | {x['rule_1']} | {x['springs_to_segment']} | "
            f"{x['to_texas']} | {x['pct']:.2f} [{x['pct_lo95']:.2f}, {x['pct_hi95']:.2f}]{' **main**' if x['main'] else ''} |"
        )
    pf = COMPARE_OUT / "percent_forms.csv"
    if pf.exists():
        L += [
            "",
            "### How the % is formed (Sentinel-2 2018-2026, rule 1; permit bootstrap)",
            "",
            "The headline divides the median gap by the median greenness of the nearby land. Dividing first, segment by "
            "segment, weighs dry land (little green to lose) more; means instead of medians weigh the extremes more.",
            "",
            "| Weighting | Form | % less green [95%] |",
            "|---|---|---|",
        ]
        L += [
            f"| {r.weighting} | {r.form} | {r.pct:.2f} [{r.pct_lo95:.2f}, {r.pct_hi95:.2f}] |"
            for r in pd.read_csv(pf).itertuples()
        ]
    if s is not None:
        L += [
            "",
            "## Sample: 3,499 segments, every clear image, all seven indices (0-50 m vs. 500-1,000 m)",
            "",
            "| Index | Estimates | Main [95%] | Range of all estimates | Same sign as main | Interval excludes 0, same sign |",
            "|---|---|---|---|---|---|",
        ]
        for idx, t in s.groupby("index"):
            L.append(block(t, idx, "+.4f"))
        L += ["", "Which choice moves the sample's NDVI most (mean estimate at each option):", ""]
        n = s[s["index"] == "NDVI"]
        for dim in ("measure", "passes_to_spring", "springs_to_segment", "to_texas"):
            L.append(f"- {dim}: " + "; ".join(f"{k} {v:+.4f}" for k, v in n.groupby(dim)["estimate"].mean().items()))
    (COMPARE_OUT / "SUMMARY.md").write_text("\n".join(L) + "\n", encoding="utf-8")

    panels = [("Census, NDVI, Sentinel-2: % less green within 50 m", pc, "% less green")]
    if s is not None:
        panels += [
            (f"Sample, {i}: 0-50 m minus matched land", s[s["index"] == i], f"{i} difference")
            for i in ["NDVI", "NDMI", "SAVI", "NDRE", "S2REP", "MNDWI", "BSI"]
        ]
    fig, axes = plt.subplots(len(panels), 1, figsize=(7.5, 1.9 * len(panels)), squeeze=False)
    for ax, (title, t, ylab) in zip(axes[:, 0], panels):
        t = t.sort_values("estimate").reset_index(drop=True)
        x = np.arange(len(t))
        ax.vlines(x, t["lo95"], t["hi95"], color="#b9b3ac", lw=1)
        ax.scatter(x, t["estimate"], s=10, color="#5f5f5f", zorder=3)
        mk = t.index[t["main"]]
        ax.scatter(mk, t.loc[mk, "estimate"], s=40, color="#500000", zorder=4, label="main (fixed in advance)")
        ax.axhline(0, color="#1a1a1a", lw=0.8)
        ax.set_title(title, fontsize=10, loc="left")
        ax.set_ylabel(ylab, fontsize=8.5)
        ax.set_xticks([])
        ax.tick_params(labelsize=8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0, 0].legend(fontsize=8, frameon=False, loc="upper left")
    axes[-1, 0].set_xlabel("every estimate, sorted (bars: 95% intervals)", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(COMPARE_OUT / "figure.png", dpi=200)
    plt.close(fig)
    if s is not None:  # a wide two-panel version for a slide (large type, no title)
        two = [
            ("Every segment (census), NDVI: % less green", pc, "% less green within 50 m"),
            (
                "Sample, every clear image, NDVI",
                s[s["index"] == "NDVI"].assign(estimate=-s["estimate"], lo95=-s["hi95"], hi95=-s["lo95"]),
                "NDVI lower within 50 m",
            ),
        ]  # sign flipped from the original columns, once
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
        for ax, (title, t, ylab) in zip(axes, two):
            t = t.sort_values("estimate").reset_index(drop=True)
            x = np.arange(len(t))
            ax.vlines(x, t["lo95"], t["hi95"], color="#b9b3ac", lw=1.2)
            ax.scatter(x, t["estimate"], s=14, color="#5f5f5f", zorder=3, label="another way of summarizing")
            mk = t.index[t["main"]]
            ax.scatter(
                mk, t.loc[mk, "estimate"], s=70, color="#500000", zorder=4, label="our main result (fixed in advance)"
            )
            ax.axhline(0, color="#1a1a1a", lw=0.9)
            ax.set_ylim(bottom=min(0, ax.get_ylim()[0]))
            ax.set_title(title, fontsize=14, loc="left")
            ax.set_ylabel(ylab, fontsize=12)
            ax.set_xticks([])
            ax.set_xlabel(f"all {len(t)} estimates, sorted; bars = 95% intervals", fontsize=12)
            ax.tick_params(labelsize=12)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
        axes[0].legend(fontsize=11, frameon=False, loc="upper left")
        fig.tight_layout()
        fig.savefig(COMPARE_OUT / "figure_slide.png", dpi=220)
        plt.close(fig)
    print("\n".join(L[:20]))
    print(f"wrote {COMPARE_OUT}")


# ---- Neighborhood vulnerability (Oct 24): census data layered on the gap --------------------------------------------
# How the test was chosen: VULN_OUT/NOTE_2026-10-24.md -------------------------------------------------------
VULN_OUT = R / "vulnerability"
SVI = P / "data" / "svi"  # CDC/ATSDR SVI 2022 for Texas (ACS 2018-2022) and the 2022 TIGER/Line tracts
VULN_VARS = {
    "EP_POV150": "Below 150% of poverty",
    "EP_AGE65": "Age 65+",
    "EP_MINRTY": "Minority",
    "RPL_THEMES": "Overall SVI",
}
VULN_PRIMARY = ("EP_POV150", "EP_AGE65")  # the test stated Oct 24, after the exploration, before the v3 data
VULN_TEST = "same pipeline system and ecoregion"
HOUSTON = ("48201", "48157", "48339", "48039", "48167", "48071", "48291", "48473")  # the 8-county metro
METRO_CORES = ("48201", "48113", "48439", "48029", "48453")  # Harris, Dallas, Tarrant, Bexar and Travis counties


def _tracts(d: pd.DataFrame) -> pd.DataFrame:
    """segment_id -> the 2022 census tract its midpoint falls in (GEOID), the tract's VULN_VARS (the CDC's -999 as
    NaN), people per square mile, and the segment's pipe service."""
    import geopandas as gpd

    parts = [
        pyogrio.read_dataframe(f, layer="segments", columns=["segment_id", "service"], where="has_comparison = 1")
        for f in sorted(S.glob("[0-9][0-9]_*.gpkg"))
    ]
    g = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), geometry="geometry", crs=parts[0].crs).drop_duplicates(
        "segment_id"
    )
    g = g[g["segment_id"].isin(d["segment_id"])]
    g["geometry"] = g.geometry.representative_point()
    cols = list(VULN_VARS) + ["E_TOTPOP", "AREA_SQMI"]
    svi = pd.read_csv(SVI / "Texas.csv", dtype={"FIPS": str}, usecols=["FIPS"] + cols)
    svi[cols] = svi[cols].where(svi[cols] >= 0)
    svi["GEOID"] = svi["FIPS"].str.zfill(11)
    tr = (
        gpd.read_file(f"zip://{SVI / 'tl_2022_48_tract.zip'}")
        .to_crs(g.crs)[["GEOID", "geometry"]]
        .merge(svi[["GEOID"] + cols])
    )
    j = pd.DataFrame(gpd.sjoin(g, tr, predicate="within").drop(columns=["geometry", "index_right"]))
    j["popden"] = j["E_TOTPOP"] / j["AREA_SQMI"].where(j["AREA_SQMI"] > 0)
    return j.drop_duplicates("segment_id").set_index("segment_id")


def vulnerability(draws: int = 2000):
    """Is the land beside the pipe less green where the pipe runs through more vulnerable neighborhoods? Each measured
    segment takes the 2022 census tract its midpoint falls in and that tract's CDC/ATSDR SVI 2022 values. Its % less
    green is the 2.2%'s own input, as on the map: the 2018-2026 median gap (rule 1) over ONE statewide baseline, so it
    is the NDVI gap rescaled (dry land does not inflate it). For each of VULN_VARS the top quarter of tracts is set
    against the bottom quarter (quarters over the tracts that hold measured segments; top = poorer, older, more
    minority, more vulnerable), like with like: in each stratum the difference of the ground-weighted medians (both
    sides 5 km of corridor ground or more), averaged with the strata's corridor km as weights. Strata: the same
    ecoregion; the same pipeline system and ecoregion (VULN_TEST); the same ecoregion and density, pipe service or
    lone/shared corridor; and the same ecoregion without the Houston metro, without the five metro cores, in rural
    tracts only, and without new strips. Also each quarter's level (ecoregion-standardized), each ecoregion's
    difference, and each spring's difference with its trend per satellite era (least squares per decade). 95%
    intervals (plan D50): whole pipeline systems (T-4 permits), and square spatial blocks sized from the D50
    correlogram (run ecoregion_bootstrap.py first), each drawn with replacement `draws` times, the same draws
    throughout; each interval is the wider of the two. The stated test (Oct 24): VULN_PRIMARY within VULN_TEST,
    positive with an interval that excludes 0. Tract values are averages over the people of a tract, from 2018-2022,
    given to every spring: they say where the pipe runs, not who is exposed. Writes VULN_OUT/tests.csv,
    dose_response.csv, by_ecoregion.csv, by_spring.csv, segment_tract.csv, SUMMARY.md."""
    import ecoregion_bootstrap as eb

    d = load()
    e = eb.data().set_index("segment_id")
    sh = eb.sharing().set_index("segment_id")
    ground = e["piece_m"] / sh["n_census"].reindex(e.index).fillna(1)
    base = wmedian(e["comp"].to_numpy(float), ground.to_numpy(float))  # ONE statewide baseline, as on the map
    seg = d["segment_id"]
    t = _tracts(d).reindex(seg)
    w = (d["piece_m"] / seg.map(sh["n_census"]).fillna(1)).to_numpy(float) / 1000  # km of corridor ground
    pct = (-100 * seg.map(e["gap"]) / base).to_numpy(float)
    by_year = -100 * on_s2_scale(d) / base  # every spring, as pct_less_<year> on the map
    codes = permit_codes(d)
    eco = d["ecoregion"].fillna("").to_numpy(str)
    geoid = t["GEOID"].fillna("").to_numpy(str)
    keep = (w > 0) & (eco != "") & (geoid != "")
    tracts = t[keep & np.isfinite(pct)].drop_duplicates("GEOID")
    cut = tracts["popden"].quantile([1 / 3, 2 / 3]).to_numpy()
    people = t["popden"].to_numpy(float)
    dens = np.where(
        np.isnan(people), "?", np.where(people <= cut[0], "rural", np.where(people <= cut[1], "mid", "dense"))
    )
    corridor = np.where(seg.map(sh["n_lines"]).fillna(1).to_numpy() >= 2, "shared", "lone")
    county = np.array([g[:5] for g in geoid])
    new = seg.map(pd.read_csv(OUT / "strips.csv").set_index("segment_id")["appeared"]).notna().to_numpy()
    VULN_OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"segment_id": seg, "GEOID": t["GEOID"].to_numpy()}).to_csv(
        VULN_OUT / "segment_tract.csv", index=False
    )

    def med(xs, ws):
        return _sorted_wmedian(xs, ws) if ws.sum() > 0 else np.nan

    def build(vals, strata, lo, hi, rows):
        """Values sorted once; each stratum's bottom- and top-quarter positions, if both have 5 km or more."""
        o = np.flatnonzero(np.isfinite(vals) & rows)
        o = o[np.argsort(vals[o], kind="stable")]
        wo, lo_, hi_, cells = w[o], lo[o], hi[o], []
        names, inv = np.unique(strata[o], return_inverse=True)
        by = np.argsort(inv, kind="stable")  # each stratum's positions, still in value order
        edges = np.searchsorted(inv[by], np.arange(len(names) + 1))
        for i in range(len(names)):
            m = by[edges[i] : edges[i + 1]]
            a, b = m[lo_[m]], m[hi_[m]]
            if wo[a].sum() >= 5 and wo[b].sum() >= 5:
                cells.append((a, b, wo[m].sum()))
        return vals[o], wo, o, cells

    def diff(b, mu=None, cl=None):
        xs, wo, o, cells = b
        ws = wo if mu is None else wo * mu[cl[o]]
        num = den = 0.0
        for a, h, km in cells:
            x, y = med(xs[a], ws[a]), med(xs[h], ws[h])
            if np.isfinite(x) and np.isfinite(y):
                num, den = num + km * (y - x), den + km
        return num / den if den else np.nan

    def level(vals, sel):
        """One group's median % less green, standardized to the ecoregions' corridor km (cells of 5 km or more)."""
        o = np.flatnonzero(np.isfinite(vals) & keep)
        o = o[np.argsort(vals[o], kind="stable")]
        xs, wo, st = vals[o], w[o], eco[o]
        cells = [(np.flatnonzero((st == s) & sel[o]), w[keep & (eco == s)].sum()) for s in np.unique(st)]

        def f(mu=None, cl=None):
            ws = wo if mu is None else wo * mu[cl[o]]
            num = den = 0.0
            for idx, km in cells:
                if ws[idx].sum() >= 5:
                    num, den = num + km * _sorted_wmedian(xs[idx], ws[idx]), den + km
            return num / den if den else np.nan

        return f

    _, block_km = eb.block_size(pd.read_csv(eb.D50 / "correlogram.csv"))
    xy = np.column_stack([seg.map(sh["x"]).to_numpy(float), seg.map(sh["y"]).to_numpy(float)])
    if not np.isfinite(xy[keep & np.isfinite(pct)]).all():
        raise SystemExit(
            "some measured segments are not in headline_D50/sharing.csv: delete it and rerun "
            "ecoregion_bootstrap.py --corridor"
        )
    rng = np.random.default_rng(392)
    clusters = {}
    for name, cl in [("systems", codes), ("blocks", eb.spatial_blocks(np.nan_to_num(xy), block_km))]:
        k = cl.max() + 1
        clusters[name] = (cl, [np.bincount(rng.integers(0, k, k), minlength=k) for _ in range(draws)])

    def quantiles(boots):
        """Each clustering's 95% interval and its draws (NaN where a stratum has no top or bottom quarter)."""
        return (*np.nanquantile(boots, [0.025, 0.975]), boots) if np.isfinite(boots).any() else (np.nan, np.nan, boots)

    def wider(each):
        lo, hi, _ = max(each.values(), key=lambda c: c[1] - c[0] if np.isfinite(c[1] - c[0]) else -np.inf)
        return {
            "lo95": lo,
            "hi95": hi,
            **{f"{s}95_{name}": c[i] for name, c in each.items() for i, s in enumerate(("lo", "hi"))},
        }

    def interval(f):
        """The estimate, the wider of the two 95% intervals (plan D50) with each one, and each clustering's draws."""
        each = {name: quantiles(np.array([f(mu, cl) for mu in mult])) for name, (cl, mult) in clusters.items()}
        return f(), wider(each), {name: c[2] for name, c in each.items()}

    def cat(a, b):
        return np.char.add(np.char.add(a.astype(str), "|"), np.asarray(b).astype(str))

    comparisons = {
        "no strata": (np.full(len(d), "Texas"), keep),
        "same ecoregion": (eco, keep),
        VULN_TEST: (cat(eco, codes), keep),
        "same ecoregion and density (rural/mid/dense tracts)": (cat(eco, dens), keep),
        "same ecoregion and pipe service": (cat(eco, t["service"].fillna("?").to_numpy()), keep),
        "same ecoregion and corridor (lone/shared)": (cat(eco, corridor), keep),
        "same ecoregion, without the Houston metro": (eco, keep & ~np.isin(county, HOUSTON)),
        "same ecoregion, without the five metro cores": (eco, keep & ~np.isin(county, METRO_CORES)),
        "same ecoregion, rural tracts only": (eco, keep & (dens == "rural")),
        "same ecoregion, no new strips (rule 1)": (eco, keep & ~new),
    }
    tests, doses, ecos, springs = [], [], [], []
    for v, label in VULN_VARS.items():
        x = t[v].to_numpy(float)
        q = tracts[v].quantile([0.25, 0.5, 0.75]).to_numpy()
        lo, hi = x <= q[0], x >= q[2]
        for name, (strata, rows) in comparisons.items():
            b = build(pct, strata, lo, hi, rows)
            est, ci, _ = interval(lambda mu=None, cl=None, b=b: diff(b, mu, cl))
            tests.append(
                {
                    "variable": v,
                    "measure": label,
                    "comparison": name,
                    "estimate": est,
                    **ci,
                    "strata": len(b[3]),
                    "km": sum(c[2] for c in b[3]),
                    "stated_test": v in VULN_PRIMARY and name == VULN_TEST,
                }
            )
        bins = np.where(np.isfinite(x), np.digitize(x, q), -1)
        for j in range(4):
            est, ci, _ = interval(level(pct, bins == j))
            doses.append({"variable": v, "measure": label, "quarter": j + 1, "pct_less": est, **ci})
        for s in sorted(set(eco[keep])):
            b = build(pct, eco, lo, hi, keep & (eco == s))
            est, ci, _ = interval(lambda mu=None, cl=None, b=b: diff(b, mu, cl))
            ecos.append(
                {
                    "variable": v,
                    "measure": label,
                    "ecoregion": s,
                    "estimate": est,
                    **ci,
                    "km_bottom": w[keep & (eco == s) & lo].sum(),
                    "km_top": w[keep & (eco == s) & hi].sum(),
                }
            )
        boots = {name: np.empty((draws, len(YEARS))) for name in clusters}
        for j, y in enumerate(YEARS):
            b = build(by_year[:, j], eco, lo, hi, keep)
            est, ci, each = interval(lambda mu=None, cl=None, b=b: diff(b, mu, cl))
            for name in clusters:
                boots[name][:, j] = each[name]
            springs.append({"variable": v, "measure": label, "year": int(y), "estimate": est, **ci})
        pts = np.array([r["estimate"] for r in springs[-len(YEARS) :]])

        def per_decade(ys, sel):
            ok = sel & np.isfinite(ys)
            return np.polyfit(YEARS[ok], ys[ok], 1)[0] * 10 if ok.sum() >= 3 else np.nan

        for first, last in [(2008, 2017), (2018, 2026)]:
            sel = (YEARS >= first) & (YEARS <= last)
            ci = wider({name: quantiles(np.array([per_decade(r, sel) for r in bs])) for name, bs in boots.items()})
            tests.append(
                {
                    "variable": v,
                    "measure": label,
                    "comparison": f"trend per decade {first}-{last}, same ecoregion",
                    "estimate": per_decade(pts, sel),
                    **ci,
                    "strata": np.nan,
                    "km": np.nan,
                    "stated_test": False,
                }
            )
        print(f"  {label}: done", flush=True)
    tests, doses, ecos, springs = map(pd.DataFrame, (tests, doses, ecos, springs))
    for name, df in [("tests", tests), ("dose_response", doses), ("by_ecoregion", ecos), ("by_spring", springs)]:
        df.to_csv(VULN_OUT / f"{name}.csv", index=False)
    vulnerability_summary(
        tests,
        doses,
        ecos,
        springs,
        n=int(keep.sum()),
        km=w[keep].sum(),
        tracts=len(tracts),
        base=base,
        draws=draws,
        block_km=block_km,
    )


def vulnerability_summary(tests, doses, ecos, springs, n, km, tracts, base, draws, block_km):
    def ci(r, f="+.2f"):
        if not np.isfinite(r["estimate"]):
            return "-"
        return f"{r['estimate']:{f}} [{r['lo95']:{f}}, {r['hi95']:{f}}]"

    L = [
        f"# Neighborhood vulnerability and the land beside the pipe ({pd.Timestamp.today():%Y-%m-%d})",
        "",
        f"Every measured segment with a census tract ({n:,} segments, {km:,.0f} km of corridor ground) takes the 2022 "
        "tract its midpoint falls in and that tract's CDC/ATSDR Social Vulnerability Index 2022 values (ACS 2018-2022). "
        f"% less green: each segment's 2018-2026 median gap (rule 1) over one statewide baseline (NDVI {base:.3f}), as on "
        f"the map. For each measure the top quarter of tracts against the bottom quarter (quarters over the {tracts:,} "
        "tracts that hold measured segments), like with like within strata; positive = less green beside the pipe in "
        "the poorer, older, more minority or more vulnerable tracts, in points of % less green. 95% intervals (plan "
        f"D50): the wider of two, whole pipeline systems (T-4 permits) and {block_km} km spatial blocks, each drawn with "
        f"replacement ({draws:,} draws). Tract values describe the people of a tract, from one period, given to every "
        "spring: they say where the pipe runs, not who is exposed. First results, not findings. How the test was "
        "chosen: NOTE_2026-10-24.md.",
        "",
        f"## The stated test (Oct 24): {VULN_TEST}",
        "",
        f"| Measure | Top minus bottom quarter, points [95%] | Systems | {block_km} km blocks | Strata | km | "
        "Positive, interval excludes 0? |",
        "|---|---|---|---|---|---|---|",
    ]
    for _, r in tests[tests["stated_test"]].iterrows():
        L.append(
            f"| {r['measure']} | {ci(r)} | [{r['lo95_systems']:+.2f}, {r['hi95_systems']:+.2f}] | "
            f"[{r['lo95_blocks']:+.2f}, {r['hi95_blocks']:+.2f}] | {int(r['strata'])} | {r['km']:,.0f} | "
            f"{'yes' if r['lo95'] > 0 else 'no'} |"
        )
    L += [
        "",
        "## Every comparison (points [95%])",
        "",
        "| Comparison | " + " | ".join(VULN_VARS.values()) + " |",
        "|---|" + "---|" * len(VULN_VARS),
    ]
    for name, g in tests.groupby("comparison", sort=False):
        g = g.set_index("variable")
        L.append(
            f"| {name} | "
            + " | ".join(
                ci(g.loc[v]) + (" *" if np.sign(g.loc[v, "lo95"]) == np.sign(g.loc[v, "hi95"]) else "")
                for v in VULN_VARS
            )
            + " |"
        )
    L += [
        "",
        "\\* interval excludes 0. Trends: least squares of the yearly differences, per decade.",
        "",
        "## Each quarter's level (% less green, standardized to the ecoregions' corridor km)",
        "",
        "| Measure | Bottom quarter | 2nd | 3rd | Top quarter |",
        "|---|---|---|---|---|",
    ]
    for v, g in doses.groupby("variable", sort=False):
        L.append(
            f"| {VULN_VARS[v]} | "
            + " | ".join(f"{r.pct_less:.2f} [{r.lo95:.2f}, {r.hi95:.2f}]" for r in g.itertuples())
            + " |"
        )
    L += [
        "",
        "## By ecoregion (top minus bottom quarter, points [95%])",
        "",
        "| Ecoregion | " + " | ".join(VULN_VARS.values()) + " |",
        "|---|" + "---|" * len(VULN_VARS),
    ]
    for s, g in ecos.groupby("ecoregion"):
        g = g.set_index("variable")
        L.append(f"| {s} | " + " | ".join(ci(g.loc[v]) for v in VULN_VARS) + " |")
    L += ["", "## By spring (same ecoregion, points)", ""]
    for v, g in springs.groupby("variable", sort=False):
        L.append(f"- {VULN_VARS[v]}: " + ", ".join(f"{r.year} {r.estimate:+.1f}" for r in g.itertuples()))
    L += [
        "",
        "Files: tests.csv, dose_response.csv, by_ecoregion.csv, by_spring.csv, segment_tract.csv (each segment's "
        "tract GEOID, for a tract layer).",
    ]
    (VULN_OUT / "SUMMARY.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[:14]))
    print(f"wrote {VULN_OUT}")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--compare-statistics", action="store_true", help="re-estimate the 2.2%% every defensible way (census)"
    )
    ap.add_argument(
        "--vulnerability", action="store_true", help="the land beside the pipe by the tract's SVI 2022 (census)"
    )
    ap.add_argument("--draws", type=int, help="bootstrap draws (default 1000; 2000 for --vulnerability, plan D50)")
    a = ap.parse_args()
    if a.compare_statistics:
        compare_statistics(a.draws or 1000)
    elif a.vulnerability:
        vulnerability(a.draws or 2000)
    else:
        main()
