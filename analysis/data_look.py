"""Look at the data before modelling (OCNG 624 style): five figures for GEOG 392 Group 10, from existing tables only.
Nothing is re-measured or re-modelled. Every figure's values go to a CSV beside it. Writes only to HERE.
Run: python analysis/data_look.py (the repo venv)

Sources (README.md of results lists them):
 1 gap per segment     every_pipeline_record/segment_spring.parquet + strips.csv (rule 1), as every_pipeline_record.py
 2 matched pixels      the Sentinel-2 Earth Engine exports (outputs/geog392_zone_stats/wall_<region>_wall_<year>.csv),
                       counted with the census rule (each class's smaller pixel count of ring and comparison, summed)
 3 gap vs predictors   the drivers_vif feature table (models_2026-11/drivers_vif/drivers_vif.py, rebuilt the same way)
 4 19 springs          models_2026-11/trend_sensor_break/series.csv (network as it stood each spring)
 5 spills              spill_events/events.csv; the n of each test from h2_SUMMARY.md, h3_v2_SUMMARY.md, h4, h5

File names (one rule, so each file can be found from its figure number):
  figN_<topic>.png              the figure (N = figure number; a and b when one figure number has two PNGs)
  figN_<topic>.csv              the values that figure plots, same stem as its PNG
  figN_<topic>_<detail>.csv     a supporting table for that figure (_stats, _by_spring, _per_segment, ...)
  fig3_predictor_summary.csv    shared by 3a and 3b, so it carries the figure number without a letter
  MANIFEST.csv                  every input and output: size, modified time, SHA-256, the function that made it,
                                and the software versions; run_log.txt is the console record of the same run
A full run (no arguments) rewrites every file and the manifest; a partial run (e.g. `data_look.py 5`) redraws those
figures only and writes no log or manifest, so the manifest always describes one complete run.
"""

import sys
import hashlib
import platform
from datetime import datetime, timezone

sys.dont_write_bytecode = True  # never write __pycache__ into code (do not edit)
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats as ss

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the repository
from common.config import P  # noqa: E402  the project folder

R = P / "outputs" / "results"
HERE = R / "data_look_2026-11-08"
STATS = P / "outputs" / "geog392_zone_stats"
from common.land_cover import read_export  # noqa: E402  (read-only import)
from statsmodels.stats.outliers_influence import variance_inflation_factor  # noqa: E402

BLUE, ORANGE, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update(
    {
        "font.size": 9,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "figure.dpi": 150,
        "savefig.bbox": "tight",
        "figure.facecolor": "white",
    }
)
S2_YEARS = list(range(2018, 2027))
MIN_PX = 20
log = []


def say(s=""):
    print(s, flush=True)
    log.append(str(s))


def wmedian(v, w):
    o = np.argsort(v)
    c = np.cumsum(w[o])
    return float(v[o][np.searchsorted(c, c[-1] / 2)])


def hist_csv(v, edges, path, extra=None):
    cnt, e = np.histogram(v, bins=edges)
    df = pd.DataFrame({"bin_lo": e[:-1], "bin_hi": e[1:], "segments": cnt})
    if extra is not None:
        df = df.assign(**extra)
    df.to_csv(path, index=False)


# ---------------------------------------------------------------- 1 the per-segment corridor gap (census, Sentinel-2)
def fig1():
    say("== 1 per-segment gap, Sentinel-2 census")
    cols = ["segment_id", "ecoregion", "piece_m"] + [f"S{y}" for y in S2_YEARS]
    d = pd.read_parquet(R / "every_pipeline_record" / "segment_spring.parquet", columns=cols)
    st = pd.read_csv(R / "every_pipeline_record" / "strips.csv", usecols=["segment_id", "appeared"]).set_index(
        "segment_id"
    )
    appeared = d["segment_id"].map(st["appeared"]).to_numpy(float)
    m = d[[f"S{y}" for y in S2_YEARS]].to_numpy(float).copy()
    m[np.isfinite(appeared)[:, None] & (np.array(S2_YEARS)[None, :] < appeared[:, None])] = np.nan  # rule 1
    with np.errstate(all="ignore"):
        import warnings

        warnings.simplefilter("ignore", RuntimeWarning)
        g = np.nanmedian(m, 1)
    ok = np.isfinite(g)
    g, w = g[ok], d["piece_m"].to_numpy(float)[ok]
    med_w = wmedian(g, w)
    q = np.percentile(g, [1, 5, 25, 50, 75, 95, 99])
    st_ = {
        "segments": int(ok.sum()),
        "km": w.sum() / 1000,
        "length_weighted_median": med_w,
        "unweighted_median": q[3],
        "mean": g.mean(),
        "sd": g.std(ddof=1),
        "skewness": float(ss.skew(g)),
        "excess_kurtosis": float(ss.kurtosis(g)),
        "p01": q[0],
        "p05": q[1],
        "p25": q[2],
        "p75": q[4],
        "p95": q[5],
        "p99": q[6],
        "share_below_zero": float((g < 0).mean()),
        "share_below_minus_0.05": float((g < -0.05).mean()),
        "share_above_plus_0.05": float((g > 0.05).mean()),
        "min": g.min(),
        "max": g.max(),
    }
    pd.DataFrame([st_]).T.rename(columns={0: "value"}).to_csv(HERE / "fig1_gap_histogram_stats.csv")
    for k, v in st_.items():
        say(f"  {k}: {v:.5g}" if isinstance(v, float) else f"  {k}: {v:,}")
    lo, hi = -0.16, 0.12
    edges = np.round(np.arange(lo, hi + 1e-9, 0.004), 4)
    out = int(((g < lo) | (g > hi)).sum())
    hist_csv(g, edges, HERE / "fig1_gap_histogram.csv")
    say(f"  outside the plotted range [{lo}, {hi}]: {out:,} segments")
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.hist(g[(g >= lo) & (g <= hi)], bins=edges, color=BLUE, edgecolor="white", linewidth=0.3)
    ax.set_xlim(lo, hi)
    ax.axvline(0, color=MUTED, lw=1, ls=":")
    ax.axvline(med_w, color=INK, lw=1.6)
    ax.text(
        med_w - 0.002,
        ax.get_ylim()[1] * 0.95,
        f"median {med_w:+.4f}\n(length-weighted)",
        ha="right",
        va="top",
        fontsize=8,
    )
    ax.set_xlabel("Corridor gap per segment (NDVI, 0-50 m band minus matched ring; median of its Sentinel-2 springs)")
    ax.set_ylabel("Segments")
    ax.set_title(f"1. The corridor gap, {ok.sum():,} segments (Sentinel-2 2018-2026)", loc="left", fontsize=10)
    ax.text(
        0.99,
        0.6,
        f"skewness {st_['skewness']:+.2f}\n{st_['share_below_zero']:.0%} below zero\n"
        f"excess kurtosis {st_['excess_kurtosis']:.1f} (long tails)\n"
        f"{out:,} segments beyond the axis\n(1st-99th pct {q[0]:+.3f} to {q[6]:+.3f})",
        transform=ax.transAxes,
        ha="right",
        fontsize=8,
        color=MUTED,
    )
    fig.savefig(HERE / "fig1_gap_histogram.png")
    plt.close(fig)
    return d["segment_id"]


# ---------------------------------------------------------------- 2 matched pixels per segment
def sentinel2_regions():
    return sorted(
        f.name[len("wall_") : -len("_wall_2026.csv")]
        for f in STATS.glob("wall_*_wall_2026.csv")
        if "_landsat_wall_" not in f.name
    )


def fig2(census_ids):
    say("== 2 matched pixels per segment (Sentinel-2 exports)")
    regions = sentinel2_regions()
    say(f"  {len(regions)} regions x {len(S2_YEARS)} springs")
    gaps = pd.read_parquet(
        R / "every_pipeline_record" / "segment_spring.parquet", columns=["segment_id"] + [f"S{y}" for y in S2_YEARS]
    ).set_index("segment_id")
    mp = pd.DataFrame(index=pd.Index(census_ids, name="segment_id"))
    for y in S2_YEARS:
        parts = []
        for r in regions:
            e = read_export(STATS / f"wall_{r}_wall_{y}.csv", ["zone_id", "landcover", "NDVI_mean", "NDVI_count"])
            e = e.assign(
                segment_id=e["zone_id"].str.rsplit("_r", n=1).str[0],
                which=np.where(e["zone_id"].str.endswith("_r500-1000"), "comp", "ring"),
            )
            e = e[e["NDVI_count"] > 0]
            w = e.pivot_table(
                index=["segment_id", "landcover"], columns="which", values="NDVI_count", aggfunc="first"
            ).dropna()
            parts.append(np.minimum(w["ring"], w["comp"]).groupby(level=0).sum())
        s = pd.concat(parts)
        mp[f"S{y}"] = s.reindex(mp.index).fillna(0)
        say(f"  {y}: {int((mp[f'S{y}'] < MIN_PX).sum()):,} of {len(mp):,} segments under {MIN_PX} matched pixels")
    # check: the census keeps a spring exactly when matched >= 20
    agree = np.mean([((mp[f"S{y}"] >= MIN_PX) == gaps.reindex(mp.index)[f"S{y}"].notna()).mean() for y in S2_YEARS])
    say(f"  check: matched >= {MIN_PX} agrees with a measured census gap in {agree:.4%} of segment-springs")
    med = mp.median(axis=1)
    springs_ok = (mp >= MIN_PX).sum(axis=1)
    q = np.percentile(med, [1, 5, 10, 25, 50, 75, 90])
    stats = {
        "segments": len(mp),
        "median_of_segment_medians": q[4],
        "p01": q[0],
        "p05": q[1],
        "p10": q[2],
        "p25": q[3],
        "p75": q[5],
        "p90": q[6],
        "segments_median_under_20": int((med < MIN_PX).sum()),
        "segments_median_20_to_49": int(((med >= MIN_PX) & (med < 50)).sum()),
        "segments_median_under_100": int((med < 100).sum()),
        "segments_with_all_9_springs": int((springs_ok == 9).sum()),
        "segments_with_no_spring": int((springs_ok == 0).sum()),
        "segments_with_zero_matched_every_spring": int((mp.max(axis=1) == 0).sum()),
        "segments_losing_1_to_8_springs": int(((springs_ok > 0) & (springs_ok < 9)).sum()),
        "segment_springs_1_to_19": int(((mp > 0) & (mp < MIN_PX)).to_numpy().sum()),
        "max_segment_median": float(med.max()),
        "segment_springs_under_20": int((mp < MIN_PX).to_numpy().sum()),
        "segment_springs_total": int(mp.size),
        "agreement_with_census_gaps": float(agree),
    }
    for k, v in stats.items():
        say(f"  {k}: {v:.5g}" if isinstance(v, float) else f"  {k}: {v:,}")
    pd.DataFrame([stats]).T.rename(columns={0: "value"}).to_csv(HERE / "fig2_matched_pixels_stats.csv")
    by = pd.DataFrame(
        {
            "spring": S2_YEARS,
            "segments_under_20": [int((mp[f"S{y}"] < MIN_PX).sum()) for y in S2_YEARS],
            "median_matched": [float(mp[f"S{y}"].median()) for y in S2_YEARS],
        }
    )
    by.to_csv(HERE / "fig2_matched_pixels_by_spring.csv", index=False)
    mp.assign(median_matched=med, springs_with_20=springs_ok).reset_index().to_csv(
        HERE / "fig2_matched_pixels_per_segment.csv", index=False
    )
    edges = np.arange(0, 10 * np.ceil((med.max() + 1) / 10) + 1, 10)
    hist_csv(med, edges, HERE / "fig2_matched_pixels.csv")
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.hist(med, bins=edges, color=BLUE, edgecolor="white", linewidth=0.3)
    ax.set_yscale("log")
    ax.axvline(MIN_PX, color=ORANGE, lw=1.8)
    ax.text(
        MIN_PX + 6,
        ax.get_ylim()[1] * 0.6,
        f"cutoff {MIN_PX} pixels: {stats['segments_with_no_spring']:,} segments never reach it\n"
        f"({stats['segments_with_zero_matched_every_spring']:,} have no matched pixel in any spring);\n"
        f"{stats['segments_losing_1_to_8_springs']:,} more lose 1-8 of their 9 springs",
        va="top",
        fontsize=8,
    )
    ax.axvline(q[4], color=INK, lw=1.2, ls="--")
    ax.text(q[4] - 6, ax.get_ylim()[1] * 0.02, f"median {q[4]:,.0f}", ha="right", fontsize=8)
    ax.set_xlabel("Matched (like-for-like land cover) 10 m pixels per segment, median of its 9 Sentinel-2 springs")
    ax.set_ylabel("Segments (log scale)")
    ax.set_title(f"2. Matched pixels per segment, {len(mp):,} census segments", loc="left", fontsize=10)
    fig.savefig(HERE / "fig2_matched_pixels.png")
    plt.close(fig)


# ---------------------------------------------------------------- 3 gap against the predictors, and their correlations
def features():
    """The drivers_vif feature table, rebuilt line for line as models_2026-11/drivers_vif/drivers_vif.py does."""
    A, OUT = P / "outputs/agent", R / "indices_2026-11-07"
    IDX = ["NDVI", "NDMI", "SAVI", "MNDWI", "NDRE", "S2REP", "BSI"]
    seg = pd.read_parquet(
        A / "segments.parquet",
        columns=["segment_id", "ecoregion", "elevation_m", "slope_deg", "hand_m", "twi", "water_share", "diameter_in"],
    ).set_index("segment_id")
    sv = pd.read_parquet(OUT / "segment_gaps_natural.parquet")
    gap = (
        sv[(sv["ring"] == "0-50") & (sv["grp"] == "natural")]
        .pivot(index="segment_id", columns="index", values="gap")[IDX]
        .dropna()
    )
    cl = pd.read_csv(OUT / "segment_comparison_level.csv", index_col="segment_id").add_prefix("nearby_")
    sh = pd.read_parquet(OUT / "seg_spring_natural_pixels.parquet")
    sh = sh[sh["ring"] == "0-50"].groupby("segment_id")[["forest", "shrub", "grassland", "total"]].sum()
    lc = pd.DataFrame({f"share_{c}": sh[c] / sh["total"] for c in ["forest", "shrub", "grassland"]})
    dr = pd.read_parquet(A / "drought.parquet", columns=["zone_id", "spei90d"])
    dr["segment_id"] = dr["zone_id"].str.rsplit("_r", n=1).str[0]
    dr = dr.groupby("segment_id")["spei90d"].mean().rename("drought_spei90d")
    F = seg.join(cl).join(lc).join(dr).reindex(gap.index)
    num = [c for c in F.columns if c.startswith("nearby_")] + [
        "share_forest",
        "share_shrub",
        "share_grassland",
        "elevation_m",
        "slope_deg",
        "hand_m",
        "twi",
        "water_share",
        "diameter_in",
        "drought_spei90d",
    ]
    return F, num, gap["NDVI"].rename("gap_ndvi")


def fig3():
    say("== 3 gap against predictors (1,915-segment natural-land sample)")
    F, num, y = features()
    say(f"  {len(F):,} segments, {len(num)} numeric predictors")
    Z = F[num].fillna(F[num].median())
    Zs = (Z - Z.mean()) / Z.std()
    Zc = np.column_stack([np.ones(len(Zs)), Zs.to_numpy()])
    vif = pd.Series([variance_inflation_factor(Zc, i + 1) for i in range(len(num))], index=num, name="vif")
    ref = pd.read_csv(R / "models_2026-11" / "drivers_vif" / "vif_all17.csv").set_index("feature")["vif"]
    say(
        f"  check: VIF reproduces drivers_vif/vif_all17.csv, largest difference {float((vif - ref.reindex(vif.index)).abs().max()):.2e}"
    )
    missing = F[num].isna().sum()
    corr = pd.concat([y, F[num]], axis=1).corr(method="pearson")  # pairwise complete rows, raw (not imputed) values
    corr.round(4).to_csv(HERE / "fig3b_predictor_correlations.csv")
    summary = pd.DataFrame(
        {
            "r_with_gap": corr.loc[num, "gap_ndvi"],
            "vif": vif,
            "missing": missing,
            "max_abs_r_with_other_predictor": [corr.loc[c, [o for o in num if o != c]].abs().max() for c in num],
            "most_correlated_with": [corr.loc[c, [o for o in num if o != c]].abs().idxmax() for c in num],
        }
    )
    summary.sort_values("vif", ascending=False).round(4).to_csv(HERE / "fig3_predictor_summary.csv")
    say(summary.sort_values("vif", ascending=False).round(3).to_string())
    pd.concat([y, F[num + ["ecoregion"]]], axis=1).reset_index().to_csv(
        HERE / "fig3a_gap_vs_predictors.csv", index=False
    )
    show = [
        ("drought_spei90d", "Drought (SPEI 90-day; lower = drier)"),
        ("nearby_NDVI", "Nearby greenness (NDVI of matched ring)"),
        ("nearby_NDRE", "Nearby red-edge index (NDRE)"),
        ("share_forest", "Forest share of the 0-50 m band"),
        ("diameter_in", "Pipe diameter (in)"),
        ("hand_m", "Height above drainage (m)"),
    ]
    fig, axs = plt.subplots(2, 3, figsize=(9.5, 5.8))
    for ax, (c, lab) in zip(axs.ravel(), show):
        ok = F[c].notna()
        ax.scatter(F.loc[ok, c], y[ok], s=5, color=BLUE, alpha=0.35, linewidths=0)
        ax.axhline(0, color=MUTED, lw=0.8, ls=":")
        r = corr.loc[c, "gap_ndvi"]
        ax.set_title(f"{lab}\nr = {r:+.2f}, VIF {vif[c]:.1f}", fontsize=8, loc="left")
        ax.set_ylim(np.percentile(y, 0.5), np.percentile(y, 99.5))
        if c == "hand_m":
            ax.set_xlim(0, np.nanpercentile(F[c], 99))
            ax.set_title(ax.get_title() + " (x to 99th pct)", fontsize=8, loc="left")
    for ax in axs[:, 0]:
        ax.set_ylabel("Corridor gap (NDVI)")
    fig.suptitle(
        "3a. The corridor gap against its main predictors (1,915 sample segments, natural land; y clipped to 0.5-99.5%)",
        x=0.01,
        ha="left",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(HERE / "fig3a_gap_vs_predictors.png")
    plt.close(fig)

    order = list(summary.sort_values("vif", ascending=False).index)
    C = corr.loc[["gap_ndvi"] + order, ["gap_ndvi"] + order]
    fig, ax = plt.subplots(figsize=(8.5, 7.2))
    im = ax.imshow(C.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1)
    labels = ["GAP (NDVI)"] + [
        f"{c}  (VIF {vif[c]:.0f})" if vif[c] >= 10 else f"{c}  (VIF {vif[c]:.1f})" for c in order
    ]
    ax.set_xticks(range(len(C)))
    ax.set_xticklabels(["GAP"] + order, rotation=90, fontsize=7)
    ax.set_yticks(range(len(C)))
    ax.set_yticklabels(labels, fontsize=7)
    ax.grid(False)
    for i in range(len(C)):
        for j in range(len(C)):
            v = C.iat[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=5.5, color="white" if abs(v) > 0.6 else INK)
    fig.colorbar(im, ax=ax, shrink=0.7, label="Pearson r")
    ax.set_title("3b. Correlations among the 17 predictors and the gap, sorted by VIF", loc="left", fontsize=10)
    fig.savefig(HERE / "fig3b_predictor_correlations.png")
    plt.close(fig)


# ---------------------------------------------------------------- 4 the 19 springs
def fig4():
    say("== 4 the 19 spring gaps")
    s = pd.read_csv(R / "models_2026-11" / "trend_sensor_break" / "series.csv")
    s["sensor"] = np.where(s["s2"] == 1, "Sentinel-2", "Landsat (on Sentinel-2 scale)")
    by = pd.read_csv(R / "every_pipeline_record" / "by_spring.csv").set_index("year")
    s["check_by_spring_csv"] = s["year"].map(by["gap: Network as it stood each spring (D37 rule 1)"])
    say(
        f"  check: series.csv equals by_spring.csv, largest difference {float((s['gap'] - s['check_by_spring_csv']).abs().max()):.2e}"
    )
    s[["year", "sensor", "gap", "statewide_departure"]].to_csv(HERE / "fig4_spring_gaps.csv", index=False)
    g = s.groupby("sensor")["gap"].agg(["count", "mean", "median", "min", "max", "std"])
    g.round(5).to_csv(HERE / "fig4_spring_gaps_by_sensor.csv")
    say(g.round(5).to_string())
    r = ss.pearsonr(s["statewide_departure"], s["gap"])
    say(f"  gap vs spring greenness departure: r {r[0]:+.3f} (p {r[1]:.3f}), n {len(s)}")
    for sen, grp in s.groupby("sensor"):
        rr = ss.pearsonr(grp["statewide_departure"], grp["gap"])
        say(f"    {sen}: r {rr[0]:+.3f} (p {rr[1]:.3f}), n {len(grp)}")
    pd.DataFrame(
        [{"group": "all 19", "r": r[0], "p": r[1], "n": len(s)}]
        + [
            {
                "group": sen,
                "r": ss.pearsonr(gp["statewide_departure"], gp["gap"])[0],
                "p": ss.pearsonr(gp["statewide_departure"], gp["gap"])[1],
                "n": len(gp),
            }
            for sen, gp in s.groupby("sensor")
        ]
    ).to_csv(HERE / "fig4_spring_gaps_greenness_r.csv", index=False)
    col = {"Landsat (on Sentinel-2 scale)": BLUE, "Sentinel-2": ORANGE}
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.5, 3.6), gridspec_kw={"width_ratios": [1.5, 1]})
    for sen, grp in s.groupby("sensor"):
        a.plot(grp["year"], grp["gap"], color=col[sen], lw=1.5, marker="o", ms=5, label=sen)
        b.scatter(
            grp["statewide_departure"], grp["gap"], color=col[sen], s=28, label=sen, edgecolor="white", linewidth=0.8
        )
    a.axvline(2017.5, color=MUTED, lw=1, ls="--")
    a.text(2017.6, s["gap"].max(), "satellite change", fontsize=7, color=MUTED, va="top")
    a.set_xticks(range(2008, 2027, 2))
    a.set_ylabel("Network gap (NDVI)")
    a.set_xlabel("Spring")
    a.set_title("4a. The gap every spring, 2008-2026", loc="left", fontsize=10)
    a.legend(fontsize=7, frameon=False, loc="lower left")
    for _, rw in s[s["year"].isin([2019, 2020])].iterrows():
        a.annotate(
            str(int(rw["year"])), (rw["year"], rw["gap"]), xytext=(4, -8), textcoords="offset points", fontsize=7
        )
        b.annotate(
            str(int(rw["year"])),
            (rw["statewide_departure"], rw["gap"]),
            xytext=(4, -8),
            textcoords="offset points",
            fontsize=7,
        )
    b.set_xlabel("Spring greenness departure (statewide)")
    b.set_title(f"4b. Against spring greenness (r {r[0]:+.2f})", loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(HERE / "fig4_spring_gaps.png")
    plt.close(fig)


# ---------------------------------------------------------------- 5 spills: how many, when, how big
def fig5():
    say("== 5 spills by year and size")
    e = pd.read_csv(R / "spill_events" / "events.csv")
    ev = (
        e.sort_values("rank")
        .groupby("event_id")
        .agg(event_date=("event_date", "first"), barrels=("event_barrels", "first"), keep_rules=("keep_rules", "max"))
        .reset_index()
    )
    ev["year"] = pd.to_datetime(ev["event_date"]).dt.year
    ev["size"] = np.where(ev["barrels"] >= 50, "50 barrels or more", "under 50 barrels")
    say(f"  {len(e)} reports, {len(ev)} events; {int((ev['barrels'] >= 50).sum())} of 50 barrels or more")
    by = ev.pivot_table(index="year", columns="size", values="event_id", aggfunc="count", fill_value=0)
    by = by.reindex(range(int(ev["year"].min()), int(ev["year"].max()) + 1), fill_value=0)
    by.to_csv(HERE / "fig5_spills_by_year.csv")
    say(by.to_string())
    bins = [5, 10, 20, 50, 100, 500, 1000, 5000, 1e9]  # the spill set keeps reports of 5 barrels or more
    lab = ["5-10", "10-20", "20-50", "50-100", "100-500", "500-1,000", "1,000-5,000", "5,000+"]
    sz = pd.cut(ev["barrels"], bins, right=False, labels=lab).value_counts().reindex(lab)
    sz.rename("events").to_frame().to_csv(HERE / "fig5_spills_by_size.csv")
    q = ev["barrels"].describe(percentiles=[0.25, 0.5, 0.75, 0.9])
    q.to_csv(HERE / "fig5_spills_barrels_stats.csv")
    say(q.round(1).to_string())
    say(
        f"  barrels skewness {ss.skew(ev['barrels']):.2f}; log10 skewness {ss.skew(np.log10(ev['barrels'].clip(lower=0.1))):.2f}"
    )
    tests = pd.DataFrame(
        [
            ("H2 Sentinel-2, 50+ bbl, 2nd spring (E2)", 8, "h2_SUMMARY.md:12"),
            ("H2 Sentinel-2, 50+ bbl, 1st spring (E1)", 11, "h2_SUMMARY.md:11"),
            ("H5 test spills 2023-2026", 10, "h5/RESULTS_H5.md:32"),
            ("H3 Sentinel-2, distance slope", 15, "h3_v2_SUMMARY.md:11"),
            ("Spill headline Sentinel-2, all sizes (E1)", 18, "h2_SUMMARY.md:30"),
            ("H2 Landsat, 50+ bbl (E1)", 19, "h2_SUMMARY.md:15"),
            ("H4b duration, springs +2 and +3", 24, "h4/RESULTS_H4.md:18"),
            ("H3 Landsat, distance slope", 29, "h3_v2_SUMMARY.md:14"),
            ("H4a size, first spring", 33, "h4/RESULTS_H4.md:17"),
            ("Spill headline Landsat, all sizes (E1)", 34, "h2_SUMMARY.md:34"),
        ],
        columns=["test", "spills", "source"],
    )
    tests.to_csv(HERE / "fig5_spills_per_test.csv", index=False)
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1.5, 1, 1.3]})
    a, b, c = axs
    a.bar(by.index, by["under 50 barrels"], color=BLUE, label="under 50 barrels", edgecolor="white", linewidth=0.6)
    a.bar(
        by.index,
        by["50 barrels or more"],
        bottom=by["under 50 barrels"],
        color=ORANGE,
        label="50 barrels or more",
        edgecolor="white",
        linewidth=0.6,
    )
    a.axvline(2017.5, color=MUTED, lw=1, ls="--")
    a.set_title(f"5a. {len(ev)} spill events by year", loc="left", fontsize=10)
    a.set_ylabel("Events")
    a.legend(fontsize=7, frameon=False)
    b.barh(lab, sz.values, color=BLUE, edgecolor="white")
    b.invert_yaxis()
    b.axhline(3.5, color=ORANGE, lw=1.2)
    b.text(sz.max() * 0.98, 3.4, "50-barrel line", ha="right", va="bottom", fontsize=7)
    b.set_title("5b. By size (barrels)", loc="left", fontsize=10)
    b.set_xlabel("Events")
    c.barh(tests["test"], tests["spills"], color=MUTED, edgecolor="white")
    c.invert_yaxis()
    for i, v in enumerate(tests["spills"]):
        c.text(v + 0.5, i, str(v), va="center", fontsize=7)
    c.axvline(len(ev), color=ORANGE, lw=1.2)
    c.text(len(ev) - 2, len(tests) - 0.6, f"all {len(ev)}\nevents", ha="right", fontsize=7)
    c.tick_params(axis="y", labelsize=7)
    c.set_title(f"5c. Spills each test uses (of {len(ev)})", loc="left", fontsize=10)
    c.set_xlabel("Spills in the test")
    fig.tight_layout()
    fig.savefig(HERE / "fig5_spills.png")
    plt.close(fig)


# ---------------------------------------------------------------- manifest: every input and output of a full run
EXPORTS = "outputs/geog392_zone_stats/wall_<region>_wall_<year>.csv"
INPUTS = {  # path under projects/ -> figures that read it
    "outputs/results/every_pipeline_record/segment_spring.parquet": "1, 2",
    "outputs/results/every_pipeline_record/strips.csv": "1",
    EXPORTS: "2",
    "code (do not edit)/common/land_cover.py": "2 (read_export)",
    "outputs/agent/segments.parquet": "3",
    "outputs/agent/drought.parquet": "3",
    "outputs/results/indices_2026-11-07/segment_gaps_natural.parquet": "3",
    "outputs/results/indices_2026-11-07/segment_comparison_level.csv": "3",
    "outputs/results/indices_2026-11-07/seg_spring_natural_pixels.parquet": "3",
    "outputs/results/models_2026-11/drivers_vif/vif_all17.csv": "3 (check)",
    "outputs/results/models_2026-11/trend_sensor_break/series.csv": "4",
    "outputs/results/every_pipeline_record/by_spring.csv": "4 (check)",
    "outputs/results/spill_events/events.csv": "5",
    "outputs/results/h2_SUMMARY.md": "5 (test n)",
    "outputs/results/h3_v2_SUMMARY.md": "5 (test n)",
    "outputs/results/h4/RESULTS_H4.md": "5 (test n)",
    "outputs/results/h5/RESULTS_H5.md": "5 (test n)",
}
OUTPUTS = {  # file -> (figure, made by, what it holds)
    "fig1_gap_histogram.png": ("1", "fig1", "Histogram of the per-segment corridor gap, median marked"),
    "fig1_gap_histogram.csv": ("1", "fig1", "Plotted values: segments per 0.004 NDVI bin, -0.16 to 0.12"),
    "fig1_gap_histogram_stats.csv": (
        "1",
        "fig1",
        "Segments, km, weighted and plain median, mean, SD, skewness, kurtosis, percentiles, shares",
    ),
    "fig2_matched_pixels.png": ("2", "fig2", "Histogram of matched pixels per segment, 20-pixel cutoff marked"),
    "fig2_matched_pixels.csv": ("2", "fig2", "Plotted values: segments per 10-pixel bin of the segment median"),
    "fig2_matched_pixels_stats.csv": (
        "2",
        "fig2",
        "Percentiles, segments under the cutoff, agreement with census gaps",
    ),
    "fig2_matched_pixels_by_spring.csv": (
        "2",
        "fig2",
        "Segments under 20 matched pixels and median matched pixels, each spring",
    ),
    "fig2_matched_pixels_per_segment.csv": ("2", "fig2", "Matched pixels for every census segment and spring"),
    "fig3a_gap_vs_predictors.png": ("3a", "fig3", "Gap against six predictors, natural-land sample"),
    "fig3a_gap_vs_predictors.csv": ("3a", "fig3", "Plotted values: the gap and all 17 predictors per sample segment"),
    "fig3_predictor_summary.csv": ("3a, 3b", "fig3", "Per predictor: r with gap, VIF, missing, strongest partner"),
    "fig3b_predictor_correlations.png": (
        "3b",
        "fig3",
        "Pearson correlation matrix of gap and 17 predictors, sorted by VIF",
    ),
    "fig3b_predictor_correlations.csv": ("3b", "fig3", "Plotted values: the Pearson correlation matrix"),
    "fig4_spring_gaps.png": ("4", "fig4", "Network gap each spring 2008-2026 by sensor, and against spring greenness"),
    "fig4_spring_gaps.csv": ("4", "fig4", "Plotted values: year, sensor, gap, statewide greenness departure"),
    "fig4_spring_gaps_by_sensor.csv": ("4", "fig4", "Count, mean, median, min, max, SD of the gap by sensor"),
    "fig4_spring_gaps_greenness_r.csv": ("4", "fig4", "Pearson r and p of gap vs greenness: all springs and by sensor"),
    "fig5_spills.png": ("5", "fig5", "Spill events by year and size, and spills used by each test"),
    "fig5_spills_by_year.csv": ("5a", "fig5", "Plotted values: events per year, under and over 50 barrels"),
    "fig5_spills_by_size.csv": ("5b", "fig5", "Plotted values: events per size class (barrels)"),
    "fig5_spills_per_test.csv": (
        "5c",
        "fig5",
        "Plotted values: spills in each test, with the line each count is read from",
    ),
    "fig5_spills_barrels_stats.csv": ("5", "fig5", "Barrels per event: count, mean, SD, percentiles"),
    "run_log.txt": ("all", "main", "Console record of the run, with the built-in checks"),
    "data_look.py": ("all", "-", "This script"),
    "SUMMARY.md": ("all", "-", "What each figure shows (written by hand from the CSVs)"),
}


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def row(kind, path, base, figure, made_by, what):
    st = path.stat()
    return {
        "kind": kind,
        "file": path.relative_to(base).as_posix(),
        "figure": figure,
        "made_by_or_used_by": made_by,
        "description": what,
        "bytes": st.st_size,
        "modified_utc": datetime.fromtimestamp(st.st_mtime, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sha256": sha256(path),
    }


CODE = Path(__file__).resolve().parents[1]  # this repository (the Drive layout called it "code (do not edit)")


def where(rel: str) -> Path:
    """An INPUTS path: under the repository for "code (do not edit)/...", else under the project folder."""
    head = "code (do not edit)/"
    return CODE / rel[len(head) :] if rel.startswith(head) else P / rel


def manifest(started):
    """Check every file in HERE follows the naming list, write run_log.txt, then hash inputs and outputs."""
    import shutil

    if not (HERE / "data_look.py").exists():  # a clean folder: keep a copy of this script beside its results, as saved
        shutil.copy2(Path(__file__), HERE / "data_look.py")
    hand = {"SUMMARY.md"} - {f.name for f in HERE.iterdir()}  # written by hand after the run, so absent in a new folder
    if hand:
        say("  SUMMARY.md is written by hand and is not in this folder yet: left out of the manifest")
    found = {f.name for f in HERE.iterdir() if f.is_file()} - {
        "MANIFEST.csv",
        "desktop.ini",
    }  # desktop.ini: Google Drive's own
    stray, missing = sorted(found - set(OUTPUTS)), sorted(set(OUTPUTS) - found - {"run_log.txt"} - hand)
    if stray or missing:
        raise SystemExit(f"manifest: files not in the naming list {stray}; listed but missing {missing}")
    inputs = []
    for rel, figs in INPUTS.items():
        paths = (
            [STATS / f"wall_{r}_wall_{y}.csv" for r in sentinel2_regions() for y in S2_YEARS]
            if rel == EXPORTS
            else [where(rel)]
        )
        inputs += [
            (p, figs, "Earth Engine Sentinel-2 export (zone statistics)" if rel == EXPORTS else "") for p in paths
        ]
    say(f"== manifest: {len(inputs)} input files, {len(OUTPUTS)} outputs, no stray or missing names")
    (HERE / "run_log.txt").write_text("\n".join(log), encoding="utf-8")  # the log is final before it is hashed
    rows = [row("input", p, P if p.is_relative_to(P) else CODE.parent, figs, "read", what) for p, figs, what in inputs]
    for n, (fg, fn, w) in OUTPUTS.items():
        if n in hand:
            continue
        r = row("output", HERE / n, HERE, fg, {"-": "", "main": "data_look.py"}.get(fn, f"data_look.py:{fn}()"), w)
        if n == "SUMMARY.md":
            r["sha256"] = ""  # hand-written and edited after runs, so not hashed
        rows.append(r)
    import matplotlib as mpl
    import scipy
    import statsmodels
    import pyarrow

    soft = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "matplotlib": mpl.__version__,
        "scipy": scipy.__version__,
        "statsmodels": statsmodels.__version__,
        "pyarrow": pyarrow.__version__,
        "os": platform.platform(),
        "interpreter": sys.executable,
        "command": "python data_look.py (full run)",
        "run_started_utc": started,
    }
    rows += [{"kind": "software", "file": k, "description": v} for k, v in soft.items()]
    pd.DataFrame(rows).astype({"bytes": "Int64"}).to_csv(
        HERE / "MANIFEST.csv", index=False
    )  # whole bytes, blank for software
    print(f"MANIFEST.csv written: {len(rows)} rows", flush=True)


if __name__ == "__main__":
    started = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    HERE.mkdir(exist_ok=True)
    only = set(sys.argv[1:]) or {"1", "2", "3", "4", "5"}  # e.g. `data_look.py 5` redraws figure 5 only
    ids = fig1() if only & {"1", "2"} else None
    if "3" in only:
        fig3()
    if "4" in only:
        fig4()
    if "5" in only:
        fig5()
    if "2" in only:
        fig2(ids)
    if len(only) == 5:  # full run: the log and the manifest
        manifest(started)
