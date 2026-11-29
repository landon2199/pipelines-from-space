"""Part 3, plan 9: where does the corridor gap cluster, does it hold every spring, and is it changing? 2018-2026.

For every sampled segment and spring, the 0-50 m gap (ring minus its comparison ring, like-for-like land cover, from
the agent tables) goes to ArcGIS Pro's Hot Spot Analysis (Getis-Ord Gi*, each segment's nearest neighbors, false
discovery rate correction), once per spring (analysis/arcgis_gi_by_spring.py). Then, per segment:
  - how many of the nine springs it is a significant cold spot (95%) and how many a hot spot. Negative gaps mean
    less green next to the pipe, so cold spots are where pipelines thin the vegetation most;
  - its 2018-2026 trend: Mann-Kendall (Kendall's tau of the gap on the year) with the Theil-Sen slope, and the
    Benjamini-Hochberg correction across segments.
The sample is stratified: the map shows where effects cluster among sampled segments; the statewide trend line uses
the sample weights.

Writes, in --out: input.gpkg, gi_by_spring.gdb and .csv, segments.csv, figure_hot_spots_<index>.png and SUMMARY.md.
Usage: python hot_spots_by_spring.py [--index NDVI] [--neighbors 8] [--out outputs/results/hot_spots_by_spring]

--census (plan, Oct 21 rules; from the Esri Spatial Data Science MOOC, section 4): the same questions for the census,
which has 19 springs (2008-2026), enough for a space-time cube. Every measured segment goes into the map dataset's 10 km
hexagons; each hexagon and spring gets its segments' length-weighted median % less green (hot = less green beside the
pipe). ArcGIS Pro then runs Emerging Hot Spot Analysis (new, intensifying, persistent ...), Change Point Detection
(since when) and Cluster and Outlier Analysis (hexagons unlike their neighbors). Writes outputs/results/space_time_census.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.config import AGENT, ARCPY_PYTHON, CORRIDOR, ECOREGIONS, P, R  # noqa: E402
from common.stats import wmedian  # noqa: E402

HERE = Path(__file__).resolve().parent
CLASSES = [
    ("cold spot in 7-9 springs", "#08306b"),
    ("cold spot in 4-6", "#2171b5"),
    ("cold spot in 1-3", "#9ecae1"),
    ("hot spot in 1-3", "#fcbba1"),
    ("hot spot in 4-6", "#ef3b2c"),
    ("hot spot in 7-9 springs", "#67000d"),
]
MAP_DATA = P / "outputs" / "maps" / "Group 10 map data" / "Group 10 map data.gpkg"
CENSUS_OUT = R / "space_time_census"
YEARS = list(range(2008, 2027))  # Landsat 2008-2017 on the Sentinel-2 scale, Sentinel-2 2018-2026
MIN_SEGMENTS = 5  # per hexagon and spring, as in the map dataset's hexagons


def build_input(index: str, out: Path):
    s = pd.read_parquet(
        AGENT / "segment_springs.parquet", columns=["segment_id", "year", "ring", "index", "diff_same_lc", "weight"]
    )
    s = (
        s[(s["index"] == index) & (s["ring"] == "0-50 m")]
        .dropna(subset=["diff_same_lc"])
        .rename(columns={"diff_same_lc": "gap"})
    )
    pts = gpd.read_file(AGENT / "segment_points.gpkg", columns=["segment_id", "ecoregion", "diameter_class"])
    d = pts.merge(s[["segment_id", "year", "gap"]], on="segment_id")
    path = out / "input.gpkg"
    d.to_file(path, layer="segment_springs", driver="GPKG")
    print(f"input: {d['segment_id'].nunique():,} segments, {len(d):,} segment-springs")
    return path, s, pts


def census_input(out: Path) -> tuple[Path, dict]:
    """The census in 10 km hexagons, one value per hexagon and spring: the length-weighted median of its segments'
    % less green (one statewide baseline; every spring as measured, no rule 1, because the question is when patterns
    start), where MIN_SEGMENTS or more segments have a value. Only hexagons complete in all 19 springs go into the cube:
    an empty bin means "no data", not zero (MOOC), and the cube must not fill it. Since D50 the medians weigh each
    segment by its corridor ground (length / measured lines within 50 m), as the headline does."""
    segs = gpd.read_file(
        MAP_DATA,
        layer="pipeline_segments",
        columns=["length_m", "ground_weight", "strip_appeared"] + [f"pct_less_{y}" for y in YEARS],
    )
    segs["length_m"] = segs["length_m"] * segs["ground_weight"].fillna(1)  # D50: per km of corridor ground
    hexes = gpd.read_file(MAP_DATA, layer="hexagons_10km")
    hexes["hex_id"] = np.arange(1, len(hexes) + 1)
    mids = gpd.GeoDataFrame(
        segs.drop(columns="geometry"), geometry=segs.geometry.interpolate(0.5, normalized=True), crs=segs.crs
    )
    j = gpd.sjoin(mids, hexes[["hex_id", "geometry"]], predicate="within")
    # new strips (D37 rule 1) per hexagon: a "new" hot spot may just be new construction, since rule 1 is off here
    hexes = hexes.join(
        j.groupby("hex_id")["strip_appeared"].agg(
            new_strips="count", new_strips_2018_on=lambda s: int((s >= 2018).sum())
        ),
        on="hex_id",
    )
    rows = []
    for h, g in j.groupby("hex_id"):
        w = g["length_m"].to_numpy(float)
        for y in YEARS:
            v = g[f"pct_less_{y}"].to_numpy(float)
            ok = ~np.isnan(v)
            if ok.sum() >= MIN_SEGMENTS:
                rows.append((h, y, int(ok.sum()), wmedian(v[ok], w[ok])))
    long = pd.DataFrame(rows, columns=["hex_id", "year", "segments_spring", "pct_less"])
    springs = long.groupby("hex_id")["year"].nunique()
    keep = springs.index[springs == len(YEARS)]
    d = hexes[["hex_id", "geometry"]].merge(long[long["hex_id"].isin(keep)], on="hex_id")
    d["spring"] = pd.to_datetime(d["year"].astype(str) + "-04-01")
    path = out / "input.gpkg"
    path.unlink(missing_ok=True)
    d.to_file(path, layer="hex_springs", driver="GPKG")
    hexes.to_file(path, layer="hexagons", driver="GPKG")
    long.to_csv(out / "hex_springs.csv", index=False)
    counts = {
        "segments": len(segs),
        "segments_in_a_hexagon": len(j),
        "hexagons": len(hexes),
        "hexagons_any_spring": int(long["hex_id"].nunique()),
        "hexagons_all_19": len(keep),
        "missing_springs": {
            int(k): int(v) for k, v in (len(YEARS) - springs[springs < len(YEARS)]).value_counts().items()
        },
    }
    print("census input:", counts)
    return path, counts


def classify(n_cold: int, n_hot: int) -> str:
    if n_cold == 0 and n_hot == 0:
        return "never"
    kind, n = ("cold", n_cold) if n_cold >= n_hot else ("hot", n_hot)
    return f"{kind} spot in " + ("7-9 springs" if n >= 7 else "4-6" if n >= 4 else "1-3")


def trends(s: pd.DataFrame) -> pd.DataFrame:
    out = []
    for sid, g in s.groupby("segment_id"):
        if g["year"].nunique() < 6:
            continue
        tau, p = stats.kendalltau(g["year"], g["gap"])
        out.append({"segment_id": sid, "tau": tau, "p": p, "slope_per_year": stats.theilslopes(g["gap"], g["year"])[0]})
    t = pd.DataFrame(out)
    t["p_fdr"] = stats.false_discovery_control(t["p"].fillna(1))
    return t


def figure(res: gpd.GeoDataFrame, index: str, path: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    eco = gpd.read_file(ECOREGIONS).to_crs(res.crs)
    fig, ax = plt.subplots(figsize=(6.5, 6.2), dpi=200)
    eco.boundary.plot(ax=ax, color="#9a9a9a", linewidth=0.4)
    never = res[res["class"] == "never"]
    never.plot(ax=ax, color="#dedede", markersize=2, label=f"never a hot or cold spot ({len(never):,})")
    for name, color in CLASSES:
        g = res[res["class"] == name]
        if len(g):
            g.plot(
                ax=ax, color=color, markersize=6 if "7-9" in name or "4-6" in name else 3, label=f"{name} ({len(g):,})"
            )
    ax.set_axis_off()
    ax.set_title(
        f"Where the 0-50 m {index} gap clusters, springs 2018-2026 (Gi*, ArcGIS Pro)\n"
        "cold spot = the strip next to the pipe is less green than nearby land",
        fontsize=9,
        loc="left",
    )
    ax.legend(frameon=False, fontsize=6.5, loc="lower left", markerscale=1.6)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def main(a):
    a.out.mkdir(parents=True, exist_ok=True)
    src, s, pts = build_input(a.index, a.out)
    run = subprocess.run(
        [
            str(ARCPY_PYTHON),
            str(HERE / "arcgis_gi_by_spring.py"),
            str(src),
            "segment_springs",
            "gap",
            str(a.out),
            str(a.neighbors),
        ],
        capture_output=True,
        text=True,
        timeout=3600,
    )
    last = [l for l in run.stdout.strip().splitlines() if l.startswith("{")]
    if run.returncode or not last:
        raise SystemExit(f"ArcGIS step failed:\n{run.stdout[-3000:]}\n{run.stderr[-3000:]}")
    info = json.loads(last[-1])
    gi = pd.read_csv(a.out / "gi_by_spring.csv")
    per = gi.groupby("segment_id").agg(
        cold=("gi_bin", lambda b: int((b <= -2).sum())), hot=("gi_bin", lambda b: int((b >= 2).sum()))
    )
    per["class"] = [classify(c, h) for c, h in zip(per["cold"], per["hot"])]
    t = trends(s)
    seg = per.join(t.set_index("segment_id")).reset_index()
    seg.to_csv(a.out / "segments.csv", index=False)
    res = pts.merge(seg, on="segment_id")
    figure(res, a.index, a.out / f"figure_hot_spots_{a.index}.png")

    # the statewide trend uses the headline estimate (corridor.py's weighted median for each spring), not a mean
    c = pd.read_csv(a.corridor / "statewide.csv")
    c = c[
        (c["scope"] == "statewide")
        & (c["ring"] == "0-50 m")
        & (c["index"] == a.index)
        & (c["measure"] == "same land cover")
        & c["springs"].astype(str).str.fullmatch(r"\d{4}")
    ]
    yearly = c.set_index(c["springs"].astype(int))["weighted_median"].sort_index()
    tau, p = stats.kendalltau(yearly.index, yearly.values)
    slope = stats.theilslopes(yearly.values, yearly.index)[0]
    down = int(((seg["p_fdr"] < 0.05) & (seg["tau"] < 0)).sum())
    up = int(((seg["p_fdr"] < 0.05) & (seg["tau"] > 0)).sum())
    counts = seg["class"].value_counts()
    eco = res.assign(
        strong_cold=res["class"].isin(["cold spot in 7-9 springs", "cold spot in 4-6"]),
        strong_hot=res["class"].isin(["hot spot in 7-9 springs", "hot spot in 4-6"]),
    )
    by_eco = eco.groupby("ecoregion").agg(
        segments=("segment_id", "size"), cold=("strong_cold", "sum"), hot=("strong_hot", "sum")
    )
    by_eco = by_eco.sort_values("cold", ascending=False)
    lines = (
        [
            f"# Hot spots of the 0-50 m {a.index} gap, spring by spring, 2018-2026",
            "",
            f"{len(seg):,} sampled segments; Gi* in each of {len(info['years'])} springs with {info['neighbors']} "
            "nearest neighbors and the false discovery rate correction, in ArcGIS Pro. A segment counts as a cold "
            "(hot) spot in a spring at 95% or more.",
            "",
            "| Class | Segments |",
            "|---|---|",
        ]
        + [f"| {k} | {counts.get(k, 0):,} |" for k, _ in CLASSES]
        + [
            f"| never | {counts.get('never', 0):,} |",
            "",
            "| Ecoregion | Segments | Cold spot in 4+ springs | Hot spot in 4+ springs |",
            "|---|---|---|---|",
        ]
        + [
            f"| {e} | {r.segments:,} | {r.cold:,} ({r.cold / r.segments:.0%}) | {r.hot:,} |"
            for e, r in by_eco.iterrows()
        ]
        + [
            "",
            "**Trend, 2018-2026.** The statewide gap by spring (weighted median, as in the corridor results): "
            + ", ".join(f"{y} {v:+.4f}" for y, v in yearly.items())
            + f". Mann-Kendall tau {tau:+.2f} (p = {p:.2f}), Theil-Sen slope {slope:+.5f} a year.",
            f"Segments with a significant trend after the Benjamini-Hochberg correction: {down:,} toward less green next "
            f"to the pipe, {up:,} toward more, of {len(seg):,}.",
            "",
            "Emerging Hot Spot Analysis would be the usual tool, but its space-time cube needs at least 10 time "
            "steps and there are nine springs. First results, not findings.",
        ]
    )
    (a.out / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


PATTERN_GROUPS = [  # the tool's 16 patterns, in six map classes (hot = less green beside the pipe than usual that spring)
    (
        "hot in most springs (persistent, intensifying, consecutive)",
        "#a50f15",
        ("Persistent Hot Spot", "Intensifying Hot Spot", "Consecutive Hot Spot"),
    ),
    ("hot, new in 2026", "#ef6548", ("New Hot Spot",)),
    (
        "hot in some springs (sporadic, oscillating, diminishing, historical)",
        "#fcbba1",
        ("Sporadic Hot Spot", "Oscillating Hot Spot", "Diminishing Hot Spot", "Historical Hot Spot"),
    ),
    (
        "cold in most springs, or new",
        "#2171b5",
        ("Persistent Cold Spot", "Intensifying Cold Spot", "Consecutive Cold Spot", "New Cold Spot"),
    ),
    (
        "cold in some springs",
        "#c6dbef",
        ("Sporadic Cold Spot", "Oscillating Cold Spot", "Diminishing Cold Spot", "Historical Cold Spot"),
    ),
    ("no pattern", "#e3e3e3", ("No Pattern Detected",)),
]
CO_TYPES = [
    ("HH", "cluster of big gaps (much less green beside the pipe)", "#a50f15"),
    ("LL", "cluster of small or no gaps (or greener beside the pipe)", "#2171b5"),
    ("HL", "outlier: a much bigger gap than its neighbors", "#f16913"),
    ("LH", "outlier: a much smaller gap than its neighbors", "#6baed6"),
    ("", "not significant (FDR)", "#e3e3e3"),
]


def group_of(pattern: str) -> str:
    return next(name for name, _, members in PATTERN_GROUPS if pattern in members)


def census_maps(res: gpd.GeoDataFrame, per_year: pd.DataFrame, out: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    eco = gpd.read_file(ECOREGIONS).to_crs(res.crs)
    for col, classes, name, title in [
        (
            "group",
            [(n, c) for n, c, _ in PATTERN_GROUPS],
            "figure_emerging_hot_spots.png",
            "Emerging hot spots of % less green beside pipelines, springs 2008-2026 (census, 10 km hexagons)\n"
            "hot = land within 50 m less green than nearby land, by more than usual that spring; white = no measured "
            "pipe or a spring missing",
        ),
        (
            "co_label",
            [(lbl, c) for _, lbl, c in CO_TYPES],
            "figure_clusters_outliers.png",
            "Clusters and outliers of % less green beside pipelines, 2018-2026 (Local Moran's I, FDR)",
        ),
    ]:
        fig, ax = plt.subplots(figsize=(6.5, 6.4), dpi=200)
        for label, color in classes[::-1]:
            g = res[res[col] == label]
            if len(g):
                g.plot(ax=ax, color=color, linewidth=0, label=f"{label} ({len(g):,})")
        eco.boundary.plot(ax=ax, color="#7a7a7a", linewidth=0.4)
        ax.set_axis_off()
        ax.set_title(title, fontsize=8.5, loc="left")
        handles, labels = ax.get_legend_handles_labels()
        ax.legend(handles[::-1], labels[::-1], frameon=False, fontsize=6.2, loc="lower left")
        fig.tight_layout()
        fig.savefig(out / name, facecolor="white")
        plt.close(fig)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.5, 4.6), dpi=200, sharex=True)
    a1.plot(per_year.index, per_year["median_pct_less"], color="#a50f15", marker="o", markersize=3, linewidth=1.5)
    a1.set_ylabel("% less green,\nmedian hexagon", fontsize=7.5)
    a2.bar(per_year.index, per_year["change_points"], color="#525252", width=0.7)
    a2.set_ylabel("hexagons with a\nchange point", fontsize=7.5)
    for ax in (a1, a2):
        ax.axvline(2017.5, color="#2171b5", linewidth=1, linestyle="--")
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=7)
        ax.grid(axis="y", color="#e3e3e3", linewidth=0.6)
    a1.text(2017.6, a1.get_ylim()[1], " Landsat | Sentinel-2", fontsize=6.5, va="top", color="#2171b5")
    a2.set_xticks(per_year.index[::2])
    a1.set_title(
        "When the beside-pipe gap shifted: change points (mean shift) per spring, 5,264 hexagons",
        fontsize=8.5,
        loc="left",
    )
    fig.tight_layout()
    fig.savefig(out / "figure_change_points.png", facecolor="white")
    plt.close(fig)


ALONG_SPAN = 2  # neighbors: this many segments before and after on the same line (D50)


def along_line(out: Path) -> tuple[pd.DataFrame, list[str]]:
    """Gi* hot spots of the census along each pipeline (plan D50, point 7; MOOC: a neighborhood that matches the
    process, here clearing and upkeep along one line by one operator). Each measured segment's neighbors are the
    ALONG_SPAN segments before and after it on the same line part (segment ids line-ecoregion-part-piece), the value its
    2018-2026 % less green (rule 1; ecoregion_bootstrap.data), statewide mean and spread, false discovery rate. Segments
    with fewer than 2 neighbors are left out of the test (counted). Writes out/along_line.csv; returns it and summary lines."""
    import ecoregion_bootstrap as eb
    from gi_star import gi_pairs

    d = eb.data()[["segment_id", "T4PERMIT", "ecoregion", "piece_m", "gap", "comp"]].reset_index(drop=True)
    part, piece = d["segment_id"].str.rsplit("-", n=1).str[0], d["segment_id"].str.rsplit("-", n=1).str[1].astype(int)
    key = pd.DataFrame({"part": part, "piece": piece, "i": np.arange(len(d))})
    pairs = []
    for off in range(1, ALONG_SPAN + 1):
        m = key.merge(key.assign(piece=key["piece"] - off), on=["part", "piece"], suffixes=("", "_j"))
        pairs += [m[["i", "i_j"]].to_numpy(), m[["i_j", "i"]].to_numpy()]
    pr = np.vstack(pairs)
    n_nb = np.bincount(pr[:, 0], minlength=len(d))
    test = n_nb >= 2
    keep = test[pr[:, 0]] & test[pr[:, 1]]
    idx = np.flatnonzero(test)
    remap = np.full(len(d), -1)
    remap[idx] = np.arange(len(idx))
    value = -100 * d["gap"].to_numpy(float) / d["comp"].to_numpy(float).clip(min=0.05)
    z, bins, wsum = gi_pairs(value[idx], remap[pr[keep, 0]], remap[pr[keep, 1]])
    res = d[["segment_id", "ecoregion", "T4PERMIT", "piece_m"]].assign(
        pct_less=value, neighbors=n_nb, gi_z=np.nan, gi_bin=0
    )
    res.loc[idx, "gi_z"], res.loc[idx, "gi_bin"] = z, bins
    res.to_csv(out / "along_line.csv", index=False)
    hot, cold = res["gi_bin"] >= 2, res["gi_bin"] <= -2
    by = (
        res[test]
        .groupby("ecoregion")
        .agg(
            segments=("segment_id", "size"),
            hot=("gi_bin", lambda b: int((b >= 2).sum())),
            cold=("gi_bin", lambda b: int((b <= -2).sum())),
        )
    )
    by = by.assign(hot_share=by["hot"] / by["segments"]).sort_values("hot_share", ascending=False)
    lines = [
        f"**Hot stretches along the pipe** (an adaptation of Gi*: each segment's neighbors are the {ALONG_SPAN} "
        f"segments before and after it on the same line; false discovery rate; plan D50): {int(test.sum()):,} of "
        f"{len(d):,} segments have 2 or more "
        f"neighbors and are tested. Hot (95%+, much less green than usual along a stretch of one line): "
        f"{int(hot.sum()):,} segments ({res.loc[hot, 'piece_m'].sum() / 1000:,.0f} km); cold: {int(cold.sum()):,}.",
        "",
        "| Ecoregion | Segments tested | Hot (95%+) | Share hot | Cold (95%+) |",
        "|---|---|---|---|---|",
    ] + [f"| {r.Index} | {r.segments:,} | {r.hot:,} | {r.hot_share:.1%} | {r.cold:,} |" for r in by.itertuples()]
    return res, lines


def census(a):
    """--census: build the hexagon x spring table, run the ArcGIS Pro census mode, and summarize (plan, Oct 21)."""
    out = a.out if a.out != R / "hot_spots_by_spring" else CENSUS_OUT
    out.mkdir(parents=True, exist_ok=True)
    src, counts = census_input(out)
    run = subprocess.run(
        [str(ARCPY_PYTHON), str(HERE / "arcgis_gi_by_spring.py"), "census", str(src), str(out)],
        capture_output=True,
        text=True,
        timeout=3600,
    )
    last = [l for l in run.stdout.strip().splitlines() if l.startswith("{")]
    if run.returncode or not last:
        raise SystemExit(f"ArcGIS step failed:\n{run.stdout[-3000:]}\n{run.stderr[-3000:]}")
    info = json.loads(last[-1])
    hexes = gpd.read_file(src, layer="hexagons")
    runs = {n: pd.read_csv(out / f"emerging_{n}.csv").set_index("hex_id") for n in info["runs"]}
    cp = pd.read_csv(out / "change_points.csv").set_index("hex_id")
    co = pd.read_csv(out / "clusters_outliers.csv", keep_default_na=False).set_index("hex_id")
    long = pd.read_csv(out / "hex_springs.csv")
    flags = pd.read_csv(out / "change_points_bins.csv")

    res = hexes.join(runs["main"][["pattern", "trend_z", "trend_p", "perc_hot", "perc_cold"]], on="hex_id")
    res["group"] = res["pattern"].map(lambda p: group_of(p) if isinstance(p, str) else None)
    res = res.join(cp[["num_chpt"]], on="hex_id").join(
        co[["type", "p"]].rename(columns={"type": "co_type", "p": "co_p"}), on="hex_id"
    )
    res["co_label"] = res["co_type"].map({t: lbl for t, lbl, _ in CO_TYPES})
    centroids = gpd.GeoDataFrame(res[["hex_id"]], geometry=res.geometry.centroid, crs=res.crs)
    eco = gpd.read_file(ECOREGIONS)[["us_l3name", "geometry"]].to_crs(res.crs)
    res = res.merge(gpd.sjoin(centroids, eco, predicate="within")[["hex_id", "us_l3name"]], on="hex_id", how="left")
    res = res.rename(columns={"us_l3name": "ecoregion"})
    res.to_file(out / "space_time_census.gpkg", layer="hexagons", driver="GPKG")

    per_year = pd.DataFrame(
        {
            "median_pct_less": long[long["hex_id"].isin(runs["main"].index)].groupby("year")["pct_less"].median(),
            "change_points": flags.groupby("year")["is_change_point"].apply(lambda f: int((f > 0).sum())),
        }
    )
    per_year.round(3).to_csv(out / "per_spring.csv")
    census_maps(res, per_year, out)

    strong = ("Persistent Hot Spot", "Intensifying Hot Spot", "Consecutive Hot Spot")
    main = runs["main"]
    agree = {
        n: float(r.loc[main.index[main["pattern"].isin(strong)], "pattern"].str.contains("Hot").mean())
        for n, r in runs.items()
        if n != "main"
    }
    others = per_year.drop(index=2018)["change_points"]
    by_eco = (
        res[res["pattern"].notna()]
        .groupby("ecoregion")
        .agg(
            hexagons=("hex_id", "size"),
            hot_most=("pattern", lambda p: int(p.isin(strong).sum())),
            hot_any=("pattern", lambda p: int(p.str.contains("Hot").sum())),
            cold_any=("pattern", lambda p: int(p.str.contains("Cold").sum())),
            hh=("co_type", lambda t: int((t == "HH").sum())),
        )
    )
    by_eco = by_eco.sort_values("hot_most", ascending=False)
    # the cube for a 3D web scene: every hexagon-spring that is a hot or cold spot at 95%+ (the tool's bins per spring)
    bins = pd.read_csv(out / "emerging_main_bins.csv")
    bins = bins[bins["hs_bin"].abs() >= 2].merge(long[["hex_id", "year", "pct_less"]], on=["hex_id", "year"])
    hexes[["hex_id", "geometry"]].merge(bins, on="hex_id").assign(
        spot=lambda t: np.where(t["hs_bin"] > 0, "hot", "cold"),
        spring=lambda t: pd.to_datetime(t["year"].astype(str) + "-04-01"),
    ).to_file(out / "space_time_census.gpkg", layer="cube_bins", driver="GPKG")
    al, al_lines = along_line(out)
    sig = al[al["gi_bin"].abs() >= 2]
    segs = gpd.read_file(MAP_DATA, layer="pipeline_segments", columns=["segment_id", "operator", "system_name"])
    segs.merge(sig, on="segment_id").assign(stretch=lambda t: np.where(t["gi_bin"] > 0, "hot", "cold")).to_file(
        out / "space_time_census.gpkg", layer="stretches_along_line", driver="GPKG"
    )
    in_cube = res[res["pattern"].notna()]
    new = in_cube[in_cube["pattern"] == "New Hot Spot"]
    newc = {
        "n_new": len(new),
        "new": float((new["new_strips_2018_on"] > 0).mean()) if len(new) else 0.0,
        "n_all": len(in_cube),
        "all": float((in_cube["new_strips_2018_on"] > 0).mean()),
    }
    dropped = res[res["pattern"].isna()]["ecoregion"].value_counts()
    groups = res["group"].value_counts()
    co_counts = res["co_type"].replace("", "not significant").value_counts()
    co499 = (
        pd.read_csv(out / "clusters_outliers_499_permutations.csv", keep_default_na=False)["type"]
        .replace("", "not significant")
        .value_counts()
        if (out / "clusters_outliers_499_permutations.csv").exists()
        else None
    )
    lines = (
        [
            "# Space-time patterns in the census, 2008-2026 (exploratory; plan, Oct 21 rules)",
            "",
            "From the Esri Spatial Data Science MOOC (section 4: space-time pattern mining; Gi* after Getis and Ord 1992 and "
            "Ord and Getis 1995, Local Moran's I after Anselin 1995, as implemented in ArcGIS Pro). Census of every measured "
            "pipeline (the 296,191 segments with a clean comparison ring), in the map dataset's 10 km hexagons; each "
            "hexagon-spring is the median % less green of its segments (5 or more), each segment weighted by its corridor "
            "ground (length / measured lines within 50 m, as the D50 headline), one statewide baseline, Landsat 2008-2017 on "
            "the Sentinel-2 scale, every spring as measured (no rule 1). Hot = a group of hexagons where the land within 50 m "
            "is less green than nearby "
            "land by more than is usual statewide that spring (cold = by less, or greener). These are first results, not "
            "findings, and nothing here changes the 2.2%.",
            "",
            f"**Input.** {counts['segments_in_a_hexagon']:,} of {counts['segments']:,} segments fall in a hexagon. "
            f"{counts['hexagons_all_19']:,} of {counts['hexagons']:,} hexagons have a value in all 19 springs and go into "
            f"the cube; the rest miss {', '.join(f'{k} spring(s): {v}' for k, v in sorted(counts['missing_springs'].items()))} "
            "hexagons, mostly 2012 (Landsat 7's striped years between Landsat 5 and 8): left out, not filled.",
            "",
            f"**Emerging Hot Spot Analysis** (ArcGIS Pro; {info['neighbors']} nearest hexagons, neighborhood time step 1, "
            "global window = each spring, the tool's 90% level; the tool has no false discovery rate option):",
            "",
            "| Pattern | Hexagons |",
            "|---|---|",
        ]
        + [f"| {n} | {groups.get(n, 0):,} |" for n, _, _ in PATTERN_GROUPS]
        + [
            "",
            "By tool pattern (main run; checks: global window = entire cube; Landsat years only, 2008-2017):",
            "",
            "| Pattern | Main | Entire cube | Landsat 2008-2017 |",
            "|---|---|---|---|",
        ]
        + [
            f"| {p} | {info['runs']['main']['patterns'].get(p, 0):,} | {info['runs']['entire_cube']['patterns'].get(p, 0):,} | "
            f"{info['runs']['landsat_only']['patterns'].get(p, 0):,} |"
            for _, _, members in PATTERN_GROUPS
            for p in members
            if any(info["runs"][r]["patterns"].get(p, 0) for r in info["runs"])
        ]
        + [
            "",
            f"Agreement: of the main run's {int(main['pattern'].isin(strong).sum())} hexagons hot in most springs, "
            + "; ".join(f"{v:.0%} are some kind of hot spot in the {n.replace('_', ' ')} run" for n, v in agree.items())
            + ".",
            "",
            "| Ecoregion (hexagon centre) | Hexagons | Hot in most springs | Any hot pattern | Any cold pattern | "
            "Local Moran HH |",
            "|---|---|---|---|---|---|",
        ]
        + [
            f"| {e} | {r.hexagons:,} | {r.hot_most:,} | {r.hot_any:,} | {r.cold_any:,} | {r.hh:,} |"
            for e, r in by_eco.iterrows()
        ]
        + [
            "",
            "**Change Point Detection** (mean shift, auto-detect, default sensitivity), hexagons with a change point by "
            "spring: " + ", ".join(f"{y} {v}" for y, v in per_year["change_points"].items()) + ".",
            f"Sensor test (rule 2): 2018, the first Sentinel-2 spring, has {per_year.loc[2018, 'change_points']} change points; "
            f"the other springs (2009-2026) median {others.iloc[1:].median():.0f}, maximum {others.max()} ({others.idxmax()}). "
            + (
                "2018 does not stand out, so the switch from Landsat to Sentinel-2 does not show up as a change in the gap."
                if per_year.loc[2018, "change_points"] <= others.iloc[1:].quantile(0.75)
                else "2018 stands out: treat 2018 change points as the satellite switch, not the land."
            ),
            "Why 2019-2021 and 2015-2016 are the busiest springs is not tested here (weather is the first thing to check; "
            "weather_adjusted_trend covers only the statewide trend).",
            "",
            f"**New construction.** Rule 1 is off here, so a new pipeline can look like a new hot spot. Hexagons with a new "
            f"strip seen since 2018: {newc['new']:.0%} of the {newc['n_new']} new hot spots, {newc['all']:.0%} of all "
            f"{newc['n_all']:,} hexagons in the cube.",
            "",
            "**Left out of the cube** (a spring missing), by ecoregion of the hexagon centre: "
            + ", ".join(f"{e} {n}" for e, n in dropped.items())
            + ".",
            "",
            f"**Cluster and Outlier Analysis** (Local Moran's I) of the 2018-2026 % less green, all {len(hexes):,} hexagons, "
            f"{info['neighbors']} nearest, 9,999 permutations, false discovery rate: "
            + ", ".join(f"{t} {co_counts.get(t, 0):,}" for t in ["HH", "LL", "HL", "LH", "not significant"])
            + "."
            + (
                f" (With 499 permutations, as first written, none passed the false discovery rate: the smallest possible p is "
                f"0.002; {', '.join(f'{k} {v:,}' for k, v in co499.items())}.)"
                if co499 is not None
                else ""
            ),
            "HH = a block of hexagons that are much less green beside the pipe; HL = one hexagon much less green than its "
            "neighbors: places to look at in photos, not results.",
            "",
        ]
        + al_lines
        + [
            "",
            "Files: space_time_census.gpkg (hexagons with pattern, change points, cluster type, ecoregion; "
            "stretches_along_line: the significant segments), along_line.csv, emerging_*.csv "
            "(+ _bins per spring), change_points*.csv, clusters_outliers.csv, per_spring.csv, cube_*.nc (open in ArcGIS Pro: "
            "Visualize Space Time Cube in 3D), space_time.gdb, figure_*.png.",
        ]
    )
    (out / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--census", action="store_true", help="space-time patterns of the census in 10 km hexagons")
    ap.add_argument("--index", default="NDVI")
    ap.add_argument("--neighbors", type=int, default=8)
    ap.add_argument(
        "--corridor", type=Path, default=CORRIDOR, help="corridor results folder, for the statewide gap of each spring"
    )
    ap.add_argument("--out", type=Path, default=R / "hot_spots_by_spring")
    a = ap.parse_args()
    census(a) if a.census else main(a)
