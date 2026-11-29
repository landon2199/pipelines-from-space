"""Ecoregion comparisons on every pipeline, with intervals from a bootstrap that resamples whole pipelines.

Added Oct 12. every_pipeline_record.py measures every segment with a clean comparison ring, so each ecoregion's gap
is exact for the pipes that exist. Comparing ecoregions asks more: would the difference hold if a different set of
pipelines had been built? Pieces of one pipeline share an operator, a clearing width and its upkeep, so they are not
independent; the bootstrap draws whole pipelines (clusters) with replacement and recomputes everything, 4,000 times
(Field and Welsh 2007, JRSS B 69: 369-390; percentile intervals, Efron and Tibshirani 1993).
  - Cluster (main): the Railroad Commission's T-4 permit, one operator's permitted pipeline system (3,665 with a clean
    comparison ring). It crosses counties and ecoregions, as the pipe does.
  - Checks: the county line record (line_uid; the RRC files split pipes at county lines), and every km on its own
    (no clusters), which shows how much the clustering matters.
The statistic is the headline's (every_pipeline_record.py): each segment's median 0-50 m NDVI gap over its Sentinel-2
springs 2018-2026 after D37 rule 1, then the length-weighted median per ecoregion; the comparison land's NDVI the same
way; "% less" = gap / comparison NDVI. Pairs of ecoregions: the difference in % less, a two-sided bootstrap p-value,
Holm-adjusted over all 55 pairs.
Writes outputs/results/every_pipeline_record/ecoregion_bootstrap/: by_ecoregion.csv, pairs.csv, figure.png, SUMMARY.md.
Usage: python ecoregion_bootstrap.py [--draws N]   (ecoregion comparisons; default 4,000 draws)
       python ecoregion_bootstrap.py --corridor [--draws N]   (the D50 headline; default 2,000 draws, as published)
The defaults are the draw counts the saved results were made with: the headline's 1.76% [1.61, 1.94] comes from 2,000
draws per resampling (checked Nov 28, 2026); with 4,000 the estimate is the same and the interval [1.60, 1.95].
"""

import argparse
import sys
import warnings
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import pyogrio

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import every_pipeline_record as epr  # noqa: E402
from common.config import P, S  # noqa: E402
from common.stats import wmedian  # noqa: E402

OUT = epr.OUT / "ecoregion_bootstrap"
CLUSTERS = {"T-4 permit (pipeline system)": "T4PERMIT", "County line record": "line_uid", "Every km on its own": None}
MAIN = "T-4 permit (pipeline system)"


def data() -> pd.DataFrame:
    """One row per segment with a Sentinel-2 gap: pooled gap and comparison NDVI (rule 1), length, ecoregion, clusters."""
    d = epr.load()
    st = pd.read_csv(epr.OUT / "strips.csv", usecols=["segment_id", "appeared"]).set_index("segment_id")["appeared"]
    appeared = d["segment_id"].map(st).to_numpy(float)
    years = np.array(epr.S2_YEARS)
    gap = np.column_stack([d[f"S{y}"].to_numpy(float) for y in years])
    comp = np.column_stack([d[f"S{y}_comp"].to_numpy(float) for y in years])
    before = np.isfinite(appeared)[:, None] & (years[None, :] < appeared[:, None])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        d["gap"] = np.nanmedian(np.where(before, np.nan, gap), 1)
        d["comp"] = np.nanmedian(np.where(before, np.nan, comp), 1)
    permits = pd.concat(
        [
            pyogrio.read_dataframe(
                f, layer="segments", read_geometry=False, columns=["segment_id", "T4PERMIT"], where="has_comparison = 1"
            )
            for f in sorted(S.glob("[0-9][0-9]_*.gpkg"))
        ]
    )
    d = d.merge(permits, on="segment_id", how="left")
    return d.dropna(subset=["gap", "comp"])[
        ["segment_id", "line_uid", "T4PERMIT", "ecoregion", "piece_m", "gap", "comp"]
    ]


class Medians:
    """Length-weighted medians of one value per group, recomputed fast for many sets of weights (values sorted once).
    Same rule as common.stats.wmedian."""

    def __init__(self, v, groups):
        self.parts = []
        for g, idx in groups.items():
            o = idx[np.argsort(v[idx], kind="stable")]
            self.parts.append((g, o, v[o]))

    def __call__(self, w):
        out = {}
        for g, o, sv in self.parts:
            c = np.cumsum(w[o])
            out[g] = sv[min(np.searchsorted(c, c[-1] / 2), len(sv) - 1)]
        return out


def main(a):
    OUT.mkdir(parents=True, exist_ok=True)
    d = data()
    w = d["piece_m"].to_numpy(float)
    groups = {e: np.flatnonzero(d["ecoregion"].to_numpy() == e) for e in sorted(d["ecoregion"].unique())}
    groups["Texas"] = np.arange(len(d))
    mg, mc = Medians(d["gap"].to_numpy(float), groups), Medians(d["comp"].to_numpy(float), groups)
    est_gap, est_comp = mg(w), mc(w)
    assert abs(est_gap["Texas"] - wmedian(d["gap"].to_numpy(float), w)) < 1e-12
    names = list(groups)
    est = pd.DataFrame({"gap": est_gap, "comp": est_comp}).loc[names]
    est["pct_less"] = -est["gap"] / est["comp"] * 100

    rows, pair_rows = [], []
    for label, col in CLUSTERS.items():
        rng = np.random.default_rng(392)
        codes, uniq = pd.factorize(d[col].fillna("(none)")) if col else (np.arange(len(d)), np.arange(len(d)))
        n = len(uniq)
        draws = np.empty((a.draws, len(names), 2))
        for b in range(a.draws):
            mult = np.bincount(rng.integers(0, n, n), minlength=n)[codes]
            ww = w * mult
            g, c = mg(ww), mc(ww)
            draws[b] = [[g[k], c[k]] for k in names]
        pct = -draws[:, :, 0] / draws[:, :, 1] * 100
        for j, k in enumerate(names):
            lo, hi = np.percentile(draws[:, j, 0], [2.5, 97.5])
            plo, phi = np.percentile(pct[:, j], [2.5, 97.5])
            rows.append(
                {
                    "clusters": label,
                    "n_clusters": n,
                    "ecoregion": k,
                    "segments": len(groups[k]),
                    "km": w[groups[k]].sum() / 1000,
                    "gap": est.loc[k, "gap"],
                    "gap_lo95": lo,
                    "gap_hi95": hi,
                    "comparison_ndvi": est.loc[k, "comp"],
                    "pct_less": est.loc[k, "pct_less"],
                    "pct_lo95": plo,
                    "pct_hi95": phi,
                }
            )
        regions = [k for k in names if k != "Texas"]
        for x, y in combinations(regions, 2):
            i, j = names.index(x), names.index(y)
            diff = pct[:, i] - pct[:, j]
            p = min(1.0, 2 * min((1 + (diff <= 0).sum()) / (a.draws + 1), (1 + (diff >= 0).sum()) / (a.draws + 1)))
            lo, hi = np.percentile(diff, [2.5, 97.5])
            pair_rows.append(
                {
                    "clusters": label,
                    "a": x,
                    "b": y,
                    "pct_less_a": est.loc[x, "pct_less"],
                    "pct_less_b": est.loc[y, "pct_less"],
                    "difference": est.loc[x, "pct_less"] - est.loc[y, "pct_less"],
                    "lo95": lo,
                    "hi95": hi,
                    "p": p,
                }
            )
        print(f"  {label}: {n:,} clusters, {a.draws:,} draws", flush=True)
    by = pd.DataFrame(rows)
    pairs = pd.DataFrame(pair_rows)
    pairs["p_holm"] = pairs.groupby("clusters")["p"].transform(holm)
    pairs["differ"] = pairs["p_holm"] < 0.05
    by.to_csv(OUT / "by_ecoregion.csv", index=False)
    pairs.to_csv(OUT / "pairs.csv", index=False)
    figure(by)
    summary(by, pairs, a.draws)


def holm(p: pd.Series) -> pd.Series:
    """Holm's step-down adjustment (Holm 1979): the k-th smallest p times (m - k + 1), kept increasing, capped at 1."""
    order = np.argsort(p.to_numpy())
    m = len(p)
    adj = np.maximum.accumulate((m - np.arange(m)) * p.to_numpy()[order])
    out = np.empty(m)
    out[order] = np.minimum(adj, 1)
    return pd.Series(out, index=p.index)


def figure(by: pd.DataFrame):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    m = by[by["clusters"] == MAIN].set_index("ecoregion")
    order = m.drop("Texas").sort_values("pct_less").index.tolist() + ["Texas"]
    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=200)
    style = {
        MAIN: ("#500000", 0.0, 2.2),
        "County line record": ("#8c8c8c", 0.22, 1.2),
        "Every km on its own": ("#c4c4c4", -0.22, 1.2),
    }
    for label, (c, dy, lw) in style.items():
        t = by[by["clusters"] == label].set_index("ecoregion").loc[order]
        y = np.arange(len(order)) + dy
        ax.hlines(
            y,
            t["pct_lo95"],
            t["pct_hi95"],
            color=c,
            lw=lw,
            label=f"95% interval, resampling: {label if label.startswith('T-4') else label[0].lower() + label[1:]}",
        )
    ax.scatter(
        m.loc[order, "pct_less"],
        np.arange(len(order)),
        color="#500000",
        s=26,
        zorder=3,
        edgecolor="white",
        lw=0.7,
        label="Every pipeline (measured)",
    )
    ax.set_yticks(np.arange(len(order)))
    ax.set_yticklabels([f"{k} ({m.loc[k, 'km']:,.0f} km)" for k in order], fontsize=7.5)
    ax.axhline(len(order) - 1.5, color="#dddddd", lw=0.8)
    ax.set_xlabel("Plant cover within 50 m of the pipe: % less than nearby land (Sentinel-2, 2018-2026)", fontsize=8)
    ax.tick_params(axis="x", labelsize=7.5)
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_title(
        "Every pipeline with clean comparison land, by ecoregion; intervals from resampling whole pipelines",
        fontsize=8.5,
        loc="left",
    )
    fig.savefig(OUT / "figure.png", facecolor="white", bbox_inches="tight")
    plt.close(fig)


def summary(by, pairs, draws):
    m = by[by["clusters"] == MAIN].set_index("ecoregion")
    width = by.assign(w=by["pct_hi95"] - by["pct_lo95"]).pivot(index="ecoregion", columns="clusters", values="w")
    n = by.groupby("clusters")["n_clusters"].first()
    order = m.drop("Texas").sort_values("pct_less", ascending=False).index
    pm = pairs[pairs["clusters"] == MAIN]
    L = [
        f"# Ecoregions on every pipeline, with pipeline-resampled intervals ({pd.Timestamp.today():%Y-%m-%d})",
        "",
        f"Every segment with a clean comparison ring and a Sentinel-2 gap; D37 rule 1 applied. {draws:,} bootstrap draws of "
        f"whole pipelines: T-4 permits ({n[MAIN]:,}; main), county line records ({n['County line record']:,}) and, for "
        "contrast, single km. First results, not findings.",
        "",
        "| Ecoregion | km | Gap (NDVI) [95%] | % less [95%] | Interval width: by permit / by county line / single km |",
        "|---|---|---|---|---|",
    ]
    for k in list(order) + ["Texas"]:
        r = m.loc[k]
        L.append(
            f"| {k} | {r['km']:,.0f} | {r['gap']:+.4f} [{r['gap_lo95']:+.4f}, {r['gap_hi95']:+.4f}] | "
            f"{r['pct_less']:.1f}% [{r['pct_lo95']:.1f}, {r['pct_hi95']:.1f}] | "
            f"{width.loc[k, MAIN]:.2f} / {width.loc[k, 'County line record']:.2f} / {width.loc[k, 'Every km on its own']:.2f} |"
        )
    every_below = (m["gap_hi95"] < 0).all()
    L += [
        "",
        f"Every ecoregion's interval is below zero: {'yes' if every_below else 'no'}. "
        f"Treating every km as independent makes the intervals {np.median(width[MAIN] / width['Every km on its own']):.1f} times "
        "too narrow (median over ecoregions), which is why the bootstrap resamples whole pipelines.",
        "",
        f"## Pairs of ecoregions (by permit; Holm-adjusted over {len(pm)} pairs)",
        "",
        f"{int(pm['differ'].sum())} of {len(pm)} pairs differ (adjusted p < 0.05). Pairs that do not:",
        "",
    ]
    same = pm[~pm["differ"]].sort_values("p_holm")
    L += [
        f"- {r.a} ({r.pct_less_a:.1f}%) and {r.b} ({r.pct_less_b:.1f}%): difference {r.difference:+.1f} points "
        f"[{r.lo95:+.1f}, {r.hi95:+.1f}], adjusted p {r.p_holm:.2f}"
        for r in same.itertuples()
    ]
    L += ["", "Files: by_ecoregion.csv (all three clusterings), pairs.csv (every pair, all three), figure.png."]
    (OUT / "SUMMARY.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


# ---- D50 (Oct 22): the headline per km of corridor ground, with an
# interval that allows for neighboring pipelines (Tobler's first law), beside the per-pipe numbers above -------------
LINES = P / "data" / "statewide" / "pipelines_texas_rrc_20261006.gpkg"
D50 = epr.OUT / "headline_D50"
SHARE_M, TWIN_M = 50.0, 2.0  # another line this close shares the corridor / is the same pipe drawn twice
BLOCKS_KM = (25, 50, 100)
BANDS_KM = [(0, 0.5), (0.5, 1), (1, 2), (2, 5), (5, 10), (10, 25), (25, 50)]
ESTIMANDS = {"per km of corridor ground": "ground", "per km of mapped pipe": "pipe"}
HEADLINE = "per km of corridor ground"


def measured_segments(ids, columns: list[str]):
    """The measured segments' lines (EPSG:6579) from the statewide zone files, for the segment_ids in ids: every
    GeoPackage in S with a segments layer, has_comparison = 1, one row per segment_id, in file order. The map data's
    pipeline_segments layer (publish/map_data.py) is these rows, so sharing() no longer needs the map data first."""
    cols = [c for c in columns if c != "segment_id"] + ["segment_id"]
    parts = []
    for f in sorted(S.glob("*.gpkg")):
        if "segments" not in {n for n, _ in pyogrio.list_layers(f)}:  # spill and sample files sit here too
            continue
        g = pyogrio.read_dataframe(f, layer="segments", columns=cols, where="has_comparison = 1")
        parts.append(g[g["segment_id"].isin(ids)])
    return pd.concat(parts, ignore_index=True).drop_duplicates("segment_id").reset_index(drop=True)


def sharing() -> pd.DataFrame:
    """Per measured segment (plan D50, point 2), from the measured segments' lines and the Railroad Commission's lines:
      n_lines   1 + other RRC lines (any, measured or not) with a centerline within 50 m of the segment's midpoint;
      n_census  measured lines (distinct line_uid) with a segment within 50 m of the midpoint, the segment's own included:
                the weight 1 / n_census counts each piece of corridor ground about once;
      twin      another measured line within 2 m at the midpoint and at both ends, with a lower line_uid: the same
                pipe drawn twice, left out of the per-pipe numbers (the lower line_uid is kept).
    Cached as D50/sharing.csv."""
    path = D50 / "sharing.csv"
    if path.exists():
        return pd.read_csv(path)
    import geopandas as gpd
    import shapely

    D50.mkdir(parents=True, exist_ok=True)
    segs = measured_segments(set(epr.load()["segment_id"]), ["segment_id", "line_uid"]).rename(
        columns={"line_uid": "line_id"}
    )
    segs = gpd.GeoDataFrame(segs, geometry="geometry", crs=6579)
    g = segs.geometry.values
    pts = {
        k: shapely.line_interpolate_point(g, f, normalized=True)
        for k, f in (("mid", 0.5), ("start", 0.0), ("end", 1.0))
    }
    lines = pyogrio.read_dataframe(LINES, layer="pipelines", columns=["source_file"])  # as zones/build_zones.load_lines
    county = lines["source_file"].str.extract(r"pipeline(\w+)\.zip", expand=False)
    lines["line_uid"] = county + "-" + lines.groupby("source_file").cumcount().astype(str).str.zfill(6)
    lines = lines.to_crs(segs.crs)
    uid = lines["line_uid"].to_numpy()
    tree = shapely.STRtree(lines.geometry.values)
    i, j = tree.query(pts["mid"], predicate="dwithin", distance=SHARE_M)
    n_lines = np.bincount(i, minlength=len(segs))
    own = segs["line_id"].to_numpy()
    i2, j2 = shapely.STRtree(g).query(pts["mid"], predicate="dwithin", distance=SHARE_M)
    n_census = (
        pd.DataFrame({"i": i2, "line": own[j2]})
        .drop_duplicates()
        .groupby("i")
        .size()
        .reindex(range(len(segs)), fill_value=1)
    )
    near = {}
    for k, p in pts.items():
        a, b = tree.query(p, predicate="dwithin", distance=TWIN_M)
        near[k] = pd.DataFrame({"i": a, "line": uid[b]})
    both = near["mid"].merge(near["start"]).merge(near["end"])
    census_lines = set(own)
    both = both[(both["line"] != own[both["i"]]) & both["line"].isin(census_lines) & (both["line"] < own[both["i"]])]
    out = pd.DataFrame(
        {
            "segment_id": segs["segment_id"],
            "x": shapely.get_x(pts["mid"]),
            "y": shapely.get_y(pts["mid"]),
            "n_lines": np.maximum(n_lines, 1),
            "n_census": n_census.to_numpy(),
            "twin": np.isin(np.arange(len(segs)), both["i"].unique()),
        }
    )
    out.to_csv(path, index=False)
    return out


def correlogram(d: pd.DataFrame, xy: np.ndarray, permit: np.ndarray, rng) -> pd.DataFrame:
    """How alike two segments' gaps are by distance (MOOC: Tobler's first law; choose the resampling unit from it):
    each gap as its percentile within its ecoregion (so regional levels, which the ecoregions already show, don't
    count), then the correlation over pairs of segments in DIFFERENT permits in each distance band. Pairs within 2 km
    come from every segment; longer ones from 20,000 segments drawn at random."""
    from scipy.spatial import cKDTree

    r = d.groupby("ecoregion")["gap"].rank(pct=True).to_numpy()
    eco = d["ecoregion"].to_numpy()
    near = cKDTree(xy).query_pairs(2000, output_type="ndarray")
    sub = rng.choice(len(d), min(20_000, len(d)), replace=False)
    far = sub[cKDTree(xy[sub]).query_pairs(50_000, output_type="ndarray")]
    rows = []
    for lo, hi in BANDS_KM:
        pr = near if hi <= 2 else far
        dist = np.hypot(*(xy[pr[:, 0]] - xy[pr[:, 1]]).T) / 1000
        k = pr[(dist >= lo) & (dist < hi) & (permit[pr[:, 0]] != permit[pr[:, 1]]) & (eco[pr[:, 0]] == eco[pr[:, 1]])]
        a, b = r[k[:, 0]], r[k[:, 1]]
        rows.append(
            {
                "from_km": lo,
                "to_km": hi,
                "pairs": len(k),
                "correlation": np.corrcoef(np.r_[a, b], np.r_[b, a])[0, 1] if len(k) > 30 else np.nan,
            }
        )
    return pd.DataFrame(rows)


def block_size(cg: pd.DataFrame) -> tuple[float, int]:
    """The rule written before D50 ran: the far edge (km) of the first correlogram band where different-permit
    correlation is under 0.1, and the smallest of BLOCKS_KM at least twice that."""
    below = cg[cg["correlation"] < 0.1]
    reach = float(below["to_km"].iloc[0]) if len(below) else float(BANDS_KM[-1][1])
    return reach, next((b for b in BLOCKS_KM if b >= 2 * reach), BLOCKS_KM[-1])


def spatial_blocks(xy: np.ndarray, block_km: int) -> np.ndarray:
    """Each point's square spatial block (block_km on a side, EPSG:6579 meters) as an integer."""
    return pd.factorize(
        pd.Series(np.floor(xy[:, 0] / (block_km * 1000)).astype(int)).astype(str)
        + "_"
        + pd.Series(np.floor(xy[:, 1] / (block_km * 1000)).astype(int)).astype(str)
    )[0]


def corridor(a):
    """D50: the headline per km of corridor ground and per km of mapped pipe, by ecoregion, lone pipes and shared
    corridors, each with two intervals: whole T-4 permits, and square spatial blocks sized from the correlogram (the
    smallest of BLOCKS_KM at least twice the far edge of the first band where different-permit correlation is under
    0.1). The headline interval is the wider of the two. Writes D50/: sharing.csv, correlogram.csv, headline.csv,
    figure.png, SUMMARY.md."""
    D50.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(392)
    d = data().merge(sharing(), on="segment_id", how="left")
    if d["x"].isna().any():
        raise SystemExit(
            f"{int(d['x'].isna().sum())} segments are not in headline_D50/sharing.csv: delete it and rerun this step"
        )
    xy = d[["x", "y"]].to_numpy(float)
    permit = pd.factorize(d["T4PERMIT"].fillna("(none)").where(d["T4PERMIT"].astype(str).str.strip() != "", "(none)"))[
        0
    ]
    cg = correlogram(d, xy, permit, rng)
    cg.to_csv(D50 / "correlogram.csv", index=False)
    reach, block_km = block_size(cg)
    blocks = spatial_blocks(xy, block_km)
    length = d["piece_m"].to_numpy(float)
    weights = {
        "ground": length / d["n_census"].to_numpy(float),
        "pipe": np.where(d["twin"].to_numpy(bool), 0.0, length),
    }
    shared = d["n_lines"].to_numpy() >= 2
    groups = {e: np.flatnonzero(d["ecoregion"].to_numpy() == e) for e in sorted(d["ecoregion"].unique())}
    groups.update(
        {
            "Texas": np.arange(len(d)),
            "Texas, lone pipes": np.flatnonzero(~shared),
            "Texas, shared corridors": np.flatnonzero(shared),
        }
    )
    names = list(groups)
    mg, mc = Medians(d["gap"].to_numpy(float), groups), Medians(d["comp"].to_numpy(float), groups)
    clusterings = {"T-4 permit (pipeline system)": permit, f"spatial block ({block_km} km)": blocks}
    rows = []
    for est, key in ESTIMANDS.items():
        w = weights[key]
        g0, c0 = mg(w), mc(w)
        for label, codes in clusterings.items():
            n = codes.max() + 1
            draws = np.empty((a.draws, len(names), 2))
            for b in range(a.draws):
                ww = w * np.bincount(rng.integers(0, n, n), minlength=n)[codes]
                g, c = mg(ww), mc(ww)
                draws[b] = [[g[k], c[k]] for k in names]
            pct = -draws[:, :, 0] / draws[:, :, 1] * 100
            for j, k in enumerate(names):
                idx = groups[k]
                rows.append(
                    {
                        "estimand": est,
                        "clusters": label,
                        "n_clusters": int(n),
                        "group": k,
                        "segments": len(idx),
                        "km": length[idx].sum() / 1000,
                        "ground_km": weights["ground"][idx].sum() / 1000,
                        "gap": g0[k],
                        "comparison_ndvi": c0[k],
                        "pct_less": -g0[k] / c0[k] * 100,
                        "gap_lo95": np.percentile(draws[:, j, 0], 2.5),
                        "gap_hi95": np.percentile(draws[:, j, 0], 97.5),
                        "pct_lo95": np.percentile(pct[:, j], 2.5),
                        "pct_hi95": np.percentile(pct[:, j], 97.5),
                    }
                )
            print(f"  {est}, {label}: {n:,} clusters, {a.draws:,} draws", flush=True)
    t = pd.DataFrame(rows)
    t["width"] = t["pct_hi95"] - t["pct_lo95"]
    wide = t.loc[t.groupby(["estimand", "group"])["width"].idxmax(), ["estimand", "group", "clusters"]]
    t = t.merge(wide.rename(columns={"clusters": "headline_interval_from"}), on=["estimand", "group"])
    t.to_csv(D50 / "headline.csv", index=False)
    corridor_summary(d, t, cg, block_km, reach, a.draws)


def corridor_summary(d, t, cg, block_km, reach, draws):
    h = t[t["clusters"] == t["headline_interval_from"]].set_index(["estimand", "group"])
    shared = d["n_lines"] >= 2
    L = [
        f"# The headline per km of corridor ground, with spatial-block intervals (plan D50; {pd.Timestamp.today():%Y-%m-%d})",
        "",
        f"{len(d):,} measured segments (Sentinel-2 2018-2026, rule 1). {shared.mean():.0%} share their corridor with another "
        f"Railroad Commission line within 50 m of their midpoint; {int(d['twin'].sum()):,} run within 2 m of another "
        "measured line at both ends and the middle (the same pipe drawn twice, or pipes in one trench that the map "
        "cannot separate) and are left out of the per-pipe numbers. Per km of corridor "
        "ground, each segment counts 1 / (measured lines within 50 m), so shared ground counts about once. "
        "The % is the median gap as a share of the median greenness of the nearby land.",
        "",
        "**Correlogram** (gap percentile within ecoregion; pairs of segments in different permits): "
        + ", ".join(f"{r.from_km:g}-{r.to_km:g} km {r.correlation:+.2f} ({r.pairs:,} pairs)" for r in cg.itertuples())
        + f". It first falls below 0.1 by {reach:g} km, so the spatial blocks are {block_km} km (at least twice that). "
        f"{draws:,} draws per interval; the headline interval is the wider of the permit and block intervals.",
        "",
        "| Group | Per km of corridor ground [95%] | Per km of mapped pipe [95%] | Intervals: permit / block (corridor ground) |",
        "|---|---|---|---|",
    ]
    state = ["Texas", "Texas, lone pipes", "Texas, shared corridors"]
    for grp in state + sorted(
        [g for g in h.index.get_level_values(1).unique() if g not in state],
        key=lambda g: -h.loc[(HEADLINE, g), "pct_less"],
    ):
        a, b = h.loc[(HEADLINE, grp)], h.loc[("per km of mapped pipe", grp)]
        both = t[(t["estimand"] == HEADLINE) & (t["group"] == grp)].set_index("clusters")
        iv = " / ".join(f"[{r.pct_lo95:.2f}, {r.pct_hi95:.2f}]" for r in both.itertuples())
        L.append(
            f"| {grp} | {a['pct_less']:.2f}% [{a['pct_lo95']:.2f}, {a['pct_hi95']:.2f}] | "
            f"{b['pct_less']:.2f}% [{b['pct_lo95']:.2f}, {b['pct_hi95']:.2f}] | {iv} |"
        )
    L += [
        "",
        "First results, not findings. Files: sharing.csv (per segment), correlogram.csv, headline.csv (both "
        "estimands x both clusterings x every group).",
    ]
    (D50 / "SUMMARY.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--draws", type=int, default=None, help="bootstrap draws (default 4000; 2000 with --corridor)")
    ap.add_argument("--corridor", action="store_true", help="D50: per km of corridor ground, spatial-block intervals")
    a = ap.parse_args()
    if a.draws is None:  # the counts the saved results used (the published headline: 2,000)
        a.draws = 2000 if a.corridor else 4000
    corridor(a) if a.corridor else main(a)
