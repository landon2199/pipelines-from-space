"""Emerging Hot Spot Analysis of the census, segment by spring, 2008-2026 (StoryMap competition build, Nov 18, 2026).

Question: where along Texas pipelines is the gap (land within 50 m less green than matched land 500-1,000 m away)
bigger than usual, and is that new, steady or growing?

Method (Esri's Emerging Hot Spot Analysis, MOOC Section 4, written in NumPy/SciPy so the neighbors can follow the pipe
and false discoveries can be controlled; ArcGIS Pro's tool has no FDR option and no along-line neighbors):
- Defined-locations cube: every measured 1 km segment (pipeline_segments, Project database, read-only) x 19 springs,
  value pct_less_YYYY (positive = less green beside the pipe; Landsat 2008-2017 on the Sentinel-2 scale).
- Space neighbors: the 2 segments before and after on the same line part (plan D50). Segments with fewer than 2 such
  neighbors are left out (counted). Time neighbors: neighborhood time step 1 (this spring and the one before).
- Global window = the neighborhood time step (the two springs in the window), so each spring is compared with its own
  statewide level: a sensor or weather shift that moves every segment together does not make hot spots.
- Gi* with binary weights; a bin whose own value is missing still gets a z from its neighbors if 3+ bins in its
  space-time neighborhood have values (MOOC: fill from neighbors, never with 0). Locations need a z in all 19 springs.
- False discovery rate (Benjamini-Hochberg) over every bin of the cube, at 90/95/99%.
- Mann-Kendall trend on each location's z series; Esri's 16 pattern rules (definitions in SUMMARY.md), 90% level.
- Segments whose cleared strip first appeared 2011-2024 (strip_appeared, rule 1: new construction) are left out,
  because a new pipeline would show as a "new" hot spot for a reason we already know.
Checks for a false change at the 2018 Landsat-to-Sentinel-2 switch: (1) share of bins hot/cold per spring;
(2) share of locations whose status flips at each spring boundary; (3) each location's best single break year in its z.

Run: <geog392-geoai env>/python "<this file>"   (about 1-2 GB RAM, a minute or two)
"""

import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse, stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config  # noqa: E402

DB = config.P / "Project database" / "Group10_pipeline_project.gpkg"
OUT = config.R / "emerging_hot_spots_2026-11-18"
YEARS = list(range(2008, 2027))
SPAN = 2  # along-line neighbors before and after
MIN_BINS = 3  # valid bins needed in a space-time neighborhood for a z
LEVELS = ((1, 0.10), (2, 0.05), (3, 0.01))
SIG = 1  # classification uses 90% (Esri's level), FDR-corrected


def bh_cut(p, alpha):
    s = np.sort(p)
    ok = s <= alpha * np.arange(1, len(s) + 1) / len(s)
    return s[ok].max() if ok.any() else 0.0


def load():
    con = sqlite3.connect(f"file:{DB.as_posix()}?mode=ro", uri=True)
    cols = ",".join(f"pct_less_{y}" for y in YEARS)
    d = pd.read_sql(
        f"select fid, segment_id, ecoregion, length_m, strip_appeared, pct_less, {cols} from pipeline_segments", con
    )
    con.close()
    return d


def neighbors(seg_ids):
    """Directed along-line pairs (i, j) within SPAN pieces on the same line part; ids are line-ecoregion-part-piece."""
    s = pd.Series(seg_ids)
    part, piece = s.str.rsplit("-", n=1).str[0], s.str.rsplit("-", n=1).str[1].astype(int)
    key = pd.DataFrame({"part": part, "piece": piece, "i": np.arange(len(s))})
    pairs = []
    for off in range(1, SPAN + 1):
        m = key.merge(key.assign(piece=key["piece"] - off), on=["part", "piece"], suffixes=("", "_j"))
        pairs += [m[["i", "i_j"]].to_numpy(), m[["i_j", "i"]].to_numpy()]
    return np.vstack(pairs)


def mann_kendall(z):
    """Mann-Kendall S, z and two-sided p per row (no ties expected in continuous z)."""
    n = z.shape[1]
    s = np.zeros(z.shape[0])
    for a in range(n - 1):
        s += np.sign(z[:, a + 1 :] - z[:, [a]]).sum(axis=1)
    var = n * (n - 1) * (2 * n + 5) / 18
    zz = np.where(s > 0, (s - 1) / np.sqrt(var), np.where(s < 0, (s + 1) / np.sqrt(var), 0.0))
    return s, zz, 2 * stats.norm.sf(np.abs(zz))


def classify(b, mk_z, mk_p):
    """Esri's Emerging Hot Spot rules on one location's bins (b: -3..3 per spring, oldest first)."""
    n = len(b)
    out = []
    for side, name in ((1, "Hot"), (-1, "Cold")):
        sig = (b * side) >= SIG
        opp = (b * -side) >= SIG
        k = sig.sum()
        final = sig[-1]
        frac = k / n
        if final:
            if k == 1:
                return f"New {name} Spot"
            if frac >= 0.9:
                if mk_p < 0.10 and np.sign(mk_z) == side:
                    return f"Intensifying {name} Spot"
                if mk_p < 0.10 and np.sign(mk_z) == -side:
                    return f"Diminishing {name} Spot"
                return f"Persistent {name} Spot"
            if opp.any():
                return f"Oscillating {name} Spot"
            run = 0
            for v in sig[::-1]:
                if not v:
                    break
                run += 1
            if run >= 2 and k == run:
                return f"Consecutive {name} Spot"
            return f"Sporadic {name} Spot"
        if frac >= 0.9:
            return f"Historical {name} Spot"
        out.append(k)
    return "No Pattern Detected"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = load()
    X_all = d[[f"pct_less_{y}" for y in YEARS]].to_numpy(float)
    left = {"segments in the census": len(d)}
    has_any = ~np.isnan(X_all).all(axis=1)
    new_strip = d["strip_appeared"].notna().to_numpy()
    left["no spring measured"] = int((~has_any).sum())
    left["new construction (strip appeared 2011-2024)"] = int((has_any & new_strip).sum())
    base = has_any & ~new_strip
    idx0 = np.flatnonzero(base)
    pr = neighbors(d["segment_id"].to_numpy()[idx0])
    n_nb = np.bincount(pr[:, 0], minlength=len(idx0))
    keep = n_nb >= 2
    left["fewer than 2 along-line neighbors"] = int((~keep).sum())
    remap = np.full(len(idx0), -1)
    remap[np.flatnonzero(keep)] = np.arange(keep.sum())
    ok = keep[pr[:, 0]] & keep[pr[:, 1]]
    i, j = remap[pr[ok, 0]], remap[pr[ok, 1]]
    loc = idx0[keep]
    L = len(loc)
    X = X_all[loc]
    V = ~np.isnan(X)
    X0 = np.where(V, X, 0.0)
    A = sparse.csr_matrix((np.ones(len(i)), (i, j)), shape=(L, L)) + sparse.identity(L, format="csr")
    nbr_count = np.asarray(A.sum(axis=1)).ravel() - 1

    T = len(YEARS)
    Z = np.full((L, T), np.nan)
    own_missing = 0
    for t in range(T):
        win = [t - 1, t] if t > 0 else [t]
        lsum = sum(A @ X0[:, w] for w in win)
        W = sum(A @ V[:, w].astype(float) for w in win)
        vals = np.concatenate([X[V[:, w], w] for w in win])
        n, xbar, S = len(vals), vals.mean(), vals.std()
        with np.errstate(invalid="ignore", divide="ignore"):
            z = (lsum - xbar * W) / (S * np.sqrt((n * W - W**2) / (n - 1)))
        good = W >= MIN_BINS
        Z[good, t] = z[good]
        own_missing += int((good & ~V[:, t]).sum())
    full = ~np.isnan(Z).any(axis=1)
    left["a spring with under 3 measured bins nearby"] = int((~full).sum())

    p = 2 * stats.norm.sf(np.abs(Z[full]))
    B = np.zeros(p.shape, dtype=int)
    cuts = {}
    for level, alpha in LEVELS:
        c = bh_cut(p.ravel(), alpha)
        cuts[f"{int((1 - alpha) * 100)}%"] = float(c)
        hit = p <= c
        B[hit] = (np.sign(Z[full][hit]) * level).astype(int)
    Zf = Z[full]
    mk_s, mk_z, mk_p = mann_kendall(Zf)
    pattern = np.array([classify(B[r], mk_z[r], mk_p[r]) for r in range(len(Zf))])

    tested = loc[full]
    res = d.loc[tested, ["fid", "segment_id", "ecoregion", "length_m", "pct_less"]].reset_index(drop=True)
    res["neighbors"] = nbr_count[full].astype(int)
    res["pattern"] = pattern
    res["hot_springs"] = (B >= SIG).sum(axis=1)
    res["cold_springs"] = (B <= -SIG).sum(axis=1)
    res["mk_trend_z"] = mk_z.round(3)
    res["mk_p"] = mk_p.round(4)
    res["z_2026"] = Zf[:, -1].round(3)
    res.to_csv(OUT / "ehsa_segments.csv", index=False)
    np.savez_compressed(
        OUT / "ehsa_cube_z_bins.npz",
        segment_id=res["segment_id"].to_numpy(),
        years=np.array(YEARS),
        z=Zf.astype(np.float32),
        bins=B.astype(np.int8),
    )

    # --- 2018 sensor-switch checks ---
    per_spring = pd.DataFrame(
        {
            "spring": YEARS,
            "hot_share_pct": (100 * (B >= SIG).mean(axis=0)).round(2),
            "cold_share_pct": (100 * (B <= -SIG).mean(axis=0)).round(2),
            "median_pct_less": np.round(np.nanmedian(X[full], axis=0), 2),
            "iqr_pct_less": np.round(np.nanpercentile(X[full], 75, axis=0) - np.nanpercentile(X[full], 25, axis=0), 2),
        }
    )
    status = np.sign(B) * (np.abs(B) >= SIG)
    flips = [np.nan] + [round(100 * float((status[:, t] != status[:, t - 1]).mean()), 2) for t in range(1, T)]
    per_spring["status_flip_pct"] = flips
    # best single break per location (mean shift in z), splits leave 3+ springs each side
    cs = np.cumsum(Zf, axis=1)
    tot = cs[:, -1:]
    best_t, best_stat = None, None
    stats_k = []
    for k in range(3, T - 2):  # first spring of the "after" part = YEARS[k]
        m1 = cs[:, k - 1] / k
        m2 = (tot[:, 0] - cs[:, k - 1]) / (T - k)
        stats_k.append(np.abs(m2 - m1) * np.sqrt(k * (T - k) / T))
    stats_k = np.vstack(stats_k).T
    best = np.argmax(stats_k, axis=1) + 3
    break_year = pd.Series(np.array(YEARS)[best]).value_counts().reindex(YEARS[3 : T - 2], fill_value=0)
    per_spring["best_break_locations"] = per_spring["spring"].map(break_year).astype("Int64")
    per_spring.to_csv(OUT / "ehsa_per_spring.csv", index=False)

    # --- hexagon summary for the map ---
    import geopandas as gpd

    hexes = gpd.read_file(DB, layer="hexagons_10km", engine="pyogrio", fid_as_index=True)
    segs = gpd.read_file(
        DB, layer="pipeline_segments", engine="pyogrio", fid_as_index=True, columns=["segment_id"], where=None
    )
    segs = segs.loc[res["fid"].to_numpy()]
    pts = gpd.GeoDataFrame(
        res[["fid", "pattern", "length_m"]],
        geometry=segs.geometry.interpolate(0.5, normalized=True).to_numpy(),
        crs=segs.crs,
    )
    hexj = gpd.GeoDataFrame({"hex_fid": hexes.index.to_numpy()}, geometry=hexes.geometry.to_numpy(), crs=hexes.crs)
    j2 = gpd.sjoin(pts.drop(columns=["fid"]), hexj, predicate="within", how="left")
    res["hex_fid"] = j2.groupby(level=0)["hex_fid"].first().reindex(res.index).to_numpy()
    hot_most = {"Persistent Hot Spot", "Intensifying Hot Spot", "Consecutive Hot Spot", "Diminishing Hot Spot"}
    res["hot_most"] = res["pattern"].isin(hot_most)
    res["hot_new"] = res["pattern"].eq("New Hot Spot")
    res["hot_some"] = res["pattern"].isin({"Sporadic Hot Spot", "Oscillating Hot Spot", "Historical Hot Spot"})
    res["cold_any"] = res["pattern"].str.contains("Cold")
    hx = res.groupby("hex_fid").agg(
        tested=("segment_id", "size"),
        hot_most=("hot_most", "sum"),
        hot_new=("hot_new", "sum"),
        hot_some=("hot_some", "sum"),
        cold_any=("cold_any", "sum"),
    )
    hx["hot_most_share"] = (100 * hx["hot_most"] / hx["tested"]).round(1)
    hexes = hexes.join(hx, how="inner")
    hexes.index.name = "hex_fid"
    hexes.reset_index().to_file(OUT / "ehsa.gpkg", layer="hexagons_ehsa", driver="GPKG", engine="pyogrio")
    pat = res.loc[
        res["pattern"] != "No Pattern Detected",
        ["fid", "segment_id", "ecoregion", "pattern", "hot_springs", "cold_springs", "mk_trend_z", "pct_less"],
    ]
    gpd.GeoDataFrame(pat, geometry=segs.loc[pat["fid"].to_numpy()].geometry.to_numpy(), crs=segs.crs).to_file(
        OUT / "ehsa.gpkg", layer="segments_with_pattern", driver="GPKG", engine="pyogrio"
    )
    res.to_csv(OUT / "ehsa_segments.csv", index=False)

    counts = res["pattern"].value_counts()
    by_eco = pd.crosstab(
        res["ecoregion"],
        np.select(
            [res["hot_most"], res["hot_new"], res["hot_some"], res["cold_any"]],
            ["hot in most springs", "new hot", "hot in some springs", "cold (any)"],
            "no pattern",
        ),
    )
    by_eco["tested"] = by_eco.sum(axis=1)
    by_eco["hot_most_pct"] = (100 * by_eco.get("hot in most springs", 0) / by_eco["tested"]).round(2)
    by_eco.sort_values("hot_most_pct", ascending=False).to_csv(OUT / "ehsa_by_ecoregion.csv")
    meta = {
        "left_out": left,
        "locations_tested": int(len(res)),
        "bins": int(B.size),
        "bins_filled_from_neighbors": own_missing,
        "fdr_p_cuts": cuts,
        "pattern_counts": counts.to_dict(),
        "mk_sig_up": int(((mk_p < 0.10) & (mk_z > 0)).sum()),
        "mk_sig_down": int(((mk_p < 0.10) & (mk_z < 0)).sum()),
        "segments_outside_hexagons": int(res["hex_fid"].isna().sum()),
        "hexagons_with_tested": int(len(hx)),
    }
    (OUT / "ehsa_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))
    print(per_spring.to_string(index=False))
    print(by_eco.sort_values("hot_most_pct", ascending=False).to_string())


if __name__ == "__main__":
    main()
