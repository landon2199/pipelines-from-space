"""Plan D32, M4: are pipeline strips less green where methane plumes recur?

Gas leaking into soil can push out the oxygen roots need, so a chronic leak may show as a weaker strip. This compares
the 100 m pieces of gas line with plumes on 2 or more dates or from 2 or more instruments (methane_questions.py, M2;
m2_recurring.gpkg) with plume-free pieces of the same line, the same matched design as the spill test (spills.py):
  - piece size 100 m: the D31 pilot's spread at 100 m (about 0.024 NDVI per piece and spring) is too large to flag one
    piece, but an average over hundreds of pieces and nine springs is tight, which is what this asks;
  - candidates: pieces of the same route (same line, so the same commodity and diameter, and almost always the same
    ecoregion) at 0.5, 1, 1.5, 2, 2.5 and 3 km each way, with no plume of any source (MAPL-EMIT medium included) and no
    reported spill within 1 km of the piece's middle;
  - zones: the 0-50 m band on both sides of each 100 m piece (flat ends), measured in Sentinel-2 spring median
    composites 2018-2026 (NDVI, NDMI, NDRE) by NLCD class (part2.lean_composite_values);
  - matching after measuring: candidates whose main land cover class is the plume piece's, nearest up to 3 per side;
  - a piece's difference = its value minus the mean of its matched pieces in the same spring (land classes pooled by
    pixel count, open water left out), then the median over springs;
  - across pieces: mean and median with a bootstrap over routes (pieces on one line are not independent), and a
    permutation test with matched pieces as fake plume pieces; split by whether a well or large plant sits within
    the plumes' radius (M1), and by ecoregion.
Steps: --build writes the zones and upload table, uploads them (zones/ee_upload.py) and submits one export per spring;
the default reads the exports and writes outputs/results/methane_plants/ (SUMMARY.md, pieces.csv, matches.csv).
Credits: Data by Carbon Mapper® (noncommercial use only); EMIT L2B: NASA JPL / LP DAAC; MAPL-EMIT: This dataset is
produced by Google (CC BY 4.0); Railroad Commission of Texas.
Usage: python methane_plants.py --build   then, when the exports have synced:   python methane_plants.py
"""

import argparse
import subprocess
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
import shapely.ops

sys.path.insert(0, str(Path(__file__).resolve().parent))
from methane_questions import CRS, gas_segments  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.config import EE_ASSETS, EE_PROJECT, P  # noqa: E402

CODE = P / "code (do not edit)"
MQ = P / "outputs" / "results" / "methane_questions"
ZDIR = P / "outputs" / "zones" / "methane_m4"
OUT = P / "outputs" / "results" / "methane_plants"
STATS = P / "outputs" / "geog392_zone_stats"
ASSET = "methane_m4"
PIECE = 100
OFFSETS = [5, 10, 15, 20, 25, 30]  # in pieces: 0.5 to 3 km
SPRINGS = list(range(2018, 2027))
INDICES = ["NDVI", "NDMI", "NDRE"]
TAIL = {"NDVI": "low", "NDMI": "low", "NDRE": "low"}


def piece_line(route_segs: gpd.GeoDataFrame, k: int):
    """The 100 m piece k of a route, joined across segment ends; None if less than 80 m of it lies on the route."""
    m0, m1 = k * PIECE, (k + 1) * PIECE
    end = route_segs["start_m"] + route_segs.geometry.length
    hold = route_segs[(route_segs["start_m"] < m1) & (end > m0)]
    bits = [
        shapely.ops.substring(s.geometry, max(m0 - s.start_m, 0), min(m1 - s.start_m, s.geometry.length))
        for s in hold.itertuples()
    ]
    bits = [b for b in bits if b.length > 0]
    if not bits:
        return None
    g = shapely.line_merge(shapely.union_all(bits)) if len(bits) > 1 else bits[0]
    return g if g.length >= 0.8 * PIECE else None


def build(a):
    rec = gpd.read_file(MQ / "m2_recurring.gpkg")
    rec["k"] = rec["piece"].str.rsplit(":", n=1).str[1].astype(int)
    tx_box = tuple(rec.total_bounds + np.array([-5000, -5000, 5000, 5000]))  # segments are in EPSG:6579
    seg = gas_segments(tx_box)
    seg = seg[seg["status"] == "In service"]
    by_route = {r: g for r, g in seg[seg["route"].isin(set(rec["route"]))].groupby("route")}
    pl = pd.read_csv(MQ / "plumes_on_lines.csv", usecols=["lon", "lat"])
    med = pd.read_csv(
        P / "outputs" / "results" / "methane_three_sources" / "plumes_mapl_emit,_4.csv", usecols=["lon", "lat"]
    )
    avoid = pd.concat([pl, med], ignore_index=True)
    avoid = gpd.GeoSeries(gpd.points_from_xy(avoid["lon"], avoid["lat"]), crs=4326).to_crs(CRS)
    sp = [
        gpd.read_file(P / "outputs" / "zones" / "statewide" / "spills_2010.gpkg", layer=lyr).to_crs(CRS).geometry
        for lyr in ("spills_matched", "spills_unmatched")
    ]
    s2 = pd.read_parquet(P / "outputs" / "agent" / "spills.parquet", columns=["lon", "lat"]).dropna()
    sp.append(gpd.GeoSeries(gpd.points_from_xy(s2["lon"], s2["lat"]), crs=4326).to_crs(CRS))
    spills = gpd.GeoSeries(pd.concat(sp, ignore_index=True), crs=CRS)
    rows = []
    for n, r in enumerate(rec.itertuples()):
        segs = by_route.get(r.route)
        if segs is None:
            continue
        own = piece_line(segs, r.k)
        if own is None:
            continue
        rows.append({"group": n, "route": r.route, "k": r.k, "kind": "plume", "offset": 0, "geometry": own})
        for off in OFFSETS:
            for side in (-1, 1):
                kk = r.k + side * off
                if kk < 0:
                    continue
                g = piece_line(segs, kk)
                if g is not None:
                    rows.append(
                        {
                            "group": n,
                            "route": r.route,
                            "k": kk,
                            "kind": "candidate",
                            "offset": side * off * PIECE,
                            "geometry": g,
                        }
                    )
    z = gpd.GeoDataFrame(rows, crs=CRS)
    mid = z.geometry.interpolate(0.5, normalized=True)
    near_plume = np.zeros(len(z), bool)
    near_plume[np.unique(avoid.sindex.query(mid.values, predicate="dwithin", distance=1000)[0])] = True
    near_spill = np.zeros(len(z), bool)
    near_spill[np.unique(spills.sindex.query(mid.values, predicate="dwithin", distance=1000)[0])] = True
    z["near_plume"], z["near_spill"] = near_plume, near_spill
    c = z["kind"] == "candidate"
    print(
        f"{rec.shape[0]} recurring pieces: {(~c).sum()} on the route; {c.sum():,} candidate pieces, of which "
        f"{(c & z['near_plume']).sum():,} have a plume within 1 km and {(c & z['near_spill']).sum():,} a spill",
        flush=True,
    )
    keep = (z["kind"] == "plume") | (~z["near_plume"] & ~z["near_spill"])
    z = z[keep].copy()
    # a piece used by two plume pieces is measured once: zone ids are route and piece
    z["zone_id"] = "M4_" + z["route"] + "_" + z["k"].astype(str)
    zones = z.drop_duplicates("zone_id").copy()
    zones["geometry"] = zones.geometry.buffer(50, cap_style="flat")
    ZDIR.mkdir(parents=True, exist_ok=True)
    z.drop(columns="geometry").to_csv(ZDIR / "pieces.csv", index=False)
    zones[["zone_id", "kind", "route", "k", "geometry"]].to_file(ZDIR / "m4_zones.gpkg", driver="GPKG")
    csv = ZDIR / "m4_zones_upload.csv"
    pd.DataFrame(
        {
            "zone_id": zones["zone_id"].values,
            "WKT": shapely.to_wkt(np.asarray(zones.to_crs(4326).geometry.array), rounding_precision=6),
        }
    ).to_csv(csv, index=False)
    print(
        f"{(z['kind'] == 'plume').sum()} plume pieces, {(z['kind'] == 'candidate').sum():,} candidate pieces, "
        f"{len(zones):,} zones to measure",
        flush=True,
    )
    py = sys.executable
    subprocess.run([py, str(CODE / "zones" / "ee_upload.py"), str(csv), ASSET, "--wait"], check=True)
    import ee

    sys.path.insert(0, str(CODE / "extract"))
    import part2
    from run_springs import export, read_log

    ee.Initialize(project=EE_PROJECT)
    fc = part2.zones_from(f"{EE_ASSETS}/{ASSET}")[0]
    texas = ee.Geometry.Rectangle([-106.7, 25.8, -93.5, 36.6])
    cols = ["zone_id", "landcover", "spring"] + [f"{i}_{s}" for i in INDICES for s in ("mean", "count")]
    log = read_log()
    for y in SPRINGS:
        export(
            log,
            f"{ASSET}_composite_{y}",
            part2.lean_composite_values(fc, texas, y, bands=tuple(INDICES)),
            cols,
            y,
            "methane_m4_composite",
            ASSET,
            "geog392_zone_stats",
        )


def values() -> tuple[pd.DataFrame, pd.Series]:
    """Each zone's land-pooled value per spring and index, and its main land cover class."""
    parts = []
    for y in SPRINGS:
        parts.append(pd.read_csv(STATS / f"{ASSET}_composite_{y}.csv"))
    d = pd.concat(parts, ignore_index=True)
    d = d[d["landcover"] != 11]  # open water left out
    main = (
        d.groupby(["zone_id", "landcover"])["NDVI_count"]
        .sum()
        .reset_index()
        .sort_values("NDVI_count", ascending=False)
        .drop_duplicates("zone_id")
        .set_index("zone_id")["landcover"]
    )
    g = d.assign(**{f"{i}_w": d[f"{i}_mean"] * d[f"{i}_count"] for i in INDICES}).groupby(["zone_id", "spring"])
    v = pd.DataFrame({i: g[f"{i}_w"].sum() / g[f"{i}_count"].sum().replace(0, np.nan) for i in INDICES})
    v["pixels"] = g["NDVI_count"].sum()
    return v[v["pixels"] >= 20].reset_index(), main


def perm_p(real, fakes: dict, rng, draws=10000):
    ids = [k for k in real.index if k in fakes and len(fakes[k])]
    if len(ids) < 3:
        return np.nan, 0
    obs = real.loc[ids].mean()
    sims = np.array([np.mean([fakes[i][rng.integers(len(fakes[i]))] for i in ids]) for _ in range(draws)])
    return (np.sum(sims <= obs) + 1) / (draws + 1), len(ids)


def analyse(a):
    pieces = pd.read_csv(ZDIR / "pieces.csv")
    v, main = values()
    pieces["zone_id"] = "M4_" + pieces["route"] + "_" + pieces["k"].astype(str)
    pieces["landcover"] = pieces["zone_id"].map(main)
    wide = {i: v.pivot(index="zone_id", columns="spring", values=i) for i in INDICES}
    rec = gpd.read_file(MQ / "m2_recurring.gpkg", ignore_geometry=True)
    rng = np.random.default_rng(392)
    match_rows, piece_rows, fake = [], [], {i: {} for i in INDICES}
    for grp, g in pieces.groupby("group"):
        me = g[g["kind"] == "plume"].iloc[0]
        cand = g[(g["kind"] == "candidate") & (g["landcover"] == me["landcover"])]
        picked = (
            pd.concat(
                [
                    part.loc[part["offset"].abs().sort_values().index].head(3)
                    for _, part in cand.groupby(np.sign(cand["offset"]))
                ]
            )
            if len(cand)
            else cand
        )
        match_rows += [{"group": grp, "zone_id": z} for z in picked["zone_id"]]
        if picked.empty or me["zone_id"] not in wide["NDVI"].index:
            continue
        row = {"group": grp, "route": me["route"], "zone_id": me["zone_id"], "matched": len(picked)}
        for i in INDICES:
            W = wide[i]
            spots = [z for z in picked["zone_id"] if z in W.index]
            if not spots:
                continue
            row[i] = float((W.loc[me["zone_id"]] - W.loc[spots].mean()).median())
            for z in spots:  # fake plume piece: a matched piece
                others = [o for o in spots if o != z]
                if others:
                    fake[i].setdefault(grp, []).append(float((W.loc[z] - W.loc[others].mean()).median()))
        piece_rows.append(row)
    d = pd.DataFrame(piece_rows)
    info = rec.reset_index().rename(columns={"index": "group"})[["group", "ecoregion", "likeliest", "service"]]
    d = d.merge(info, on="group", how="left")
    OUT.mkdir(parents=True, exist_ok=True)
    d.to_csv(OUT / "pieces.csv", index=False)
    pd.DataFrame(match_rows).to_csv(OUT / "matches.csv", index=False)
    L = [
        f"# Strip greenness where methane plumes recur (plan D32, M4; {pd.Timestamp.today():%Y-%m-%d})",
        "",
        "Each recurring 100 m piece (M2) minus plume-free pieces of the same line 0.5-3 km away with the same main land "
        "cover (up to 3 per side), 0-50 m band, Sentinel-2 spring composites 2018-2026, median over springs. Negative = "
        "less green or dry than the same line nearby. Intervals: 2,000 draws of routes. Fake plume pieces: the matched "
        "pieces themselves. First results, not findings; nearness is not proof.",
        "",
        "| Index | Pieces | Group | Mean difference [95%] | Median | Fake plume pieces p (one-sided, lower) |",
        "|---|---|---|---|---|---|",
    ]
    out = []
    for i in INDICES:
        for name, sub in [
            ("all recurring pieces", d),
            ("no well or plant nearby (M1)", d[d["likeliest"] == True]),  # noqa: E712
            ("well or plant nearby", d[d["likeliest"] == False]),
        ] + [(f"{e}", d[d["ecoregion"] == e]) for e in d["ecoregion"].value_counts().head(2).index]:  # noqa: E712
            x = sub.dropna(subset=[i])
            if len(x) < 5:
                continue
            groups = x.groupby("route").indices
            keys = list(groups)
            boot = [
                x[i].to_numpy()[np.concatenate([groups[k] for k in rng.choice(keys, len(keys))])].mean()
                for _ in range(2000)
            ]
            p, n_p = perm_p(x.set_index("group")[i], fake[i], rng)
            out.append(
                {
                    "index": i,
                    "group": name,
                    "pieces": len(x),
                    "routes": len(keys),
                    "mean": x[i].mean(),
                    "lo95": np.percentile(boot, 2.5),
                    "hi95": np.percentile(boot, 97.5),
                    "median": x[i].median(),
                    "perm_p": p,
                }
            )
            L.append(
                f"| {i} | {len(x)} ({len(keys)} lines) | {name} | {x[i].mean():+.4f} [{np.percentile(boot, 2.5):+.4f}, "
                f"{np.percentile(boot, 97.5):+.4f}] | {x[i].median():+.4f} | {p:.4f} (n={n_p}) |"
            )
    pd.DataFrame(out).to_csv(OUT / "summary.csv", index=False)
    L += [
        "",
        f"Recurring pieces measured and matched: {len(d)} of {pieces['group'].nunique()}. Credits: Data by Carbon Mapper® "
        "(noncommercial use only); EMIT L2B: NASA JPL / LP DAAC; MAPL-EMIT: This dataset is produced by Google (CC BY 4.0).",
    ]
    (OUT / "SUMMARY.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--build", action="store_true", help="make the zones, upload them and submit the exports")
    a = ap.parse_args()
    build(a) if a.build else analyse(a)
