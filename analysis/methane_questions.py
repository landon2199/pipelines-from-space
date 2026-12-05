"""Plan D32: methane questions at each plume's own resolution, not per 1,000 km.

Every plume gets an uncertainty radius r = sqrt((2 x its pixel size)^2 + (the line's mapped position error)^2):
  - pixel size: each Carbon Mapper plume's own, read from its image file (analysis/carbonmapper_pixel_size.py; AVIRIS-3
    about 4 m, GAO about 4.5 m, AVIRIS-NG about 7 m, Tanager-1 30 m, EMIT about 56 m); 60 m for NASA's EMIT L2B plumes
    and MAPL-EMIT;
  - line error: the Railroad Commission accuracy class of the gas line it is tested against (15.2, 91.4, 152.4 or
    304.8 m; 'Unknown' is treated as the worst class, 304.8 m).
A plume is "on a gas line" when an in-service natural gas line (gathering or transmission) lies within that pair's r.
Random spots (5 per plume, within 5 km, inside Texas, each with its plume's pixel size) go through the same steps.

  M1, attribution: of the plumes on a gas line, how many have no oil or gas well within r (Railroad Commission well
      locations, analysis/wells_near_plumes.py) and no large gas facility within 1 km (EPA GHGRP subpart W processing
      plants, transmission compressor stations and storage; plant footprints are hundreds of meters across). Small
      gathering compressors and tank batteries have no public layer, so "no well or plant nearby" is a shortlist,
      not proof. Random line spots in the same well-download tiles give the baseline.
  M2, persistence: plumes placed on their line by measure (meters along the line, as in zones/stations.py) and grouped
      into 100 m pieces (200 and 500 m beside it): pieces with plumes on 2 or more dates or from 2 or more instruments.
  M3, where along the lines: among plumes on gas lines and random spots on gas lines, the share by service and
      diameter class; the ratio says which kinds of line carry plumes more often than their local share of line.
  M4 (strip greenness at recurring pieces) waits for the D31 pixel pilot's piece size.
Intervals: 1,000 bootstrap draws of 10 km cells (plumes cluster around the same sources; random spots go with their
plume). Nearness is not proof. No operator names are written.
Credits: Data by Carbon Mapper® (noncommercial use only); EMIT L2B: NASA JPL / LP DAAC; MAPL-EMIT: This dataset is
produced by Google (CC BY 4.0); EPA GHGRP; Railroad Commission of Texas.
Writes outputs/results/methane_questions/: plumes_on_lines.csv, m1_attribution.csv, m2_pieces.csv,
m2_recurring.gpkg, m3_service.csv, m3_diameter.csv, m3_routes.csv, on_line_rate.csv, SUMMARY.md.
Usage: python methane_questions.py [--boot 1000] [--refresh-facilities]
"""

import argparse
import json
import sys
import urllib.request
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import shapely

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.config import P  # noqa: E402

R3 = P / "outputs" / "results" / "methane_three_sources"
SEG = P / "outputs" / "zones" / "statewide"
OUT = P / "outputs" / "results" / "methane_questions"
CRS = 6579
SAT_PIXEL = 60.0  # EMIT L2B and MAPL-EMIT
WORST_LINE_M = 304.8  # 'Unknown' accuracy class
FACILITY_M = 1000.0
TILE = 0.02  # the well-download tiles (analysis/wells_near_plumes.py)
PIECES = [100, 200, 500]
DIAMETER_ORDER = [
    "Under 4.5 in",
    "4.5-8.6 in",
    "8.6-12.75 in",
    "12.75-16 in",
    "16-24 in",
    "24-36 in",
    "Over 36 in",
    "Not recorded",
]  # zones/labels.py
INSTRUMENT = {
    "GAO": "GAO (airborne)",
    "ang": "AVIRIS-NG (airborne)",
    "av3": "AVIRIS-3 (airborne)",
    "tan": "Tanager-1 (satellite)",
    "emi": "EMIT (satellite)",
}
FACILITY_TYPES = ("W-PROC", "W-NGTC", "W-UNSTG", "W-LNGSTG", "W-LNGIE")
ACTIVE_WELL = r"^(?:Oil Well|Gas Well|Oil/Gas Well|Shut-In|Injection|Storage)"


def plumes() -> gpd.GeoDataFrame:
    cm = pd.read_csv(R3 / "plumes_carbon_1.csv")
    px = pd.read_csv(P / "data" / "carbonmapper" / "plume_pixel_size.csv", usecols=["plume_id", "pixel_m"])
    cm = cm.merge(px, on="plume_id", how="left")
    cm["pixel_m"] = cm["pixel_m"].fillna(cm.groupby("instrument")["pixel_m"].transform("median"))
    cm["source"], cm["platform"] = "Carbon Mapper", cm["instrument"].map(INSTRUMENT)
    emit = pd.read_csv(R3 / "plumes_emit_2.csv").assign(
        source="EMIT L2B (NASA)", platform="EMIT (satellite)", pixel_m=SAT_PIXEL
    )
    mapl = pd.read_csv(R3 / "plumes_mapl_emit,_3.csv").assign(
        source="MAPL-EMIT high (Google/JPL)", platform="EMIT (satellite)", pixel_m=SAT_PIXEL
    )
    cols = ["plume_id", "source", "platform", "time", "lon", "lat", "pixel_m", "emission_kg_h"]
    d = pd.concat([x.reindex(columns=cols) for x in (cm, emit, mapl)], ignore_index=True)
    d["time"] = pd.to_datetime(d["time"], utc=True, errors="coerce", format="ISO8601")
    d["date"] = d["time"].dt.date.astype("string")
    return gpd.GeoDataFrame(d, geometry=gpd.points_from_xy(d["lon"], d["lat"]), crs=4326).to_crs(CRS)


def gas_segments(tx_box) -> gpd.GeoDataFrame:
    cols = [
        "segment_id",
        "line_uid",
        "start_m",
        "service",
        "diameter_class",
        "location_error_max_m",
        "status",
        "commodity_group",
        "dup_geometry",
        "ecoregion",
    ]
    parts = [
        pyogrio.read_dataframe(f, layer="segments", columns=cols, where="commodity_group = 'Natural gas'", bbox=tx_box)
        for f in sorted(SEG.glob("[0-9][0-9]_*.gpkg"))
    ]
    seg = pd.concat(parts, ignore_index=True)
    seg = seg[seg["dup_geometry"].astype(float) != 1].copy()
    seg["err_m"] = seg["location_error_max_m"].fillna(WORST_LINE_M)
    # a line whose parts don't join restarts every part at 0 (zones/build_zones.py), so its route is the part
    restarts = seg[seg["start_m"] == 0].groupby("line_uid").size()
    split = seg["line_uid"].map(restarts).fillna(0) > 1
    seg["route"] = np.where(split, seg["segment_id"].str.rsplit("-", n=1).str[0], seg["line_uid"])
    return gpd.GeoDataFrame(seg, geometry="geometry", crs=CRS).reset_index(drop=True)


def on_lines(pts: gpd.GeoDataFrame, seg: gpd.GeoDataFrame) -> pd.DataFrame:
    """For each point, the nearest gas segment that lies within that pair's own r (none if no pair qualifies)."""
    rmax = float(np.hypot(2 * pts["pixel_m"].max(), seg["err_m"].max()))
    ip, js = seg.sindex.query(pts.geometry.values, predicate="dwithin", distance=rmax)
    d = shapely.distance(pts.geometry.values[ip], seg.geometry.values[js])
    r = np.hypot(2 * pts["pixel_m"].to_numpy()[ip], seg["err_m"].to_numpy()[js])
    keep = d <= r
    m = (
        pd.DataFrame({"i": ip[keep], "j": js[keep], "line_m": d[keep], "r_m": r[keep]})
        .sort_values("line_m")
        .drop_duplicates("i")
    )
    out = pd.DataFrame(index=range(len(pts)))
    out = out.join(m.set_index("i"))
    s = seg.iloc[m["j"].to_numpy()]
    for c in ["route", "line_uid", "service", "diameter_class", "err_m", "ecoregion"]:
        out.loc[m["i"].to_numpy(), c] = s[c].to_numpy()
    along = shapely.line_locate_point(s.geometry.values, pts.geometry.values[m["i"].to_numpy()])
    out.loc[m["i"].to_numpy(), "measure_m"] = s["start_m"].to_numpy() + along
    out["on_line"] = out["j"].notna()
    return out.drop(columns="j")


def within_r(pts: gpd.GeoDataFrame, r: np.ndarray, things: gpd.GeoDataFrame) -> np.ndarray:
    """Whether any of `things` lies within each point's own radius r (False where r is missing)."""
    hit = np.zeros(len(pts), bool)
    ok = np.isfinite(r)
    if not ok.any() or things.empty:
        return hit
    ip, js = things.sindex.query(pts.geometry.values[ok], predicate="dwithin", distance=float(np.nanmax(r)))
    d = shapely.distance(pts.geometry.values[ok][ip], things.geometry.values[js])
    close = d <= r[ok][ip]
    sub = np.zeros(ok.sum(), bool)
    sub[np.unique(ip[close])] = True
    hit[ok] = sub
    return hit


def facilities(refresh: bool) -> gpd.GeoDataFrame:
    """Texas facilities reporting EPA GHGRP subpart W processing, transmission compression or storage, 2015 onward."""
    cache = P / "data" / "epa_ghgrp" / "subpart_w_facilities_tx.csv"
    if refresh or not cache.exists():
        rows = []
        for year in range(2015, 2026):
            url = f"https://data.epa.gov/efservice/pub_dim_facility/state/TX/year/{year}/reported_subparts/CONTAINING/W/JSON"
            try:
                with urllib.request.urlopen(
                    urllib.request.Request(url, headers={"User-Agent": "geog392-research"}), timeout=180
                ) as r:
                    rows += json.load(r)
            except Exception as e:
                print(f"  GHGRP {year}: {e}")
        d = pd.DataFrame(rows)
        keep = d["reported_industry_types"].fillna("").apply(lambda s: any(t in s for t in FACILITY_TYPES))
        d = d[keep].sort_values("year").drop_duplicates("facility_id", keep="last")
        cache.parent.mkdir(parents=True, exist_ok=True)
        d[
            ["facility_id", "facility_name", "year", "reported_industry_types", "naics_code", "latitude", "longitude"]
        ].to_csv(cache, index=False)
    d = pd.read_csv(cache).dropna(subset=["latitude", "longitude"])
    return gpd.GeoDataFrame(d, geometry=gpd.points_from_xy(d["longitude"], d["latitude"]), crs=4326).to_crs(CRS)


def wells() -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame, set]:
    w = gpd.read_file(P / "data" / "rrc_wells" / "wells_near_plumes.gpkg", columns=["GIS_SYMBOL_DESCRIPTION"]).to_crs(
        CRS
    )
    desc = w["GIS_SYMBOL_DESCRIPTION"].fillna("")
    sites = w[~desc.str.startswith("Canceled")]  # every drilled or permitted site, plugged ones included
    active = w[desc.str.match(ACTIVE_WELL)]
    pl = pd.concat(
        [
            pd.read_csv(R3 / f, usecols=["lon", "lat"])
            for f in ("plumes_carbon_1.csv", "plumes_emit_2.csv", "plumes_mapl_emit,_3.csv", "plumes_mapl_emit,_4.csv")
        ]
    )
    tiles = set(zip(np.floor(pl["lon"] / TILE).astype(int), np.floor(pl["lat"] / TILE).astype(int)))
    return sites.reset_index(drop=True), active.reset_index(drop=True), tiles


def random_spots(pl: gpd.GeoDataFrame, tx, rng, k: int = 5) -> gpd.GeoDataFrame:
    r, th = 5000 * np.sqrt(rng.random(len(pl) * k)), 2 * np.pi * rng.random(len(pl) * k)
    x = np.repeat(pl.geometry.x.to_numpy(), k) + r * np.cos(th)
    y = np.repeat(pl.geometry.y.to_numpy(), k) + r * np.sin(th)
    rs = gpd.GeoDataFrame({"plume_row": np.repeat(np.arange(len(pl)), k)}, geometry=gpd.points_from_xy(x, y), crs=CRS)
    for c in ["source", "platform", "pixel_m", "cell"]:
        rs[c] = pl[c].to_numpy()[rs["plume_row"]]
    return rs[rs.within(tx)].reset_index(drop=True)


def boot(cells: pd.Series, stat, b: int, rng) -> tuple[float, float]:
    """Percentile interval of stat(rows) over b draws of whole cells."""
    groups = cells.groupby(cells).indices
    keys = np.array(list(groups))
    vals = []
    for _ in range(b):
        pick = rng.choice(keys, len(keys))
        vals.append(stat(np.concatenate([groups[c] for c in pick])))
    vals = np.asarray(vals, float)
    vals = vals[np.isfinite(vals)]
    return (np.nan, np.nan) if len(vals) < b / 2 else tuple(np.percentile(vals, [2.5, 97.5]))


def fmt(v, lo, hi, pct=True):
    if not np.isfinite(v):
        return "-"
    return f"{v:.0%} [{lo:.0%}, {hi:.0%}]" if pct else f"{v:.2f} [{lo:.2f}, {hi:.2f}]"


def main(a):
    rng = np.random.default_rng(392)
    tx = gpd.read_file(P / "data" / "statewide" / "ecoregions_epa_l3_texas.gpkg").to_crs(CRS).union_all()
    pl = plumes()
    pl = pl[pl.within(tx)].reset_index(drop=True)
    pl["cell"] = (
        (np.floor(pl.geometry.x / 10000)).astype(int).astype(str)
        + "_"
        + (np.floor(pl.geometry.y / 10000)).astype(int).astype(str)
    )
    seg_all = gas_segments(tuple(tx.bounds))
    seg = seg_all[seg_all["status"] == "In service"].reset_index(drop=True)
    print(f"{len(pl):,} plumes; {len(seg):,} in-service gas line pieces ({len(seg_all):,} with abandoned)", flush=True)

    m = on_lines(pl, seg)
    pl = pd.concat([pl, m], axis=1)
    pl["on_any_status_line"] = on_lines(pl[["pixel_m", "geometry"]].pipe(gpd.GeoDataFrame, crs=CRS), seg_all)[
        "on_line"
    ].to_numpy()
    sites, active, tiles = wells()
    fac = facilities(a.refresh_facilities)
    r = pl["r_m"].to_numpy(float)
    pl["well_site_within_r"] = within_r(pl, r, sites)
    pl["active_well_within_r"] = within_r(pl, r, active)
    pl["facility_within_1km"] = within_r(pl, np.where(pl["on_line"], FACILITY_M, np.nan), fac)
    pl["pipeline_likeliest"] = pl["on_line"] & ~pl["well_site_within_r"] & ~pl["facility_within_1km"]

    rs = random_spots(pl, tx, rng)
    rs = pd.concat([rs, on_lines(rs, seg)], axis=1)
    ll = rs.to_crs(4326).geometry
    rs["wells_covered"] = [(int(np.floor(x / TILE)), int(np.floor(y / TILE))) in tiles for x, y in zip(ll.x, ll.y)]
    rr = rs["r_m"].to_numpy(float)
    rs["well_site_within_r"] = within_r(rs, rr, sites)
    rs["active_well_within_r"] = within_r(rs, rr, active)
    rs["facility_within_1km"] = within_r(rs, np.where(rs["on_line"], FACILITY_M, np.nan), fac)
    rs["pipeline_likeliest"] = rs["on_line"] & ~rs["well_site_within_r"] & ~rs["facility_within_1km"]
    OUT.mkdir(parents=True, exist_ok=True)

    # on-line rate by platform, at each plume's own r
    groups = (
        [("Carbon Mapper", None)]
        + [("Carbon Mapper", p) for p in INSTRUMENT.values()]
        + [("EMIT L2B (NASA)", None), ("MAPL-EMIT high (Google/JPL)", None)]
    )
    rate, attr = [], []
    for src, plat in groups:
        sel = (pl["source"] == src) & ((pl["platform"] == plat) if plat else True)
        rsel = (rs["source"] == src) & ((rs["platform"] == plat) if plat else True)
        g, q = pl[sel].reset_index(drop=True), rs[rsel].reset_index(drop=True)
        if g.empty:
            continue
        name = f"{src}: {plat}" if plat else f"{src}, all"
        cells = pd.concat([g["cell"], q["cell"]], ignore_index=True)
        n = len(g)

        def ratio(idx, g=g, q=q, n=n):
            gi, qi = idx[idx < n], idx[idx >= n] - n
            a_, b_ = g["on_line"].to_numpy()[gi].mean(), q["on_line"].to_numpy()[qi].mean()
            return a_ / b_ if b_ > 0 else np.nan

        lo, hi = boot(cells, ratio, a.boot, rng)
        rate.append(
            {
                "group": name,
                "plumes": n,
                "median_pixel_m": g["pixel_m"].median(),
                "median_r_m": g["r_m"].median(),
                "plumes_on_gas_line": int(g["on_line"].sum()),
                "share_on_line": g["on_line"].mean(),
                "random_share_on_line": q["on_line"].mean(),
                "ratio": ratio(np.arange(len(cells))),
                "ratio_lo": lo,
                "ratio_hi": hi,
                "on_any_status_line": int(g["on_any_status_line"].sum()),
            }
        )
        # M1 among plumes on lines; baseline = random line spots inside the well-download tiles
        on, qb = g[g["on_line"]].reset_index(drop=True), q[q["on_line"] & q["wells_covered"]].reset_index(drop=True)
        if on.empty:
            continue
        row = {"group": name, "plumes_on_gas_line": len(on), "random_line_spots_with_wells": len(qb)}
        for col in ["well_site_within_r", "active_well_within_r", "facility_within_1km", "pipeline_likeliest"]:
            v = on[col].to_numpy()
            lo, hi = boot(on["cell"], lambda idx, v=v: v[idx].mean(), a.boot, rng)
            row.update(
                {
                    col: v.mean(),
                    f"{col}_lo": lo,
                    f"{col}_hi": hi,
                    f"{col}_n": int(v.sum()),
                    f"{col}_random": qb[col].mean() if len(qb) else np.nan,
                }
            )
        attr.append(row)
    rate, attr = pd.DataFrame(rate), pd.DataFrame(attr)
    rate.to_csv(OUT / "on_line_rate.csv", index=False)
    attr.to_csv(OUT / "m1_attribution.csv", index=False)

    # M2: plumes on lines, by piece of route; EMIT counts once however many sources saw it
    on = pl[pl["on_line"]].copy()
    on["sensor"] = on["platform"].str.replace(r" \(.*", "", regex=True)
    pieces, rec_rows = [], []
    for size in PIECES:
        on["piece"] = on["route"] + ":" + (on["measure_m"] // size).astype(int).astype(str)
        g = on.groupby("piece").agg(
            route=("route", "first"),
            plumes=("plume_id", "size"),
            dates=("date", "nunique"),
            sensors=("sensor", "nunique"),
            service=("service", "first"),
            diameter_class=("diameter_class", "first"),
            ecoregion=("ecoregion", "first"),
            any_well_site=("well_site_within_r", "any"),
            any_facility=("facility_within_1km", "any"),
            likeliest=("pipeline_likeliest", "all"),
            x=("geometry", lambda s: s.x.mean()),
            y=("geometry", lambda s: s.y.mean()),
            first=("date", "min"),
            last=("date", "max"),
        )
        g["recurring"] = (g["dates"] >= 2) | (g["sensors"] >= 2)
        pieces.append(
            {
                "piece_m": size,
                "pieces_with_plumes": len(g),
                "recurring": int(g["recurring"].sum()),
                "recurring_no_well_or_plant": int((g["recurring"] & g["likeliest"]).sum()),
                "plumes_in_recurring": int(g.loc[g["recurring"], "plumes"].sum()),
            }
        )
        if size == PIECES[0]:
            rec = g[g["recurring"]].reset_index()
    pieces = pd.DataFrame(pieces)
    pieces.to_csv(OUT / "m2_pieces.csv", index=False)
    gpd.GeoDataFrame(rec.drop(columns=["x", "y"]), geometry=gpd.points_from_xy(rec["x"], rec["y"]), crs=CRS).to_file(
        OUT / "m2_recurring.gpkg", layer="recurring_100m_pieces", driver="GPKG"
    )

    # M3: which kinds of gas line carry plumes, against random line spots placed the same way (Carbon Mapper, all)
    cm, q = (
        pl[(pl["source"] == "Carbon Mapper") & pl["on_line"]].reset_index(drop=True),
        rs[(rs["source"] == "Carbon Mapper") & rs["on_line"]].reset_index(drop=True),
    )
    cells = pd.concat([cm["cell"], q["cell"]], ignore_index=True)
    n = len(cm)
    for col, fname in [("service", "m3_service.csv"), ("diameter_class", "m3_diameter.csv")]:
        out = []
        levels = set(cm[col].dropna()) | set(q[col].dropna())
        for level in sorted(levels, key=lambda v: DIAMETER_ORDER.index(v) if v in DIAMETER_ORDER else v):
            a_, b_ = (cm[col] == level).to_numpy(), (q[col] == level).to_numpy()
            if a_.sum() < 5 and b_.sum() < 5:  # e.g. offshore gathering: too few to compare
                continue

            def share_ratio(idx, a_=a_, b_=b_):
                gi, qi = idx[idx < n], idx[idx >= n] - n
                return a_[gi].mean() / b_[qi].mean() if b_[qi].mean() > 0 else np.nan

            lo, hi = boot(cells, share_ratio, a.boot, rng)
            out.append(
                {
                    col: level,
                    "plumes": int(a_.sum()),
                    "plume_share": a_.mean(),
                    "random_share": b_.mean(),
                    "ratio": share_ratio(np.arange(len(cells))),
                    "ratio_lo": lo,
                    "ratio_hi": hi,
                }
            )
        pd.DataFrame(out).to_csv(OUT / fname, index=False)
    routes = (
        cm.assign(piece=cm["route"] + ":" + (cm["measure_m"] // 100).astype(int).astype(str))
        .groupby("route")
        .agg(
            service=("service", "first"),
            diameter_class=("diameter_class", "first"),
            ecoregion=("ecoregion", "first"),
            plumes=("plume_id", "size"),
            pieces_with_plumes=("piece", "nunique"),
            dates=("date", "nunique"),
        )
        .sort_values("pieces_with_plumes", ascending=False)
    )
    routes.to_csv(OUT / "m3_routes.csv")
    keep = [
        "plume_id",
        "source",
        "platform",
        "date",
        "lon",
        "lat",
        "pixel_m",
        "r_m",
        "line_m",
        "err_m",
        "on_line",
        "on_any_status_line",
        "route",
        "measure_m",
        "service",
        "diameter_class",
        "ecoregion",
        "well_site_within_r",
        "active_well_within_r",
        "facility_within_1km",
        "pipeline_likeliest",
        "emission_kg_h",
    ]
    pl[keep].to_csv(OUT / "plumes_on_lines.csv", index=False)
    summary(rate, attr, pieces, rec, routes, fac, len(seg), a.boot)


def summary(rate, attr, pieces, rec, routes, fac, nseg, b):
    m3s, m3d = pd.read_csv(OUT / "m3_service.csv"), pd.read_csv(OUT / "m3_diameter.csv")
    L = [
        f"# Methane at each plume's own resolution (plan D32; {pd.Timestamp.today():%Y-%m-%d})",
        "",
        "Each plume's uncertainty radius r = sqrt((2 x pixel)^2 + (line position error)^2). 'On a gas line' = an in-service "
        f"natural gas line within r ({nseg:,} line pieces). Random spots: 5 per plume within 5 km, inside Texas, same pixel "
        f"size, same steps. Intervals: {b:,} draws of 10 km cells. First results, not findings; nearness is not proof.",
        "",
        "## How often plumes start on a gas line",
        "",
        "| Group | Plumes | Median pixel (m) | Median r (m) | On a gas line | Random spots | Ratio [95%] |",
        "|---|---|---|---|---|---|---|",
    ]
    for _, r in rate.iterrows():
        L.append(
            f"| {r['group']} | {r['plumes']:,} | {r['median_pixel_m']:.1f} | {r['median_r_m']:.0f} | "
            f"{r['share_on_line']:.0%} ({r['plumes_on_gas_line']:,}) | {r['random_share_on_line']:.0%} | "
            f"{fmt(r['ratio'], r['ratio_lo'], r['ratio_hi'], pct=False)} |"
        )
    L += [
        "",
        "## M1: plumes on gas lines with nothing else nearby",
        "",
        f"Wells: Railroad Commission well locations within the plume's r (any drilled or permitted site, plugged included; "
        f"'active' = producing, shut-in, injection or storage). Facilities: {len(fac):,} EPA GHGRP subpart W sites "
        "(processing plants, transmission compressor stations, storage) within 1 km. Small gathering compressors and tank "
        "batteries have no public layer (OpenStreetMap had 7 pipeline stations in a 1-degree Permian tile), so this is a "
        "shortlist, not attribution.",
        "",
        "| Group | On a gas line | Well site within r | Active well within r | Plant within 1 km | **No well or plant** | Random line spots: no well or plant |",
        "|---|---|---|---|---|---|---|",
    ]
    for _, r in attr.iterrows():
        L.append(
            f"| {r['group']} | {r['plumes_on_gas_line']:,} | {fmt(r['well_site_within_r'], r['well_site_within_r_lo'], r['well_site_within_r_hi'])} | "
            f"{fmt(r['active_well_within_r'], r['active_well_within_r_lo'], r['active_well_within_r_hi'])} | "
            f"{fmt(r['facility_within_1km'], r['facility_within_1km_lo'], r['facility_within_1km_hi'])} | "
            f"**{r['pipeline_likeliest_n']:,}: {fmt(r['pipeline_likeliest'], r['pipeline_likeliest_lo'], r['pipeline_likeliest_hi'])}** | "
            f"{r['pipeline_likeliest_random']:.0%} of {r['random_line_spots_with_wells']:,} |"
        )
    L += [
        "",
        "## M2: the same place more than once",
        "",
        "Plumes placed on their line by measure. Recurring = plumes on 2 or more dates, or from 2 or more instruments "
        "(EMIT counted once whichever source found it).",
        "",
        "| Piece | Pieces with plumes | Recurring | Recurring with no well or plant | Plumes in recurring pieces |",
        "|---|---|---|---|---|",
    ]
    for _, r in pieces.iterrows():
        L.append(
            f"| {r['piece_m']:.0f} m | {r['pieces_with_plumes']:,} | {r['recurring']:,} | {r['recurring_no_well_or_plant']:,} | {r['plumes_in_recurring']:,} |"
        )
    if len(rec):
        L += [
            "",
            "Recurring 100 m pieces by service: "
            + ", ".join(f"{k} {v:,}" for k, v in rec["service"].value_counts().items())
            + "; by region: "
            + ", ".join(f"{k} {v:,}" for k, v in rec["ecoregion"].value_counts().head(4).items())
            + ". "
            "Map: m2_recurring.gpkg (piece centers).",
        ]
    L += [
        "",
        "## M3: which gas lines carry the plumes (Carbon Mapper, all instruments)",
        "",
        "Share among plumes on gas lines against random spots on gas lines near the same plumes. Ratio above 1 = that kind "
        "of line carries plumes more often than its local share of line.",
        "",
        "| Service | Plumes | Plume share | Random share | Ratio [95%] |",
        "|---|---|---|---|---|",
    ]
    for _, r in m3s.iterrows():
        L.append(
            f"| {r['service']} | {r['plumes']:,} | {r['plume_share']:.0%} | {r['random_share']:.0%} | {fmt(r['ratio'], r['ratio_lo'], r['ratio_hi'], pct=False)} |"
        )
    L += ["", "| Diameter | Plumes | Plume share | Random share | Ratio [95%] |", "|---|---|---|---|---|"]
    for _, r in m3d.iterrows():
        L.append(
            f"| {r['diameter_class']} | {r['plumes']:,} | {r['plume_share']:.0%} | {r['random_share']:.0%} | {fmt(r['ratio'], r['ratio_lo'], r['ratio_hi'], pct=False)} |"
        )
    top = routes.head(5)
    L += [
        "",
        f"Lines with plumes: {len(routes):,}; the top 5 hold plumes on {top['pieces_with_plumes'].sum():,} different 100 m "
        "pieces (m3_routes.csv, by line id; no operator names).",
        "",
        "M4 (strip greenness at recurring pieces) waits for the D31 pixel pilot.",
        "",
        "Lines are the 2026 Railroad Commission download; plumes run 2016-2026, so a line built after a plume is still tested. "
        "Credits: Data by Carbon Mapper® (noncommercial use only); EMIT L2B: NASA JPL / LP DAAC; MAPL-EMIT: This dataset is "
        "produced by Google (CC BY 4.0); EPA GHGRP; Railroad Commission of Texas.",
    ]
    (OUT / "SUMMARY.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--refresh-facilities", action="store_true")
    main(ap.parse_args())
