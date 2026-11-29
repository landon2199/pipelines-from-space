"""Part 1: build the zones for the whole state, one ecoregion at a time (analysis plan, Section 4).

For every Railroad Commission line, as published, this:
  1. cuts the line where it crosses from one ecoregion into another, so every piece lies in exactly one ecoregion;
  2. cuts each part into pieces of up to 1 km, with IDs that never change. --version v3 (audit of Oct 21, finding 1)
     first joins the parts that meet end to end: every Railroad Commission line is stored as a MultiLineString and
     150,177 have two or more parts, most of which join into one line, so v2 (the zones of Oct 7, which the census and
     the samples use) cut many lines into short pieces only because of how they are stored. v3 also builds line_uid
     from the county file and the line's TPMS_ID (unique per file), not from its row in the file, and leaves out and
     counts lines that repeat another line after normalizing (near_dup_geometry), as exact repeats always were;
  3. adds clean labels beside the published fields (labels.py) and records where each piece sits along its line, in
     meters and in engineering stations (v3: along the line's parts joined where they meet, then one after another);
  4. draws five rings on both sides of every piece at least --min-piece meters long: 0-50, 50-100, 100-250 and
     250-500 m, and the 500-1,000 m comparison ring;
  5. cleans the rings: a ring from a to b meters keeps only ground whose nearest pipeline (any Railroad Commission
     line, any status) is at least a meters away, so the 500-1,000 m comparison ring has no pipeline within 500 m.
     In the Central Great Plains test, 48% of the comparison rings' ground was within 500 m of another line. Rings
     left too small to hold 20 pixels at 20 m (8,000 m2) are dropped and counted, and each segment records whether it
     still has a comparison ring;
  6. writes one GeoPackage per ecoregion (layers `segments` and `rings`, the rings sorted segment by segment) and a CSV
     copy of the rings for uploading to Earth Engine (zone_id and geometry only), a cleaning summary, and adds to a
     coverage table that counts everything kept and left out (kept: rings drawn; in_census: with a clean comparison
     ring, so measured in full) and a coverage summary with each share of the land pipe (pipe inside an ecoregion).

Finished ecoregions are skipped, so a stopped run picks up where it left off. --tables puts the small tables (coverage,
cleaning summaries, build record, comparison) in another folder than the GeoPackages. --compare-with <v2 zones folder>
(with --version v3) also cuts every region the v2 way, checks that this repeats the v2 zones exactly, and writes how
each v2 piece became v3 pieces: segment_map_v2_to_v3.parquet and segment_map_v3_to_v2.parquet in --out (a v2 piece
and a v3 piece are the same piece when they share both ends to 1 mm and their length to 1 cm; otherwise each names the
piece of its own line that holds its midpoint, the v3 piece's "parent" whose census record it would carry), and
coverage_old_vs_fixed.csv in --tables.

Usage:
  python build_zones.py --lines <statewide .gpkg> --ecoregions <ecoregions .gpkg> --out <folder>
                        [--only "Central Great Plains"] [--min-piece 1000] [--workers 12] [--no-clean] [--force]
                        [--version v2|v3] [--tables <folder>] [--compare-with <v2 zones folder>]
  v3 (geometry on the local disk, ZONES_V3; small tables in outputs/zones/statewide_v3):
  python zones/build_zones.py --version v3 --lines <statewide .gpkg> --ecoregions <ecoregions .gpkg>
                        --out %GEOG392_ZONES_V3% --tables <projects>/outputs/zones/statewide_v3
                        --compare-with <projects>/outputs/zones/statewide
"""

import argparse
import datetime as dt
import json
import os
import shutil
import sys
import tempfile
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import pyproj
import shapely
from shapely.ops import linemerge, substring

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "prep"))
from build_statewide_pipelines import near_duplicates  # noqa: E402
from common.rings import label, ring_name, zone_id  # noqa: E402
from labels import add_labels, station  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)
EQUAL_AREA = 6579  # NAD83(2011) Texas Centric Albers: meters, true areas
# The v3 zones' geometry lives on the local disk (Drive was nearly full on Oct 16): GEOG392_ZONES_V3, or this default.
ZONES_V3 = Path(os.environ.get("GEOG392_ZONES_V3", "").strip().strip('"') or Path.home() / ".geog392" / "zones_v3")
PIECE_M = 1000
SHORT_M = 100  # pieces under 100 m are too short to sample (draw_supplement.py)
RINGS = [(0, 50), (50, 100), (100, 250), (250, 500), (500, 1000)]  # the last is the comparison ring
BANDS_50M = [(i, i + 50) for i in range(0, 500, 50)] + [(500, 1000)]  # plan v1.6: ten 50 m bands + comparison ring
SLIVER_M2 = 1.0  # sharp bends leave zero-area slivers; Earth Engine miscounts them
MIN_ZONE_M2 = 8_000  # 20 pixels at 20 m: a cleaned ring smaller than this can't be measured


def projection_note() -> str:
    """Which NAD27 conversion PROJ uses, with its stated accuracy: 0.35 m with NOAA's NADCON5 grids. Without them PROJ
    goes through WGS 84 (rated 9 m), which differed from the grids by a median 2.1 m (maximum 4.4 m) in Texas."""
    pyproj.network.set_network_enabled(os.environ.get("PROJ_NETWORK", "").upper() == "ON")
    t = pyproj.Transformer.from_crs(4267, EQUAL_AREA, always_xy=True)
    t.transform(-98.5, 31.0)
    op = t.get_last_used_operation()
    grids = pyproj.transformer.TransformerGroup(4267, EQUAL_AREA, always_xy=True).best_available
    return (
        op.description
        + f" (PROJ's stated accuracy {op.accuracy:g} m"
        + ("" if grids else "; NADCON5 grids not installed")
        + ")"
    )


def load_lines(path: Path, ids: str = "v2") -> gpd.GeoDataFrame:
    """The statewide lines in EQUAL_AREA, with clean labels and a line_uid.

    ids="v2" (the zones of Oct 7, which the census and the samples use): the county file and the line's position in it,
    stable only for this download. ids="v3": the county file and the Railroad Commission's TPMS_ID ("043-6720370"),
    which is unique per file and stays with the line; the v2 ID is kept beside it (line_uid_v2), and lines that repeat
    another's geometry after normalizing are flagged (near_dup_geometry) when the file does not flag them already."""
    lines = pyogrio.read_dataframe(path, layer="pipelines")
    order = lines.groupby("source_file").cumcount()
    county = lines["source_file"].str.extract(r"pipeline(\w+)\.zip", expand=False)
    by_order = county + "-" + order.astype(str).str.zfill(6)  # file and position: stable for this download
    if ids == "v3":
        twice = lines.duplicated(["source_file", "TPMS_ID"], keep=False)
        if twice.any() or lines["TPMS_ID"].isna().any():
            raise ValueError(
                f"(source_file, TPMS_ID) is not a key of {path}: {int(twice.sum()):,} rows repeat a pair, "
                f"{int(lines['TPMS_ID'].isna().sum()):,} have no TPMS_ID"
            )
        lines["line_uid"] = county + "-" + lines["TPMS_ID"].astype("int64").astype(str)
        lines["line_uid_v2"] = by_order
        if "near_dup_geometry" not in lines:
            lines["near_dup_geometry"] = near_duplicates(lines.geometry, lines["dup_geometry"])
    elif ids == "v2":
        lines["line_uid"] = by_order
    else:
        raise ValueError(f"ids must be 'v2' or 'v3', not {ids!r}")
    lines = add_labels(lines).to_crs(EQUAL_AREA)
    lines["line_km"] = lines.length / 1000
    return lines


def cut(part, length: float = PIECE_M):
    """Cut one line part into pieces of `length` meters; the last piece is shorter. Returns (start_m, piece) pairs."""
    total = part.length
    if total <= length:
        return [(0.0, part)]
    return [
        (k * length, substring(part, k * length, min((k + 1) * length, total)))
        for k in range(int(np.ceil(total / length)))
    ]


def _route(original):
    """A line's route, for positions along it: its parts joined where they meet end to end, then one after another,
    with where each starts along the route (meters)."""
    route = shapely.get_parts(shapely.line_merge(original))
    return route, np.concatenate([[0.0], np.cumsum(shapely.length(route))[:-1]])


def _runs(clipped):
    """The parts of a clipped line, joined where they meet end to end (v3): a line stored in several touching parts is
    cut as one line, so its pieces are full 1 km pieces. Runs under 1 m are dropped, as v2 dropped parts under 1 m."""
    parts = shapely.get_parts(clipped)
    parts = parts[shapely.get_type_id(parts) == 1]  # LineStrings (an intersection can add points)
    if len(parts) > 1:
        parts = shapely.get_parts(shapely.line_merge(shapely.multilinestrings(parts)))
    return parts[shapely.length(parts) >= 1]


def _place(run, route, starts):
    """Where a run starts along its line's route (meters), with the run turned, if need be, to go the route's way."""
    j = int(np.argmin(shapely.distance(route, run.interpolate(0.5, normalized=True))))  # the route part it lies on
    a = route[j].project(shapely.Point(run.coords[0]))
    if route[j].project(run.interpolate(min(1.0, run.length / 2))) < a:
        run = shapely.reverse(run)
        a = route[j].project(shapely.Point(run.coords[0]))
    return float(starts[j] + a), run


def segments_for(lines: gpd.GeoDataFrame, region, method: str = "v2", uid: str = "line_uid") -> gpd.GeoDataFrame:
    """Every piece of every line inside one ecoregion, with its position along the original line.

    method="v2" (the zones of Oct 7): each part of the clipped line is cut on its own, and positions are along the line
    only when its parts join into one line (otherwise every part starts at 0). method="v3": the clipped parts are first
    joined where they meet end to end, then cut, with positions along the route (_route). uid names the column the
    segment IDs are built from (line_uid_v2 repeats the v2 IDs from v3 lines)."""
    poly = region.geometry
    idx = lines.sindex.query(poly, predicate="intersects")
    sub = lines.iloc[idx]
    originals = np.asarray(sub.geometry.array)
    clipped = shapely.intersection(originals, poly)
    rows, attrs = [], sub.drop(columns="geometry").to_dict("records")
    for a, original, geom in zip(attrs, originals, clipped):
        if method == "v3":
            runs = _runs(geom)
            if not len(runs):
                continue
            route, starts = _route(original)
            placed = sorted((_place(r, route, starts) for r in runs), key=lambda t: t[0])
        else:
            parts = [g for g in shapely.get_parts(geom) if g.geom_type == "LineString" and g.length >= 1]
            if not parts:
                continue
            merged = linemerge(original) if original.geom_type == "MultiLineString" else original
            whole = merged if merged.geom_type == "LineString" else None
            parts = sorted(parts, key=lambda g: whole.project(shapely.Point(g.coords[0])) if whole else 0)
            placed = [(whole.project(shapely.Point(g.coords[0])) if whole is not None else 0.0, g) for g in parts]
        for p, (offset, part) in enumerate(placed):
            for k, (start, piece) in enumerate(cut(part)):
                if piece.length < 1:
                    continue
                rows.append(
                    {
                        **a,
                        "segment_id": f"{a[uid]}-{region.us_l3code}-{p}-{k}",
                        "ecoregion_code": region.us_l3code,
                        "ecoregion": region.us_l3name,
                        "piece_m": piece.length,
                        "start_m": offset + start,
                        "end_m": offset + start + piece.length,
                        "geometry": piece,
                    }
                )
    if not rows:  # an ecoregion with no pipelines in Texas
        return gpd.GeoDataFrame({"geometry": []}, geometry="geometry", crs=lines.crs)
    seg = gpd.GeoDataFrame(rows, crs=lines.crs)
    if len(seg):
        seg["start_station"], seg["end_station"] = station(seg["start_m"]), station(seg["end_m"])
    return seg


def _piece_key(seg: gpd.GeoDataFrame) -> pd.Series:
    """A piece's identity for comparing two builds: its line (v2 ID), both ends to 1 mm in either order, length to 1 cm."""
    g = np.asarray(seg.geometry.array)
    a, b = (
        np.array([f"{x:.3f},{y:.3f}" for x, y in shapely.get_coordinates(shapely.get_point(g, i))], dtype=object)
        for i in (0, -1)
    )
    lo, hi = np.where(a < b, a, b), np.where(a < b, b, a)
    line = seg["line_uid_v2"].astype(str).to_numpy(dtype=object)
    return pd.Series(
        [f"{u}|{p}|{q}|{m:.2f}" for u, p, q, m in zip(line, lo, hi, seg["piece_m"].to_numpy())],
        index=seg.index,
        dtype=object,
    )


def _holder(points, point_line, pieces, piece_line) -> np.ndarray:
    """For each point, the index of a piece of the same line within 1 cm of it (-1 if none)."""
    out = np.full(len(points), -1)
    if not len(points) or not len(pieces):
        return out
    i, j = shapely.STRtree(pieces).query(points, predicate="dwithin", distance=0.01)
    same = point_line[i] == piece_line[j]
    i, j = i[same], j[same]
    first = np.unique(i, return_index=True)[1]
    out[i[first]] = j[first]
    return out


def compare_pieces(old: gpd.GeoDataFrame, new: gpd.GeoDataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """How one region's v2 pieces (old, cut the v2 way, with v2 IDs) became v3 pieces (new, carrying line_uid_v2).
    Returns (v2 -> v3, v3 -> v2): each piece's ID, the ID of the other build's piece of the same line that holds its
    midpoint (empty when its line is not in the other build) and whether that is the very same piece."""
    ko, kn = _piece_key(old), _piece_key(new)
    same = set(ko) & set(kn)
    lo, ln = old["line_uid_v2"].astype(str).to_numpy(), new["line_uid_v2"].astype(str).to_numpy()
    go, gn = np.asarray(old.geometry.array), np.asarray(new.geometry.array)
    in_new = _holder(shapely.line_interpolate_point(go, 0.5, normalized=True), lo, gn, ln)
    in_old = _holder(shapely.line_interpolate_point(gn, 0.5, normalized=True), ln, go, lo)
    sid_o, sid_n = old["segment_id"].to_numpy(dtype=object), new["segment_id"].to_numpy(dtype=object)
    v2 = pd.DataFrame(
        {
            "segment_id_v2": sid_o,
            "segment_id_v3": np.where(in_new >= 0, sid_n[in_new], None),
            "same_piece": ko.isin(same).to_numpy(),
        }
    )
    v3 = pd.DataFrame(
        {
            "segment_id_v3": sid_n,
            "parent_v2": np.where(in_old >= 0, sid_o[in_old], None),
            "same_piece": kn.isin(same).to_numpy(),
        }
    )
    return v2, v3


def full_and_short(seg: pd.DataFrame, min_piece: float = PIECE_M) -> dict:
    """Pieces and km: full (at least min_piece, so measured), short (under it), and under SHORT_M."""
    full = seg["piece_m"] >= min_piece - 1e-6
    tiny = seg["piece_m"] < SHORT_M
    km = seg["piece_m"] / 1000
    return {
        "pieces": len(seg),
        "km": km.sum(),
        "full_pieces": int(full.sum()),
        "full_km": km[full].sum(),
        "short_pieces": int((~full).sum()),
        "short_km": km[~full].sum(),
        "under_100m_pieces": int(tiny.sum()),
        "under_100m_km": km[tiny].sum(),
    }


def rings_for(seg: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Five rings on both sides of every piece, built for all pieces at once, slivers removed."""
    g = np.asarray(seg.geometry.array)
    out = []
    for inner, outer in RINGS:
        band = shapely.buffer(g, outer, cap_style="flat")
        if inner > 0:
            band = shapely.difference(band, shapely.buffer(g, inner, cap_style="flat"))
        parts, which = shapely.get_parts(band, return_index=True)
        keep = (shapely.get_type_id(parts) == 3) & (shapely.area(parts) >= SLIVER_M2)
        polys = np.full(len(g), None, dtype=object)
        if keep.any():
            built = shapely.multipolygons(parts[keep], indices=which[keep])
            polys[: len(built)] = built
        ring = gpd.GeoDataFrame(
            {
                "segment_id": seg["segment_id"].values,
                "ring": label(ring_name(inner, outer)),
                "inner_m": inner,
                "outer_m": outer,
                "comparison": outer == RINGS[-1][1],
            },
            geometry=polys,
            crs=seg.crs,
        )
        out.append(ring)
    rings = pd.concat(out, ignore_index=True)
    rings = rings[rings.geometry.notna() & ~rings.geometry.is_empty]
    rings.insert(
        0, "zone_id", zone_id(rings["segment_id"], rings["inner_m"].astype(str) + "-" + rings["outer_m"].astype(str))
    )
    rings["area_m2"] = rings.area
    return gpd.GeoDataFrame(rings, geometry="geometry", crs=seg.crs)


_LINES = _TREE = None


def _start_worker(lines_wkb):
    global _LINES, _TREE
    _LINES = shapely.from_wkb(lines_wkb)
    _TREE = shapely.STRtree(_LINES)


def _clean_chunk(job):
    """Cut out of each ring the ground closer to any pipeline than the ring's inner edge."""
    rings_wkb, inner = job
    out = []
    for g, d in zip(shapely.from_wkb(rings_wkb), inner):
        near = _TREE.query(g, predicate="dwithin", distance=d)
        if len(near):
            g = shapely.difference(g, shapely.union_all(shapely.buffer(_LINES[near], d)))
        parts = shapely.get_parts(g)
        parts = parts[(shapely.get_type_id(parts) == 3) & (shapely.area(parts) >= SLIVER_M2)]
        out.append(shapely.multipolygons(parts) if len(parts) else None)
    return shapely.to_wkb(np.array(out, dtype=object))


def clean_rings(rings: gpd.GeoDataFrame, lines: gpd.GeoDataFrame, workers: int):
    """Keep only ground whose nearest pipeline is at least the ring's inner distance away. The 0-50 m ring is unchanged.

    Every line counts as a pipeline here, in service or abandoned, measured or too short to measure, because each has
    its own right-of-way. Returns the rings that can still be measured and a per-band summary.
    """
    inner = rings["inner_m"].to_numpy()
    geoms = np.asarray(rings.geometry.array).copy()
    todo = np.flatnonzero(inner > 0)
    if len(todo):
        reach = shapely.box(*rings.total_bounds).buffer(max(i for i, _ in RINGS))
        near = np.asarray(lines.geometry.array)[lines.sindex.query(reach, predicate="intersects")]
        chunks = np.array_split(todo, max(1, len(todo) // 1500))
        jobs = [(shapely.to_wkb(geoms[c]), inner[c]) for c in chunks]
        with ProcessPoolExecutor(workers, initializer=_start_worker, initargs=(shapely.to_wkb(near),)) as pool:
            for c, wkb in zip(chunks, pool.map(_clean_chunk, jobs)):
                geoms[c] = shapely.from_wkb(wkb)
    out = rings.copy()
    out["full_area_m2"] = out["area_m2"]
    out = out.set_geometry(gpd.GeoSeries(geoms, index=out.index, crs=rings.crs))
    out["area_m2"] = out.geometry.area.fillna(0)
    out["kept_share"] = out["area_m2"] / out["full_area_m2"]
    usable = out["area_m2"] >= MIN_ZONE_M2
    summary = (
        out.groupby("ring", sort=False)
        .agg(
            rings=("zone_id", "size"),
            kept=("area_m2", lambda a: int((a >= MIN_ZONE_M2).sum())),
            mean_kept_share=("kept_share", "mean"),
        )
        .reset_index()
    )
    return out[usable].copy(), summary


def no_rings(crs) -> gpd.GeoDataFrame:
    """An empty ring table with the usual columns, for a region where no piece is long enough to measure."""
    cols = {"zone_id": [], "segment_id": [], "ring": [], "inner_m": [], "outer_m": [], "comparison": [], "area_m2": []}
    return gpd.GeoDataFrame(cols, geometry=[], crs=crs).astype({"inner_m": float, "outer_m": float, "comparison": bool})


def write_region(seg, rings, folder: Path, name: str):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "ee_upload").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        local = Path(tmp) / f"{name}.gpkg"
        seg.to_file(local, layer="segments", driver="GPKG")
        rings.to_file(local, layer="rings", driver="GPKG")  # a second layer in the same GeoPackage
        csv = Path(tmp) / f"{name}_rings.csv"
        wkt = shapely.to_wkt(np.asarray(rings.to_crs(4326).geometry.array), rounding_precision=6)
        pd.DataFrame({"zone_id": rings["zone_id"].values, "WKT": wkt}).to_csv(csv, index=False)
        shutil.copy(local, folder / local.name)
        shutil.copy(csv, folder / "ee_upload" / csv.name)


def slug(name: str) -> str:
    return name.lower().replace("/", "_").replace(" ", "_")


KEYS = ["commodity_group", "diameter_class", "status", "location_accuracy"]
CENSUS_REASON = "measured in full: a clean comparison ring (the census)"
OFF_LAND = (
    "offshore or outside Texas ecoregions",
    "exact duplicate of another line's geometry",
    "near duplicate of another line's geometry (the same after normalizing, to 1e-6 degree)",
)


def coverage_rows(seg: pd.DataFrame, region: str, min_piece: float) -> list[dict]:
    """One region's coverage records: kept (rings drawn), in_census (a clean comparison ring, so measured in full; a kept
    piece without one is measured only in the supplement's sample) and the reason for anything less."""
    has_comp = (seg["has_comparison"] if "has_comparison" in seg else seg["has_zones"]).astype(bool)
    status = np.select(
        [~seg["has_zones"] & (seg["piece_m"] < SHORT_M), ~seg["has_zones"], ~has_comp],
        [
            f"piece shorter than {SHORT_M} m",
            f"piece {SHORT_M} m to {min_piece:.0f} m long",
            "measured, but no clean comparison ground (another pipeline within 500 m)",
        ],
        "",
    )
    rows = []
    for (kept, why), part in seg.groupby([seg["has_zones"].to_numpy(), status]):
        for keys, grp in part.groupby(KEYS, dropna=False):
            rows.append(
                {
                    "ecoregion": region,
                    "kept": bool(kept),
                    "in_census": bool(kept) and why == "",
                    "reason": why,
                    "commodity_group": keys[0],
                    "diameter_class": keys[1],
                    "status": keys[2],
                    "location_accuracy": keys[3],
                    "pieces": len(grp),
                    "lines": grp["line_uid"].nunique(),
                    "km": grp["piece_m"].sum() / 1000,
                }
            )
    return rows


def left_out_rows(lines: pd.DataFrame, region: str, why: str, km=None) -> list[dict]:
    """Coverage records for whole lines left out (offshore, repeated), by the coverage keys."""
    km = lines["line_km"] if km is None else km
    return [
        {
            "ecoregion": region,
            "kept": False,
            "in_census": False,
            "reason": why,
            "commodity_group": keys[0],
            "diameter_class": keys[1],
            "status": keys[2],
            "location_accuracy": keys[3],
            "pieces": 0,
            "lines": len(grp),
            "km": float(km.loc[grp.index].sum()),
        }
        for keys, grp in lines.groupby(KEYS, dropna=False)
    ]


def coverage_summary(cov: pd.DataFrame) -> pd.DataFrame:
    """Kept and left out by reason, each with its share of the land pipe: every piece inside an ecoregion (577,763 km in
    v2). Lines offshore or outside the ecoregions and repeated lines are counted but are not land pipe."""
    on_land = ~cov["reason"].isin(OFF_LAND)
    land_km = cov.loc[on_land, "km"].sum()
    s = (
        cov.assign(reason=cov["reason"].replace("", CENSUS_REASON))
        .groupby(["kept", "in_census", "reason"], sort=False)
        .agg(pieces=("pieces", "sum"), km=("km", "sum"))
        .reset_index()
    )
    s["share_of_land_pipe"] = np.where(s["reason"].isin(OFF_LAND), np.nan, s["km"] / land_km)
    first = {CENSUS_REASON: 0, "measured, but no clean comparison ground (another pipeline within 500 m)": 1}
    s = (
        s.assign(o=s["reason"].map(first).fillna(2) + 10 * s["reason"].isin(OFF_LAND))
        .sort_values(["o", "reason"])
        .drop(columns="o")
    )
    land = pd.DataFrame(
        [
            {
                "kept": None,
                "in_census": None,
                "reason": "land pipe (every piece inside an ecoregion)",
                "pieces": int(cov.loc[on_land, "pieces"].sum()),
                "km": land_km,
                "share_of_land_pipe": 1.0,
            }
        ]
    )
    return pd.concat([s, land], ignore_index=True)


def compare_region(seg: gpd.GeoDataFrame, every: gpd.GeoDataFrame, region, name: str, a):
    """v2 against v3 in one region. Cuts the region the v2 way again (every line but exact repeats, v2 IDs), checks
    that this repeats the v2 zones in a.compare_with, and maps pieces between the builds (compare_pieces). Returns the
    region's row of coverage_old_vs_fixed.csv and its two maps."""
    old = segments_for(every, region, "v2", uid="line_uid_v2")
    v2 = pyogrio.read_dataframe(
        a.compare_with / f"{name}.gpkg",
        layer="segments",
        read_geometry=False,
        columns=["segment_id", "has_zones", "has_comparison", "piece_m"],
    )
    if not v2["segment_id"].is_unique:
        raise ValueError(f"{name}: segment IDs repeat in the v2 zones")
    repeats = len(old) == len(v2) and set(old["segment_id"]) == set(v2["segment_id"])
    if not repeats:
        print(
            f"  WARNING {name}: the v2 cut here gives {len(old):,} pieces, the v2 zones hold {len(v2):,} "
            f"({len(set(old['segment_id']) ^ set(v2['segment_id'])):,} IDs in only one)",
            flush=True,
        )
    census_v2 = (
        old["segment_id"].map(v2.set_index("segment_id")["has_comparison"]).fillna(False).astype(bool).to_numpy()
    )
    m2, m3 = compare_pieces(old, seg)
    census_v3 = seg.set_index("segment_id")["has_comparison"].astype(bool)
    m2["in_census_v2"] = census_v2
    m2["in_census_v3"] = m2["segment_id_v3"].map(census_v3).fillna(False).astype(bool)
    m2["line_left_out_v3"] = old["near_dup_geometry"].astype(bool).to_numpy()
    m3["in_census_v3"] = census_v3.to_numpy()
    m3["parent_in_census_v2"] = (
        m3["parent_v2"].map(pd.Series(census_v2, index=old["segment_id"].to_numpy())).fillna(False).astype(bool)
    )
    m2.insert(0, "ecoregion_code", region.us_l3code)
    m3.insert(0, "ecoregion_code", region.us_l3code)
    o, n = full_and_short(old, a.min_piece), full_and_short(seg, a.min_piece)
    km_o, km_n = old["piece_m"].to_numpy() / 1000, seg["piece_m"].to_numpy() / 1000
    full_o = old["piece_m"].to_numpy() >= a.min_piece - 1e-6
    c3, same2, gone = m3["in_census_v3"].to_numpy(), m2["same_piece"].to_numpy(), m2["line_left_out_v3"].to_numpy()
    row = {
        "ecoregion": region.us_l3name,
        **{f"v2_{k}": v for k, v in o.items()},
        **{f"v3_{k}": v for k, v in n.items()},
        "v2_with_comparison": int(census_v2.sum()),
        "v2_with_comparison_km": km_o[census_v2].sum(),
        "v2_measured_no_comparison": int((full_o & ~census_v2).sum()),
        "v3_with_comparison": int(c3.sum()),
        "v3_with_comparison_km": km_n[c3].sum(),
        "v3_measured_no_comparison": int((seg["has_zones"].to_numpy(dtype=bool) & ~c3).sum()),
        "v2_census_same_piece": int((census_v2 & same2).sum()),
        "v2_census_changed": int((census_v2 & ~same2 & ~gone).sum()),
        "v2_census_line_left_out": int((census_v2 & gone).sum()),
        "v3_census_same_piece": int((c3 & m3["same_piece"].to_numpy()).sum()),
        "v3_census_new_or_changed": int((c3 & ~m3["same_piece"].to_numpy()).sum()),
        "v2_pieces_unmapped": int((m2["segment_id_v3"].isna().to_numpy() & ~gone).sum()),
        "repeats_v2_zones": bool(repeats),
    }
    return row, m2, m3


def old_vs_fixed(rows: list[dict]) -> pd.DataFrame:
    """coverage_old_vs_fixed.csv: per ecoregion and statewide, v2 against v3, with shares of the v2 land pipe."""
    t = pd.DataFrame(rows)
    total = t.drop(columns=["ecoregion", "repeats_v2_zones"]).sum().to_dict()
    t = pd.concat(
        [t, pd.DataFrame([{"ecoregion": "Statewide", **total, "repeats_v2_zones": bool(t["repeats_v2_zones"].all())}])],
        ignore_index=True,
    )
    for v in ("v2", "v3"):
        t[f"{v}_full_share_of_land_pipe"] = t[f"{v}_full_km"] / t["v2_km"]
        t[f"{v}_census_share_of_land_pipe"] = t[f"{v}_with_comparison_km"] / t["v2_km"]
    t["full_km_change"] = t["v3_full_km"] / t["v2_full_km"] - 1
    t["census_segments_change"] = t["v3_with_comparison"] / t["v2_with_comparison"] - 1
    t["v2_census_changed_share"] = (t["v2_census_changed"] + t["v2_census_line_left_out"]) / t["v2_with_comparison"]
    return t


def main(a):
    global RINGS
    if a.bands == "50m":
        RINGS = BANDS_50M
    t0 = time.time()
    a.tables = a.tables or a.out
    for folder in (a.out, a.tables):
        folder.mkdir(parents=True, exist_ok=True)
    if a.compare_with and a.version != "v3":
        raise SystemExit("--compare-with compares a v3 build with the v2 zones: add --version v3")
    note = projection_note()
    print("projection:", note, flush=True)
    lines = load_lines(a.lines, a.version)
    eco = gpd.read_file(a.ecoregions).to_crs(EQUAL_AREA)
    if a.only:
        eco = eco[eco["us_l3name"].isin(a.only)]
        if eco.empty:
            raise SystemExit(f"no ecoregion named {a.only}")

    def in_regions(d):  # a partial run counts only the repeats in its regions
        return d.iloc[d.sindex.query(eco.union_all(), predicate="intersects")] if a.only and len(d) else d

    dupes = in_regions(lines[lines["dup_geometry"]])
    every = lines[~lines["dup_geometry"]]  # every line is a pipeline when the rings are cleaned
    near_dup = every["near_dup_geometry"].astype(bool) if a.version == "v3" else pd.Series(False, index=every.index)
    near = in_regions(every[near_dup])
    lines = every[~near_dup]  # the lines cut into pieces (v3: near repeats left out)
    print(
        f"{len(lines):,} lines cut into pieces; left out and counted: {len(dupes):,} exact and {len(near):,} near "
        f"repeats of another line ({a.version})",
        flush=True,
    )
    covered = pd.Series(0.0, index=lines["line_uid"].values)
    records, compared, maps2, maps3 = [], [], [], []
    for region in eco.itertuples():
        name = f"{region.us_l3code}_{slug(region.us_l3name)}"
        done = a.out / f"{name}.gpkg"
        if done.exists() and not a.force:
            seg = pyogrio.read_dataframe(done, layer="segments", read_geometry=bool(a.compare_with))
            print(f"{region.us_l3name}: already built, skipped (use --force to rebuild)", flush=True)
        else:
            t = time.time()
            seg = segments_for(lines, region, a.version)
            if seg.empty:
                print(f"{region.us_l3name}: no pipelines, nothing to build", flush=True)
                continue
            measured = seg[seg["piece_m"] >= a.min_piece - 1e-6]
            rings = rings_for(measured) if len(measured) else no_rings(seg.crs)
            seg["has_zones"] = seg["piece_m"] >= a.min_piece - 1e-6
            if len(rings) and not a.no_clean:
                rings, summary = clean_rings(rings, every, a.workers)
                summary.insert(0, "ecoregion", region.us_l3name)
                summary.to_csv(a.tables / f"{name}_cleaning.csv", index=False)
            elif a.no_clean:  # rings as drawn keep all their ground
                rings["full_area_m2"], rings["kept_share"] = rings["area_m2"], 1.0
            comp = (
                rings.loc[rings["comparison"], ["segment_id", "kept_share"]]
                if len(rings)
                else pd.DataFrame(columns=["segment_id", "kept_share"])
            )
            seg["has_comparison"] = seg["has_zones"] & seg["segment_id"].isin(comp["segment_id"])
            seg["comparison_kept_share"] = (
                seg["segment_id"].map(comp.set_index("segment_id")["kept_share"]) if "kept_share" in comp else np.nan
            )
            if len(rings):
                rings = rings.sort_values(
                    ["segment_id", "inner_m"], kind="stable"
                )  # upload pieces then hold whole segments
            write_region(seg, rings, a.out, name)
            print(
                f"{region.us_l3name}: {seg['line_uid'].nunique():,} lines, {len(seg):,} pieces, "
                f"{int(seg['has_zones'].sum()):,} measured ({int(seg['has_comparison'].sum()):,} with a {'' if a.no_clean else 'clean '}comparison ring), "
                f"{len(rings):,} rings ({time.time() - t:,.0f} s)",
                flush=True,
            )
        km = seg.groupby("line_uid")["piece_m"].sum() / 1000
        covered = covered.add(km, fill_value=0)
        records += coverage_rows(seg, region.us_l3name, a.min_piece)
        if a.compare_with:
            t = time.time()
            row, m2, m3 = compare_region(seg, every, region, name, a)
            compared.append(row)
            maps2.append(m2)
            maps3.append(m3)
            print(
                f"  v2 {row['v2_full_pieces']:,} full pieces ({row['v2_full_km']:,.0f} km), {row['v2_with_comparison']:,} "
                f"in the census -> v3 {row['v3_full_pieces']:,} ({row['v3_full_km']:,.0f} km), {row['v3_with_comparison']:,}; "
                f"v2 census pieces changed {row['v2_census_changed']:,}, left out {row['v2_census_line_left_out']:,} "
                f"({time.time() - t:,.0f} s)",
                flush=True,
            )
    if not a.only:  # statewide: whatever no ecoregion covered is offshore or outside Texas's ecoregions
        outside = (lines.set_index("line_uid")["line_km"] - covered.reindex(lines["line_uid"]).fillna(0).values).clip(
            lower=0
        )
        records += left_out_rows(
            lines.set_index("line_uid").loc[outside[outside > 0.001].index], "(none)", OFF_LAND[0], outside
        )
    records += left_out_rows(dupes, "(any)", OFF_LAND[1])
    records += left_out_rows(near, "(any)", OFF_LAND[2])
    cov = pd.DataFrame(records)
    tag = "_".join(slug(n) for n in a.only) if a.only else "statewide"
    cov.to_csv(a.tables / f"coverage_{tag}.csv", index=False)
    summ = coverage_summary(cov)
    summ.to_csv(a.tables / f"coverage_summary_{tag}.csv", index=False)
    if compared:
        sfx = "" if not a.only else f"_{tag}"
        old_vs_fixed(compared).to_csv(a.tables / f"coverage_old_vs_fixed{sfx}.csv", index=False)
        pd.concat(maps2, ignore_index=True).to_parquet(a.out / f"segment_map_v2_to_v3{sfx}.parquet", index=False)
        pd.concat(maps3, ignore_index=True).to_parquet(a.out / f"segment_map_v3_to_v2{sfx}.parquet", index=False)
    meta = {
        "built": dt.datetime.now().isoformat(timespec="seconds"),
        "lines_file": str(a.lines),
        "projection": note,
        "version": a.version,
        "line_uid": "county file + TPMS_ID" if a.version == "v3" else "county file + row in the file",
        "cut": "parts joined where they meet, then cut" if a.version == "v3" else "each part cut on its own",
        "zones_folder": str(a.out),
        "exact_repeats_left_out": int(len(dupes)),
        "near_repeats_left_out": int(len(near)),
        "min_piece_m": a.min_piece,
        "rings_m": RINGS,
        "clean_rings": not a.no_clean,
        "min_zone_m2": MIN_ZONE_M2,
        "ecoregions": eco["us_l3name"].tolist(),
        "seconds": round(time.time() - t0),
    }
    (a.tables / f"build_{tag}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    land = summ.iloc[-1]
    print(f"coverage of {land['km']:,.0f} km of land pipe -> {a.tables / f'coverage_summary_{tag}.csv'}")
    for r in summ.iloc[:-1].itertuples():
        share = "" if np.isnan(r.share_of_land_pipe) else f" ({r.share_of_land_pipe:.1%} of land pipe)"
        print(f"  {r.reason}: {r.km:,.0f} km in {int(r.pieces):,} pieces{share}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--lines", type=Path, required=True)
    ap.add_argument("--ecoregions", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--only", nargs="*", help="ecoregion names to build (default: all)")
    ap.add_argument("--min-piece", type=float, default=PIECE_M, help="shortest piece that gets rings, in meters")
    ap.add_argument(
        "--bands",
        choices=["rings", "50m"],
        default="rings",
        help="rings: 0-50, 50-100, 100-250, 250-500 m (v1.5); 50m: ten 50 m bands (v1.6); both add 500-1,000 m",
    )
    ap.add_argument(
        "--workers", type=int, default=max(1, min(12, (os.cpu_count() or 2) - 2)), help="processes for cleaning"
    )
    ap.add_argument("--no-clean", action="store_true", help="keep the rings as drawn (the design before 2026-10-06)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument(
        "--version",
        choices=["v2", "v3"],
        default="v2",
        help="v2: the zones of Oct 7 (row-order IDs, parts cut one by one); v3: TPMS_ID IDs, parts joined first",
    )
    ap.add_argument("--tables", type=Path, help="folder for the small tables (default: --out)")
    ap.add_argument("--compare-with", type=Path, help="the v2 zones folder to compare a v3 build with (read only)")
    main(ap.parse_args())
