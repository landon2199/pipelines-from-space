"""People analysis, step 3 (Nov 20, 2026): flood zones, homes, people and schools near the measured pipe.

Parts:
  flood   FEMA National Flood Hazard Layer class at each measured segment's midpoint (flood_TX.gpkg, see FLOOD below: sfha =
          1% annual chance zones A/AE/AH/AO/VE, fw = floodway, x500 = 0.2%, min = minimal, none = no FEMA map there).
          Tiles of 0.25 degrees, 4 workers. Writes segment_flood.parquet.
  blocks  2020 census blocks (TIGER/Line tl_2020_48_tabblock20, POP20 and HOUSING20): people and homes within 250 m of
          each measured segment (area-weighted: a block's count times the share of its area inside the 250 m band),
          and statewide within 250 m of any measured pipe (each block once, the union of the bands). Writes
          segment_homes.parquet and homes_statewide.csv.
  sites   Schools (NCES EDGE public school locations 2023-24) and reported spills (PHMSA, since 2010): people and homes
          within 250 m and 1 km, distance to the nearest school; lasting hot spots (emerging_hot_spots_2026-11-18,
          hot_most) with homes and schools nearby. Writes sites_*.csv.
Usage: python people_homes.py flood|blocks|sites
"""

import os
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import config  # noqa: E402

try:
    import memguard  # noqa: E402,F401  (optional local memory guard; not needed to run)
except ImportError:
    memguard = None

OUT = config.R / "people_2026-11-20"
OUT.mkdir(parents=True, exist_ok=True)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import geopandas as gpd  # noqa: E402
import pyogrio  # noqa: E402
import shapely  # noqa: E402

PROJ = config.P
S = PROJ / "outputs" / "zones" / "statewide"
EPR = PROJ / "outputs" / "results" / "every_pipeline_record"
# FEMA National Flood Hazard Layer for Texas as one GeoPackage; prepared outside this repo
FLOOD = Path(os.environ.get("GEOG392_FLOOD", PROJ / "data" / "flood" / "flood_TX.gpkg"))
BLOCKS = Path(os.environ.get("GEOG392_BLOCKS", PROJ / "data" / "census" / "tl_2020_48_tabblock20.zip"))
SCHOOLS = (
    PROJ
    / "data"
    / "schools"
    / "EDGE_GEOCODE_PUBLICSCH_2324.zip"
    / "EDGE_GEOCODE_PUBLICSCH_2324"
    / "Shapefiles_SCH"
    / "EDGE_GEOCODE_PUBLICSCH_2324.shp"
)
SPILLS = PROJ / "data" / "statewide" / "spills_right_of_way_since_2010.gpkg"
EHSA = PROJ / "outputs" / "results" / "emerging_hot_spots_2026-11-18" / "ehsa_segments.csv"
CRS = 6579  # NAD83(2011) Texas Centric Albers Equal Area, metres (the zones' own)
TILE = 0.25
RANK = {"fw": 0, "sfha": 1, "levee": 2, "x500": 3, "min": 4, "other": 5}


def segments() -> gpd.GeoDataFrame:
    ids = set(pd.read_parquet(EPR / "segment_spring.parquet", columns=["segment_id"])["segment_id"])
    parts = []
    for f in sorted(S.glob("[0-9][0-9]_*.gpkg")):
        g = pyogrio.read_dataframe(f, layer="segments", columns=["segment_id"], where="has_comparison = 1")
        parts.append(g[g["segment_id"].isin(ids)])
    return gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), crs=parts[0].crs).drop_duplicates("segment_id")


# ---- flood ---------------------------------------------------------------------------------------------------
def flood_tile(args):
    key, pts = args
    x0, y0 = key[0] * TILE, key[1] * TILE
    f = pyogrio.read_dataframe(FLOOD, layer="flood", bbox=(x0, y0, x0 + TILE, y0 + TILE), columns=["cls", "zone"])
    if f.empty:
        return pd.DataFrame({"segment_id": pts["segment_id"], "cls": "none", "zone": ""})
    j = gpd.sjoin(pts, f, predicate="within", how="left")
    j["rank"] = j["cls"].map(RANK).fillna(9)
    j = j.sort_values("rank").drop_duplicates("segment_id")  # overlapping polygons: the wettest class wins
    j["cls"] = j["cls"].fillna("none")
    return pd.DataFrame(j[["segment_id", "cls", "zone"]]).fillna({"zone": ""})


def flood():
    g = segments()
    pts = gpd.GeoDataFrame(g[["segment_id"]], geometry=g.geometry.representative_point(), crs=g.crs).to_crs(4326)
    pts["tx"], pts["ty"] = np.floor(pts.geometry.x / TILE).astype(int), np.floor(pts.geometry.y / TILE).astype(int)
    jobs = [(k, p.drop(columns=["tx", "ty"])) for k, p in pts.groupby(["tx", "ty"])]
    with Pool(4) as pool:
        res = pool.map(flood_tile, jobs, chunksize=4)
    out = pd.concat(res, ignore_index=True)
    out.to_parquet(OUT / "segment_flood.parquet", index=False)
    print(out["cls"].value_counts(), flush=True)


# ---- blocks --------------------------------------------------------------------------------------------------
def read_blocks() -> gpd.GeoDataFrame:
    b = pyogrio.read_dataframe(
        "/vsizip/" + str(BLOCKS).replace("\\", "/"), columns=["GEOID20", "POP20", "HOUSING20", "ALAND20"]
    )
    b = b.to_crs(CRS)
    b["area"] = b.geometry.area
    return b[(b["POP20"] > 0) | (b["HOUSING20"] > 0)].reset_index(drop=True)


def area_share(blocks: gpd.GeoDataFrame, zones: gpd.GeoDataFrame, key: str) -> pd.DataFrame:
    """People and homes inside each zone, area-weighted, in chunks of candidate pairs."""
    bi, zi = shapely.STRtree(blocks.geometry.values).query(zones.geometry.values, predicate="intersects")[::-1]
    rows = []
    for s in range(0, len(bi), 200_000):
        b_, z_ = bi[s : s + 200_000], zi[s : s + 200_000]
        a = shapely.area(shapely.intersection(blocks.geometry.values[b_], zones.geometry.values[z_]))
        sh = np.clip(a / blocks["area"].to_numpy()[b_], 0, 1)
        rows.append(
            pd.DataFrame(
                {
                    key: zones[key].to_numpy()[z_],
                    "pop": sh * blocks["POP20"].to_numpy()[b_],
                    "homes": sh * blocks["HOUSING20"].to_numpy()[b_],
                    "blocks_any": (blocks["HOUSING20"].to_numpy()[b_] > 0).astype(int),
                }
            )
        )
    r = pd.concat(rows).groupby(key, as_index=False).sum()
    return zones[[key]].merge(r, on=key, how="left").fillna(0)


def blocks():
    b = read_blocks()
    print(f"{len(b):,} blocks with people or homes", flush=True)
    g = segments().to_crs(CRS)
    band = gpd.GeoDataFrame(g[["segment_id"]], geometry=g.geometry.buffer(250), crs=CRS)
    per = area_share(b, band, "segment_id")
    per.to_parquet(OUT / "segment_homes.parquet", index=False)
    # statewide, each block once: each block's area inside the union of the bands that touch it
    bi, zi = shapely.STRtree(band.geometry.values).query(b.geometry.values, predicate="intersects")
    order = np.argsort(bi, kind="stable")
    bi, zi = bi[order], zi[order]
    cuts = np.flatnonzero(np.diff(bi)) + 1
    pop = homes = 0.0
    n_blocks = 0
    bg, bandg = b.geometry.values, band.geometry.values
    for grp_b, grp_z in zip(np.split(bi, cuts), np.split(zi, cuts)):
        i = grp_b[0]
        u = shapely.union_all(bandg[grp_z]) if len(grp_z) > 1 else bandg[grp_z[0]]
        sh = min(1.0, shapely.area(shapely.intersection(bg[i], u)) / b["area"].iat[i])
        pop += sh * b["POP20"].iat[i]
        homes += sh * b["HOUSING20"].iat[i]
        n_blocks += 1
    # check: blocks whose inside point is within 250 m (whole block counted)
    ip = gpd.GeoDataFrame(b[["POP20", "HOUSING20"]], geometry=b.geometry.representative_point(), crs=CRS)
    inside = np.unique(shapely.STRtree(band.geometry.values).query(ip.geometry.values, predicate="within")[0])
    tot = b[["POP20", "HOUSING20"]].sum()
    pd.DataFrame(
        [
            {
                "method": "area-weighted, union of 250 m bands",
                "people": pop,
                "homes": homes,
                "blocks_touched": n_blocks,
                "texas_people_in_file": tot["POP20"],
                "texas_homes_in_file": tot["HOUSING20"],
            },
            {
                "method": "block inside point within 250 m (whole block)",
                "people": ip["POP20"].iloc[inside].sum(),
                "homes": ip["HOUSING20"].iloc[inside].sum(),
                "blocks_touched": len(inside),
                "texas_people_in_file": tot["POP20"],
                "texas_homes_in_file": tot["HOUSING20"],
            },
        ]
    ).to_csv(OUT / "homes_statewide.csv", index=False)
    print(pd.read_csv(OUT / "homes_statewide.csv").T, flush=True)


# ---- sites ---------------------------------------------------------------------------------------------------
def schools() -> gpd.GeoDataFrame:
    s = pyogrio.read_dataframe(
        "/vsizip/" + str(SCHOOLS).replace("\\", "/"), columns=["NCESSCH", "NAME", "CITY", "STATE", "CNTY"]
    )
    s = s[s["STATE"] == "TX"]
    cols = ["NCESSCH", "NAME", "CITY", "CNTY", "geometry"]
    return s[cols].to_crs(CRS)


def sites():
    b = read_blocks()
    sch = schools()
    g = segments().to_crs(CRS)
    lines = g.geometry.values
    tree = shapely.STRtree(lines)
    # schools: distance to the nearest measured pipe
    _, dist = tree.query_nearest(sch.geometry.values, return_distance=True, all_matches=False)
    sch = sch.assign(dist_to_measured_pipe_m=dist)
    sch.drop(columns="geometry").to_csv(OUT / "sites_schools.csv", index=False)
    # lasting hot spots
    e = pd.read_csv(EHSA, usecols=["segment_id", "pattern", "hot_most", "hot_new", "pct_less"])
    homes = pd.read_parquet(OUT / "segment_homes.parquet")
    st = shapely.STRtree(sch.geometry.values)
    gi = g.set_index("segment_id").geometry
    e["school_within_1km"] = [len(st.query(gi[s], predicate="dwithin", distance=1000)) for s in e["segment_id"]]
    e = e.merge(homes, on="segment_id", how="left")
    e.to_csv(OUT / "sites_hot_spots.csv", index=False)
    # reported spills
    sp = pyogrio.read_dataframe(SPILLS).to_crs(CRS)
    idcol = next(c for c in ("spill_id", "report_number", "REPORT_NUMBER") if c in sp.columns)
    out = sp[[idcol]].copy()
    for r in (250, 1000):
        z = gpd.GeoDataFrame(sp[[idcol]], geometry=sp.geometry.buffer(r), crs=CRS)
        a = area_share(b, z, idcol).rename(
            columns={"pop": f"pop_{r}m", "homes": f"homes_{r}m", "blocks_any": f"blocks_{r}m"}
        )
        out = out.merge(a, on=idcol)
    _, d = st.query_nearest(sp.geometry.values, return_distance=True, all_matches=False)
    out["nearest_school_m"] = d
    out.to_csv(OUT / "sites_spills.csv", index=False)
    print(out.describe().T, flush=True)
    summary(sch, e, out)


def summary(sch: pd.DataFrame, e: pd.DataFrame, sp: pd.DataFrame):
    """sites_summary.csv: the counts the StoryMap's fig12 and text quote (schools near the pipe, homes and schools near
    hot spots, homes and schools near spills). Until Nov 28 this table was made by hand from the three sites_*.csv
    files; these are the same rules (a home = 0.5 or more area-weighted homes), checked to give the same rows."""
    rows = []

    def add(group, item, count, out_of, share=True):
        rows.append((group, item, count, out_of, round(count / out_of, 4) if share else np.nan))

    n = len(sch)
    for r in (250, 500, 1000):
        add(
            "schools",
            f"Texas public schools within {r} m of measured pipe",
            int((sch["dist_to_measured_pipe_m"] <= r).sum()),
            n,
        )
    tested = len(e)
    for name, g in (
        ("all tested segments", e),
        ("lasting hot spots", e[e["hot_most"]]),
        ("new hot spots 2026", e[e["hot_new"]]),
    ):
        k = len(g)
        add("hot spots", f"{name}: segments", k, tested)
        add("hot spots", f"{name}: with any home within 250 m", int((g["homes"] >= 0.5).sum()), k)
        add("hot spots", f"{name}: with 10+ homes within 250 m", int((g["homes"] >= 10).sum()), k)
        add(
            "hot spots",
            f"{name}: people within 250 m (sum, overlaps counted per segment)",
            int(round(g["pop"].sum())),
            k,
            share=False,
        )
        add("hot spots", f"{name}: with a school within 1 km", int((g["school_within_1km"] > 0).sum()), k)
    m = len(sp)
    add("spills", "reported spills (PHMSA reports since 2010)", m, m)
    add("spills", "spills with any home within 250 m", int((sp["homes_250m"] >= 0.5).sum()), m)
    add("spills", "spills with any home within 1 km", int((sp["homes_1000m"] >= 0.5).sum()), m)
    add("spills", "spills with 100+ homes within 1 km", int((sp["homes_1000m"] >= 100).sum()), m)
    add("spills", "spills with a school within 1 km", int((sp["nearest_school_m"] <= 1000).sum()), m)
    add("spills", "median distance to nearest school, m", int(round(sp["nearest_school_m"].median())), m, share=False)
    add("spills", "people within 1 km of spills (sum)", int(round(sp["pop_1000m"].sum())), m, share=False)
    pd.DataFrame(rows, columns=["group", "item", "count", "out_of", "share"]).to_csv(
        OUT / "sites_summary.csv", index=False
    )


if __name__ == "__main__":
    {"flood": flood, "blocks": blocks, "sites": sites}[sys.argv[1]]()
