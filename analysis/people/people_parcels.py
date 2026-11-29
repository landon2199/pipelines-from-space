"""People analysis, step 1 (Nov 20, 2026): which parcels each measured segment touches.

For every measured segment (the 296,191 with a clean comparison ring, in every_pipeline_record/segment_spring.parquet):
  - mid:     the parcel that holds the segment's midpoint (as the tract join in --vulnerability). Where several parcels
             are stacked with the same outline (condominium units, separate mineral or improvement accounts), the one
             with the smallest (county, prop_id) is kept, so the choice does not depend on the order of the join or of
             the parcel file (fixed Nov 28, 2026; the Nov 20 run kept whichever the join returned first);
  - crossed: every parcel the 1 km line itself crosses;
  - nearby:  every parcel whose inside point falls in the segment's own comparison ring (500-1,000 m, no pipeline within
             500 m), and that no measured line crosses.
Parcel outlines: TxGIO StratMap 2026 parcels (parcels_TX.gpkg, layer `parcels`: prop_id, acres, county
only). Values (land, market, improvement) come later from the parcel values file by (county, prop_id); owner and mail fields are
never read. Works in 0.25 degree tiles, 6 workers. Writes parcels_mid.parquet, parcels_crossed.parquet,
parcels_nearby.parquet to the people results folder (OUT below).
Usage: python people_parcels.py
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
(OUT / "logs").mkdir(parents=True, exist_ok=True)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import geopandas as gpd  # noqa: E402
import pyogrio  # noqa: E402

S = config.S
EPR = config.R / "every_pipeline_record"
# TxGIO StratMap 2026 parcels as one GeoPackage (layer `parcels`: prop_id, acres, county); prepared outside this repo
PARCELS = Path(os.environ.get("GEOG392_PARCELS", config.P / "data" / "parcels" / "parcels_TX.gpkg"))
TILE, PAD = 0.25, 0.03  # degrees; the pad (about 3 km) covers lines that leave the tile and their rings


def segments_and_rings():
    ids = set(pd.read_parquet(EPR / "segment_spring.parquet", columns=["segment_id"])["segment_id"])
    segs, rings = [], []
    for f in sorted(S.glob("[0-9][0-9]_*.gpkg")):
        g = pyogrio.read_dataframe(f, layer="segments", columns=["segment_id"], where="has_comparison = 1")
        segs.append(g[g["segment_id"].isin(ids)])
        r = pyogrio.read_dataframe(f, layer="rings", columns=["segment_id"], where="comparison = 1")
        rings.append(r[r["segment_id"].isin(ids)])
        print(f"  {f.name}: {len(segs[-1]):,} segments", flush=True)
    segs = (
        gpd.GeoDataFrame(pd.concat(segs, ignore_index=True), crs=segs[0].crs).drop_duplicates("segment_id").to_crs(4326)
    )
    rings = (
        gpd.GeoDataFrame(pd.concat(rings, ignore_index=True), crs=rings[0].crs)
        .drop_duplicates("segment_id")
        .to_crs(4326)
    )
    return segs, rings


def work(args):
    key, segs, rings = args
    x0, y0 = key[0] * TILE, key[1] * TILE
    bbox = (x0 - PAD, y0 - PAD, x0 + TILE + PAD, y0 + TILE + PAD)
    p = pyogrio.read_dataframe(
        PARCELS, layer="parcels", bbox=bbox, columns=["prop_id", "county", "acres"], fid_as_index=True
    )
    if p.empty:
        return None
    p = p.reset_index().rename(columns={"fid": "pfid"})
    p = p[["pfid", "county", "prop_id", "acres", "geometry"]]
    mid = gpd.GeoDataFrame(segs[["segment_id"]], geometry=segs.geometry.representative_point(), crs=4326)
    m = gpd.sjoin(mid, p, predicate="within", how="left")
    m = pd.DataFrame(m.drop(columns=["geometry", "index_right"]))
    # stacked identical outlines: keep the smallest (county, prop_id), not whichever the spatial index returned first
    m = m.sort_values(["segment_id", "county", "prop_id"], na_position="last", kind="mergesort")
    m = m.drop_duplicates("segment_id")
    c = gpd.sjoin(segs[["segment_id", "geometry"]], p, predicate="intersects")
    c = pd.DataFrame(c.drop(columns=["geometry", "index_right"]))
    pts = gpd.GeoDataFrame(p.drop(columns="geometry"), geometry=p.geometry.representative_point(), crs=4326)
    n = gpd.sjoin(pts, rings[["segment_id", "geometry"]], predicate="within")
    n = pd.DataFrame(n.drop(columns=["geometry", "index_right"]))
    return m, c, n


def main():
    segs, rings = segments_and_rings()
    mx = segs.geometry.representative_point()
    segs["tx"], segs["ty"] = np.floor(mx.x / TILE).astype(int), np.floor(mx.y / TILE).astype(int)
    rings = rings.merge(segs[["segment_id", "tx", "ty"]], on="segment_id")
    jobs = [
        (
            k,
            g.drop(columns=["tx", "ty"]),
            rings[(rings["tx"] == k[0]) & (rings["ty"] == k[1])].drop(columns=["tx", "ty"]),
        )
        for k, g in segs.groupby(["tx", "ty"])
    ]
    jobs.sort(key=lambda j: -len(j[1]))
    print(f"{len(segs):,} segments in {len(jobs)} tiles", flush=True)
    mids, crossed, nearby = [], [], []
    with Pool(6) as pool:
        for i, r in enumerate(pool.imap_unordered(work, jobs)):
            if r is not None:
                mids.append(r[0])
                crossed.append(r[1])
                nearby.append(r[2])
            if (i + 1) % 100 == 0:
                ram = f", free RAM {memguard.free_ram() / 2**30:.1f} GB" if memguard else ""
                print(f"  {i + 1}/{len(jobs)} tiles{ram}", flush=True)
    mids = pd.concat(mids, ignore_index=True).drop_duplicates("segment_id")
    crossed = pd.concat(crossed, ignore_index=True).drop_duplicates(["segment_id", "pfid"])
    nearby = pd.concat(nearby, ignore_index=True).drop_duplicates(["segment_id", "pfid"])
    nearby = nearby[~nearby["pfid"].isin(crossed["pfid"])]  # nearby land that no measured line crosses
    for name, df in [("mid", mids), ("crossed", crossed), ("nearby", nearby)]:
        # tiles finish in any order (imap_unordered): sort so a rebuild writes the same file
        df = df.sort_values(["segment_id", "pfid"], kind="mergesort").reset_index(drop=True)
        df.to_parquet(OUT / f"parcels_{name}.parquet", index=False)
        print(f"parcels_{name}: {len(df):,} rows", flush=True)


if __name__ == "__main__":
    main()
