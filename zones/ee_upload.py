"""Send a zone file to Earth Engine as table assets, in pieces, with no manual upload and no Cloud Storage.

Earth Engine's own uploaders need either the Code Editor (by hand) or Cloud Storage (a billing account). This script
instead builds the features on our side in pieces small enough for one request (under 10 MB), and asks Earth Engine to
save each piece as a table asset with Export.table.toAsset. Part 2 then reads all the pieces of a region as one
collection. Pieces that already exist are skipped, so the script can be run again after an interruption.

Before uploading, the table must have one row per zone_id and a geometry in every row. With --wait, once every piece
has finished, the zones in the asset folder are counted and must equal the table's rows (and its distinct zone_ids);
--check does only that count, for a folder uploaded earlier.

The v3 census zones (zones/build_zones.py --version v3, then wall_zones.py) live in
<ZONES_V3>/ee_upload_wall/<region>_wall.csv (ZONES_V3: the GEOG392_ZONES_V3 environment variable, default
~/.geog392/zones_v3). A table from there must go to an asset folder named wall_v3_<region>, so the v2 census assets
(wall_<region>) are never reused; the script stops otherwise.

Usage: python ee_upload.py <zones .csv with zone_id,WKT> <asset folder name> [--project research-476723]
                           [--max-pieces N] [--wait] [--check]
  e.g. python ee_upload.py %USERPROFILE%/.geog392/zones_v3/ee_upload_wall/27_central_great_plains_wall.csv
                           wall_v3_27_central_great_plains --wait
"""

import argparse
import json
import os
import time
import sys
from pathlib import Path

import ee
import pandas as pd
import shapely
import shapely.geometry

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.config import EE_PROJECT  # noqa: E402

LIMIT_BYTES = 4_000_000  # Earth Engine's request limit is 10 MB, and its encoding adds overhead
# where the v3 zones live (zones/build_zones.py, ZONES_V3: the same setting, repeated so this needs no geopandas)
ZONES_V3 = Path(os.environ.get("GEOG392_ZONES_V3", "").strip().strip('"') or Path.home() / ".geog392" / "zones_v3")
V3_PREFIX = "wall_v3_"  # the v3 census assets: wall_v3_<region>, beside the v2 wall_<region>


def asset_root(project: str) -> str:
    return f"projects/{project}/assets/geog392"


def ensure_folder(path: str):
    try:
        ee.data.getAsset(path)
    except ee.EEException:
        ee.data.createAsset({"type": "FOLDER"}, path)


def pieces(df: pd.DataFrame):
    """Yield lists of GeoJSON features whose JSON stays under LIMIT_BYTES."""
    batch, size = [], 0
    for zone_id, wkt in zip(df["zone_id"], df["WKT"]):
        # mapping() keeps the CSV's 6-decimal coordinates short; GEOS's GeoJSON writer would expand them to 17 digits.
        geom = shapely.geometry.mapping(shapely.from_wkt(wkt))
        feat = {"type": "Feature", "geometry": geom, "properties": {"zone_id": zone_id}}
        n = len(json.dumps(feat))
        if batch and size + n > LIMIT_BYTES:
            yield batch
            batch, size = [], 0
        batch.append(feat)
        size += n
    if batch:
        yield batch


def check_table(df: pd.DataFrame, csv: Path):
    """One row per zone, each with a geometry, before anything is sent."""
    bad = df["zone_id"].isna() | df["WKT"].isna()
    twice = df["zone_id"].duplicated(keep=False)
    if bad.any() or twice.any():
        raise SystemExit(
            f"{csv}: {int(bad.sum()):,} rows without a zone_id or geometry, {int(twice.sum()):,} rows "
            "repeat a zone_id; fix the table before uploading"
        )


def uploaded_count(folder: str) -> tuple[int, int, int]:
    """(pieces, zones, distinct zone_ids) in an uploaded asset folder."""
    parts = [x["name"] for x in ee.data.listAssets({"parent": folder}).get("assets", [])]
    if not parts:
        return 0, 0, 0
    fc = ee.FeatureCollection([ee.FeatureCollection(p) for p in parts]).flatten()
    n = ee.Dictionary({"zones": fc.size(), "ids": fc.aggregate_count_distinct("zone_id")}).getInfo()
    return len(parts), int(n["zones"]), int(n["ids"])


def check_upload(folder: str, df: pd.DataFrame):
    """Every row of the table is in the asset folder, once: stop with a message if not."""
    pieces, zones, ids = uploaded_count(folder)
    msg = f"{folder}: {pieces} pieces, {zones:,} zones ({ids:,} distinct zone_ids); the table has {len(df):,} rows"
    if zones != len(df) or ids != len(df):
        raise SystemExit(
            msg + ". NOT EQUAL: rerun to add missing pieces, or delete the folder's pieces and upload again"
        )
    print(msg + ": all there", flush=True)


def main(a):
    df = pd.read_csv(a.csv)
    check_table(df, a.csv)
    v3_table = Path(a.csv).resolve().is_relative_to(ZONES_V3.resolve())
    if v3_table and not a.name.startswith(V3_PREFIX):
        raise SystemExit(
            f"{a.csv} holds v3 zones: give it a {V3_PREFIX}<region> asset folder, so no v2 asset is reused"
        )
    ee.Initialize(project=a.project)
    root = asset_root(a.project)
    folder = f"{root}/{a.name}"
    if a.check:
        check_upload(folder, df)
        return
    ensure_folder(root)
    ensure_folder(folder)
    started = []
    for i, batch in enumerate(pieces(df)):
        if a.max_pieces is not None and i >= a.max_pieces:
            break
        asset = f"{folder}/part_{i:04d}"
        try:
            ee.data.getAsset(asset)
            print(f"  {asset} exists, skipped")
            continue
        except ee.EEException:
            pass
        fc = ee.FeatureCollection({"type": "FeatureCollection", "features": batch})
        task = ee.batch.Export.table.toAsset(collection=fc, description=f"{a.name}_part_{i:04d}"[:100], assetId=asset)
        task.start()
        started.append((asset, task, len(batch)))
        print(f"  started {asset}: {len(batch):,} zones", flush=True)
    print(f"{len(started)} upload tasks started for {len(df):,} zones in {folder}")
    if a.wait:
        failed = 0
        while started:
            time.sleep(15)
            for item in list(started):
                asset, task, n = item
                try:
                    status = task.status()
                except Exception as e:  # Earth Engine sometimes answers a status check with a passing error (a 403
                    print(f"  status check failed for {asset}, retrying: {type(e).__name__}", flush=True)  # on Oct 7)
                    continue
                state = status["state"]
                if state in ("COMPLETED", "FAILED", "CANCELLED"):
                    extra = "" if state == "COMPLETED" else f": {status.get('error_message', '')}"
                    print(f"  {asset}: {state}{extra}", flush=True)
                    failed += state != "COMPLETED"
                    started.remove(item)
        if failed:
            raise SystemExit(
                f"{failed} upload piece(s) did not complete; rerun to retry them (finished pieces are skipped)"
            )
        if a.max_pieces is None:
            check_upload(folder, df)  # every row arrived, once
    else:
        print(f"when the tasks finish: python ee_upload.py {a.csv} {a.name} --check")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("csv", type=Path)
    ap.add_argument("name", help="asset folder under projects/<project>/assets/geog392/")
    ap.add_argument("--project", default=EE_PROJECT)
    ap.add_argument("--max-pieces", type=int)
    ap.add_argument("--wait", action="store_true", help="wait for every piece, then check the zone count")
    ap.add_argument("--check", action="store_true", help="only count the zones already in the asset folder")
    main(ap.parse_args())
