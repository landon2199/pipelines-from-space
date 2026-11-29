"""Build the data files the web map page (index.html) reads.

What it does: reads the Project database (one GeoPackage, opened read-only) and writes eight files that the MapLibre
page and the ArcGIS Online web map use. It recomputes nothing: every number is copied from the database.

Rebuilt Nov 27, 2026 from the Nov 14 build steps. The first build ran inline in chat sessions and was never saved as a
script; the steps below are the ones it used.

Input:  <project folder>/Project database/Group10_pipeline_project.gpkg  (EPSG:6579; layers hexagons_10km, counties,
        ecoregions, spills, pipeline_segments and the tables by_spring and headline). The project folder is found by
        common.config (the GEOG392_PROJECT variable, your saved setting, or the folder that holds this repository).

Output (default <project folder>/outputs/publish/webmap, or --out FOLDER):
  hexagons_10km.geojson   6,039 hexagons: fid, segments, pipe_km, ground_km, pct_less, class (pct_less_per_pipe is
                          left out on purpose: an old weighting).
  counties.geojson        254 counties, boundaries simplified together (shapely coverage_simplify, 100 m) so
                          neighbours still fit.
  ecoregions.geojson      12 ecoregions, all fields, simplified the same way (100 m).
  spills.geojson          172 spill events; the s2_ and ls_ result fields are left out on purpose.
  ecoregions_table.csv    ecoregion, pct_less, pct_lo95, pct_hi95, segments, ground_km
  by_spring_table.csv     year, sensor, gap per km of corridor ground (every spring 2008 to 2026), unit
  headline_table.csv      the one approved Texas row (per km of corridor ground, T-4 permit intervals)
  pipeline_segments.pmtiles  every 1 km segment as vector tiles, zoom 8 to 12, layer pipeline_segments, fields
                          segment_id, pct_less, class, ecoregion, length_m, operator, commodity.
GeoJSON is EPSG:4326 with coordinates rounded to 5 decimals.

Usage (from the repository root):
    python publish/webmap/build_data.py                  # writes to the default folder
    python publish/webmap/build_data.py --out "some/folder"
    python publish/webmap/build_data.py --skip-tiles     # everything except the PMTiles file

Tools: geopandas, pyogrio, shapely (2.1 or newer, for coverage_simplify) and pandas, all in requirements.txt. The
PMTiles file is written by GDAL's own PMTiles driver, which the pyogrio wheel carries; no outside program (such as
tippecanoe) is needed. The tile step reads all 296,191 segments (a few GB of memory) and takes several minutes.
The files hold the same content from one GDAL version to the next; the byte layout can differ (GeoJSON spacing, the
compression of the PMTiles directory).
"""

import argparse
import sqlite3
import sys
from pathlib import Path

import geopandas as gpd
import pandas as pd
import pyogrio
import shapely

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.config import P

GPKG = P / "Project database" / "Group10_pipeline_project.gpkg"
DEFAULT_OUT = P / "outputs" / "publish" / "webmap"

SIMPLIFY_M = 100  # county and ecoregion boundaries, in metres (the database is in EPSG:6579, metres)
GEOJSON_DECIMALS = 5
TILE_FIELDS = ["segment_id", "pct_less", "class", "ecoregion", "length_m", "operator", "commodity"]
TILE_ZOOMS = (8, 12)
SPRING_COLUMN = "gap ground: Network as it stood each spring (D37 rule 1)"  # the every-spring chart's column
SPRING_UNIT = "NDVI units (negative = less green beside the pipe than nearby land)"


def read_layer(name: str) -> gpd.GeoDataFrame:
    """A layer with its GeoPackage feature id as a normal column called fid."""
    return gpd.read_file(GPKG, layer=name, fid_as_index=True).reset_index()


def write_geojson(g: gpd.GeoDataFrame, path: Path) -> None:
    """EPSG:4326, coordinates rounded to 5 decimals."""
    path.unlink(missing_ok=True)
    g.to_crs(4326).to_file(path, driver="GeoJSON", COORDINATE_PRECISION=GEOJSON_DECIMALS)
    print(f"  {path.name}: {len(g)} rows, {path.stat().st_size / 1e6:.2f} MB")


def build_layers(out: Path) -> None:
    hexagons = read_layer("hexagons_10km").drop(columns=["pct_less_per_pipe"])
    write_geojson(hexagons, out / "hexagons_10km.geojson")

    counties = read_layer("counties")
    counties["geometry"] = shapely.coverage_simplify(counties.geometry.values, SIMPLIFY_M)
    write_geojson(counties, out / "counties.geojson")

    # No fid column here (the fid is not a field of this layer's table); the 5-decimal grid is applied to the
    # geometry before writing so the simplified, shared boundaries stay shared.
    ecoregions = gpd.read_file(GPKG, layer="ecoregions")
    ecoregions["geometry"] = shapely.coverage_simplify(ecoregions.geometry.values, SIMPLIFY_M)
    ecoregions = ecoregions.to_crs(4326)
    ecoregions["geometry"] = shapely.set_precision(ecoregions.geometry.values, 10.0**-GEOJSON_DECIMALS)
    write_geojson(ecoregions, out / "ecoregions.geojson")

    spills = read_layer("spills")
    spills = spills.drop(columns=[c for c in spills.columns if c.startswith(("s2_", "ls_"))])
    write_geojson(spills, out / "spills.geojson")


def build_tables(out: Path) -> None:
    eco = gpd.read_file(GPKG, layer="ecoregions").drop(columns="geometry")
    eco = eco[["ecoregion", "pct_less", "pct_lo95", "pct_hi95", "segments", "ground_km"]]
    eco["segments"] = eco["segments"].astype("Int64")
    eco.to_csv(out / "ecoregions_table.csv", index=False, encoding="utf-8")

    with sqlite3.connect(GPKG.as_uri() + "?mode=ro", uri=True) as db:
        by_spring = pd.read_sql("select * from by_spring", db)
        headline = pd.read_sql("select * from headline", db)
    spring = by_spring[["year", "sensor", SPRING_COLUMN]].copy()
    spring.columns = ["year", "sensor", "gap_ndvi_per_km_corridor_ground"]
    spring["unit"] = SPRING_UNIT
    spring.to_csv(out / "by_spring_table.csv", index=False, encoding="utf-8")

    pick = headline[
        (headline.estimand == "per km of corridor ground")
        & (headline.clusters == "T-4 permit (pipeline system)")
        & (headline.group == "Texas")
    ]
    assert len(pick) == 1, f"expected one headline row, found {len(pick)}"
    columns = ["group", "estimand", "clusters", "segments", "ground_km", "pct_less", "pct_lo95", "pct_hi95"]
    pick[columns + ["headline_interval_from"]].to_csv(out / "headline_table.csv", index=False, encoding="utf-8")
    print("  ecoregions_table.csv, by_spring_table.csv, headline_table.csv")


def build_tiles(out: Path) -> None:
    """Every segment at zoom 8 to 12 (hexagons cover the lower zooms). GDAL may store a very crowded tile with
    coarser line shapes and says so in a warning; no segment is dropped."""
    path = out / "pipeline_segments.pmtiles"
    path.unlink(missing_ok=True)
    segments = pyogrio.read_dataframe(GPKG, layer="pipeline_segments", columns=TILE_FIELDS)
    print(f"  read {len(segments)} segments; writing tiles (several minutes)")
    pyogrio.write_dataframe(
        segments,
        path,
        driver="PMTiles",
        layer="pipeline_segments",
        dataset_options={
            "NAME": "pipeline_segments",
            "DESCRIPTION": "Group 10 test tiles: 1 km pipeline segments (first results, not findings)",
            "MINZOOM": str(TILE_ZOOMS[0]),
            "MAXZOOM": str(TILE_ZOOMS[1]),
        },
    )
    print(f"  {path.name}: {path.stat().st_size / 1e6:.1f} MB")


def main() -> None:
    ap = argparse.ArgumentParser(description="Build the data files the web map page reads.")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="folder to write the eight files to")
    ap.add_argument("--skip-tiles", action="store_true", help="skip the slow PMTiles file")
    a = ap.parse_args()
    if not GPKG.is_file():
        raise SystemExit(f"Project database not found: {GPKG}\n{P} is the project folder in use (see common.config).")
    a.out.mkdir(parents=True, exist_ok=True)
    print(f"Reading {GPKG.name}; writing to {a.out}")
    build_layers(a.out)
    build_tables(a.out)
    if not a.skip_tiles:
        build_tiles(a.out)


if __name__ == "__main__":
    main()
