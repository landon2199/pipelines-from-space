"""Wall-to-wall: every pipeline segment's 0-50 m band and comparison ring, from spring median composites (plan 5.4).

The image-by-image sample (run_springs.py) stays the main test; this measures every zone once per spring, cheaply, so
the map can show every pipeline. Zones are the 0-50 m band and the comparison ring (500-1,000 m) of every segment in an
uploaded zone asset. One table export per asset and spring into --drive-folder, logged in jobs_log.csv.
--sensor landsat measures the same zones in Landsat 5/7/8/9 spring composites at 30 m (D34), with BSI as well.
Land cover (D46): by default every spring uses the previous year's Annual NLCD map (landcover) and every segment the map
from before its pipeline was cut (lc_before, before_years.py); these jobs are named annual_lc_<asset>_wall_<spring>.
--land-cover nlcd2021 measures as before D46 (NLCD 2021 for every spring) under the old names.

--v3 measures the v3 census zones (zones/build_zones.py --version v3; uploaded with ee_upload.py to asset folders
wall_v3_<region>, so jobs are named annual_lc_wall_v3_<region>_wall_<spring> and never repeat a v2 job or file). For
the next run (audit of Oct 21) it also:
  - reduces the composites on a projected grid, part2.CENSUS_CRS (NAD83 Texas Centric Albers Equal Area) at 20 m
    (Sentinel-2) or 30 m (Landsat); the v2 jobs had no crs, so a latitude/longitude grid. --crs sets another grid,
    --crs none the old one;
  - adds each zone's clear-image count (clear_images_mean: how many clear images the median drew on, per pixel);
  - gives each v3 segment the D46 map year of its parent, the v2 piece that holds its midpoint
    (segment_map_v3_to_v2.parquet, written by build_zones.py --compare-with in ZONES_V3, the GEOG392_ZONES_V3
    environment variable, default ~/.geog392/zones_v3), written once to outputs/zones/land_before/wall_v3_<region>.csv.
    A v3 segment whose parent is not dated (new full pieces, from v2 short pieces) uses 1985, as undated v2 ones do.

Usage:
  python run_wall_to_wall.py --zones projects/research-476723/assets/geog392/sample_v1 --springs 2024 --name test
  python run_wall_to_wall.py --zones <asset folder> [<asset folder> ...] --springs 2018 ... 2026
  python run_wall_to_wall.py --zones <asset folder> ... --sensor landsat --springs 2008 ... 2026
  python run_wall_to_wall.py --v3 --zones projects/research-476723/assets/geog392/wall_v3_27_central_great_plains ...
"""

import argparse
import os
import sys
from pathlib import Path

import ee
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import before_years  # noqa: E402
import part2  # noqa: E402
from common.config import DRIVE_FOLDER, EE_PROJECT  # noqa: E402
from run_springs import export, month_used_hours, read_log  # noqa: E402

V3_PREFIX = "wall_v3_"
ZONES_V3 = Path(os.environ.get("GEOG392_ZONES_V3", "").strip().strip('"') or Path.home() / ".geog392" / "zones_v3")


def columns(sensor: str, clear: bool = False) -> list[str]:
    extra = ["clear_images_mean"] if clear else []
    if sensor == "landsat":
        return (
            ["zone_id", *part2.lc_columns(), "spring"]
            + [f"{i}_{s}" for i in ("NDVI", "NDMI", "BSI") for s in ("mean", "count")]
            + extra
        )
    return ["zone_id", *part2.lc_columns(), "spring", "NDVI_mean", "NDMI_mean", "NDVI_count", "NDMI_count"] + extra


def v3_before(asset: str) -> dict[str, int]:
    """D46 map years for a v3 census asset (wall_v3_<region>): each v3 segment takes its parent v2 piece's year from
    the v2 census asset's table (wall_<region>). Written once to before_years.OUT, then read like any other asset's."""
    path = before_years.OUT / f"{asset}.csv"
    if not path.exists():
        region = asset.removeprefix(V3_PREFIX)  # 27_central_great_plains
        v2 = pd.read_csv(before_years.OUT / f"wall_{region}.csv", dtype={"key": str}).set_index("key")
        m = pd.read_parquet(
            ZONES_V3 / "segment_map_v3_to_v2.parquet", columns=["ecoregion_code", "segment_id_v3", "parent_v2"]
        )
        m = m[m["ecoregion_code"].astype(str) == region.split("_", 1)[0]]
        if m.empty:
            raise SystemExit(
                f"{asset}: no v3 segments of region {region} in {ZONES_V3 / 'segment_map_v3_to_v2.parquet'}"
            )
        m = m[m["parent_v2"].isin(v2.index)]
        t = pd.DataFrame(
            {
                "key": m["segment_id_v3"].to_numpy(),
                "map_year": v2.loc[m["parent_v2"], "map_year"].to_numpy(),
                "why": [f"v2 piece {p}: {w}" for p, w in zip(m["parent_v2"], v2.loc[m["parent_v2"], "why"])],
            }
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        t.sort_values("key").to_csv(path, index=False)
        print(f"  {asset}: {len(t):,} segments take a dated parent's map year -> {path}", flush=True)
    return before_years.load(asset)


def main(a):
    rows = read_log()
    part2.SCALE, part2.LAND_COVER = 20, a.land_cover
    crs = (part2.CENSUS_CRS if a.v3 else None) if a.crs is None else (None if a.crs.lower() == "none" else a.crs)
    clear = a.v3 or a.clear_images
    if a.v3 and not all(Path(f).name.startswith(V3_PREFIX) for f in a.zones):
        raise SystemExit(f"--v3 measures v3 assets only: every --zones folder must be named {V3_PREFIX}<region>")
    texas = ee.Geometry.Rectangle([-106.7, 25.8, -93.5, 36.6])
    print(
        f"this month so far: {month_used_hours():,.1f} EECU-hours; grid {crs or 'latitude/longitude (no crs)'}"
        f"{', with the clear-image count' if clear else ''}"
    )
    for folder in a.zones:
        zones = part2.zones_from(folder)[0]
        asset = Path(folder).name
        before = (
            None
            if a.land_cover != "annual"
            else v3_before(asset)
            if asset.startswith(V3_PREFIX)
            else before_years.load(asset)
        )
        if a.only_rings:
            zones = zones.filter(ee.Filter.Or(*[ee.Filter.stringEndsWith("zone_id", f"_r{r}") for r in a.only_rings]))
        for spring in a.springs:
            if a.sensor == "landsat":
                name = f"{part2.job_prefix()}{a.name or asset}_landsat_wall_{spring}"
                export(
                    rows,
                    name,
                    part2.landsat_lean_composite_values(
                        zones, texas, spring, crs=crs, before=before, clear_count=clear
                    ),
                    columns("landsat", clear),
                    spring,
                    "wall_to_wall_landsat",
                    asset,
                    a.drive_folder,
                )
                continue
            name = f"{part2.job_prefix()}{a.name or asset}_wall_{spring}"
            export(
                rows,
                name,
                part2.lean_composite_values(zones, texas, spring, crs=crs, before=before, clear_count=clear),
                columns("sentinel2", clear),
                spring,
                "wall_to_wall",
                asset,
                a.drive_folder,
            )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--zones", nargs="+", required=True, help="uploaded zone asset folders")
    ap.add_argument("--springs", nargs="+", type=int, default=list(range(2018, 2027)))
    ap.add_argument(
        "--only-rings", nargs="*", default=["0-50", "500-1000"], help="ring labels to keep (zone_id suffixes)"
    )
    ap.add_argument("--name", help="job name prefix (default: the asset folder name)")
    ap.add_argument("--sensor", choices=["sentinel2", "landsat"], default="sentinel2")
    ap.add_argument(
        "--land-cover",
        choices=["annual", "nlcd2021"],
        default="annual",
        help="Annual NLCD by year and from before the pipeline (D46), or NLCD 2021 for every spring",
    )
    ap.add_argument(
        "--v3",
        action="store_true",
        help="the v3 census zones (wall_v3_<region>): projected grid, clear-image count, map years from the v2 parents",
    )
    ap.add_argument(
        "--crs",
        help=f"grid for the composites (default: {part2.CENSUS_CRS} with --v3, else none, as the "
        "v2 jobs); 'none' for the latitude/longitude grid",
    )
    ap.add_argument("--clear-images", action="store_true", help="add the clear-image count (always with --v3)")
    ap.add_argument("--drive-folder", default=DRIVE_FOLDER)
    ap.add_argument("--project", default=EE_PROJECT)
    a = ap.parse_args()
    ee.Initialize(project=a.project)
    main(a)
