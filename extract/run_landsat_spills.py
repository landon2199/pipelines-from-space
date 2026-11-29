"""Plan D30: measure the 2010+ spill sites in Landsat (springs 2008-2026) and their fixed values, in Earth Engine.

One table export per spring (image-by-image values of the five Landsat indices for every spill-site ring, by land cover)
and one export of the fixed values (terrain, drainage, soil) for matching, into --drive-folder, logged in jobs_log.csv.
Land cover (D46): by default the previous year's Annual NLCD map (landcover) and the map from before the spill or the
pipeline (lc_before, before_years.py), in jobs named annual_lc_<zones>_landsat_per_image_<spring>; --land-cover nlcd2021
measures as before D46.
Usage: python run_landsat_spills.py [--zones projects/research-476723/assets/geog392/spills_2010] [--springs 2008 ... 2026]
"""

import argparse
import sys
from pathlib import Path

import ee

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import before_years  # noqa: E402
import part2  # noqa: E402
from common.config import DRIVE_FOLDER, EE_ASSETS, EE_PROJECT  # noqa: E402
from run_springs import export, month_used_hours, read_log  # noqa: E402


def columns() -> list[str]:
    return ["zone_id", *part2.lc_columns(), "date", "image", "orbit", "tile", "spacecraft", "sun_zenith"] + [
        f"{i}_{s}" for i in part2.LANDSAT_INDICES for s in ("mean", "count")
    ]


FIXED = ["zone_id"] + [f"{f}_mean" for f in part2.FIXED if f != "soil_texture"] + ["soil_texture_mode"]


def main(a):
    rows = read_log()
    part2.LAND_COVER = a.land_cover
    print(f"this month so far: {month_used_hours():,.1f} EECU-hours")
    zones = part2.zones_from(a.zones)[0]
    texas = ee.Geometry.Rectangle([-106.7, 25.8, -93.5, 36.6])
    zname = Path(a.zones).name
    before = before_years.load(zname) if a.land_cover == "annual" else None
    if not a.skip_fixed:
        export(rows, f"{zname}_fixed", part2.fixed_values(zones), FIXED, "", "fixed", zname, a.drive_folder)
    for spring in a.springs:
        export(
            rows,
            f"{part2.job_prefix()}{zname}_landsat_per_image_{spring}",
            part2.landsat_sr_values(zones, texas, spring, before=before),
            columns(),
            spring,
            "landsat_per_image",
            zname,
            a.drive_folder,
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--zones", default=f"{EE_ASSETS}/spills_2010")
    ap.add_argument("--springs", nargs="+", type=int, default=list(range(2008, 2027)))
    ap.add_argument("--drive-folder", default=DRIVE_FOLDER)
    ap.add_argument(
        "--skip-fixed",
        action="store_true",
        help="no fixed-values export (zones that already have them, such as the sample in D34)",
    )
    ap.add_argument(
        "--land-cover",
        choices=["annual", "nlcd2021"],
        default="annual",
        help="Annual NLCD by year and from before (D46), or NLCD 2021 for every spring",
    )
    ap.add_argument("--project", default=EE_PROJECT)
    a = ap.parse_args()
    ee.Initialize(project=a.project)
    main(a)
