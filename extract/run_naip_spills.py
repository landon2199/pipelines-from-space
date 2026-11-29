"""Plans D39 and D40: NAIP aerial photos (0.6-1 m) at every spill site and its comparison spots, every NAIP year.

Sites: every spill site, every same-line candidate spot (the first matching and the re-matched lines, D37 rule 2) and
10 regional spots per spill (numpy default_rng(392)), from outputs/zones/statewide/spills_2010.gpkg and
spills_2010_v2.gpkg. For each site, two zones: the 50 m circle and the 75-150 m ring around it (the site's own
surroundings in the same photo). For each NAIP year (USDA/NAIP/DOQQ, 2008-2023; that year's tiles, the latest on top),
at 1 m:
  - the NDVI histogram ((N - R) / (N + R), 65 bins from -0.3 to 1.0) and the brightness histogram ((R + G + B) / 3,
    32 bins from 0 to 256);
  - the mean and spread of R, G, B, N and NDVI, and the pixel count;
  - t: the photo date at the site (days since 1970).
One table export per year to the Drive folder (naip_spills_<year>), logged in jobs_log.csv. The site points go to
Earth Engine inline (no asset upload). --extra measures only the sites laid after the first run (spots on corrected
lines, the spills never matched before) as naip_spills_extra_<year>.
Usage: python run_naip_spills.py [--years 2008 ... 2023] [--regional 10] [--extra]
"""

import argparse
import sys
from pathlib import Path

import ee
import numpy as np
import pandas as pd
import pyogrio

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.config import DRIVE_FOLDER, EE_PROJECT, S  # noqa: E402
from run_springs import export, month_used_hours, read_log  # noqa: E402

NAIP = "USDA/NAIP/DOQQ"
CIRCLE, RING = 50, (75, 150)
NDVI_BINS, BRIGHT_BINS = (-0.3, 1.0, 65), (0, 256, 32)
BANDS = ["R", "G", "B", "N"]


def sites(regional: int) -> pd.DataFrame:
    """The site points (WGS84) with their spill, kind and ecoregion."""
    rng = np.random.default_rng(392)
    keep = []
    for f in ("spills_2010.gpkg", "spills_2010_v2.gpkg"):
        g = pyogrio.read_dataframe(S / f, layer="sites", columns=["site_id", "spill_id", "site", "ecoregion"]).to_crs(
            4326
        )
        keep.append(g[g["site"].isin(["spill", "candidate"])])
        if f == "spills_2010.gpkg":
            reg = g[g["site"] == "regional"]
            keep.append(
                reg.groupby("spill_id", group_keys=False).apply(
                    lambda x: x.iloc[np.sort(rng.choice(len(x), size=min(regional, len(x)), replace=False))]
                )
            )
    s = pd.concat(keep, ignore_index=True).drop_duplicates("site_id")
    return s.assign(lon=s.geometry.x, lat=s.geometry.y).drop(columns="geometry")


def extra_sites(regional: int) -> pd.DataFrame:
    """Sites laid after the first NAIP run (spills_2010_v2.gpkg: spots on corrected lines, and the spills never matched
    before with their own site): spill sites and candidate spots, and up to `regional` regional spots per spill."""
    done = set(pd.read_csv(S / "naip_sites.csv")["site_id"])
    g = pyogrio.read_dataframe(
        S / "spills_2010_v2.gpkg", layer="sites", columns=["site_id", "spill_id", "site", "ecoregion", "line_role"]
    ).to_crs(4326)
    g = g[~g["site_id"].isin(done) & g["line_role"].isin(["corrected line", "added spill (never matched)", "spill"])]
    rng = np.random.default_rng(392)
    reg = g[g["site"] == "regional"]
    reg = reg.groupby("spill_id", group_keys=False).apply(
        lambda x: x.iloc[np.sort(rng.choice(len(x), size=min(regional, len(x)), replace=False))]
    )
    s = pd.concat([g[g["site"].isin(["spill", "candidate"])], reg], ignore_index=True).drop(columns="line_role")
    return s.assign(lon=s.geometry.x, lat=s.geometry.y).drop(columns="geometry")


def zones(pts: pd.DataFrame) -> ee.FeatureCollection:
    feats = [ee.Feature(ee.Geometry.Point([x, y]), {"site_id": s}) for s, x, y in zip(pts.site_id, pts.lon, pts.lat)]
    fc = ee.FeatureCollection(feats)
    circles = fc.map(lambda f: f.buffer(CIRCLE, 0.5).set("zone", "circle"))
    rings = fc.map(
        lambda f: ee.Feature(
            f.geometry().buffer(RING[1], 0.5).difference(f.geometry().buffer(RING[0], 0.5), 0.5),
            {"site_id": f.get("site_id"), "zone": "ring"},
        )
    )
    return circles.merge(rings)


def year_image(year: int, region) -> ee.Image:
    col = ee.ImageCollection(NAIP).filterBounds(region).filter(ee.Filter.calendarRange(year, year, "year"))
    col = col.map(
        lambda i: (
            i.select(BANDS)
            .toFloat()
            .addBands(  # the date band keeps the tile's own footprint
                ee.Image.constant(ee.Number(i.get("system:time_start")).divide(86_400_000))
                .rename("t")
                .toFloat()
                .updateMask(i.select("N").mask())
            )
        )
    )
    img = col.sort("system:time_start").mosaic()
    ndvi = img.normalizedDifference(["N", "R"]).rename("NDVI")
    bright = img.select(["R", "G", "B"]).reduce(ee.Reducer.mean()).rename("bright")
    return img.addBands([ndvi, bright])


def table(img: ee.Image, fc: ee.FeatureCollection) -> ee.FeatureCollection:
    kw = {"scale": 1, "tileScale": 4}
    fc = img.select("NDVI").reduceRegions(fc, ee.Reducer.fixedHistogram(*NDVI_BINS).setOutputs(["ndvi_hist"]), **kw)
    fc = img.select("bright").reduceRegions(
        fc, ee.Reducer.fixedHistogram(*BRIGHT_BINS).setOutputs(["bright_hist"]), **kw
    )
    stats = (
        ee.Reducer.mean().combine(ee.Reducer.stdDev(), sharedInputs=True).combine(ee.Reducer.count(), sharedInputs=True)
    )
    fc = img.select(BANDS + ["NDVI", "t"]).reduceRegions(fc, stats, **kw)
    # keep only the counts of each histogram (the bin edges are fixed above)
    return fc.map(
        lambda f: f.set(
            {
                "ndvi_hist": ee.Algorithms.If(
                    f.get("ndvi_hist"), ee.Array(f.get("ndvi_hist")).slice(1, 1, 2).project([0]), None
                ),
                "bright_hist": ee.Algorithms.If(
                    f.get("bright_hist"), ee.Array(f.get("bright_hist")).slice(1, 1, 2).project([0]), None
                ),
            }
        )
    )


def main(a):
    ee.Initialize(project=a.project)
    rows = read_log()
    pts = extra_sites(a.regional) if a.extra else sites(a.regional)
    print(
        f"{len(pts):,} sites: {pts['site'].value_counts().to_dict()}; this month so far: {month_used_hours():,.1f} EECU-hours"
    )
    pts.to_csv(S / ("naip_sites_extra.csv" if a.extra else "naip_sites.csv"), index=False)
    prefix = "naip_spills_extra" if a.extra else "naip_spills"
    fc = zones(pts)
    region = ee.Geometry.Rectangle([-106.7, 25.8, -93.5, 36.6])
    cols = ["site_id", "zone", "ndvi_hist", "bright_hist", "NDVI_count"] + [
        f"{b}_{s}" for b in BANDS + ["NDVI", "t"] for s in ("mean", "stdDev")
    ]
    for year in a.years:
        export(
            rows, f"{prefix}_{year}", table(year_image(year, region), fc), cols, year, "naip", prefix, a.drive_folder
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--years", nargs="+", type=int, default=list(range(2008, 2024)))
    ap.add_argument("--regional", type=int, default=10, help="regional spots per spill")
    ap.add_argument(
        "--extra",
        action="store_true",
        help="only the sites laid after the first run (naip_spills_extra_<year>; see extra_sites)",
    )
    ap.add_argument("--drive-folder", default=DRIVE_FOLDER)
    ap.add_argument("--project", default=EE_PROJECT)
    main(ap.parse_args())
