"""Part 2: measure every zone in Earth Engine with the methods of analysis plan v1.4, Section 5.

Sentinel-2 surface reflectance (harmonized, so 2018-2026 stays consistent), with:
  - clouds and cloud shadows masked by Cloud Score+ (cs_cdf of 0.6 or more is kept; Pasquarella et al. 2023), and
    saturated, dark and snow pixels by the scene classification;
  - water kept out at four levels: water in that image (scene class 6, or MNDWI above 0), water more than 5% of the time
    since 1984 (JRC Global Surface Water) or open water on the land cover map, a 20 m shoreline buffer around both, and
    pixel counts so zones with too little land can be reported as not measurable;
  - seven indices computed in every image: NDVI, NDMI (B8A/B11), SAVI, MNDWI, NDRE, S2REP and BSI;
  - values split by land cover class. Since D46 (Oct 14, 2026) that is USGS Annual NLCD: each image uses the previous
    year's map (column landcover), and each zone also the map from before its pipeline was cut or its spill
    (column lc_before; before_years.py). LAND_COVER = "nlcd2021" reproduces the earlier exports (NLCD 2021 for all).
Two products per spring: the image-by-image values (the main measure, paired ring by ring in Part 3; per_pass joins
the overlapping tiles of one satellite pass) and the spring composite (per pixel median and 90th percentile). Fixed values per zone (terrain, drainage, soil, water) come once.
"""

import ee

S2 = "COPERNICUS/S2_SR_HARMONIZED"
CLOUD_SCORE = "GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED"
CS_MIN = 0.6
SCENE_CLOUD_MAX = 60  # plan 5.2: scenes over 60% cloud are skipped; pixel masks do the rest
SCALE = 20  # meters: the native size of B5-B7, B8A and B11; 10 m gave the same answers (r >= 0.999)
TILE_SCALE = 1  # the per-image measure fits in memory at 1, which cost a quarter of tileScale 4 (2026-10-06 test)
INDICES = ["NDVI", "NDMI", "SAVI", "MNDWI", "NDRE", "S2REP", "BSI"]
SPRING = ("03-01", "05-01")
ANNUAL_NLCD = "projects/sat-io/open-datasets/USGS/ANNUAL_NLCD/LANDCOVER"  # USGS Annual NLCD Collection 1, 30 m
FIRST_MAP, LAST_MAP = 1985, 2025
LAND_COVER = "annual"  # D46: "annual" (Annual NLCD by year), or "nlcd2021" (NLCD 2021 for every spring, as before)


def nlcd():
    """NLCD 2021: the one land cover map every export used before D46."""
    return ee.ImageCollection("USGS/NLCD_RELEASES/2021_REL/NLCD").first().select("landcover")


def annual_map(year):
    """USGS Annual NLCD land cover for one year (a number or an ee.Number), held within 1985-2025."""
    y = ee.Number(year).max(FIRST_MAP).min(LAST_MAP)
    return ee.ImageCollection(ANNUAL_NLCD).filter(ee.Filter.eq("year", y)).first().select("b1").rename("landcover")


def land_cover(year):
    """The land cover a spring or an image of that year is measured with (D46): the previous year's Annual NLCD map
    (2025 for spring 2026), or NLCD 2021 when LAND_COVER is "nlcd2021"."""
    return nlcd() if LAND_COVER == "nlcd2021" else annual_map(ee.Number(year).subtract(1))


def job_prefix() -> str:
    """Exports with Annual NLCD (D46) are named annual_lc_<name>, so they sit beside the NLCD 2021 ones."""
    return "annual_lc_" if LAND_COVER == "annual" else ""


def lc_columns(before: bool = True) -> list[str]:
    """The land cover columns of an export: landcover, and lc_before when zones carry a map from before (D46)."""
    return ["landcover", "lc_before"] if before and LAND_COVER == "annual" else ["landcover"]


def static_water(year=None):
    """Water more than 5% of the time since 1984 (JRC) or open water on the land cover map of that year; with no year
    (the fixed values), NLCD 2021."""
    occurrence = ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("occurrence").unmask(0)
    return occurrence.gt(5).Or((nlcd() if year is None else land_cover(year)).eq(11))


def near_static_water(year=None):
    """Rivers and lakes plus a 20 m shoreline, from maps fixed for the year, so the same for every image of a year."""
    return static_water(year).focalMax(20, "circle", "meters")


def prepare(img):
    """Mask clouds, shadows, snow, saturation and water (with a 20 m shoreline), then compute the seven indices."""
    s = img.select(["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]).divide(10000)
    scl = img.select("SCL")
    clear = img.select("cs_cdf").gte(CS_MIN).And(scl.neq(1)).And(scl.neq(2)).And(scl.neq(11))
    mndwi = s.normalizedDifference(["B3", "B11"]).rename("MNDWI")
    water_today = scl.eq(6).Or(mndwi.gt(0))  # water in this image, removed pixel by pixel
    keep = clear.And(water_today.Not()).And(near_static_water(img.date().get("year")).Not())
    b = {k: s.select(k) for k in ("B2", "B4", "B5", "B6", "B7", "B8", "B8A", "B11")}
    out = ee.Image.cat(
        [
            s.normalizedDifference(["B8", "B4"]).rename("NDVI"),
            s.normalizedDifference(["B8A", "B11"]).rename("NDMI"),
            s.expression("1.5 * (N - R) / (N + R + 0.5)", {"N": b["B8"], "R": b["B4"]}).rename("SAVI"),
            mndwi,
            s.normalizedDifference(["B8A", "B5"]).rename("NDRE"),
            s.expression(
                "705 + 35 * (((R + E3) / 2 - E1) / (E2 - E1))",
                {"R": b["B4"], "E1": b["B5"], "E2": b["B6"], "E3": b["B7"]},
            ).rename("S2REP"),
            s.expression(
                "((W + R) - (N + B)) / ((W + R) + (N + B))", {"W": b["B11"], "R": b["B4"], "N": b["B8"], "B": b["B2"]}
            ).rename("BSI"),
        ]
    ).updateMask(keep)
    return out.copyProperties(
        img,
        [
            "system:time_start",
            "system:index",
            "SENSING_ORBIT_NUMBER",
            "MGRS_TILE",
            "MEAN_SOLAR_ZENITH_ANGLE",
            "MEAN_INCIDENCE_ZENITH_ANGLE_B8",
        ],
    )


def images_between(region, start: str, end: str):
    """Every Sentinel-2 image over the region from start up to (not including) end, masked and with the seven indices."""
    col = (
        ee.ImageCollection(S2)
        .filterBounds(region)
        .filterDate(start, end)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", SCENE_CLOUD_MAX))
    )
    return col.linkCollection(ee.ImageCollection(CLOUD_SCORE), ["cs_cdf"]).map(prepare)


def spring_images(region, year: int):
    return images_between(region, f"{year}-{SPRING[0]}", f"{year}-{SPRING[1]}")


def _grouped(stats: ee.Reducer, n_bands: int) -> ee.Reducer:
    return stats.repeat(n_bands).group(groupField=n_bands, groupName="landcover")


def _before_groups(zones, before: dict | None):
    """The zones split by the year of the map that shows their land before the pipeline was cut or the spill (D46), as
    [(year, zones)]. before maps a segment_id or site_id (the zone_id without its ring) to that year (before_years.py);
    zones not in it use the first map, 1985. One group, year None, when before is None or LAND_COVER is "nlcd2021"."""
    if before is None or LAND_COVER == "nlcd2021":
        return [(None, zones)]
    years = ee.Dictionary({k: int(v) for k, v in before.items()})
    tagged = zones.map(
        lambda f: f.set("before", years.get(ee.String(f.get("zone_id")).replace("_r[0-9]+-[0-9]+$", ""), FIRST_MAP))
    )
    return [
        (y, tagged.filter(ee.Filter.eq("before", y))) for y in sorted({int(v) for v in before.values()} | {FIRST_MAP})
    ]


def _classes(year, before_year=None):
    """The band zones are grouped by: the land cover for the year, or with a year before, both classes in one code (the
    year's class x 1000 + the class before), which _flatten splits into landcover and lc_before."""
    lc = land_cover(year)
    if before_year is None:
        return lc.rename("lc")
    return lc.toInt32().multiply(1000).add(annual_map(before_year)).rename("lc")


def _reduce(img, groups, year, reducer, scale, crs, tile_scale):
    """img's bands summarized per zone and land cover class, each group of zones with its own map from before."""
    out = None
    for y, z in groups:
        r = img.addBands(_classes(year, y)).reduceRegions(
            collection=z, reducer=reducer, scale=scale, crs=crs, tileScale=tile_scale
        )
        out = r if out is None else out.merge(r)
    return out.filter(ee.Filter.neq("groups", []))


def _flatten(zones_out, extra: dict, names: list[str], stat_names: list[str], coded: bool = False):
    """One row per zone and land cover class (with coded, per pair of classes: landcover and lc_before), with a column
    per index and statistic."""

    def per_zone(f):
        def per_group(g):
            g = ee.Dictionary(g)
            code = ee.Number(g.get("landcover"))
            classes = (
                {"landcover": code.divide(1000).floor().int(), "lc_before": code.mod(1000).int()}
                if coded
                else {"landcover": code}
            )
            row = ee.Feature(None, {"zone_id": f.get("zone_id"), **classes, **extra})
            for s in stat_names:
                values = ee.List(g.get(s))
                row = row.set(ee.Dictionary.fromLists([f"{n}_{s}" for n in names], values))
            return row

        return ee.FeatureCollection(ee.List(f.get("groups")).map(per_group))

    return zones_out.map(per_zone).flatten()


def _measure_each(images, zones, crs: str, footprint, extra, bands=None, scale=None, before=None):
    """Every zone's mean and pixel count in each image, by land cover class; zones fully under cloud give no row."""
    bands = bands or INDICES
    reducer = _grouped(ee.Reducer.mean().combine(ee.Reducer.count(), sharedInputs=True), len(bands))
    groups = _before_groups(zones, before)

    def one(img):
        here = [(y, z.filterBounds(footprint(img))) for y, z in groups]
        out = _reduce(img.select(bands), here, img.date().get("year"), reducer, scale or SCALE, crs, TILE_SCALE)
        rows = _flatten(out, extra(img), bands, ["mean", "count"], coded=groups[0][0] is not None)
        return rows.filter(ee.Filter.gt(f"{bands[0]}_count", 0))

    return images.map(one).flatten()


def _image_props(img):
    return {
        "date": img.date().format("YYYY-MM-dd"),
        "image": img.get("system:index"),
        "orbit": img.get("SENSING_ORBIT_NUMBER"),
        "tile": img.get("MGRS_TILE"),
        "sun_zenith": img.get("MEAN_SOLAR_ZENITH_ANGLE"),
        "view_zenith": img.get("MEAN_INCIDENCE_ZENITH_ANGLE_B8"),
    }


def per_image_values(zones, region, year: int, crs: str, before=None):
    """Image by image, one row per Sentinel-2 tile. Where tiles overlap, a zone is measured twice in the same pass."""
    return _measure_each(
        spring_images(region, year), zones, crs, lambda img: img.geometry(), _image_props, before=before
    )


# The census composites' grid (audit of Oct 21): without a crs, a composite (which has no projection of its own) is
# reduced on a latitude/longitude grid. NAD83 / Texas Centric Albers Equal Area: meters and true areas across Texas
# (the project's EPSG:6579 is the same projection on NAD83(2011); the 1 m datum shift is nothing at 20-30 m).
CENSUS_CRS = "EPSG:3083"


def _clear(col, band: str):
    """Per pixel, how many clear images a composite drew on (the band's unmasked count), as composite_values has it."""
    return col.select(band).count().rename("clear_images")


def _lean(img, zones, year: int, bands: list[str], scale: int, crs, before, clear=None):
    """Each zone's mean and pixel count of a composite's bands, by land cover class (year 0, the nine-spring composite:
    the 2021 map). With clear (a clear-image count band, _clear), also each zone's mean count (clear_images_mean)."""
    groups = _before_groups(zones, before)
    names = list(bands) + (["clear_images"] if clear is not None else [])
    img = img.select(bands) if clear is None else img.select(bands).addBands(clear)
    reducer = _grouped(ee.Reducer.mean().combine(ee.Reducer.count(), sharedInputs=True), len(names))
    out = _reduce(img, groups, year or 2022, reducer, scale, crs, 4)
    rows = _flatten(out, {"spring": year}, names, ["mean", "count"], coded=groups[0][0] is not None)
    return rows.filter(ee.Filter.gt(f"{bands[0]}_count", 0))


def lean_composite_values(zones, region, year: int, crs=None, bands=("NDVI", "NDMI"), before=None, clear_count=False):
    """The wall-to-wall measure: one spring median composite per index, then each zone's mean and pixel count by land
    cover class. Cheaper than the image-by-image measure (one image per spring), so every segment can be measured;
    the image-by-image sample stays the main test (plan 5.4). Pass crs (CENSUS_CRS) for a projected grid, and
    clear_count=True for the clear-image count band (clear_images_mean)."""
    bands = list(bands)
    if year == 0:  # 0: one composite over all nine springs (March-April 2018-2026), measured once
        col = ee.ImageCollection(spring_images(region, 2018))
        for y in range(2019, 2027):
            col = col.merge(spring_images(region, y))
    else:
        col = spring_images(region, year)
    clear = _clear(col, bands[0]) if clear_count else None
    return _lean(col.select(bands).median(), zones, year, bands, SCALE, crs, before, clear)


def per_image_between(zones, region, start: str, end: str, crs, before=None):
    """The same image-by-image values for any date window (the spill series, plan 7.4); each image uses the land cover
    map of the year before its own."""
    return _measure_each(
        images_between(region, start, end), zones, crs, lambda img: img.geometry(), _image_props, before=before
    )


def pass_mosaics(region, year: int):
    """One image per satellite pass (date and orbit): the overlapping tiles of a pass are joined, so each zone is
    measured once per pass. In the 2025 test, 29% of the tile-by-tile rows repeated a pass from a neighboring tile."""
    col = spring_images(region, year)
    col = col.map(
        lambda i: i.set(
            "pass", i.date().format("YYYY-MM-dd").cat("_").cat(ee.Number(i.get("SENSING_ORBIT_NUMBER")).format("%.0f"))
        )
    )

    def one(key):
        same = col.filter(ee.Filter.eq("pass", key))
        first = ee.Image(same.first())
        return same.mosaic().set(
            {
                "system:time_start": first.get("system:time_start"),
                "pass": key,
                "SENSING_ORBIT_NUMBER": first.get("SENSING_ORBIT_NUMBER"),
                "tiles": same.aggregate_array("MGRS_TILE").distinct().join(","),
                "MEAN_SOLAR_ZENITH_ANGLE": same.aggregate_mean("MEAN_SOLAR_ZENITH_ANGLE"),
                "MEAN_INCIDENCE_ZENITH_ANGLE_B8": same.aggregate_mean("MEAN_INCIDENCE_ZENITH_ANGLE_B8"),
                "footprint": same.geometry(),
            }
        )

    return ee.ImageCollection(col.aggregate_array("pass").distinct().map(one))


def per_pass_values(zones, region, year: int, crs: str, before=None):
    """Image by image, one row per satellite pass: the main measure without the repeats from overlapping tiles."""

    def extra(img):
        return {
            "date": img.date().format("YYYY-MM-dd"),
            "orbit": img.get("SENSING_ORBIT_NUMBER"),
            "tiles": img.get("tiles"),
            "sun_zenith": img.get("MEAN_SOLAR_ZENITH_ANGLE"),
            "view_zenith": img.get("MEAN_INCIDENCE_ZENITH_ANGLE_B8"),
        }

    return _measure_each(
        pass_mosaics(region, year), zones, crs, lambda img: ee.Geometry(img.get("footprint")), extra, before=before
    )


def composite_values(zones, region, year: int, crs: str, before=None):
    """The second measure: per pixel spring median and 90th percentile, summarized per zone and land cover."""
    col = spring_images(region, year)
    comp = col.reduce(ee.Reducer.percentile([50, 90], ["median", "p90"]))
    bands = [f"{i}_median" for i in INDICES] + [f"{i}_p90" for i in INDICES]
    clear = col.select("NDVI").count().rename("clear_images")
    stats = (
        ee.Reducer.mean()
        .combine(ee.Reducer.stdDev(), sharedInputs=True)
        .combine(ee.Reducer.percentile([10, 50, 90], ["p10", "median", "p90"]), sharedInputs=True)
        .combine(ee.Reducer.count(), sharedInputs=True)
    )
    names = bands + ["clear_images"]
    groups = _before_groups(zones, before)
    out = _reduce(comp.select(bands).addBands(clear), groups, year, _grouped(stats, len(names)), SCALE, crs, 8)
    return _flatten(
        out, {"year": year}, names, ["mean", "median", "stdDev", "p10", "p90", "count"], coded=groups[0][0] is not None
    )


# ---- Landsat 8 and 9 land surface temperature (plan 5.1, 5.2, D6) --------------------------------------------------
LANDSAT = ["LANDSAT/LC08/C02/T1_L2", "LANDSAT/LC09/C02/T1_L2"]
LST_SCALE = 30
ST_QA_MAX_K = 3.5  # D6: pixels whose surface-temperature uncertainty (ST_QA) exceeds this are dropped: the 95th
# percentile of clear pixels in the Central Great Plains, spring 2025 (2,779 pixels, 62 images;
# median 2.13 K). A 2 K cutoff would have dropped 71% of clear pixels.
QA_BAD = 0b10111111  # QA_PIXEL bits 0-5 and 7: fill, dilated cloud, cirrus, cloud, cloud shadow, snow, water


def prepare_lst(img):
    """Landsat Collection 2 Level-2 surface temperature in degrees C, with clouds, shadows, snow, water, saturated pixels
    and uncertain retrievals masked (USGS scale: ST_B10 x 0.00341802 + 149.0 K; ST_QA x 0.01 K)."""
    keep = (
        img.select("QA_PIXEL")
        .bitwiseAnd(QA_BAD)
        .eq(0)
        .And(img.select("QA_RADSAT").eq(0))
        .And(img.select("ST_QA").multiply(0.01).lte(ST_QA_MAX_K))
        .And(near_static_water(img.date().get("year")).Not())
    )
    lst = img.select("ST_B10").multiply(0.00341802).add(149.0).subtract(273.15).rename("LST").updateMask(keep)
    return lst.copyProperties(img, ["system:time_start", "system:index", "WRS_PATH", "WRS_ROW", "SPACECRAFT_ID"])


def landsat_spring(region, year: int):
    start, end = f"{year}-{SPRING[0]}", f"{year}-{SPRING[1]}"
    col = ee.ImageCollection(LANDSAT[0]).merge(ee.ImageCollection(LANDSAT[1]))
    return (
        col.filterBounds(region)
        .filterDate(start, end)
        .filter(ee.Filter.lt("CLOUD_COVER", SCENE_CLOUD_MAX))
        .map(prepare_lst)
    )


def lst_values(zones, region, year: int, crs, before=None):
    """Every zone's mean surface temperature and pixel count in every clear Landsat 8/9 image, by land cover class."""

    def extra(img):
        return {
            "date": img.date().format("YYYY-MM-dd"),
            "image": img.get("system:index"),
            "path": img.get("WRS_PATH"),
            "row": img.get("WRS_ROW"),
            "spacecraft": img.get("SPACECRAFT_ID"),
        }

    return _measure_each(
        landsat_spring(region, year),
        zones,
        crs,
        lambda img: img.geometry(),
        extra,
        bands=["LST"],
        scale=LST_SCALE,
        before=before,
    )


# ---- Landsat 5, 7, 8 and 9 surface reflectance: the spill test back to 2010 (plan D30) -----------------------------
LANDSAT_SR = {
    "LANDSAT/LT05/C02/T1_L2": "TM",
    "LANDSAT/LE07/C02/T1_L2": "ETM",
    "LANDSAT/LC08/C02/T1_L2": "OLI",
    "LANDSAT/LC09/C02/T1_L2": "OLI",
}
TM_BANDS = ["SR_B1", "SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B7"]  # TM and ETM+: blue ... SWIR2
OLI_BANDS = ["SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B6", "SR_B7"]  # OLI and OLI-2
SR_NAMES = ["blue", "green", "red", "nir", "swir1", "swir2"]
ROY_SLOPE = [0.8474, 0.8483, 0.9047, 0.8462, 0.8937, 0.9071]  # Roy et al. (2016), ETM+ to OLI surface
ROY_ICPT = [0.0003, 0.0088, 0.0061, 0.0412, 0.0254, 0.0172]  # reflectance (OLS); used for TM as well
LANDSAT_INDICES = ["NDVI", "NDMI", "SAVI", "MNDWI", "BSI"]  # no red-edge bands: no NDRE or S2REP
LANDSAT_SCALE = 30


def prepare_landsat(img, sensor: str):
    """Collection 2 Level-2 surface reflectance (x 0.0000275 - 0.2), TM/ETM+ adjusted to OLI, with fill, cloud, cirrus,
    shadow, snow, water and saturated pixels masked (QA_PIXEL, QA_RADSAT) and the Sentinel-2 water rules (water in the
    image, MNDWI above 0; JRC or land cover map water with a 20 m shoreline). Landsat 7's scan-line gaps stay missing."""
    s = img.select(OLI_BANDS if sensor == "OLI" else TM_BANDS, SR_NAMES).multiply(0.0000275).add(-0.2)
    if sensor != "OLI":
        s = s.multiply(ee.Image.constant(ROY_SLOPE)).add(ee.Image.constant(ROY_ICPT)).rename(SR_NAMES)
    mndwi = s.normalizedDifference(["green", "swir1"]).rename("MNDWI")
    keep = (
        img.select("QA_PIXEL")
        .bitwiseAnd(QA_BAD)
        .eq(0)
        .And(img.select("QA_RADSAT").eq(0))
        .And(mndwi.lte(0))
        .And(near_static_water(img.date().get("year")).Not())
    )
    b = {k: s.select(k) for k in SR_NAMES}
    out = ee.Image.cat(
        [
            s.normalizedDifference(["nir", "red"]).rename("NDVI"),
            s.normalizedDifference(["nir", "swir1"]).rename("NDMI"),
            s.expression("1.5 * (N - R) / (N + R + 0.5)", {"N": b["nir"], "R": b["red"]}).rename("SAVI"),
            mndwi,
            s.expression(
                "((W + R) - (N + B)) / ((W + R) + (N + B))",
                {"W": b["swir1"], "R": b["red"], "N": b["nir"], "B": b["blue"]},
            ).rename("BSI"),
        ]
    ).updateMask(keep)
    return out.copyProperties(
        img, ["system:time_start", "system:index", "WRS_PATH", "WRS_ROW", "SPACECRAFT_ID", "SUN_ELEVATION"]
    )


def _landsat_prep(sensor: str):
    return lambda img: prepare_landsat(img, sensor)


def landsat_sr_spring(region, year: int):
    start, end = f"{year}-{SPRING[0]}", f"{year}-{SPRING[1]}"
    out = None
    for asset, sensor in LANDSAT_SR.items():
        c = (
            ee.ImageCollection(asset)
            .filterBounds(region)
            .filterDate(start, end)
            .filter(ee.Filter.lt("CLOUD_COVER", SCENE_CLOUD_MAX))
            .map(_landsat_prep(sensor))
        )
        out = c if out is None else out.merge(c)
    return out


def landsat_lean_composite_values(
    zones, region, year: int, crs=None, bands=("NDVI", "NDMI", "BSI"), before=None, clear_count=False
):
    """The wall-to-wall measure in Landsat (D34): one spring median composite of the prepared Landsat 5/7/8/9 images,
    then each zone's mean and pixel count by land cover class, at 30 m, as lean_composite_values does for
    Sentinel-2 (crs and clear_count likewise)."""
    bands = list(bands)
    col = landsat_sr_spring(region, year)
    clear = _clear(col, bands[0]) if clear_count else None
    return _lean(col.select(bands).median(), zones, year, bands, LANDSAT_SCALE, crs, before, clear)


def landsat_sr_values(zones, region, year: int, crs=None, before=None):
    """Image by image: every zone's mean and pixel count of the five Landsat indices, by land cover class (D30).
    'orbit' is the WRS path, so one image per site and pass can be kept as with Sentinel-2."""

    def extra(img):
        return {
            "date": img.date().format("YYYY-MM-dd"),
            "image": img.get("system:index"),
            "orbit": img.get("WRS_PATH"),
            "tile": img.get("WRS_ROW"),
            "spacecraft": img.get("SPACECRAFT_ID"),
            "sun_zenith": ee.Number(90).subtract(img.get("SUN_ELEVATION")),
        }

    return _measure_each(
        landsat_sr_spring(region, year),
        zones,
        crs,
        lambda img: img.geometry(),
        extra,
        bands=LANDSAT_INDICES,
        scale=LANDSAT_SCALE,
        before=before,
    )


# ---- Fixed values, measured once per zone (plan 5.4) -----------------------------------------------------------------
def fixed_image():
    """Elevation and slope (USGS 3DEP 10 m), height above the nearest drainage and a wetness index (MERIT Hydro; Yamazaki
    et al. 2019; Beven and Kirkby 1979), surface water share (JRC occurrence over 5% or NLCD open water) and topsoil
    texture class (OpenLandMap, 0 cm; Hengl 2018)."""
    tiles = ee.ImageCollection("USGS/3DEP/10m_collection")
    dem = tiles.mosaic().setDefaultProjection(ee.Image(tiles.first()).projection()).select("elevation")
    hydro = ee.Image("MERIT/Hydro/v1_0_1")
    slope90 = ee.Terrain.slope(hydro.select("elv")).multiply(3.141592653589793 / 180).tan().max(0.001)
    twi = hydro.select("upa").multiply(1e6).divide(90).max(1).log().subtract(slope90.log())
    return ee.Image.cat(
        [
            dem.rename("elevation_m"),
            ee.Terrain.slope(dem).rename("slope_deg"),
            hydro.select("hnd").rename("hand_m"),
            twi.rename("twi"),
            static_water().unmask(0).rename("water_share"),
            ee.Image("OpenLandMap/SOL/SOL_TEXTURE-CLASS_USDA-TT_M/v02").select("b0").rename("soil_texture"),
        ]
    )


FIXED = ["elevation_m", "slope_deg", "hand_m", "twi", "water_share", "soil_texture"]


def fixed_values(zones, region=None, year=None, crs=None):
    """Mean of each fixed value per zone (and the most common soil texture class), on a 30 m grid."""
    reducer = ee.Reducer.mean().combine(ee.Reducer.mode(), sharedInputs=True)
    return fixed_image().reduceRegions(collection=zones, reducer=reducer, scale=30, crs=crs, tileScale=2)


# ---- Spring drought index (plan 5.4; gridMET drought, Abatzoglou 2013) ----------------------------------------------
DROUGHT = ["pdsi", "spei90d", "spi90d"]


def drought_values(zones, region, year: int, crs=None):
    """Each zone's mean Palmer Drought Severity Index and 90-day SPEI and SPI over the spring window."""
    col = ee.ImageCollection("GRIDMET/DROUGHT").filterDate(f"{year}-{SPRING[0]}", f"{year}-{SPRING[1]}").select(DROUGHT)
    out = col.mean().reduceRegions(collection=zones, reducer=ee.Reducer.mean(), scale=4000)
    return out.map(lambda f: f.set("year", year))


def utm_crs(region) -> str:
    lon = ee.Number(region.centroid(100).coordinates().get(0)).getInfo()
    return f"EPSG:326{int((lon + 180) // 6) + 1:02d}"


def zones_from(folder: str):
    """All pieces of an uploaded zone file as one collection, and the list of pieces."""
    parts = [a["name"] for a in ee.data.listAssets({"parent": folder})["assets"]]
    return ee.FeatureCollection([ee.FeatureCollection(p) for p in parts]).flatten(), parts
