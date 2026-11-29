"""Land cover in each spill-study site's 50 m circle (NLCD), for plan D37 rule 5.

Oct 11: in the 2025 project, and again in the first spill-check booklets, a "suspected spill" was nearly
always bare farm land or water. Rule 5 leaves out sites where a spill could not be told apart from farming or water
(data_rules.landcover_rule). This measures, for every site in the v2 spill GeoPackages (spills, same-line candidates,
regional spots, the re-matched m/n/u spots):
  - the share of the 50 m circle in each NLCD land-cover class (nlcd_11 ... nlcd_95, 0-1, area-weighted);
  - mean impervious surface (%).
Land cover as it was before the spill: the last NLCD survey from an earlier year than the site's spill date (2001,
2004, 2006, 2008, 2011, 2013, 2016, 2019 or 2021; a site takes its spill's date, as fake spills do). Measured on
NLCD's own 30 m grid (its projection and transform), so the circle is not shifted by resampling.
Site IDs repeat between the two GeoPackages at different places, so rows are keyed by (source, site_id).

One interactive pass (reduceRegions in chunks of 300), not a batch export: the Earth Engine queue is long this month.
Amended Oct 11, night, after an independent method review: the first pass used NLCD 2021 for every site, on a 30 m grid
anchored at 0,0 in EPSG:5070, half a pixel off NLCD's grid (about 21 m off the site); its file is kept in
outputs/zones/statewide/zz old.

Output: outputs/zones/statewide/site_landcover_nlcd.csv

--natural (plan D48, Oct 18, 2026: natural land only): for every site and each ring (0-25, 25-50, 50-100 and
100-200 m), the share of its area that is natural by D48 (common/land_cover.py: forest, shrub or grassland on the
1985 map, and not water, built up, barren, cropland or wetland on the map from the year before the spill), on Annual
NLCD's own grid, with the later map's water, crop, built-up, open-space, barren and wetland shares. Output:
outputs/zones/statewide/site_landcover_natural.csv
--dynamic-world (plan D49): Dynamic World in the 24 months before each site's spill, per ring (mean class
probabilities, the top-1 class's area share, month-by-month labels); output
outputs/zones/statewide/site_dynamic_world.csv.
Usage: python zones/site_landcover.py [--natural | --dynamic-world]
"""

import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.config import EE_PROJECT, S  # noqa: E402

SOURCES = ("spills_2010_v2", "spills_statewide_v2")
OUT = S / "site_landcover_nlcd.csv"
CRS = "EPSG:6579"
RADIUS = 50.0
CLASSES = [11, 12, 21, 22, 23, 24, 31, 41, 42, 43, 52, 71, 81, 82, 90, 95]
EPOCHS = [2001, 2004, 2006, 2008, 2011, 2013, 2016, 2019, 2021]
CHUNK = 300


def retry(fn, what: str, tries: int = 6):
    for k in range(tries):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001 - network and Earth Engine hiccups
            if k == tries - 1:
                raise
            print(f"  {what} failed ({type(e).__name__}: {str(e)[:120]}); retrying in {2**k} s")
            time.sleep(2**k)


def epoch_for(date: pd.Timestamp) -> int:
    """The last NLCD survey from an earlier year than the date."""
    before = [e for e in EPOCHS if e < date.year]
    return before[-1] if before else EPOCHS[0]


def nlcd(ee, year: int):
    if year == 2021:
        return ee.ImageCollection("USGS/NLCD_RELEASES/2021_REL/NLCD").first()
    return (
        ee.ImageCollection("USGS/NLCD_RELEASES/2019_REL/NLCD").filter(ee.Filter.eq("system:index", str(year))).first()
    )


def main():
    import ee
    import geopandas as gpd

    ee.Initialize(project=EE_PROJECT)
    names = [f"nlcd_{c}" for c in CLASSES] + ["impervious_pct"]
    pts = []
    for src in SOURCES:
        s = gpd.read_file(S / f"{src}.gpkg", layer="sites")
        pts.append(
            pd.DataFrame(
                {
                    "source": src,
                    "site_id": s.site_id,
                    "site": s.site,
                    "spill_date": pd.to_datetime(s.spill_date),
                    "x": s.geometry.x,
                    "y": s.geometry.y,
                }
            )
        )
    pts = pd.concat(pts, ignore_index=True)
    if pts["spill_date"].isna().any():
        raise SystemExit(f"{int(pts['spill_date'].isna().sum())} sites have no spill date")
    pts["nlcd_year"] = pts["spill_date"].map(epoch_for)
    rows = []
    for year, g in pts.groupby("nlcd_year"):
        im = nlcd(ee, int(year))
        lc = im.select("landcover")
        img = ee.Image.cat(
            [lc.eq(c).rename(f"nlcd_{c}") for c in CLASSES] + [im.select("impervious").rename("impervious_pct")]
        )
        proj = lc.projection()  # NLCD's own grid: no resampling, no shift
        for i in range(0, len(g), CHUNK):
            chunk = g.iloc[i : i + CHUNK]
            fc = ee.FeatureCollection(
                [
                    ee.Feature(ee.Geometry.Point([x, y], CRS).buffer(RADIUS), {"k": int(k)})
                    for k, x, y in zip(chunk.index, chunk.x, chunk.y)
                ]
            )
            info = retry(lambda: img.reduceRegions(fc, ee.Reducer.mean(), crs=proj).getInfo(), f"NLCD {year}")
            rows += [
                {"k": f["properties"]["k"], **{n: f["properties"].get(n) for n in names}} for f in info["features"]
            ]
        print(f"  NLCD {year}: {len(g):,} sites", flush=True)
    v = pd.DataFrame(rows).set_index("k").sort_index()
    out = pts.join(v)
    missing = int(out[names[0]].isna().sum())
    out["crop_or_hay_share"] = out.nlcd_81 + out.nlcd_82
    out["water_share"] = out.nlcd_11
    out["spill_date"] = out["spill_date"].dt.strftime("%Y-%m-%d")
    out.round({n: 4 for n in names + ["crop_or_hay_share", "water_share"]}).to_csv(OUT, index=False)
    print(f"wrote {OUT} ({len(out):,} sites; {missing} without NLCD values)")
    if missing:
        raise SystemExit(f"{missing} sites have no NLCD values: check them before using rule 5")


# ---- D48: natural land by ring, Annual NLCD -------------------------------------------------------------------------
NATURAL_OUT = S / "site_landcover_natural.csv"
ANNUAL = "projects/sat-io/open-datasets/USGS/ANNUAL_NLCD/LANDCOVER"
RINGS = {"0-25": (0, 25), "25-50": (25, 50), "50-100": (50, 100), "100-200": (100, 200)}
LAST_MAP = 2025
SHARES = ["natural", "wetland", "natural_before", "water", "crops", "built", "open_space", "barren", "wetland_later"]


def natural(threads: int = 8):
    """For every site of the v2 spill GeoPackages and each ring (0-25, 25-50, 50-100, 100-200 m), the share of its area
    that is natural by D48 (common.land_cover.natural_pixel), on Annual NLCD's own 30 m grid: the BEFORE_MAP map, and
    the map from the year before the site's spill date (fake spills take their spill's date). Also the shares of the
    later map that are water (11), crops or hay (81-82), built up (22-24), developed open space (21), barren (31) and
    wetland (90, 95), and the wetland share on either map (D48's separate wetland group). Interactive reduceRegions,
    area-weighted (partly covered pixels count by the share covered)."""
    from concurrent.futures import ThreadPoolExecutor

    import ee
    import geopandas as gpd
    from common.land_cover import BEFORE_MAP, NATURAL, NOT_LATER, WETLAND

    ee.Initialize(project=EE_PROJECT)
    pts = []
    for src in SOURCES:
        s = gpd.read_file(S / f"{src}.gpkg", layer="sites")
        pts.append(
            pd.DataFrame(
                {
                    "source": src,
                    "site_id": s.site_id,
                    "site": s.site,
                    "spill_date": pd.to_datetime(s.spill_date),
                    "x": s.geometry.x,
                    "y": s.geometry.y,
                }
            )
        )
    pts = pd.concat(pts, ignore_index=True)
    pts["later_map"] = (pts["spill_date"].dt.year - 1).clip(BEFORE_MAP, LAST_MAP)
    col = ee.ImageCollection(ANNUAL)
    year_map = lambda y: ee.Image(col.filter(ee.Filter.calendarRange(int(y), int(y), "year")).first()).select(0)  # noqa: E731
    before = year_map(BEFORE_MAP)
    proj = before.projection()

    def isin(img, classes):
        return img.remap(list(classes), [1] * len(classes), 0)

    def image(y):
        later = year_map(y)
        nat_before = isin(before, NATURAL)
        return ee.Image.cat(
            [
                nat_before.And(isin(later, NOT_LATER).Not()).rename("natural"),
                isin(before, WETLAND).Or(isin(later, WETLAND)).rename("wetland"),
                nat_before.rename("natural_before"),
                later.eq(11).rename("water"),
                isin(later, (81, 82)).rename("crops"),
                isin(later, (22, 23, 24)).rename("built"),
                later.eq(21).rename("open_space"),
                later.eq(31).rename("barren"),
                isin(later, WETLAND).rename("wetland_later"),
            ]
        )

    jobs = []
    for y, g in pts.groupby("later_map"):
        feats = [(k, ring, x, y_, a, b) for k, x, y_ in zip(g.index, g.x, g.y) for ring, (a, b) in RINGS.items()]
        jobs += [(int(y), feats[i : i + CHUNK]) for i in range(0, len(feats), CHUNK)]

    def run(job):
        y, feats = job
        fc = ee.FeatureCollection(
            [
                ee.Feature(
                    ee.Geometry.Point([x, y_], CRS).buffer(b, 0.1)
                    if a == 0
                    else ee.Geometry.Point([x, y_], CRS)
                    .buffer(b, 0.1)
                    .difference(ee.Geometry.Point([x, y_], CRS).buffer(a, 0.1), 0.1),
                    {"k": int(k), "ring": ring},
                )
                for k, ring, x, y_, a, b in feats
            ]
        )
        info = retry(lambda: image(y).reduceRegions(fc, ee.Reducer.mean(), crs=proj).getInfo(), f"Annual NLCD {y}")
        return [
            {"k": f["properties"]["k"], "ring": f["properties"]["ring"], **{n: f["properties"].get(n) for n in SHARES}}
            for f in info["features"]
        ]

    rows = []
    with ThreadPoolExecutor(threads) as ex:
        for i, r in enumerate(ex.map(run, jobs)):
            rows += r
            if (i + 1) % 25 == 0:
                print(f"  {i + 1} of {len(jobs)} requests", flush=True)
    v = pd.DataFrame(rows)
    out = pts.drop(columns=["x", "y"]).join(v.set_index("k"), how="left").reset_index(drop=True)
    out["before_map"] = BEFORE_MAP
    out["spill_date"] = out["spill_date"].dt.strftime("%Y-%m-%d")
    missing = int(out["natural"].isna().sum())
    out = out[["source", "site_id", "site", "spill_date", "ring", "before_map", "later_map"] + SHARES]
    out.round({n: 4 for n in SHARES}).to_csv(NATURAL_OUT, index=False)
    print(
        f"wrote {NATURAL_OUT} ({out['site_id'].nunique():,} sites x {len(RINGS)} rings; {missing} rings without values)"
    )
    if missing:
        raise SystemExit(f"{missing} rings have no Annual NLCD values: check them before using D48's rule")


# ---- D49: what the land was doing before the spill, by Dynamic World --------------------------------------------------
DW_OUT = S / "site_dynamic_world.csv"
DW = "GOOGLE/DYNAMICWORLD/V1"
DW_START = pd.Timestamp("2015-06-27")  # the first Dynamic World image
DW_FIRST_SPILL = pd.Timestamp("2016-06-27")  # 12 months of Dynamic World before it: earlier spills are not checked
DW_CLASSES = [
    "water",
    "trees",
    "grass",
    "flooded_vegetation",
    "crops",
    "shrub_and_scrub",
    "built",
    "bare",
    "snow_and_ice",
]
DW_FLAG = {"water": 0, "flooded_vegetation": 3, "crops": 4, "built": 6}  # the flag classes and their label values
DW_MONTHS, DW_MIN_MONTHS = 24, 12  # the window before the spill; months with a clear label a pixel needs
DW_CHUNK, DW_TILE_SCALE = 48, 4  # rings per request and Earth Engine tiling: a two-year 10 m mean is heavy
SEASON = {
    12: 0,
    1: 0,
    2: 0,
    3: 1,
    4: 1,
    5: 1,
    6: 2,
    7: 2,
    8: 2,
    9: 3,
    10: 3,
    11: 3,
}  # Dec-Feb, Mar-May, Jun-Aug, Sep-Nov


def dw_rings(feats):
    """Rings as Earth Engine features, built exactly as natural() builds them (D48's zones)."""
    import ee

    return ee.FeatureCollection(
        [
            ee.Feature(
                ee.Geometry.Point([x, y], CRS).buffer(b, 0.1)
                if a == 0
                else ee.Geometry.Point([x, y], CRS)
                .buffer(b, 0.1)
                .difference(ee.Geometry.Point([x, y], CRS).buffer(a, 0.1), 0.1),
                {"k": int(k), "ring": ring},
            )
            for k, ring, x, y, a, b in feats
        ]
    )


def dw_image(start: str, end: str, region):
    """The per-pixel Dynamic World bands of D49 for one window [start, end) (see dynamic_world()), and the projection
    to read them in."""
    import ee

    c = ee.ImageCollection(DW).filterBounds(region).filterDate(start, end)
    probs = c.select(DW_CLASSES).mean()
    top = probs.toArray().arrayArgmax().arrayGet([0])
    bands = [probs.rename([f"mean_{n}" for n in DW_CLASSES])]
    bands += [top.eq(i).rename(f"top_{n}") for i, n in enumerate(DW_CLASSES)]
    lab = c.select("label")
    none = ee.ImageCollection([ee.Image.constant(0).toUint8().rename("label").updateMask(0)])  # a month with no image
    zero = ee.Image.constant(0)
    n_months, n_flag, season = zero, zero, [zero] * 4
    per_class = {n: zero for n in DW_FLAG}
    edges = [pd.Timestamp(end) - pd.DateOffset(months=DW_MONTHS - m) for m in range(DW_MONTHS + 1)]
    for e0, e1 in zip(edges[:-1], edges[1:]):
        mode = lab.filterDate(e0.strftime("%Y-%m-%d"), e1.strftime("%Y-%m-%d")).merge(none).mode()
        flag = mode.remap(list(DW_FLAG.values()), [1] * len(DW_FLAG), 0).unmask(0)
        n_months = n_months.add(mode.gte(0).unmask(0))
        n_flag = n_flag.add(flag)
        for n, v in DW_FLAG.items():
            per_class[n] = per_class[n].add(mode.eq(v).unmask(0))
        s = SEASON[(e0 + pd.Timedelta(days=15)).month]
        season[s] = season[s].max(flag)
    has, checked = n_months.gt(0), n_months.gte(DW_MIN_MONTHS)
    share = n_flag.toFloat().divide(n_months).updateMask(has)
    bands += [per_class[n].toFloat().divide(n_months).updateMask(has).rename(f"months_{n}") for n in DW_FLAG]
    bands += [
        share.rename("months_flag"),
        n_months.rename("n_months"),
        checked.rename("checked"),
        share.gte(0.25)
        .And(season[0].add(season[1]).add(season[2]).add(season[3]).gte(2))
        .updateMask(checked)
        .rename("intermittent"),
        lab.count().rename("n_images"),
    ]
    return ee.Image.cat(bands).toFloat(), ee.Image(c.first()).select("label").projection()


def dynamic_world(threads: int = 4):
    """For every site of the v2 spill GeoPackages and each ring (0-25, 25-50, 50-100, 100-200 m), Dynamic World in the
    24 months before the site's spill date (D49, as revised after the two Oct 19 method reviews). Per pixel:
      - mean_<class>: the mean probability of each class over the window's images; top_<class> = 1 for the class with
        the highest mean probability (Brown et al. 2022's top-1 composite);
      - month by month, the most common label (a month counts once, however many images or overlapping tiles it has):
        months_<flag class> is the share of the pixel's months whose most common label is that class, months_flag the
        share for any flag class (water, flooded vegetation, crops, built); n_months is the number of months with a
        clear label and checked = 1 when there are at least 12;
      - intermittent = 1 when a flag class is the month's most common label in at least 25% of the months and in at
        least two seasons (masked where the pixel is not checked); n_images counts images (overlaps count twice).
    Each band is then averaged over the ring by area, so top_*, checked and intermittent are shares of the ring's area
    (intermittent of its checked area); the mean over pixels of each pixel's share, for months_*. D49's rules are
    applied in the analysis, not here.
    Read on the grid of the first Dynamic World image of each request (Sentinel-2's UTM 10 m grid; where a request's
    sites span two UTM zones, the rest are read on that grid, a shift under half a pixel).
    Spills before 2016-06-27 (under 12 months of Dynamic World before them) keep their rows with dw_checked =
    "before Dynamic World" and no values. Land use only: nothing on or after the spill date is read."""
    from concurrent.futures import ThreadPoolExecutor

    import ee
    import geopandas as gpd

    ee.Initialize(project=EE_PROJECT)
    pts = []
    for src in SOURCES:
        s = gpd.read_file(S / f"{src}.gpkg", layer="sites")
        pts.append(
            pd.DataFrame(
                {
                    "source": src,
                    "site_id": s.site_id,
                    "site": s.site,
                    "spill_id": s.spill_id,
                    "spill_date": pd.to_datetime(s.spill_date),
                    "x": s.geometry.x,
                    "y": s.geometry.y,
                }
            )
        )
    pts = pd.concat(pts, ignore_index=True)
    if pts["spill_date"].isna().any():
        raise SystemExit(f"{int(pts['spill_date'].isna().sum())} sites have no spill date")
    pts["window_start"] = (pts["spill_date"] - pd.DateOffset(months=DW_MONTHS)).clip(lower=DW_START)
    ok = pts["spill_date"] >= DW_FIRST_SPILL
    pts["dw_checked"] = ok.map({True: "checked", False: "before Dynamic World"})

    jobs = []
    for (src, spill), g in pts[ok].groupby(["source", "spill_id"]):
        start, end = g["window_start"].iloc[0].strftime("%Y-%m-%d"), g["spill_date"].iloc[0].strftime("%Y-%m-%d")
        feats = [(k, ring, x, y, a, b) for k, x, y in zip(g.index, g.x, g.y) for ring, (a, b) in RINGS.items()]
        jobs += [(start, end, feats[i : i + DW_CHUNK]) for i in range(0, len(feats), DW_CHUNK)]

    def run(job):
        """One request; a request that runs out of Earth Engine memory is split in half until it fits."""
        start, end, feats = job
        try:
            return run_once(start, end, feats)
        except Exception as e:  # noqa: BLE001
            if "memory" in str(e).lower() and len(feats) >= 2:
                half = len(feats) // 2
                return run((start, end, feats[:half])) + run((start, end, feats[half:]))
            return retry(lambda: run_once(start, end, feats), f"Dynamic World {end}")  # network hiccups

    def run_once(start, end, feats):
        fc = dw_rings(feats)
        img, proj = dw_image(start, end, fc.geometry().bounds(1))
        info = img.reduceRegions(fc, ee.Reducer.mean(), crs=proj, tileScale=DW_TILE_SCALE).getInfo()
        return [{k: v for k, v in f["properties"].items()} for f in info["features"]]

    rows = []
    with ThreadPoolExecutor(threads) as ex:
        for i, r in enumerate(ex.map(run, jobs)):
            rows += r
            if (i + 1) % 25 == 0:
                print(f"  {i + 1} of {len(jobs)} requests", flush=True)
    v = pd.DataFrame(rows)
    sites = pts.drop(columns=["x", "y"]).rename_axis("k").reset_index()
    out = sites.merge(pd.DataFrame({"ring": list(RINGS)}), how="cross").merge(v, on=["k", "ring"], how="left")
    out = out.drop(columns="k")
    out["flag_prob"] = out[[f"mean_{n}" for n in DW_FLAG]].sum(axis=1, min_count=len(DW_FLAG))
    out["top_flag"] = out[[f"top_{n}" for n in DW_FLAG]].sum(axis=1, min_count=len(DW_FLAG))
    for c in ("spill_date", "window_start"):
        out[c] = out[c].dt.strftime("%Y-%m-%d")
    shares = [c for c in out.columns if c.startswith(("mean_", "top_", "months_"))] + [
        "checked",
        "intermittent",
        "flag_prob",
    ]
    out = out.round({c: 4 for c in shares} | {"n_months": 1, "n_images": 1})
    checked = out["dw_checked"] == "checked"
    missing = int((checked & out["top_flag"].isna()).sum())
    out.to_csv(DW_OUT, index=False)
    early = out.loc[~checked].groupby("source")["spill_id"].nunique().to_dict()
    print(
        f"wrote {DW_OUT} ({out['site_id'].size // len(RINGS):,} sites x {len(RINGS)} rings); checked rings without "
        f"values: {missing}; spills before 2016-06-27, not checked: {early}"
    )


if __name__ == "__main__":
    if "--natural" in sys.argv[1:]:
        natural()
    elif "--dynamic-world" in sys.argv[1:]:
        dynamic_world()
    else:
        main()
