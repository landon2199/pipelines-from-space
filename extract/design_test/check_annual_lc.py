"""D46 check, before the Annual NLCD exports are queued: on a few census segments (some whose strip rule 1 dates, some
whose strip never dates), measure one spring interactively with the new land cover and test three things:
  1. all ground: each zone's pixel count matches the NLCD 2021 export of the same spring exactly, since only the land
     cover split changed (the water mask now uses the year's map, so a zone near water may lose or gain a few pixels),
     and its NDVI to within 0.002 (Earth Engine's mean weights edge pixels by their share inside the zone and its count
     does not, so recombining the classes' means by their counts moves a little when the split changes);
  2. landcover: the pixel counts by class equal a separate count of NDVI pixels by the previous year's Annual NLCD map
     alone, read straight from the collection (the export reads both maps in one coded band and splits them);
  3. lc_before: the same against the map from before (before_years.py): the segment's own year, or 1985.
Usage: python check_annual_lc.py [--region 24_chihuahuan_deserts] [--spring 2024] [--sensor sentinel2|landsat] [--n 4]
"""

import argparse
import sys
from pathlib import Path

import ee
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import before_years  # noqa: E402
import part2  # noqa: E402
from common.config import EE_ASSETS, EE_PROJECT, R, STATS  # noqa: E402

TEXAS = [-106.7, 25.8, -93.5, 36.6]


def main(a):
    ee.Initialize(project=EE_PROJECT)
    asset = f"wall_{a.region}"
    before = before_years.load(asset)
    strips = pd.read_csv(R / "every_pipeline_record" / "strips.csv", usecols=["segment_id", "appeared", "ecoregion"])
    strips = strips[strips["ecoregion"].str.lower().str.replace(" ", "_") == a.region.split("_", 1)[1]]
    rng = np.random.default_rng(46)
    dated = [s for s in strips.loc[strips["appeared"].notna(), "segment_id"] if s in before]
    plain = strips.loc[strips["appeared"].isna(), "segment_id"].tolist()
    segs = list(rng.choice(dated, a.n, replace=False)) + list(rng.choice(plain, a.n, replace=False))
    zone_ids = [f"{s}_r{r}" for s in segs for r in ("0-50", "500-1000")]
    zones = part2.zones_from(f"{EE_ASSETS}/{asset}")[0].filter(ee.Filter.inList("zone_id", zone_ids))
    texas = ee.Geometry.Rectangle(TEXAS)
    landsat = a.sensor == "landsat"
    part2.SCALE, part2.LAND_COVER = 20, "annual"
    fc = (part2.landsat_lean_composite_values if landsat else part2.lean_composite_values)(
        zones, texas, a.spring, before=before
    )
    new = pd.DataFrame([f["properties"] for f in fc.getInfo()["features"]])
    print(
        f"{len(segs)} segments ({a.n} dated, {a.n} never dated), {len(zone_ids)} zones: {len(new)} rows, columns "
        f"{sorted(new.columns)}"
    )

    # 1. all ground against the NLCD 2021 export
    old_file = STATS / f"{asset}{'_landsat' if landsat else ''}_wall_{a.spring}.csv"
    old = pd.read_csv(old_file)
    old = old[old["zone_id"].isin(zone_ids)]

    def ground(d):
        g = d.assign(w=d["NDVI_mean"] * d["NDVI_count"]).groupby("zone_id")[["w", "NDVI_count"]].sum()
        return pd.DataFrame({"ndvi": g["w"] / g["NDVI_count"], "px": g["NDVI_count"]})

    both = ground(new).join(ground(old), lsuffix="_new", rsuffix="_2021", how="outer")
    both["d_ndvi"] = both["ndvi_new"] - both["ndvi_2021"]
    both["d_px"] = both["px_new"] - both["px_2021"]
    print(f"\n1. all ground vs {old_file.name}:")
    print(both.round(5).to_string())
    same = both["d_px"] == 0
    ok1 = bool((both.loc[same, "d_ndvi"].abs() < 0.002).all())
    if (~same).any():
        print(
            f"   pixel count changed in {int((~same).sum())} zone(s), by {both.loc[~same, 'd_px'].abs().max():.0f} pixel(s) "
            "at most: the water mask now follows the year's map"
        )

    # 2 and 3. class counts against independent counts of the two maps
    scale = part2.LANDSAT_SCALE if landsat else part2.SCALE
    comp = (
        (part2.landsat_sr_spring(texas, a.spring) if landsat else part2.spring_images(texas, a.spring))
        .select("NDVI")
        .median()
    )
    feats = zones.getInfo()["features"]
    bad = 0
    print("\n2-3. pixel counts by class, export vs independent count (prev-year map | map before):")
    for f in feats:
        zid = f["properties"]["zone_id"]
        seg = zid.rsplit("_r", 1)[0]
        yb = before.get(seg, part2.FIRST_MAP)
        geom = ee.Geometry(f["geometry"])

        def count(lc):  # NDVI pixels by class of one map, counted with the export's reducer (mean and count
            reducer = ee.Reducer.mean().combine(ee.Reducer.count(), sharedInputs=True)  # together count every pixel
            groups = (
                comp.rename("NDVI")
                .addBands(lc)
                .reduceRegion(  # touching the zone), on the composite's grid
                    reducer.group(groupField=1, groupName="c"), geom, scale
                )
                .get("groups")
            )
            return ee.Dictionary.fromLists(
                ee.List(groups).map(lambda g: ee.Number(ee.Dictionary(g).get("c")).format("%d")),
                ee.List(groups).map(lambda g: ee.Dictionary(g).get("count")),
            )

        h = ee.Dictionary({"now": count(part2.land_cover(a.spring)), "before": count(part2.annual_map(yb))}).getInfo()
        mine = new[new["zone_id"] == zid]
        for col, key in (("landcover", "now"), ("lc_before", "before")):
            got = mine.groupby(col)["NDVI_count"].sum().round().astype(int)
            got.index = got.index.astype(int).astype(str)
            want = pd.Series({k: int(round(v)) for k, v in (h[key] or {}).items()}).sort_index()
            same = got.sort_index().to_dict() == want.to_dict()
            bad += not same
            if not same or col == "lc_before":
                print(
                    f"  {zid} {col} (map {yb if col == 'lc_before' else a.spring - 1}): export {got.sort_index().to_dict()}"
                    f" | count {want.to_dict()} {'OK' if same else 'DIFFERENT'}"
                )
    print(
        f"\nall ground matches the NLCD 2021 export (zones with the same pixels): {'yes' if ok1 else 'NO'}; class counts that differ: {bad} of {2 * len(feats)}"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--region", default="24_chihuahuan_deserts")
    ap.add_argument("--spring", type=int, default=2024)
    ap.add_argument("--sensor", choices=["sentinel2", "landsat"], default="sentinel2")
    ap.add_argument("--n", type=int, default=4, help="segments of each kind")
    main(ap.parse_args())
