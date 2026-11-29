"""Which NAIP before/after measure separates visible spill damage from the suspects judged to show nothing?

Oct 11 test for the spill check (plan D41): the satellites' suspects (D38 score -2 or lower) mostly show no damage in
NAIP, so a suspect should be shown only when NAIP also shows new damage. Candidate measures, each year A and B, 1 m NDVI:
  share_p5 / share_p25: share of the 50 m circle below the 5th / 25th percentile of its 75-150 m ring (same photo);
  gap: circle mean NDVI minus ring mean NDVI;
  bare: share of the circle with NDVI below 0.1 (absolute; NAIP is not calibrated between years).
Sites: the two worked examples (S086, S099: damage plain to see), the 40 known spills and 20 suspects of the Oct 11
rule-5 booklets. Writes outputs/tests/naip_suspect_measure_2026-10-11/measures.csv.
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import photo_check as pc  # noqa: E402
import spill_check as sc  # noqa: E402
from common.config import EE_PROJECT, P  # noqa: E402

OUT = P / "outputs" / "tests" / "naip_suspect_measure_2026-10-11"


def main():
    import ee

    ee.Initialize(project=EE_PROJECT)
    _, sites, _, _ = pc.load()
    xy = sites.assign(x=sites.geometry.x, y=sites.geometry.y).set_index("site_id")[["x", "y"]]
    s = pd.read_csv(sc.OUT / "Spill check - sites.csv")
    s["year_a"], s["year_b"] = pd.to_datetime(s.photo_a_date).dt.year, pd.to_datetime(s.photo_b_date).dt.year
    ex = pd.DataFrame(
        {
            "site_id": ["S086_spill", "S099_spill"],
            "year_a": [2016, 2014],
            "year_b": [2018, 2018],
            "kind": "example",
            "label": ["S086", "S099"],
        }
    )
    test = pd.concat([ex, s[["site_id", "year_a", "year_b", "kind", "label"]]], ignore_index=True).join(
        xy, on="site_id"
    )
    region = ee.Geometry.Rectangle([-106.7, 25.8, -93.5, 36.6])
    rows = []
    for col in ("year_a", "year_b"):
        for year, g in test.groupby(col):
            img = (
                ee.ImageCollection(pc.NAIP)
                .filterBounds(region)
                .filter(ee.Filter.calendarRange(int(year), int(year), "year"))
            )
            ndvi = img.mosaic().normalizedDifference(["N", "R"]).rename("NDVI")

            def one(f):
                pt = f.geometry()
                ring = pt.buffer(150, 0.5).difference(pt.buffer(75, 0.5), 0.5)
                circ = pt.buffer(pc.RADIUS, 0.5)
                rs = ndvi.reduceRegion(
                    ee.Reducer.percentile([5, 25]).combine(ee.Reducer.mean(), sharedInputs=True), ring, 1, maxPixels=1e8
                )
                cm = ndvi.reduceRegion(ee.Reducer.mean(), circ, 1, maxPixels=1e8).get("NDVI")
                share = lambda v: ee.Algorithms.If(
                    v,
                    ndvi.lt(ee.Number(v))
                    .reduceRegion(  # noqa: E731
                        ee.Reducer.mean(), circ, 1, maxPixels=1e8
                    )
                    .get("NDVI"),
                    None,
                )
                bare = ndvi.lt(0.1).reduceRegion(ee.Reducer.mean(), circ, 1, maxPixels=1e8).get("NDVI")
                return f.set(
                    {
                        "share_p5": share(rs.get("NDVI_p5")),
                        "share_p25": share(rs.get("NDVI_p25")),
                        "circle": cm,
                        "ring": rs.get("NDVI_mean"),
                        "bare": bare,
                    }
                )

            fc = ee.FeatureCollection(
                [
                    ee.Feature(ee.Geometry.Point([x, y], pc.CRS), {"site_id": sid})
                    for sid, x, y in zip(g.site_id, g.x, g.y)
                ]
            )
            info = pc.retry(lambda: fc.map(one).getInfo(), f"NAIP {year}")
            for sid, f in zip(g.site_id, info["features"]):
                rows.append({"site_id": sid, "photo": col[-1].upper(), **f["properties"]})
    m = pd.DataFrame(rows).drop(columns="site_id").assign(site_id=[r["site_id"] for r in rows])
    w = m.pivot_table(index="site_id", columns="photo", values=["share_p5", "share_p25", "circle", "ring", "bare"])
    w.columns = [f"{a}_{b}" for a, b in w.columns]
    w["rise_p5"] = w.share_p5_B - w.share_p5_A
    w["rise_p25"] = w.share_p25_B - w.share_p25_A
    w["gap_change"] = (w.circle_B - w.ring_B) - (w.circle_A - w.ring_A)
    w["bare_rise"] = w.bare_B - w.bare_A
    res = test[["site_id", "kind", "label"]].join(w, on="site_id")
    OUT.mkdir(parents=True, exist_ok=True)
    res.to_csv(OUT / "measures.csv", index=False)
    pd.set_option("display.width", 220)
    cols = ["rise_p5", "rise_p25", "gap_change", "bare_rise"]
    print(res[res.kind == "example"][["label"] + cols].round(3).to_string())
    print(res.groupby("kind")[cols].describe(percentiles=[0.1, 0.5, 0.9]).T.round(3).to_string())


if __name__ == "__main__":
    main()
