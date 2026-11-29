"""The map data: one dataset to map in ArcGIS Pro or QGIS, and the input of the Project database (step 5.2).

Built from results already made (no Earth Engine work), in EPSG:6579 (Texas-centric Albers equal area, meters), as one
GeoPackage and one File Geodatabase with the same layers:
  pipeline_segments  every measured 1 km segment (the census behind the headline) with its Railroad Commission
                     attributes; its 2018-2026 NDVI gap and % less green (ecoregion_bootstrap.data, over ONE statewide
                     baseline weighted per km of corridor ground, so the segments' ground-weighted median is the
                     headline); % less green in each spring 2008-2026 on the same baseline (Landsat 2008-2017 on the
                     Sentinel-2 scale, every_pipeline_record.on_s2_scale); NDVI near and far in spring 2026; the spring
                     its strip appeared (D37 rule 1); whether it is in the sample; corridor sharing (D50); and, once
                     analysis/hot_spots_by_spring.py has run, whether it is in a hot or cold stretch;
  hexagons_10km      the segments summed up in 10 km hexagons (5 segments or more): segments, km, the ground-weighted
                     and the length-weighted median % less green;
  sample_segments    the sample segments measured image by image, with every index's 0-50 m gap (same land cover,
                     median of 2018-2026; corridor_sample_v1_9springs_pooled);
  ecoregions         EPA Level III ecoregions with the headline per ecoregion and its 95% interval (headline_D50);
  spills             one row per spill event since 2010 (172), with where it stands in the natural-land test (D48)
                     and the team photo check's answer where there is one;
  example_rings      the five measured rings of one example segment (EXAMPLE).

Run order (RUN_ORDER.md, stage 5): after every_pipeline_record.py and ecoregion_bootstrap.py --corridor (step 4.6),
then publish/project_database.py. analysis/hot_spots_by_spring.py reads this dataset; run this script once more after it
to fill the `stretch` field (the second run changes nothing else).

Usage: python publish/map_data.py [--out FOLDER]   (default: <project>/outputs/maps/Group 10 map data)

Split out of the team's document script (docs/handout.py --map-data, Oct 21-22, not in this repository) on Nov 27,
2026. The ecoregion and spill layers used to be copied from the talk and web map pack; they are now built here with
the same code (map_pack, Nov 14 version).
"""

import argparse
import os
import shutil
import stat
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import shapely

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(CODE / "analysis"))
from common.config import ECOREGIONS, P, R, S, SAMPLE  # noqa: E402

OUT = P / "outputs" / "maps" / "Group 10 map data"
HEX_ACROSS_M = 10_000  # hexagons 10 km across the flats
EXAMPLE = "373-000942-35-0-11"  # a confirmed cleared strip through pine forest (position-check survey)
SPILL_CHECK = P / "outputs" / "checks" / "spill_check"
D50_TABLE = R / "every_pipeline_record" / "headline_D50" / "headline.csv"
D50_STATE = ["Texas", "Texas, lone pipes", "Texas, shared corridors"]


def ecoregion_headline() -> pd.DataFrame:
    """The headline per ecoregion (per km of corridor ground), with the headline interval: the wider of the permit and
    spatial-block intervals (ecoregion_bootstrap.py --corridor)."""
    t = pd.read_csv(D50_TABLE)
    t = t[(t["estimand"] == "per km of corridor ground") & (t["clusters"] == t["headline_interval_from"])]
    return t[~t["group"].isin(D50_STATE)].set_index("group")


def spill_groups() -> pd.Series:
    """Where each re-matched spill since 2010 stands in the natural-land test (D48): tested, on natural land but with no
    natural spot to compare, or left out (and why). A report merged into a tested site is dropped (shown once)."""
    import spills as sp

    pop = pd.read_csv(R / "h2_landsat_v2" / "spills_population.csv").set_index("spill_id")
    eff = pd.read_csv(R / "h2_landsat_v2" / "effects.csv")
    _, meta = sp.v2_record("spills_2010_v2")
    merged = {x for v in sp.merged_in(eff, meta).values() for x in v}
    tested = set(eff.loc[(eff["index"] == "NDVI") & eff["E1"].notna(), "spill_id"]) - merged
    kind = pd.Series("Left out: on crops, water, built-up, barren or wetland", index=pop.index)
    kind[~pop["keep_rules"]] = "Left out: no matching line, or nothing reached soil or water"
    kind[pop["keep_rules"] & pop["spill_site_eligible"]] = (
        "Natural land, not testable (no matching spot, or no spring after yet)"
    )
    kind[kind.index.isin(tested)] = "Tested on natural land"
    return kind.drop(index=[s for s in merged if s in kind.index])


def event_spills(places: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """One row per spill event (plan D50: reports within 50 m and 30 days are one event; 172 events at 171 places):
    the event's own date, barrels and cause, the product PHMSA reports, and the place's point, test group and photo
    check. The same rows as the Project database's spills layer (publish/project_database.py spills_layer)."""
    ev = pd.read_csv(R / "spill_events" / "events.csv")
    ev = ev[ev["spill_id"] == ev["event_id"]].reset_index(drop=True)
    by_id = places.set_index("spill_id")
    at_place = ev.groupby("place_id")["event_id"].agg(list)
    pick = [
        e if e in by_id.index else next(o for o in at_place[p] if o in by_id.index)
        for e, p in zip(ev["event_id"], ev["place_id"])
    ]
    out = by_id.loc[pick].reset_index(drop=True)
    audit = pd.read_csv(R / "data_rules" / "spill_line_audit.csv", usecols=["spill_id", "phmsa_product"])
    out.insert(0, "spill_id", ev["event_id"])
    out["date"], out["barrels"], out["cause"] = ev["event_date"], ev["event_barrels"], ev["cause"].str.title()
    out["product"] = out["spill_id"].map(audit.drop_duplicates("spill_id").set_index("spill_id")["phmsa_product"])
    return gpd.GeoDataFrame(out[list(places.columns)], geometry="geometry", crs=places.crs)


def photo_answers() -> pd.DataFrame:
    """The team photo check's answers (discovery/spill_check.py answer workbooks), one row per answered site."""
    import openpyxl

    rows = []
    for f in sorted(SPILL_CHECK.glob("Spill check - answers - Booklet *.xlsx")):
        v = list(openpyxl.load_workbook(f, data_only=True).active.iter_rows(values_only=True))
        rows.append(pd.DataFrame(v[1:], columns=v[0]))
    if not rows:  # no workbooks: the answers as recorded in the repository (the same rows, without the free-text Notes)
        recorded = CODE / "discovery" / "inputs" / "photo_check_answers.csv"
        print(f"no answer workbooks in {SPILL_CHECK}: using {recorded}", file=sys.stderr)
        rows = [pd.read_csv(recorded).drop(columns="booklet")]
    return pd.concat(rows).dropna(subset=["New damage in Photo B?"]).set_index("Site")


def spills_layer() -> gpd.GeoDataFrame:
    """Every spill event since 2010 by where it stands in the tests, with the photo check's answer (WGS 84 points,
    reprojected by the caller)."""
    kind = spill_groups()
    s = pyogrio.read_dataframe(S / "spills_2010_v2.gpkg", layer="spills_matched")
    s = s[s["spill_id"].isin(kind.index)].to_crs(4326)
    s2 = set(
        pyogrio.read_dataframe(
            S / "spills_statewide_v2.gpkg", layer="spills_matched", columns=["spill_id"], read_geometry=False
        )["spill_id"]
    )
    pc = photo_answers()
    seen = s["spill_id"].map(pc["New damage in Photo B?"])
    out = gpd.GeoDataFrame(
        {
            "spill_id": s["spill_id"].to_numpy(),
            "date": pd.to_datetime(s["date"]).dt.strftime("%Y-%m-%d").to_numpy(),
            "barrels": s["barrels"].round(1).to_numpy(),
            "product": s["commodity_group"].to_numpy(),
            "cause": s["cause"].str.title().to_numpy(),
            "ecoregion": s["ecoregion"].to_numpy(),
            "test_group": s["spill_id"].map(kind).to_numpy(),
            "s2_set": s["spill_id"].isin(s2).map({True: "yes", False: "no"}).to_numpy(),
            "photo_dmg": seen.fillna("not checked").to_numpy(),
            "photo_what": s["spill_id"].map(pc["What is it?"]).where(seen == "Yes").fillna("").to_numpy(),
        },
        geometry=s.geometry.to_numpy(),
        crs=4326,
    )
    return event_spills(out)


def ecoregions_layer() -> gpd.GeoDataFrame:
    """EPA Level III ecoregions (simplified 200 m) with the headline per ecoregion, as % less green (positive = less
    green) and its 95% interval."""
    eco = gpd.read_file(ECOREGIONS).to_crs(6579).dissolve("us_l3name").reset_index()
    h = ecoregion_headline()
    simple = eco.geometry.simplify(200)
    # every shape as a MultiPolygon: a File Geodatabase layer holds one geometry type (the old web map pack did this
    # when it wrote its GeoPackage)
    simple = simple.apply(lambda g: shapely.MultiPolygon([g]) if g.geom_type == "Polygon" else g)
    return gpd.GeoDataFrame(
        {
            "ecoregion": eco["us_l3name"],
            "pct_less": eco["us_l3name"].map(h["pct_less"]).round(1),
            "pct_lo95": eco["us_l3name"].map(h["pct_lo95"]).round(1),
            "pct_hi95": eco["us_l3name"].map(h["pct_hi95"]).round(1),
        },
        geometry=simple,
        crs=6579,
    ).to_crs(4326)  # the WGS 84 round trip of the old web map pack, kept so the coordinates stay the same


def hexagons(bounds, across: float) -> gpd.GeoDataFrame:
    """Pointy-top hexagons covering bounds (EPSG:6579 m), across m between opposite flats."""
    r = across / np.sqrt(3)
    x0, y0, x1, y1 = bounds
    polys = []
    for row, y in enumerate(np.arange(y0 - r, y1 + 2 * r, 1.5 * r)):
        for x in np.arange(x0 - across + (across / 2 if row % 2 else 0), x1 + across, across):
            a = np.deg2rad(np.arange(30, 390, 60))
            polys.append(shapely.Polygon(np.column_stack([x + r * np.cos(a), y + r * np.sin(a)])))
    return gpd.GeoDataFrame(geometry=polys, crs=6579)


def remove_gdb(gdb: Path):
    """Delete an old File Geodatabase. Google Drive marks synced folders read-only: unlock first."""
    for root, dirs, files in os.walk(gdb):
        for n in dirs + files:
            os.chmod(os.path.join(root, n), stat.S_IWRITE)
    os.chmod(gdb, stat.S_IWRITE)
    shutil.rmtree(gdb)


def map_data(out: Path = OUT) -> dict:
    import ecoregion_bootstrap as eb
    import every_pipeline_record as epr
    from common.stats import wmedian

    out.mkdir(parents=True, exist_ok=True)
    d = epr.load().set_index("segment_id")
    # the headline's own inputs: each segment's 2018-2026 median gap and nearby NDVI (rule 1), and ONE statewide
    # baseline, the ground-weighted median nearby NDVI (D50: a segment counts 1 / the measured lines within 50 m)
    e = eb.data().set_index("segment_id")
    sh = eb.sharing().set_index("segment_id")
    ground = e["piece_m"] / sh["n_census"].reindex(e.index).fillna(1)
    base = wmedian(e["comp"].to_numpy(float), ground.to_numpy(float))
    gap = epr.on_s2_scale(d.reset_index())  # segments x springs, NDVI gap
    years = list(epr.YEARS)
    vals = pd.DataFrame(np.round(-100 * gap / base, 2), index=d.index, columns=[f"pct_less_{y}" for y in years])
    vals["ndvi_gap"] = e["gap"].reindex(d.index).round(4)
    vals["pct_less"] = (-100 * e["gap"] / base).reindex(d.index).round(2)
    vals["ndvi_near_2026"] = np.round(d["S2026_comp"] + d["S2026"], 4)
    vals["ndvi_far_2026"] = np.round(d["S2026_comp"], 4)
    st = pd.read_csv(R / "every_pipeline_record" / "strips.csv").set_index("segment_id")
    vals["strip_appeared"] = st["appeared"].reindex(vals.index)
    sample_ids = set(
        pyogrio.read_dataframe(SAMPLE / "sample.gpkg", layer="segments", read_geometry=False, columns=["segment_id"])[
            "segment_id"
        ]
    )
    vals["in_sample"] = vals.index.isin(sample_ids).astype(int)
    vals["n_lines"] = sh["n_lines"].reindex(vals.index)  # RRC lines within 50 m, itself included
    vals["shared"] = (vals["n_lines"] >= 2).astype(int)
    vals["ground_weight"] = (1 / sh["n_census"].reindex(vals.index)).round(3)
    vals["same_trench"] = sh["twin"].reindex(vals.index).fillna(False).astype(int)
    al = R / "space_time_census" / "along_line.csv"
    if al.exists():
        b = pd.read_csv(al, usecols=["segment_id", "gi_bin"]).set_index("segment_id")["gi_bin"].reindex(vals.index)
        vals["stretch"] = np.select([b >= 2, b <= -2], ["hot", "cold"], "")
    else:
        print(
            "Note: no space_time_census/along_line.csv yet; the stretch field is left out (run "
            "analysis/hot_spots_by_spring.py, then this script again)."
        )
    keep = {
        "segment_id": "segment_id",
        "line_uid": "line_id",
        "OPER_NM": "operator",
        "SYS_NM": "system_name",
        "T4PERMIT": "t4_permit",
        "commodity": "commodity",
        "service": "service",
        "diameter_in": "diameter_in",
        "status": "status",
        "location_accuracy": "map_accuracy",
        "county_fips": "county_fips",
        "ecoregion": "ecoregion",
        "piece_m": "length_m",
    }
    segs = eb.measured_segments(vals.index, list(keep)).rename(columns=keep)
    segs = gpd.GeoDataFrame(segs.join(vals, on="segment_id"), geometry="geometry", crs=6579)
    segs["length_m"] = segs["length_m"].round(1)

    grid = hexagons(segs.total_bounds, HEX_ACROSS_M)
    mids = gpd.GeoDataFrame(
        segs[["length_m", "pct_less", "ground_weight"]],
        geometry=segs.geometry.interpolate(0.5, normalized=True),
        crs=6579,
    )
    j = gpd.sjoin(mids, grid, predicate="within")
    rows = []
    for h, g in j.groupby("index_right"):
        ok = g["pct_less"].notna()
        if ok.sum() >= 5:
            gw = (g["length_m"] * g["ground_weight"].fillna(1)).to_numpy()
            rows.append(
                {
                    "hex": h,
                    "segments": int(ok.sum()),
                    "pipe_km": round(g["length_m"].sum() / 1000, 1),
                    "ground_km": round(gw.sum() / 1000, 1),
                    "pct_less": round(wmedian(g.loc[ok, "pct_less"].to_numpy(), gw[ok.to_numpy()]), 2),
                    "pct_less_per_pipe": round(
                        wmedian(g.loc[ok, "pct_less"].to_numpy(), g.loc[ok, "length_m"].to_numpy()), 2
                    ),
                }
            )
    hx = grid.loc[[r["hex"] for r in rows]].assign(**pd.DataFrame(rows).set_index("hex")).reset_index(drop=True)

    cs = pd.read_csv(
        R / "corridor_sample_v1_9springs_pooled" / "segment_spring.csv",
        usecols=["segment_id", "year", "ring", "index", "diff_same_lc"],
    )
    cs = cs[cs["ring"] == "0-50 m"].groupby(["segment_id", "index"])["diff_same_lc"].median().unstack()
    cs.columns = [f"{c.lower()}_gap" for c in cs.columns]
    smp = pyogrio.read_dataframe(
        SAMPLE / "sample.gpkg", layer="segments", columns=["segment_id", "OPER_NM", "commodity"]
    ).rename(columns={"OPER_NM": "operator"})
    smp = smp.join(cs.round(4), on="segment_id", how="inner")
    smp = smp.merge(segs[["segment_id", "ecoregion"]], on="segment_id", how="left")

    ex = gpd.read_file(SAMPLE / "sample.gpkg", layer="rings", where=f"segment_id = '{EXAMPLE}'")[
        ["segment_id", "ring", "inner_m", "outer_m", "comparison", "geometry"]
    ]
    ex["comparison"] = ex["comparison"].astype(int)
    layers = {
        "pipeline_segments": segs,
        "hexagons_10km": hx,
        "sample_segments": smp,
        "ecoregions": ecoregions_layer().to_crs(6579),
        "spills": spills_layer().to_crs(6579),
        "example_rings": ex,
    }
    gpkg, gdb = out / "Group 10 map data.gpkg", out / "Group 10 map data.gdb"
    gpkg.unlink(missing_ok=True)
    if gdb.exists():
        remove_gdb(gdb)
    for name, g in layers.items():
        pyogrio.write_dataframe(g, gpkg, layer=name, driver="GPKG")
        pyogrio.write_dataframe(g, gdb, layer=name, driver="OpenFileGDB")
    counts = {k: len(v) for k, v in layers.items()}
    print(counts, f"GeoPackage {gpkg.stat().st_size / 1e6:.0f} MB -> {out}")
    return counts


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=OUT, help=f"folder to write (default {OUT})")
    map_data(ap.parse_args().out)
