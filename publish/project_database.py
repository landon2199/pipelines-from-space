"""The team's project database: one GeoPackage with the current results as map layers and tables, a 1 km raster, and
one symbology file, so every map uses the same classes and colors.

Rebuilt Nov 9, 2026. The Oct 10 version measured one spring (2026) and used the
clearing-width calibration and the 9% strip, both dropped later; this version holds only current results:
  pipeline_segments   the census: all 296,191 segments with a clean comparison ring, 2018-2026 gap and % less green per
                      segment, every spring 2008-2026, D50 corridor sharing (ground_weight). Its ground-weighted median
                      (weight = length_m x ground_weight) is the 1.8% headline (every_pipeline_record/headline_D50).
  hexagons_10km       the census summed in 10 km hexagons (use these for result maps; single segments are noisy)
  counties            the same per county (ground-weighted median, counties with 20 km or more of corridor ground)
  ecoregions          the headline per EPA Level III ecoregion with its 95% interval (headline_D50/headline.csv)
  sample_segments     the 3,481 sample segments measured image by image, every index's 0-50 m gap
  spills              every PHMSA spill event since 2010 (D50 events), the product PHMSA reports, where it stands in the
                      H2 tests, and each tested spill's own natural-land result (E1, E2) in Sentinel-2 and Landsat
  methane_plumes      Carbon Mapper (noncommercial use only), NASA EMIT and Google MAPL-EMIT plumes
Tables: about_layers, headline (headline_D50), by_ecoregion and by_spring (every_pipeline_record), h2_tests (both
sensors, natural land). Raster: pct_less_1km.tif (Cloud-Optimized GeoTIFF).

Inputs are results already made (nothing new from Earth Engine). The census, hexagon, sample and spill-point layers are
read from outputs/maps/Group 10 map data/Group 10 map data.gpkg (written by publish/map_data.py from
every_pipeline_record and headline_D50), so the two GeoPackages always agree; rebuild this one after that one.
Writes projects/Project database/. Usage: python project_database.py
"""

import hashlib
import json
import shutil
import sqlite3
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import rasterio
from rasterio.transform import from_origin

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.config import ECOREGIONS, P, R  # noqa: E402
from common.stats import wmedian  # noqa: E402

OUT = P / "Project database"
GPKG = OUT / "Group10_pipeline_project.gpkg"
TIF = OUT / "pct_less_1km.tif"
MAP = P / "outputs" / "maps" / "Group 10 map data" / "Group 10 map data.gpkg"
CRS = 6579
MIN_GROUND_KM = 20  # counties with less corridor ground than this get no value (too few segments)

SYMBOLOGY = {
    "segments": {
        "field": "pct_less",
        "title": "How much less green within 50 m of the pipe than matched land nearby (%, 2018-2026)",
        "note": "Positive = less green beside the pipe. One segment's own number is noisy (a fire, a clear-cut, a "
        "mis-mapped line): use segments to explore; map results with hexagons, counties or ecoregions.",
        "classes": [
            {
                "label": "Much less green (50% or more)",
                "min": 50,
                "max": 1000,
                "color": "#6b3a07",
                "width_mm": 0.9,
                "dash": False,
            },
            {
                "label": "Less green (25% to 50%)",
                "min": 25,
                "max": 50,
                "color": "#e07b39",
                "width_mm": 0.6,
                "dash": False,
            },
            {
                "label": "About the same (-25% to 25%)",
                "min": -25,
                "max": 25,
                "color": "#bdbdbd",
                "width_mm": 0.25,
                "dash": False,
            },
            {
                "label": "Greener beside the pipe (25% or more)",
                "min": -1000,
                "max": -25,
                "color": "#2a78d6",
                "width_mm": 0.35,
                "dash": True,
            },
        ],
    },
    "areas": {
        "field": "pct_less",
        "title": "Pipeline corridors vs. matched land nearby, summarized (% less green)",
        "note": "Ground-weighted median over many segments (shared corridors count once, plan D50), so the classes can be finer.",
        "classes": [
            {"label": "10% or more", "min": 10, "max": 1000, "color": "#6b3a07", "hatch": False},
            {"label": "5% to 10%", "min": 5, "max": 10, "color": "#b0521a", "hatch": False},
            {"label": "2.5% to 5%", "min": 2.5, "max": 5, "color": "#e07b39", "hatch": False},
            {"label": "1% to 2.5%", "min": 1, "max": 2.5, "color": "#f5b86b", "hatch": False},
            {"label": "0% to 1%", "min": 0, "max": 1, "color": "#fbe3c0", "hatch": False},
            {"label": "Greener beside the pipe (below 0%)", "min": -1000, "max": 0, "color": "#c6dbef", "hatch": True},
        ],
        "no_data": {
            "label": f"Too little pipe to measure (under {MIN_GROUND_KM} km of corridor ground)",
            "color": "#ffffff",
        },
    },
    "methane": {
        "field": "source",
        "title": "Methane plumes",
        "categories": [
            {"value": "Carbon Mapper", "color": "#2a78d6", "shape": "circle", "size_mm": 1.6},
            {"value": "NASA EMIT", "color": "#eb6834", "shape": "triangle", "size_mm": 2.0},
            {"value": "Google MAPL-EMIT", "color": "#1baf7a", "shape": "square", "size_mm": 1.7},
        ],
        "credit": "Data by Carbon Mapper® (noncommercial use only). NASA EMIT (JPL, LP DAAC). MAPL-EMIT: this dataset is produced by Google (CC BY 4.0).",
    },
    "spills": {
        "title": "Reported spills (PHMSA)",
        "field": "test_group",
        "color": "#000000",
        "outline": "#ffffff",
        "shape": "star",
        "size_mm": 3.2,
    },
    "checks": {
        "palettes": "Validated with the dataviz palette validator (colorblind separation, normal vision) and for "
        "black-and-white print (lightness steps); classes that would merge in gray print carry a "
        "second cue: line width, dashes, hatching or shape."
    },
}


def label(pct, classes):
    out = np.full(len(pct), None, dtype=object)
    for c in classes:
        out[(pct >= c["min"]) & (pct < c["max"])] = c["label"]
    return out


def sha256(f: Path) -> str:
    h = hashlib.sha256()
    with open(f, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def counties_layer(seg: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    tracts = gpd.read_file(f"zip://{P / 'data' / 'svi' / 'tl_2022_48_tract.zip'}")[["COUNTYFP", "geometry"]].to_crs(CRS)
    counties = tracts.dissolve("COUNTYFP", as_index=False)
    svi = pd.read_csv(P / "data" / "svi" / "Texas.csv", usecols=["STCNTY", "COUNTY"]).drop_duplicates("STCNTY")
    svi["COUNTYFP"] = svi["STCNTY"].astype(str).str[-3:]
    counties = counties.merge(svi[["COUNTYFP", "COUNTY"]], on="COUNTYFP", how="left").rename(
        columns={"COUNTY": "county"}
    )
    s = seg[["county_fips", "length_m", "ground_weight", "pct_less"]].copy()
    s["COUNTYFP"] = s["county_fips"].astype(str).str.split(".").str[0].str.zfill(5).str[-3:]
    rows = []
    for fp, g in s.groupby("COUNTYFP"):
        ok = g["pct_less"].notna()
        gw = (g["length_m"] * g["ground_weight"].fillna(1)).to_numpy(float)
        ground_km = gw[ok.to_numpy()].sum() / 1000
        rows.append(
            {
                "COUNTYFP": fp,
                "segments": int(ok.sum()),
                "pipe_km": round(g["length_m"].sum() / 1000, 1),
                "ground_km": round(ground_km, 1),
                "pct_less": round(wmedian(g.loc[ok, "pct_less"].to_numpy(float), gw[ok.to_numpy()]), 2)
                if ground_km >= MIN_GROUND_KM
                else np.nan,
            }
        )
    counties = counties.merge(pd.DataFrame(rows), on="COUNTYFP", how="left")
    counties["class"] = label(counties["pct_less"].to_numpy(), SYMBOLOGY["areas"]["classes"])
    counties["class"] = counties["class"].fillna(SYMBOLOGY["areas"]["no_data"]["label"])
    return counties[["COUNTYFP", "county", "segments", "pipe_km", "ground_km", "pct_less", "class", "geometry"]]


def ecoregions_layer(headline: pd.DataFrame) -> gpd.GeoDataFrame:
    eco = gpd.read_file(ECOREGIONS).to_crs(CRS)
    name = "us_l3name" if "us_l3name" in eco else [c for c in eco.columns if "name" in c.lower()][0]
    eco = eco.dissolve(name, as_index=False).rename(columns={name: "ecoregion"})
    # one row per ecoregion: the headline estimand, with the interval the headline uses for that group
    h = headline[
        (headline["estimand"] == "per km of corridor ground")
        & (headline["clusters"] == headline["headline_interval_from"])
    ]
    h = h.rename(columns={"group": "ecoregion", "clusters": "interval_from"})
    h = h[h["ecoregion"].isin(eco["ecoregion"])]
    assert h["ecoregion"].is_unique, "headline.csv: more than one headline row per ecoregion"
    eco = eco.merge(
        h[
            [
                "ecoregion",
                "segments",
                "ground_km",
                "gap",
                "comparison_ndvi",
                "pct_less",
                "pct_lo95",
                "pct_hi95",
                "interval_from",
            ]
        ],
        on="ecoregion",
        how="left",
    )
    for c in ["gap", "comparison_ndvi"]:
        eco[c] = eco[c].round(5)
    for c in ["ground_km", "pct_less", "pct_lo95", "pct_hi95"]:
        eco[c] = eco[c].round(2)
    eco["class"] = label(eco["pct_less"].to_numpy(), SYMBOLOGY["areas"]["classes"])
    eco["class"] = eco["class"].fillna("No measured pipe")
    return eco[
        [
            "ecoregion",
            "segments",
            "ground_km",
            "gap",
            "comparison_ndvi",
            "pct_less",
            "pct_lo95",
            "pct_hi95",
            "interval_from",
            "class",
            "geometry",
        ]
    ]


def spills_layer() -> gpd.GeoDataFrame:
    """One point per D50 spill event (172 events at 171 places), with the product PHMSA reports (Nov 7 fix) and each
    tested spill's own natural-land result, NDVI and NDMI E1 and E2, in Sentinel-2 and in Landsat."""
    places = pyogrio.read_dataframe(MAP, layer="spills").to_crs(CRS)
    ev = pd.read_csv(R / "spill_events" / "events.csv")
    ev = ev[ev["spill_id"] == ev["event_id"]][
        ["event_id", "event_date", "event_barrels", "reports", "place_id", "cause"]
    ]
    # the place point and its attributes: the event's own row, else the row of another event at the same place
    by_id = places.set_index("spill_id")
    place_of = ev.set_index("event_id")["place_id"]
    pick = {
        e: (
            e
            if e in by_id.index
            else next(o for o in ev.loc[ev["place_id"] == place_of[e], "event_id"] if o in by_id.index)
        )
        for e in ev["event_id"]
    }
    base = by_id.loc[
        [pick[e] for e in ev["event_id"]], ["ecoregion", "test_group", "s2_set", "photo_dmg", "photo_what", "geometry"]
    ].reset_index(drop=True)
    sp = pd.concat(
        [
            ev.reset_index(drop=True).rename(
                columns={"event_id": "spill_id", "event_date": "date", "event_barrels": "barrels"}
            ),
            base,
        ],
        axis=1,
    )
    sp["cause"] = sp["cause"].str.title()
    audit = pd.read_csv(R / "data_rules" / "spill_line_audit.csv", usecols=["spill_id", "phmsa_product"])
    sp["product"] = sp["spill_id"].map(audit.drop_duplicates("spill_id").set_index("spill_id")["phmsa_product"])
    sp["barrels_50_or_more"] = (sp["barrels"] >= 50).astype(int)
    for sensor, tag in (("sentinel2", "s2"), ("landsat", "ls")):
        e = pd.read_csv(R / f"h2_{sensor}_v2" / "effects.csv")
        for idx in ("NDVI", "NDMI"):
            t = e[e["index"] == idx].set_index("spill_id")
            for m in ("E1", "E2"):
                sp[f"{tag}_{idx.lower()}_{m.lower()}"] = sp["spill_id"].map(t[m]).round(4)
        sp[f"{tag}_spots_ndvi_before"] = (
            sp["spill_id"].map(e[e["index"] == "NDVI"].set_index("spill_id")["spots_before"]).round(4)
        )
    cols = [
        "spill_id",
        "date",
        "barrels",
        "barrels_50_or_more",
        "reports",
        "place_id",
        "product",
        "cause",
        "ecoregion",
        "test_group",
        "s2_set",
        "s2_ndvi_e1",
        "s2_ndvi_e2",
        "s2_ndmi_e1",
        "s2_ndmi_e2",
        "s2_spots_ndvi_before",
        "ls_ndvi_e1",
        "ls_ndvi_e2",
        "ls_ndmi_e1",
        "ls_ndmi_e2",
        "ls_spots_ndvi_before",
        "photo_dmg",
        "photo_what",
        "geometry",
    ]
    return gpd.GeoDataFrame(sp[cols], geometry="geometry", crs=CRS)


def methane_layer() -> gpd.GeoDataFrame:
    plumes = []
    for f, src in (
        ("plumes_carbon_1.csv", "Carbon Mapper"),
        ("plumes_emit_2.csv", "NASA EMIT"),
        ("plumes_mapl_emit,_3.csv", "Google MAPL-EMIT"),
    ):
        d = pd.read_csv(R / "methane_three_sources" / f)
        keep_cols = [
            c
            for c in [
                "plume_id",
                "time",
                "lon",
                "lat",
                "instrument",
                "emission_kg_h",
                "max_ppm_m",
                "confidence",
                "gas_line_m",
                "gas_band",
            ]
            if c in d
        ]
        plumes.append(
            d[keep_cols].assign(
                source=src,
                license="noncommercial only; credit Data by Carbon Mapper®"
                if src == "Carbon Mapper"
                else ("CC BY 4.0; produced by Google" if "MAPL" in src else "NASA open data"),
            )
        )
    pl = pd.concat(plumes, ignore_index=True)
    pl["time"] = pl["time"].astype(str)
    return gpd.GeoDataFrame(pl, geometry=gpd.points_from_xy(pl["lon"], pl["lat"]), crs=4326).to_crs(CRS)


def raster(seg: gpd.GeoDataFrame):
    """1 km cells: the ground-weighted mean pct_less of the segments whose middle falls in the cell. pct_less uses one
    statewide baseline, so this equals the cell's ground-weighted mean gap as a % of that baseline."""
    ok = seg[seg["pct_less"].notna()]
    m = ok.geometry.interpolate(0.5, normalized=True)
    x0, y1 = np.floor(m.x.min() / 1000) * 1000, np.ceil(m.y.max() / 1000) * 1000
    cols, nrows = int(np.ceil((m.x.max() - x0) / 1000)) + 1, int(np.ceil((y1 - m.y.min()) / 1000)) + 1
    ci, ri = ((m.x - x0) // 1000).astype(int).to_numpy(), ((y1 - m.y) // 1000).astype(int).to_numpy()
    w = (ok["length_m"] * ok["ground_weight"].fillna(1)).to_numpy(float)
    s, n = np.zeros((nrows, cols)), np.zeros((nrows, cols))
    np.add.at(s, (ri, ci), ok["pct_less"].to_numpy(float) * w)
    np.add.at(n, (ri, ci), w)
    pct = np.where(n > 0, np.clip(s / np.maximum(n, 1e-9), -100, 100), -9999).astype("float32")
    with rasterio.open(
        TIF,
        "w",
        driver="COG",
        width=cols,
        height=nrows,
        count=1,
        dtype="float32",
        crs=f"EPSG:{CRS}",
        transform=from_origin(x0, y1, 1000, 1000),
        nodata=-9999,
        compress="deflate",
    ) as dst:
        dst.write(pct, 1)
        dst.set_band_description(
            1,
            "% less green within 50 m of the pipe than matched land nearby, 2018-2026, "
            "ground-weighted mean per 1 km cell (positive = less green)",
        )
    return int((n > 0).sum())


def main():
    global GPKG
    OUT.mkdir(exist_ok=True)
    final = GPKG
    # build outside Google Drive, then copy the bytes over the old file, so Drive keeps the same file (and its links)
    work = Path.home() / ".geog392" / "build_project_database"
    work.mkdir(parents=True, exist_ok=True)
    GPKG = work / final.name
    GPKG.unlink(missing_ok=True)
    headline = pd.read_csv(R / "every_pipeline_record" / "headline_D50" / "headline.csv")
    seg = pyogrio.read_dataframe(MAP, layer="pipeline_segments").to_crs(CRS)
    seg["class"] = label(seg["pct_less"].to_numpy(), SYMBOLOGY["segments"]["classes"])
    hexes = pyogrio.read_dataframe(MAP, layer="hexagons_10km").to_crs(CRS)
    hexes["class"] = label(hexes["pct_less"].to_numpy(), SYMBOLOGY["areas"]["classes"])
    smp = pyogrio.read_dataframe(MAP, layer="sample_segments").to_crs(CRS)
    layers = {
        "pipeline_segments": seg,
        "hexagons_10km": hexes,
        "counties": counties_layer(seg),
        "ecoregions": ecoregions_layer(headline),
        "sample_segments": smp,
        "spills": spills_layer(),
        "methane_plumes": methane_layer(),
    }
    for name, g in layers.items():
        pyogrio.write_dataframe(g, GPKG, layer=name, driver="GPKG")
    cells = raster(seg)

    h2 = pd.concat(
        [
            pd.read_csv(R / f"h2_{s}_v2" / "h2_tests.csv").assign(sensor=lab)
            for s, lab in (("sentinel2", "Sentinel-2"), ("landsat", "Landsat"))
        ],
        ignore_index=True,
    )
    src = f"Group 10 map data.gpkg (sha256 {sha256(MAP)[:16]})"
    about = pd.DataFrame(
        [
            (
                "pipeline_segments",
                f"Census: every measured 1 km segment with a clean comparison ring ({len(seg):,}). pct_less = % less "
                "green within 50 m than matched land 500-1,000 m away, median of springs 2018-2026, over one statewide baseline; "
                "positive = less green. Its median weighted by length_m x ground_weight is the 1.8% headline. "
                f"pct_less_2008 ... _2026 = each spring (Landsat 2008-2017 on the Sentinel-2 scale). From {src}.",
            ),
            (
                "hexagons_10km",
                "The census in 10 km hexagons (5 or more segments): ground-weighted median pct_less; pct_less_per_pipe "
                "counts each mapped pipe (the old 2.2% way). Use these for result maps.",
            ),
            (
                "counties",
                f"The census per county: ground-weighted median pct_less; blank under {MIN_GROUND_KM} km of corridor ground.",
            ),
            (
                "ecoregions",
                "The headline per EPA Level III ecoregion, per km of corridor ground, with its 95% interval "
                "(every_pipeline_record/headline_D50/headline.csv).",
            ),
            (
                "sample_segments",
                "The sample measured image by image (Sentinel-2 2018-2026), each index's 0-50 m gap, same land "
                "cover, median over the springs (corridor_sample_v1_9springs_pooled).",
            ),
            (
                "spills",
                "Every PHMSA spill event since 2010 (D50: reports within 50 m and 30 days are one event). product = what "
                "PHMSA says spilled. test_group = where it stands in the H2 tests. s2_/ls_ ndvi/ndmi e1/e2 = that spill's own "
                "natural-land result in Sentinel-2 / Landsat: the spill site minus its matched same-line spots, first (e1) and "
                "second (e2) spring after, minus that difference before (BACI); negative = lost more than its spots. Group results "
                "and verdicts: outputs/results/h2_SUMMARY.md (H2 not supported under D48; Sentinel-2 decides).",
            ),
            (
                "methane_plumes",
                "Methane plumes from three sources with distance to the nearest gas line. Carbon Mapper: noncommercial only.",
            ),
            (
                "pct_less_1km.tif",
                "The census in 1 km cells: ground-weighted mean pct_less of the segments whose middle is in the cell.",
            ),
            (
                "headline",
                "every_pipeline_record/headline_D50/headline.csv: the headline statewide and per ecoregion, both estimands.",
            ),
            (
                "by_ecoregion",
                "every_pipeline_record/by_ecoregion.csv: per ecoregion gap, % less green and 2008-2026 trend, PER KM OF MAPPED PIPE (the old weighting, so Southern Texas Plains reads 7.0%); the ecoregions layer is per km of corridor ground (5.5%), like the headline.",
            ),
            ("by_spring", "every_pipeline_record/by_spring.csv: the statewide gap each spring 2008-2026."),
            ("h2_tests", "h2_sentinel2_v2 and h2_landsat_v2 h2_tests.csv: the H2 tests on natural land, both sensors."),
        ],
        columns=["layer", "what_it_is"],
    )
    tables = {
        "about_layers": about,
        "headline": headline,
        "by_ecoregion": pd.read_csv(R / "every_pipeline_record" / "by_ecoregion.csv"),
        "by_spring": pd.read_csv(R / "every_pipeline_record" / "by_spring.csv"),
        "h2_tests": h2,
    }
    with sqlite3.connect(GPKG) as con:
        for name, t in tables.items():
            t.to_sql(name, con, if_exists="replace", index=False)
            con.execute(
                "INSERT OR REPLACE INTO gpkg_contents (table_name, data_type, identifier, description) VALUES (?, 'attributes', ?, ?)",
                (name, name, f"table: {name}"),
            )
    (OUT / "symbology.json").write_text(json.dumps(SYMBOLOGY, ensure_ascii=False, indent=2), encoding="utf-8")
    counts = {k: len(v) for k, v in layers.items()} | {k: len(v) for k, v in tables.items()} | {"raster_cells": cells}
    shutil.copyfile(GPKG, final)
    print(f"wrote {final} ({final.stat().st_size / 1e6:.0f} MB):", counts)
    gw = (seg["length_m"] * seg["ground_weight"].fillna(1)).to_numpy(float)
    ok = seg["pct_less"].notna().to_numpy()
    print(
        "check: ground-weighted median pct_less of pipeline_segments =",
        round(wmedian(seg["pct_less"].to_numpy(float)[ok], gw[ok]), 3),
    )
    print("spills by test_group:", layers["spills"]["test_group"].value_counts().to_dict())
    print(
        "spills with a Sentinel-2 / Landsat NDVI E1:",
        int(layers["spills"]["s2_ndvi_e1"].notna().sum()),
        int(layers["spills"]["ls_ndvi_e1"].notna().sum()),
    )


if __name__ == "__main__":
    main()
