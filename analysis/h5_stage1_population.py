"""H5 stage 1, part 1 (D48): the population of natural hazardous-liquid census segments, the pre-2023 spills placed on
them, and the pre-2023 PHMSA right-of-way releases. Reads no spill dated on or after 2023-01-01 (every read filters the
date inside the read).

REBUILT 2026-11-07 (audit fix 3.1) from the code recorded in outputs/results/h5/run_log_H5.txt, "Block 3" (run-log
lines 145-262), copied here verbatim except for: the hard-coded C:/mydrive paths (now common.config), the output folder
(now an argument), the block wrapped in a function, and the printed output also written to
<out>/run_log_H5_population.txt with a provenance block (common/provenance.py).
Not rebuilt, because they only printed inputs and fitted nothing: Block 0 (file schemas), Block 1 (census attributes),
Block 2 (formats) and Block 4a (which two pre-2023 reports have no spills_population.csv row; the reason is in FREEZE_H5.md).
The rules are in outputs/results/h5/FREEZE_H5.md (Oct 25, 2026; not changed here), sections 1 and 2.

Inputs: results/exploration_2026-10-25/C_features.parquet (census segments), results/exploration_2026-10-12/
3_segment_class.parquet (land cover of each segment's 0-50 m band, NLCD 2021), zones/statewide/<nn>_<ecoregion>.gpkg
(layer segments: every segment piece), zones/statewide/spills_2010_v2.gpkg, results/spills_landsat_2010_rings_v2/
spills_population.csv, and <repository>/outputs/phmsa_texas_accidents.gpkg (PHMSA file updated Sep 3, 2026).
Outputs, in the folder you name: h5_population.parquet, h5_segments_geom.parquet, h5_spills_pre2023.csv,
h5_phmsa_row_pre2023.csv, run_log_H5_population.txt, provenance_H5_population.json. Next: h5_stage1_models.py.

Usage: python analysis/h5_stage1_population.py --out <output folder>
The output folder must not be the original results/h5 folder (the frozen files are never overwritten).
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config as cfg  # noqa: E402
from common.provenance import logged_run  # noqa: E402

PHMSA = cfg.CODE / "outputs" / "phmsa_texas_accidents.gpkg"


def main(OUT):
    # Block 3: the hazardous-liquid census population, its natural-land share, and the pre-2023 spills placed on segments.
    # Spills: every read filtered to dates before 2023-01-01 at load (SQL where, or a filter on the line right after read_csv).
    # (Code passed to python through a scratchpad file because the shell truncates long inline commands; this log is its record.)
    import time
    import warnings
    import hashlib

    warnings.filterwarnings("ignore")
    import numpy as np
    import pandas as pd
    import geopandas as gpd
    import pyogrio

    t0 = time.time()
    R = cfg.R
    S = cfg.S
    CUT = "2023-01-01"
    NAT = [41, 42, 43, 52, 71]

    # ---- population: census segments (has_comparison = 1) on hazardous-liquid lines (every commodity group but natural gas)
    f = pd.read_parquet(R / "exploration_2026-10-25/C_features.parquet")
    print(f"census segments: {len(f):,}")
    f = f[f["commodity_group"] != "Natural gas"].reset_index(drop=True)
    print(f"on hazardous-liquid lines: {len(f):,}  by group: {f['commodity_group'].value_counts().to_dict()}")
    cols = [
        "segment_id",
        "SYSTYPE",
        "interstate_type",
        "location_accuracy",
        "QUALITY_CD",
        "line_km",
        "line_uid",
        "commodity_group",
    ]
    pieces = []
    for p_ in sorted(S.glob("[0-9][0-9]_*.gpkg")):
        pieces.append(pyogrio.read_dataframe(p_, layer="segments", columns=cols + ["has_comparison", "T4PERMIT"]))
    allp = gpd.GeoDataFrame(pd.concat(pieces, ignore_index=True), crs=pieces[0].crs)
    print(f"all segment pieces read: {len(allp):,} ({time.time() - t0:.0f} s), crs {allp.crs.to_epsg()}")
    cen = allp[allp["has_comparison"].astype(int) == 1].drop_duplicates("segment_id").set_index("segment_id")
    for c in ["SYSTYPE", "interstate_type", "location_accuracy", "QUALITY_CD", "line_km", "line_uid"]:
        f[c] = f["segment_id"].map(cen[c])
    assert f["line_uid"].notna().all()

    # natural-land share of the 0-50 m band (NLCD 2021, provisional; class 21 counts as not natural until the D46 exports land)
    cl = pd.read_parquet(
        R / "exploration_2026-10-12/3_segment_class.parquet", columns=["segment_id", "landcover", "ring_px"]
    )
    cl = cl[cl["segment_id"].isin(set(f["segment_id"]))]
    tot = cl.groupby("segment_id")["ring_px"].sum()
    grp = {
        "forest": [41, 42, 43],
        "shrub": [52],
        "grass": [71],
        "pasture": [81],
        "crops": [82],
        "wetland": [90, 95],
        "developed": [21, 22, 23, 24],
        "water_barren": [11, 31],
    }
    for k, v in grp.items():
        f[f"share_{k}"] = (
            f["segment_id"].map(cl[cl["landcover"].isin(v)].groupby("segment_id")["ring_px"].sum() / tot).fillna(0)
        )
    f["natural_share"] = (
        f["segment_id"].map(cl[cl["landcover"].isin(NAT)].groupby("segment_id")["ring_px"].sum() / tot).fillna(0)
    )
    f["has_landcover"] = f["segment_id"].isin(tot.index)
    f.loc[~f["has_landcover"], [c for c in f.columns if c.startswith("share_")] + ["natural_share"]] = np.nan
    f["natural"] = f["natural_share"].fillna(0) >= 0.5
    print(
        f"HL segments with band land cover: {f['has_landcover'].sum():,}; natural (>= half the band forest/shrub/grass): {f['natural'].sum():,}; "
        f"not natural: {(f['has_landcover'] & ~f['natural']).sum():,}; no land-cover row: {(~f['has_landcover']).sum():,}"
    )
    print("natural segments by group:", f[f["natural"]]["commodity_group"].value_counts().to_dict())
    print("natural segments by service/status:", f[f["natural"]].groupby(["service", "status"]).size().to_dict())
    print("natural segments: T-4 systems", f.loc[f["natural"], "T4PERMIT"].nunique())

    # geometry of the HL census segments (for the 1 km rule in stage 2) and of every HL piece (for placing releases)
    hlp = allp[allp["commodity_group"] != "Natural gas"].copy()
    geom = gpd.GeoDataFrame(
        f[["segment_id"]].merge(cen[["geometry"]].reset_index(), on="segment_id", how="left"),
        geometry="geometry",
        crs=allp.crs,
    )
    assert geom.geometry.notna().all()
    geom.to_parquet(OUT / "h5_segments_geom.parquet")

    # ---- D30 spills (re-matched set, v2), before 2023 only
    V2 = S / "spills_2010_v2.gpkg"
    sm = pyogrio.read_dataframe(V2, layer="spills_matched", where=f"date < '{CUT}'")
    su = pyogrio.read_dataframe(V2, layer="spills_unmatched", where=f"date < '{CUT}'")
    pop = pd.read_csv(R / "spills_landsat_2010_rings_v2/spills_population.csv")
    pop = pop[pd.to_datetime(pop["date"]) < CUT]
    assert (pd.to_datetime(sm["date"]) < CUT).all() and (pd.to_datetime(su["date"]) < CUT).all()
    sp = pd.concat([sm.assign(layer="matched"), su.to_crs(sm.crs).assign(layer="unmatched")], ignore_index=True)
    sp = gpd.GeoDataFrame(sp, geometry="geometry", crs=sm.crs).to_crs(allp.crs)
    print(
        f"D30 spills before 2023: {len(sp)} ({(sp['layer'] == 'matched').sum()} matched, {(sp['layer'] == 'unmatched').sum()} never matched)"
    )
    sp = sp.merge(
        pop[["spill_id", "spill_circle_natural", "spill_circle_wetland", "keep_rules", "spill_site_eligible"]],
        on="spill_id",
        how="left",
    )
    print("spills missing from spills_population.csv:", int(sp["spill_circle_natural"].isna().sum()))
    # place each spill on its corrected line: the piece of that line nearest the spill point
    seg_of, d_of, why = [], [], []
    by_line = {k: v for k, v in allp.groupby("line_uid")}
    for _, r in sp.iterrows():
        L = r.get("rrc_line_corrected")
        if pd.isna(L) or L not in by_line:
            seg_of.append(None)
            d_of.append(np.nan)
            why.append("no corrected line")
            continue
        pc = by_line[L]
        dd = pc.distance(r.geometry).to_numpy()
        j = int(np.argmin(dd))
        seg_of.append(pc.iloc[j]["segment_id"])
        d_of.append(dd[j])
        if int(pc.iloc[j]["has_comparison"]) != 1:
            why.append("piece at the spill not in the census")
        elif pc.iloc[j]["commodity_group"] == "Natural gas":
            why.append("corrected line coded natural gas")
        else:
            why.append("on an HL census segment")
    sp["segment_id"], sp["m_to_piece"], sp["placement"] = seg_of, d_of, why
    sp["seg_natural"] = sp["segment_id"].map(f.set_index("segment_id")["natural"]).fillna(False).astype(bool)
    sp["site_natural"] = sp["spill_circle_natural"] >= 0.5
    sp["x"], sp["y"] = sp.geometry.x, sp.geometry.y
    sp["year"] = pd.to_datetime(sp["date"]).dt.year
    sp["T4PERMIT_seg"] = sp["segment_id"].map(f.set_index("segment_id")["T4PERMIT"])
    sp["T4PERMIT_line"] = sp["rrc_line_corrected"].map(
        allp.drop_duplicates("line_uid").set_index("line_uid")["T4PERMIT"]
    )
    print(sp["placement"].value_counts().to_dict())
    on = sp["placement"] == "on an HL census segment"
    print(
        f"on HL census segments: {on.sum()}; of these spill site natural (50 m circle >= half natural): {(on & sp['site_natural']).sum()}; "
        f"segment natural: {(on & sp['seg_natural']).sum()}; both: {(on & sp['site_natural'] & sp['seg_natural']).sum()}"
    )
    sp["primary_label"] = on & sp["site_natural"] & sp["seg_natural"]
    print("primary-label spills by year:", sp[sp["primary_label"]].groupby("year").size().to_dict())
    print(
        "primary-label spills 50+ bbl:",
        int((sp["primary_label"] & (sp["barrels"] >= 50)).sum()),
        "; distinct segments:",
        sp.loc[sp["primary_label"], "segment_id"].nunique(),
    )
    print(
        "piece distance (m) for placed spills: median",
        np.nanmedian(sp.loc[on, "m_to_piece"]),
        "max",
        np.nanmax(sp.loc[on, "m_to_piece"]),
    )
    keep = [
        "spill_id",
        "report_number",
        "date",
        "year",
        "barrels",
        "commodity",
        "layer",
        "rrc_line_corrected",
        "corrected_by",
        "segment_id",
        "m_to_piece",
        "placement",
        "seg_natural",
        "spill_circle_natural",
        "spill_circle_wetland",
        "site_natural",
        "primary_label",
        "T4PERMIT_seg",
        "T4PERMIT_line",
        "x",
        "y",
    ]
    sp[keep].to_csv(OUT / "h5_spills_pre2023.csv", index=False)

    # ---- all PHMSA right-of-way releases (any product, any size), before 2023 only
    ph = pyogrio.read_dataframe(
        PHMSA,
        where="IYEAR < 2023",
        columns=[
            "REPORT_NUMBER",
            "IYEAR",
            "LOCAL_DATETIME",
            "LOCATION_TYPE",
            "COMMODITY_RELEASED_TYPE",
            "UNINTENTIONAL_RELEASE_BBLS",
        ],
    )
    ph["date"] = pd.to_datetime(ph["LOCAL_DATETIME"], format="%m/%d/%Y %H:%M", errors="coerce")
    print("PHMSA dates that did not parse:", int(ph["date"].isna().sum()))
    ph = (
        ph[(ph["date"] < CUT) & ph["LOCATION_TYPE"].fillna("").str.contains("RIGHT-OF-WAY")]
        .to_crs(allp.crs)
        .reset_index(drop=True)
    )
    print(
        f"PHMSA right-of-way releases before 2023: {len(ph)}; by product {ph['COMMODITY_RELEASED_TYPE'].str[:20].value_counts().to_dict()}"
    )
    near = gpd.sjoin_nearest(
        ph[["REPORT_NUMBER", "geometry"]],
        hlp[["segment_id", "has_comparison", "geometry"]],
        how="left",
        max_distance=100,
        distance_col="m_to_piece",
    )
    near = near.sort_values("m_to_piece").drop_duplicates("REPORT_NUMBER").set_index("REPORT_NUMBER")
    ph["segment_id"] = ph["REPORT_NUMBER"].map(near["segment_id"])
    ph["m_to_piece"] = ph["REPORT_NUMBER"].map(near["m_to_piece"])
    ph["in_census"] = ph["REPORT_NUMBER"].map(near["has_comparison"]).fillna(0).astype(int) == 1
    ph["seg_natural"] = ph["segment_id"].map(f.set_index("segment_id")["natural"]).fillna(False).astype(bool)
    ph["label"] = ph["in_census"] & ph["seg_natural"]
    ph["year"] = ph["date"].dt.year
    ph["x"], ph["y"] = ph.geometry.x, ph.geometry.y
    print(
        f"  within 100 m of an HL piece: {ph['segment_id'].notna().sum()}; that piece in the census: {ph['in_census'].sum()}; natural segment: {ph['label'].sum()} "
        f"({ph.loc[ph['label'], 'segment_id'].nunique()} segments)"
    )
    pd.DataFrame(ph.drop(columns="geometry")).to_csv(OUT / "h5_phmsa_row_pre2023.csv", index=False)

    f.to_parquet(OUT / "h5_population.parquet", index=False)
    for fn in [
        "h5_population.parquet",
        "h5_segments_geom.parquet",
        "h5_spills_pre2023.csv",
        "h5_phmsa_row_pre2023.csv",
    ]:
        print(fn, hashlib.sha256((OUT / fn).read_bytes()).hexdigest())
    print(f"block 3 done ({time.time() - t0:.0f} s)")


INPUTS = {
    "C_features.parquet": cfg.R / "exploration_2026-10-25" / "C_features.parquet",
    "3_segment_class.parquet": cfg.R / "exploration_2026-10-12" / "3_segment_class.parquet",
    "spills_2010_v2.gpkg": cfg.S / "spills_2010_v2.gpkg",
    "spills_population.csv (v2 rings)": cfg.R / "spills_landsat_2010_rings_v2" / "spills_population.csv",
    "phmsa_texas_accidents.gpkg": PHMSA,
}
INPUTS.update({p.name: p for p in sorted(cfg.S.glob("[0-9][0-9]_*.gpkg"))})


def cli(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True, type=Path, help="folder for the outputs (not the original results/h5)")
    out = ap.parse_args(argv).out.resolve()
    if out == (cfg.R / "h5").resolve():
        sys.exit("Refusing to write into the original results/h5 folder: give another --out folder.")
    out.mkdir(parents=True, exist_ok=True)
    with logged_run(
        out, "run_log_H5_population.txt", inputs=INPUTS, script=__file__, json_name="provenance_H5_population.json"
    ):
        main(out)


if __name__ == "__main__":
    cli()
