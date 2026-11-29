"""Why is the strip beside the pipe greener in some 10 km hexagons? (Nov 22, 2026; exploratory test)

Exploratory. Tests explanations for the 1,501 of 6,039 hexagons whose ground-weighted median gap is below 0 (the strip
within 50 m is greener than matched land 500-1,000 m away). Associations only, not causes. First results, not findings.

Steps (each cached, so a rerun only redoes what changed):
  A. reproduce the hexagon map from the census segments (Project database pipeline_segments, hexagons_10km);
  B. from the census exports (geog392_zone_stats wall_*_wall_2018..2026.csv, Sentinel-2), per segment: land cover
     shares of the 0-50 m band and of the comparison ring, the like-for-like NDVI gap split by land cover group, and the
     like-for-like NDMI (moisture) gap, same matching rule as every_pipeline_record.gap_and_comparison;
  C. PRISM 1991-2020 normal annual rainfall per hexagon (Earth Engine, OREGONSTATE/PRISM/Norm91m), cached CSV;
  D. hexagon covariates, greener-vs-other contrasts with 95% intervals from a spatial block bootstrap (50 km blocks),
     within-ecoregion contrasts, a logistic model, a noise check (bootstrap of segments inside each hexagon), spring
     by spring persistence, and the figure.
Run: <geog392-geoai env>/python "<this file>" [--step A|B|C|D|all]
Reads the project data; writes only into its results folder (OUT below).
"""

import argparse
import json
import sys
import warnings
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import config  # noqa: E402

P = config.P
DB = P / "Project database" / "Group10_pipeline_project.gpkg"
STATS = P / "outputs" / "geog392_zone_stats"
EPR = P / "outputs" / "results" / "every_pipeline_record" / "segment_spring.parquet"
OUT = config.R / "greener_hexagons_2026-11-22"
OUT.mkdir(parents=True, exist_ok=True)
YEARS = list(range(2018, 2027))
MIN_PX = 20
GROUPS = {
    "dev_open": [21],
    "built": [22, 23, 24],
    "barren": [31],
    "forest": [41, 42, 43],
    "shrub": [52],
    "grass": [71],
    "pasture": [81],
    "crops": [82],
    "wetland": [90, 95],
    "water": [11],
}
LC2G = {c: g for g, cs in GROUPS.items() for c in cs}
G = list(GROUPS) + ["other"]
HOUSTON = (-95.3698, 29.7604)


def wmedian(v, w):
    o = np.argsort(v)
    c = np.cumsum(w[o])
    return float(v[o][np.searchsorted(c, c[-1] / 2)])


# ---- A. reproduce --------------------------------------------------------------------------------------------------
def step_a():
    hx = gpd.read_file(DB, layer="hexagons_10km", engine="pyogrio").reset_index(names="hex")
    cols = [
        "segment_id",
        "ecoregion",
        "length_m",
        "pct_less",
        "ndvi_gap",
        "ground_weight",
        "n_lines",
        "shared",
        "diameter_in",
        "commodity",
        "service",
        "status",
        "strip_appeared",
        "same_trench",
    ] + [f"pct_less_{y}" for y in YEARS]
    seg = gpd.read_file(DB, layer="pipeline_segments", engine="pyogrio", columns=cols)
    mids = gpd.GeoDataFrame(
        seg.drop(columns="geometry"), geometry=seg.geometry.interpolate(0.5, normalized=True), crs=seg.crs
    )
    j = gpd.sjoin(mids, hx[["hex", "geometry"]], predicate="within").drop(columns="index_right")
    j["x"], j["y"] = j.geometry.x, j.geometry.y
    rows = []
    for h, g in j.groupby("hex"):
        ok = g["pct_less"].notna().to_numpy()
        gw = (g["length_m"] * g["ground_weight"].fillna(1)).to_numpy()
        rows.append(
            {
                "hex": h,
                "segments_re": int(ok.sum()),
                "pct_less_re": round(wmedian(g["pct_less"].to_numpy()[ok], gw[ok]), 2) if ok.sum() else np.nan,
            }
        )
    re = hx.drop(columns="geometry").merge(pd.DataFrame(rows), on="hex", how="left")
    same = (re["pct_less"] == re["pct_less_re"]).sum()
    base = (-100 * seg["ndvi_gap"] / seg["pct_less"]).replace([np.inf, -np.inf], np.nan).median()
    res = {
        "hexagons": len(hx),
        "greener_lt0": int((hx["pct_less"] < 0).sum()),
        "zero": int((hx["pct_less"] == 0).sum()),
        "less_green_gt0": int((hx["pct_less"] > 0).sum()),
        "recomputed_equal": int(same),
        "recomputed_greener": int((re["pct_less_re"] < 0).sum()),
        "segments_in_hexagons": int(len(j)),
        "segments_total": int(len(seg)),
        "statewide_baseline_ndvi": round(base, 4),
        "greener_ground_km": round(float(hx.loc[hx.pct_less < 0, "ground_km"].sum()), 1),
        "all_ground_km": round(float(hx["ground_km"].sum()), 1),
    }
    json.dump(res, open(OUT / "A_reproduce.json", "w"), indent=1)
    j.drop(columns="geometry").to_parquet(OUT / "seg_hex.parquet", index=False)
    print(res)


# ---- B. land cover and moisture per segment from the census exports ------------------------------------------------
def one_export(f: Path, y: int) -> pd.DataFrame:
    d = pd.read_csv(f, usecols=["zone_id", "landcover", "NDVI_mean", "NDVI_count", "NDMI_mean", "NDMI_count"])
    parts = d["zone_id"].str.rsplit("_r", n=1)
    d["segment_id"], d["ring"] = parts.str[0], parts.str[1]
    d = d[d["ring"].isin(["0-50", "500-1000"])]
    d["grp"] = d["landcover"].map(LC2G).fillna("other")
    r = d[d["ring"] == "0-50"].set_index(["segment_id", "landcover"])
    c = d[d["ring"] == "500-1000"].set_index(["segment_id", "landcover"])
    m = r.join(c, how="inner", lsuffix="_r", rsuffix="_c")
    wt = np.minimum(m["NDVI_count_r"], m["NDVI_count_c"])
    wtm = np.minimum(m["NDMI_count_r"], m["NDMI_count_c"])
    m = m.assign(
        wt=wt,
        num=(m["NDVI_mean_r"] - m["NDVI_mean_c"]) * wt,
        wtm=wtm,
        numm=(m["NDMI_mean_r"] - m["NDMI_mean_c"]) * wtm,
        compn=m["NDVI_mean_c"] * wt,
    )
    m = m.reset_index()
    tot = m.groupby("segment_id")[["wt", "num", "wtm", "numm", "compn"]].sum()
    ok = tot["wt"] >= MIN_PX
    out = pd.DataFrame(
        {
            f"g{y}": np.where(ok, tot["num"] / tot["wt"], np.nan),
            f"m{y}": np.where(ok & (tot["wtm"] > 0), tot["numm"] / tot["wtm"].where(tot["wtm"] > 0), np.nan),
            f"c{y}": np.where(ok, tot["compn"] / tot["wt"], np.nan),
        },
        index=tot.index,
    )
    byg = m.groupby(["segment_id", "grp_r"])[["num", "wt"]].sum().unstack(fill_value=0)
    byg.columns = [f"{a}_{b}" for a, b in byg.columns]
    rc = (
        d[d["ring"] == "0-50"]
        .groupby(["segment_id", "grp"])["NDVI_count"]
        .sum()
        .unstack(fill_value=0)
        .add_prefix("rc_")
    )
    cc = (
        d[d["ring"] == "500-1000"]
        .groupby(["segment_id", "grp"])["NDVI_count"]
        .sum()
        .unstack(fill_value=0)
        .add_prefix("cc_")
    )
    return out, byg.join(rc, how="outer").join(cc, how="outer").fillna(0)


def step_b():
    files = sorted(f for f in STATS.glob("wall_*_wall_20[0-9][0-9].csv") if "_landsat_" not in f.name)
    per_year, sums = [], None
    for y in YEARS:
        ys, ss = [], []
        for f in [f for f in files if f.stem.endswith(str(y))]:
            o, s = one_export(f, y)
            ys.append(o)
            ss.append(s)
        yo = pd.concat(ys)
        yo = yo[~yo.index.duplicated()]
        per_year.append(yo)
        s = pd.concat(ss)
        s = s.groupby(level=0).sum()
        sums = s if sums is None else sums.add(s, fill_value=0)
        print(y, len(yo), flush=True)
    wide = pd.concat(per_year, axis=1)
    out = wide.join(sums, how="left")
    out.index.name = "segment_id"
    out.reset_index().to_parquet(OUT / "seg_lc.parquet", index=False)
    # check: our per-spring NDVI gap against the census's own (every_pipeline_record S{y})
    e = pd.read_parquet(EPR, columns=["segment_id"] + [f"S{y}" for y in YEARS]).set_index("segment_id")
    chk = {}
    for y in YEARS:
        a, b = out[f"g{y}"].reindex(e.index), e[f"S{y}"]
        both = a.notna() & b.notna()
        chk[y] = {
            "n_both": int(both.sum()),
            "max_abs_diff": float((a[both] - b[both]).abs().max()),
            "n_only_ours": int((a.notna() & b.isna()).sum()),
            "n_only_census": int((a.isna() & b.notna()).sum()),
        }
    json.dump(chk, open(OUT / "B_check_vs_census.json", "w"), indent=1)
    print(chk)


# ---- C. PRISM normal annual rainfall per hexagon -------------------------------------------------------------------
def step_c():
    import ee

    ee.Initialize(project=config.EE_PROJECT)
    hx = gpd.read_file(DB, layer="hexagons_10km", engine="pyogrio").reset_index(names="hex").to_crs(4326)
    # the collection holds the 12 monthly normals twice (ids 01-12 and 202001-202012): sum only 01-12
    col = ee.ImageCollection("OREGONSTATE/PRISM/Norm91m")
    img = (
        col.filter(ee.Filter.inList("system:index", [f"{m:02d}" for m in range(1, 13)]))
        .select("ppt")
        .sum()
        .rename("ppt_mm")
    )
    rows = []
    for i in range(0, len(hx), 1000):
        chunk = hx.iloc[i : i + 1000]
        fc = ee.FeatureCollection(
            [
                ee.Feature(ee.Geometry.Point([g.centroid.x, g.centroid.y]), {"hex": int(h)})
                for h, g in zip(chunk["hex"], chunk.geometry)
            ]
        )
        r = img.reduceRegions(fc, ee.Reducer.mean(), scale=800).getInfo()
        rows += [{"hex": f["properties"]["hex"], "ppt_mm": f["properties"].get("mean")} for f in r["features"]]
        print(i, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "C_prism_ppt_normal.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", default="all")
    a = ap.parse_args()
    warnings.simplefilter("ignore", RuntimeWarning)
    for s, fn in [("A", step_a), ("B", step_b), ("C", step_c)]:
        if a.step in (s, "all"):
            fn()
    if a.step in ("D", "all"):
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import analysis_d  # noqa: E402

        analysis_d.main()
