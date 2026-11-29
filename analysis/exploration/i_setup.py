"""Shared setup of the honest-screening scripts (exploration I, Oct 25, 2026): the EXPLORE half, its features and its folds.

REBUILT Nov 27, 2026 from the code in outputs/results/exploration_2026-10-25/run_log_I.txt: the "setup" text that blocks 2, 2b,
3a, 3b and 3c of that log repeat word for word ("block 2 setup (identical text, EXPLORE only)"). It is written once here and used
by i_screen.py and i_candidates_pool.py. Exploratory; the logic and the seeds are the logged ones.

What it does
  1. reads C_features.parquet and I_split.csv (the locked EXPLORE / CONFIRM split of i_split.py) and drops every CONFIRM row
     before any outcome is touched;
  2. adds per-segment fields from the segment GeoPackages (SYSTYPE, interstate_type, location_accuracy,
     comparison_kept_share, line_km), the 24 CDC/ATSDR SVI percent fields (EP_*), the crop flags of strips.csv, the land-cover
     shares of 3_segment_class.parquet, and the Landsat-era nearby greenness (2008-2017 comparison NDVI on the Sentinel-2 scale,
     the L2026 -> S2026 line per region fitted on EXPLORE segments only);
  3. builds the feature lists (8 categorical, 49 numeric), the winsorized outcome (EXPLORE ground-weighted 0.5% / 99.5%), the
     block-grouped 5 folds, and the standardized linear design matrix.
The reads of segment_spring.parquet and strips.csv are plain file reads: every_pipeline_record.load() is never called, so the
cache cannot be rebuilt.
"""

import hashlib
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import config as cfg  # noqa: E402
from common.stats import wmedian  # noqa: E402

ORIGINAL = "exploration_2026-10-25"
EPR_OUT = cfg.R / "every_pipeline_record"  # where every_pipeline_record keeps segment_spring.parquet and strips.csv
SPLIT_SHA256 = "1ffc1e0b77f320a3375f288607be1326d11818c6dff26d1e3f351439cf153dd7"  # the locked I_split.csv

LC_GROUPS = {
    52: "shrub",
    71: "grass",
    81: "pasture",
    82: "crops",
    41: "forest",
    42: "forest",
    43: "forest",
    90: "wetland",
    95: "wetland",
    21: "developed",
    22: "developed",
    23: "developed",
    24: "developed",
    31: "barren_water",
    11: "barren_water",
}
CAT = [
    "ecoregion",
    "landcover",
    "service",
    "status",
    "commodity_group",
    "SYSTYPE",
    "interstate_type",
    "location_accuracy",
]


def wr2(yt, yp, ww):
    return 1 - np.sum(ww * (yt - yp) ** 2) / np.sum(ww * (yt - np.average(yt, weights=ww)) ** 2)


def demean(M, codes, ww):
    """Subtract the weighted mean within each code (the T-4 permit fixed effect)."""
    _, inv = np.unique(codes, return_inverse=True)
    sw = np.bincount(inv, weights=ww)
    M = np.asarray(M, float)
    if M.ndim == 1:
        return M - (np.bincount(inv, weights=ww * M) / sw)[inv]
    return M - np.column_stack([np.bincount(inv, weights=ww * M[:, j]) / sw for j in range(M.shape[1])])[inv]


def segment_columns(columns):
    """The listed fields of every comparison segment of the segment GeoPackages, one row per segment_id."""
    import pyogrio

    return pd.concat(
        [
            pyogrio.read_dataframe(
                p_, layer="segments", read_geometry=False, columns=columns, where="has_comparison = 1"
            )
            for p_ in sorted(cfg.S.glob("[0-9][0-9]_*.gpkg"))
        ]
    ).drop_duplicates("segment_id")


def load_explore(features, split):
    """Block 2 setup of the log. Returns a namespace with f (the EXPLORE segments with an outcome and a weight), w, y, y_raw,
    perm, blk, folds, XL, names_, CAT, NUM, FEATS, EP and the winsorizing limits."""
    warnings.filterwarnings("ignore")
    sha = hashlib.sha256(Path(split).read_bytes()).hexdigest()
    print(f"I_split.csv SHA-256 {sha} ({'matches' if sha == SPLIT_SHA256 else 'DOES NOT match'} the locked split)")
    sp = pd.read_csv(split)
    f = pd.read_parquet(features).merge(sp, on="segment_id", how="left", validate="1:1")
    f = f[f["half"] == "EXPLORE"].reset_index(drop=True)  # <- CONFIRM rows gone from here on
    assert (f["half"] == "EXPLORE").all()
    f = f[np.isfinite(f["pct_less"]) & (f["ground_km"] > 0)].reset_index(drop=True)
    print(
        f"EXPLORE segments with an outcome and weight > 0: {len(f):,}; ground km {f['ground_km'].sum():,.0f}; "
        f"blocks {f['block'].nunique()}; permits {f['permit_code'].nunique():,}"
    )

    cols = ["segment_id", "SYSTYPE", "interstate_type", "location_accuracy", "comparison_kept_share", "line_km"]
    g = segment_columns(cols).set_index("segment_id")
    for c in cols[1:]:
        f[c] = f["segment_id"].map(g[c])
    svi = pd.read_csv(cfg.P / "data" / "svi" / "Texas.csv", dtype={"FIPS": str})
    EP = [c for c in svi.columns if c.startswith("EP_")]
    svi[EP] = svi[EP].where(svi[EP] >= 0)
    svi = svi.assign(GEOID=svi["FIPS"].str.zfill(11)).set_index("GEOID")
    for c in EP:
        f[c] = f["GEOID"].map(svi[c])
    print(f"SVI EP_ fields ({len(EP)}): {', '.join(EP)}")
    st = pd.read_csv(EPR_OUT / "strips.csv", usecols=["segment_id", "mostly_crops", "band_crop_share"]).set_index(
        "segment_id"
    )
    f["mostly_crops"] = f["segment_id"].map(st["mostly_crops"]).astype(float)
    f["band_crop_share"] = f["segment_id"].map(st["band_crop_share"])
    cl = pd.read_parquet(
        cfg.R / "exploration_2026-10-12" / "3_segment_class.parquet", columns=["segment_id", "landcover", "ring_px"]
    )
    cl = cl[cl["segment_id"].isin(set(f["segment_id"]))]
    cl["grp"] = cl["landcover"].map(LC_GROUPS).fillna("barren_water")
    sh_ = cl.pivot_table(index="segment_id", columns="grp", values="ring_px", aggfunc="sum").fillna(0)
    sh_ = sh_.div(sh_.sum(axis=1), axis=0)
    for c in sh_.columns:
        f[f"share_{c}"] = f["segment_id"].map(sh_[c])
    lc = ["segment_id", "region"] + [f"L{y}_comp" for y in range(2008, 2018)] + ["L2026_comp", "S2026_comp"]
    d = pd.read_parquet(EPR_OUT / "segment_spring.parquet", columns=lc).set_index("segment_id").reindex(f["segment_id"])
    lines = {}
    for r_, gg in d.groupby("region"):
        m = np.isfinite(gg["L2026_comp"]) & np.isfinite(gg["S2026_comp"])
        b_, a_ = np.polyfit(gg.loc[m, "L2026_comp"], gg.loc[m, "S2026_comp"], 1)
        lines[r_] = (a_, b_)
    lmed = np.nanmedian(d[[f"L{y}_comp" for y in range(2008, 2018)]].to_numpy(float), axis=1)
    ia = d["region"].map({k: v[0] for k, v in lines.items()}).to_numpy(float)
    ib = d["region"].map({k: v[1] for k, v in lines.items()}).to_numpy(float)
    f["green_landsat"] = ia + ib * lmed
    print(f"Landsat-era greenness present for {np.isfinite(f['green_landsat']).mean():.1%}")
    f["log_system_km"] = np.log10(f["system_km"])
    f["log_operator_km"] = np.log10(f["operator_km"])
    f["log_popden"] = np.log10(f["popden"].clip(lower=0.01))
    f["log_line_km"] = np.log10(f["line_km"])
    f["twin"] = f["twin"].astype(float)
    f["new_strip"] = f["new_strip"].astype(float)
    f["metro"] = f["metro"].astype(float)

    NUM = (
        [
            "diameter_in",
            "log_system_km",
            "log_operator_km",
            "n_lines",
            "n_census",
            "twin",
            "new_strip",
            "landcover_share",
            "crop_share",
            "band_crop_share",
            "mostly_crops",
            "log_popden",
            "metro",
            "comparison_kept_share",
            "log_line_km",
            "piece_m",
            "green_landsat",
        ]
        + [c for c in f.columns if c.startswith("share_")]
        + EP
    )
    FEATS = CAT + NUM
    print(f"features: {len(FEATS)} ({len(CAT)} categorical, {len(NUM)} numeric)")
    print("missing shares (EXPLORE):", {c: round(float(f[c].isna().mean()), 4) for c in FEATS if f[c].isna().any()})

    w = f["ground_km"].to_numpy(float)
    o = np.argsort(f["pct_less"].to_numpy())
    cw = np.cumsum(w[o]) / w.sum()
    lo_, hi_ = f["pct_less"].to_numpy()[o][np.searchsorted(cw, [0.005, 0.995])]
    y_raw = f["pct_less"].to_numpy(float)
    y = np.clip(y_raw, lo_, hi_)
    print(
        f"outcome winsorized at [{lo_:.1f}, {hi_:.1f}] points (EXPLORE 0.5%/99.5%); weighted median {wmedian(y_raw, w):.3f}"
    )
    from sklearn.model_selection import GroupKFold

    perm = f["permit_code"].to_numpy()
    blk = f["block"].to_numpy()
    folds = list(GroupKFold(n_splits=5).split(f, groups=blk))

    cols_, names_ = [], []
    for c in NUM:
        v = f[c].to_numpy(float)
        miss = ~np.isfinite(v)
        v = np.where(miss, wmedian(v[~miss], w[~miss]), v)
        sd = np.sqrt(np.cov(v, aweights=w))
        cols_.append((v - np.average(v, weights=w)) / sd)
        names_.append(c)
        if miss.mean() > 0.0005:
            cols_.append(miss.astype(float))
            names_.append(f"{c} missing")
    for c in CAT:
        km = f.groupby(c)["ground_km"].sum()
        ref = km.idxmax()
        for lv in km.index:
            if lv != ref:
                cols_.append((f[c] == lv).to_numpy(float))
                names_.append(f"{c}={lv} (vs {ref})")
    XL = np.column_stack(cols_)
    print(f"linear design: {XL.shape[1]} columns")
    return SimpleNamespace(
        f=f,
        w=w,
        y=y,
        y_raw=y_raw,
        perm=perm,
        blk=blk,
        folds=folds,
        XL=XL,
        names_=names_,
        CAT=CAT,
        NUM=NUM,
        FEATS=FEATS,
        EP=EP,
        lo_=lo_,
        hi_=hi_,
    )
