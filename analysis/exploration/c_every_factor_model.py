"""One model with every factor (exploratory, Oct 25, 2026): what explains how much less green the land beside the pipe is,
and is the poverty result density, land cover or nearby greenness in disguise?

REBUILT Nov 27, 2026 from the code in outputs/results/exploration_2026-10-25/run_log_C.txt (its Blocks 1, 2, 3, 3b, 4, 5, 6
and 7, in the order they were run); exploratory, does not decide H1-H5. The logic and the seeds are the logged ones;
nothing was improved. The log's inline code piped its printed output into the log; here the same lines go to
<out>/run_log_c_rebuild.txt (common/provenance.py). The code that two blocks repeated (the boosting set-up, the
weighted-least-squares design and the per-cell sums) is written once; the arithmetic is unchanged.

What it asks
  1. Features (Block 1): one row per measured segment (296,191): % less green = -100 x (2018-2026 median NDVI gap, rule 1)
     / one statewide baseline, weight = km of corridor ground, plus land cover, crops, pipe, system, tract and strip fields.
  2. Gradient boosting (Blocks 2, 3, 3b): out-of-fold weighted R2 with folds grouped by T-4 permit and by 25 km block,
     held-out permutation importance, partial dependence for poverty, age 65+, density and minority share; the same
     models without "how green nearby land is" (3b), which carries a built-in link to the gap.
  3. Weighted least squares with T-4 permit fixed effects (Block 4): poorest vs least poor quarter of tracts, age 65+ and
     density, 11 model designs; interval = the wider of a whole-permit and a 25 km block bootstrap (2,000 or 1,000 draws).
  4. Collinearity (Block 5, printed only): weighted correlations across and within permits, variance inflation factors.
  5. Two figures (Block 6): C_importance.png, C_partial_dependence.png.
  6. Is nearby greenness a real confound? (Block 7): Landsat-era and odd-spring greenness controls, the local-scale
     outcome, and the greenness of poor and old tracts; its coefficients are appended to C_wls_coefficients.csv.

Inputs (all through common.config)
  results/every_pipeline_record/segment_spring.parquet, strips.csv (through every_pipeline_record.load() and
  ecoregion_bootstrap.data()), results/every_pipeline_record/headline_D50/sharing.csv (ecoregion_bootstrap.sharing()),
  the statewide zone files' segments layers (zones/statewide), results/exploration_2026-10-12/3_segment_class.parquet and
  7_crop_share.parquet, results/vulnerability/segment_tract.csv, data/svi/Texas.csv.
  The stale-cache guard: every_pipeline_record.load() silently rebuilds segment_spring.parquet when it is not "fresh". The
  script checks every_pipeline_record.fresh() first and stops, never rebuilding it, and it stops if sharing.csv is missing.

Outputs, in the folder named by --out (the 8 saved C_ files, plus run_log_c_rebuild.txt and provenance_c.json):
  C_features.parquet, C_cv_scores.csv, C_importance.csv, C_partial_dependence.csv, C_wls_coefficients.csv,
  C_importance.png, C_partial_dependence.png.

Usage: python analysis/exploration/c_every_factor_model.py [--out FOLDER] [--steps NAME [NAME ...]]
The default folder is results/exploration_2026-10-25, the saved result; the script refuses to write there while the saved
run_log_C.txt is in it (the saved results are never overwritten by accident): name another folder with --out, or pass
--overwrite-saved on purpose. --steps runs only the named steps (each reads what the earlier ones wrote into --out).
Seeds: 392 everywhere (boosting, fold-model subsamples, permutation shuffles, bootstrap draws), 393 for Block 3b's
subsamples and shuffles; GroupKFold has no seed.
Run time: about 35 minutes (Block 3 about 9 minutes, Block 3b 6, Block 4 4, Block 7 13, on a machine with spare cores);
peak memory a few GB.
Note: Block 3's random numbers are one stream shared by every model, fold and shuffle, in the logged order; running
only some of the steps in Block 3 is therefore not the same as running them all.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyogrio
import scipy.sparse as sp
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import ecoregion_bootstrap as eb  # noqa: E402
import every_pipeline_record as epr  # noqa: E402
from common import config as cfg  # noqa: E402
from common.provenance import logged_run  # noqa: E402
from common.stats import wmedian  # noqa: E402

SAVED = "exploration_2026-10-25"
S, R, P = cfg.S, cfg.R, cfg.P
CAT = ["ecoregion", "landcover", "service", "status", "commodity_group", "twin", "new_strip", "metro"]
NUM = [
    "comp_ndvi",
    "crop_share",
    "n_lines",
    "diameter_in",
    "system_km",
    "operator_km",
    "popden",
    "EP_POV150",
    "EP_AGE65",
    "EP_MINRTY",
]
LOC = ["x", "y"]
LABEL = {
    "ecoregion": "Ecoregion",
    "landcover": "Land cover class",
    "service": "Service (gathering/transmission)",
    "status": "Status (in service/abandoned)",
    "commodity_group": "Commodity",
    "twin": "Twin drawing",
    "new_strip": "New strip (rule 1)",
    "metro": "Metro county",
    "comp_ndvi": "How green nearby land is",
    "crop_share": "Crop share",
    "n_lines": "Lines in the corridor",
    "diameter_in": "Diameter",
    "system_km": "Pipeline system size (km)",
    "operator_km": "Operator size (km)",
    "popden": "Population density",
    "EP_POV150": "Poverty (below 150%)",
    "EP_AGE65": "Age 65+",
    "EP_MINRTY": "Minority share",
    "location": "Location (x, y)",
}
NLCD = {
    11: "Water",
    21: "Developed, open",
    22: "Developed, low",
    23: "Developed, medium",
    24: "Developed, high",
    31: "Barren",
    41: "Deciduous forest",
    42: "Evergreen forest",
    43: "Mixed forest",
    52: "Shrub",
    71: "Grassland",
    81: "Pasture/hay",
    82: "Crops",
    90: "Woody wetland",
    95: "Herbaceous wetland",
}
PARAMS = dict(
    learning_rate=0.05,
    max_leaf_nodes=31,
    min_samples_leaf=500,
    l2_regularization=1.0,
    early_stopping=False,
    categorical_features="from_dtype",
    random_state=392,
)
QS = np.arange(0.05, 0.951, 0.05)
DRAWS_KEY, DRAWS_OTHER = 2000, 1000


# ---------------------------------------------------------------------------------------------------------- Block 1
def step1_features(OUT):
    """Block 1: assemble one row of features per measured segment; saved as C_features.parquet."""
    t0 = time.time()
    e = eb.data().set_index("segment_id")  # per-segment 2018-2026 median gap and comparison NDVI (rule 1)
    sh = eb.sharing().set_index("segment_id")  # x, y, n_lines, n_census, twin
    ground = e["piece_m"] / sh["n_census"].reindex(e.index).fillna(1)
    base = wmedian(e["comp"].to_numpy(float), ground.to_numpy(float))
    print(
        f"segments with a 2018-2026 gap: {len(e):,}; statewide baseline (ground-weighted median comparison NDVI) = {base:.4f}"
    )

    cols = [
        "segment_id",
        "T4PERMIT",
        "OPER_NM",
        "service",
        "status",
        "commodity_group",
        "diameter_in",
        "piece_m",
        "has_comparison",
    ]
    allseg = pd.concat(
        [
            pyogrio.read_dataframe(f, layer="segments", read_geometry=False, columns=cols)
            for f in sorted(S.glob("[0-9][0-9]_*.gpkg"))
        ],
        ignore_index=True,
    ).drop_duplicates("segment_id")
    print(f"all mapped segments: {len(allseg):,}")
    sys_km = allseg.groupby("T4PERMIT")["piece_m"].sum() / 1000  # km of mapped pipe per T-4 permit (whole network)
    op_km = allseg.groupby("OPER_NM")["piece_m"].sum() / 1000  # km of mapped pipe per operator
    f = allseg[allseg["has_comparison"] == 1].drop(columns="has_comparison").set_index("segment_id")
    print(f"measured (clean comparison ring) segments: {len(f):,}")
    f["system_km"] = f["T4PERMIT"].map(sys_km)
    f["operator_km"] = f["OPER_NM"].map(op_km)
    f["ecoregion"] = e["ecoregion"].reindex(f.index)
    eco_all = epr.load().set_index("segment_id")["ecoregion"]
    f["ecoregion"] = f["ecoregion"].fillna(eco_all.reindex(f.index))
    f["gap"] = e["gap"].reindex(f.index)
    f["comp_ndvi"] = e["comp"].reindex(f.index)
    f["pct_less"] = -100 * f["gap"] / base
    for c in ["x", "y", "n_lines", "n_census", "twin"]:
        f[c] = sh[c].reindex(f.index)
    f["ground_km"] = f["piece_m"] / f["n_census"].fillna(1) / 1000
    st = pd.read_csv(epr.OUT / "strips.csv", usecols=["segment_id", "appeared"]).set_index("segment_id")["appeared"]
    f["new_strip"] = st.reindex(f.index).notna()

    X = R / "exploration_2026-10-12"
    cl = pd.read_parquet(X / "3_segment_class.parquet", columns=["segment_id", "landcover", "ring_px"])
    tot = cl.groupby("segment_id")["ring_px"].sum()
    dom = cl.sort_values(["segment_id", "ring_px"]).drop_duplicates("segment_id", keep="last").set_index("segment_id")
    f["landcover"] = dom["landcover"].reindex(f.index).map(NLCD).fillna("No class row")
    f["landcover_share"] = (dom["ring_px"] / tot).reindex(f.index)
    f["crop_share"] = pd.read_parquet(X / "7_crop_share.parquet").set_index("segment_id")["crop_share"].reindex(f.index)

    tr = pd.read_csv(R / "vulnerability" / "segment_tract.csv", dtype={"GEOID": str}).set_index("segment_id")["GEOID"]
    svi = pd.read_csv(
        P / "data" / "svi" / "Texas.csv",
        dtype={"FIPS": str},
        usecols=["FIPS", "EP_POV150", "EP_AGE65", "EP_MINRTY", "E_TOTPOP", "AREA_SQMI"],
    )
    v = ["EP_POV150", "EP_AGE65", "EP_MINRTY", "E_TOTPOP", "AREA_SQMI"]
    svi[v] = svi[v].where(svi[v] >= 0)
    svi["GEOID"] = svi["FIPS"].str.zfill(11)
    svi["popden"] = svi["E_TOTPOP"] / svi["AREA_SQMI"].where(svi["AREA_SQMI"] > 0)
    svi = svi.set_index("GEOID")
    f["GEOID"] = tr.reindex(f.index)
    for c in ["EP_POV150", "EP_AGE65", "EP_MINRTY", "popden"]:
        f[c] = f["GEOID"].map(svi[c])
    county = f["GEOID"].str[:5]
    f["metro"] = county.isin(
        epr.HOUSTON + epr.METRO_CORES
    )  # project's own metro lists: 8-county Houston + 5 metro cores
    f["county"] = county
    f["permit_code"] = epr.permit_codes(f.reset_index()[["segment_id"]].assign(T4PERMIT=f["T4PERMIT"].to_numpy()))
    f = f.reset_index()
    f.to_parquet(OUT / "C_features.parquet", index=False)
    print(f"wrote C_features.parquet: {len(f):,} rows, {f.shape[1]} columns  ({time.time() - t0:.0f} s)")
    print("missing shares:")
    print(f.isna().mean().round(4).to_string())
    print("landcover classes (km of ground):")
    print(f.groupby("landcover")["ground_km"].sum().round(0).sort_values(ascending=False).to_string())
    ok = np.isfinite(f["pct_less"]) & (f["ground_km"] > 0)
    print(f"segments with % less green and weight > 0: {ok.sum():,}; ground km {f.loc[ok, 'ground_km'].sum():,.0f}")
    w = f.loc[ok, "ground_km"].to_numpy()
    y = f.loc[ok, "pct_less"].to_numpy()
    print(f"statewide weighted median % less green = {wmedian(y, w):.3f}  (headline 1.8)")
    qs = [0.001, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 0.999]
    o = np.argsort(y)
    cw = np.cumsum(w[o]) / w.sum()
    print("weighted quantiles of % less green:", {q: round(float(y[o][np.searchsorted(cw, q)]), 1) for q in qs})
    print(f"weighted mean {np.average(y, weights=w):.3f}, weighted sd {np.sqrt(np.cov(y, aweights=w)):.2f}")


# ------------------------------------------------------------------------------------- boosting helpers (Blocks 2-3b)
def _boosting_inputs(OUT):
    """The feature table of the boosting blocks: rows with a % less green and weight > 0, the factor matrix X, and the two
    groupings (T-4 permit, 25 km block) that the folds are grouped by."""
    f = pd.read_parquet(OUT / "C_features.parquet")
    f = f[np.isfinite(f["pct_less"]) & (f["ground_km"] > 0)].reset_index(drop=True)
    y, w = f["pct_less"].to_numpy(float), f["ground_km"].to_numpy(float)
    X = f[CAT + NUM + LOC].copy()
    for c in CAT:
        X[c] = X[c].astype(str).astype("category")
    groupings = {
        "T-4 permit": f["permit_code"].to_numpy(),
        "25 km block": eb.spatial_blocks(f[["x", "y"]].to_numpy(float), 25),
    }
    return f, y, w, X, groupings


def _r2(yt, yp, ww):
    return 1 - np.sum(ww * (yt - yp) ** 2) / np.sum(ww * (yt - np.average(yt, weights=ww)) ** 2)


def _pd_curve(m, Xs, ws, feat, grid):
    out = []
    for gval in grid:
        Z = Xs.copy()
        Z[feat] = gval
        out.append(np.average(m.predict(Z), weights=ws))
    return np.array(out)


def _top_minus_bottom(curve):
    return curve[QS >= 0.749].mean() - curve[QS <= 0.251].mean()  # mean over 75th-95th minus 5th-25th percentile tracts


def _fit_variant(vname, feats, gname, fl, d, rng, importance, t0, scores, imps, pds):
    """One model variant on one grouping: five fold models, out-of-fold R2, partial dependence for each tract measure in
    the model, and (if `importance`) held-out permutation importance with three shuffles per factor."""
    X, y, w, GRID = d["X"], d["y"], d["w"], d["GRID"]
    oof = np.full(len(y), np.nan)
    for k, (tr, te) in enumerate(fl):
        m = HistGradientBoostingRegressor(max_iter=400, **PARAMS).fit(X.iloc[tr][feats], y[tr], sample_weight=w[tr])
        Xt = X.iloc[te][feats]
        oof[te] = m.predict(Xt)
        sub = rng.choice(len(te), size=min(30000, len(te)), replace=False)
        Xs, ws = Xt.iloc[sub].reset_index(drop=True), w[te][sub]
        for v in ["EP_POV150", "EP_AGE65", "popden", "EP_MINRTY"]:
            if v in feats:
                c = _pd_curve(m, Xs, ws, v, GRID[v])
                pds.append(
                    {
                        "model": vname,
                        "grouping": gname,
                        "fold": k,
                        "feature": v,
                        "top_minus_bottom": _top_minus_bottom(c),
                        **{f"q{int(round(q * 100)):02d}": val for q, val in zip(QS, c)},
                    }
                )
        if importance:
            base_r2 = _r2(y[te], oof[te], w[te])
            groups = [[c] for c in feats if c not in LOC] + ([LOC] if "x" in feats else [])
            for gcols in groups:
                drops = []
                for rep in range(3):
                    Z = Xt.copy()
                    perm = rng.permutation(len(Z))
                    for c in gcols:
                        Z[c] = (
                            Z[c].to_numpy()[perm]
                            if not isinstance(Z[c].dtype, pd.CategoricalDtype)
                            else pd.Categorical(Z[c].to_numpy()[perm], categories=Z[c].cat.categories)
                        )
                    drops.append(base_r2 - _r2(y[te], m.predict(Z), w[te]))
                imps.append(
                    {
                        "model": vname,
                        "grouping": gname,
                        "fold": k,
                        "feature": "location" if gcols == LOC else gcols[0],
                        "r2_drop": np.mean(drops),
                    }
                )
    fold_r2 = [_r2(y[te], oof[te], w[te]) for _, te in fl]
    scores.append(
        {
            "model": vname,
            "grouping": gname,
            "oof_r2": _r2(y, oof, w),
            "fold_r2_min": min(fold_r2),
            "fold_r2_max": max(fold_r2),
            "n_features": len(feats),
        }
    )
    print(
        f"[{gname}] {vname}: OOF R2 {_r2(y, oof, w):.4f} (folds {min(fold_r2):.3f} to {max(fold_r2):.3f})  "
        f"{time.time() - t0:.0f} s",
        flush=True,
    )


def _importance_table(imps):
    """Mean, min and max over the five folds of each factor's R2 drop, with label and rank within model and grouping."""
    im = pd.DataFrame(imps)
    imp = (
        im.groupby(["model", "grouping", "feature"])["r2_drop"]
        .agg(["mean", "min", "max"])
        .reset_index()
        .rename(columns={"mean": "r2_drop_mean", "min": "r2_drop_fold_min", "max": "r2_drop_fold_max"})
    )
    imp["label"] = imp["feature"].map(LABEL)
    imp["rank"] = imp.groupby(["model", "grouping"])["r2_drop_mean"].rank(ascending=False).astype(int)
    return imp.sort_values(["model", "grouping", "rank"])


def _print_importance(imp):
    for (mname, gname), t in imp.groupby(["model", "grouping"]):
        print(f"  {mname} | {gname}")
        for _, r in t.iterrows():
            print(
                f"    {r['rank']:2d}. {r['label']:<34s} {r['r2_drop_mean']:.4f}  "
                f"(folds {r['r2_drop_fold_min']:.4f} to {r['r2_drop_fold_max']:.4f})"
            )


def _grid(f):
    tracts = f.drop_duplicates("GEOID")
    return tracts, {v: tracts[v].quantile(QS).to_numpy() for v in ["EP_POV150", "EP_AGE65", "popden", "EP_MINRTY"]}


# ---------------------------------------------------------------------------------------------------------- Block 2
def step2_tuning(OUT):
    """Block 2: quick check of the number of boosting rounds (full model without location, permit folds)."""
    f, y, w, X, groupings = _boosting_inputs(OUT)
    print(
        f"rows {len(f):,}; ground km {w.sum():,.0f}; permits {len(np.unique(groupings['T-4 permit'])):,}; "
        f"25 km blocks {len(np.unique(groupings['25 km block'])):,}"
    )

    def folds(g):
        return list(GroupKFold(n_splits=5).split(X, y, g))

    def cv(feats, g, max_iter):
        oof, models = np.full(len(y), np.nan), []
        for tr, te in folds(g):
            m = HistGradientBoostingRegressor(max_iter=max_iter, **PARAMS).fit(
                X.iloc[tr][feats], y[tr], sample_weight=w[tr]
            )
            oof[te] = m.predict(X.iloc[te][feats])
            models.append((m, te))
        return oof, models

    for it in (150, 400):
        oof, _ = cv(CAT + NUM, groupings["T-4 permit"], it)
        print(f"  tuning: max_iter={it}: out-of-fold R2 (permit folds) = {_r2(y, oof, w):.4f}")


# ---------------------------------------------------------------------------------------------------------- Block 3
def step3_boosting(OUT):
    """Block 3: the models (max_iter=400 from Block 2), grouped CV scores, held-out permutation importance, partial
    dependence; writes C_cv_scores.csv, C_importance.csv, C_partial_dependence.csv."""
    t0 = time.time()
    f, y, w, X, groupings = _boosting_inputs(OUT)
    FOLDS = {g: list(GroupKFold(n_splits=5).split(X, y, gv)) for g, gv in groupings.items()}
    tracts, GRID = _grid(f)
    print("tract grids (5th..95th percentile of tracts holding measured pipe):")
    for v, g in GRID.items():
        print(
            f"  {v}: 25th {np.quantile(tracts[v].dropna(), 0.25):.1f}, 75th {np.quantile(tracts[v].dropna(), 0.75):.1f}"
        )
    rng = np.random.default_rng(392)
    d = {"X": X, "y": y, "w": w, "GRID": GRID}
    VARIANTS = {
        "V1 ecoregion + poverty": ["ecoregion", "EP_POV150"],
        "V2 + density": ["ecoregion", "EP_POV150", "popden"],
        "V3 + land cover, crop share": ["ecoregion", "EP_POV150", "popden", "landcover", "crop_share"],
        "V4 all factors, no location": CAT + NUM,
        "V5 all factors + location": CAT + NUM + LOC,
    }
    scores, imps, pds = [], [], []
    for gname, fl in FOLDS.items():
        oof = np.full(len(y), np.nan)
        for tr, te in fl:
            mu = (
                pd.Series(w[tr] * y[tr]).groupby(f["ecoregion"].to_numpy()[tr]).sum()
                / pd.Series(w[tr]).groupby(f["ecoregion"].to_numpy()[tr]).sum()
            )
            oof[te] = f["ecoregion"].iloc[te].map(mu).fillna(np.average(y[tr], weights=w[tr])).to_numpy()
        fold_r2 = [_r2(y[te], oof[te], w[te]) for _, te in fl]
        scores.append(
            {
                "model": "B0 ecoregion only (cell means)",
                "grouping": gname,
                "oof_r2": _r2(y, oof, w),
                "fold_r2_min": min(fold_r2),
                "fold_r2_max": max(fold_r2),
                "n_features": 1,
            }
        )
        print(f"[{gname}] B0 ecoregion only: OOF R2 {_r2(y, oof, w):.4f}", flush=True)
        for vname, feats in VARIANTS.items():
            _fit_variant(vname, feats, gname, fl, d, rng, vname.startswith(("V4", "V5")), t0, scores, imps, pds)

    sc = pd.DataFrame(scores)
    sc.to_csv(OUT / "C_cv_scores.csv", index=False)
    imp = _importance_table(imps)
    imp.to_csv(OUT / "C_importance.csv", index=False)
    pdd = pd.DataFrame(pds)
    pdd.to_csv(OUT / "C_partial_dependence.csv", index=False)
    print("\nCV scores:")
    print(sc.round(4).to_string(index=False))
    print("\nPermutation importance (held-out folds, drop in weighted R2, mean of 5 folds), ranked:")
    _print_importance(imp)
    print("\nPartial dependence, top quarter of tracts minus bottom quarter (points of % less green), 5 fold models:")
    s = pdd.groupby(["feature", "model", "grouping"])["top_minus_bottom"].agg(["mean", "min", "max"]).round(3)
    print(s.to_string())
    print(f"done in {time.time() - t0:.0f} s")


# --------------------------------------------------------------------------------------------------------- Block 3b
def step3b_boosting_no_greenness(OUT):
    """Block 3b: the same models WITHOUT "how green nearby land is" (it carries a built-in link to the gap: noise in the
    comparison ring enters the gap with the opposite sign), appended to C_cv_scores.csv, C_importance.csv and
    C_partial_dependence.csv."""
    t0 = time.time()
    f, y, w, X, groupings = _boosting_inputs(OUT)
    FOLDS = {g: list(GroupKFold(n_splits=5).split(X, y, gv)) for g, gv in groupings.items()}
    tracts, GRID = _grid(f)
    rng = np.random.default_rng(393)
    d = {"X": X, "y": y, "w": w, "GRID": GRID}
    NOG = [c for c in NUM if c != "comp_ndvi"]
    VARIANTS = {
        "V4b all factors except nearby greenness, no location": CAT + NOG,
        "V5b all factors except nearby greenness, + location": CAT + NOG + LOC,
        "V3c ecoregion, poverty, density, land cover, crop share + minority": [
            "ecoregion",
            "EP_POV150",
            "popden",
            "landcover",
            "crop_share",
            "EP_MINRTY",
        ],
    }
    scores, imps, pds = [], [], []
    for gname, fl in FOLDS.items():
        for vname, feats in VARIANTS.items():
            _fit_variant(vname, feats, gname, fl, d, rng, not vname.startswith("V3c"), t0, scores, imps, pds)
    sc = pd.concat([pd.read_csv(OUT / "C_cv_scores.csv"), pd.DataFrame(scores)], ignore_index=True)
    sc.to_csv(OUT / "C_cv_scores.csv", index=False)
    imp = _importance_table(imps)
    pd.concat([pd.read_csv(OUT / "C_importance.csv"), imp], ignore_index=True).to_csv(
        OUT / "C_importance.csv", index=False
    )
    pdd = pd.DataFrame(pds)
    pd.concat([pd.read_csv(OUT / "C_partial_dependence.csv"), pdd], ignore_index=True).to_csv(
        OUT / "C_partial_dependence.csv", index=False
    )
    print("\nPermutation importance without nearby greenness, ranked:")
    _print_importance(imp)
    print("\nPartial dependence, top quarter minus bottom quarter of tracts (points), 5 fold models:")
    print(
        pdd.groupby(["feature", "model", "grouping"])["top_minus_bottom"]
        .agg(["mean", "min", "max"])
        .round(3)
        .to_string()
    )
    print(f"done in {time.time() - t0:.0f} s")


# ----------------------------------------------------------------------------- weighted least squares (Blocks 4 and 7)
def _dummies(f, col, ref, name):
    return {f"{name}: {lv}": (f[col] == lv).to_numpy(float) for lv in sorted(f[col].astype(str).unique()) if lv != ref}


def _quarter_design(f, tracts):
    """The W4 design's factors: quarters and terciles cut over the tracts holding measured pipe; adds the pov_q, age_q,
    min_q, dens_t and lines_c columns to f. Returns the dummy dicts."""
    qp = tracts["EP_POV150"].quantile([0.25, 0.5, 0.75]).to_numpy()
    qa = tracts["EP_AGE65"].quantile([0.25, 0.5, 0.75]).to_numpy()
    qm = tracts["EP_MINRTY"].quantile([0.25, 0.5, 0.75]).to_numpy()
    cut = tracts["popden"].quantile([1 / 3, 2 / 3]).to_numpy()
    f["pov_q"] = "Q" + pd.Series(np.digitize(f["EP_POV150"], qp, right=True) + 1).astype(str)
    f["age_q"] = "Q" + pd.Series(np.digitize(f["EP_AGE65"], qa, right=True) + 1).astype(str)
    f["min_q"] = "Q" + pd.Series(np.digitize(f["EP_MINRTY"], qm, right=True) + 1).astype(str)
    f["dens_t"] = pd.Series(np.digitize(f["popden"], cut, right=True)).map({0: "rural", 1: "mid", 2: "dense"})
    f["lines_c"] = pd.cut(f["n_lines"], [0, 1, 2, 4, np.inf], labels=["1", "2", "3-4", "5+"]).astype(str)
    return qp, qa, qm, cut


def _design_dummies(f):
    return dict(
        POV=_dummies(f, "pov_q", "Q1", "Poverty quarter (vs least poor Q1)"),
        AGE=_dummies(f, "age_q", "Q1", "Age 65+ quarter (vs youngest Q1)"),
        MIN=_dummies(f, "min_q", "Q1", "Minority quarter (vs lowest Q1)"),
        DENS=_dummies(f, "dens_t", "rural", "Density tercile (vs rural)"),
        LC=_dummies(f, "landcover", "Shrub", "Land cover (vs shrub)"),
        ECO=_dummies(f, "ecoregion", "Western Gulf Coastal Plain", "Ecoregion (vs Western Gulf Coastal Plain)"),
        LINES=_dummies(f, "lines_c", "1", "Lines in corridor (vs 1)"),
        SERV=_dummies(f, "service", "Transmission", "Service (vs transmission)"),
        COMM=_dummies(f, "commodity_group", "Natural gas", "Commodity (vs natural gas)"),
    )


class _Cells:
    """Per-cell sums (cell = T-4 permit x 25 km block) that give exactly the row-level weighted within-permit fit, and the
    bootstrap multipliers (whole permits, 25 km blocks; seed 392, systems first, then blocks)."""

    def __init__(self, f, draws):
        self.n = len(f)
        self.perm = np.unique(f["permit_code"].to_numpy(), return_inverse=True)[1]
        self.block = np.unique(eb.spatial_blocks(f[["x", "y"]].to_numpy(float), 25), return_inverse=True)[1]
        cell_key = self.perm.astype(np.int64) * (self.block.max() + 1) + self.block
        ukeys, self.cell = np.unique(cell_key, return_inverse=True)
        self.NC = len(ukeys)
        self.cell_perm, self.cell_block = ukeys // (self.block.max() + 1), ukeys % (self.block.max() + 1)
        self.S_cell = sp.csr_matrix((np.ones(self.n), (self.cell, np.arange(self.n))), shape=(self.NC, self.n))
        rng = np.random.default_rng(392)
        self.MULT = {}
        for name, k in [("systems", self.perm.max() + 1), ("blocks", self.block.max() + 1)]:
            self.MULT[name] = np.array(
                [np.bincount(rng.integers(0, k, k), minlength=k) for _ in range(draws)], dtype=float
            )
        self.CELL_OF = {"systems": self.cell_perm, "blocks": self.cell_block}

    def suff(self, M, yv, ww):
        Z = np.column_stack([M, yv])
        K = Z.shape[1]
        Sw = np.bincount(self.cell, ww, self.NC)
        Sz = self.S_cell @ (Z * ww[:, None])
        Szz = np.empty((self.NC, K, K))
        for i in range(K):
            Szz[:, i, :] = self.S_cell @ (Z * (ww * Z[:, i])[:, None])
        return Sw, Sz, Szz.reshape(self.NC, K * K), K

    @staticmethod
    def solve(mc, Sw, Sz, Szz, K, groups):
        G = groups.max() + 1
        ZZ = (mc @ Szz).reshape(K, K)
        Wg = np.bincount(groups, mc * Sw, G)
        Zg = np.zeros((G, K))
        np.add.at(Zg, groups, Sz * mc[:, None])
        keep = Wg > 0
        Am = ZZ - (Zg[keep] / Wg[keep][:, None]).T @ Zg[keep]
        k = K - 1
        beta = np.linalg.lstsq(Am[:k, :k], Am[:k, k], rcond=None)[0]
        return beta, 1 - (Am[k, k] - beta @ Am[:k, k]) / Am[k, k]

    def intervals(self, Sw, Sz, Szz, K, groups, draws):
        """2.5 and 97.5 percentiles of every coefficient under each bootstrap, same multiplier draws for every model."""
        each = {}
        for cname in ("systems", "blocks"):
            bs = np.array(
                [self.solve(self.MULT[cname][i][self.CELL_OF[cname]], Sw, Sz, Szz, K, groups)[0] for i in range(draws)]
            )
            each[cname] = np.nanquantile(bs, [0.025, 0.975], axis=0)
        return each


def _coef_rows(mname, names, est, r2, each, draws, var_permits, fe, nseg, gkm):
    rows = []
    for j, n in enumerate(names):
        widths = {c: each[c][1, j] - each[c][0, j] for c in each}
        wide = max(widths, key=widths.get)
        rows.append(
            {
                "model": mname,
                "term": n,
                "estimate": est[j],
                "lo95": each[wide][0, j],
                "hi95": each[wide][1, j],
                "lo95_systems": each["systems"][0, j],
                "hi95_systems": each["systems"][1, j],
                "lo95_blocks": each["blocks"][0, j],
                "hi95_blocks": each["blocks"][1, j],
                "interval_from": wide,
                "draws": draws,
                "permits_with_variation": var_permits[j] if fe and var_permits is not None else np.nan,
                "fixed_effects": "T-4 permit" if fe else "none",
                "model_r2": r2,
                "r2_kind": "within permit" if fe else "plain",
                "segments": nseg,
                "ground_km": gkm,
            }
        )
    return rows


# ---------------------------------------------------------------------------------------------------------- Block 4
def step4_wls(OUT):
    """Block 4: weighted least squares with T-4 permit fixed effects (absorbed by demeaning within permit), D50 bootstrap
    intervals. Computed from per-cell sums (cell = permit x 25 km block), which gives exactly the same estimate as the
    row-level weighted fit (checked below) but makes thousands of bootstrap draws fast."""
    t0 = time.time()
    f = pd.read_parquet(OUT / "C_features.parquet")
    ok = (
        np.isfinite(f["pct_less"])
        & (f["ground_km"] > 0)
        & f[["EP_POV150", "EP_AGE65", "EP_MINRTY", "popden"]].notna().all(axis=1)
    )
    print(
        f"dropped for a missing tract value: "
        f"{int((np.isfinite(f['pct_less']) & (f['ground_km'] > 0)).sum() - ok.sum())} segments"
    )
    f = f[ok].reset_index(drop=True)
    y, w = f["pct_less"].to_numpy(float), f["ground_km"].to_numpy(float)
    print(f"segments {len(y):,}, ground km {w.sum():,.0f}")
    tracts = f.drop_duplicates("GEOID")
    qp, qa, qm, cut = _quarter_design(f, tracts)
    print(
        f"cuts over the {len(tracts):,} tracts: poverty quarters {qp}, age 65+ quarters {qa}, minority quarters {qm}, "
        f"density terciles {cut.round(1)} people per sq mi"
    )
    f["comp_q"] = "Q" + (pd.qcut(f["comp_ndvi"], 5, labels=False) + 1).astype(str)
    f["crop"] = f["crop_share"].fillna(0)
    D = _design_dummies(f)
    POV, AGE, MIN, DENS, LC, ECO, LINES, SERV, COMM = (
        D[k] for k in ("POV", "AGE", "MIN", "DENS", "LC", "ECO", "LINES", "SERV", "COMM")
    )
    GREEN = _dummies(f, "comp_q", "Q3", "Nearby greenness quintile (vs middle Q3)")
    OTHER = {
        "Crop share (0 to 1)": f["crop"].to_numpy(float),
        "Metro county": f["metro"].to_numpy(float),
        **_dummies(f, "status", "In service", "Status (vs in service)"),
        "New strip (rule 1)": f["new_strip"].to_numpy(float),
        "Twin drawing": f["twin"].to_numpy(float),
    }
    W4 = {**POV, **AGE, **DENS, **LC, **ECO, **LINES, **SERV, **COMM}
    lo_, hi_ = np.quantile(y, [0.01, 0.99])
    MODELS = {
        "W1 poverty + ecoregion": (POV | ECO, True, y, DRAWS_KEY),
        "W2 + density": (POV | ECO | DENS, True, y, DRAWS_KEY),
        "W3 + land cover": (POV | ECO | DENS | LC, True, y, DRAWS_KEY),
        "W4 main: poverty, age, density, land cover, ecoregion, corridor, service, commodity": (W4, True, y, DRAWS_KEY),
        "W8 age + ecoregion": (AGE | ECO, True, y, DRAWS_KEY),
        "W5 W4 + minority quarter": (W4 | MIN, True, y, DRAWS_OTHER),
        "W9 W4 + nearby greenness quintile": (W4 | GREEN, True, y, DRAWS_OTHER),
        "W10 W4 + crop share, metro, status, new strip, twin": (W4 | OTHER, True, y, DRAWS_OTHER),
        "W11 W4 + all of the above (minority, greenness, crops, metro, status, new strip, twin)": (
            W4 | MIN | GREEN | OTHER,
            True,
            y,
            DRAWS_OTHER,
        ),
        "W6 W4 without permit fixed effects": (W4, False, y, DRAWS_OTHER),
        "W7 W4 with % less green capped at its 1st and 99th percentiles": (W4, True, np.clip(y, lo_, hi_), DRAWS_OTHER),
    }
    print(f"cap for W7: {lo_:.1f} to {hi_:.1f}")
    C = _Cells(f, DRAWS_KEY)
    perm, block = C.perm, C.block
    print(f"permits {perm.max() + 1:,}, 25 km blocks {block.max() + 1:,}, permit x block cells {C.NC:,}")

    def rowfit(M, yv):  # direct row-level weighted within-permit fit, used once as a check
        Z = np.column_stack([M, yv])
        Sp = sp.csr_matrix((np.ones(len(yv)), (perm, np.arange(len(yv)))))
        mean = (Sp @ (Z * w[:, None])) / (Sp @ w)[:, None]
        Z = Z - mean[perm]
        Xw = Z[:, :-1] * w[:, None]
        return np.linalg.lstsq(Xw.T @ Z[:, :-1], Xw.T @ Z[:, -1], rcond=None)[0]

    rows = []
    for mname, (terms, fe, yv, draws) in MODELS.items():
        names = list(terms)
        M = np.column_stack([terms[n] for n in names])
        Sw, Sz, Szz, K = C.suff(M, yv, w)
        groups = C.cell_perm if fe else np.zeros(C.NC, dtype=np.int64)  # no fixed effects = one group (an intercept)
        est, r2 = C.solve(np.ones(C.NC), Sw, Sz, Szz, K, groups)
        if mname.startswith("W4"):
            chk = rowfit(M, yv)
            print(f"  check: largest difference from the row-level fit = {np.max(np.abs(chk - est)):.2e}")
        sw_p = np.bincount(perm, w)
        mean = (sp.csr_matrix((w, (perm, np.arange(len(y))))) @ M) / sw_p[:, None]
        var_permits = [
            int((np.bincount(perm, np.abs(M[:, j] - mean[perm, j]) > 1e-9) > 0).sum()) for j in range(M.shape[1])
        ]
        each = C.intervals(Sw, Sz, Szz, K, groups, draws)
        rows += _coef_rows(mname, names, est, r2, each, draws, var_permits, fe, len(y), w.sum())
        print(
            f"{mname}: R2 ({'within permit' if fe else 'plain'}) {r2:.4f}; {draws} draws per clustering  "
            f"({time.time() - t0:.0f} s)",
            flush=True,
        )
        for r in rows[-len(names) :]:
            if r["term"].startswith(("Poverty", "Age", "Density", "Minority")):
                print(
                    f"    {r['term']:<45s} {r['estimate']:+.2f} [{r['lo95']:+.2f}, {r['hi95']:+.2f}] ({r['interval_from']}; "
                    f"systems [{r['lo95_systems']:+.2f}, {r['hi95_systems']:+.2f}], "
                    f"blocks [{r['lo95_blocks']:+.2f}, {r['hi95_blocks']:+.2f}])"
                )
    co = pd.DataFrame(rows)
    co.to_csv(OUT / "C_wls_coefficients.csv", index=False)
    print("\nMain model W4, every term (points of % less green):")
    for _, r in co[co["model"].str.startswith("W4")].iterrows():
        print(
            f"    {r['term']:<70s} {r['estimate']:+6.2f} [{r['lo95']:+6.2f}, {r['hi95']:+6.2f}]  "
            f"permits with variation {r['permits_with_variation']}"
        )
    print(f"done in {time.time() - t0:.0f} s")


# ---------------------------------------------------------------------------------------------------------- Block 5
def step5_collinearity(OUT):
    """Block 5: collinearity among poverty, density, age, minority, land cover and nearby greenness (printed only)."""
    f = pd.read_parquet(OUT / "C_features.parquet")
    ok = (
        np.isfinite(f["pct_less"])
        & (f["ground_km"] > 0)
        & f[["EP_POV150", "EP_AGE65", "EP_MINRTY", "popden"]].notna().all(axis=1)
    )
    f = f[ok].reset_index(drop=True)
    w = f["ground_km"].to_numpy(float)
    dev = f["landcover"].str.startswith("Developed").astype(float)
    forest = f["landcover"].str.contains("forest|Woody", regex=True).astype(float)
    V = pd.DataFrame(
        {
            "poverty": f["EP_POV150"],
            "age65": f["EP_AGE65"],
            "minority": f["EP_MINRTY"],
            "log10 density": np.log10(f["popden"] + 1),
            "developed": dev,
            "forest/woody wetland": forest,
            "crops": (f["landcover"] == "Crops").astype(float),
            "crop share": f["crop_share"].fillna(0),
            "nearby greenness": f["comp_ndvi"],
            "metro": f["metro"].astype(float),
            "lines": f["n_lines"].astype(float),
            "pct less green": f["pct_less"],
        }
    )

    def wcorr(D, ww):
        Z = D.to_numpy(float)
        m = np.average(Z, axis=0, weights=ww)
        Z = Z - m
        C = (Z * ww[:, None]).T @ Z
        d = np.sqrt(np.diag(C))
        return pd.DataFrame(C / np.outer(d, d), index=D.columns, columns=D.columns)

    pd.set_option("display.width", 250)
    print("Weighted correlations, segment level (ground km weights):")
    print(wcorr(V, w).round(2).to_string())
    perm = np.unique(f["permit_code"].to_numpy(), return_inverse=True)[1]
    Sm = sp.csr_matrix((np.ones(len(w)), (perm, np.arange(len(w)))), shape=(perm.max() + 1, len(w)))
    Z = V.to_numpy(float)
    mean = (Sm @ (Z * w[:, None])) / (Sm @ w)[:, None]
    Vd = pd.DataFrame(Z - mean[perm], columns=V.columns)
    print(
        "\nWeighted correlations WITHIN the same T-4 permit (each variable minus its permit mean), "
        "which is what the fixed-effects model sees:"
    )
    print(wcorr(Vd, w).round(2).to_string())

    def vif(D, ww):
        Rm = wcorr(D, ww).to_numpy()
        return pd.Series(np.diag(np.linalg.inv(Rm)), index=D.columns)

    cols = [
        "poverty",
        "age65",
        "minority",
        "log10 density",
        "developed",
        "forest/woody wetland",
        "crops",
        "crop share",
        "nearby greenness",
        "metro",
        "lines",
    ]
    print("\nVariance inflation factors (continuous versions; 1 = no overlap, above 5 = worrying, above 10 = serious):")
    print(pd.DataFrame({"across Texas": vif(V[cols], w), "within permit": vif(Vd[cols], w)}).round(2).to_string())
    tr = f.drop_duplicates("GEOID")
    print(f"\nTract level ({len(tr):,} tracts holding measured pipe), Spearman correlations:")
    print(tr[["EP_POV150", "EP_AGE65", "EP_MINRTY", "popden"]].corr("spearman").round(2).to_string())


# ---------------------------------------------------------------------------------------------------------- Block 6
def step6_figures(OUT):
    """Block 6: the two figures (from C_importance.csv and C_partial_dependence.csv)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    SURF, INK, INK2, MUTED, GRIDC, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
    BLUE, ORANGE, AQUA, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#898781"
    plt.rcParams.update(
        {
            "font.family": "Segoe UI",
            "font.size": 13,
            "axes.edgecolor": AXIS,
            "axes.labelcolor": INK2,
            "xtick.color": INK2,
            "ytick.color": INK,
            "axes.facecolor": SURF,
            "figure.facecolor": SURF,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    imp = pd.read_csv(OUT / "C_importance.csv")
    imp = imp[imp["grouping"] == "T-4 permit"]

    def series(prefix):
        return imp[imp["model"].str.startswith(prefix)].set_index("label")["r2_drop_mean"]

    FLOOR = 3e-4
    fig, axes = plt.subplots(1, 2, figsize=(16, 8.5), sharey=True)
    order = list(dict.fromkeys(["How green nearby land is"] + series("V4b").index.tolist() + ["Location (x, y)"]))
    order = [o for o in order if o != "Twin drawing"]
    order = sorted(
        order,
        key=lambda o: (
            max(series("V4 ").get(o, 0), series("V5 ").get(o, 0))
            if o == "How green nearby land is"
            else max(series("V4b").get(o, 0), series("V5b").get(o, 0))
        ),
    )
    ypos = {o: i for i, o in enumerate(order)}
    for ax, (title, a, b) in zip(
        axes, [("With nearby greenness", "V4 ", "V5 "), ("Without nearby greenness", "V4b", "V5b")]
    ):
        for pref, col, lab, dy in [
            (a, BLUE, "No location in the model", 0.13),
            (b, ORANGE, "With location (x, y)", -0.13),
        ]:
            s = series(pref)
            for o in order:
                if o in s.index:
                    v = max(s[o], FLOOR)
                    ax.plot([FLOOR, v], [ypos[o] + dy] * 2, color=col, lw=2, solid_capstyle="round")
                    ax.plot(v, ypos[o] + dy, "o", ms=8, color=col, mec=SURF, mew=2, label=lab)
        ax.set_xscale("log")
        ax.set_xlim(FLOOR, 8)
        ax.set_title(title, loc="left", fontsize=15, color=INK, fontweight="semibold")
        ax.grid(axis="x", color=GRIDC, lw=0.8)
        ax.set_axisbelow(True)
        ax.set_xlabel("Drop in out-of-fold R² when the factor is shuffled (log scale)")
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(len(order)))
    axes[0].set_yticklabels(order)
    h, l = axes[0].get_legend_handles_labels()
    seen = dict(zip(l, h))
    fig.legend(
        seen.values(), seen.keys(), loc="upper left", bbox_to_anchor=(0.30, 0.905), ncol=2, frameon=False, fontsize=13
    )
    fig.suptitle(
        "What explains how much less green the land beside the pipe is",
        x=0.01,
        ha="left",
        fontsize=19,
        color=INK,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.01,
        0.925,
        "Gradient boosting on 292,989 pipeline segments, weighted by km of corridor ground; folds grouped by pipeline "
        "system (T-4 permit). Longer = matters more.",
        fontsize=12,
        color=INK2,
    )
    fig.text(
        0.01,
        0.015,
        "Nearby greenness is partly built in: noise in the comparison ring enters the gap with the opposite sign. "
        "New strip is also partly built in (it is found from the same record). Values at the left edge are zero or below.",
        fontsize=11,
        color=MUTED,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.88))
    fig.savefig(OUT / "C_importance.png", dpi=150)
    plt.close(fig)

    pdd = pd.read_csv(OUT / "C_partial_dependence.csv")
    pdd = pdd[pdd["grouping"] == "T-4 permit"]
    QC = [c for c in pdd.columns if c.startswith("q") and c[1:].isdigit()]
    QSP = np.array([int(c[1:]) for c in QC])
    f = pd.read_parquet(
        OUT / "C_features.parquet", columns=["GEOID", "EP_POV150", "EP_AGE65", "popden", "pct_less", "ground_km"]
    )
    f = f[np.isfinite(f["pct_less"]) & (f["ground_km"] > 0)].drop_duplicates("GEOID")
    PANELS = [
        ("EP_POV150", "Poverty (below 150% of poverty line)", "{:.0f}%"),
        ("EP_AGE65", "Age 65+", "{:.0f}%"),
        ("popden", "Population density", "{:,.0f}/sq mi"),
    ]
    LINES = [
        ("V1", "Ecoregion + poverty only", GRAY, "--"),
        ("V3 ", "+ density, land cover, crop share", AQUA, "-"),
        ("V4b", "All factors except nearby greenness", BLUE, "-"),
        ("V5b", "Same + location", ORANGE, "-"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(17, 6.6), sharey=True)
    for ax, (feat, title, fmt) in zip(axes, PANELS):
        for pref, lab, col, ls in LINES:
            t = pdd[(pdd["feature"] == feat) & pdd["model"].str.startswith(pref)]
            if t.empty:
                continue
            C = t[QC].to_numpy(float)
            C = C - C.mean(axis=1, keepdims=True)
            ax.fill_between(QSP, C.min(0), C.max(0), color=col, alpha=0.13, lw=0)
            ax.plot(QSP, C.mean(0), color=col, lw=2.2, ls=ls, label=lab)
        ax.axhline(0, color=AXIS, lw=1)
        ax.axvspan(5, 25, color=GRIDC, alpha=0.35, lw=0)
        ax.axvspan(75, 95, color=GRIDC, alpha=0.35, lw=0)
        ticks = [5, 25, 50, 75, 95]
        vals = f[feat].quantile(np.array(ticks) / 100).to_numpy()
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{p}th\n{fmt.format(v)}" for p, v in zip(ticks, vals)], fontsize=11)
        ax.set_title(title, loc="left", fontsize=15, color=INK, fontweight="semibold")
        ax.set_xlabel("Census tracts holding measured pipe, percentile")
        ax.grid(axis="y", color=GRIDC, lw=0.8)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Change in predicted % less green (points)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper left", bbox_to_anchor=(0.01, 0.905), ncol=4, frameon=False, fontsize=12.5)
    fig.suptitle(
        "Does the neighborhood still matter once the other factors are in?",
        x=0.01,
        ha="left",
        fontsize=19,
        color=INK,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.01,
        0.925,
        "Partial dependence from gradient boosting; line = mean of 5 held-out folds grouped by pipeline system, shading = "
        "range across folds. Each curve centred on its own average. Shaded columns = bottom and top quarter of tracts.",
        fontsize=11.5,
        color=INK2,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.savefig(OUT / "C_partial_dependence.png", dpi=150)
    plt.close(fig)
    print("wrote C_importance.png and C_partial_dependence.png")


# ---------------------------------------------------------------------------------------------------------- Block 7
def step7_greenness_checks(OUT):
    """Block 7 (added on request in the log): is nearby greenness a real confound or a built-in artifact?
    (1) control for nearby greenness measured independently of the outcome's own comparison-ring noise:
        (1a) Landsat-era comparison NDVI (median of springs 2008-2017, put on the Sentinel-2 scale with each region's own
             2026 line, S2026_comp ~ L2026_comp, since 2026 has both sensors), outcome unchanged (2018-2026 gap);
        (1b) split springs: outcome = gap from even springs 2018-2026, control = comparison NDVI from odd springs
             2019-2025 (rule 1 applied).
    (2) outcome on the local scale: each segment's own gap / own comparison NDVI ("median of ratios" form), comparison
        NDVI > 0.05 (the project's rule in percent_forms), no greenness control; also capped at its 1st/99th percentiles.
    (3) does nearby greenness differ between the bottom and top quarters of poverty and age within permit?
    All: the W4 design + T-4 permit effects, D50 wider interval, 2,000 draws per clustering, same seed and draws as Block
    4. Rows left out of a model get weight 0."""
    import warnings

    t0 = time.time()
    DRAWS = 2000
    f = pd.read_parquet(OUT / "C_features.parquet")
    ok = (
        np.isfinite(f["pct_less"])
        & (f["ground_km"] > 0)
        & f[["EP_POV150", "EP_AGE65", "EP_MINRTY", "popden"]].notna().all(axis=1)
    )
    f = f[ok].reset_index(drop=True)
    y0, w0 = f["pct_less"].to_numpy(float), f["ground_km"].to_numpy(float)
    base = 0.358067
    print(f"segments {len(f):,} (same rows as block 4)")

    # ---- per-segment greenness and split-spring values from the spring table ----
    cols = (
        ["segment_id", "region"]
        + [f"L{y}_comp" for y in list(range(2008, 2018)) + [2026]]
        + [f"S{y}" for y in range(2018, 2027)]
        + [f"S{y}_comp" for y in range(2018, 2027)]
    )
    d = (
        pd.read_parquet(epr.OUT / "segment_spring.parquet", columns=cols)
        .set_index("segment_id")
        .reindex(f["segment_id"])
    )
    lines = {}
    for r, g in d.groupby("region"):
        m = np.isfinite(g["L2026_comp"]) & np.isfinite(g["S2026_comp"])
        b, a = np.polyfit(g.loc[m, "L2026_comp"], g.loc[m, "S2026_comp"], 1)
        lines[r] = (a, b, np.corrcoef(g.loc[m, "L2026_comp"], g.loc[m, "S2026_comp"])[0, 1], int(m.sum()))
    print("Landsat -> Sentinel-2 line for comparison NDVI, spring 2026, per region (intercept, slope, r, segments):")
    for r, v in lines.items():
        print(f"  {r:<32s} {v[0]:+.4f} {v[1]:.4f}  r={v[2]:.3f}  n={v[3]:,}")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        lmed = np.nanmedian(d[[f"L{y}_comp" for y in range(2008, 2018)]].to_numpy(float), axis=1)
        ia = d["region"].map({r: v[0] for r, v in lines.items()}).to_numpy(float)
        ib = d["region"].map({r: v[1] for r, v in lines.items()}).to_numpy(float)
        comp_landsat = ia + ib * lmed
        appeared = (
            f["segment_id"]
            .map(
                pd.read_csv(epr.OUT / "strips.csv", usecols=["segment_id", "appeared"]).set_index("segment_id")[
                    "appeared"
                ]
            )
            .to_numpy(float)
        )

        def med(kind, years):
            M = np.column_stack([d[f"S{yy}{kind}"].to_numpy(float) for yy in years])
            before = np.isfinite(appeared)[:, None] & (
                np.array(years)[None, :] < appeared[:, None]
            )  # rule 1, as eb.data()
            return np.nanmedian(np.where(before, np.nan, M), axis=1)

        gap_even = med("", [2018, 2020, 2022, 2024, 2026])
        comp_odd = med("_comp", [2019, 2021, 2023, 2025])
    comp_s2 = f["comp_ndvi"].to_numpy(float)
    fin = np.isfinite(comp_landsat)
    print(
        f"Landsat-era nearby NDVI present for {fin.sum():,} of {len(f):,}; weighted corr with the 2018-2026 comparison NDVI "
        f"{np.corrcoef(comp_landsat[fin], comp_s2[fin])[0, 1]:.3f}; medians {np.nanmedian(comp_landsat):.3f} vs {np.nanmedian(comp_s2):.3f}"
    )
    fe2 = np.isfinite(gap_even) & np.isfinite(comp_odd)
    print(
        f"split springs: even-spring gap and odd-spring comparison both present for {fe2.sum():,}; corr(odd comp, even comp-free) n/a; "
        f"corr(odd comp, 2018-2026 comp) {np.corrcoef(comp_odd[fe2], comp_s2[fe2])[0, 1]:.3f}"
    )

    # ---- design (as block 4) ----
    tracts = f.drop_duplicates("GEOID")
    _quarter_design(f, tracts)

    def quint(v):
        q = np.full(len(v), "none", dtype=object)
        m = np.isfinite(v)
        q[m] = "Q" + (pd.qcut(v[m], 5, labels=False) + 1).astype(str)
        return q

    f["lgreen_q"] = quint(comp_landsat)
    f["oddgreen_q"] = quint(comp_odd)
    D = _design_dummies(f)
    POV, AGE, MIN, DENS, LC, ECO, LINES, SERV, COMM = (
        D[k] for k in ("POV", "AGE", "MIN", "DENS", "LC", "ECO", "LINES", "SERV", "COMM")
    )
    LGREEN = _dummies(f, "lgreen_q", "Q3", "Landsat-era nearby greenness quintile (vs middle Q3)")
    ODDGREEN = _dummies(f, "oddgreen_q", "Q3", "Odd-spring nearby greenness quintile (vs middle Q3)")
    W4 = {**POV, **AGE, **DENS, **LC, **ECO, **LINES, **SERV, **COMM}
    LLIN = {
        "Landsat-era nearby NDVI (per 0.01)": np.nan_to_num(comp_landsat * 100 - np.nanmean(comp_landsat * 100)),
        "Landsat-era nearby NDVI missing": (~np.isfinite(comp_landsat)).astype(float),
    }

    local = np.where(comp_s2 > 0.05, -100 * f["gap"].to_numpy(float) / np.where(comp_s2 > 0.05, comp_s2, 1), np.nan)
    lw = np.isfinite(local)
    print(
        f"local % (own comparison NDVI > 0.05): {lw.sum():,} segments, {w0[lw].sum():,.0f} ground km; weighted median "
        f"{np.median(np.repeat(local[lw], 1)):.2f} (unweighted), excluded {(~lw).sum():,} with nearby NDVI <= 0.05"
    )
    lc_lo, lc_hi = np.nanquantile(local, [0.01, 0.99])
    even_pct = -100 * gap_even / base

    def m_(yv, mask=None):
        mask = np.isfinite(yv) if mask is None else (mask & np.isfinite(yv))
        return np.where(mask, yv, 0.0), np.where(mask, w0, 0.0)

    MODELS = {
        "X0 W4 refit (reference, 2018-2026 % less green)": (W4, *m_(y0)),
        "X1a W4 + Landsat-era (2008-2017) nearby greenness quintile": (W4 | LGREEN, *m_(y0)),
        "X1a2 W4 + Landsat-era nearby NDVI, linear": (W4 | LLIN, *m_(y0)),
        "X1a3 W4 + Landsat-era nearby greenness quintile + minority quarter": (W4 | LGREEN | MIN, *m_(y0)),
        "X1b0 W4, outcome = even-spring % less green (reference for X1b)": (W4, *m_(even_pct, fe2)),
        "X1b W4 + odd-spring nearby greenness quintile, outcome = even-spring % less green": (
            W4 | ODDGREEN,
            *m_(even_pct, fe2),
        ),
        "X2 W4, outcome = local % less green (own gap / own nearby NDVI), no greenness control": (W4, *m_(local)),
        "X2c same, local % capped at its 1st and 99th percentiles": (W4, *m_(np.clip(local, lc_lo, lc_hi))),
        "X3a outcome = nearby NDVI 2018-2026 (hundredths), permit effects + ecoregion only": (
            POV | AGE | ECO,
            *m_(comp_s2 * 100),
        ),
        "X3b outcome = nearby NDVI 2018-2026 (hundredths), W4 design": (W4, *m_(comp_s2 * 100)),
        "X3c outcome = Landsat-era nearby NDVI (hundredths), W4 design": (W4, *m_(comp_landsat * 100)),
    }

    C = _Cells(f, DRAWS)
    rows = []
    SHOW = ("Poverty", "Age", "Minority", "Landsat-era", "Odd-spring")
    for mname, (terms, yv, ww) in MODELS.items():
        names = list(terms)
        M = np.column_stack([terms[n] for n in names])
        Sw, Sz, Szz, K = C.suff(M, yv, ww)
        est, r2 = C.solve(np.ones(C.NC), Sw, Sz, Szz, K, C.cell_perm)
        each = C.intervals(Sw, Sz, Szz, K, C.cell_perm, DRAWS)
        rows += _coef_rows(mname, names, est, r2, each, DRAWS, None, True, int((ww > 0).sum()), ww.sum())
        print(
            f"{mname}: {int((ww > 0).sum()):,} segments, within-permit R2 {r2:.4f}  ({time.time() - t0:.0f} s)",
            flush=True,
        )
        for r in rows[-len(names) :]:
            if r["term"].startswith(SHOW):
                print(
                    f"    {r['term']:<62s} {r['estimate']:+.2f} [{r['lo95']:+.2f}, {r['hi95']:+.2f}] ({r['interval_from']})"
                )
    new = pd.DataFrame(rows)
    old = pd.read_csv(OUT / "C_wls_coefficients.csv")
    pd.concat([old[~old["model"].str.startswith("X")], new], ignore_index=True).to_csv(
        OUT / "C_wls_coefficients.csv", index=False
    )
    # implied confound: within-permit greenness difference (X3c) x the greenness slope (X1a2)
    g = new.set_index(["model", "term"])["estimate"]
    slope = g[("X1a2 W4 + Landsat-era nearby NDVI, linear", "Landsat-era nearby NDVI (per 0.01)")]
    for lab, term in [
        ("poverty", "Poverty quarter (vs least poor Q1): Q4"),
        ("age 65+", "Age 65+ quarter (vs youngest Q1): Q4"),
    ]:
        dg = g[("X3c outcome = Landsat-era nearby NDVI (hundredths), W4 design", term)]
        print(
            f"implied confound for {lab} Q4 vs Q1: nearby NDVI differs by {dg:+.2f} hundredths x {slope:+.3f} points per "
            f"hundredth = {dg * slope:+.2f} points"
        )
    print(f"appended to C_wls_coefficients.csv; done in {time.time() - t0:.0f} s")


STEPS = [
    step1_features,
    step2_tuning,
    step3_boosting,
    step3b_boosting_no_greenness,
    step4_wls,
    step5_collinearity,
    step6_figures,
    step7_greenness_checks,
]

INPUTS = {
    "segment_spring": epr.OUT / "segment_spring.parquet",
    "strips": epr.OUT / "strips.csv",
    "sharing": eb.D50 / "sharing.csv",
    "correlogram": eb.D50 / "correlogram.csv",
    "segment_class": R / "exploration_2026-10-12" / "3_segment_class.parquet",
    "crop_share": R / "exploration_2026-10-12" / "7_crop_share.parquet",
    "segment_tract": R / "vulnerability" / "segment_tract.csv",
    "svi": P / "data" / "svi" / "Texas.csv",
}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=R / SAVED, help=f"output folder (default results/{SAVED})")
    ap.add_argument(
        "--overwrite-saved", action="store_true", help="write into a folder that holds the saved run_log_C.txt"
    )
    ap.add_argument(
        "--steps", nargs="+", choices=[s.__name__ for s in STEPS], help="run only these steps (default: all, in order)"
    )
    a = ap.parse_args(argv)
    out = a.out
    if (out / "run_log_C.txt").exists() and not a.overwrite_saved:
        raise SystemExit(
            f"{out} holds the saved results (run_log_C.txt). Name another folder with --out, or pass --overwrite-saved."
        )
    cache = epr.OUT / "segment_spring.parquet"
    if not epr.fresh(cache):
        raise SystemExit(
            f"{cache} is not fresh (every_pipeline_record.fresh() is False): load() would rebuild it. Stopping; "
            "see the stale-cache warning in RUN_ORDER.md."
        )
    if not (eb.D50 / "sharing.csv").exists():
        raise SystemExit(f"{eb.D50 / 'sharing.csv'} is missing: sharing() would rebuild it through load(). Stopping.")
    out.mkdir(parents=True, exist_ok=True)
    chosen = [s for s in STEPS if a.steps is None or s.__name__ in a.steps]
    with logged_run(out, "run_log_c_rebuild.txt", inputs=INPUTS, script=__file__, json_name="provenance_c.json"):
        for step in chosen:
            print(f"==================== {step.__name__} ====================", flush=True)
            step(out)


if __name__ == "__main__":
    main()
