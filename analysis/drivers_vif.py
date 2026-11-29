"""Collinearity (VIF) of the 17 numeric predictors behind the Nov 7 corridor-gap models (indices_2026-11-07, ML a),
and a reduced linear regression that keeps one nearby-greenness term, scored the same way (5-fold grouped by T-4 permit).
Feature table rebuilt exactly as in indices_2026-11-07/run_log.txt lines 705-722. Writes beside itself.
Run: python analysis/drivers_vif.py (the repo venv)"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error
from statsmodels.stats.outliers_influence import variance_inflation_factor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the repository
from common.config import P  # noqa: E402  the project folder

HERE = P / "outputs/results/models_2026-11/drivers_vif"
A = P / "outputs/agent"
OUT = P / "outputs/results/indices_2026-11-07"
HERE.mkdir(parents=True, exist_ok=True)  # a clean project folder has no results folder yet
IDX = ["NDVI", "NDMI", "SAVI", "MNDWI", "NDRE", "S2REP", "BSI"]
seg = pd.read_parquet(
    A / "segments.parquet",
    columns=[
        "segment_id",
        "T4PERMIT",
        "ecoregion",
        "elevation_m",
        "slope_deg",
        "hand_m",
        "twi",
        "water_share",
        "soil_texture",
        "diameter_in",
        "commodity_group",
        "service",
        "status",
        "location_accuracy",
    ],
).set_index("segment_id")
sv = pd.read_parquet(OUT / "segment_gaps_natural.parquet")
gap = (
    sv[(sv["ring"] == "0-50") & (sv["grp"] == "natural")]
    .pivot(index="segment_id", columns="index", values="gap")[IDX]
    .dropna()
)
permit = seg["T4PERMIT"].astype(str).str.strip()
permit = permit.where(~permit.isin(["", "None", "nan"]), "segment " + permit.index)
groups = pd.factorize(permit.reindex(gap.index))[0]
cl = pd.read_csv(OUT / "segment_comparison_level.csv", index_col="segment_id").add_prefix("nearby_")
sh = pd.read_parquet(OUT / "seg_spring_natural_pixels.parquet")
sh = sh[sh["ring"] == "0-50"].groupby("segment_id")[["forest", "shrub", "grassland", "total"]].sum()
lc = pd.DataFrame({f"share_{c}": sh[c] / sh["total"] for c in ["forest", "shrub", "grassland"]})
dr = pd.read_parquet(A / "drought.parquet", columns=["zone_id", "spei90d"])
dr["segment_id"] = dr["zone_id"].str.rsplit("_r", n=1).str[0]
dr = dr.groupby("segment_id")["spei90d"].mean().rename("drought_spei90d")
F = seg.join(cl).join(lc).join(dr).reindex(gap.index)
F["soil_texture"] = F["soil_texture"].astype("Int64").astype(str)
num = [c for c in F.columns if c.startswith("nearby_")] + [
    "share_forest",
    "share_shrub",
    "share_grassland",
    "elevation_m",
    "slope_deg",
    "hand_m",
    "twi",
    "water_share",
    "diameter_in",
    "drought_spei90d",
]
cat = ["ecoregion", "commodity_group", "service", "status", "location_accuracy", "soil_texture"]
y = gap["NDVI"]
print(f"{len(F):,} segments, {len(set(groups))} permit groups")

Z = F[num].fillna(F[num].median())
Z = (Z - Z.mean()) / Z.std()
Zc = np.column_stack([np.ones(len(Z)), Z.to_numpy()])
vif = pd.DataFrame(
    {"feature": num, "vif": [variance_inflation_factor(Zc, i + 1) for i in range(len(num))]}
).sort_values("vif", ascending=False)
vif.to_csv(HERE / "vif_all17.csv", index=False)
print(vif.round(1).to_string(index=False))

reduced = [
    "nearby_NDVI",
    "share_forest",
    "share_shrub",
    "elevation_m",
    "slope_deg",
    "hand_m",
    "twi",
    "water_share",
    "diameter_in",
    "drought_spei90d",
]
Zr = Z[reduced]
Zrc = np.column_stack([np.ones(len(Zr)), Zr.to_numpy()])
vr = pd.DataFrame(
    {"feature": reduced, "vif": [variance_inflation_factor(Zrc, i + 1) for i in range(len(reduced))]}
).sort_values("vif", ascending=False)
vr.to_csv(HERE / "vif_reduced.csv", index=False)
print(vr.round(2).to_string(index=False))


def score(cols, model, scale):
    X = F[cols + cat].copy()
    for c in cat:
        X[c] = X[c].astype(str)
    numt = (
        make_pipeline(SimpleImputer(strategy="median"), StandardScaler()) if scale else SimpleImputer(strategy="median")
    )
    pipe = make_pipeline(
        ColumnTransformer([("n", numt, cols), ("c", OneHotEncoder(handle_unknown="ignore"), cat)]), model
    )
    pred = np.empty(len(y))
    fold = []
    for tr, te in GroupKFold(n_splits=5).split(X, y, groups):
        pred[te] = pipe.fit(X.iloc[tr], y.iloc[tr]).predict(X.iloc[te])
        fold.append(r2_score(y.iloc[te], pred[te]))
    return r2_score(y, pred), float(np.sqrt(mean_squared_error(y, pred))), min(fold), max(fold)


rows = []
for name, cols, m, sc in [
    ("mean baseline", [], None, True),
    ("linear regression, all 17 numeric + 6 categorical", num, LinearRegression(), True),
    ("linear regression, reduced (1 nearby index; 10 numeric + 6 categorical)", reduced, LinearRegression(), True),
    (
        "random forest, reduced",
        reduced,
        RandomForestRegressor(n_estimators=500, min_samples_leaf=5, n_jobs=-1, random_state=392),
        False,
    ),
]:
    if m is None:
        pred = np.empty(len(y))
        for tr, te in GroupKFold(n_splits=5).split(F, y, groups):
            pred[te] = y.iloc[tr].mean()
        r = (r2_score(y, pred), float(np.sqrt(mean_squared_error(y, pred))), np.nan, np.nan)
    else:
        r = score(cols, m, sc)
    rows.append(
        {"model": name, "heldout_R2": r[0], "heldout_RMSE": r[1], "fold_R2_min": r[2], "fold_R2_max": r[3], "n": len(y)}
    )
out = pd.DataFrame(rows)
out.to_csv(HERE / "scores.csv", index=False)
print(out.round(4).to_string(index=False))
