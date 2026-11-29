"""Statewide spring NDVI gap 2008-2026 (network as it stood each spring, rule 1, Landsat on the Sentinel-2 scale):
straight-line trend against a fit that lets the level (and the slope) change at 2018, when the satellite changed.
Inputs: every_pipeline_record/by_spring.csv and fixes_2026-11-07/2.1_weather_trend/by_spring.csv (greenness departure).
Run: python analysis/trend_sensor_break.py (the repo venv)."""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the repository
from common.config import P  # noqa: E402  the project folder

HERE = P / "outputs/results/models_2026-11/trend_sensor_break"
R = HERE.parents[1]
HERE.mkdir(parents=True, exist_ok=True)  # a clean project folder has no results folder yet
s = pd.read_csv(R / "every_pipeline_record" / "by_spring.csv")
w = pd.read_csv(R / "fixes_2026-11-07" / "2.1_weather_trend" / "by_spring.csv")
d = pd.DataFrame({"year": s["year"], "gap": s["gap: Network as it stood each spring (D37 rule 1)"]})
d = d.merge(w[["year", "statewide_departure"]], on="year")
d["dec"] = (d["year"] - 2017.5) / 10  # decades, centred at the sensor change
d["s2"] = (d["year"] >= 2018).astype(int)
models = {
    "A straight line": "gap ~ dec",
    "B line + step at 2018": "gap ~ dec + s2",
    "C separate lines before/after 2018": "gap ~ dec * s2",
    "D line + step + spring greenness": "gap ~ dec + s2 + statewide_departure",
}
rows = []
for name, f in models.items():
    m = smf.ols(f, d).fit()
    h = m.get_robustcov_results("HC3")
    for i, t in enumerate(m.params.index):
        rows.append(
            {
                "model": name,
                "formula": f,
                "term": t,
                "estimate": m.params.iloc[i],
                "se_hc3": h.bse[i],
                "p_hc3": h.pvalues[i],
                "r2": m.rsquared,
                "adj_r2": m.rsquared_adj,
                "aic": m.aic,
                "rmse": float(np.sqrt(np.mean(m.resid**2))),
                "n": int(m.nobs),
            }
        )
    # leave-one-spring-out prediction error (19 folds)
    err = []
    for k in range(len(d)):
        mk = smf.ols(f, d.drop(index=k)).fit()
        err.append(d.loc[k, "gap"] - float(mk.predict(d.loc[[k]]).iloc[0]))
    for r in rows:
        if r["model"] == name:
            r["loo_rmse"] = float(np.sqrt(np.mean(np.square(err))))
out = pd.DataFrame(rows)
out.to_csv(HERE / "models.csv", index=False)
d.to_csv(HERE / "series.csv", index=False)
pd.set_option("display.width", 200)
print(out.round(5).to_string(index=False))
