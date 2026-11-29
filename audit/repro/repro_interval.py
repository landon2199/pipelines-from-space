"""Read-only: reproduce the D50 Texas permit-cluster interval [1.61, 1.94] (2,000 draws, seed 392, after the
correlogram's one rng.choice call), with the segment order the repo uses (parquet order, left merges)."""

import sys
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import pyogrio

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # the repository
from common.config import P  # noqa: E402  the project folder

E = P / "outputs" / "results" / "every_pipeline_record"
S = P / "outputs" / "zones" / "statewide"
years = list(range(2018, 2027))
d = pd.read_parquet(
    E / "segment_spring.parquet",
    columns=["segment_id", "piece_m"] + [f"S{y}" for y in years] + [f"S{y}_comp" for y in years],
)
st = pd.read_csv(E / "strips.csv", usecols=["segment_id", "appeared"]).set_index("segment_id")["appeared"]
app = d["segment_id"].map(st).to_numpy(float)
Y = np.array(years)
before = np.isfinite(app)[:, None] & (Y[None, :] < app[:, None])
with warnings.catch_warnings():
    warnings.simplefilter("ignore", RuntimeWarning)
    d["gap"] = np.nanmedian(np.where(before, np.nan, d[[f"S{y}" for y in years]].to_numpy(float)), 1)
    d["comp"] = np.nanmedian(np.where(before, np.nan, d[[f"S{y}_comp" for y in years]].to_numpy(float)), 1)
d = d[["segment_id", "piece_m", "gap", "comp"]]
permits = pd.concat(
    [
        pyogrio.read_dataframe(
            f, layer="segments", read_geometry=False, columns=["segment_id", "T4PERMIT"], where="has_comparison = 1"
        )
        for f in sorted(S.glob("[0-9][0-9]_*.gpkg"))
    ]
)
d = d.merge(permits, on="segment_id", how="left").dropna(subset=["gap", "comp"])
d = d.merge(
    pd.read_csv(E / "headline_D50" / "sharing.csv", usecols=["segment_id", "n_census"]), on="segment_id", how="left"
)
print("segments", len(d))
permit = pd.factorize(d["T4PERMIT"].fillna("(none)").where(d["T4PERMIT"].astype(str).str.strip() != "", "(none)"))[0]
w = d["piece_m"].to_numpy(float) / d["n_census"].to_numpy(float)
rng = np.random.default_rng(392)
rng.choice(len(d), min(20_000, len(d)), replace=False)  # the correlogram's draw
og, oc = np.argsort(d["gap"].to_numpy(float), kind="stable"), np.argsort(d["comp"].to_numpy(float), kind="stable")
sg, sc = d["gap"].to_numpy(float)[og], d["comp"].to_numpy(float)[oc]


def med(sv, o, ww):
    c = np.cumsum(ww[o])
    return sv[min(np.searchsorted(c, c[-1] / 2), len(sv) - 1)]


n = permit.max() + 1
print("permit clusters", n)
pct = np.empty(2000)
for b in range(2000):
    ww = w * np.bincount(rng.integers(0, n, n), minlength=n)[permit]
    pct[b] = -med(sg, og, ww) / med(sc, oc, ww) * 100
print("pct interval", np.percentile(pct, [2.5, 97.5]))
