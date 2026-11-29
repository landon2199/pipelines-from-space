"""Read-only reproduction check of two reported numbers, written independently of the repo's helpers.
1. D50 headline: per km of corridor ground, Texas / lone / shared, from segment_spring.parquet + strips.csv + sharing.csv.
2. H4a slope: OLS of NDVI_E1 on log10 barrels + crude + excavation + hand_m + slope_deg + landsat, HC3 SE.
"""

import sys
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # the repository
from common.config import R as P  # noqa: E402  the project results folder

E = P / "every_pipeline_record"


def wmed(v, w):
    o = np.argsort(v, kind="stable")
    v, w = v[o], w[o]
    c = np.cumsum(w)
    return v[min(np.searchsorted(c, c[-1] / 2), len(v) - 1)]


which = sys.argv[1] if len(sys.argv) > 1 else "both"
if which in ("both", "d50"):
    years = list(range(2018, 2027))
    cols = ["segment_id", "ecoregion", "piece_m"] + [f"S{y}" for y in years] + [f"S{y}_comp" for y in years]
    schema = pq.read_schema(E / "segment_spring.parquet").names
    missing = [c for c in cols if c not in schema]
    print("missing cols:", missing)
    d = pd.read_parquet(E / "segment_spring.parquet", columns=[c for c in cols if c in schema])
    sh = pd.read_csv(E / "headline_D50" / "sharing.csv", usecols=["segment_id", "n_lines", "n_census"])
    for strips_name in ["strips.csv", "strips_before_D50.csv"]:
        st = pd.read_csv(E / strips_name, usecols=["segment_id", "appeared"]).set_index("segment_id")["appeared"]
        app = d["segment_id"].map(st).to_numpy(float)
        Y = np.array(years)
        gap = d[[f"S{y}" for y in years]].to_numpy(float)
        comp = d[[f"S{y}_comp" for y in years]].to_numpy(float)
        before = np.isfinite(app)[:, None] & (Y[None, :] < app[:, None])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            g = np.nanmedian(np.where(before, np.nan, gap), 1)
            c = np.nanmedian(np.where(before, np.nan, comp), 1)
        x = pd.DataFrame({"segment_id": d["segment_id"], "g": g, "c": c, "L": d["piece_m"].to_numpy(float)}).dropna()
        x = x.merge(sh, on="segment_id", how="left")
        w = (x["L"] / x["n_census"]).to_numpy(float)
        out = {}
        for name, m in [
            ("Texas", np.ones(len(x), bool)),
            ("lone", (x["n_lines"] < 2).to_numpy()),
            ("shared", (x["n_lines"] >= 2).to_numpy()),
        ]:
            gg, cc = wmed(x["g"].to_numpy(float)[m], w[m]), wmed(x["c"].to_numpy(float)[m], w[m])
            out[name] = (int(m.sum()), gg, cc, -gg / cc * 100)
        print(strips_name, "segments", len(x))
        for k, v in out.items():
            print(f"  {k}: n {v[0]:,} gap {v[1]:.10f} comp {v[2]:.10f} pct {v[3]:.6f}")

if which in ("both", "h4"):
    t = pd.read_csv(P / "h4" / "h4_spill_table.csv")
    t = t[t["in_H4a"].astype(str) == "True"].dropna(subset=["NDVI_E1"])
    X = np.column_stack(
        [np.ones(len(t)), t["log10_barrels"], t["crude"], t["excavation"], t["hand_m"], t["slope_deg"], t["landsat"]]
    ).astype(float)
    y = t["NDVI_E1"].to_numpy(float)
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ b
    XtXi = np.linalg.inv(X.T @ X)
    h = np.einsum("ij,jk,ik->i", X, XtXi, X)
    hc3 = XtXi @ (X.T * (e / (1 - h)) ** 2) @ X @ XtXi
    print(f"H4a n {len(t)} slope {b[1]:.10f} HC3 se {np.sqrt(hc3[1, 1]):.10f} df {len(t) - X.shape[1]}")
