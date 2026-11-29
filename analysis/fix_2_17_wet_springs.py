"""Fix 2.17 (Nov 7 fix plan): the D50 headline without the wet springs 2019 and 2020.

Same method as ecoregion_bootstrap.corridor() for the "per km of corridor ground" estimand, rebuilt from the saved
tables the way audit/repro/repro_check.py and repro_interval.py did (they matched headline_D50/headline.csv exactly):
  - segment_spring.parquet, Sentinel-2 gap and comparison columns only; D37 rule 1 (springs before the strip appeared,
    strips.csv, are left out); each segment's median over its springs; segments without both are dropped;
  - weight piece_m / n_census (headline_D50/sharing.csv); lone = n_lines < 2, shared = n_lines >= 2;
  - weighted median of the gap and of the comparison NDVI; % less = -gap / comparison x 100;
  - intervals: 2,000 draws of whole T-4 permits, then 2,000 draws of 25 km spatial blocks, seed 392, after the
    correlogram's one rng.choice call (the repo's random-draw order). The block size is held at 25 km (the D50 rule's
    choice); the correlogram is not refit.
Runs the full set of springs first, as the check that the rebuild matches headline.csv, then the springs left out.
Writes outputs/results/fixes_2026-11-07/2.17_wet_springs/results.csv (no other file is touched).
Usage: python fix_2_17_wet_springs.py [--draws 2000]
"""

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pyogrio

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the repository
from common.config import P  # noqa: E402  the project folder

E = P / "outputs" / "results" / "every_pipeline_record"
S = P / "outputs" / "zones" / "statewide"
OUT = P / "outputs" / "results" / "fixes_2026-11-07" / "2.17_wet_springs"
YEARS = list(range(2018, 2027))
BLOCK_KM = 25
RUNS = {
    "all nine springs (check)": [],
    "without 2019 and 2020": [2019, 2020],
    "without 2019": [2019],
    "without 2020": [2020],
}
WITH_INTERVALS = {"all nine springs (check)", "without 2019 and 2020"}


def base():
    d = pd.read_parquet(
        E / "segment_spring.parquet",
        columns=["segment_id", "piece_m"] + [f"S{y}" for y in YEARS] + [f"S{y}_comp" for y in YEARS],
    )
    st = pd.read_csv(E / "strips.csv", usecols=["segment_id", "appeared"]).set_index("segment_id")["appeared"]
    app = d["segment_id"].map(st).to_numpy(float)
    permits = pd.concat(
        [
            pyogrio.read_dataframe(
                f, layer="segments", read_geometry=False, columns=["segment_id", "T4PERMIT"], where="has_comparison = 1"
            )
            for f in sorted(S.glob("[0-9][0-9]_*.gpkg"))
        ]
    )
    sh = pd.read_csv(E / "headline_D50" / "sharing.csv", usecols=["segment_id", "x", "y", "n_lines", "n_census"])
    return d, app, permits, sh


def medians(idx_groups, w):
    out = {}
    for g, (o, sv) in idx_groups.items():
        c = np.cumsum(w[o])
        out[g] = sv[min(np.searchsorted(c, c[-1] / 2), len(sv) - 1)]
    return out


def run(d0, app, permits, sh, drop, draws):
    years = [y for y in YEARS if y not in drop]
    Y = np.array(years)
    before = np.isfinite(app)[:, None] & (Y[None, :] < app[:, None])
    d = d0[["segment_id", "piece_m"]].copy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        d["gap"] = np.nanmedian(np.where(before, np.nan, d0[[f"S{y}" for y in years]].to_numpy(float)), 1)
        d["comp"] = np.nanmedian(np.where(before, np.nan, d0[[f"S{y}_comp" for y in years]].to_numpy(float)), 1)
    d = d.merge(permits, on="segment_id", how="left").dropna(subset=["gap", "comp"])
    d = d.merge(sh, on="segment_id", how="left")
    w = d["piece_m"].to_numpy(float) / d["n_census"].to_numpy(float)
    shared = d["n_lines"].to_numpy() >= 2
    groups = {
        "Texas": np.arange(len(d)),
        "Texas, lone pipes": np.flatnonzero(~shared),
        "Texas, shared corridors": np.flatnonzero(shared),
    }
    gv, cv = d["gap"].to_numpy(float), d["comp"].to_numpy(float)

    def sort(v):
        return {k: (i[np.argsort(v[i], kind="stable")], np.sort(v[i], kind="stable")) for k, i in groups.items()}

    gs, cs = sort(gv), sort(cv)
    g0, c0 = medians(gs, w), medians(cs, w)
    rows = {
        k: {
            "segments": len(groups[k]),
            "ground_km": w[groups[k]].sum() / 1000,
            "gap": g0[k],
            "comparison_ndvi": c0[k],
            "pct_less": -g0[k] / c0[k] * 100,
        }
        for k in groups
    }
    if draws:
        permit = pd.factorize(
            d["T4PERMIT"].fillna("(none)").where(d["T4PERMIT"].astype(str).str.strip() != "", "(none)")
        )[0]
        xy = d[["x", "y"]].to_numpy(float)
        blocks = pd.factorize(
            pd.Series(np.floor(xy[:, 0] / (BLOCK_KM * 1000)).astype(int)).astype(str)
            + "_"
            + pd.Series(np.floor(xy[:, 1] / (BLOCK_KM * 1000)).astype(int)).astype(str)
        )[0]
        rng = np.random.default_rng(392)
        rng.choice(len(d), min(20_000, len(d)), replace=False)  # the correlogram's draw
        for label, codes in (("permit", permit), ("block", blocks)):
            n = codes.max() + 1
            pct = {k: np.empty(draws) for k in groups}
            for b in range(draws):
                ww = w * np.bincount(rng.integers(0, n, n), minlength=n)[codes]
                g, c = medians(gs, ww), medians(cs, ww)
                for k in groups:
                    pct[k][b] = -g[k] / c[k] * 100
            for k in groups:
                rows[k][f"{label}_lo95"], rows[k][f"{label}_hi95"] = np.percentile(pct[k], [2.5, 97.5])
                rows[k][f"{label}_clusters"] = int(n)
        for k in groups:
            wide = (
                "permit"
                if rows[k]["permit_hi95"] - rows[k]["permit_lo95"] >= rows[k]["block_hi95"] - rows[k]["block_lo95"]
                else "block"
            )
            rows[k]["headline_lo95"], rows[k]["headline_hi95"] = rows[k][f"{wide}_lo95"], rows[k][f"{wide}_hi95"]
            rows[k]["headline_interval_from"] = wide
    return rows


def main(a):
    OUT.mkdir(parents=True, exist_ok=True)
    d0, app, permits, sh = base()
    out = []
    for name, drop in RUNS.items():
        rows = run(d0, app, permits, sh, drop, a.draws if name in WITH_INTERVALS else 0)
        for k, r in rows.items():
            out.append({"run": name, "springs_left_out": " ".join(map(str, drop)) or "none", "group": k, **r})
        print(name, {k: round(r["pct_less"], 6) for k, r in rows.items()}, flush=True)
    t = pd.DataFrame(out)
    t.to_csv(OUT / "results.csv", index=False)
    pd.set_option("display.width", 250)
    print(t.to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--draws", type=int, default=2000)
    main(ap.parse_args())
