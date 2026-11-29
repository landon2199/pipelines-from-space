"""H5 stage 1, part 2 (D48): predictors M0, M1, M2, the segment-by-year panel 2010-2022, the ridge penalty tuned by
cross-validation grouped by T-4 permit, two backtests inside the pre-2023 data, the refit on 2010-2022, and the scores
for the 2023-2026 window (written to h5_scores_*.parquet). Only pre-2023 spills exist in this step.

REBUILT 2026-11-07 (audit fix 3.1) from the code recorded in outputs/results/h5/run_log_H5.txt, "Block 5" (run-log
lines 316-572), copied here verbatim except for: the hard-coded C:/mydrive path (now common.config), the output folder
(now an argument), the block wrapped in a function, and the printed output also written to
<out>/run_log_H5_models.txt with a provenance block (common/provenance.py). Seed 392, scikit-learn lbfgs ridge
logistic regression, StratifiedGroupKFold(5, shuffle, random_state=392), NJOBS = 10 parallel workers.
The rules are in outputs/results/h5/FREEZE_H5.md (Oct 25, 2026; not changed here), sections 3 to 6.

Reads, from the folder you name: h5_population.parquet, h5_segments_geom.parquet, h5_spills_pre2023.csv,
h5_phmsa_row_pre2023.csv (made by h5_stage1_population.py); and results/every_pipeline_record/segment_spring.parquet.
Writes there: h5_backtest.csv, h5_tuning.csv, h5_coefficients.csv, h5_scores_{M0,M1,M2,distance_only,M2_allPHMSA}.parquet,
run_log_H5_models.txt, provenance_H5_models.json. Next: h5_stage2_test.py.

Usage: python analysis/h5_stage1_models.py --out <output folder>
The output folder must not be the original results/h5 folder (the frozen files are never overwritten).
Reproducibility note: the score files match the frozen SHA-256 values only if numpy, scikit-learn, scipy and pandas are
the versions in requirements-lock.txt (the fitted coefficients depend on the solver's floating-point arithmetic).
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config as cfg  # noqa: E402
from common.provenance import logged_run  # noqa: E402


def main(OUT):
    # Block 5: H5 stage 1 in one run, written in full before any of it ran: predictors, segment-by-year panel 2010-2022,
    # ridge penalty tuned by cross-validation grouped by T-4 permit, two backtests inside pre-2023 data, the refit on
    # 2010-2022, and the 2023-2026 window scores. Only pre-2023 spills exist in this run (files from block 3, which read
    # every spill with a date filter in the read itself); the asserts below check it again.
    # (Code passed to python through a scratchpad file because the shell truncates long inline commands; this log is its record.)
    import time
    import warnings
    import hashlib

    warnings.filterwarnings("ignore")
    import numpy as np
    import pandas as pd
    import geopandas as gpd
    import shapely
    from scipy.spatial import cKDTree
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.metrics import roc_auc_score
    from joblib import Parallel, delayed

    t0 = time.time()
    R = cfg.R
    SEED = 392
    CUTY = 2023
    SAT_LAST = 2022  # the satellite record stops at spring 2022
    TRAIN_YEARS = list(range(2010, 2023))
    GRID = [float(c) for c in 10.0 ** np.arange(-4, 1.01, 0.5)]  # ridge C = 1 / penalty strength
    BACKTESTS = [
        ("A", 2016, 2017, 2022),
        ("B", 2018, 2019, 2022),
    ]  # (name, last training year, first and last window year)
    RADII = [1000, 5000, 25000]
    NJOBS = 10

    # ---------------- population: natural hazardous-liquid census segments ----------------
    pop0 = pd.read_parquet(OUT / "h5_population.parquet")
    pop = pop0[pop0["natural"]].reset_index(drop=True)
    N = len(pop)
    idx = pd.Series(np.arange(N), index=pop["segment_id"])
    print(
        f"population: {len(pop0):,} HL census segments; natural (eligible): {N:,}; T-4 systems {pop['T4PERMIT'].nunique()}"
    )
    groups = pd.factorize(pop["T4PERMIT"])[0]
    mid = pop[["x", "y"]].to_numpy(float)
    tree_mid = cKDTree(mid)
    geom = (
        gpd.read_parquet(OUT / "h5_segments_geom.parquet")
        .set_index("segment_id")
        .loc[pop["segment_id"]]
        .geometry.values
    )
    stree = shapely.STRtree(geom)

    # ---------------- spills (pre-2023 only) ----------------
    sp = pd.read_csv(
        OUT / "h5_spills_pre2023.csv",
        dtype={"segment_id": str, "T4PERMIT_seg": str, "T4PERMIT_line": str, "report_number": str},
    )
    ph = pd.read_csv(OUT / "h5_phmsa_row_pre2023.csv", dtype={"segment_id": str, "REPORT_NUMBER": str})
    assert (pd.to_datetime(sp["date"]) < "2023-01-01").all() and (pd.to_datetime(ph["date"]) < "2023-01-01").all()
    assert sp["year"].max() <= 2022 and ph["year"].max() <= 2022
    # D30 events for spill history: the two reports with no spills_population row are second reports of one event (D50 merge)
    d30 = sp[sp["spill_circle_natural"].notna()].copy()
    print(f"D30 reports before 2023: {len(sp)}; events after the D50 merge (S114 -> S113, S122 -> S121): {len(d30)}")

    def dedupe(df):  # PHMSA reports of one event: within 50 m and 30 days of an earlier kept report
        df = df.assign(_d=pd.to_datetime(df["date"])).sort_values("_d").reset_index(drop=True)
        X, D, keep = df[["x", "y"]].to_numpy(), df["_d"].to_numpy(), np.ones(len(df), bool)
        for i in range(len(df)):
            for j in range(i):
                if keep[j] and np.hypot(*(X[i] - X[j])) < 50 and abs((D[i] - D[j]) / np.timedelta64(1, "D")) <= 30:
                    keep[i] = False
                    break
        return df[keep].drop(columns="_d").reset_index(drop=True)

    phe = dedupe(ph)
    print(f"PHMSA right-of-way reports before 2023: {len(ph)}; events: {len(phe)}")

    # labels by (segment, year)
    def label_matrix(rows):
        Y = {t: np.zeros(N, bool) for t in range(2010, 2023)}
        for _, r in rows.iterrows():
            if r["segment_id"] in idx.index:
                Y[int(r["year"])][idx[r["segment_id"]]] = True
        return Y

    Y_pri = label_matrix(sp[sp["primary_label"]])
    X_pri = label_matrix(
        sp[(sp["placement"] == "on an HL census segment") & sp["seg_natural"] & ~sp["primary_label"]]
    )  # rows left out
    Y_ph = label_matrix(ph[ph["label"]])
    Y_big = label_matrix(sp[sp["primary_label"] & (sp["barrels"] >= 50)])
    print("primary labels (segment-years) by year:", {t: int(v.sum()) for t, v in Y_pri.items()})
    print(
        "rows left out of the primary panel (a D30 spill on the segment that year whose site is not natural):",
        int(sum(v.sum() for v in X_pri.values())),
    )
    print("all-PHMSA labels (segment-years) by year:", {t: int(v.sum()) for t, v in Y_ph.items()})

    # ---------------- predictors ----------------
    # M0: spill history before year t
    def near_counts(ev, t):
        e = ev[ev["year"] < t]
        out = []
        for r in RADII:
            c = np.zeros(N)
            if len(e):
                for lst in tree_mid.query_ball_point(e[["x", "y"]].to_numpy(float), r):
                    c[lst] += 1
            out.append(np.log1p(c))
        return out

    def system_count(t):
        e = d30[(d30["year"] < t) & d30["T4PERMIT_line"].notna()]
        vc = e["T4PERMIT_line"].value_counts()
        return np.log1p(pop["T4PERMIT"].map(vc).fillna(0).to_numpy(float))

    def dist_nearest_km(t):
        e = d30[d30["year"] < t]
        if not len(e):
            return np.full(N, 1e4)
        return cKDTree(e[["x", "y"]].to_numpy(float)).query(mid)[0] / 1000.0

    M0_NAMES = (
        [f"d30_within_{r // 1000}km" for r in RADII]
        + ["d30_same_system"]
        + [f"phmsa_within_{r // 1000}km" for r in RADII]
    )

    def m0(t):
        return np.column_stack(near_counts(d30, t) + [system_count(t)] + near_counts(phe, t))

    # M1: pipe attributes and land cover (static; the 2026 map's status is NOT used: it can change after a spill)
    def num(c, log=False, lo=None):
        v = pop[c].to_numpy(float)
        if lo is not None:
            v = np.clip(v, lo, None)
        if log:
            v = np.log10(v)
        return v

    st_cols, st_names = [], []
    for nm, v in [
        ("log_diameter_in", num("diameter_in", True, 0.5)),
        ("log_piece_m", num("piece_m", True, 1)),
        ("log_line_km", num("line_km", True, 0.01)),
        ("log_system_km", num("system_km", True, 0.01)),
        ("log_operator_km", num("operator_km", True, 0.01)),
        ("log_lines_within_50m", num("n_lines", True, 1)),
        ("twin_drawing", pop["twin"].astype(float).to_numpy()),
        ("share_forest", num("share_forest")),
        ("share_shrub", num("share_shrub")),
        ("share_grass", num("share_grass")),
        ("share_pasture_crops", num("share_pasture") + num("share_crops")),
        ("share_wetland", num("share_wetland")),
        ("share_developed", num("share_developed")),
        ("crop_share_band", num("crop_share")),
    ]:
        miss = ~np.isfinite(v)
        st_cols.append(np.where(miss, np.nanmedian(v), v))
        st_names.append(nm)
        if miss.any():
            st_cols.append(miss.astype(float))
            st_names.append(nm + "_missing")
    for c in ["commodity_group", "service", "interstate_type", "location_accuracy", "SYSTYPE", "ecoregion"]:
        s = pop[c].fillna("(blank)").astype(str)
        vc = s.value_counts()
        s = s.where(s.map(vc) >= 30, "(fewer than 30 segments)")
        ref = s.value_counts().idxmax()
        for lv in sorted(s.unique()):
            if lv != ref:
                st_cols.append((s == lv).to_numpy(float))
                st_names.append(f"{c}={lv} (vs {ref})")
    STATIC = np.column_stack(st_cols)
    print(f"M1 static columns: {len(st_names)}")

    # M2: satellite record through spring t-1 (never after 2022). Each spring's gap and comparison NDVI are turned into
    # percentiles among the eligible segments that spring, so Landsat (2008-2017) and Sentinel-2 (2018-2022) need no
    # cross-sensor line (the project's line is fitted on 2026 images).
    d = (
        pd.read_parquet(R / "every_pipeline_record/segment_spring.parquet")
        .set_index("segment_id")
        .reindex(pop["segment_id"])
    )
    SPRINGS = list(range(2008, SAT_LAST + 1))

    def col(y, comp=False):
        s = ("L" if y <= 2017 else "S") + str(y) + ("_comp" if comp else "")
        return d[s].to_numpy(float)

    def pct(v):
        out = np.full(N, np.nan)
        ok = np.isfinite(v)
        out[ok] = (pd.Series(v[ok]).rank(method="average").to_numpy() - 0.5) / ok.sum()
        return out

    GP = {y: pct(col(y)) for y in SPRINGS}
    CP = {y: pct(col(y, True)) for y in SPRINGS}
    print(
        "satellite springs used:",
        SPRINGS[0],
        "to",
        SPRINGS[-1],
        "; share of eligible segments with a gap each spring:",
        {y: round(float(np.isfinite(GP[y]).mean()), 3) for y in SPRINGS},
    )
    M2_NAMES = [
        "gap_pct_last",
        "gap_pct_mean3",
        "gap_pct_min3",
        "gap_pct_change",
        "comp_pct_mean3",
        "comp_pct_change",
        "sat_recent_missing",
        "sat_baseline_missing",
    ]

    def m2(t):
        last = min(t - 1, SAT_LAST)
        rec = [y for y in range(last - 2, last + 1) if y in GP]
        base = [y for y in SPRINGS if y < last - 2]
        assert max(rec) <= SAT_LAST and max(rec) <= t - 1
        with np.errstate(all="ignore"):
            g3 = np.column_stack([GP[y] for y in rec])
            c3 = np.column_stack([CP[y] for y in rec])
            gl = GP[last]
            gm = np.nanmean(g3, 1)
            gmin = np.nanmin(g3, 1)
            cm = np.nanmean(c3, 1)
            gb = np.nanmean(np.column_stack([GP[y] for y in base]), 1) if base else np.full(N, np.nan)
            cb = np.nanmean(np.column_stack([CP[y] for y in base]), 1) if base else np.full(N, np.nan)
        miss3 = ~np.isfinite(gm)
        missb = ~np.isfinite(gb)
        gch = np.where(miss3 | missb, 0.0, gm - gb)
        cch = np.where(~np.isfinite(cm) | ~np.isfinite(cb), 0.0, cm - cb)
        fill = lambda v: np.where(np.isfinite(v), v, 0.5)
        return np.column_stack(
            [fill(gl), fill(gm), fill(gmin), gch, fill(cm), cch, miss3.astype(float), missb.astype(float)]
        )

    def design(t):
        return np.hstack([m0(t), STATIC, m2(t)])

    NAMES = M0_NAMES + st_names + M2_NAMES
    k0, k1 = len(M0_NAMES), len(M0_NAMES) + len(st_names)
    COLS = {"M0": list(range(k0)), "M1": list(range(k1)), "M2": list(range(len(NAMES)))}
    print(f"predictors: M0 {k0}, M1 {k1}, M2 {len(NAMES)}")

    FEAT = {t: design(t) for t in sorted(set(TRAIN_YEARS + [b[2] for b in BACKTESTS] + [CUTY]))}
    print(f"designs built ({time.time() - t0:.0f} s)")

    def panel(years, Y, Xout=None):
        Xs, ys, gs = [], [], []
        for t in years:
            keep = np.ones(N, bool) if Xout is None else ~Xout[t]
            Xs.append(FEAT[t][keep])
            ys.append(Y[t][keep])
            gs.append(groups[keep])
        return np.vstack(Xs), np.concatenate(ys).astype(int), np.concatenate(gs)

    def tune_fit(X, y, g, cols, tag):
        mu, sd = X[:, cols].mean(0), X[:, cols].std(0)
        sd[sd == 0] = 1
        Z = np.ascontiguousarray((X[:, cols] - mu) / sd)
        folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(Z, y, g))

        def one(C, k):
            tr, te = folds[k]
            m = LogisticRegression(C=C, max_iter=5000).fit(Z[tr], y[tr])
            return C, k, m.decision_function(Z[te])

        res = Parallel(n_jobs=NJOBS)(delayed(one)(C, k) for C in GRID for k in range(5))
        rows = []
        for C in GRID:
            oof = np.full(len(y), np.nan)
            for C_, k, s in res:
                if C_ == C:
                    oof[folds[k][1]] = s
            rows.append({"model": tag, "C": C, "oof_auc": roc_auc_score(y, oof)})
        tab = pd.DataFrame(rows)
        best = tab.loc[tab["oof_auc"].round(6).idxmax(), "C"]  # ties: the first (smallest C, the strongest penalty)
        m = LogisticRegression(C=best, max_iter=5000).fit(Z, y)
        return {
            "C": best,
            "mu": mu,
            "sd": sd,
            "model": m,
            "cols": cols,
            "table": tab,
            "pos": int(y.sum()),
            "rows": len(y),
        }

    def score(fit, t):
        return fit["model"].decision_function((FEAT[t][:, fit["cols"]] - fit["mu"]) / fit["sd"])

    def window_auc(s, ev, Ywin, lo, hi):
        """Spill segments in the window against eligible segments more than 1 km from every listed release in the window."""
        pos = np.zeros(N, bool)
        for t in range(lo, hi + 1):
            pos |= Ywin[t]
        e = ev[(ev["year"] >= lo) & (ev["year"] <= hi)]
        near = np.zeros(N, bool)
        if len(e):
            pts = shapely.points(e["x"].to_numpy(float), e["y"].to_numpy(float))
            near[np.unique(stree.query(pts, predicate="dwithin", distance=1000)[1])] = True
        neg = ~near & ~pos
        lab = np.r_[np.ones(pos.sum()), np.zeros(neg.sum())]
        return roc_auc_score(lab, np.r_[s[pos], s[neg]]), int(pos.sum()), int(neg.sum())

    # ---------------- backtests (inside pre-2023 data) ----------------
    tune_rows, bt_rows = [], []
    for name, last_train, lo, hi in BACKTESTS:
        yrs = [t for t in TRAIN_YEARS if t <= last_train]
        Xp, yp, gp = panel(yrs, Y_pri, X_pri)
        Xh, yh, gh = panel(yrs, Y_ph)
        fits = {m: tune_fit(Xp, yp, gp, COLS[m], f"{m} backtest {name}") for m in ["M0", "M1", "M2"]}
        fits["M2_allPHMSA"] = tune_fit(Xh, yh, gh, COLS["M2"], f"M2_allPHMSA backtest {name}")
        for k, v in fits.items():
            tune_rows.append(v["table"].assign(chosen=lambda x: x["C"] == v["C"], positives=v["pos"], rows=v["rows"]))
        dist = -dist_nearest_km(lo)
        for m, s, ev, Yw in [
            ("M0", score(fits["M0"], lo), d30, Y_pri),
            ("M1", score(fits["M1"], lo), d30, Y_pri),
            ("M2", score(fits["M2"], lo), d30, Y_pri),
            ("distance-only", dist, d30, Y_pri),
            ("M2, 50+ bbl spills", score(fits["M2"], lo), d30, Y_big),
            ("M2_allPHMSA on all PHMSA right-of-way releases", score(fits["M2_allPHMSA"], lo), phe, Y_ph),
        ]:
            a, npos, nneg = window_auc(s, ev, Yw, lo, hi)
            bt_rows.append(
                {
                    "backtest": name,
                    "train": f"2010-{last_train}",
                    "window": f"{lo}-{hi}",
                    "model": m,
                    "auc": a,
                    "spill_segments": npos,
                    "eligible_segments": nneg,
                    "C": fits[m.split(",")[0].split(" on ")[0]]["C"] if m != "distance-only" else np.nan,
                }
            )
        print(f"backtest {name} done ({time.time() - t0:.0f} s)")
    bt = pd.DataFrame(bt_rows)
    bt.to_csv(OUT / "h5_backtest.csv", index=False)
    print("\nBACKTESTS\n" + bt.to_string(index=False))

    # ---------------- final fit on 2010-2022 and the 2023-2026 window scores ----------------
    Xp, yp, gp = panel(TRAIN_YEARS, Y_pri, X_pri)
    Xh, yh, gh = panel(TRAIN_YEARS, Y_ph)
    print(
        f"\nfinal primary panel: {len(yp):,} segment-years, {yp.sum()} spill segment-years, {len(np.unique(gp))} systems; "
        f"all-PHMSA panel: {len(yh):,} rows, {yh.sum()} release segment-years"
    )
    fits = {m: tune_fit(Xp, yp, gp, COLS[m], f"{m} final") for m in ["M0", "M1", "M2"]}
    fits["M2_allPHMSA"] = tune_fit(Xh, yh, gh, COLS["M2"], "M2_allPHMSA final")
    for k, v in fits.items():
        tune_rows.append(v["table"].assign(chosen=lambda x: x["C"] == v["C"], positives=v["pos"], rows=v["rows"]))
    tune = pd.concat(tune_rows, ignore_index=True)
    tune.to_csv(OUT / "h5_tuning.csv", index=False)
    print(
        "\nTUNING (pooled out-of-fold AUC, 5 folds grouped by T-4 permit)\n"
        + tune.pivot_table(index="C", columns="model", values="oof_auc").round(4).to_string()
    )
    print("chosen C:", {k: v["C"] for k, v in fits.items()})
    coef = pd.concat(
        [
            pd.DataFrame(
                {
                    "model": k,
                    "predictor": [NAMES[c] for c in v["cols"]],
                    "coef_per_sd": v["model"].coef_[0],
                    "train_mean": v["mu"],
                    "train_sd": v["sd"],
                }
            )
            for k, v in fits.items()
        ],
        ignore_index=True,
    )
    coef.to_csv(OUT / "h5_coefficients.csv", index=False)

    base = pop[["segment_id", "T4PERMIT", "commodity_group", "service", "status", "ecoregion"]].copy()
    files = {}
    for m, s in [
        ("M0", score(fits["M0"], CUTY)),
        ("M1", score(fits["M1"], CUTY)),
        ("M2", score(fits["M2"], CUTY)),
        ("distance_only", -dist_nearest_km(CUTY)),
        ("M2_allPHMSA", score(fits["M2_allPHMSA"], CUTY)),
    ]:
        fn = OUT / f"h5_scores_{m}.parquet"
        base.assign(score=s.astype(float)).to_parquet(fn, index=False)
        files[fn.name] = hashlib.sha256(fn.read_bytes()).hexdigest()
    for fn in ["h5_backtest.csv", "h5_tuning.csv", "h5_coefficients.csv"]:
        files[fn] = hashlib.sha256((OUT / fn).read_bytes()).hexdigest()
    print("\nSCORE AND TABLE FILES (SHA-256)")
    [print(f"  {k}  {v}") for k, v in files.items()]
    print(
        "score correlations (Spearman):\n"
        + pd.DataFrame(
            {
                m: pd.read_parquet(OUT / f"h5_scores_{m}.parquet")["score"]
                for m in ["M0", "M1", "M2", "distance_only", "M2_allPHMSA"]
            }
        )
        .corr("spearman")
        .round(3)
        .to_string()
    )
    print(f"block 5 done ({time.time() - t0:.0f} s)")


SEG_SPRING = cfg.R / "every_pipeline_record" / "segment_spring.parquet"


def cli(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True, type=Path, help="folder with the part-1 files; outputs go here too")
    out = ap.parse_args(argv).out.resolve()
    if out == (cfg.R / "h5").resolve():
        sys.exit("Refusing to write into the original results/h5 folder: give another --out folder.")
    inputs = {"segment_spring.parquet": SEG_SPRING}
    inputs.update(
        {
            fn: out / fn
            for fn in (
                "h5_population.parquet",
                "h5_segments_geom.parquet",
                "h5_spills_pre2023.csv",
                "h5_phmsa_row_pre2023.csv",
            )
        }
    )
    with logged_run(
        out, "run_log_H5_models.txt", inputs=inputs, script=__file__, json_name="provenance_H5_models.json"
    ):
        main(out)


if __name__ == "__main__":
    cli()
