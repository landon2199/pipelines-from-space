"""What goes with the corridor gap? Models on the EXPLORE half only (exploratory, Oct 25, 2026): honest screening, step 2.

REBUILT Nov 27, 2026 from the code in outputs/results/exploration_2026-10-25/run_log_I.txt (Block 2 for (a) and (c), Block 2b
for (b), (d) and the partial-dependence redo); exploratory, does not decide H1-H5. The logic and the seeds are the logged ones;
nothing was improved. Which block each saved file comes from is listed below.

What it asks
  On the EXPLORE half only (the CONFIRM rows are dropped when the data are loaded, before any outcome is used), which of 57
  segment features go with a segment's % less green (pct_less: -100 x median 2018-2026 Sentinel-2 gap, rule 1 applied, over one
  statewide baseline), winsorized at the EXPLORE ground-weighted 0.5% / 99.5% points, weight = ground km? Descriptive: nothing
  here is a test, and not a feature is the segment's own comparison NDVI, its gap, x/y or any id.
  (a) WLS with T-4 permit fixed effects (block-clustered standard errors); held-out-block within-permit R2.
  (c) gradient boosting (HistGradientBoostingRegressor, 5-fold GroupKFold by 25 km block), held-out permutation importance,
      the same without new_strip (c1) and without new_strip and the Landsat-era greenness (c2), Friedman H2 interactions of the
      top 8, partial dependence of the top 6.
  (b) elastic net on the permit-demeaned design with the pairwise interactions of the GBM top 15 features.
  (d) GBM classifier: does the segment hold a rule-1 new strip (AUC, Brier skill, permutation importance).

Inputs: --features (C_features.parquet), --split (I_split.csv of i_split.py; default: --out's I_split.csv), and, through
i_setup.py, the segment GeoPackages, the SVI table, strips.csv, 3_segment_class.parquet and segment_spring.parquet (plain file
reads; every_pipeline_record.load() is never called).

Outputs, in the folder named by --out, with the block of the log that wrote the saved copy:
  I_wls_coefficients.csv (block 2), I_gbm_importance.csv (2), I_interactions.csv (2), I_importance.png (2),
  I_partial_dependence.csv and .png (2b, the redo with the binary features on {0, 1}), I_enet_coefficients.csv (2b),
  I_strip_importance.csv (2b), I_cv_scores.csv (2b), run_log_I_screen_rebuild.txt, provenance_I_screen.json.
Two details of the saved I_cv_scores.csv: block 2b pasted the finished block-2 numbers into it (rows (a), (c), (c) within-permit,
(c1), (c2): rounded to four decimals, and no folds for (c1) and (c2)); here they are recomputed, so they differ in the fifth
decimal, and the fold lists are plain numbers instead of np.float64(...) text. The permutation draws of (d) start from a fresh
default_rng(392), as in block 2b, not from the stream block 2 had used.

Usage: python analysis/exploration/i_screen.py [--out FOLDER] [--features PARQUET] [--split CSV] [--jobs N]
The default folder is results/exploration_2026-10-25, the saved result; the script refuses to write there while the saved
run_log_I.txt is in it: name another folder with --out, or pass --overwrite-saved on purpose.
--jobs is the n_jobs of the elastic-net cross-validation (default -1, as logged); it only changes speed and memory (each worker
copies a training fold of about 0.6 GB), not the result.
Seeds: 392 everywhere (GBMs, permutations, samples, elastic net).
Run time: about 8 minutes in the log (all cores); peak memory a few GB.
"""

import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import config as cfg  # noqa: E402
from common.provenance import logged_run  # noqa: E402
from i_setup import EPR_OUT, ORIGINAL, demean, load_explore, wr2  # noqa: E402

SEED = 392


def gbr():
    from sklearn.ensemble import HistGradientBoostingRegressor

    return HistGradientBoostingRegressor(
        max_iter=400,
        learning_rate=0.05,
        max_leaf_nodes=31,
        min_samples_leaf=200,
        l2_regularization=1.0,
        categorical_features="from_dtype",
        early_stopping=False,
        random_state=SEED,
    )


def wls(X, yv, ww):
    sw = np.sqrt(ww)
    beta, *_ = np.linalg.lstsq(X * sw[:, None], yv * sw, rcond=None)
    return beta


def step_a_wls(s, out):
    """(a) WLS, main effects, T-4 permit fixed effects."""
    w, y, perm, blk, XL, names_ = s.w, s.y, s.perm, s.blk, s.XL, s.names_
    r2a = []
    for k, (tr, te) in enumerate(s.folds):
        Xtr, ytr = demean(XL[tr], perm[tr], w[tr]), demean(y[tr], perm[tr], w[tr])
        keep = np.abs(Xtr).sum(0) > 0
        b = wls(Xtr[:, keep], ytr, w[tr])
        Xte, yte = demean(XL[te][:, keep], perm[te], w[te]), demean(y[te], perm[te], w[te])
        r2a.append(wr2(yte, Xte @ b, w[te]))
    print(
        f"\n(a) WLS within-permit: held-out-block within-permit R2 by fold {np.round(r2a, 4)}; mean {np.mean(r2a):.4f}"
    )
    Xd, yd = demean(XL, perm, w), demean(y, perm, w)
    keep = np.abs(Xd).sum(0) > 1e-9
    Xk = Xd[:, keep]
    nk = [n for n, kk in zip(names_, keep) if kk]
    b = wls(Xk, yd, w)
    e = yd - Xk @ b
    XtWX_inv = np.linalg.pinv((Xk * w[:, None]).T @ Xk)
    _, binv = np.unique(blk, return_inverse=True)
    U = np.zeros((binv.max() + 1, Xk.shape[1]))
    np.add.at(U, binv, Xk * (w * e)[:, None])
    se = np.sqrt(np.diag(XtWX_inv @ (U.T @ U) @ XtWX_inv))
    wt = pd.DataFrame({"term": nk, "coef_points": b, "se_block_cluster": se, "t": b / se}).sort_values(
        "t", key=np.abs, ascending=False
    )
    wt.to_csv(out / "I_wls_coefficients.csv", index=False)
    print("(a) top 20 terms by |t| (block-clustered SE; numeric terms are per 1 weighted SD):")
    print(wt.head(20).to_string(index=False, float_format=lambda v: f"{v:+.3f}"))
    return r2a


def step_c_gbm(s, out, t0):
    """(c) gradient boosting with grouped-by-block CV; permutation importance; H2 interactions; partial dependence."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    f, w, y, y_raw, perm, folds = s.f, s.w, s.y, s.y_raw, s.perm, s.folds
    CAT, FEATS = s.CAT, s.FEATS
    XG = f[FEATS].copy()
    for c in CAT:
        XG[c] = XG[c].astype("category")
    r2c, r2c_w, r2c_raw, imp = [], [], [], []
    rng = np.random.default_rng(SEED)
    for k, (tr, te) in enumerate(folds):
        m = gbr().fit(XG.iloc[tr], y[tr], sample_weight=w[tr])
        pr = m.predict(XG.iloc[te])
        base_r2 = wr2(y[te], pr, w[te])
        r2c.append(base_r2)
        r2c_raw.append(wr2(y_raw[te], pr, w[te]))
        r2c_w.append(wr2(demean(y[te], perm[te], w[te]), demean(pr, perm[te], w[te]), w[te]))
        Xte = XG.iloc[te].copy()
        for c in FEATS:
            sv = Xte[c].copy()
            Xte[c] = sv.to_numpy()[rng.permutation(len(sv))]
            if c in CAT:
                Xte[c] = Xte[c].astype(sv.dtype)
            imp.append({"fold": k, "feature": c, "r2_drop": base_r2 - wr2(y[te], m.predict(Xte), w[te])})
            Xte[c] = sv
        print(
            f"  fold {k}: R2 {base_r2:.4f} (raw y {r2c_raw[-1]:.4f}); within-permit R2 of predictions {r2c_w[-1]:.4f}  "
            f"({time.time() - t0:.0f} s)",
            flush=True,
        )
    print(
        f"(c) GBM held-out-block R2 mean {np.mean(r2c):.4f} (raw-outcome scoring {np.mean(r2c_raw):.4f}); "
        f"within-permit {np.mean(r2c_w):.4f}"
    )
    imp = (
        pd.DataFrame(imp).groupby("feature")["r2_drop"].agg(["mean", "min", "max"]).sort_values("mean", ascending=False)
    )
    imp.to_csv(out / "I_gbm_importance.csv")
    print("(c) permutation importance (held-out R2 drop, mean/min/max over 5 folds), top 25:")
    print(imp.head(25).to_string(float_format=lambda v: f"{v:.4f}"))
    r2c_ns = []
    F2 = [c for c in FEATS if c != "new_strip"]
    for k, (tr, te) in enumerate(folds):
        m = gbr().fit(XG.iloc[tr][F2], y[tr], sample_weight=w[tr])
        r2c_ns.append(wr2(y[te], m.predict(XG.iloc[te][F2]), w[te]))
    print(f"(c1) GBM without new_strip: held-out R2 mean {np.mean(r2c_ns):.4f}")
    r2c_ng = []
    F3 = [c for c in FEATS if c not in ("new_strip", "green_landsat")]
    for k, (tr, te) in enumerate(folds):
        m = gbr().fit(XG.iloc[tr][F3], y[tr], sample_weight=w[tr])
        r2c_ng.append(wr2(y[te], m.predict(XG.iloc[te][F3]), w[te]))
    print(
        f"(c2) GBM without new_strip and Landsat-era greenness: held-out R2 mean {np.mean(r2c_ng):.4f}  "
        f"({time.time() - t0:.0f} s)"
    )

    mf = gbr().fit(XG, y, sample_weight=w)
    top = list(imp.index[:8])
    top6 = top[:6]
    rs = np.random.default_rng(SEED)
    idx = rs.choice(len(XG), 600, replace=False, p=w / w.sum())
    Xs = XG.iloc[idx].reset_index(drop=True)

    def pd_at(feats):
        n = len(Xs)
        Z = pd.concat([Xs] * n, ignore_index=True)
        for c in feats:
            Z[c] = pd.Series(np.repeat(Xs[c].to_numpy(), n), dtype=Xs[c].dtype)
        o = mf.predict(Z).reshape(n, n).mean(axis=1)
        return o - o.mean()

    PD1 = {c: pd_at([c]) for c in top}
    hrows = []
    for i in range(len(top)):
        for j in range(i + 1, len(top)):
            a, bb = top[i], top[j]
            pjk = pd_at([a, bb])
            resid = pjk - PD1[a] - PD1[bb]
            hrows.append(
                {
                    "a": a,
                    "b": bb,
                    "H2": np.sum(resid**2) / np.sum(pjk**2),
                    "interaction_rms_points": np.sqrt(np.mean(resid**2)),
                    "joint_pd_rms_points": np.sqrt(np.mean(pjk**2)),
                }
            )
    H = pd.DataFrame(hrows).sort_values("interaction_rms_points", ascending=False)
    H.to_csv(out / "I_interactions.csv", index=False)
    print(
        f"\n(c) Friedman H2 for pairs of the top 8 (600-point weighted sample; RMS of the pure-interaction part, points):  "
        f"({time.time() - t0:.0f} s)"
    )
    print(H.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    # partial dependence, top 6, with the binary features on {0, 1} (the block 2b redo, the saved version)
    bg = XG.iloc[rs.choice(len(XG), 4000, replace=False, p=w / w.sum())].reset_index(drop=True)
    pdr = []
    fig, axs = plt.subplots(2, 3, figsize=(13, 7.5))
    for ax, c in zip(axs.ravel(), top6):
        if c in CAT:
            km = f.groupby(c)["ground_km"].sum()
            grid = list(km[km > 0.01 * km.sum()].sort_values(ascending=False).index)
        elif set(np.unique(f[c].dropna())) <= {0.0, 1.0}:
            grid = [0.0, 1.0]
        else:
            v = f[c].to_numpy(float)
            ok = np.isfinite(v)
            oo = np.argsort(v[ok])
            cc = np.cumsum(w[ok][oo]) / w[ok].sum()
            grid = list(np.unique(v[ok][oo][np.searchsorted(cc, np.linspace(0.05, 0.95, 19))]))
        vals = []
        for gv in grid:
            Z = bg.copy()
            Z[c] = pd.Series([gv] * len(Z), dtype=bg[c].dtype)
            vals.append(mf.predict(Z).mean())
        vals = np.array(vals)
        pdr += [{"feature": c, "value": str(gv), "pd_points": pv} for gv, pv in zip(grid, vals)]
        if c in CAT or len(grid) == 2:
            ax.barh(range(len(grid)), vals, color="#5b7aa6")
            ax.set_yticks(range(len(grid)))
            ax.set_yticklabels([str(g_)[:24] for g_ in grid], fontsize=8)
            ax.set_xlabel("% less green (model average)", fontsize=8)
        else:
            ax.plot(grid, vals, "-o", color="#5b7aa6", ms=3)
            ax.set_xlabel(c, fontsize=8)
            ax.set_ylabel("% less green", fontsize=8)
        ax.set_title(c, fontsize=10)
        ax.grid(alpha=0.3)
    fig.suptitle("Gradient boosting partial dependence, EXPLORE half only (numeric: weighted 5-95% range)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "I_partial_dependence.png", dpi=130)
    plt.close(fig)
    pd.DataFrame(pdr).to_csv(out / "I_partial_dependence.csv", index=False)
    print("(c) partial dependence, top 6 (points):")
    for c in top6:
        s_ = [r_ for r_ in pdr if r_["feature"] == c]
        print(
            f"  {c}: "
            + "; ".join(f"{r_['value'][:22]}={r_['pd_points']:.2f}" for r_ in (s_ if len(s_) < 12 else s_[::3]))
        )
    fig, ax = plt.subplots(figsize=(8, 7))
    t25 = imp.head(25)[::-1]
    ax.barh(
        t25.index,
        t25["mean"],
        xerr=[t25["mean"] - t25["min"], t25["max"] - t25["mean"]],
        color="#5b7aa6",
        ecolor="#999",
    )
    ax.set_xlabel("drop in held-out-block R2 when permuted")
    ax.set_title("GBM permutation importance, EXPLORE half", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "I_importance.png", dpi=130)
    plt.close(fig)
    return XG, imp, dict(r2c=r2c, r2c_w=r2c_w, r2c_ns=r2c_ns, r2c_ng=r2c_ng)


def step_b_enet(s, imp, out, jobs, t0):
    """(b) elastic net, within-permit demeaned, main effects + pairwise interactions of the GBM top 15."""
    from sklearn.linear_model import ElasticNet, ElasticNetCV

    w, y, perm, folds, XL, names_ = s.w, s.y, s.perm, s.folds, s.XL, s.names_
    top15 = list(imp.index[:15])
    print(f"\n(b) interaction base features (GBM top 15): {top15}")

    def base_cols(c):
        return [j for j, n in enumerate(names_) if n == c or n.startswith(c + "=") or n == f"{c} missing"]

    inter, inames = [], []
    for i in range(len(top15)):
        for j in range(i + 1, len(top15)):
            for ja in base_cols(top15[i]):
                for jb in base_cols(top15[j]):
                    v = XL[:, ja] * XL[:, jb]
                    nz = w[np.abs(v) > 0].sum() / w.sum()
                    if nz < 0.005 or np.allclose(v, v[0]):
                        continue
                    inter.append(v)
                    inames.append(f"{names_[ja]} x {names_[jb]}")
    XE = np.column_stack([XL] + inter)
    enames = names_ + inames
    del inter
    print(f"(b) design: {len(names_)} main + {len(inames)} interaction columns")
    XEd, yEd = demean(XE, perm, w), demean(y, perm, w)
    sd = np.sqrt(np.average(XEd**2, weights=w, axis=0))
    ok = sd > 1e-9
    XEd = XEd[:, ok] / sd[ok]
    enames = [n for n, kk in zip(enames, ok) if kk]
    encv = ElasticNetCV(
        l1_ratio=[0.2, 0.5, 0.8, 1.0],
        alphas=25,
        cv=folds,
        max_iter=3000,
        tol=1e-3,
        n_jobs=jobs,
        selection="random",
        random_state=SEED,
    )
    encv.fit(XEd, yEd, sample_weight=w)
    print(f"(b) chosen alpha {encv.alpha_:.5f}, l1_ratio {encv.l1_ratio_}  ({time.time() - t0:.0f} s)")
    r2b = []
    for k, (tr, te) in enumerate(folds):
        Xtr = demean(XE[tr][:, ok], perm[tr], w[tr]) / sd[ok]
        ytr = demean(y[tr], perm[tr], w[tr])
        en = ElasticNet(alpha=encv.alpha_, l1_ratio=encv.l1_ratio_, max_iter=3000, tol=1e-3).fit(
            Xtr, ytr, sample_weight=w[tr]
        )
        Xte = demean(XE[te][:, ok], perm[te], w[te]) / sd[ok]
        yte = demean(y[te], perm[te], w[te])
        r2b.append(wr2(yte, en.predict(Xte), w[te]))
    print(
        f"(b) held-out-block within-permit R2 by fold {np.round(r2b, 4)}; mean {np.mean(r2b):.4f} "
        "(alpha chosen on the same folds: slightly optimistic)"
    )
    ec = pd.DataFrame({"term": enames, "coef_points_per_sd": encv.coef_})
    ec = ec[ec["coef_points_per_sd"] != 0].sort_values("coef_points_per_sd", key=np.abs, ascending=False)
    ec.to_csv(out / "I_enet_coefficients.csv", index=False)
    print(
        f"(b) nonzero terms {len(ec)} of {len(enames)}; top 25 by |coef| (points per 1 SD of the within-permit column):"
    )
    print(ec.head(25).to_string(index=False, float_format=lambda v: f"{v:+.3f}"))
    print("(b) top 15 interaction terms:")
    print(ec[ec["term"].str.contains(" x ")].head(15).to_string(index=False, float_format=lambda v: f"{v:+.3f}"))
    del XE, XEd
    return r2b


def step_d_strip(s, XG, out, t0):
    """(d) GBM classifier: the segment holds a rule-1 new strip. Permutation draws from a fresh default_rng(392)."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score

    f, w, folds, CAT, FEATS = s.f, s.w, s.folds, s.CAT, s.FEATS
    F2 = [c for c in FEATS if c != "new_strip"]
    rng = np.random.default_rng(SEED)
    ys = f["new_strip"].to_numpy(int)
    auc, bss, impd = [], [], []
    for k, (tr, te) in enumerate(folds):
        m = HistGradientBoostingClassifier(
            max_iter=300,
            learning_rate=0.05,
            max_leaf_nodes=31,
            min_samples_leaf=200,
            l2_regularization=1.0,
            categorical_features="from_dtype",
            early_stopping=False,
            random_state=SEED,
        ).fit(XG.iloc[tr][F2], ys[tr], sample_weight=w[tr])
        p_ = m.predict_proba(XG.iloc[te][F2])[:, 1]
        a0 = roc_auc_score(ys[te], p_, sample_weight=w[te])
        auc.append(a0)
        pbar = np.average(ys[tr], weights=w[tr])
        bss.append(1 - np.average((ys[te] - p_) ** 2, weights=w[te]) / np.average((ys[te] - pbar) ** 2, weights=w[te]))
        Xte = XG.iloc[te][F2].copy()
        for c in F2:
            sv = Xte[c].copy()
            Xte[c] = sv.to_numpy()[rng.permutation(len(sv))]
            if c in CAT:
                Xte[c] = Xte[c].astype(sv.dtype)
            impd.append(
                {
                    "fold": k,
                    "feature": c,
                    "auc_drop": a0 - roc_auc_score(ys[te], m.predict_proba(Xte)[:, 1], sample_weight=w[te]),
                }
            )
            Xte[c] = sv
    print(
        f"\n(d) new-strip classifier: base rate {np.average(ys, weights=w):.3%} of EXPLORE km; held-out AUC "
        f"{np.round(auc, 3)} mean {np.mean(auc):.3f}; Brier skill (R2-like) mean {np.mean(bss):.4f}  "
        f"({time.time() - t0:.0f} s)"
    )
    impd = (
        pd.DataFrame(impd)
        .groupby("feature")["auc_drop"]
        .agg(["mean", "min", "max"])
        .sort_values("mean", ascending=False)
    )
    impd.to_csv(out / "I_strip_importance.csv")
    print("(d) permutation importance (AUC drop), top 15:")
    print(impd.head(15).to_string(float_format=lambda v: f"{v:.4f}"))
    return auc, bss


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=cfg.R / ORIGINAL, help=f"output folder (default results/{ORIGINAL})")
    ap.add_argument("--features", type=Path, default=None, help="C_features.parquet (default: the saved one)")
    ap.add_argument("--split", type=Path, default=None, help="I_split.csv (default: --out's)")
    ap.add_argument("--jobs", type=int, default=-1, help="n_jobs of the elastic-net cross-validation (default -1)")
    ap.add_argument(
        "--overwrite-saved", action="store_true", help="write into a folder that holds the saved run_log_I.txt"
    )
    a = ap.parse_args(argv)
    out = a.out
    if (out / "run_log_I.txt").exists() and not a.overwrite_saved:
        raise SystemExit(
            f"{out} holds the saved results (run_log_I.txt). Name another folder with --out, or pass --overwrite-saved."
        )
    feats = a.features or cfg.R / ORIGINAL / "C_features.parquet"
    split = a.split or out / "I_split.csv"
    out.mkdir(parents=True, exist_ok=True)
    warnings.filterwarnings("ignore")
    with logged_run(
        out,
        "run_log_I_screen_rebuild.txt",
        inputs={"C_features": feats, "I_split": split, "strips": EPR_OUT / "strips.csv"},
        script=__file__,
        json_name="provenance_I_screen.json",
    ):
        t0 = time.time()
        s = load_explore(feats, split)
        r2a = step_a_wls(s, out)
        XG, imp, c_scores = step_c_gbm(s, out, t0)
        r2b = step_b_enet(s, imp, out, a.jobs, t0)
        auc, bss = step_d_strip(s, XG, out, t0)
        r2c, r2c_w = c_scores["r2c"], c_scores["r2c_w"]
        pd.DataFrame(
            {
                "model": [
                    "(a) WLS within permit",
                    "(b) elastic net within permit",
                    "(c) GBM",
                    "(c) GBM within-permit scoring",
                    "(c1) GBM without new_strip",
                    "(c2) GBM without new_strip and greenness",
                    "(d) strip classifier AUC",
                    "(d) strip classifier Brier skill",
                ],
                "mean": [
                    np.mean(r2a),
                    np.mean(r2b),
                    np.mean(r2c),
                    np.mean(r2c_w),
                    np.mean(c_scores["r2c_ns"]),
                    np.mean(c_scores["r2c_ng"]),
                    np.mean(auc),
                    np.mean(bss),
                ],
                "folds": [
                    [float(v) for v in r2a],
                    [float(v) for v in r2b],
                    [float(v) for v in r2c],
                    [float(v) for v in r2c_w],
                    "",
                    "",
                    [float(v) for v in auc],
                    [float(v) for v in bss],
                ],
            }
        ).to_csv(out / "I_cv_scores.csv", index=False)
        print(f"DONE ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
