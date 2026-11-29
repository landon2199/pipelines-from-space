"""H5 stage 2 (D48): the test. Spills dated 2023-01-01 and later against the frozen M2 scores: AUC, permutation p,
bootstrap interval over T-4 systems, the five secondaries with Holm, and the smallest detectable AUC.
FREEZE_H5.md section 7: run once, in the draw order of its step 9, from one numpy default_rng(392).

REBUILT 2026-11-07 (audit fix 3.1) from the code recorded in outputs/results/h5/run_log_H5.txt, "Block 6" (run-log
lines 646-852), copied here verbatim except for: the hard-coded C:/mydrive paths (now common.config), the output folder
(now an argument), the block wrapped in a function, the frozen-file check (see below), and the printed output also
written to <out>/run_log_H5_stage2.txt with a provenance block (common/provenance.py).
The rules are in outputs/results/h5/FREEZE_H5.md (Oct 25, 2026; not changed here), section 7.

The frozen-file check. The original code stops if any of the five score files or FREEZE_H5.md differs from the SHA-256
recorded at the freeze. Here the score files are read from the folder you name (a rerun of h5_stage1_models.py) and
FREEZE_H5.md from the original results/h5 folder (read only), or, where that folder is absent, from the repository's
byte-identical copy audit/freeze/FREEZE_H5.md. By default the check still stops the run on a difference.
With --continue-on-hash-difference it prints DIFFERS and carries on, so a rerun whose scores differ in the last bits
can still be tested and compared.

Reads, from the folder you name: h5_scores_*.parquet, h5_population.parquet, h5_segments_geom.parquet. Also
zones/statewide/spills_2010_v2.gpkg (test spills), results/spills_landsat_2010_rings_v2/spills_population.csv,
<repository>/outputs/phmsa_texas_accidents.gpkg and every segment piece zones/statewide/<nn>_<ecoregion>.gpkg.
Writes there: h5_results.csv, h5_test_drops.csv, run_log_H5_stage2.txt, provenance_H5_stage2.json.

Usage: python analysis/h5_stage2_test.py --out <output folder> [--continue-on-hash-difference]
The output folder must not be the original results/h5 folder (the frozen files are never overwritten).
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config as cfg  # noqa: E402
from common.provenance import logged_run  # noqa: E402

PHMSA = cfg.CODE / "outputs" / "phmsa_texas_accidents.gpkg"
# read only; a fresh clone without the project's results/h5 folder uses the byte-identical copy in audit/freeze/
# (the SHA-256 check below proves the copy is the frozen file)
FREEZE = cfg.R / "h5" / "FREEZE_H5.md"
if not FREEZE.exists():
    FREEZE = cfg.CODE / "audit" / "freeze" / "FREEZE_H5.md"


def main(OUT, skip_hash_stop=False):
    # Block 6: H5 STAGE 2 (approved Oct 25): FREEZE_H5.md section 7, run once.
    # The 2023-2026 labels are read here for the first time. No rule, predictor, penalty or score is changed.
    # (Code passed to python through a scratchpad file because the shell truncates long inline commands; this log is its record.)
    import time
    import warnings
    import hashlib
    import sys

    warnings.filterwarnings("ignore")
    import numpy as np
    import pandas as pd
    import geopandas as gpd
    import pyogrio
    import shapely
    from scipy.stats import rankdata, norm

    t0 = time.time()
    R = cfg.R
    S = cfg.S
    DRAWS = 10_000

    # ---- step 1: hashes
    WANT = {
        "h5_scores_M0.parquet": "82268a4963115c8404139e038b5be5e172fefc383f5e885ea8a3683c82accf58",
        "h5_scores_M1.parquet": "55c78063b78b38de5a8aeaa4e6073a2a9090092f641080a5e0ee3af16a682085",
        "h5_scores_M2.parquet": "d74128dd68bd1de82bbc189c00322c042428f39e90c462125085afc41aa29c8e",
        "h5_scores_distance_only.parquet": "19a9728d87a4866eb4be6aee888b52b024b21cd75c63bfbd978e714cb5c1713b",
        "h5_scores_M2_allPHMSA.parquet": "9080294537d9a7d5d93ba5efff7bbaa5218e3ba645c7c91f4ebfde01461f3be4",
        "FREEZE_H5.md": "1102bd9f3a2064d863bcdcc31f90a1cf3fd1f49b33cd2890cc5dc0b3af367d11",
    }
    for fn, h in WANT.items():
        got = hashlib.sha256((FREEZE if fn == "FREEZE_H5.md" else OUT / fn).read_bytes()).hexdigest()
        print(f"{fn}: {'OK' if got == h else 'DIFFERS ' + got}")
        if got != h and not skip_hash_stop:
            sys.exit("STOP: a frozen file differs")

    sc = {
        m: pd.read_parquet(OUT / f"h5_scores_{m}.parquet") for m in ["M0", "M1", "M2", "distance_only", "M2_allPHMSA"]
    }
    base = sc["M2"].drop(columns="score")
    for m, v in sc.items():
        assert (v["segment_id"].to_numpy() == base["segment_id"].to_numpy()).all()
    N = len(base)
    idx = pd.Series(np.arange(N), index=base["segment_id"])
    S_ = {m: v["score"].to_numpy(float) for m, v in sc.items()}
    pop0 = pd.read_parquet(OUT / "h5_population.parquet").set_index("segment_id")
    geom = (
        gpd.read_parquet(OUT / "h5_segments_geom.parquet")
        .set_index("segment_id")
        .loc[base["segment_id"]]
        .geometry.values
    )
    stree = shapely.STRtree(geom)
    systems = pd.factorize(base["T4PERMIT"])[0]

    # every segment piece (to place spills exactly as in block 3)
    cols = ["segment_id", "line_uid", "commodity_group", "has_comparison"]
    allp = gpd.GeoDataFrame(
        pd.concat(
            [pyogrio.read_dataframe(p_, layer="segments", columns=cols) for p_ in sorted(S.glob("[0-9][0-9]_*.gpkg"))],
            ignore_index=True,
        )
    )
    allp = allp.set_crs(6579, allow_override=True) if allp.crs is None else allp
    by_line = {k: v for k, v in allp.groupby("line_uid")}
    print(f"pieces read: {len(allp):,} ({time.time() - t0:.0f} s)")

    # ---- step 2: test spills (D30, re-matched v2), date >= 2023-01-01
    V2 = S / "spills_2010_v2.gpkg"
    sm = pyogrio.read_dataframe(V2, layer="spills_matched", where="date >= '2023-01-01'")
    su = pyogrio.read_dataframe(V2, layer="spills_unmatched", where="date >= '2023-01-01'")
    tp = pd.concat([sm.assign(layer="matched"), su.to_crs(sm.crs).assign(layer="unmatched")], ignore_index=True)
    tp = gpd.GeoDataFrame(tp, geometry="geometry", crs=sm.crs).to_crs(allp.crs)
    popf = pd.read_csv(R / "spills_landsat_2010_rings_v2/spills_population.csv")
    tp = tp.merge(popf[["spill_id", "spill_circle_natural"]], on="spill_id", how="left")
    tp["x"], tp["y"] = tp.geometry.x, tp.geometry.y
    print(
        f"D30 test reports: {len(tp)} ({(tp['layer'] == 'matched').sum()} matched, {(tp['layer'] == 'unmatched').sum()} never matched); "
        f"dates {tp['date'].min()} to {tp['date'].max()}"
    )
    reason, segs = [], []
    dd_ = pd.to_datetime(tp["date"]).to_numpy()
    for i, r in tp.iterrows():
        # a report with no spills_population row that lies within 50 m and 30 days of another report is that event's second report (D50)
        if pd.isna(r["spill_circle_natural"]):
            dist = np.hypot(tp["x"] - r["x"], tp["y"] - r["y"]).to_numpy()
            days = np.abs((dd_ - dd_[i]) / np.timedelta64(1, "D"))
            other = (
                (dist < 50) & (days <= 30) & (np.arange(len(tp)) != i) & tp["spill_circle_natural"].notna().to_numpy()
            )
            if other.any():
                reason.append("second report of one event (D50 merge)")
                segs.append(None)
                continue
        L = r.get("rrc_line_corrected")
        if pd.isna(L) or L not in by_line:
            reason.append("no corrected line")
            segs.append(None)
            continue
        pc = by_line[L]
        j = int(np.argmin(pc.distance(r.geometry).to_numpy()))
        sid = pc.iloc[j]["segment_id"]
        segs.append(sid)
        if int(pc.iloc[j]["has_comparison"]) != 1:
            reason.append("piece at the spill not in the census")
        elif pc.iloc[j]["commodity_group"] == "Natural gas":
            reason.append("corrected line coded natural gas")
        elif sid not in idx.index:
            reason.append("segment not natural (or no land-cover row)")
        elif pd.isna(r["spill_circle_natural"]):
            reason.append("no site land-cover row")
        elif r["spill_circle_natural"] < 0.5:
            reason.append("spill site not natural (50 m circle under half natural)")
        else:
            reason.append("kept")
    tp["reason"], tp["segment_id"] = reason, segs
    drops = tp["reason"].value_counts().rename_axis("reason").reset_index(name="reports")
    drops.insert(0, "test", "primary (D30 re-matched)")
    print(drops.to_string(index=False))
    kept = tp[tp["reason"] == "kept"]

    def near_mask(xs, ys):
        m = np.zeros(N, bool)
        if len(xs):
            m[np.unique(stree.query(shapely.points(xs, ys), predicate="dwithin", distance=1000)[1])] = True
        return m

    pos_pri = np.zeros(N, bool)
    pos_pri[idx[kept["segment_id"]].to_numpy()] = True
    near_pri = near_mask(tp["x"].to_numpy(float), tp["y"].to_numpy(float))  # every D30 test report, kept or not
    neg_pri = ~near_pri & ~pos_pri
    pos_big = np.zeros(N, bool)
    pos_big[idx[kept.loc[kept["barrels"] >= 50, "segment_id"]].to_numpy()] = True
    print(
        f"primary: {len(kept)} kept spills on {pos_pri.sum()} segments; negatives {neg_pri.sum():,}; left out (within 1 km, not positive) {(near_pri & ~pos_pri).sum():,}"
    )
    print("positives by ecoregion:", base.loc[pos_pri, "ecoregion"].value_counts().to_dict())
    print("50+ bbl positives:", int(pos_big.sum()))

    # all PHMSA right-of-way releases, date >= 2023-01-01
    ph = pyogrio.read_dataframe(
        PHMSA,
        where="IYEAR >= 2022",
        columns=[
            "REPORT_NUMBER",
            "IYEAR",
            "LOCAL_DATETIME",
            "LOCATION_TYPE",
            "COMMODITY_RELEASED_TYPE",
            "UNINTENTIONAL_RELEASE_BBLS",
        ],
    )
    ph["date"] = pd.to_datetime(ph["LOCAL_DATETIME"], format="%m/%d/%Y %H:%M", errors="coerce")
    ph = (
        ph[(ph["date"] >= "2023-01-01") & ph["LOCATION_TYPE"].fillna("").str.contains("RIGHT-OF-WAY")]
        .to_crs(allp.crs)
        .reset_index(drop=True)
    )
    hlp = allp[allp["commodity_group"] != "Natural gas"]
    near = gpd.sjoin_nearest(
        ph[["REPORT_NUMBER", "geometry"]],
        hlp[["segment_id", "has_comparison", "geometry"]],
        how="left",
        max_distance=100,
        distance_col="m",
    )
    near = near.sort_values("m").drop_duplicates("REPORT_NUMBER").set_index("REPORT_NUMBER")
    ph["segment_id"] = ph["REPORT_NUMBER"].map(near["segment_id"])
    incen = ph["REPORT_NUMBER"].map(near["has_comparison"]).fillna(0).astype(int) == 1
    ph["reason"] = np.select(
        [ph["segment_id"].isna(), ~incen, ~ph["segment_id"].isin(idx.index)],
        [
            "no hazardous-liquid piece within 100 m",
            "piece not in the census",
            "segment not natural (or no land-cover row)",
        ],
        "kept",
    )
    d2 = ph["reason"].value_counts().rename_axis("reason").reset_index(name="reports")
    d2.insert(0, "test", "all PHMSA right-of-way releases")
    print(f"PHMSA right-of-way test releases: {len(ph)}")
    print(d2.to_string(index=False))
    pos_ph = np.zeros(N, bool)
    pos_ph[idx[ph.loc[ph["reason"] == "kept", "segment_id"]].to_numpy()] = True
    neg_ph = ~near_mask(ph.geometry.x.to_numpy(), ph.geometry.y.to_numpy()) & ~pos_ph
    pd.concat([drops, d2]).to_csv(OUT / "h5_test_drops.csv", index=False)
    ist = (base["service"] == "Transmission").to_numpy() & (base["status"] == "In service").to_numpy()

    # ---- statistics
    rng = np.random.default_rng(392)

    def auc_w(s, pos, neg, w=None):
        """Weighted AUC, ties count half; s, pos, neg over the pool."""
        if w is None:
            w = np.ones(len(s))
        g = np.unique(s, return_inverse=True)[1]
        pw = np.bincount(g, w * pos, minlength=g.max() + 1)
        nw = np.bincount(g, w * neg, minlength=g.max() + 1)
        if pw.sum() == 0 or nw.sum() == 0:
            return np.nan
        below = np.cumsum(nw) - nw
        return float((pw * (below + 0.5 * nw)).sum() / (pw.sum() * nw.sum()))

    def perm_p(s, pos, neg):
        pool = pos | neg
        sp_ = s[pool]
        npos = int(pos[pool].sum())
        n = len(sp_)
        rk = rankdata(sp_)
        obs = auc_w(sp_, pos[pool], neg[pool])
        null = np.empty(DRAWS)
        for b in range(DRAWS):
            ch = rng.choice(n, npos, replace=False)
            null[b] = (rk[ch].sum() - npos * (npos + 1) / 2) / (npos * (n - npos))
        return obs, (1 + (null >= obs - 1e-12).sum()) / (DRAWS + 1), null

    def boot(stat, pos, neg):
        pool = pos | neg
        cl = pd.factorize(systems[pool])[0]
        k = cl.max() + 1
        vals, skipped = [], 0
        for b in range(DRAWS):
            w = np.bincount(rng.integers(0, k, k), minlength=k)[cl].astype(float)
            if (w * pos[pool]).sum() == 0 or (w * neg[pool]).sum() == 0:
                skipped += 1
                continue
            vals.append(stat(pool, w))
        lo, hi = np.percentile(vals, [2.5, 97.5]) if vals else (np.nan, np.nan)
        return lo, hi, skipped

    def pct_rank(v):
        return (rankdata(v) - 0.5) / len(v)

    def paired(sA, sB, pos, neg):
        """One-sided paired rank-swap permutation for AUC(A) - AUC(B) on the pool."""
        pool = pos | neg
        a, b_ = pct_rank(sA[pool]), pct_rank(sB[pool])
        pp, nn = pos[pool], neg[pool]
        obs = auc_w(a, pp, nn) - auc_w(b_, pp, nn)
        null = np.empty(DRAWS)
        for k in range(DRAWS):
            sw = rng.random(len(a)) < 0.5
            null[k] = auc_w(np.where(sw, b_, a), pp, nn) - auc_w(np.where(sw, a, b_), pp, nn)
        return obs, (1 + (null >= obs - 1e-12).sum()) / (DRAWS + 1), null

    rows, nulls = [], {}

    def single(name, s, pos, neg, model):
        if pos.sum() == 0 or neg.sum() == 0:
            print(f"{name}: NOT TESTABLE ({int(pos.sum())} positives, {int(neg.sum())} negatives)")
            rows.append(
                {
                    "test": name,
                    "model": model,
                    "n_pos": int(pos.sum()),
                    "n_neg": int(neg.sum()),
                    "auc": np.nan,
                    "p": np.nan,
                    "lo95": np.nan,
                    "hi95": np.nan,
                    "boot_skipped": np.nan,
                    "note": "not testable",
                }
            )
            return
        obs, p, null = perm_p(s, pos, neg)
        nulls[name] = (null, int(pos.sum()), int(neg.sum()))
        lo, hi, sk = boot(lambda pool, w: auc_w(s[pool], pos[pool], neg[pool], w), pos, neg)
        rows.append(
            {
                "test": name,
                "model": model,
                "n_pos": int(pos.sum()),
                "n_neg": int(neg.sum()),
                "auc": obs,
                "p": p,
                "lo95": lo,
                "hi95": hi,
                "boot_skipped": sk,
                "note": "",
            }
        )
        print(
            f"{name}: AUC {obs:.3f} [{lo:.3f}, {hi:.3f}] p {p:.4f}; {int(pos.sum())} pos, {int(neg.sum()):,} neg; boot skipped {sk} ({time.time() - t0:.0f} s)"
        )

    def pair(name, A, B, pos, neg):
        obs, p, null = paired(S_[A], S_[B], pos, neg)

        def st(pool, w):
            a, b_ = pct_rank(S_[A][pool]), pct_rank(S_[B][pool])
            return auc_w(a, pos[pool], neg[pool], w) - auc_w(b_, pos[pool], neg[pool], w)

        lo, hi, sk = boot(st, pos, neg)
        rows.append(
            {
                "test": name,
                "model": f"{A} minus {B}",
                "n_pos": int(pos.sum()),
                "n_neg": int(neg.sum()),
                "auc": obs,
                "p": p,
                "lo95": lo,
                "hi95": hi,
                "boot_skipped": sk,
                "note": "AUC column = difference in AUC",
            }
        )
        print(f"{name}: AUC difference {obs:+.3f} [{lo:+.3f}, {hi:+.3f}] p {p:.4f} ({time.time() - t0:.0f} s)")

    # steps 4-7: primary; step 8: secondaries in order (a)-(e); step 9: one generator in this order
    single("primary", S_["M2"], pos_pri, neg_pri, "M2")
    pair("(a) M2 beats M1", "M2", "M1", pos_pri, neg_pri)
    single("(b) 50+ bbl", S_["M2"], pos_big, neg_pri, "M2")
    single("(c) all PHMSA right-of-way releases", S_["M2_allPHMSA"], pos_ph, neg_ph, "M2_allPHMSA")
    single("(d) in-service transmission only", S_["M2"], pos_pri & ist, neg_pri & ist, "M2")
    pair("(e) M2 beats distance-only", "M2", "distance_only", pos_pri, neg_pri)
    res = pd.DataFrame(rows)

    # Holm across the five secondaries (a non-testable one would keep p = 1 so the family stays at five)
    sec = res["test"].str.startswith("(")
    ps = res.loc[sec, "p"].fillna(1.0).to_numpy()
    order = np.argsort(ps)
    m = len(ps)
    adj = np.empty(m)
    run = 0
    for r_, i in enumerate(order):
        run = max(run, min(1.0, (m - r_) * ps[i]))
        adj[i] = run
    res["p_holm"] = np.nan
    res.loc[sec, "p_holm"] = adj

    # step 10: smallest detectable AUC (80% power, one-sided 0.05 against the test's own permutation null), 1,000-draw
    # binormal simulation (positives N(d,1), negatives N(0,1)); with tens of thousands of negatives a positive's AUC
    # contribution is Phi(x), so each draw's AUC = mean of Phi(x) over the positives.
    def mda(name):
        if name not in nulls:
            return np.nan
        null, npos, nneg = nulls[name]
        crit = np.quantile(null, 0.95)
        for a in np.arange(0.50, 1.0, 0.005):
            d = np.sqrt(2) * norm.ppf(a)
            sims = norm.cdf(rng.normal(d, 1, (1000, npos))).mean(1)
            if (sims > crit).mean() >= 0.80:
                return round(float(a), 3)
        return np.nan

    res["smallest_detectable_auc"] = [mda(t) if t in nulls else np.nan for t in res["test"]]
    res.loc[res["test"].str.contains("beats"), "smallest_detectable_auc"] = np.nan
    res.to_csv(OUT / "h5_results.csv", index=False)
    print("\nRESULTS\n" + res.to_string(index=False))
    print("h5_results.csv", hashlib.sha256((OUT / "h5_results.csv").read_bytes()).hexdigest())
    print("h5_test_drops.csv", hashlib.sha256((OUT / "h5_test_drops.csv").read_bytes()).hexdigest())
    print(f"block 6 done ({time.time() - t0:.0f} s)")


def cli(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True, type=Path, help="folder with the stage-1 files; outputs go here too")
    ap.add_argument(
        "--continue-on-hash-difference",
        action="store_true",
        help="carry on if a score file differs from its frozen SHA-256 (the difference is printed)",
    )
    a = ap.parse_args(argv)
    out = a.out.resolve()
    if out == (cfg.R / "h5").resolve():
        sys.exit("Refusing to write into the original results/h5 folder: give another --out folder.")
    inputs = {
        "FREEZE_H5.md": FREEZE,
        "spills_2010_v2.gpkg": cfg.S / "spills_2010_v2.gpkg",
        "spills_population.csv (v2 rings)": cfg.R / "spills_landsat_2010_rings_v2" / "spills_population.csv",
        "phmsa_texas_accidents.gpkg": PHMSA,
    }
    inputs.update(
        {
            fn: out / fn
            for fn in (
                "h5_scores_M0.parquet",
                "h5_scores_M1.parquet",
                "h5_scores_M2.parquet",
                "h5_scores_distance_only.parquet",
                "h5_scores_M2_allPHMSA.parquet",
                "h5_population.parquet",
                "h5_segments_geom.parquet",
            )
        }
    )
    inputs.update({p.name: p for p in sorted(cfg.S.glob("[0-9][0-9]_*.gpkg"))})
    with logged_run(
        out, "run_log_H5_stage2.txt", inputs=inputs, script=__file__, json_name="provenance_H5_stage2.json"
    ):
        main(out, skip_hash_stop=a.continue_on_hash_difference)


if __name__ == "__main__":
    cli()
