"""Which indices besides NDVI belong in the results (exploratory, Nov 8-9, 2026): a selection test on top of the all-index
run (analysis/indices_explore.py, results/indices_2026-11-07).

REBUILT Nov 27, 2026 from the code in outputs/results/indices_selection_2026-11/run_log.txt (STEP 1, STEP 2 and STEP 3);
exploratory, does not decide H1-H5. The logic and the seeds are the logged ones; nothing was improved. The criteria and
verdict rules are in that folder's PLAN.md (written before any number was computed) and the verdicts in SUMMARY.md. Not
rebuilt: STEP 4 of the log (the availability of each index in the every-pipeline census, "read by hand": it ran no code and
wrote no file).

What it asks (for NDMI, SAVI, MNDWI, NDRE, S2REP and BSI, with NDVI as the reference)
  (a1) Corridor: is there a 0-50 m strip difference in index X that NDVI's own strip difference does not predict? For each X,
       5-fold GroupKFold by T-4 permit: fit X_gap = a + b NDVI_gap on the training permits (sampling-weighted), take
       X_gap - b NDVI_gap on the held-out permits. A second version divides b by NDVI's reliability (split-half of even and
       odd springs, Spearman-Brown, estimated on the training folds). Weighted median, D50 interval (the wider of a permit
       and a 25 km block bootstrap, 2,000 draws each, seed 392), Holm across six.
  (a2) Spills: added held-out AUC of NDVI + X over NDVI alone (logistic regression, 52 sites, 18 spills, 13 permit groups;
       999 within-spill shuffles, 2,000 spill-group bootstrap draws, seed 392, Holm across six).
  (b)  Stability of the raw 0-50 m gap across ecoregions (at least 100 segments) and land cover, and the forest minus
       shrub-and-grassland difference (permit bootstrap).
  (R)  Replication in Landsat springs 2008-2017, natural land, 0-50 m gap for NDVI, NDMI, SAVI, MNDWI and BSI, beside
       the Sentinel-2 gap: REPLICATES, CONTRADICTS or UNCLEAR.
  Two gates stop the run if the all-index results do not reproduce: the NDVI 0-50 m natural gap (n 1,915, -0.0086
  [-0.0101, -0.0071]) and the NDVI-only spill AUC (0.712).

Inputs (through common.config)
  --inputs FOLDER (default results/indices_2026-11-07): segment_gaps_natural.parquet, seg_spring_gaps_natural.parquet,
  spill_vs_spot_site_change.csv, corridor_gaps_by_index.csv from analysis/indices_explore.py;
  agent/segments.parquet, agent/spills.parquet, agent/network_segments.parquet, results/h4/h4_spill_table.csv;
  geog392_zone_stats/sample_v1_landsat_per_image_<2008..2017>.csv (read with corridor.load_results).
  analysis/every_pipeline_record is not used.

Outputs, in the folder named by --out (the seven files listed in the saved folder's MANIFEST.csv, plus
run_log_selection_rebuild.txt and provenance_selection.json): a1_ndvi_adjusted_gap.csv, a1_fold_slopes.csv,
b_stability_by_group.csv, b_forest_vs_shrub_grass.csv, a2_spill_added_auc.csv,
R_landsat_2008_2017_segment_gaps_natural.parquet, R_landsat_2008_2017_gaps.csv.

Usage: python analysis/indices_selection.py [--out FOLDER] [--inputs FOLDER]
The default --out is results/indices_selection_2026-11, the saved result; the script refuses to write there while the saved
run_log.txt is in it: name another folder with --out, or pass --overwrite-saved on purpose.
Seeds: 392 everywhere. Run time: about 6 minutes on Nov 27 (the (a2) shuffles and bootstraps take most of it).
Steps run in the order of the log: 1, 2, 3.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config as cfg  # noqa: E402
from common.provenance import logged_run  # noqa: E402
from corridor import load_results  # noqa: E402
from indices_explore import (  # noqa: E402
    GRP,
    IDX,
    NAT,
    SEG_COLS,
    SEED,
    bootstrap_draws,
    boot_summary,
    holm,
    permit_series,
    wmed_sorted,
)

ORIGINAL = "indices_selection_2026-11"
SAVED_INPUTS = "indices_2026-11-07"
TEST = IDX[1:]
f4 = lambda x: f"{x:+.4f}"


# ---------------------------------------------------------------------------------------------------------- STEP 1
def step1_corridor(SRC, OUT):
    """STEP 1: gate, (a1) NDVI-adjusted corridor gap (held-out by T-4 permit), (b) land cover and ecoregion stability."""
    from sklearn.model_selection import GroupKFold

    seg = pd.read_parquet(cfg.AGENT / "segments.parquet", columns=SEG_COLS)
    # bootstrap machinery shared with indices_explore STEP 3 (same seed, same draw order, so the gate reproduces exactly)
    permit = permit_series(seg)
    codes, mults = bootstrap_draws(seg)

    sv = pd.read_parquet(SRC / "segment_gaps_natural.parquet")
    g0 = sv[(sv["ring"] == "0-50") & (sv["grp"] == "natural")]
    gap = g0.pivot(index="segment_id", columns="index", values="gap")[IDX].dropna()
    meta = g0.drop_duplicates("segment_id").set_index("segment_id").reindex(gap.index)
    w = meta["weight"].to_numpy(float)
    # ---- gate
    gt = boot_summary(gap.index, gap["NDVI"], w, codes, mults)
    print(
        f"GATE: NDVI 0-50 m natural gap n {gt['segments']:,}, {f4(gt['gap'])} [{f4(gt['lo95'])}, {f4(gt['hi95'])}] "
        f"(expected n 1,915, -0.0086 [-0.0101, -0.0071])"
    )
    assert (
        gt["segments"] == 1915
        and round(gt["gap"], 4) == -0.0086
        and round(gt["lo95"], 4) == -0.0101
        and round(gt["hi95"], 4) == -0.0071
    ), "gate failed"

    # ---- (a1)
    groups = pd.factorize(permit.reindex(gap.index))[0]
    print(f"(a1) segments {len(gap):,}, permit groups {len(set(groups)):,}")
    ps = pd.read_parquet(SRC / "seg_spring_gaps_natural.parquet")
    ps = ps[
        (ps["ring"] == "0-50") & (ps["grp"] == "natural") & (ps["index"] == "NDVI") & ps["segment_id"].isin(gap.index)
    ]
    ev = ps[ps["year"] % 2 == 0].groupby("segment_id")["gap"].median()
    od = ps[ps["year"] % 2 == 1].groupby("segment_id")["gap"].median()
    half = pd.DataFrame({"even": ev, "odd": od}).dropna()
    print(f"split-half: segments with both an even and an odd spring: {len(half):,} of {len(gap):,}")

    def wcorr(x, y, ww):
        mx, my = np.average(x, weights=ww), np.average(y, weights=ww)
        return np.average((x - mx) * (y - my), weights=ww) / np.sqrt(
            np.average((x - mx) ** 2, weights=ww) * np.average((y - my) ** 2, weights=ww)
        )

    gkf = GroupKFold(n_splits=5)
    N = gap["NDVI"].to_numpy()
    adj = {(i, v): np.empty(len(gap)) for i in TEST for v in ("plain", "corrected")}
    fold_info = []
    for k, (tr, te) in enumerate(gkf.split(gap, groups=groups)):
        trid = gap.index[tr]
        h = half.reindex(trid).dropna()
        hw = meta["weight"].reindex(h.index).to_numpy(float)
        r = wcorr(h["even"].to_numpy(), h["odd"].to_numpy(), hw)
        lam = 2 * r / (1 + r)
        for i in TEST:
            X = gap[i].to_numpy()
            xm, nm = np.average(X[tr], weights=w[tr]), np.average(N[tr], weights=w[tr])
            b = np.sum(w[tr] * (N[tr] - nm) * (X[tr] - xm)) / np.sum(w[tr] * (N[tr] - nm) ** 2)
            adj[(i, "plain")][te] = X[te] - b * N[te]
            adj[(i, "corrected")][te] = X[te] - (b / lam) * N[te]
            fold_info.append(
                {
                    "fold": k,
                    "index": i,
                    "slope": b,
                    "split_half_r": r,
                    "reliability": lam,
                    "slope_corrected": b / lam,
                    "n_test": len(te),
                }
            )
    fi = pd.DataFrame(fold_info)
    print(
        "NDVI split-half r and reliability per fold:",
        fi.drop_duplicates("fold")[["fold", "split_half_r", "reliability", "n_test"]].round(3).to_dict("records"),
    )
    print("slope of X gap on NDVI gap per fold (plain / corrected):")
    print(fi.groupby("index")[["slope", "slope_corrected"]].agg(["min", "max"]).reindex(TEST).round(4).to_string())
    rows = []
    for i in TEST:
        raw = boot_summary(gap.index, gap[i], w, codes, mults)
        rows.append({"index": i, "version": "raw (Nov 7 method)", **raw})
        for v in ("plain", "corrected"):
            rows.append(
                {"index": i, "version": f"NDVI-adjusted, {v}", **boot_summary(gap.index, adj[(i, v)], w, codes, mults)}
            )
    a1 = pd.DataFrame(rows)
    for v in ["raw (Nov 7 method)", "NDVI-adjusted, plain", "NDVI-adjusted, corrected"]:
        m = a1["version"] == v
        a1.loc[m, "p_holm6"] = holm(a1.loc[m, "p_boot"])
    a1["share_of_raw"] = a1["gap"] / a1["index"].map(
        a1[a1["version"] == "raw (Nov 7 method)"].set_index("index")["gap"]
    )
    a1.to_csv(OUT / "a1_ndvi_adjusted_gap.csv", index=False)
    fi.to_csv(OUT / "a1_fold_slopes.csv", index=False)
    print(
        "\n(a1) 0-50 m natural-land gap: raw, and NDVI-adjusted on held-out permits (D50 interval, Holm across 6 per version)"
    )
    print(
        a1.assign(ci=[f"{f4(a)} [{f4(b)}, {f4(c)}]" for a, b, c in zip(a1.gap, a1.lo95, a1.hi95)])[
            ["index", "version", "segments", "ci", "interval_from", "p_boot", "p_holm6", "share_of_raw"]
        ]
        .round(4)
        .to_string(index=False)
    )

    # ---- (b) ecoregions (>= 100 segments), raw gap
    eco_n = meta["ecoregion"].value_counts()
    ecos = eco_n[eco_n >= 100].index.tolist()
    print(
        f"\n(b) ecoregions with >= 100 segments: {eco_n[eco_n >= 100].to_dict()}; left out (under 100): {eco_n[eco_n < 100].to_dict()}"
    )
    brows = []
    for i in IDX:
        for e in ecos:
            m = (meta["ecoregion"] == e).to_numpy()
            brows.append(
                {
                    "index": i,
                    "group": "ecoregion",
                    "name": e,
                    **boot_summary(gap.index[m], gap[i].to_numpy()[m], w[m], codes, mults),
                }
            )
        for lc in ["forest", "shrub", "grassland"]:
            d = sv[(sv["ring"] == "0-50") & (sv["grp"] == lc) & (sv["index"] == i)]
            brows.append(
                {
                    "index": i,
                    "group": "land cover",
                    "name": lc,
                    **boot_summary(d["segment_id"], d["gap"], d["weight"], codes, mults),
                }
            )
            for e in ecos:  # within one land cover, by ecoregion (to see if an ecoregion flip is land cover)
                dd = d[d["ecoregion"] == e]
                if len(dd) >= 2:
                    brows.append(
                        {
                            "index": i,
                            "group": f"{lc} by ecoregion",
                            "name": e,
                            **boot_summary(dd["segment_id"], dd["gap"], dd["weight"], codes, mults),
                        }
                    )
    bt = pd.DataFrame(brows)
    pooled = a1[a1["version"] == "raw (Nov 7 method)"].set_index("index")["gap"]
    pooled["NDVI"] = gt["gap"]
    bt["pooled_sign"] = np.sign(bt["index"].map(pooled))
    bt["opposite_and_excludes_0"] = ((bt["pooled_sign"] > 0) & (bt["hi95"] < 0)) | (
        (bt["pooled_sign"] < 0) & (bt["lo95"] > 0)
    )
    bt["same_and_excludes_0"] = ((bt["pooled_sign"] > 0) & (bt["lo95"] > 0)) | (
        (bt["pooled_sign"] < 0) & (bt["hi95"] < 0)
    )
    bt.to_csv(OUT / "b_stability_by_group.csv", index=False)
    print(
        "\n(b) raw 0-50 m gap by ecoregion and land cover (D50 interval); * = interval excludes 0 on the OPPOSITE sign of the pooled gap"
    )
    show = bt[bt["group"].isin(["ecoregion", "land cover"])].assign(
        c=lambda x: [
            f"{f4(a)} [{f4(b)}, {f4(c)}] n={n}{' *' if o else ''}"
            for a, b, c, n, o in zip(x.gap, x.lo95, x.hi95, x.segments, x.opposite_and_excludes_0)
        ]
    )
    print(show.pivot(index="name", columns="index", values="c")[IDX].to_string())
    print("\nwithin one land cover, ecoregions whose interval excludes 0 on the opposite sign:")
    sub = bt[bt["group"].str.contains("by ecoregion") & bt["opposite_and_excludes_0"]]
    print(
        sub[["index", "group", "name", "segments", "gap", "lo95", "hi95"]].round(4).to_string(index=False)
        if len(sub)
        else "  none"
    )

    # land-cover difference: forest minus shrub-and-grassland (permit bootstrap, 2,000 draws, same draws as above)
    lrows = []
    for i in IDX:
        d = sv[(sv["ring"] == "0-50") & (sv["index"] == i)]
        out = {}
        for name, gl in {"forest": ["forest"], "shrub+grassland": ["shrub", "grassland"]}.items():
            dd = d[d["grp"].isin(gl)]
            v = dd["gap"].to_numpy(float)
            ww = dd["weight"].to_numpy(float)
            o = np.argsort(v)
            cc = codes["T-4 permit"].reindex(dd["segment_id"].to_numpy()[o]).to_numpy()
            out[name] = (
                float(wmed_sorted(v[o], ww[o][None, :])[0]),
                wmed_sorted(v[o], ww[o][None, :] * mults["T-4 permit"][:, cc]),
                len(dd),
            )
        diff = out["forest"][0] - out["shrub+grassland"][0]
        draws = out["forest"][1] - out["shrub+grassland"][1]
        lo, hi = np.percentile(draws, [2.5, 97.5])
        lrows.append(
            {
                "index": i,
                "forest": out["forest"][0],
                "n_forest_rows": out["forest"][2],
                "shrub_grass": out["shrub+grassland"][0],
                "n_shrub_grass_rows": out["shrub+grassland"][2],
                "forest_minus_shrub_grass": diff,
                "lo95": lo,
                "hi95": hi,
                "excludes_0": bool(lo > 0 or hi < 0),
            }
        )
    lt = pd.DataFrame(lrows)
    lt.to_csv(OUT / "b_forest_vs_shrub_grass.csv", index=False)
    print("\n(b) forest minus shrub-and-grassland, 0-50 m gap (T-4 permit bootstrap, 2,000 draws):")
    print(lt.round(4).to_string(index=False))


# ---------------------------------------------------------------------------------------------------------- STEP 2
def step2_spill_auc(SRC, OUT):
    """STEP 2: (a2) spill site vs matched same-line spots: added held-out AUC of NDVI + X over NDVI alone."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    A = cfg.AGENT
    # data and groups exactly as indices_explore STEP 5c
    sc = pd.read_csv(SRC / "spill_vs_spot_site_change.csv")
    h4 = pd.read_csv(cfg.R / "h4/h4_spill_table.csv")
    keep_ids = set(h4.loc[(h4["sensor"] == "Sentinel-2") & h4["in_H4a"], "spill_id"])
    sc = sc[sc["spill_id"].isin(keep_ids)].dropna(subset=IDX).reset_index(drop=True)
    sl = pd.read_parquet(A / "spills.parquet", columns=["spill_id", "line_uid"]).merge(
        pd.read_parquet(A / "network_segments.parquet", columns=["line_uid", "T4PERMIT"]).drop_duplicates("line_uid"),
        on="line_uid",
        how="left",
    )
    pm = sl.set_index("spill_id")["T4PERMIT"]
    gb = pd.factorize(pd.Series([pm.get(s) if isinstance(pm.get(s), str) else "spill " + s for s in sc["spill_id"]]))[0]
    Xb, yb = sc[IDX], sc["spill"]
    gk = GroupKFold(n_splits=5)
    sid = sc["spill_id"].to_numpy()
    print(
        f"(a2) {len(sc)} sites ({int(yb.sum())} spill sites), {sc['spill_id'].nunique()} spills, {len(set(gb))} permit groups"
    )

    def lr():
        return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))

    def oof(cols, y):
        p = np.empty(len(y))
        for tr, te in gk.split(Xb, y, gb):
            p[te] = lr().fit(Xb.iloc[tr][cols], y.iloc[tr]).predict_proba(Xb.iloc[te][cols])[:, 1]
        return p

    p0 = oof(["NDVI"], yb)
    auc0 = roc_auc_score(yb, p0)
    print(f"GATE: NDVI-only logistic held-out AUC {auc0:.3f} (expected 0.712)")
    assert round(auc0, 3) == 0.712, "gate failed"
    rng = np.random.default_rng(SEED)
    REPS = 999
    BOOT = 2000
    # the same shuffled label sets for every index (paired comparison)
    shuf = []
    for _ in range(REPS):
        yp = yb.to_numpy().copy()
        for s_id in np.unique(sid):
            ix = np.flatnonzero(sid == s_id)
            yp[ix] = rng.permutation(yp[ix])
        shuf.append(pd.Series(yp))
    null0 = [roc_auc_score(y, oof(["NDVI"], y)) for y in shuf]
    spills = np.unique(sid)
    boot_ix = [
        np.concatenate([np.flatnonzero(sid == s) for s in rng.choice(spills, len(spills), replace=True)])
        for _ in range(BOOT)
    ]
    rows = []
    for i in TEST:
        p1 = oof(["NDVI", i], yb)
        auc1 = roc_auc_score(yb, p1)
        d = auc1 - auc0
        nd = np.array([roc_auc_score(y, oof(["NDVI", i], y)) for y in shuf]) - np.array(null0)
        pv = (1 + (nd >= d).sum()) / (REPS + 1)
        bd = np.array([roc_auc_score(yb.iloc[ix], p1[ix]) - roc_auc_score(yb.iloc[ix], p0[ix]) for ix in boot_ix])
        lo, hi = np.percentile(bd, [2.5, 97.5])
        rows.append(
            {
                "index": i,
                "AUC_NDVI": auc0,
                "AUC_NDVI_plus_X": auc1,
                "added_AUC": d,
                "lo95": lo,
                "hi95": hi,
                "perm_p_one_sided": pv,
                "null_added_median": float(np.median(nd)),
            }
        )
        print(f"  {i}: AUC NDVI+{i} {auc1:.3f}, added {d:+.3f} [{lo:+.3f}, {hi:+.3f}], p {pv:.3f}", flush=True)
    t = pd.DataFrame(rows)
    t["p_holm6"] = holm(t["perm_p_one_sided"])
    t.to_csv(OUT / "a2_spill_added_auc.csv", index=False)
    print(
        "\n(a2) added held-out AUC over NDVI alone (52 sites, 18 spills; 95% interval: 2,000 spill-group bootstrap draws; p: 999 within-spill shuffles, one-sided; Holm across 6)"
    )
    print(t.round(3).to_string(index=False))


# ---------------------------------------------------------------------------------------------------------- STEP 3
def step3_landsat(SRC, OUT):
    """STEP 3: replication (R), Landsat springs 2008-2017, natural land (D48), 0-50 m gap; the all-index STEP 1 and STEP 3 method."""
    ST = cfg.STATS
    LIDX = ["NDVI", "NDMI", "SAVI", "MNDWI", "BSI"]
    gaps, shares = [], []
    for y in range(2008, 2018):
        t0 = time.time()
        d = load_results(ST, "", files=[ST / f"sample_v1_landsat_per_image_{y}.csv"])
        d = d[d["ring"].isin(["0-50", "500-1000"])]
        tot = d.groupby(["segment_id", "ring"])["NDVI_count"].sum()
        d["grp"] = d["landcover"].map(GRP)
        nat = d[d["landcover"].isin(NAT)]
        natsum = (
            nat.groupby(["segment_id", "ring", "grp"])["NDVI_count"].sum().unstack("grp").reindex(tot.index).fillna(0)
        )
        natsum["total"] = tot
        shares.append(natsum.reset_index().assign(year=y))
        key = ["segment_id", "ring", "landcover", "grp", "date", "orbit"]
        agg = (
            nat.assign(**{f"{i}_w": nat[f"{i}_mean"] * nat[f"{i}_count"] for i in LIDX})
            .groupby(key)[[f"{i}_w" for i in LIDX] + [f"{i}_count" for i in LIDX]]
            .sum()
        )
        for i in LIDX:
            agg[f"{i}_m"] = agg[f"{i}_w"] / agg[f"{i}_count"].where(agg[f"{i}_count"] > 0)
        agg = agg[[f"{i}_m" for i in LIDX] + [f"{i}_count" for i in LIDX]].reset_index()
        comp = agg[agg["ring"] == "500-1000"].drop(columns="ring")
        a = (
            agg[agg["ring"] == "0-50"]
            .drop(columns="ring")
            .merge(comp, on=["segment_id", "landcover", "grp", "date", "orbit"], suffixes=("", "_c"))
        )
        for i in LIDX:
            w = (
                np.minimum(a[f"{i}_count"], a[f"{i}_count_c"])
                .where(a[f"{i}_m"].notna() & a[f"{i}_m_c"].notna())
                .fillna(0)
            )
            a[f"{i}_wd"] = w * (a[f"{i}_m"] - a[f"{i}_m_c"]).fillna(0)
            a[f"{i}_ww"] = w
        cols = [f"{i}_wd" for i in LIDX] + [f"{i}_ww" for i in LIDX]
        allnat = a.groupby(["segment_id", "date", "orbit"])[cols].sum().assign(grp="natural")
        bygrp = a.groupby(["segment_id", "grp", "date", "orbit"])[cols].sum().reset_index("grp")
        for part in (allnat, bygrp):
            for i in LIDX:
                v = (part[f"{i}_wd"] / part[f"{i}_ww"]).where(part[f"{i}_ww"] >= 20)
                s = pd.DataFrame({"grp": part["grp"], "v": v}).dropna().reset_index()
                g = s.groupby(["segment_id", "grp"])["v"]
                gaps.append(pd.DataFrame({"gap": g.median(), "passes": g.size()}).reset_index().assign(year=y, index=i))
        print(f"spring {y}: natural rows {len(nat):,} of {len(d):,}, {time.time() - t0:.0f}s", flush=True)
        del d, nat, agg, comp, a
    gaps = pd.concat(gaps, ignore_index=True)
    shares = pd.concat(shares, ignore_index=True)
    s = shares.groupby(["segment_id", "ring"])[["forest", "shrub", "grassland", "total"]].sum()
    s["nat_share"] = (s["forest"] + s["shrub"] + s["grassland"]) / s["total"]
    ns = s["nat_share"].unstack("ring")
    sv = gaps.groupby(["segment_id", "grp", "index"])["gap"].median().reset_index()
    before = sv[(sv["grp"] == "natural") & (sv["index"] == "NDVI")]["segment_id"].nunique()
    sv = sv[sv["segment_id"].map(ns["0-50"]).ge(0.5) & sv["segment_id"].map(ns["500-1000"]).ge(0.5)]
    seg = pd.read_parquet(cfg.AGENT / "segments.parquet", columns=SEG_COLS)
    sv = sv.merge(seg, on="segment_id")
    after = sv[(sv["grp"] == "natural") & (sv["index"] == "NDVI")]["segment_id"].nunique()
    print(
        f"Landsat 2008-2017: segments in exports {len(ns):,}; with a natural-land NDVI 0-50 m gap {before:,}; after the half-natural rule {after:,}"
    )
    sv.to_parquet(OUT / "R_landsat_2008_2017_segment_gaps_natural.parquet", index=False)
    # D50 summary, same machinery and seed as the all-index STEP 3
    codes, mults = bootstrap_draws(seg)
    t = pd.DataFrame(
        [
            {"landcover": g, "index": i, **boot_summary(d["segment_id"], d["gap"], d["weight"], codes, mults)}
            for (g, i), d in sv.groupby(["grp", "index"])
        ]
    )
    s2 = pd.read_csv(SRC / "corridor_gaps_by_index.csv")
    s2 = s2[s2["ring"] == "0-50"].set_index(["landcover", "index"])
    t["S2_gap"] = [s2.at[(g, i), "gap"] for g, i in zip(t["landcover"], t["index"])]
    t["S2_lo95"] = [s2.at[(g, i), "lo95"] for g, i in zip(t["landcover"], t["index"])]
    t["S2_hi95"] = [s2.at[(g, i), "hi95"] for g, i in zip(t["landcover"], t["index"])]
    sg = np.sign(t["S2_gap"])
    t["R"] = np.where(
        (np.sign(t["gap"]) == sg) & ((t["lo95"] > 0) | (t["hi95"] < 0)),
        "REPLICATES",
        np.where(((sg > 0) & (t["hi95"] < 0)) | ((sg < 0) & (t["lo95"] > 0)), "CONTRADICTS", "UNCLEAR"),
    )
    t.to_csv(OUT / "R_landsat_2008_2017_gaps.csv", index=False)
    print(
        "\nLandsat 2008-2017, natural land, 0-50 m minus 500-1,000 m (raw Landsat values; D50 interval), beside Sentinel-2 2018-2026 (all-index run):"
    )
    print(
        t.assign(
            L=[f"{f4(a)} [{f4(b)}, {f4(c)}] n={n}" for a, b, c, n in zip(t.gap, t.lo95, t.hi95, t.segments)],
            S2=[f"{f4(a)} [{f4(b)}, {f4(c)}]" for a, b, c in zip(t.S2_gap, t.S2_lo95, t.S2_hi95)],
        )[["index", "landcover", "L", "S2", "R", "interval_from"]].to_string(index=False)
    )


STEPS = [step1_corridor, step2_spill_auc, step3_landsat]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=cfg.R / ORIGINAL, help=f"output folder (default results/{ORIGINAL})")
    ap.add_argument(
        "--inputs",
        type=Path,
        default=cfg.R / SAVED_INPUTS,
        help=f"the all-index results to read (default results/{SAVED_INPUTS})",
    )
    ap.add_argument(
        "--overwrite-saved", action="store_true", help="write into a folder that holds the saved run_log.txt"
    )
    a = ap.parse_args(argv)
    out, src = a.out, a.inputs
    if (out / "run_log.txt").exists() and not a.overwrite_saved:
        raise SystemExit(
            f"{out} holds the saved results (run_log.txt). Name another folder with --out, or pass --overwrite-saved."
        )
    out.mkdir(parents=True, exist_ok=True)
    inputs = {
        "segments": cfg.AGENT / "segments.parquet",
        "spills": cfg.AGENT / "spills.parquet",
        "network_segments": cfg.AGENT / "network_segments.parquet",
        "h4_spill_table": cfg.R / "h4" / "h4_spill_table.csv",
        **{
            f"all_index_{n}": src / n
            for n in [
                "segment_gaps_natural.parquet",
                "seg_spring_gaps_natural.parquet",
                "spill_vs_spot_site_change.csv",
                "corridor_gaps_by_index.csv",
            ]
        },
    }
    with logged_run(
        out, "run_log_selection_rebuild.txt", inputs=inputs, script=__file__, json_name="provenance_selection.json"
    ):
        print(f"all-index results read from {src}")
        for step in STEPS:
            print(f"==================== {step.__name__} ====================", flush=True)
            step(src, out)


if __name__ == "__main__":
    main()
