"""Every vegetation index, not just NDVI (exploratory, Nov 7-8, 2026): do the other six indices say the same thing as
NDVI along the pipe and at spills?

REBUILT Nov 27, 2026 from the code in outputs/results/indices_2026-11-07/run_log.txt (STEP 1, STEP 2, STEP 3b, STEP 4,
STEP 5a, STEP 5b, STEP 5c, STEP 6 and the redrawn Figure 1 of STEP 6b); exploratory, does not decide H1-H5. STEP 3 of that
log stopped at the Holm step (statsmodels was not installed in that environment) and was rerun as STEP 3b with a
hand-written Holm; only 3b is rebuilt. The logic and the seeds are the logged ones; nothing was improved. The rules are in
that folder's PLAN.md (written before any number was computed).

What it asks
  1. Corridor: for NDVI, NDMI, SAVI, MNDWI, NDRE, S2REP and BSI, how much does the 0-50 m strip differ from the clean
     500-1,000 m comparison ring on natural land (NLCD 41, 42, 43, 52, 71), per index, by land cover, by distance
     (0-50, 50-100, 100-250, 250-500 m)? Weighted median of segments, 95% interval = the wider of a T-4 permit cluster
     bootstrap and a 25 km block bootstrap (2,000 draws each, seed 392), Holm across the seven indices.
  2. Spills (Sentinel-2 natural-land H4a spills, about 18): the same seven indices at each spill (E1, E2, late effect, recovery
     curve), OLS slope on log10 barrels with an HC3 interval and a 9,999-draw permutation p (seed 392), Holm across indices;
     the Landsat spills as a replication for five indices.
  3. How alike the indices are: Spearman and Pearson correlation of the segment gaps, and the held-out R2 of each index
     gap from the NDVI gap alone (5-fold grouped by T-4 permit).
  4. Simple ML, descriptive: (a) what goes with the NDVI gap and with a combined gap (PC1 of the seven standardized gaps),
     linear regression and random forest, 5-fold GroupKFold by permit, held-out permutation importance (seed 392);
     (b) spill site against its matched same-line spots from each site's own change in the seven indices, logistic
     regression and random forest, held-out AUC, within-spill shuffle null (seed 392).
  5. Four PNG figures.

Inputs (all through common.config)
  geog392_zone_stats/sample_v1_b50_per_image_<spring>*.csv (springs 2018-2026; Earth Engine exports, ten 50 m bands),
  agent/segments.parquet, agent/spills.parquet, agent/network_segments.parquet, agent/drought.parquet,
  geog392_zone_stats/spills_v1*_per_image_<spring>_10m.csv and the fixed-value files (through spills.py),
  results/h2_sentinel2_v2/ (site_passes.parquet, matches.csv, spills_population.csv, effects.csv),
  results/h2_landsat_v2/effects.csv, results/h4/h4_spill_table.csv.
  Read-only: corridor.load_results and the spills.py functions are imported; analysis/every_pipeline_record is not used.

Outputs, in the folder named by --out (the 24 files listed in the saved folder's MANIFEST.csv, plus
run_log_indices_rebuild.txt and provenance_indices.json): seg_spring_gaps_natural.parquet,
seg_spring_comparison_level.parquet, seg_spring_natural_pixels.parquet, spill_site_passes_7indices.parquet,
spill_effects_7indices.csv, spill_recovery_long.csv, spill_vs_spot_site_change.csv, segment_gaps_natural.parquet,
segment_comparison_level.csv, corridor_gaps_by_index.csv, spill_size_slopes.csv, spill_recovery_by_index.csv,
spill_E1_correlation_spearman.csv, gap_correlation_spearman.csv, gap_correlation_pearson.csv, redundancy_with_NDVI.csv,
ml_a_scores.csv, ml_a_permutation_importance.csv, ml_b_scores.csv, ml_b_permutation_importance.csv,
fig1_corridor_gap_by_index.png, fig2_spill_change_vs_barrels.png, fig3_gap_correlation_heatmap.png,
fig4_permutation_importance.png.

Usage: python analysis/indices_explore.py [--out FOLDER]
The default folder is results/indices_2026-11-07, the saved result; the script refuses to write there while the saved
run_log.txt is in it (the saved results are never overwritten by accident): name another folder with --out, or pass
--overwrite-saved on purpose. Then analysis/indices_selection.py reads this folder (--inputs).
The H4 spill table (results/h4/h4_spill_table.csv) gives the Sentinel-2 H4a spill set, the barrels, and the covariates
(crude, excavation, HAND, slope) of the covariate sensitivity columns of spill_size_slopes.csv. The table was rewritten on
Nov 7, 2026 (21:42), after the saved run read it, with the commodity group (and so the `crude` flag) corrected for 8 spills:
13 of the 18 H4a Sentinel-2 spills were crude before, 16 are now. The spill set, the barrels and every other column are the
same, so only slope_with_H4_covariates and p_hc3_with_covariates move. The copy in
results/fixes_2026-11-07/3.1_h4_h5_rebuild/h4/ is the version the saved run's numbers match: pass it with --h4-table to
reproduce those two columns too (checked Nov 27, 2026). With the current table the nine "late" spills are all crude, so
that covariate fit is rank deficient and _inv() falls back to a generalized inverse.
Seeds: 392 everywhere (bootstrap draws, permutations, random forests, shuffles).
Run time: about 9 minutes on Nov 27 (with another job running); peak memory a few GB (one spring's export at a time).
Steps run in the order of the log: 1, 2, 3, 4, 5a, 5b, 5c, 6. Each step reads what the earlier ones wrote into --out.
"""

import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config as cfg  # noqa: E402
from common.provenance import logged_run  # noqa: E402
from corridor import load_results  # noqa: E402

ORIGINAL = "indices_2026-11-07"
IDX = ["NDVI", "NDMI", "SAVI", "MNDWI", "NDRE", "S2REP", "BSI"]
RINGS = ["0-50", "50-100", "100-250", "250-500"]
NAT = [41, 42, 43, 52, 71]
GRP = {41: "forest", 42: "forest", 43: "forest", 52: "shrub", 71: "grassland"}
SEG_COLS = ["segment_id", "T4PERMIT", "weight", "stratum", "x_6579", "y_6579", "ecoregion"]
B = 2000
SEED = 392
H4_TABLE = cfg.R / "h4" / "h4_spill_table.csv"  # set from --h4-table in main()


# ---------------------------------------------------------------- shared helpers (also used by indices_selection.py)
def holm(p):
    """Holm step-down adjusted p-values (no statsmodels needed)."""
    p = np.asarray(p, float)
    o = np.argsort(p)
    m = len(p)
    adj = np.maximum.accumulate((m - np.arange(m)) * p[o])
    out = np.empty(m)
    out[o] = np.minimum(adj, 1)
    return out


def wmed_sorted(vs, W):
    """Weighted median of values vs (sorted ascending) for each row of weights W (draws x n)."""
    c = np.cumsum(W, axis=1)
    half = c[:, -1:] / 2
    return vs[np.minimum((c < half).sum(axis=1), len(vs) - 1)]


def permit_series(seg):
    """T-4 permit of each segment; a segment without a permit is its own cluster ("segment <id>")."""
    permit = seg.set_index("segment_id")["T4PERMIT"].astype(str).str.strip()
    return permit.where(permit.ne("") & permit.ne("None") & permit.ne("nan"), "segment " + permit.index)


def bootstrap_draws(seg):
    """Cluster codes (T-4 permit, 25 km block) and the multinomial resampling weights, 2,000 draws each, seed 392.
    The draw order (permit first, then block) is part of the result: do not reorder."""
    rng = np.random.default_rng(SEED)
    permit = permit_series(seg)
    blk = (
        np.floor(seg["x_6579"] / 25000).astype(int).astype(str)
        + "_"
        + np.floor(seg["y_6579"] / 25000).astype(int).astype(str)
    )
    codes = {
        "T-4 permit": pd.Series(pd.factorize(permit)[0], index=permit.index),
        "25 km block": pd.Series(pd.factorize(blk)[0], index=seg["segment_id"].to_numpy()),
    }
    mults = {
        k: rng.multinomial(int(v.max() + 1), np.full(int(v.max() + 1), 1 / (v.max() + 1)), size=B)
        for k, v in codes.items()
    }
    return codes, mults


def boot_summary(ids, vals, wts, codes, mults, share_negative=False, per_cluster=False):
    """Weighted median of segment values, with the D50 interval: the wider of the permit and the 25 km block bootstrap.
    p: two-sided bootstrap p for 0 from the clustering that gives the wider interval, capped at 1."""
    ids = np.asarray(ids)
    v = np.asarray(vals, float)
    w = np.asarray(wts, float)
    o = np.argsort(v)
    v, w, ids = v[o], w[o], ids[o]
    est = float(wmed_sorted(v, w[None, :])[0])
    res = {"segments": len(v), "gap": est}
    if share_negative:
        res["share_negative"] = float(np.average(v < 0, weights=w))
    widest = None
    for k, cd in codes.items():
        cc = cd.reindex(ids).to_numpy()
        draws = wmed_sorted(v, w[None, :] * mults[k][:, cc])
        lo, hi = np.percentile(draws, [2.5, 97.5])
        if per_cluster:
            res[f"lo95_{k}"], res[f"hi95_{k}"] = lo, hi
        far = (draws >= 0).sum() if est < 0 else (draws <= 0).sum()
        p = min(1.0, 2 * (1 + far) / (B + 1))
        if widest is None or hi - lo > widest[1] - widest[0]:
            widest = (lo, hi, p, k)
    res.update({"lo95": widest[0], "hi95": widest[1], "p_boot": widest[2], "interval_from": widest[3]})
    return res


# ---------------------------------------------------------------------------------------------------------- STEP 1
def step1_gaps(OUT):
    """STEP 1: natural-land (D48) corridor gaps for all seven indices, all four rings, from the raw Sentinel-2 sample exports."""
    ST = cfg.STATS
    POOL = {
        "0-50": "0-50",
        "50-100": "50-100",
        "100-150": "100-250",
        "150-200": "100-250",
        "200-250": "100-250",
        "250-300": "250-500",
        "300-350": "250-500",
        "350-400": "250-500",
        "400-450": "250-500",
        "450-500": "250-500",
        "500-1000": "500-1000",
    }
    gaps, comps, shares = [], [], []
    for y in range(2018, 2027):
        t0 = time.time()
        files = sorted(ST.glob(f"sample_v1_b50_per_image_{y}*.csv"))
        d = load_results(ST, "", files=files)  # project's own reader: tile repeats removed
        rings_seen = sorted(d["ring"].unique())
        d["ring"] = d["ring"].map(POOL)
        if d["ring"].isna().any():
            raise SystemExit(f"unexpected ring labels {rings_seen}")
        # natural share of each pooled ring (NDVI pixels, all passes of this spring)
        tot = d.groupby(["segment_id", "ring"])["NDVI_count"].sum()
        d["grp"] = d["landcover"].map(GRP)
        nat = d[d["landcover"].isin(NAT)]
        natsum = (
            nat.groupby(["segment_id", "ring", "grp"])["NDVI_count"].sum().unstack("grp").reindex(tot.index).fillna(0)
        )
        natsum["total"] = tot
        shares.append(natsum.reset_index().assign(year=y))
        # pool bands into rings, per natural class and pass
        key = ["segment_id", "ring", "landcover", "grp", "date", "orbit"]
        agg = (
            nat.assign(**{f"{i}_w": nat[f"{i}_mean"] * nat[f"{i}_count"] for i in IDX})
            .groupby(key)[[f"{i}_w" for i in IDX] + [f"{i}_count" for i in IDX]]
            .sum()
        )
        for i in IDX:
            agg[f"{i}_m"] = agg[f"{i}_w"] / agg[f"{i}_count"].where(agg[f"{i}_count"] > 0)
        agg = agg[[f"{i}_m" for i in IDX] + [f"{i}_count" for i in IDX]].reset_index()
        comp = agg[agg["ring"] == "500-1000"].drop(columns="ring")
        # comparison-ring natural level per pass (all natural classes pooled), median over passes
        cw = comp.assign(**{f"{i}_w": comp[f"{i}_m"].fillna(0) * comp[f"{i}_count"] for i in IDX}).groupby(
            ["segment_id", "date", "orbit"]
        )
        cl = pd.DataFrame(
            {i: cw[f"{i}_w"].sum() / cw[f"{i}_count"].sum().where(cw[f"{i}_count"].sum() >= 20) for i in IDX}
        )
        comps.append(cl.groupby(level="segment_id").median().assign(year=y).reset_index())
        for r in RINGS:
            a = (
                agg[agg["ring"] == r]
                .drop(columns="ring")
                .merge(comp, on=["segment_id", "landcover", "grp", "date", "orbit"], suffixes=("", "_c"))
            )
            for i in IDX:
                w = (
                    np.minimum(a[f"{i}_count"], a[f"{i}_count_c"])
                    .where(a[f"{i}_m"].notna() & a[f"{i}_m_c"].notna())
                    .fillna(0)
                )
                a[f"{i}_wd"] = w * (a[f"{i}_m"] - a[f"{i}_m_c"]).fillna(0)
                a[f"{i}_ww"] = w
            cols = [f"{i}_wd" for i in IDX] + [f"{i}_ww" for i in IDX]
            allnat = a.groupby(["segment_id", "date", "orbit"])[cols].sum().assign(grp="natural")
            bygrp = a.groupby(["segment_id", "grp", "date", "orbit"])[cols].sum().reset_index("grp")
            for part in (allnat, bygrp):
                for i in IDX:
                    v = (part[f"{i}_wd"] / part[f"{i}_ww"]).where(part[f"{i}_ww"] >= 20)
                    s = pd.DataFrame({"grp": part["grp"], "v": v}).dropna().reset_index()
                    g = s.groupby(["segment_id", "grp"])["v"]
                    gaps.append(
                        pd.DataFrame({"gap": g.median(), "passes": g.size()})
                        .reset_index()
                        .assign(year=y, ring=r, index=i)
                    )
        print(
            f"spring {y}: {len(files)} file(s), bands {len(rings_seen)}, natural rows {len(nat):,} of {len(d):,}, "
            f"{time.time() - t0:.0f}s",
            flush=True,
        )
        del d, nat, agg, comp
    gaps = pd.concat(gaps, ignore_index=True)
    comps = pd.concat(comps, ignore_index=True)
    shares = pd.concat(shares, ignore_index=True)
    gaps.to_parquet(OUT / "seg_spring_gaps_natural.parquet", index=False)
    comps.to_parquet(OUT / "seg_spring_comparison_level.parquet", index=False)
    shares.to_parquet(OUT / "seg_spring_natural_pixels.parquet", index=False)
    print(gaps.groupby(["ring", "grp", "index"]).size().unstack("index").to_string())


# ---------------------------------------------------------------------------------------------------------- STEP 2
def step2_spills(OUT):
    """STEP 2: spill E1 / late effect for all seven indices (Sentinel-2 natural-land spills of H2 v2 / H4), recomputed with the
    project's own spills.py functions; accepted only if NDVI, NDMI, NDRE and BSI reproduce the published values."""
    import spills as S

    R = cfg.R
    S.INDICES = IDX
    H2 = R / "h2_sentinel2_v2"
    pub_passes = pd.read_parquet(H2 / "site_passes.parquet")
    keep = set(pub_passes["site_id"])
    files, fixed = S.s2_files_and_fixed()
    parts = []
    for f in files:
        p, _ = S.site_passes(None, [f], keep)
        parts.append(p)
        S._RAW.clear()
    passes = pd.concat(parts, ignore_index=True)
    chk = pub_passes.merge(passes, on=["site_id", "date", "orbit"], suffixes=("_pub", ""))
    print(f"site passes: recomputed {len(passes):,}, published {len(pub_passes):,}, joined {len(chk):,}")
    for i in ["NDVI", "NDMI", "NDRE", "BSI"]:
        print(f"  {i}: max |recomputed - published| = {np.nanmax(np.abs(chk[i] - chk[i + '_pub'])):.2e}")
    passes.to_parquet(OUT / "spill_site_passes_7indices.parquet", index=False)
    m = pd.read_csv(H2 / "matches.csv")
    pop = pd.read_csv(H2 / "spills_population.csv", parse_dates=["date"]).set_index("spill_id")
    h4 = pd.read_csv(H4_TABLE)
    h4s = h4[(h4["sensor"] == "Sentinel-2")]
    by_site = {s: g.set_index(["date", "orbit"]) for s, g in passes.groupby("site_id")}
    rows, curves, site_change = [], [], []
    for spill_id, mine in m[m["kind"] == "same line"].groupby("spill_id"):
        site = f"{spill_id}_spill"
        date = pd.Timestamp(pop.loc[spill_id, "date"])
        same = mine["site_id"].tolist()
        fa = S.first_spring_after(date)
        for i in IDX:
            t = S.label(S.same_pass_springs(by_site, site, same, i), date)
            e1, e2 = S.calendar_effects(t, date)
            before = t.loc[t["status"] == "before", "d"].dropna()
            dd = t.set_index("year")["d"] if len(t) else pd.Series(dtype=float)
            late = (
                (np.mean([dd[fa + 1], dd[fa + 2]]) - before.mean())
                if (fa + 1 in dd.index and fa + 2 in dd.index and len(before))
                else np.nan
            )
            rows.append(
                {
                    "spill_id": spill_id,
                    "index": i,
                    "E1": e1,
                    "E2": e2,
                    "late": late,
                    "springs_before": len(before),
                    "spots": len(same),
                }
            )
            if len(before):
                for yr, v in dd.items():
                    k = yr - fa + 1
                    if yr >= fa:
                        curves.append(
                            {"spill_id": spill_id, "index": i, "spring_after": k, "change": v - before.mean()}
                        )
        # (b) each site's own change for the classifier: first calendar spring after minus mean of springs before
        for s_id, lab in [(site, 1)] + [(s, 0) for s in same]:
            if s_id not in by_site:
                continue
            g = by_site[s_id].groupby("year")[IDX].median()
            b, a = g[g.index < fa], g[g.index == fa]
            if (
                pd.Timestamp(f"{date.year}-05-01") >= date
            ):  # spill before/at the end of its own spring: that spring is not 'before'
                b = g[g.index < date.year]
            if len(b) and len(a):
                site_change.append(
                    {"spill_id": spill_id, "site_id": s_id, "spill": lab, **(a.iloc[0] - b.mean()).to_dict()}
                )
    eff = pd.DataFrame(rows)
    cur = pd.DataFrame(curves)
    sc = pd.DataFrame(site_change)
    pub = pd.read_csv(H2 / "effects.csv")
    c = pub.merge(eff, on=["spill_id", "index"], suffixes=("_pub", ""))
    for i in ["NDVI", "NDMI", "NDRE", "BSI"]:
        x = c[c["index"] == i]
        print(
            f"  E1 {i}: n published {x['E1_pub'].notna().sum()}, recomputed {x['E1'].notna().sum()}, "
            f"max diff {np.nanmax(np.abs(x['E1'] - x['E1_pub'])):.2e}; "
            f"E2 max diff {np.nanmax(np.abs(x['E2'] - x['E2_pub'])):.2e}"
        )
    lt = h4s.merge(eff[eff["index"] == "NDVI"], on="spill_id")
    print(
        f"  NDVI late vs H4 table: max diff {np.nanmax(np.abs(lt['late'] - lt['NDVI_late'])):.2e} (n {lt['late'].notna().sum()})"
    )
    eff.to_csv(OUT / "spill_effects_7indices.csv", index=False)
    cur.to_csv(OUT / "spill_recovery_long.csv", index=False)
    sc.to_csv(OUT / "spill_vs_spot_site_change.csv", index=False)
    print(eff.pivot(index="spill_id", columns="index", values="E1").round(4).to_string())
    print(f"site-change rows for (b): {len(sc)} ({sc['spill'].sum()} spill sites, {(sc['spill'] == 0).sum()} spots)")


# --------------------------------------------------------------------------------------------------------- STEP 3b
def step3_corridor_summary(OUT):
    """STEP 3b: corridor gap per index (natural land, D48) with D50 intervals; land-cover breakdown; distance profile; Holm."""
    seg = pd.read_parquet(cfg.AGENT / "segments.parquet", columns=SEG_COLS)
    gaps = pd.read_parquet(OUT / "seg_spring_gaps_natural.parquet")
    sh = pd.read_parquet(OUT / "seg_spring_natural_pixels.parquet")
    comp = pd.read_parquet(OUT / "seg_spring_comparison_level.parquet")
    # D48: ring and comparison ring at least half natural (NDVI pixels over all passes, all springs)
    s = sh.groupby(["segment_id", "ring"])[["forest", "shrub", "grassland", "total"]].sum()
    s["nat_share"] = (s["forest"] + s["shrub"] + s["grassland"]) / s["total"]
    ns = s["nat_share"].unstack("ring")
    print(
        f"segments in the exports: {len(ns):,}; 0-50 m band at least half natural: {(ns['0-50'] >= 0.5).sum():,}; "
        f"comparison ring at least half natural: {(ns['500-1000'] >= 0.5).sum():,}"
    )
    sv = gaps.groupby(["segment_id", "ring", "grp", "index"])["gap"].median().reset_index()  # median over springs
    sv["nat_ring"] = [ns.at[a, b] if a in ns.index else np.nan for a, b in zip(sv["segment_id"], sv["ring"])]
    sv["nat_comp"] = sv["segment_id"].map(ns["500-1000"])
    before = sv[(sv["grp"] == "natural") & (sv["index"] == "NDVI")].groupby("ring").size()
    sv = sv[(sv["nat_ring"] >= 0.5) & (sv["nat_comp"] >= 0.5)].merge(seg, on="segment_id")
    after = sv[(sv["grp"] == "natural") & (sv["index"] == "NDVI")].groupby("ring").size()
    print("segments with a natural-land NDVI gap, before / after the half-natural rule:")
    print(pd.DataFrame({"before": before, "after": after}).to_string())
    sv.to_parquet(OUT / "segment_gaps_natural.parquet", index=False)
    cl = comp.groupby("segment_id")[IDX].median()  # comparison-ring natural level, median over springs
    cl.to_csv(OUT / "segment_comparison_level.csv")
    codes, mults = bootstrap_draws(seg)
    print({k: int(v.max() + 1) for k, v in codes.items()}, "clusters")
    rows = []
    for (r, g, i), d in sv.groupby(["ring", "grp", "index"]):
        res = boot_summary(d["segment_id"], d["gap"], d["weight"], codes, mults, share_negative=True, per_cluster=True)
        rows.append({"ring": r, "landcover": g, "index": i, **res})
    t = pd.DataFrame(rows)
    # standardized gap: divided by the weighted SD (across segments) of the index's natural comparison-ring level
    w0 = seg.set_index("segment_id")["weight"]
    sd = {}
    for i in IDX:
        x = cl[i].dropna()
        ww = w0.reindex(x.index)
        m = np.average(x, weights=ww)
        sd[i] = float(np.sqrt(np.average((x - m) ** 2, weights=ww)))
    t["sd_comparison_level"] = t["index"].map(sd)
    for c in ["gap", "lo95", "hi95"]:
        t[f"{c}_std"] = t[c] / t["sd_comparison_level"]
    h = (t["ring"] == "0-50") & (t["landcover"] == "natural")
    t.loc[h, "p_holm"] = holm(t.loc[h, "p_boot"])
    t.to_csv(OUT / "corridor_gaps_by_index.csv", index=False)
    fmt = lambda x: f"{x:+.4f}"
    print(
        "\n0-50 m minus 500-1,000 m, natural land (D48), weighted median of segments, D50 interval (wider of permit / 25 km block):"
    )
    print(
        t[h]
        .assign(gap_ci=lambda x: [f"{fmt(a)} [{fmt(b)}, {fmt(c)}]" for a, b, c in zip(x.gap, x.lo95, x.hi95)])[
            [
                "index",
                "segments",
                "gap_ci",
                "interval_from",
                "p_boot",
                "p_holm",
                "share_negative",
                "gap_std",
                "lo95_std",
                "hi95_std",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )
    print("\nBy land cover (0-50 m):")
    lc = t[(t["ring"] == "0-50")].assign(
        c=lambda x: [f"{fmt(a)} [{fmt(b)}, {fmt(c)}] n={n}" for a, b, c, n in zip(x.gap, x.lo95, x.hi95, x.segments)]
    )
    print(lc.pivot(index="index", columns="landcover", values="c").reindex(IDX).to_string())
    print("\nDistance profile (natural land):")
    pr = t[t["landcover"] == "natural"].assign(
        c=lambda x: [f"{fmt(a)} [{fmt(b)}, {fmt(c)}]" for a, b, c in zip(x.gap, x.lo95, x.hi95)]
    )
    print(pr.pivot(index="index", columns="ring", values="c").reindex(IDX)[RINGS].to_string())
    print("\nweighted SD of comparison-ring level:", {k: round(v, 4) for k, v in sd.items()})


# ---------------------------------------------------------------------------------------------------------- STEP 4
def _inv(M):
    """np.linalg.inv, falling back to the minimum-norm generalized inverse when M is exactly singular. That happens for the
    covariate fit of the "late" effect: the nine spills with a late effect are all crude-oil spills, so the `crude` column
    equals the intercept. The logged run got a finite number out of that inversion (a rounding accident of its linear-algebra
    build; this environment raises "Singular matrix"), so the "late" covariate columns (slope_with_H4_covariates,
    p_hc3_with_covariates) are not reproducible to the saved digits. The generalized inverse gives the unique estimable
    slope. See RUN_ORDER.md, stage 4C."""
    try:
        return np.linalg.inv(M)
    except np.linalg.LinAlgError:
        return np.linalg.pinv(M)


def _ols_hc3(y, X):
    from scipy import stats

    X = np.column_stack([np.ones(len(y)), X])
    n, k = X.shape
    XtXi = _inv(X.T @ X)
    b = XtXi @ X.T @ y
    e = y - X @ b
    h = np.einsum("ij,jk,ik->i", X, XtXi, X)
    V = XtXi @ (X.T * (e / (1 - h)) ** 2) @ X @ XtXi
    se = np.sqrt(np.diag(V))
    df = n - k
    t = stats.t.ppf(0.975, df)
    return b[1], b[1] - t * se[1], b[1] + t * se[1], 2 * stats.t.sf(abs(b[1] / se[1]), df), df


def _perm_p(y, x, draws=9999, seed=SEED):
    r = np.random.default_rng(seed)
    xc = x - x.mean()
    obs = abs(xc @ (y - y.mean()))
    s = np.array([abs(r.permutation(xc) @ (y - y.mean())) for _ in range(draws)])
    return (1 + (s >= obs - 1e-15).sum()) / (draws + 1)


def step4_spill_slopes(OUT):
    """STEP 4: spill size regressions per index (Sentinel-2 natural-land spills, H4a set), Holm; Landsat replication; recovery."""
    from scipy import stats

    R = cfg.R
    h4 = pd.read_csv(H4_TABLE)
    s2 = h4[(h4["sensor"] == "Sentinel-2") & h4["in_H4a"]].set_index("spill_id")
    eff = pd.read_csv(OUT / "spill_effects_7indices.csv")
    print(
        f"Sentinel-2 H4a spills: {len(s2)} (S028 merged into S031 at 20 bbl; S001 has no first spring yet). "
        f"Ecoregions: {s2['ecoregion'].nunique()}"
    )
    rows = []
    # singular or saturated fits (a covariate fit on 9 spills) divide by zero by design: those cells come out NaN, as in the log
    with np.errstate(all="ignore"):
        for outcome in ["E1", "late", "E2"]:
            for i in IDX:
                e = eff[eff["index"] == i].set_index("spill_id")[outcome].reindex(s2.index)
                ok = e.notna()
                y = e[ok].to_numpy()
                x = s2.loc[ok, "log10_barrels"].to_numpy()
                if ok.sum() < 6:
                    rows.append({"outcome": outcome, "index": i, "n": int(ok.sum())})
                    continue
                b, lo, hi, p_hc3, df = _ols_hc3(y, x[:, None])
                cov = s2.loc[ok, ["crude", "excavation", "hand_m", "slope_deg"]].to_numpy(float)
                bc, loc, hic, pc, dfc = _ols_hc3(y, np.column_stack([x, cov]))
                rows.append(
                    {
                        "outcome": outcome,
                        "index": i,
                        "n": int(ok.sum()),
                        "slope": b,
                        "lo95": lo,
                        "hi95": hi,
                        "p_hc3": p_hc3,
                        "p_perm": _perm_p(y, x),
                        "slope_std": b / y.std(ddof=1),
                        "mean_change": y.mean(),
                        "slope_with_H4_covariates": bc,
                        "p_hc3_with_covariates": pc,
                        "spearman_rho": stats.spearmanr(x, y)[0],
                    }
                )
        t = pd.DataFrame(rows)
        for o in t["outcome"].unique():
            k = (t["outcome"] == o) & t["p_perm"].notna()
            t.loc[k, "p_holm"] = holm(t.loc[k, "p_perm"])
        # Landsat replication: H4a Landsat spills, the five Landsat indices, published h2_landsat_v2 effects
        ls = h4[(h4["sensor"] == "Landsat") & h4["in_H4a"]].set_index("spill_id")
        le = pd.read_csv(R / "h2_landsat_v2/effects.csv")
        lrows = []
        for i in ["NDVI", "NDMI", "SAVI", "MNDWI", "BSI"]:
            e = le[le["index"] == i].set_index("spill_id")["E1"].reindex(ls.index)
            ok = e.notna()
            y = e[ok].to_numpy()
            x = ls.loc[ok, "log10_barrels"].to_numpy()
            b, lo, hi, p, df = _ols_hc3(y, x[:, None])
            lrows.append(
                {
                    "outcome": "E1 (Landsat)",
                    "index": i,
                    "n": int(ok.sum()),
                    "slope": b,
                    "lo95": lo,
                    "hi95": hi,
                    "p_hc3": p,
                    "p_perm": _perm_p(y, x),
                }
            )
    lt = pd.DataFrame(lrows)
    lt["p_holm"] = holm(lt["p_perm"])
    allt = pd.concat([t, lt], ignore_index=True)
    allt.to_csv(OUT / "spill_size_slopes.csv", index=False)
    pd.set_option("display.width", 250)
    print(
        "\nSlope = change in the index per tenfold barrels (OLS, one row per spill). Interval: HC3 t. p: two-sided permutation (9,999). Holm across indices within each outcome."
    )
    print(
        allt[
            [
                "outcome",
                "index",
                "n",
                "slope",
                "lo95",
                "hi95",
                "p_hc3",
                "p_perm",
                "p_holm",
                "slope_std",
                "mean_change",
                "slope_with_H4_covariates",
                "p_hc3_with_covariates",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )
    # recovery curves
    cur = pd.read_csv(OUT / "spill_recovery_long.csv")
    cur = cur[cur["spill_id"].isin(s2.index)]
    rc = (
        cur[cur["spring_after"].between(1, 4)]
        .groupby(["index", "spring_after"])["change"]
        .agg(["size", "mean", "median"])
        .reset_index()
    )
    rc.to_csv(OUT / "spill_recovery_by_index.csv", index=False)
    print(
        "\nRecovery: the spill's BACI change (site minus its spots, minus the same before) at calendar springs +1..+4 after:"
    )
    print(
        rc.pivot(index="index", columns="spring_after", values=["size", "mean", "median"])
        .reindex(IDX)
        .round(4)
        .to_string()
    )
    # how alike the indices are at spills
    w = eff[eff["spill_id"].isin(s2.index)].pivot(index="spill_id", columns="index", values="E1")[IDX].dropna()
    print(f"\nSpearman correlation of spill E1 across indices (n = {len(w)} spills):")
    print(w.corr(method="spearman").round(2).to_string())
    w.corr(method="spearman").to_csv(OUT / "spill_E1_correlation_spearman.csv")


# --------------------------------------------------------------------------------------------------------- STEP 5a
def step5a_redundancy(OUT):
    """STEP 5a: how alike the indices' corridor gaps are (correlation; held-out R2 from the NDVI gap alone)."""
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import r2_score
    from sklearn.model_selection import GroupKFold

    seg = pd.read_parquet(cfg.AGENT / "segments.parquet", columns=["segment_id", "T4PERMIT"]).set_index("segment_id")
    sv = pd.read_parquet(OUT / "segment_gaps_natural.parquet")
    gap = (
        sv[(sv["ring"] == "0-50") & (sv["grp"] == "natural")]
        .pivot(index="segment_id", columns="index", values="gap")[IDX]
        .dropna()
    )
    print(f"segments with all seven natural-land 0-50 m gaps: {len(gap):,}")
    sp, pe = gap.corr(method="spearman"), gap.corr(method="pearson")
    sp.to_csv(OUT / "gap_correlation_spearman.csv")
    pe.to_csv(OUT / "gap_correlation_pearson.csv")
    print("Spearman correlation of segment gaps:")
    print(sp.round(2).to_string())
    print("Pearson:")
    print(pe.round(2).to_string())
    permit = seg["T4PERMIT"].astype(str).str.strip()
    permit = permit.where(~permit.isin(["", "None", "nan"]), "segment " + permit.index)
    groups = pd.factorize(permit.reindex(gap.index))[0]
    gkf = GroupKFold(n_splits=5)
    rows = []
    for i in IDX[1:]:
        y = gap[i]
        X = gap[["NDVI"]]
        pred = np.empty(len(y))
        for tr, te in gkf.split(X, y, groups):
            pred[te] = LinearRegression().fit(X.iloc[tr], y.iloc[tr]).predict(X.iloc[te])
        rows.append(
            {
                "index": i,
                "spearman_with_NDVI": sp.at["NDVI", i],
                "heldout_R2_from_NDVI_gap": r2_score(y, pred),
                "share_not_carried_by_NDVI": 1 - r2_score(y, pred),
            }
        )
    red = pd.DataFrame(rows)
    red.to_csv(OUT / "redundancy_with_NDVI.csv", index=False)
    print("\nEach index gap predicted from the NDVI gap alone (linear, 5-fold grouped by T-4 permit):")
    print(red.round(3).to_string(index=False))


# --------------------------------------------------------------------------------------------------------- STEP 5b
def step5b_ml_corridor(OUT):
    """STEP 5b: ML (a), what goes with the corridor gap; grouped 5-fold CV by T-4 permit; held-out permutation importance."""
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.inspection import permutation_importance
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import r2_score
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    warnings.filterwarnings("ignore", category=FutureWarning)
    A = cfg.AGENT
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
    gkf = GroupKFold(n_splits=5)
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
    X = F[num + cat].copy()
    for c in cat:
        X[c] = X[c].astype(str)
    print(
        f"ML (a): {len(X):,} segments, {len(set(groups))} permit groups, {len(num)} numeric + {len(cat)} categorical features; "
        f"missing (imputed in each training fold): {X[num].isna().sum()[lambda s: s > 0].to_dict()}"
    )
    pre_lin = ColumnTransformer(
        [
            ("n", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num),
            ("c", OneHotEncoder(handle_unknown="ignore"), cat),
        ]
    )
    pre_rf = ColumnTransformer(
        [("n", SimpleImputer(strategy="median"), num), ("c", OneHotEncoder(handle_unknown="ignore"), cat)]
    )
    z = (gap - gap.mean()) / gap.std()
    u, s_, vt = np.linalg.svd(z.to_numpy(), full_matrices=False)
    pc1 = pd.Series(u[:, 0] * s_[0], index=gap.index)
    load = pd.Series(vt[0], index=IDX)
    if load["NDVI"] < 0:
        pc1, load = -pc1, -load
    print(
        f"combined gap (PC1 of the seven standardized gaps): {s_[0] ** 2 / (s_**2).sum():.1%} of their variance; "
        f"loadings {load.round(2).to_dict()}"
    )
    scores, imps = [], []
    for name, y in [("NDVI gap", gap["NDVI"]), ("combined gap (PC1)", pc1)]:
        preds = {"mean baseline": np.empty(len(y))}
        for tr, te in gkf.split(X, y, groups):
            preds["mean baseline"][te] = y.iloc[tr].mean()
        models = {
            "linear regression": make_pipeline(pre_lin, LinearRegression()),
            "random forest": make_pipeline(
                pre_rf, RandomForestRegressor(n_estimators=500, min_samples_leaf=10, n_jobs=-1, random_state=SEED)
            ),
        }
        for mname, mdl in models.items():
            pred = np.empty(len(y))
            fold_imp = []
            for tr, te in gkf.split(X, y, groups):
                mdl.fit(X.iloc[tr], y.iloc[tr])
                pred[te] = mdl.predict(X.iloc[te])
                pi = permutation_importance(
                    mdl, X.iloc[te], y.iloc[te], n_repeats=20, random_state=SEED, scoring="r2", n_jobs=-1
                )
                fold_imp.append(pd.Series(pi.importances_mean, index=X.columns))
            preds[mname] = pred
            imp = pd.concat(fold_imp, axis=1)
            imps.append(
                pd.DataFrame(
                    {
                        "outcome": name,
                        "model": mname,
                        "feature": X.columns,
                        "importance_mean": imp.mean(axis=1).values,
                        "importance_min_fold": imp.min(axis=1).values,
                        "folds_positive": (imp > 0).sum(axis=1).values,
                    }
                )
            )
        for mname, pred in preds.items():
            fr = [r2_score(y.iloc[te], pred[te]) for _, te in gkf.split(X, y, groups)]
            scores.append(
                {
                    "task": "a",
                    "outcome": name,
                    "model": mname,
                    "heldout_R2": r2_score(y, pred),
                    "fold_min": min(fr),
                    "fold_max": max(fr),
                    "n": len(y),
                }
            )
    imps = pd.concat(imps, ignore_index=True)
    imps.to_csv(OUT / "ml_a_permutation_importance.csv", index=False)
    for (o, mname), d in imps.groupby(["outcome", "model"]):
        print(f"\nheld-out permutation importance (drop in R2), {o}, {mname}, top 8:")
        print(
            d.sort_values("importance_mean", ascending=False)
            .head(8)[["feature", "importance_mean", "importance_min_fold", "folds_positive"]]
            .round(4)
            .to_string(index=False)
        )
    st = pd.DataFrame(scores)
    st.to_csv(OUT / "ml_a_scores.csv", index=False)
    print("\nHeld-out scores (a):")
    print(st.round(4).to_string(index=False))


# --------------------------------------------------------------------------------------------------------- STEP 5c
def step5c_ml_spills(OUT):
    """STEP 5c: ML (b), spill site against its matched same-line spots, Sentinel-2 natural-land H4a spills; GroupKFold by permit."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.inspection import permutation_importance
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    A = cfg.AGENT
    sc = pd.read_csv(OUT / "spill_vs_spot_site_change.csv")
    h4 = pd.read_csv(H4_TABLE)
    keep_ids = set(h4.loc[(h4["sensor"] == "Sentinel-2") & h4["in_H4a"], "spill_id"])
    left = sorted(set(sc["spill_id"]) - keep_ids)
    n0 = len(sc)
    sc = sc[sc["spill_id"].isin(keep_ids)].dropna(subset=IDX).reset_index(drop=True)
    sl = pd.read_parquet(A / "spills.parquet", columns=["spill_id", "line_uid"]).merge(
        pd.read_parquet(A / "network_segments.parquet", columns=["line_uid", "T4PERMIT"]).drop_duplicates("line_uid"),
        on="line_uid",
        how="left",
    )
    pm = sl.set_index("spill_id")["T4PERMIT"]
    gb = pd.factorize(pd.Series([pm.get(s) if isinstance(pm.get(s), str) else "spill " + s for s in sc["spill_id"]]))[0]
    print(
        f"ML (b): {len(sc)} sites ({int(sc['spill'].sum())} spill sites, {int((sc['spill'] == 0).sum())} spots), "
        f"{sc['spill_id'].nunique()} spills, {len(set(gb))} permit groups; rows left out: {n0 - len(sc)} (spills {left})"
    )
    Xb, yb = sc[IDX], sc["spill"]
    gk = GroupKFold(n_splits=5)
    sid = sc["spill_id"].to_numpy()
    rng = np.random.default_rng(SEED)

    def lr():
        return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))

    models = {
        "logistic regression, 7 indices": (lr, IDX, 999),
        "logistic regression, NDVI only": (lr, ["NDVI"], 999),
        "random forest, 7 indices": (
            lambda: RandomForestClassifier(n_estimators=300, min_samples_leaf=3, random_state=SEED, n_jobs=-1),
            IDX,
            99,
        ),
    }

    def oof(make, cols, y, imp=False):
        p = np.empty(len(y))
        fi = []
        for tr, te in gk.split(Xb, y, gb):
            m = make().fit(Xb.iloc[tr][cols], y.iloc[tr])
            p[te] = m.predict_proba(Xb.iloc[te][cols])[:, 1]
            if imp:
                fi.append(
                    pd.Series(
                        permutation_importance(
                            m, Xb.iloc[te][cols], y.iloc[te], n_repeats=20, random_state=SEED, scoring="roc_auc"
                        ).importances_mean,
                        index=cols,
                    )
                )
        return p, (pd.concat(fi, axis=1).mean(axis=1) if imp else None)

    rows, imps = [], []
    for name, (make, cols, reps) in models.items():
        p, fi = oof(make, cols, yb, imp=len(cols) > 1)
        auc = roc_auc_score(yb, p)
        null = []
        for _ in range(reps):  # null: which site in each spill group is the spill, shuffled within the group
            yp = yb.to_numpy().copy()
            for s_id in np.unique(sid):
                ix = np.flatnonzero(sid == s_id)
                yp[ix] = rng.permutation(yp[ix])
            yp = pd.Series(yp)
            null.append(roc_auc_score(yp, oof(make, cols, yp)[0]))
        pv = (1 + (np.array(null) >= auc).sum()) / (reps + 1)
        rows.append(
            {
                "task": "b",
                "model": name,
                "heldout_AUC": auc,
                "baseline_AUC": 0.5,
                "null_AUC_median": float(np.median(null)),
                "perm_p": pv,
                "reps": reps,
                "n_sites": len(yb),
            }
        )
        if fi is not None:
            imps.append(pd.DataFrame({"model": name, "feature": cols, "importance_mean": fi.values}))
            print(
                f"  {name}: held-out permutation importance (drop in AUC): {fi.sort_values(ascending=False).round(3).to_dict()}"
            )
    st = pd.DataFrame(rows)
    st.to_csv(OUT / "ml_b_scores.csv", index=False)
    pd.concat(imps).to_csv(OUT / "ml_b_permutation_importance.csv", index=False)
    print("\nHeld-out scores (b):")
    print(st.round(3).to_string(index=False))
    print("\nMean change at spill sites vs spots (first spring after minus springs before):")
    print(sc.groupby("spill")[IDX].mean().round(4).to_string())


# ---------------------------------------------------------------------------------------------------------- STEP 6
def step6_figures(OUT):
    """STEP 6 and STEP 6b: the four slide figures (PNG, 200 dpi). Figure 1 is the redrawn version of 6b (the footnote of the
    first draft was cut off at the right edge); the first draft is not rebuilt."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    BLUE, ORANGE, INK, INK2, GRID, SURF = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
    rc6 = {
        "font.size": 12,
        "axes.edgecolor": INK2,
        "axes.labelcolor": INK,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": SURF,
        "axes.facecolor": SURF,
    }
    rc6b = {k: v for k, v in rc6.items() if k != "axes.labelcolor"}
    # 1. corridor gap by index, standardized, with D50 intervals (STEP 6b version)
    with plt.rc_context(rc6b):
        t = pd.read_csv(OUT / "corridor_gaps_by_index.csv")
        t = (
            t[(t["ring"] == "0-50") & (t["landcover"] == "natural")]
            .set_index("index")
            .reindex(IDX)
            .sort_values("gap_std")
        )
        fig, ax = plt.subplots(figsize=(9, 5.4))
        y = np.arange(len(t))
        ax.barh(y, t["gap_std"], height=0.55, color=BLUE, edgecolor=SURF, linewidth=2)
        ax.errorbar(
            t["gap_std"],
            y,
            xerr=[t["gap_std"] - t["lo95_std"], t["hi95_std"] - t["gap_std"]],
            fmt="none",
            ecolor=INK,
            elinewidth=1.5,
            capsize=4,
        )
        ax.axvline(0, color=INK2, lw=1)
        ax.set_yticks(y, [f"{i}  ({g:+.4f}{' nm' if i == 'S2REP' else ''})" for i, g in zip(t.index, t["gap"])])
        ax.set_xlabel("0-50 m strip minus 500-1,000 m ring, in SDs of the index across Texas")
        ax.set_title("Corridor gap by index, natural land (1,915 segments)", loc="left", color=INK)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        fig.text(
            0.02,
            0.02,
            "Bars: weighted median gap divided by the SD of the index on nearby land (MNDWI varies little, so its bar is tall).\n"
            "Lines: 95% interval, the wider of the T-4 permit and 25 km block bootstraps. Labels: gap in index units.\nFirst results, not findings.",
            fontsize=9,
            color=INK2,
            va="bottom",
        )
        fig.tight_layout(rect=(0, 0.11, 1, 1))
        fig.savefig(OUT / "fig1_corridor_gap_by_index.png", dpi=200)
        plt.close(fig)
    with plt.rc_context(rc6):
        # 2. spill change vs log10 barrels, four greenness and soil indices
        s2 = pd.read_csv(H4_TABLE)
        s2 = s2[(s2["sensor"] == "Sentinel-2") & s2["in_H4a"]][["spill_id", "log10_barrels"]]
        e = pd.read_csv(OUT / "spill_effects_7indices.csv").merge(s2, on="spill_id")
        sl = pd.read_csv(OUT / "spill_size_slopes.csv")
        sl = sl[sl["outcome"] == "E1"].set_index("index")
        show = sl.reindex(IDX).sort_values("p_perm").index[:4].tolist()
        fig, axs = plt.subplots(1, 4, figsize=(14, 4.2), sharex=True)
        for ax, i in zip(axs, show):
            d = e[e["index"] == i].dropna(subset=["E1"])
            r = sl.loc[i]
            ax.scatter(d["log10_barrels"], d["E1"], s=40, color=BLUE, edgecolor=SURF, linewidth=1.5, zorder=3)
            xx = np.linspace(0.6, 3.3, 50)
            b0 = d["E1"].mean() - r["slope"] * d["log10_barrels"].mean()
            ax.plot(xx, b0 + r["slope"] * xx, color=INK2, lw=2)
            ax.axhline(0, color=GRID, lw=1, zorder=1)
            ax.set_title(
                f"{i}: {r['slope']:+.3f} per 10x\n[{r['lo95']:+.3f}, {r['hi95']:+.3f}], Holm p {r['p_holm']:.2f}",
                loc="left",
                fontsize=11,
                color=INK,
            )
            ax.set_xticks([1, 2, 3], ["10", "100", "1,000"])
            ax.set_xlabel("barrels (log scale)")
        axs[0].set_ylabel("first spring after: spill minus spots,\nminus the same before")
        fig.suptitle(
            f"Spill change against spill size, Sentinel-2, natural land (n = {len(s2)} spills)",
            x=0.01,
            ha="left",
            color=INK,
        )
        fig.tight_layout()
        fig.savefig(OUT / "fig2_spill_change_vs_barrels.png", dpi=200)
        plt.close(fig)
        # 3. correlation heatmap of gaps (Spearman), diverging blue-gray-orange
        cm = LinearSegmentedColormap.from_list("div", [BLUE, "#f0efec", ORANGE])
        c = pd.read_csv(OUT / "gap_correlation_spearman.csv", index_col=0).loc[IDX, IDX]
        fig, ax = plt.subplots(figsize=(7.2, 6.2))
        im = ax.imshow(c.to_numpy(), cmap=cm, vmin=-1, vmax=1)
        ax.set_xticks(range(7), IDX, rotation=45, ha="right")
        ax.set_yticks(range(7), IDX)
        for a in range(7):
            for b in range(7):
                ax.text(b, a, f"{c.iat[a, b]:.2f}", ha="center", va="center", fontsize=10, color=INK)
        ax.spines[:].set_visible(False)
        ax.set_xticks(np.arange(-0.5, 7), minor=True)
        ax.set_yticks(np.arange(-0.5, 7), minor=True)
        ax.grid(which="minor", color=SURF, lw=2)
        ax.tick_params(which="minor", length=0)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Spearman correlation")
        ax.set_title("How alike are the corridor gaps? (1,915 segments)", loc="left", color=INK)
        fig.tight_layout()
        fig.savefig(OUT / "fig3_gap_correlation_heatmap.png", dpi=200)
        plt.close(fig)
        # 4. random-forest held-out permutation importance for the NDVI gap
        imp = pd.read_csv(OUT / "ml_a_permutation_importance.csv")
        imp = imp[(imp["outcome"] == "NDVI gap") & (imp["model"] == "random forest")]
        imp = imp.sort_values("importance_mean", ascending=False).head(10).iloc[::-1]
        nice = {
            "drought_spei90d": "drought (SPEI-90d)",
            "share_forest": "forest share of strip",
            "share_shrub": "shrub share of strip",
            "share_grassland": "grass share of strip",
            "diameter_in": "pipe diameter",
            "elevation_m": "elevation",
            "slope_deg": "terrain slope",
            "hand_m": "height above drainage",
            "water_share": "water share",
            "twi": "wetness index (TWI)",
            "soil_texture": "soil texture",
        }
        lab = [nice.get(f, f.replace("nearby_", "nearby ")) for f in imp["feature"]]
        sc = pd.read_csv(OUT / "ml_a_scores.csv").set_index(["outcome", "model"])
        fig, ax = plt.subplots(figsize=(8.5, 5))
        ax.barh(range(len(imp)), imp["importance_mean"], height=0.55, color=BLUE, edgecolor=SURF, linewidth=2)
        ax.set_yticks(range(len(imp)), lab)
        ax.set_xlabel("drop in held-out R2 when the feature is shuffled")
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        r2 = sc.loc[("NDVI gap", "random forest"), "heldout_R2"]
        r2l = sc.loc[("NDVI gap", "linear regression"), "heldout_R2"]
        ax.set_title(
            f"What goes with a larger NDVI gap? Random forest, held-out R2 {r2:.2f}\n(linear {r2l:.2f}, mean baseline 0.00; folds grouped by T-4 permit)",
            loc="left",
            fontsize=12,
            color=INK,
        )
        ax.text(
            0.0,
            -0.15,
            "Importance shows what the model leans on, not what causes the gap.",
            transform=ax.transAxes,
            fontsize=9,
            color=INK2,
            va="top",
        )
        fig.tight_layout()
        fig.savefig(OUT / "fig4_permutation_importance.png", dpi=200)
        plt.close(fig)
    print("figures:", sorted(p.name for p in OUT.glob("fig*.png")), "; spill panels:", show)


STEPS = [
    step1_gaps,
    step2_spills,
    step3_corridor_summary,
    step4_spill_slopes,
    step5a_redundancy,
    step5b_ml_corridor,
    step5c_ml_spills,
    step6_figures,
]

INPUTS = {
    "segments": cfg.AGENT / "segments.parquet",
    "spills": cfg.AGENT / "spills.parquet",
    "network_segments": cfg.AGENT / "network_segments.parquet",
    "drought": cfg.AGENT / "drought.parquet",
    "h2_site_passes": cfg.R / "h2_sentinel2_v2" / "site_passes.parquet",
    "h2_matches": cfg.R / "h2_sentinel2_v2" / "matches.csv",
    "h2_spills_population": cfg.R / "h2_sentinel2_v2" / "spills_population.csv",
    "h2_effects": cfg.R / "h2_sentinel2_v2" / "effects.csv",
    "h2_landsat_effects": cfg.R / "h2_landsat_v2" / "effects.csv",
}


def main(argv=None):
    global H4_TABLE
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=cfg.R / ORIGINAL, help=f"output folder (default results/{ORIGINAL})")
    ap.add_argument(
        "--overwrite-saved", action="store_true", help="write into a folder that holds the saved run_log.txt"
    )
    ap.add_argument(
        "--h4-table",
        type=Path,
        default=H4_TABLE,
        help="the H4 spill table (default results/h4/h4_spill_table.csv, see the note in the docstring)",
    )
    a = ap.parse_args(argv)
    H4_TABLE = a.h4_table
    out = a.out
    if (out / "run_log.txt").exists() and not a.overwrite_saved:
        raise SystemExit(
            f"{out} holds the saved results (run_log.txt). Name another folder with --out, or pass --overwrite-saved."
        )
    out.mkdir(parents=True, exist_ok=True)
    with logged_run(
        out,
        "run_log_indices_rebuild.txt",
        inputs={**INPUTS, "h4_spill_table": H4_TABLE},
        script=__file__,
        json_name="provenance_indices.json",
    ):
        for step in STEPS:
            print(f"==================== {step.__name__} ====================", flush=True)
            step(out)


if __name__ == "__main__":
    main()
