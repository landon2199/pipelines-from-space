"""What does the pipe carry? Products and operators (exploratory, Oct 25, 2026): section D of the exploration folder.

REBUILT Nov 27, 2026 from the code in outputs/results/exploration_2026-10-25/run_log_D.txt (the main run and the
robustness checks that followed it); exploratory. The logic and the seeds are the logged ones; nothing was improved. The two
logged blocks shared their set-up and both drew the same 2,000 + 2,000 resampling draws from seed 392, so the set-up and the
draws are made once here; the two copies of build() and diff() differed only in a guard for an empty comparison (the second
block never meets one), so one version of each is used.

What it asks
  Are segments of one product (commodity group) or one operator less green beside the pipe than all others, in the same
  ecoregion x land cover? The measure is each segment's "% less green" (-100 x its NDVI gap / the statewide comparison NDVI,
  gap after rule 1 as in ecoregion_bootstrap.data()); the estimate is group minus comparison, stratum by stratum (a stratum
  needs 5 km of corridor ground on each side), strata weighted by corridor km; + means the group is less green. Land cover is
  the class with the most ring pixels (3_segment_class.parquet); segments without a class are dropped.
  Schemes: ecoregion x land cover; + service; + status; + service + status; none (raw, one Texas-wide stratum).
  Comparisons: each commodity group against all others and the six pairings of the four large groups (all five schemes), and
  the 15 largest operators by corridor km against all others (ecoregion x land cover and raw). Intervals: the wider of a
  T-4 permit ("systems") and a 25 km block bootstrap, 2,000 draws each (seed 392, the same draws throughout); p = (1 + k) /
  (draws + 1), k = 2 x min(draws <= 0, draws >= 0); Holm over the 15 operators.
  Robustness (highly volatile liquid vs all others): without dated segments, without any system that has a dated segment,
  leaving out each of the 5 largest HVL systems and all 5 together.

Inputs (through common.config)
  every_pipeline_record/segment_spring.parquet (the cache; the script stops if analysis/every_pipeline_record.fresh() says it
  is stale, so load() can never rebuild it), strips.csv, headline_D50/sharing.csv and correlogram.csv,
  exploration_2026-10-12/3_segment_class.parquet, and the statewide segment GeoPackages (zones/statewide: commodity_group,
  OPER_NM, service, status, T4PERMIT). No Earth Engine and no network.

Outputs, in the folder named by --out: D_commodity.csv (the main rows plus the robustness rows, `check` column),
D_operators.csv, D_counts.csv, D_figure.png, plus run_log_D_rebuild.txt and provenance_D.json.

Usage: python analysis/exploration/d_products_operators.py [--out FOLDER]
The default folder is results/exploration_2026-10-25, the saved result; the script refuses to write there while the saved
run_log_D.txt is in it (the saved results are never overwritten by accident): name another folder with --out, or pass
--overwrite-saved on purpose.
Seeds: 392 (systems draws first, then block draws).
Run time: about 10 minutes (the draws dominate); peak memory about 2 GB.
"""

import argparse
import sys
import time
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import config as cfg  # noqa: E402
from common.provenance import logged_run  # noqa: E402
from common.stats import wmedian  # noqa: E402

ORIGINAL = "exploration_2026-10-25"
EPR_DIR = cfg.R / "every_pipeline_record"
INPUTS = {
    "segment_spring": EPR_DIR / "segment_spring.parquet",
    "strips": EPR_DIR / "strips.csv",
    "sharing": EPR_DIR / "headline_D50" / "sharing.csv",
    "correlogram": EPR_DIR / "headline_D50" / "correlogram.csv",
    "segment_class": cfg.R / "exploration_2026-10-12" / "3_segment_class.parquet",
}
DRAWS = 2000
BIG = ["Natural gas", "Crude oil", "Highly volatile liquid", "Refined product"]


def load_inputs():
    """Per-segment table (weights, % less green, ecoregion, commodity, operator, service, status, land cover) and the
    resampling draws for the two clusterings."""
    import pyogrio
    import every_pipeline_record as epr
    import ecoregion_bootstrap as eb

    path = epr.OUT / "segment_spring.parquet"
    if not epr.fresh(path):  # load() would rebuild it from the Earth Engine exports: never from here
        raise SystemExit(f"{path} is not fresh under the current pixel rule; refusing to let load() rebuild it.")
    d = epr.load()
    e = eb.data().set_index("segment_id")
    sh = eb.sharing().set_index("segment_id")
    ground_e = e["piece_m"] / sh["n_census"].reindex(e.index).fillna(1)
    base = wmedian(e["comp"].to_numpy(float), ground_e.to_numpy(float))
    seg = d["segment_id"]
    w = (d["piece_m"] / seg.map(sh["n_census"]).fillna(1)).to_numpy(float) / 1000
    pct = (-100 * seg.map(e["gap"]) / base).to_numpy(float)
    eco = d["ecoregion"].fillna("").to_numpy(str)
    codes = epr.permit_codes(d)
    print("baseline NDVI", round(base, 4), "segments", len(d))
    # attributes
    at = (
        pd.concat(
            [
                pyogrio.read_dataframe(
                    f,
                    layer="segments",
                    read_geometry=False,
                    columns=["segment_id", "commodity_group", "OPER_NM", "service", "status"],
                    where="has_comparison = 1",
                )
                for f in sorted(cfg.S.glob("[0-9][0-9]_*.gpkg"))
            ]
        )
        .drop_duplicates("segment_id")
        .set_index("segment_id")
    )
    com = seg.map(at["commodity_group"]).fillna("?").to_numpy(str)
    opr = seg.map(at["OPER_NM"]).fillna("?").astype(str).str.strip().to_numpy(str)
    svc = seg.map(at["service"]).fillna("?").to_numpy(str)
    sta = seg.map(at["status"]).fillna("?").to_numpy(str)
    # land cover: the class with the most ring pixels in each segment
    sc = pd.read_parquet(INPUTS["segment_class"])
    sc = sc.sort_values("ring_px", ascending=False).drop_duplicates("segment_id").set_index("segment_id")
    lc = seg.map(sc["landcover"]).to_numpy(float)
    lcs = np.where(np.isfinite(lc), lc.astype(object), "?").astype(str)
    valid = (w > 0) & (eco != "") & np.isfinite(pct) & np.isfinite(lc)
    print("rows with a % less green:", int(((w > 0) & (eco != "") & np.isfinite(pct)).sum()), "; also with a land cover class:", int(valid.sum()), "; km", round(w[valid].sum()))  # fmt: skip
    # clusters and draws (D50 rule)
    _, block_km = eb.block_size(pd.read_csv(eb.D50 / "correlogram.csv"))
    xy = np.column_stack([seg.map(sh["x"]).to_numpy(float), seg.map(sh["y"]).to_numpy(float)])
    blocks = eb.spatial_blocks(np.nan_to_num(xy), block_km)
    rng = np.random.default_rng(392)
    CL = {}
    for name, cl in [("systems", codes), ("blocks", blocks)]:
        k = cl.max() + 1
        CL[name] = (cl, [np.bincount(rng.integers(0, k, k), minlength=k) for _ in range(DRAWS)])
    print("block km", block_km, "systems", codes.max() + 1, "blocks", blocks.max() + 1)
    return SimpleNamespace(
        epr=epr, d=d, seg=seg, w=w, pct=pct, eco=eco, codes=codes, com=com, opr=opr, svc=svc, sta=sta, lc=lc, lcs=lcs,
        valid=valid, CL=CL, base=base,
    )  # fmt: skip


def cat(*a):
    out = a[0].astype(str)
    for x in a[1:]:
        out = np.char.add(np.char.add(out, "|"), np.asarray(x).astype(str))
    return out


def build(c, G, H, strata, valid):
    """Per stratum, the group (G) and comparison (H) positions in value order, if both have 5 km or more."""
    pct, w = c.pct, c.w
    o = np.flatnonzero(valid & (G | H))
    o = o[np.argsort(pct[o], kind="stable")]
    g = G[o]
    wo = w[o]
    names, inv = np.unique(strata[o], return_inverse=True)
    by = np.argsort(inv, kind="stable")
    edges = np.searchsorted(inv[by], np.arange(len(names) + 1))
    A, B, kms = [], [], []
    for i in range(len(names)):
        m = by[edges[i] : edges[i + 1]]
        a, b = m[g[m]], m[~g[m]]
        if wo[a].sum() >= 5 and wo[b].sum() >= 5:
            A.append(o[a])
            B.append(o[b])
            kms.append(wo[m].sum())
    if not A:
        return None

    def side(L):
        rows = np.concatenate(L)
        ends = np.cumsum([len(x) for x in L])
        return rows, ends - np.array([len(x) for x in L]), ends

    return side(A), side(B), np.array(kms)


def med(c, side, mw):
    rows, st, en = side
    cum = np.cumsum(mw[rows])
    base_ = np.where(st > 0, cum[np.maximum(st - 1, 0)], 0.0)
    tot = cum[en - 1] - base_
    pos = np.clip(np.searchsorted(cum, base_ + tot / 2), st, en - 1)
    v = c.pct[rows[pos]]
    v[tot <= 0] = np.nan
    return v


def diff(c, b, mw):
    if b is None:
        return np.nan
    x, y = med(c, b[0], mw), med(c, b[1], mw)
    ok = np.isfinite(x) & np.isfinite(y)
    return float((b[2][ok] * (x - y)[ok]).sum() / b[2][ok].sum()) if ok.any() else np.nan


def holm(p):
    p = np.asarray(p, float)
    n = len(p)
    order = np.argsort(p)
    adj = np.empty(n)
    run = 0
    for r, i in enumerate(order):
        run = max(run, (n - r) * p[i])
        adj[i] = min(1, run)
    return adj


def ci(x):
    return (np.nanquantile(x, 0.025), np.nanquantile(x, 0.975)) if np.isfinite(x).sum() > 20 else (np.nan, np.nan)


def pval(x, e0):
    x = x[np.isfinite(x)]
    if len(x) == 0 or not np.isfinite(e0):
        return np.nan
    k = 2 * min((x <= 0).sum(), (x >= 0).sum())
    return min(1.0, (1 + k) / (len(x) + 1))


# ------------------------------------------------------------------------------------------------------------- main run
def step1_main(out, c):
    """Main run: counts, commodity and operator comparisons, figure; writes D_commodity.csv (main rows only, as first
    written), D_operators.csv, D_counts.csv, D_figure.png."""
    w, valid, codes, com, opr, d, CL = c.w, c.valid, c.codes, c.com, c.opr, c.d, c.CL
    SCHEMES = {
        "ecoregion x land cover": cat(c.eco, c.lcs),
        "+ service": cat(c.eco, c.lcs, c.svc),
        "+ status": cat(c.eco, c.lcs, c.sta),
        "+ service + status": cat(c.eco, c.lcs, c.svc, c.sta),
        "none (raw)": np.full(len(d), "Texas"),
    }
    # ---- comparisons ----
    comps = []  # (kind, label, scheme, G, H)
    for sname in SCHEMES:
        for cc in sorted(set(com[valid])):
            comps.append(("commodity", f"{cc} vs all other commodities", sname, com == cc, com != cc))
        for i, a_ in enumerate(BIG):
            for b_ in BIG[i + 1 :]:
                comps.append(("commodity", f"{a_} vs {b_}", sname, com == a_, com == b_))
    km_by_op = pd.Series(w[valid]).groupby(opr[valid]).sum().sort_values(ascending=False)
    top = list(km_by_op.index[:15])
    for o_ in top:
        for sname in ["ecoregion x land cover", "none (raw)"]:
            comps.append(("operator", o_, sname, opr == o_, opr != o_))
    print("comparisons:", len(comps), "; top operators by km:", [(o_, round(km_by_op[o_])) for o_ in top])
    B_ = [build(c, G, H, SCHEMES[s], valid) for _, _, s, G, H in comps]
    # commodity "Other" group has few km; builds returning None give NaN
    est = np.array([diff(c, b, w) for b in B_])
    print("point estimates done")
    dr = {}
    for name, (cl, mult) in CL.items():
        res_ = np.full((len(comps), DRAWS), np.nan)
        t0 = time.time()
        for j, mu in enumerate(mult):
            mw = w * mu[cl]
            for i, b in enumerate(B_):
                if b is not None and comps[i][2] != "none (raw)" or (b is not None and comps[i][0] == "operator"):
                    res_[i, j] = diff(c, b, mw)
            if j % 250 == 0:
                print(name, "draw", j, "of", DRAWS, round(time.time() - t0), "s", flush=True)
        dr[name] = res_
    rows = []
    for i, (kind, label, sname, G, H) in enumerate(comps):
        ls, hs = ci(dr["systems"][i])
        lb, hb = ci(dr["blocks"][i])
        wide = "systems" if (hs - ls) >= (hb - lb) or not np.isfinite(hb - lb) else "blocks"
        lo, hi = (ls, hs) if wide == "systems" else (lb, hb)
        b = B_[i]
        rows.append(
            dict(
                kind=kind, comparison=label, strata=sname, estimate=est[i], lo95=lo, hi95=hi, interval_from=wide,
                lo95_systems=ls, hi95_systems=hs, lo95_blocks=lb, hi95_blocks=hb,
                p_systems=pval(dr["systems"][i], est[i]), p_blocks=pval(dr["blocks"][i], est[i]),
                n_strata=0 if b is None else len(b[2]), km_compared=0 if b is None else float(b[2].sum()),
                group_segments=int((G & valid).sum()), group_km=float(w[G & valid].sum()),
                group_systems=len(set(codes[G & valid])),
            )
        )  # fmt: skip
    res = pd.DataFrame(rows)
    cm = res[res.kind == "commodity"].copy()
    raw = cm[cm.strata == "none (raw)"].set_index("comparison")["estimate"]
    cm["raw_estimate"] = cm["comparison"].map(raw)
    cm = cm[cm.strata != "none (raw)"]
    cm.drop(columns="kind").to_csv(out / "D_commodity.csv", index=False)
    op = res[res.kind == "operator"]
    r_ = op[op.strata == "none (raw)"].set_index("comparison")
    s_ = op[op.strata != "none (raw)"].set_index("comparison")
    o = s_.copy()
    o["raw_estimate"] = r_["estimate"]
    o["raw_lo95_systems"] = r_["lo95_systems"]
    o["raw_hi95_systems"] = r_["hi95_systems"]
    o = o.reset_index().rename(columns={"comparison": "operator"}).drop(columns=["kind", "strata"])
    wide_p = np.where(
        o["interval_from"] == "systems", o["p_systems"], o["p_blocks"]
    )  # the clustering with the wider interval
    o["p_wider"] = wide_p
    o["holm_p_wider"] = holm(wide_p)
    o["holm_p_systems"] = holm(o["p_systems"])
    o["holm_p_blocks"] = holm(o["p_blocks"])
    o["survives_holm_wider"] = o["holm_p_wider"] < 0.05
    o["survives_holm_systems"] = o["holm_p_systems"] < 0.05
    o["survives_holm_blocks"] = o["holm_p_blocks"] < 0.05
    o.to_csv(out / "D_operators.csv", index=False)
    # counts
    cnt = []
    for cc in sorted(set(com[valid])):
        m = valid & (com == cc)
        cnt.append(dict(kind="commodity", name=cc, segments=int(m.sum()), km=w[m].sum(), systems=len(set(codes[m])), operators=len(set(opr[m]))))  # fmt: skip
    for o_ in top:
        m = valid & (opr == o_)
        cnt.append(dict(kind="operator (top 15 by km)", name=o_, segments=int(m.sum()), km=w[m].sum(), systems=len(set(codes[m])), operators=1))  # fmt: skip
    cnt.append(dict(kind="all", name="all segments with a land cover class", segments=int(valid.sum()), km=w[valid].sum(), systems=len(set(codes[valid])), operators=len(set(opr[valid]))))  # fmt: skip
    cnt = pd.DataFrame(cnt)
    cnt.to_csv(out / "D_counts.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.max_rows", 200)
    print("\nCOUNTS\n" + cnt.round(0).to_string())
    c1 = cm[cm.strata == "ecoregion x land cover"]
    print("\nCOMMODITY (points of % less green, group minus comparison; + = group less green) with raw\n" + c1[["comparison", "estimate", "lo95", "hi95", "interval_from", "raw_estimate", "n_strata", "km_compared"]].round(2).to_string())  # fmt: skip
    print("\nCOMMODITY with service / status strata\n" + cm[cm.strata != "ecoregion x land cover"][["comparison", "strata", "estimate", "lo95", "hi95", "n_strata", "km_compared"]].round(2).to_string())  # fmt: skip
    print("\nOPERATORS\n" + o[["operator", "raw_estimate", "estimate", "lo95_systems", "hi95_systems", "lo95_blocks", "hi95_blocks", "p_systems", "p_blocks", "holm_p_wider", "survives_holm_wider", "survives_holm_systems", "survives_holm_blocks"]].round(3).to_string())  # fmt: skip
    kmw = km_by_op[top].to_numpy()

    def wsd(x):
        m = np.average(x, weights=kmw)
        return float(np.sqrt(np.average((x - m) ** 2, weights=kmw)))

    print(f"\nOperator spread (km-weighted SD across the 15, points): raw {wsd(o['raw_estimate'].to_numpy()):.2f}, stratified {wsd(o['estimate'].to_numpy()):.2f}; correlation raw vs stratified {np.corrcoef(o['raw_estimate'], o['estimate'])[0, 1]:.2f}")  # fmt: skip
    # figure
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(13, 6.5), gridspec_kw={"width_ratios": [1, 1.2]})
    cc = c1[c1.comparison.str.endswith("all other commodities")].copy()
    cc["lab"] = cc.comparison.str.replace(" vs all other commodities", "")
    cc = cc.sort_values("estimate")
    for a_, (df, lab) in zip(ax, [(cc, "lab"), (o.sort_values("estimate"), "operator")]):
        y = np.arange(len(df))
        a_.errorbar(
            df.estimate,
            y,
            xerr=[df.estimate - df.lo95, df.hi95 - df.estimate],
            fmt="o",
            color="#1f4e79",
            ecolor="#1f4e79",
            capsize=3,
        )
        a_.axvline(0, color="grey", lw=1)
        a_.set_yticks(y)
        a_.set_yticklabels([str(t)[:34] for t in df[lab]], fontsize=8)
        a_.set_xlabel(
            "Points of % less green: group minus all others, same ecoregion x land cover\n(+ = less green beside the pipe)"
        )
    ax[0].set_title("By product (95% interval, wider of systems / 25 km blocks)", fontsize=10)
    ax[1].set_title("15 largest operators by corridor km (same intervals)", fontsize=10)
    ax[1].scatter(
        o.sort_values("estimate").raw_estimate,
        np.arange(len(o)),
        marker="x",
        color="#999999",
        label="raw (no like-with-like)",
        zorder=3,
    )
    ax[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out / "D_figure.png", dpi=150)
    print("done")


# --------------------------------------------------------------------------------------------------------- robustness
def step2_robustness(out, c):
    """Robustness checks (newness, concentration) for highly volatile liquid vs all others; appends the check rows to
    D_commodity.csv (read back from the file the main run wrote, as the log did)."""
    w, codes, com, CL = c.w, c.codes, c.com, c.CL
    strata = cat(c.eco, c.lcs)
    valid0 = c.valid
    dated = c.seg.map(pd.read_csv(c.epr.OUT / "strips.csv").set_index("segment_id")["appeared"]).notna().to_numpy()
    new_sys = np.isin(codes, np.unique(codes[dated]))
    print("dated segments", int(dated.sum()), "; HVL dated", int((dated & (com == "Highly volatile liquid") & valid0).sum()), "; systems with any dated segment", len(np.unique(codes[dated])), "; HVL segments in such systems", int((new_sys & (com == "Highly volatile liquid") & valid0).sum()))  # fmt: skip
    G = com == "Highly volatile liquid"
    H = ~G
    hv = valid0 & G
    km_sys = pd.Series(w[hv]).groupby(codes[hv]).sum().sort_values(ascending=False)
    top5 = list(km_sys.index[:5])
    print(
        "top 5 HVL systems by corridor km:",
        [(int(s), round(km_sys[s])) for s in top5],
        "of",
        round(w[hv].sum()),
        "km HVL",
    )
    checks = {
        "base (all)": valid0,
        "a: no dated segments": valid0 & ~dated,
        "b: no system with any dated segment": valid0 & ~new_sys,
    }
    for i, s in enumerate(top5):
        checks[f"leave out system #{i + 1} ({km_sys[s]:.0f} km)"] = valid0 & (codes != s)
    checks["leave out top 5 systems together"] = valid0 & ~np.isin(codes, top5)
    rows = []
    for lab, v in checks.items():
        b = build(c, G, H, strata, v)
        est = diff(c, b, w)
        q = {}
        for name, (cl, mult) in CL.items():
            dd = np.array([diff(c, b, w * mu[cl]) for mu in mult])
            q[name] = np.nanquantile(dd, [0.025, 0.975])
        wide = "systems" if q["systems"][1] - q["systems"][0] >= q["blocks"][1] - q["blocks"][0] else "blocks"
        r = dict(
            check=lab, comparison="Highly volatile liquid vs all other commodities", strata="ecoregion x land cover",
            estimate=est, lo95=q[wide][0], hi95=q[wide][1], interval_from=wide, lo95_systems=q["systems"][0],
            hi95_systems=q["systems"][1], lo95_blocks=q["blocks"][0], hi95_blocks=q["blocks"][1], n_strata=len(b[2]),
            km_compared=float(b[2].sum()), group_segments=int((v & G).sum()), group_km=float(w[v & G].sum()),
            group_systems=len(set(codes[v & G])),
        )  # fmt: skip
        rows.append(r)
        print(f"{lab}: {est:+.2f} [{r['lo95']:.2f}, {r['hi95']:.2f}] from {wide}; HVL {r['group_segments']} seg, {r['group_km']:.0f} km, {r['group_systems']} systems")  # fmt: skip
    cm = pd.read_csv(out / "D_commodity.csv")
    if "check" not in cm.columns:
        cm.insert(0, "check", "main")
    cm = cm[cm["check"] == "main"]
    pd.concat([cm, pd.DataFrame(rows)], ignore_index=True).to_csv(out / "D_commodity.csv", index=False)
    print("done checks")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=cfg.R / ORIGINAL, help=f"output folder (default results/{ORIGINAL})")
    ap.add_argument(
        "--overwrite-saved", action="store_true", help="write into a folder that holds the saved run_log_D.txt"
    )
    a = ap.parse_args(argv)
    out = a.out
    if (out / "run_log_D.txt").exists() and not a.overwrite_saved:
        raise SystemExit(
            f"{out} holds the saved results (run_log_D.txt). Name another folder with --out, or pass --overwrite-saved."
        )
    out.mkdir(parents=True, exist_ok=True)
    warnings.simplefilter("ignore")
    with logged_run(out, "run_log_D_rebuild.txt", inputs=INPUTS, script=__file__, json_name="provenance_D.json"):
        c = load_inputs()
        print("==================== step1_main ====================", flush=True)
        step1_main(out, c)
        print("==================== step2_robustness ====================", flush=True)
        step2_robustness(out, c)


if __name__ == "__main__":
    main()
