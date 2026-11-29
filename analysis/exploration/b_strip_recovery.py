"""How long does a new pipeline strip last? (exploratory, Oct 25, 2026): section B of the exploration folder.

REBUILT Nov 27, 2026 from the code in outputs/results/exploration_2026-10-25/run_log_B.txt (STEP 4, STEP 5a, STEP 5b and
the redrawn figure of STEP 5c); exploratory. The logic and the seeds are the logged ones; nothing was improved. STEP 3b of
that log printed the point Kaplan-Meier curves that STEP 4 repeats with intervals (it wrote no file), and the STEP 3 attempt
that failed on a pandas method name is not rebuilt. The figure of STEP 5a was drawn again by STEP 5c with more room between
the end labels (gap 3.2 -> 4.8 points); only the STEP 5c figure is drawn here.

What it asks
  Rule 1 (analysis/every_pipeline_record.py) dates the spring a strip appeared on a segment (strips.csv, `appeared`, after
  the crop filter: 10,566 segments). From then on, how many springs until the segment has regained half of its lost
  greenness (NDVI on the Sentinel-2 scale; Kaplan-Meier, weighted by km of corridor ground; an event needs that spring and
  the next measured spring past the line)? Three definitions of "back": "half" (half of the drop back), "pre_spread" (within
  the segment's own pre-strip spread) and "comparison" (back to the comparison ring, -0.01).
  Placebos: P1 = segments with no strip and not mostly crops, dated at their largest one-spring drop; P2 = the same pool
  dated at the rule-1 split that failed the thresholds (largest_drop_spring). Each placebo is reweighted to the real strips
  by land cover x ecoregion group x appearance spring x drop quintile ("matched") and also kept raw.
  Two datings: rule 1 (looks at the whole record) and "first 3 springs" (the earliest split that passes the rule-1
  thresholds using only the 3 springs after it; recovery measured from spring 3 on).
  Intervals: the wider of a T-4 permit ("systems") and a 25 km block bootstrap, 2,000 draws each, seed 392. STEP 5b is a side
  check (grassland minus shrubland at spring 10, three definitions, 200 draws each, printed only).

Inputs (through common.config)
  every_pipeline_record/segment_spring.parquet (the cache; the script stops if analysis/every_pipeline_record.fresh() says it
  is stale, so it can never rebuild it), strips.csv, headline_D50/sharing.csv and correlogram.csv,
  exploration_2026-10-12/3_segment_class.parquet, landsat_scaling/fit.csv and map_conversion/by_region_spring.csv (read by
  every_pipeline_record on import and by on_s2_scale). No Earth Engine and no network.

Outputs, in the folder named by --out: B_recovery_curves.csv, B_by_group.csv (medians tidied as in STEP 5a), B_placebo.csv,
B_recovery.png, plus run_log_B_rebuild.txt and provenance_B.json. The hazard-by-spring table, the 2018 sensor-switch check
and the STEP 5b side check are printed into the run log only (as in the saved log).

Usage: python analysis/exploration/b_strip_recovery.py [--out FOLDER]
The default folder is results/exploration_2026-10-25, the saved result; the script refuses to write there while the saved
run_log_B.txt is in it (the saved results are never overwritten by accident): name another folder with --out, or pass
--overwrite-saved on purpose.
Seeds: 392 (both clusterings draw from one generator, systems first, then blocks).
Run time: about 10 minutes; peak memory a few GB (the segment x spring matrix is 296,191 x 19).
"""

import argparse
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import config as cfg  # noqa: E402
from common.provenance import logged_run  # noqa: E402

ORIGINAL = "exploration_2026-10-25"
EPR_DIR = cfg.R / "every_pipeline_record"
INPUTS = {
    "segment_spring": EPR_DIR / "segment_spring.parquet",
    "strips": EPR_DIR / "strips.csv",
    "sharing": EPR_DIR / "headline_D50" / "sharing.csv",
    "correlogram": EPR_DIR / "headline_D50" / "correlogram.csv",
    "segment_class": cfg.R / "exploration_2026-10-12" / "3_segment_class.parquet",
}
K = 16
LC = {
    52: "Shrubland", 71: "Grassland", 81: "Pasture and hay", 41: "Forest", 42: "Forest", 43: "Forest",
    90: "Wetland", 95: "Wetland", 21: "Developed", 22: "Developed", 23: "Developed", 24: "Developed",
}  # fmt: skip


def load_data():
    """The segment x spring NDVI matrix on the Sentinel-2 scale, the rule-1 dates, the placebo dates, the first-3-springs
    dating, the weights and the clustering (systems and 25 km blocks)."""
    import every_pipeline_record as epr
    import ecoregion_bootstrap as eb
    import data_rules

    path = epr.OUT / "segment_spring.parquet"
    if not epr.fresh(path):  # load() would rebuild it from the Earth Engine exports: never from here
        raise SystemExit(f"{path} is not fresh under the current pixel rule; refusing to let load() rebuild it.")
    c = SimpleNamespace(epr=epr, eb=eb)
    c.YEARS = epr.YEARS
    d = pd.read_parquet(path)
    m = epr.on_s2_scale(d)
    st = pd.read_csv(EPR_DIR / "strips.csv").set_index("segment_id").reindex(d.segment_id)
    sh = pd.read_csv(eb.D50 / "sharing.csv").set_index("segment_id").reindex(d.segment_id)
    w = (d.piece_m.to_numpy(float) / sh.n_census.fillna(1).to_numpy(float)) / 1000
    fin = np.isfinite(m)
    n, T = m.shape
    cl = pd.read_parquet(INPUTS["segment_class"])
    dom = cl.sort_values("ring_px").drop_duplicates("segment_id", keep="last").set_index("segment_id").landcover
    lc = d.segment_id.map(dom).map(LC).fillna("Other").to_numpy(str)
    real = st.appeared.notna().to_numpy()
    eco_raw = d.ecoregion.fillna("?").to_numpy(str)
    big = pd.Series(eco_raw[real]).value_counts()
    big = set(big[big >= 400].index)
    eco = np.where(np.isin(eco_raw, list(big)), eco_raw, "Other ecoregions")
    t_real = np.where(real, np.searchsorted(c.YEARS, st.appeared.fillna(2008).to_numpy()), -1)
    nb = np.cumsum(fin, 1) - fin
    na = fin[:, ::-1].cumsum(1)[:, ::-1]
    step = np.full_like(m, np.nan)
    prev = np.where(fin[:, 0], m[:, 0], np.nan)
    for j in range(1, T):
        step[:, j] = m[:, j] - prev
        prev = np.where(fin[:, j], m[:, j], prev)
    step_ok = np.where(fin & (nb >= 3) & (na >= 3), step, np.inf)
    t_p1 = np.argmin(step_ok, 1)
    has_p1 = np.isfinite(step_ok[np.arange(n), t_p1])
    notcrop = ~st.mostly_crops.fillna(True).to_numpy(bool)
    pool = (~real) & notcrop
    p1 = pool & has_p1
    t_p2 = np.where(
        st.largest_drop_spring.notna(), np.searchsorted(c.YEARS, st.largest_drop_spring.fillna(2008).to_numpy()), -1
    )
    p2 = pool & (t_p2 > 0)
    # first-3-springs dating: earliest split j with >=3 measured springs before and springs j..j+2 measured, passing the rule-1 thresholds
    t_on = np.full(n, -1)
    for j in range(3, T - 2):
        bef = np.where(np.arange(T)[None, :] < j, m, np.nan)
        mb = np.nanmedian(bef, 1)
        aft = m[:, j : j + 3]
        ma = np.median(aft, 1)
        res = np.hstack([bef - mb[:, None], aft - ma[:, None]])
        spr = 1.4826 * np.nanmedian(np.abs(res), 1)
        dr = ma - mb
        hit = (nb[:, j] >= data_rules.SIDE) & np.isfinite(aft).all(1) & (dr <= epr.DROP) & (spr > 0) & (dr / spr <= data_rules.SPREADS) & (mb > epr.NO_STRIP)  # fmt: skip
        t_on = np.where((t_on < 0) & hit & notcrop, j, t_on)
    on = t_on > 0
    c.__dict__.update(
        d=d, m=m, st=st, sh=sh, w=w, fin=fin, n=n, T=T, lc=lc, real=real, eco_raw=eco_raw, eco=eco, t_real=t_real,
        t_p1=t_p1, p1=p1, t_p2=t_p2, p2=p2, t_on=t_on, on=on,
    )  # fmt: skip
    c.codes = epr.permit_codes(d)
    _, c.block_km = eb.block_size(pd.read_csv(eb.D50 / "correlogram.csv"))
    c.xy = np.nan_to_num(np.column_stack([sh.x.to_numpy(float), sh.y.to_numpy(float)]))
    return c


def cluster_draws(c, draws):
    """Multinomial-style resampling counts for whole T-4 systems and for 25 km blocks (systems first, then blocks)."""
    rng = np.random.default_rng(392)
    CL = {}
    for name, cl in [("systems", c.codes), ("blocks", c.eb.spatial_blocks(c.xy, c.block_km))]:
        k = cl.max() + 1
        CL[name] = (cl, np.array([np.bincount(rng.integers(0, k, k), minlength=k) for _ in range(draws)], float))
    return CL


def events(c, sel, t0, defn, placebo=False):
    """One row per segment that starts below its line: spring since the split when the line is regained (or censored)."""
    m, fin, T = c.m, c.fin, c.T
    idx = np.flatnonzero(sel)
    x = m[idx]
    f = fin[idx]
    j0 = t0[idx]
    L = len(idx)
    cols = np.arange(T)[None, :]
    before = np.where(cols < j0[:, None], x, np.nan)
    pre = np.nanmedian(before, 1)
    spread = 1.4826 * np.nanmedian(np.abs(before - pre[:, None]), 1)
    g0 = x[np.arange(L), j0]
    drop = pre - g0
    thr = pre - drop / 2 if defn == "half" else (pre - spread if defn == "pre_spread" else np.full(L, -0.01))
    start = (g0 < thr) & (drop > 0)
    if placebo:
        start &= pre > c.epr.NO_STRIP
    good = (x >= thr[:, None]) & f
    nxt = np.zeros_like(good)
    hn = np.zeros_like(f)
    ng = np.zeros(L, bool)
    seen = np.zeros(L, bool)
    for j in range(T - 1, -1, -1):
        nxt[:, j] = ng
        hn[:, j] = seen
        ng = np.where(f[:, j], good[:, j], ng)
        seen = seen | f[:, j]
    conf = good & nxt & (cols > j0[:, None])
    obs = f & hn & (cols > j0[:, None])
    event = conf.any(1)
    time = np.where(event, conf.argmax(1), np.where(obs.any(1), T - 1 - obs[:, ::-1].argmax(1), -1)) - j0
    k = start & (time >= 1)
    return pd.DataFrame({"i": idx[k], "t0": j0[k], "drop": drop[k], "time": time[k], "event": event[k]})


def curves(CL, ev, wt, landmark=0):
    """Point KM and per-draw KM for each clustering. landmark=L: only those still at risk at spring L, hazards from L on."""
    keep = (ev.time >= max(landmark, 1)).to_numpy()
    ev = ev[keep]
    ww = wt[keep]
    t, e = ev.time.to_numpy(), ev.event.to_numpy()

    def mats(cl):
        kk = cl.max() + 1
        ci = cl[ev.i.to_numpy()]
        E = np.zeros((kk, K))
        C = np.zeros((kk, K))
        np.add.at(E, (ci[e], t[e]), ww[e])
        np.add.at(C, (ci[~e], t[~e]), ww[~e])
        return E, C

    def surv(Ev, Cv):
        nr = (Ev + Cv)[..., ::-1].cumsum(-1)[..., ::-1]
        h = np.divide(Ev, nr, out=np.zeros_like(Ev), where=nr > 0)
        h[..., : max(landmark, 1)] = 0
        return np.cumprod(1 - h, -1), nr

    S, nr = surv(np.bincount(t[e], ww[e], K), np.bincount(t[~e], ww[~e], K))
    boots = {}
    for name, (cl, MU) in CL.items():
        E, C = mats(cl)
        boots[name] = surv(MU @ E, MU @ C)[0]
    return S, nr, boots, len(ev), ww.sum()


def match_w(c, evr, evp):
    """Placebo weights scaled so each cell (land cover x ecoregion group x appearance spring x drop quintile) carries the
    km of the real strips."""
    q = np.quantile(evr["drop"], [0.2, 0.4, 0.6, 0.8])

    def key(ev):
        return (
            pd.Series(c.lc[ev.i])
            + "|"
            + pd.Series(c.eco[ev.i])
            + "|"
            + ev.t0.astype(str).values
            + "|"
            + pd.Series(np.searchsorted(q, ev["drop"])).astype(str)
        )

    kr, kp = key(evr), key(evp)
    Wr = pd.Series(c.w[evr.i]).groupby(kr.values).sum()
    Wp = pd.Series(c.w[evp.i]).groupby(kp.values).sum()
    f = kp.map(Wr / Wp).fillna(0).to_numpy()
    unmatched = 1 - Wr[Wr.index.isin(Wp.index)].sum() / Wr.sum()
    return c.w[evp.i] * f, unmatched


def stats(S):
    med = next((q for q in range(1, K) if S[q] <= 0.5), np.inf)
    return med, 1 - S[5], 1 - S[10]


def bstats(Sb):
    med = np.where((Sb <= 0.5).any(1), (Sb <= 0.5).argmax(1), np.inf).astype(float)
    return med, 1 - Sb[:, 5], 1 - Sb[:, 10]


def wider(vals_by):
    """Plan D50: each clustering gives its 2.5-97.5 percentiles; report the wider."""
    out = {nm: np.quantile(v, [0.025, 0.975]) for nm, v in vals_by.items()}
    wid = {nm: (iv[1] - iv[0]) if np.isfinite(iv[1] - iv[0]) else np.inf for nm, iv in out.items()}
    nm = max(wid, key=wid.get)
    return out[nm][0], out[nm][1], nm


def fmt(x):
    return "not reached by 15" if np.isinf(x) else f"{x:.0f}"


# ---------------------------------------------------------------------------------------------------------- STEP 4
def step4_recovery(out, c):
    """STEP 4: everything with intervals (2,000 draws each clustering), placebos, the first-3-springs check, the 2018
    check; writes B_recovery_curves.csv, B_by_group.csv, B_placebo.csv."""
    DRAWS = 2000
    YEARS, w, n, real = c.YEARS, c.w, c.n, c.real
    lc, eco = c.lc, c.eco
    print("real strips by ecoregion:", pd.Series(c.eco_raw[real]).value_counts().to_dict())
    on, t_on = c.on, c.t_on
    print(f"first-3-springs dating: {on.sum():,} segments ({w[on].sum():,.0f} km); of rule-1 strips also dated this way: {(on & real).sum():,}; same spring: {(on & real & (t_on == c.t_real)).sum():,}")  # fmt: skip
    CL = cluster_draws(c, DRAWS)
    print("block km:", c.block_km, " clusters:", {k_: v[0].max() + 1 for k_, v in CL.items()})
    groups = [("All strips", np.ones(n, bool), "all")] + [
        (g, lc == g, "land cover") for g in ["Shrubland", "Forest", "Grassland", "Developed", "Wetland", "Pasture and hay", "Other"]
    ] + [(g, eco == g, "ecoregion") for g in sorted(set(eco[real]))]  # fmt: skip
    rows_c, rows_g, rows_p = [], [], []
    for defn in ["half", "pre_spread", "comparison"]:
        for dating, sel_r, t_r, landmark in [("rule 1", real, c.t_real, 0), ("first 3 springs", on, t_on, 3)]:
            evr = events(c, sel_r, t_r, defn)
            evp1 = events(c, c.p1 & ~sel_r, c.t_p1, defn, True)
            evp2 = events(c, c.p2 & ~sel_r, c.t_p2, defn, True)
            if landmark:
                evr, evp1, evp2 = [e_[e_.time >= landmark].reset_index(drop=True) for e_ in (evr, evp1, evp2)]
            wp1, um1 = match_w(c, evr, evp1)
            wp2, um2 = match_w(c, evr, evp2)
            gl = groups[:1] if (dating == "first 3 springs" and defn != "half") else groups
            for gname, gsel, gkind in gl:
                res = {}
                for setname, ev, wt in [
                    ("strips", evr, w[evr.i]),
                    ("placebo P1 matched", evp1, wp1),
                    ("placebo P1 raw", evp1, w[evp1.i]),
                    ("placebo P2 matched", evp2, wp2),
                    ("placebo P2 raw", evp2, w[evp2.i]),
                ]:
                    if gname != "All strips" and (setname.endswith("raw") or setname.startswith("placebo P2")):
                        continue
                    keep = gsel[ev.i.to_numpy()] & (wt > 0)
                    S, nr, boots, cnt, km_ = curves(CL, ev[keep].reset_index(drop=True), wt[keep], landmark)
                    res[setname] = (S, boots, cnt, km_)
                    lo_hi = {nm: np.quantile(b, [0.025, 0.975], axis=0) for nm, b in boots.items()}
                    for kq in range(max(landmark, 1) - 1, K):
                        wid = max(lo_hi, key=lambda nm: lo_hi[nm][1, kq] - lo_hi[nm][0, kq])
                        rows_c.append(
                            dict(
                                definition=defn, dating=dating, group=gname, group_kind=gkind, set=setname, springs_since=kq,
                                still_visible=S[kq], recovered=1 - S[kq], recovered_lo95=1 - lo_hi[wid][1, kq],
                                recovered_hi95=1 - lo_hi[wid][0, kq], at_risk_km=nr[kq], interval_from=wid,
                            )
                        )  # fmt: skip
                if res["strips"][2] < 30:
                    continue
                S, boots, cnt, km_ = res["strips"]
                med, r5, r10 = stats(S)
                bm, b5, b10 = (dict(zip(boots, z)) for z in zip(*[bstats(b) for b in boots.values()]))
                Sp, bootp, cntp, kmp = res["placebo P1 matched"]
                pm, p5, p10 = stats(Sp)
                pbm, pb5, pb10 = (dict(zip(bootp, z)) for z in zip(*[bstats(b) for b in bootp.values()]))
                n5 = wider({k_: b5[k_] - pb5[k_] for k_ in b5})
                n10 = wider({k_: b10[k_] - pb10[k_] for k_ in b10})
                rows_g.append(
                    dict(
                        definition=defn, dating=dating, landmark_spring=landmark, group=gname, group_kind=gkind, strips=cnt,
                        strip_km=round(km_, 1), median_springs=fmt(med), median_lo95=fmt(wider(bm)[0]),
                        median_hi95=fmt(wider(bm)[1]), recovered_5=r5, rec5_lo95=wider(b5)[0], rec5_hi95=wider(b5)[1],
                        recovered_10=r10, rec10_lo95=wider(b10)[0], rec10_hi95=wider(b10)[1],
                        placebo_median_springs=fmt(pm), placebo_recovered_5=p5, placebo_recovered_10=p10, net_5=r5 - p5,
                        net5_lo95=n5[0], net5_hi95=n5[1], net_10=r10 - p10, net10_lo95=n10[0], net10_hi95=n10[1],
                        interval_from=wider(b10)[2], draws=DRAWS,
                    )
                )  # fmt: skip
                if gname == "All strips":
                    for setname in [s for s in res if s.startswith("placebo")]:
                        Sx, bx, cx, kx = res[setname]
                        xm, x5, x10 = stats(Sx)
                        xbm, xb5, xb10 = (dict(zip(bx, z)) for z in zip(*[bstats(b) for b in bx.values()]))
                        nd5 = wider({k_: b5[k_] - xb5[k_] for k_ in b5})
                        nd10 = wider({k_: b10[k_] - xb10[k_] for k_ in b10})
                        rows_p.append(
                            dict(
                                definition=defn, dating=dating, landmark_spring=landmark, placebo=setname, placebo_segments=cx,
                                unmatched_real_km_share=(um1 if "P1" in setname else um2) if "matched" in setname else np.nan,
                                placebo_median_springs=fmt(xm), placebo_recovered_2=1 - Sx[2], placebo_recovered_5=x5,
                                placebo_recovered_10=x10, strips_recovered_5=r5, strips_recovered_10=r10, net_5=r5 - x5,
                                net5_lo95=nd5[0], net5_hi95=nd5[1], net_10=r10 - x10, net10_lo95=nd10[0], net10_hi95=nd10[1],
                                draws=DRAWS,
                            )
                        )  # fmt: skip
                print(f"{defn:10s} {dating:15s} {gname:28s} n={cnt:6,} med={fmt(med):>17s} rec5={r5:.2f} [{wider(b5)[0]:.2f},{wider(b5)[1]:.2f}] rec10={r10:.2f} [{wider(b10)[0]:.2f},{wider(b10)[1]:.2f}]  placebo rec5={p5:.2f} rec10={p10:.2f}  net10={r10 - p10:+.2f} [{n10[0]:+.2f},{n10[1]:+.2f}]", flush=True)  # fmt: skip
    pd.DataFrame(rows_c).to_csv(out / "B_recovery_curves.csv", index=False)
    pd.DataFrame(rows_g).to_csv(out / "B_by_group.csv", index=False)
    p = pd.DataFrame(rows_p)
    p.to_csv(out / "B_placebo.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(p.round(3).to_string())
    evr = events(c, real, c.t_real, "half")
    evp1 = events(c, c.p1, c.t_p1, "half", True)
    wp1, _ = match_w(c, evr, evp1)

    def hazard_by_year(ev, wt):
        yrs = YEARS[ev.t0.to_numpy()]
        ends = yrs + ev.time.to_numpy()
        out_ = {}
        for y in range(2012, 2026):
            at = (yrs < y) & (ends >= y)
            out_[y] = wt[at & ev.event.to_numpy() & (ends == y)].sum() / max(wt[at].sum(), 1e-9)
        return pd.Series(out_)

    hz = pd.DataFrame({"strips": hazard_by_year(evr, w[evr.i]), "placebo_P1_matched": hazard_by_year(evp1, wp1)})
    print("share of still-visible km that recovered in each spring (primary definition):")
    print(hz.round(3).to_string())
    for lab, yy in [
        ("dated 2011-2013, springs 1-4 all Landsat", (2011, 2013)),
        ("dated 2018-2022, springs 1-4 all Sentinel-2", (2018, 2022)),
    ]:
        ap = c.st.appeared.fillna(0).to_numpy()
        sel = real & (ap >= yy[0]) & (ap <= yy[1])
        ev = events(c, sel, c.t_real, "half")
        S = curves(CL, ev, w[ev.i])[0]
        evq = events(c, c.p1 & (YEARS[c.t_p1] >= yy[0]) & (YEARS[c.t_p1] <= yy[1]), c.t_p1, "half", True)
        Sq = curves(CL, evq, w[evq.i])[0]
        print(f"{lab}: strips recovered by spring 4 = {1 - S[4]:.3f} (n={len(ev):,}); placebo P1 raw = {1 - Sq[4]:.3f}")


# --------------------------------------------------------------------------------------------------------- STEP 5a, 5c
def step5a_figure(out):
    """STEP 5a: tidy the median columns of B_by_group.csv (a bootstrap median that never reached 50% came out blank), then
    draw B_recovery.png with the end-label gap of STEP 5c (4.8 points)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    g = pd.read_csv(out / "B_by_group.csv")
    for col in ["median_springs", "median_lo95", "median_hi95", "placebo_median_springs"]:
        g[col] = g[col].apply(
            lambda v: (
                "not reached by 15"
                if (pd.isna(v) or str(v) in ("nan", "inf"))
                else str(int(float(v)))
                if str(v).replace(".0", "").isdigit()
                else v
            )
        )
    g.to_csv(out / "B_by_group.csv", index=False)
    p = pd.read_csv(out / "B_placebo.csv")
    p["placebo_median_springs"] = p["placebo_median_springs"].astype(str)
    cv = pd.read_csv(out / "B_recovery_curves.csv")
    cv = cv[cv.definition == "half"]
    COL = {"Grassland": "#2a78d6", "Shrubland": "#eb6834", "Forest": "#1baf7a", "Developed": "#6250d6"}
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), sharey=True)
    for ax, dating, title, lm in [
        (axes[0], "rule 1", "Strips dated by rule 1 (uses the whole record)", 1),
        (axes[1], "first 3 springs", "Check: strips dated from 3 springs only,\nstill visible at spring 3", 3),
    ]:
        cc = cv[cv.dating == dating]

        def line(group, sset):
            x = cc[(cc.group == group) & (cc.set == sset)].sort_values("springs_since")
            return x[x.springs_since >= lm - 1]

        pl = line("All strips", "placebo P1 matched")
        ax.plot(pl.springs_since, 100 * pl.recovered, color="#8a8984", lw=2, ls="--")
        ax.fill_between(
            pl.springs_since, 100 * pl.recovered_lo95, 100 * pl.recovered_hi95, color="#8a8984", alpha=0.15, lw=0
        )
        ax.text(
            pl.springs_since.iloc[-1] + 0.2,
            100 * pl.recovered.iloc[-1],
            "Chance dips,\nno new strip",
            color="#52514e",
            va="center",
            fontsize=10,
        )
        for grp, col in COL.items():
            x = line(grp, "strips")
            ax.plot(x.springs_since, 100 * x.recovered, color=col, lw=2)
        a = line("All strips", "strips")
        ax.plot(a.springs_since, 100 * a.recovered, color="#0b0b0b", lw=2.5)
        ax.fill_between(
            a.springs_since, 100 * a.recovered_lo95, 100 * a.recovered_hi95, color="#0b0b0b", alpha=0.12, lw=0
        )
        ends = [(grp, 100 * line(grp, "strips").recovered.iloc[-1], col) for grp, col in COL.items()] + [
            ("All new strips", 100 * a.recovered.iloc[-1], "#0b0b0b")
        ]
        ends.sort(key=lambda e: e[1])
        ys = []
        for nm, y, col in ends:
            y = max(y, ys[-1] + 4.8) if ys else y
            ys.append(y)
            ax.text(15.2, y, nm, color="#0b0b0b", fontsize=10, va="center")
            ax.plot([14.9, 15.1], [y, y], color=col, lw=3)
        ax.axhline(50, color="#c3c2b7", lw=1, zorder=0)
        ax.set_title(title, fontsize=12, loc="left")
        ax.set_xlim(0, 15)
        ax.set_ylim(0, 100)
        ax.set_xlabel("Springs since the strip appeared", fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e6e5e0", lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=10)
    axes[0].set_ylabel("Share of strips that got back half\nof their lost greenness (%)", fontsize=11)
    fig.suptitle(
        "New pipeline strips stay visible far longer than chance dips in greenness",
        fontsize=14,
        x=0.01,
        ha="left",
        y=0.99,
    )
    fig.text(
        0.01,
        0.01,
        "Texas Railroad Commission pipelines, 1 km segments, springs 2008-2026 (NDVI beside the pipe minus a ring 500-1,000 m away). Weighted by km of corridor ground.\n"
        "Kaplan-Meier: strips first seen late are followed only to 2026. Shading: 95% interval, wider of pipeline-system and 25 km block resampling (2,000 draws). "
        "Chance dips: segments with no strip,\ndated at their largest one-spring drop, matched to the strips on land cover, ecoregion, spring and size of drop.",
        fontsize=8.5,
        color="#52514e",
        va="bottom",
    )
    fig.subplots_adjust(left=0.08, right=0.88, top=0.86, bottom=0.22, wspace=0.32)
    fig.savefig(out / "B_recovery.png", dpi=200)
    print("figure written")
    print(g[(g.definition == "half") & (g.group_kind != "ecoregion")][["dating", "group", "strips", "median_springs", "median_lo95", "median_hi95", "recovered_5", "recovered_10", "rec10_lo95", "rec10_hi95", "net_10", "net10_lo95", "net10_hi95"]].round(3).to_string())  # fmt: skip


# ---------------------------------------------------------------------------------------------------------- STEP 5b
def events_late(c, sel, t0, defn):
    """STEP 5b's events(): the same table, no placebo rule, and only segments still at risk at spring 3."""
    m, fin, T = c.m, c.fin, c.T
    idx = np.flatnonzero(sel)
    x = m[idx]
    f = fin[idx]
    j0 = t0[idx]
    L = len(idx)
    cols = np.arange(T)[None, :]
    before = np.where(cols < j0[:, None], x, np.nan)
    pre = np.nanmedian(before, 1)
    spread = 1.4826 * np.nanmedian(np.abs(before - pre[:, None]), 1)
    g0 = x[np.arange(L), j0]
    drop = pre - g0
    thr = pre - drop / 2 if defn == "half" else (pre - spread if defn == "pre_spread" else np.full(L, -0.01))
    start = (g0 < thr) & (drop > 0)
    good = (x >= thr[:, None]) & f
    nxt = np.zeros_like(good)
    hn = np.zeros_like(f)
    ng = np.zeros(L, bool)
    seen = np.zeros(L, bool)
    for j in range(T - 1, -1, -1):
        nxt[:, j] = ng
        hn[:, j] = seen
        ng = np.where(f[:, j], good[:, j], ng)
        seen = seen | f[:, j]
    conf = good & nxt & (cols > j0[:, None])
    obs = f & hn & (cols > j0[:, None])
    event = conf.any(1)
    time = np.where(event, conf.argmax(1), np.where(obs.any(1), T - 1 - obs[:, ::-1].argmax(1), -1)) - j0
    k = start & (time >= 3)
    return pd.DataFrame({"i": idx[k], "time": time[k], "event": event[k]})


def step5b_grass_vs_shrub(c):
    """STEP 5b: side check, grassland minus shrubland at spring 10 under all three definitions (first-3-springs dating),
    200 draws per clustering. Printed only."""
    n, T, w, lc = c.n, c.T, c.w, c.lc
    CL = cluster_draws(c, 200)

    def rec10(ev, sel_mask):
        ev = ev[sel_mask[ev.i.to_numpy()]]
        t, e, ww = ev.time.to_numpy(), ev.event.to_numpy(), w[ev.i.to_numpy()]
        out = {}
        for name, (cl, MU) in [("point", (np.zeros(n, int), np.ones((1, 1))))] + list(CL.items()):
            kk = cl.max() + 1
            ci = cl[ev.i.to_numpy()]
            E = np.zeros((kk, K))
            C = np.zeros((kk, K))
            np.add.at(E, (ci[e], t[e]), ww[e])
            np.add.at(C, (ci[~e], t[~e]), ww[~e])
            Ev, Cv = MU @ E, MU @ C
            nr = (Ev + Cv)[..., ::-1].cumsum(-1)[..., ::-1]
            h = np.divide(Ev, nr, out=np.zeros_like(Ev), where=nr > 0)
            h[..., :3] = 0
            out[name] = 1 - np.cumprod(1 - h, -1)[:, 10]
        return out

    for defn in ["half", "pre_spread", "comparison"]:
        ev = events_late(c, c.on, c.t_on, defn)
        G, S = rec10(ev, lc == "Grassland"), rec10(ev, lc == "Shrubland")
        diffs = {nm: G[nm] - S[nm] for nm in CL}
        iv = {nm: np.quantile(v, [0.025, 0.975]) for nm, v in diffs.items()}
        nm = max(iv, key=lambda q: iv[q][1] - iv[q][0])
        print(f"{defn:10s} recovered by spring 10 (first-3-springs dating, from spring 3): grassland {G['point'][0]:.3f}, shrubland {S['point'][0]:.3f}, difference {G['point'][0] - S['point'][0]:+.3f} [{iv[nm][0]:+.3f}, {iv[nm][1]:+.3f}] ({nm}, 200 draws)")  # fmt: skip


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=cfg.R / ORIGINAL, help=f"output folder (default results/{ORIGINAL})")
    ap.add_argument(
        "--overwrite-saved", action="store_true", help="write into a folder that holds the saved run_log_B.txt"
    )
    a = ap.parse_args(argv)
    out = a.out
    if (out / "run_log_B.txt").exists() and not a.overwrite_saved:
        raise SystemExit(
            f"{out} holds the saved results (run_log_B.txt). Name another folder with --out, or pass --overwrite-saved."
        )
    out.mkdir(parents=True, exist_ok=True)
    warnings.simplefilter("ignore")
    with logged_run(out, "run_log_B_rebuild.txt", inputs=INPUTS, script=__file__, json_name="provenance_B.json"):
        c = load_data()
        print("==================== step4_recovery ====================", flush=True)
        step4_recovery(out, c)
        print("==================== step5a_figure ====================", flush=True)
        step5a_figure(out)
        print("==================== step5b_grass_vs_shrub ====================", flush=True)
        step5b_grass_vs_shrub(c)


if __name__ == "__main__":
    main()
