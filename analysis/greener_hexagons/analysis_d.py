"""Step D of greener_hexagons.py: hexagon covariates, tests with 95% intervals, figure. Reads the caches A-C.
Intervals: spatial block bootstrap, 50 km x 50 km blocks of hexagons resampled with replacement (B draws), so
neighbouring hexagons, which are not independent, move together. Associations only, not causes.
"""

import json
import warnings
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

matplotlib.use("Agg")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import config  # noqa: E402

P = config.P
DB = P / "Project database" / "Group10_pipeline_project.gpkg"
OUT = config.R / "greener_hexagons_2026-11-22"
AGENT = P / "outputs" / "agent" / "segments.parquet"
YEARS = list(range(2018, 2027))
B = 1000
BLOCK_M = 50_000
RNG = np.random.default_rng(20261122)
GRP = ["dev_open", "built", "barren", "forest", "shrub", "grass", "pasture", "crops", "wetland", "water", "other"]
HOUSTON = (-95.3698, 29.7604)


def wmedian(v, w):
    o = np.argsort(v)
    c = np.cumsum(w[o])
    return float(v[o][np.searchsorted(c, c[-1] / 2)])


def hex_table():
    hx = gpd.read_file(DB, layer="hexagons_10km", engine="pyogrio").reset_index(names="hex")
    s = pd.read_parquet(OUT / "seg_hex.parquet")
    lc = pd.read_parquet(OUT / "seg_lc.parquet")
    s = s.merge(lc, on="segment_id", how="left")
    s["gw"] = s["length_m"] * s["ground_weight"].fillna(1)
    s["gwt"] = s["ground_weight"].fillna(1)
    s["ndmi_gap"] = s[[f"m{y}" for y in YEARS]].median(axis=1)
    s["comp_ndvi"] = s[[f"c{y}" for y in YEARS]].median(axis=1)
    rows = []
    for h, g in s.groupby("hex"):
        gw, gwt = g["gw"].to_numpy(), g["gwt"].to_numpy()
        r = {"hex": h}
        e = g.groupby("ecoregion")["gw"].sum()
        r["ecoregion"] = e.idxmax()
        for side, pre in (("ring", "rc_"), ("comp", "cc_")):
            cnt = np.array([(g.get(pre + k, 0) * gwt).sum() for k in GRP])
            for k, c in zip(GRP, cnt):
                r[f"{side}_{k}"] = c / cnt.sum() if cnt.sum() else np.nan
        wt = np.array([(g.get("wt_" + k, 0) * gwt).sum() for k in GRP])
        num = np.array([(g.get("num_" + k, 0) * gwt).sum() for k in GRP])
        for k, w_, n_ in zip(GRP, wt, num):
            r[f"match_{k}"] = w_ / wt.sum() if wt.sum() else np.nan  # share of matched pixels in this class
            r[f"gapc_{k}"] = n_ / w_ if w_ > 0 else np.nan  # pooled like-for-like gap in the class
            r[f"contrib_{k}"] = n_ / wt.sum() if wt.sum() else np.nan  # its part of the pooled gap
        ok = g["ndmi_gap"].notna().to_numpy()
        r["ndmi_gap"] = wmedian(g["ndmi_gap"].to_numpy()[ok], gw[ok]) if ok.sum() >= 5 else np.nan
        ok = g["comp_ndvi"].notna().to_numpy()
        r["comp_ndvi"] = wmedian(g["comp_ndvi"].to_numpy()[ok], gw[ok]) if ok.sum() >= 5 else np.nan
        L = g["length_m"].to_numpy()
        r["shared_share"] = float((g["shared"].fillna(0) * L).sum() / L.sum())
        r["new_strip_share"] = float((g["strip_appeared"].notna() * L).sum() / L.sum())
        d = g["diameter_in"].to_numpy(float)
        okd = np.isfinite(d)
        r["diameter_in"] = wmedian(d[okd], L[okd]) if okd.sum() else np.nan
        r["gas_share"] = float((g["commodity"].astype(str).str.contains("GAS", case=False) * L).sum() / L.sum())
        r["springs_greener"] = 0
        r["springs_measured"] = 0
        for y in YEARS:
            v = g[f"pct_less_{y}"].to_numpy(float)
            okv = np.isfinite(v)
            if okv.sum() >= 5:
                m = wmedian(v[okv], gw[okv])
                r[f"hx_{y}"] = m
                c = g[f"c{y}"].to_numpy(float)
                okc = np.isfinite(c)
                r[f"hc_{y}"] = wmedian(c[okc], gw[okc]) if okc.sum() >= 5 else np.nan
                r["springs_measured"] += 1
                r["springs_greener"] += int(m < 0)
        rows.append(r)
    t = hx.merge(pd.DataFrame(rows), on="hex", how="left")
    ppt = pd.read_csv(OUT / "C_prism_ppt_normal.csv")
    t = t.merge(ppt, on="hex", how="left")
    cen = t.geometry.centroid
    t["bx"], t["by"] = (cen.x // BLOCK_M).astype(int), (cen.y // BLOCK_M).astype(int)
    ll = gpd.GeoSeries(cen, crs=t.crs).to_crs(4326)
    t["lon"], t["lat"] = ll.x, ll.y
    hou = gpd.GeoSeries(gpd.points_from_xy([HOUSTON[0]], [HOUSTON[1]]), crs=4326).to_crs(t.crs).iloc[0]
    t["dist_houston_km"] = cen.distance(hou) / 1000
    t["greener"] = (t["pct_less"] < 0).astype(int)
    t["ring_open"] = t["ring_grass"] + t["ring_pasture"]
    t["ring_developed"] = t["ring_dev_open"] + t["ring_built"]
    t["comp_developed"] = t["comp_dev_open"] + t["comp_built"]
    t["ring_minus_comp_forest"] = t["ring_forest"] - t["comp_forest"]
    t["log_segments"] = np.log(t["segments"])
    s[["segment_id", "hex", "pct_less", "gw", "ndmi_gap"]].to_parquet(OUT / "seg_hex_values.parquet", index=False)
    return t, s


def blocks(t):
    ids = t["bx"].astype(str) + "_" + t["by"].astype(str)
    codes, uniq = pd.factorize(ids)
    members = [np.flatnonzero(codes == k) for k in range(len(uniq))]
    return members


def draws(members, n=B):
    k = len(members)
    for _ in range(n):
        pick = RNG.integers(0, k, k)
        yield np.concatenate([members[i] for i in pick])


def contrast(t, col, members, strat=False):
    """Mean of col in greener hexagons minus the other hexagons (all hexagons equal), with the block-bootstrap 95%
    interval. strat=True: within ecoregion, each ecoregion's difference weighted by its greener hexagons."""
    x, g, e = t[col].to_numpy(float), t["greener"].to_numpy(), t["ecoregion"].to_numpy()

    def stat(idx):
        xi, gi = x[idx], g[idx]
        ok = np.isfinite(xi)
        if not strat:
            return np.nanmean(xi[ok & (gi == 1)]) - np.nanmean(xi[ok & (gi == 0)])
        num = den = 0.0
        ei = e[idx]
        for r in np.unique(ei):
            m = ok & (ei == r)
            a, b = xi[m & (gi == 1)], xi[m & (gi == 0)]
            if len(a) >= 3 and len(b) >= 3:
                num += len(a) * (a.mean() - b.mean())
                den += len(a)
        return num / den if den else np.nan

    est = stat(np.arange(len(t)))
    bs = np.array([stat(i) for i in draws(members)])
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    ok = np.isfinite(x)
    return {
        "variable": col,
        "greener_mean": float(np.nanmean(x[ok & (g == 1)])),
        "other_mean": float(np.nanmean(x[ok & (g == 0)])),
        "diff": float(est),
        "lo95": float(lo),
        "hi95": float(hi),
        "within_ecoregion": strat,
    }


def share_by_bins(t, col, members, edges=None, q=5):
    x = t[col].to_numpy(float)
    if edges is None:
        edges = np.nanquantile(x, np.linspace(0, 1, q + 1))
    b = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, len(edges) - 2)
    b = np.where(np.isfinite(x), b, -1)
    g = t["greener"].to_numpy()
    out = []
    for k in range(len(edges) - 1):
        m = b == k
        est = g[m].mean() if m.sum() else np.nan
        bs = [g[i][b[i] == k].mean() if (b[i] == k).any() else np.nan for i in draws(members, 500)]
        lo, hi = np.nanpercentile(bs, [2.5, 97.5])
        out.append(
            {
                "variable": col,
                "bin": k,
                "from": float(edges[k]),
                "to": float(edges[k + 1]),
                "hexagons": int(m.sum()),
                "share_greener": float(est),
                "lo95": float(lo),
                "hi95": float(hi),
            }
        )
    return out


def noise_check(s, t):
    """Resample segments inside each hexagon (200 draws, segments with replacement, ground weights kept): the share of
    draws whose ground-weighted median is below 0. 'Firmly greener' = 97.5th percentile of the draws below 0."""
    res = {}
    for h, g in s.dropna(subset=["pct_less"]).groupby("hex"):
        v, w = g["pct_less"].to_numpy(), g["gw"].to_numpy()
        n = len(v)
        o = np.argsort(v)
        v, w = v[o], w[o]
        idx = RNG.integers(0, n, (200, n))
        cnt = np.zeros((200, n))
        np.add.at(cnt, (np.repeat(np.arange(200), n), idx.ravel()), 1)
        ww = cnt * w
        c = np.cumsum(ww, 1)
        pos = (c < c[:, -1:] / 2).sum(1)
        med = v[np.minimum(pos, n - 1)]
        res[h] = (float((med < 0).mean()), float(np.percentile(med, 2.5)), float(np.percentile(med, 97.5)))
    nz = pd.DataFrame(res, index=["p_greener", "med_lo", "med_hi"]).T
    nz.index.name = "hex"
    return t.merge(nz.reset_index(), on="hex", how="left")


def logistic(t, cols, members):
    d = t.dropna(subset=cols + ["greener"]).reset_index(drop=True)
    X = (d[cols] - d[cols].mean()) / d[cols].std()
    E = pd.get_dummies(d["ecoregion"], drop_first=True, dtype=float)
    XX = pd.concat([X, E], axis=1).to_numpy()
    y = d["greener"].to_numpy()
    m = LogisticRegression(C=1e6, max_iter=5000).fit(XX, y)
    est = m.coef_[0][: len(cols)]
    mem = blocks(d)
    bs = []
    for i in draws(mem, 300):
        try:
            bs.append(LogisticRegression(C=1e6, max_iter=5000).fit(XX[i], y[i]).coef_[0][: len(cols)])
        except ValueError:
            pass
    bs = np.array(bs)
    lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
    # how well it sorts hexagons, leaving one ecoregion out at a time (no ecoregion terms then)
    from sklearn.metrics import roc_auc_score

    pred = np.full(len(d), np.nan)
    for r in d["ecoregion"].unique():
        te = (d["ecoregion"] == r).to_numpy()
        mm = LogisticRegression(C=1e6, max_iter=5000).fit(X.to_numpy()[~te], y[~te])
        pred[te] = mm.predict_proba(X.to_numpy()[te])[:, 1]
    auc_lo = roc_auc_score(y, pred)
    auc_in = roc_auc_score(y, m.predict_proba(XX)[:, 1])
    return [
        {
            "variable": c,
            "odds_ratio_per_sd": float(np.exp(a)),
            "lo95": float(np.exp(l)),
            "hi95": float(np.exp(h_)),
            "sd": float(d[c].std()),
        }
        for c, a, l, h_ in zip(cols, est, lo, hi)
    ], {"n": len(d), "auc_in_sample": auc_in, "auc_leave_one_ecoregion_out": auc_lo}


def spring_response(t, members):
    """Within each hexagon: does the gap move with how green the spring is? Slope of the hexagon's gap (% less green)
    on its comparison NDVI, both as departures from the hexagon's own mean over 2018-2026 (pooled OLS on departures)."""
    gx = np.column_stack([t[f"hx_{y}"] for y in YEARS]).astype(float)
    cx = np.column_stack([t[f"hc_{y}"] for y in YEARS]).astype(float)
    ok = np.isfinite(gx) & np.isfinite(cx)
    gx, cx = np.where(ok, gx, np.nan), np.where(ok, cx, np.nan)
    gd, cd = gx - np.nanmean(gx, 1, keepdims=True), cx - np.nanmean(cx, 1, keepdims=True)
    grn = t["greener"].to_numpy()

    def slope(idx, which=None):
        sel = idx if which is None else idx[grn[idx] == which]
        a, b = cd[sel].ravel(), gd[sel].ravel()
        m = np.isfinite(a) & np.isfinite(b)
        return np.sum(a[m] * b[m]) / np.sum(a[m] ** 2) * 0.05  # per 0.05 NDVI greener spring

    out = {}
    for name, w in (("all", None), ("greener", 1), ("other", 0)):
        est = slope(np.arange(len(t)), w)
        bs = [slope(i, w) for i in draws(members, 500)]
        out[name] = {
            "pct_points_per_0.05_greener_spring": float(est),
            "lo95": float(np.percentile(bs, 2.5)),
            "hi95": float(np.percentile(bs, 97.5)),
        }
    return out


def sample_terrain(t):
    """The sample (3,499 segments, image by image): height above drainage and wetness index of segments whose own
    0-50 m NDVI gap is above 0 (strip greener) against the rest, design-weighted, and in greener hexagons vs others."""
    a = pd.read_parquet(
        AGENT, columns=["segment_id", "NDVI_gap_0_50", "hand_m", "twi", "water_share", "weight", "ecoregion"]
    )
    sh = pd.read_parquet(OUT / "seg_hex.parquet", columns=["segment_id", "hex"])
    a = a.merge(sh, on="segment_id", how="left").merge(t[["hex", "greener"]], on="hex", how="left")
    a = a.dropna(subset=["NDVI_gap_0_50"])
    out = {"n": len(a), "n_in_hexagons": int(a["hex"].notna().sum())}
    a["pos"] = (a["NDVI_gap_0_50"] > 0).astype(int)
    for v in ("hand_m", "twi"):
        b = a.dropna(subset=[v])
        q = np.nanquantile(b[v], [0, 1 / 3, 2 / 3, 1])
        k = np.clip(np.searchsorted(q, b[v], side="right") - 1, 0, 2)
        rows = []
        for j in range(3):
            m = k == j
            w = b["weight"].to_numpy()[m]
            p = b["pos"].to_numpy()[m]
            est = np.sum(w * p) / np.sum(w)
            bs = []
            for _ in range(1000):
                i = RNG.integers(0, m.sum(), m.sum())
                bs.append(np.sum(w[i] * p[i]) / np.sum(w[i]))
            rows.append(
                {
                    "tercile": j + 1,
                    "from": float(q[j]),
                    "to": float(q[j + 1]),
                    "segments": int(m.sum()),
                    "share_strip_greener": float(est),
                    "lo95": float(np.percentile(bs, 2.5)),
                    "hi95": float(np.percentile(bs, 97.5)),
                }
            )
        out[v] = rows
    return out


def figure(bins, t):
    labels = {
        "ppt_mm": "Normal yearly rainfall (mm, PRISM 1991-2020)",
        "log_segments": "Segments in the hexagon",
        "comp_developed": "Developed share of comparison land (%)",
        "diameter_in": "Typical pipe diameter (in)",
        "comp_ndvi": "Greenness of nearby land (NDVI)",
        "ndmi_gap": "Moisture gap, strip minus nearby (NDMI)",
    }
    keys = [k for k in labels if k in {b["variable"] for b in bins}]
    fig, axs = plt.subplots(2, 3, figsize=(13, 7.5), sharey=True)
    base = t["greener"].mean()
    for ax, k in zip(axs.ravel(), keys):
        bb = [b for b in bins if b["variable"] == k]
        xs = np.arange(len(bb))
        y = np.array([b["share_greener"] for b in bb]) * 100
        lo = np.array([b["lo95"] for b in bb]) * 100
        hi = np.array([b["hi95"] for b in bb]) * 100
        ax.bar(xs, y, color="#67a9cf", width=0.7)
        ax.errorbar(xs, y, yerr=[y - lo, hi - y], fmt="none", ecolor="#1C1917", capsize=3, lw=1)
        ax.axhline(base * 100, color="#8a8580", ls="--", lw=1)
        fmt = {
            "ppt_mm": lambda v: f"{v:.0f}",
            "diameter_in": lambda v: f"{v:.0f}",
            "log_segments": lambda v: f"{np.exp(v):.0f}",
            "comp_developed": lambda v: f"{100 * v:.0f}",
            "ndmi_gap": lambda v: f"{v:+.3f}",
        }.get(k, lambda v: f"{v:.2f}")
        ax.set_xticks(xs, [f"{fmt(b['from'])}-\n{fmt(b['to'])}" for b in bb], fontsize=8)
        ax.set_title(labels[k], fontsize=10, loc="left")
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
    for ax in axs[:, 0]:
        ax.set_ylabel("Hexagons where the strip is greener (%)")
    fig.suptitle(
        "Where is the strip beside the pipe greener? Share of 10 km hexagons, by fifths of each factor\n"
        f"(dashed line: all Texas, {base * 100:.1f}%; bars: 95% intervals, 50 km block bootstrap)",
        x=0.01,
        ha="left",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(OUT / "greener_hexagons_factors.png", dpi=170)
    plt.close(fig)


def main():
    warnings.simplefilter("ignore")
    t, s = hex_table()
    t = noise_check(s, t)
    members = blocks(t)
    res = {"hexagons": len(t), "greener": int(t["greener"].sum()), "blocks_50km": len(members)}
    # noise
    res["noise"] = {
        "greener_firm": int((t["med_hi"] < 0).sum()),
        "less_green_firm": int((t["med_lo"] > 0).sum()),
        "greener_not_firm": int(((t["greener"] == 1) & ~(t["med_hi"] < 0)).sum()),
        "expected_greener_from_draws": float(t["p_greener"].sum()),
        "greener_segments_median": float(t.loc[t.greener == 1, "segments"].median()),
        "other_segments_median": float(t.loc[t.greener == 0, "segments"].median()),
    }
    # persistence across springs
    sg = t.loc[t.greener == 1, "springs_greener"]
    so = t.loc[t.greener == 0, "springs_greener"]
    res["persistence"] = {
        "greener_hex_median_springs_greener": float(sg.median()),
        "greener_hex_share_5plus_of_9": float((sg >= 5).mean()),
        "greener_hex_share_all_9": float((sg == 9).mean()),
        "other_hex_median_springs_greener": float(so.median()),
        "other_hex_share_0_of_9": float((so == 0).mean()),
        "greener_hex_measured_9_share": float((t.loc[t.greener == 1, "springs_measured"] == 9).mean()),
    }
    # clustering: share of a greener hexagon's neighbours that are greener
    tt = t[["hex", "greener", "geometry"]]
    nb = gpd.sjoin(tt, tt, predicate="touches")
    nb = nb[nb["hex_left"] != nb["hex_right"]]
    res["clustering"] = {
        "neighbours_greener_if_greener": float(nb.loc[nb.greener_left == 1, "greener_right"].mean()),
        "neighbours_greener_if_other": float(nb.loc[nb.greener_left == 0, "greener_right"].mean()),
        "base_rate": float(t["greener"].mean()),
    }
    # by ecoregion
    eco = t.groupby("ecoregion").agg(hexagons=("hex", "size"), greener=("greener", "sum")).reset_index()
    eco["share"] = eco["greener"] / eco["hexagons"]
    eco["share_of_all_greener"] = eco["greener"] / eco["greener"].sum()
    res["by_ecoregion"] = eco.sort_values("share", ascending=False).to_dict("records")
    # contrasts
    cols = [
        "ppt_mm",
        "comp_ndvi",
        "ndmi_gap",
        "lon",
        "dist_houston_km",
        "ring_forest",
        "ring_open",
        "ring_grass",
        "ring_pasture",
        "ring_crops",
        "ring_shrub",
        "ring_wetland",
        "ring_water",
        "ring_developed",
        "ring_dev_open",
        "comp_forest",
        "comp_developed",
        "comp_built",
        "ring_minus_comp_forest",
        "match_forest",
        "match_crops",
        "match_pasture",
        "match_grass",
        "match_shrub",
        "match_wetland",
        "match_dev_open",
        "segments",
        "log_segments",
        "ground_km",
        "shared_share",
        "diameter_in",
        "gas_share",
        "new_strip_share",
        "p_greener",
    ]
    con = [contrast(t, c, members) for c in cols] + [
        contrast(t, c, members, strat=True) for c in cols if c != "p_greener"
    ]
    pd.DataFrame(con).to_csv(OUT / "contrasts.csv", index=False)
    # which land cover carries the greener signal: pooled like-for-like gap by class, greener vs other hexagons
    dec = []
    for k in GRP:
        for grp_, m in (("greener", t.greener == 1), ("other", t.greener == 0)):
            dec.append(
                {
                    "class": k,
                    "hexagons": grp_,
                    "match_share_mean": float(t.loc[m, f"match_{k}"].mean()),
                    "contrib_mean": float(t.loc[m, f"contrib_{k}"].mean()),
                    "gap_in_class_median": float(t.loc[m, f"gapc_{k}"].median()),
                    "hexagons_with_class": int(t.loc[m, f"gapc_{k}"].notna().sum()),
                }
            )
    pd.DataFrame(dec).to_csv(OUT / "landcover_decomposition.csv", index=False)
    # share greener by fifths
    bins = []
    for c in [
        "ppt_mm",
        "comp_ndvi",
        "ring_forest",
        "match_crops",
        "comp_developed",
        "ndmi_gap",
        "dist_houston_km",
        "log_segments",
        "diameter_in",
        "shared_share",
    ]:
        bins += share_by_bins(t, c, members)
    pd.DataFrame(bins).to_csv(OUT / "share_greener_by_fifths.csv", index=False)
    # one model with everything at once (ecoregion terms in), odds ratio per 1 SD
    lcols = [
        "ppt_mm",
        "comp_ndvi",
        "ring_forest",
        "ring_open",
        "ring_crops",
        "ring_wetland",
        "ring_developed",
        "comp_developed",
        "dist_houston_km",
        "log_segments",
        "shared_share",
        "diameter_in",
        "gas_share",
    ]
    coef, fit = logistic(t, lcols, members)
    pd.DataFrame(coef).to_csv(OUT / "logistic_odds_ratios.csv", index=False)
    res["logistic"] = fit
    res["spring_response"] = spring_response(t, members)
    res["sample_terrain"] = sample_terrain(t)
    # NDMI vs NDVI agreement at hexagon level
    ok = t["ndmi_gap"].notna()
    res["ndmi"] = {
        "greener_hex_share_ndmi_gap_pos": float((t.loc[ok & (t.greener == 1), "ndmi_gap"] > 0).mean()),
        "other_hex_share_ndmi_gap_pos": float((t.loc[ok & (t.greener == 0), "ndmi_gap"] > 0).mean()),
        "spearman_pct_less_vs_ndmi_gap": float(t.loc[ok, ["pct_less", "ndmi_gap"]].corr("spearman").iloc[0, 1]),
    }
    json.dump(res, open(OUT / "D_results.json", "w"), indent=1, default=float)
    t.drop(columns="geometry").to_csv(OUT / "hexagon_covariates.csv", index=False)
    figure(bins, t)
    print(json.dumps(res, indent=1, default=float)[:6000])


if __name__ == "__main__":
    main()
