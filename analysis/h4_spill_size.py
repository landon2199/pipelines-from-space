"""H4 (D48): do larger spills cause larger and longer-lasting vegetation declines? Spill table (step 1) and tests (step 2).

REBUILT 2026-11-07 (audit fix 3.1) from the code recorded in outputs/results/h4/run_log_H4.txt, whose STEP 1 (final
version, run-log lines 124-284) and STEP 2 (lines 328-501) are copied here verbatim except for: the hard-coded C:/mydrive paths (now common.config), the output folder (now an argument), the two blocks wrapped in functions, and
the printed output also written to <out>/run_log_H4_rebuild.txt with a provenance block (common/provenance.py).
Not rebuilt, because they printed inputs and fitted nothing: STEP 0 (look at the inputs), the superseded first draft of
STEP 1 (cut-off 2018-05-01) and STEP 1b (the S084/S085 check). The rules are in outputs/results/h4/FREEZE_H4.md
(Oct 25, 2026; not changed here): D48, seed 392, 9,999 Webb wild-cluster draws per test, each test starting from seed 392.

Inputs (all from the project folder, common.config): results/h2_sentinel2_v2 and h2_landsat_v2 (spills_population.csv,
effects.csv, spill_springs.csv), zones/statewide/spills_statewide_v2.gpkg and spills_2010_v2 (layer spills_matched),
geog392_zone_stats/spills_2010*_fixed.csv (terrain for Landsat spills), results/every_spill/every_spill.csv (photo labels).
Outputs, in the folder you name: h4_spill_table.csv, h4_drop_counts.csv, h4_results.csv, h4_recovery_by_size.csv,
h4_photo_labels.csv, run_log_H4_rebuild.txt, provenance_H4.json.

Usage: python analysis/h4_spill_size.py --out <output folder>
The output folder must not be the original results/h4 folder (the frozen results are never overwritten).
Order dependence: the wild-bootstrap weights are drawn with numpy default_rng(392) afresh for each test, so the
intervals do not depend on the order of the tests, but they do depend on the row order of h4_spill_table.csv.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyogrio
import statsmodels.api as sm
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config as cfg  # noqa: E402
from common.provenance import logged_run  # noqa: E402

R, ST, ZS = cfg.R, cfg.STATS, cfg.S


def build_table(OUT):
    """STEP 1 of run_log_H4.txt: the H4 spill table (one row per spill) and every drop counted. No slope is fitted."""
    S2_START = pd.Timestamp(
        "2018-06-01"
    )  # "mid-2018": the Sentinel-2 spill record (spills_statewide) starts here (spills/figure_proposal.py S2_START);
    # first draft used spills_landsat.S2_START (2018-05-01, the first spring), which left S084/S085 (May 2018) in neither sensor
    SPRING0 = "03-01"  # spills.SPRING start; first spring wholly after a spill
    MERGE_M = 50  # spills.MERGE_M

    def first_after(d):
        d = pd.Timestamp(d)
        return d.year if d < pd.Timestamp(f"{d.year}-{SPRING0}") else d.year + 1

    src = {"Sentinel-2": ("h2_sentinel2_v2", "spills_statewide_v2"), "Landsat": ("h2_landsat_v2", "spills_2010_v2")}
    pop, eff, spr, xy = {}, {}, {}, {}
    for s, (d, g) in src.items():
        pop[s] = pd.read_csv(R / d / "spills_population.csv", parse_dates=["date"]).set_index("spill_id")
        eff[s] = pd.read_csv(R / d / "effects.csv")
        spr[s] = pd.read_csv(R / d / "spill_springs.csv")
        gg = pyogrio.read_dataframe(ZS / f"{g}.gpkg", layer="spills_matched").to_crs(6579)
        xy[s] = pd.DataFrame({"x": gg.geometry.x.to_numpy(), "y": gg.geometry.y.to_numpy()}, index=gg["spill_id"])

    # --- which sensor decides each event: Sentinel-2 record for spills from mid-2018, Landsat before
    L, S = pop["Landsat"], pop["Sentinel-2"]
    print(
        "events: Landsat record",
        len(L),
        "| Sentinel-2 record",
        len(S),
        "| S2 ids not in Landsat record:",
        sorted(set(S.index) - set(L.index)),
    )
    late_in_L_not_S = L[(L["date"] >= S2_START) & ~L.index.isin(S.index)]
    early_in_S = S[S["date"] < S2_START]
    print(
        "Landsat-record events from mid-2018 not in the Sentinel-2 record:",
        len(late_in_L_not_S),
        late_in_L_not_S.index.tolist(),
    )
    print("Sentinel-2-record events before 2018-05-01:", len(early_in_S))
    popH = pd.concat(
        [S.assign(sensor="Sentinel-2"), L[(L["date"] < S2_START) & ~L.index.isin(S.index)].assign(sensor="Landsat")]
    )
    print("H4 population (events):", len(popH), popH["sensor"].value_counts().to_dict())

    # --- per spill: E1 from the v2 effects; late = mean of calendar springs +2 and +3 minus mean of springs before
    def late_effects(t, date):
        fa = first_after(date)
        before = t.loc[t["status"] == "before", "d"].dropna()
        if before.empty:
            return np.nan, np.nan, np.nan, 0
        d2 = t.loc[(t["status"] == "after") & (t["year"] == fa + 1), "d"].dropna()
        d3 = t.loc[(t["status"] == "after") & (t["year"] == fa + 2), "d"].dropna()
        b = before.mean()
        v2 = float(d2.iloc[0] - b) if len(d2) else np.nan
        v3 = float(d3.iloc[0] - b) if len(d3) else np.nan
        late = (v2 + v3) / 2 if (len(d2) and len(d3)) else np.nan
        return late, v2, v3, len(before)

    rows, chk = [], []
    for s in src:
        e, sp, p = eff[s], spr[s], pop[s]
        for sid, g in e.groupby("spill_id"):
            if sid not in popH.index or popH.loc[sid, "sensor"] != s:
                continue
            r0 = g.iloc[0]
            row = {
                "spill_id": sid,
                "sensor": s,
                "date": p.loc[sid, "date"],
                "barrels": r0["barrels"],
                "reports": r0["reports"],
                "commodity_group": r0["commodity_group"],
                "cause": r0["cause"],
                "ecoregion": r0["ecoregion"],
                "spots": r0["spots"],
                "springs_before": r0["springs_before"],
            }
            for idx in ("NDVI", "NDMI"):
                ge = g[g["index"] == idx].iloc[0]
                t = sp[(sp["spill_id"] == sid) & (sp["index"] == idx)]
                late, v2, v3, nb = late_effects(t, row["date"])
                # check: E1 recomputed from the springs equals the published E1
                fa = first_after(row["date"])
                b = t.loc[t["status"] == "before", "d"].dropna()
                d1 = t.loc[(t["status"] == "after") & (t["year"] == fa), "d"].dropna()
                e1c = float(d1.iloc[0] - b.mean()) if len(d1) and len(b) else np.nan
                chk.append(
                    {"spill_id": sid, "index": idx, "E1": ge["E1"], "E1_recomputed": e1c, "E2": ge["E2"], "spring2": v2}
                )
                row |= {
                    f"{idx}_E1": ge["E1"],
                    f"{idx}_E2": ge["E2"],
                    f"{idx}_spring2": v2,
                    f"{idx}_spring3": v3,
                    f"{idx}_late": late,
                }
            rows.append(row)
    T = pd.DataFrame(rows).set_index("spill_id")
    c = pd.DataFrame(chk)
    dif = (c["E1"] - c["E1_recomputed"]).abs()
    dif2 = (c["E2"] - c["spring2"]).abs()
    print(
        "check E1 recomputed vs published: max abs diff",
        np.nanmax(dif),
        "| mismatched missingness",
        int((c["E1"].isna() != c["E1_recomputed"].isna()).sum()),
    )
    print(
        "check E2 vs spring +2 effect: max abs diff",
        np.nanmax(dif2),
        "| mismatched missingness",
        int((c["E2"].isna() != c["spring2"].isna()).sum()),
    )
    print(c[(c["E1"].isna() != c["E1_recomputed"].isna()) | (c["E2"].isna() != c["spring2"].isna())].to_string())

    # --- covariates
    # HAND and slope: Sentinel-2 rows carry them in effects.csv (50 m circle, rings 0-25 and 25-50 weighted 1:3).
    s2t = eff["Sentinel-2"].drop_duplicates("spill_id").set_index("spill_id")[["hand_m", "slope_deg"]]
    fx = pd.concat(
        [pd.read_csv(ST / f"spills_2010{part}_fixed.csv") for part in ("", "_rematch", "_rematch_n", "_rematch_u")]
    ).drop_duplicates("zone_id")
    fx = fx[fx["zone_id"].str.contains(r"_spill_r(?:0-25|25-50)$")].copy()
    fx[["site_id", "ring"]] = fx["zone_id"].str.rsplit("_r", n=1, expand=True)
    w = fx["ring"].map({"0-25": 1.0, "25-50": 3.0})
    num = fx[["hand_m_mean", "slope_deg_mean"]].mul(w, axis=0).groupby(fx["site_id"]).sum(min_count=1)
    lt = num.div(w.groupby(fx["site_id"]).sum(), axis=0).rename(
        columns={"hand_m_mean": "hand_m", "slope_deg_mean": "slope_deg"}
    )
    lt.index = lt.index.str.replace("_spill$", "", regex=True)
    T["hand_m"] = [
        s2t.loc[i, "hand_m"] if T.loc[i, "sensor"] == "Sentinel-2" else lt["hand_m"].get(i, np.nan) for i in T.index
    ]
    T["slope_deg"] = [
        s2t.loc[i, "slope_deg"] if T.loc[i, "sensor"] == "Sentinel-2" else lt["slope_deg"].get(i, np.nan)
        for i in T.index
    ]
    both = [i for i in s2t.index if i in lt.index and pd.notna(s2t.loc[i, "hand_m"])]
    print(
        "terrain, spills in both fixed tables:",
        len(both),
        "| HAND corr",
        round(np.corrcoef(s2t.loc[both, "hand_m"], lt.loc[both, "hand_m"])[0, 1], 3),
        "| slope corr",
        round(np.corrcoef(s2t.loc[both, "slope_deg"], lt.loc[both, "slope_deg"])[0, 1], 3),
    )
    T["crude"] = np.where(T["commodity_group"].isna(), np.nan, (T["commodity_group"] == "Crude oil").astype(float))
    T["excavation"] = np.where(T["cause"].isna(), np.nan, T["cause"].str.contains("EXCAVATION", na=False).astype(float))
    T["landsat"] = (T["sensor"] == "Landsat").astype(float)

    # --- co-located events (same place within 50 m, same first spring after, same sensor): merged, barrels summed
    T["first_after"] = [first_after(d) for d in T["date"]]
    T["x"] = [xy[T.loc[i, "sensor"]].loc[i, "x"] for i in T.index]
    T["y"] = [xy[T.loc[i, "sensor"]].loc[i, "y"] for i in T.index]
    order = T.sort_values(["barrels", "date"], ascending=[False, True], kind="stable")
    done, merged = set(), {}
    for sid, r in order.iterrows():
        if sid in done:
            continue
        near = order[
            (order["first_after"] == r["first_after"])
            & (order["sensor"] == r["sensor"])
            & (np.hypot(order["x"] - r["x"], order["y"] - r["y"]) <= MERGE_M)
            & ~order.index.isin(done)
        ]
        done |= set(near.index)
        if len(near) > 1:
            merged[sid] = [x for x in near.index if x != sid]
    print("co-located groups:", merged)
    T["merged_with"] = ""
    for k, v in merged.items():
        print("  kept", k, T.loc[[k] + v, ["barrels", "NDVI_E1", "NDVI_late"]].to_dict("index"))
        T.loc[k, "barrels"] = T.loc[[k] + v, "barrels"].sum()
        T.loc[k, "reports"] = "; ".join([T.loc[k, "reports"]] + [T.loc[x, "reports"] for x in v])
        T.loc[k, "merged_with"] = "; ".join(v)
    drop_merged = {x for v in merged.values() for x in v}
    T["log10_barrels"] = np.log10(T["barrels"].where(T["barrels"] > 0))

    # --- photo-check labels (descriptive)
    es = pd.read_csv(R / "every_spill" / "every_spill.csv").set_index("spill_id")
    T["photo_damage"] = es["photo_dmg"].reindex(T.index)
    T["photo_what"] = es["photo_what"].reindex(T.index)

    # --- drop counts, by sensor
    cov = ["log10_barrels", "crude", "excavation", "hand_m", "slope_deg"]
    cnt = []
    for s, part in popH.groupby("sensor"):
        k = part[part["keep_rules"]]
        nat = k[k["spill_site_eligible"]]
        matched = set(T.index[T["sensor"] == s])
        nospot = nat[~nat.index.isin(matched)]
        Ts = T[(T["sensor"] == s) & ~T.index.isin(drop_merged)]
        d = {
            "sensor": s,
            "events": len(part),
            "no corrected line": int((~part["has_corrected_line"]).sum()),
            "rule 3 (nothing reached soil or water, or at a station)": int(
                (part["has_corrected_line"] & ~part["keep_rules"]).sum()
            ),
            "spill site not natural land": int((~k["spill_site_eligible"]).sum()),
            "  of which mostly wetland (reported apart)": int((k["spill_circle_wetland"] >= 0.5).sum()),
            "no natural comparison spot: none on the line natural": int((nospot["natural_line_spots"] == 0).sum()),
            "no natural comparison spot: natural spots differ (D18)": int((nospot["natural_line_spots"] > 0).sum()),
            "matched spills (in v2 effects)": len(matched),
            "merged (co-located, same first spring)": len(drop_merged & matched),
        }
        for y in ("E1", "late"):
            have = Ts[Ts[f"NDVI_{y}"].notna()]
            d[f"H4{'a' if y == 'E1' else 'b'}: missing NDVI {y}"] = int(len(Ts) - len(have))
            miss = have[cov].isna().any(axis=1)
            d[f"H4{'a' if y == 'E1' else 'b'}: missing covariate"] = int(miss.sum())
            d[f"H4{'a' if y == 'E1' else 'b'}: analysed"] = int((~miss).sum())
        cnt.append(d)
    C = pd.DataFrame(cnt).set_index("sensor").T
    C["total"] = C.sum(axis=1)
    print(C.to_string())
    print("Sentinel-2-era events in the Landsat record, not in the Sentinel-2 record (not used):", len(late_in_L_not_S))
    T["in_H4a"] = T["NDVI_E1"].notna() & T[cov].notna().all(axis=1) & ~T.index.isin(drop_merged)
    T["in_H4b"] = T["NDVI_late"].notna() & T[cov].notna().all(axis=1) & ~T.index.isin(drop_merged)
    T["dropped_merged_into"] = [next((k for k, v in merged.items() if i in v), "") for i in T.index]
    print(
        "H4a n by sensor:",
        T[T.in_H4a].sensor.value_counts().to_dict(),
        "| H4b n by sensor:",
        T[T.in_H4b].sensor.value_counts().to_dict(),
        "| both:",
        int((T.in_H4a & T.in_H4b).sum()),
    )
    print(
        "missing NDVI late among spills with E1: only spring +2",
        int((T.NDVI_E1.notna() & T.NDVI_spring2.notna() & T.NDVI_spring3.isna()).sum()),
        "| only spring +3",
        int((T.NDVI_E1.notna() & T.NDVI_spring2.isna() & T.NDVI_spring3.notna()).sum()),
    )
    print("ecoregions (H4a):", T[T.in_H4a].ecoregion.value_counts().to_dict())
    print("ecoregions (H4b):", T[T.in_H4b].ecoregion.value_counts().to_dict())
    print(
        "commodity (H4a):",
        T[T.in_H4a].commodity_group.value_counts().to_dict(),
        "| excavation:",
        int(T[T.in_H4a].excavation.sum()),
    )
    print(
        "barrels (H4a): min",
        T[T.in_H4a].barrels.min(),
        "median",
        T[T.in_H4a].barrels.median(),
        "max",
        T[T.in_H4a].barrels.max(),
    )
    print("photo labels among H4a spills:", T[T.in_H4a].photo_damage.value_counts(dropna=False).to_dict())
    cols = [
        "sensor",
        "date",
        "reports",
        "merged_with",
        "dropped_merged_into",
        "barrels",
        "log10_barrels",
        "commodity_group",
        "crude",
        "cause",
        "excavation",
        "ecoregion",
        "hand_m",
        "slope_deg",
        "landsat",
        "spots",
        "springs_before",
        "first_after",
        "NDVI_E1",
        "NDVI_E2",
        "NDVI_spring3",
        "NDVI_late",
        "NDMI_E1",
        "NDMI_E2",
        "NDMI_spring3",
        "NDMI_late",
        "photo_damage",
        "photo_what",
        "in_H4a",
        "in_H4b",
    ]
    T.reindex(columns=cols).sort_values(["sensor", "date"]).to_csv(OUT / "h4_spill_table.csv")
    C.to_csv(OUT / "h4_drop_counts.csv")
    print("wrote h4_spill_table.csv", len(T), "rows; h4_drop_counts.csv")


def run_tests(OUT):
    """STEP 2 of run_log_H4.txt: run H4 once, as frozen in FREEZE_H4.md."""
    B, SEED = 9999, 392
    T = pd.read_csv(OUT / "h4_spill_table.csv", parse_dates=["date"]).set_index("spill_id")
    T = T[T["dropped_merged_into"].isna() | (T["dropped_merged_into"] == "")]
    TERMS = ["log10_barrels", "crude", "excavation", "hand_m", "slope_deg", "landsat"]
    WEBB = np.array([-np.sqrt(1.5), -1, -np.sqrt(0.5), np.sqrt(0.5), 1, np.sqrt(1.5)])
    # spots' NDVI before (for the percent reading)
    sb = pd.concat(
        [
            pd.read_csv(R / d / "effects.csv").query("index == 'NDVI'").assign(sensor=s)
            for s, d in (("Sentinel-2", "h2_sentinel2_v2"), ("Landsat", "h2_landsat_v2"))
        ]
    )
    sb = sb.set_index(["spill_id", "sensor"])["spots_before"]

    def design(d, terms):
        keep = [t for t in terms if t == "log10_barrels" or d[t].nunique() > 1]
        dropped = [t for t in terms if t not in keep]
        X = np.column_stack([np.ones(len(d))] + [d[t].to_numpy(float) for t in keep])
        return X, ["const"] + keep, dropped

    def cr1_t(X, Y, j, codes, G, b0):
        n, k = X.shape
        XtXi = np.linalg.inv(X.T @ X)
        beta = XtXi @ X.T @ Y
        e = Y - X @ beta
        h = X @ XtXi[j]
        S = np.zeros((G, Y.shape[1]))
        np.add.at(S, codes, h[:, None] * e)
        c = G / (G - 1) * (n - 1) / (n - k)
        se = np.sqrt(c * (S**2).sum(0))
        return beta[j], se, (beta[j] - b0) / se

    def wcr(X, y, j, codes, G, b0, W):
        x = X[:, j]
        Z = np.delete(X, j, axis=1)
        g, *_ = np.linalg.lstsq(Z, y - b0 * x, rcond=None)
        fit = Z @ g + b0 * x
        u = y - fit
        b, se, t_obs = cr1_t(X, y[:, None], j, codes, G, b0)
        _, _, ts = cr1_t(X, fit[:, None] + u[:, None] * W[codes], j, codes, G, b0)
        return float(b[0]), float(se[0]), float(t_obs[0]), ts

    def analyse(d, ycol, label, terms=TERMS, ci=True, extras=True):
        d = d.dropna(subset=[ycol] + terms)
        X, names, dropped = design(d, terms)
        y = d[ycol].to_numpy(float)
        j = names.index("log10_barrels")
        codes, uniq = pd.factorize(d["ecoregion"])
        G = len(uniq)
        n, k = X.shape
        W = np.random.default_rng(SEED).choice(WEBB, size=(G, B))
        b, se_cr1, t_obs, ts = wcr(X, y, j, codes, G, 0.0, W)
        p_wild = (1 + np.sum(ts <= t_obs)) / (B + 1)
        row = {
            "analysis": label,
            "outcome": ycol,
            "n": n,
            "clusters": G,
            "terms_dropped_no_variation": "; ".join(dropped),
            "slope": b,
            "se_cr1": se_cr1,
            "wild_p_one_sided": p_wild,
        }
        if ci:
            grid = np.arange(b - 10 * se_cr1, b + 10 * se_cr1 + 1e-12, 0.0005)
            inside = []
            for b0 in grid:
                _, _, t0, ts0 = wcr(X, y, j, codes, G, b0, W)
                q = np.mean(ts0 <= t0)
                if 0.025 < q < 0.975:
                    inside.append(b0)
            row["wild_lo95"], row["wild_hi95"] = (min(inside), max(inside)) if inside else (np.nan, np.nan)
            row["wild_ci_at_grid_edge"] = bool(inside) and (
                np.isclose(min(inside), grid[0]) or np.isclose(max(inside), grid[-1])
            )
        ols = sm.OLS(y, X).fit(cov_type="HC3")
        se3 = float(np.sqrt(ols.cov_params()[j, j]))
        df = n - k
        row |= {
            "hc3_se": se3,
            "hc3_lo95": b - stats.t.ppf(0.975, df) * se3,
            "hc3_hi95": b + stats.t.ppf(0.975, df) * se3,
            "hc3_p_one_sided": float(stats.t.cdf(b / se3, df)),
            "df": df,
            "r2": float(ols.rsquared),
        }
        lvl = np.nanmean([sb.get((i, s), np.nan) for i, s in zip(d.index, d["sensor"])])
        row["slope_pct_of_spots_ndvi"] = 100 * b / lvl if ycol.startswith("NDVI") else np.nan
        row["spots_ndvi_before_mean"] = lvl
        if extras:
            hub = sm.RLM(y, X, M=sm.robust.norms.HuberT()).fit()
            row |= {
                "huber_slope": float(hub.params[j]),
                "huber_se": float(hub.bse[j]),
                "huber_p_one_sided": float(stats.norm.cdf(hub.params[j] / hub.bse[j])),
            }
            loo = []
            for i in range(n):
                m = np.ones(n, bool)
                m[i] = False
                Xi = X[m]
                keepc = [c for c in range(k) if c == 0 or c == j or np.ptp(Xi[:, c]) > 0]
                bi = np.linalg.lstsq(Xi[:, keepc], y[m], rcond=None)[0][keepc.index(j)]
                loo.append(bi)
            loo = np.array(loo)
            row |= {
                "loo_min": loo.min(),
                "loo_min_drop": d.index[loo.argmin()],
                "loo_max": loo.max(),
                "loo_max_drop": d.index[loo.argmax()],
            }
            row["smallest_detectable_slope"] = -(stats.t.ppf(0.95, df) + stats.t.ppf(0.80, df)) * se3
            _, _, t20, ts20 = wcr(X, y, j, codes, G, -0.02, W)
            row["sesoi_minus002_wild_p"] = (1 + np.sum(ts20 >= t20)) / (B + 1)
            row["sesoi_minus002_hc3_p"] = float(1 - stats.t.cdf((b + 0.02) / se3, df))
            print(f"\n--- {label} ({ycol}), n {n}, clusters {G}, dropped {dropped}")
            print(
                pd.DataFrame({"coef": ols.params, "hc3_se": ols.bse}, index=None)
                .assign(term=names)
                .set_index("term")
                .round(4)
                .to_string()
            )
        return row

    rows = []
    A = analyse(T, "NDVI_E1", "H4a size: NDVI E1")
    rows.append(A)
    Bh = analyse(T, "NDVI_late", "H4b duration: NDVI late (springs +2 and +3)")
    rows.append(Bh)
    supported = all(r["slope"] < 0 and r["wild_p_one_sided"] < 0.05 for r in (A, Bh))
    print("\nVERDICT: H4", "SUPPORTED" if supported else "NOT SUPPORTED")
    # secondaries: NDMI, Holm across the two
    nd = [analyse(T, "NDMI_E1", "Secondary NDMI E1"), analyse(T, "NDMI_late", "Secondary NDMI late")]
    ps = np.array([r["wild_p_one_sided"] for r in nd])
    o = np.argsort(ps)
    adj = np.empty(2)
    adj[o[0]] = min(1, 2 * ps[o[0]])
    adj[o[1]] = min(1, max(adj[o[0]], ps[o[1]]))
    for r, a in zip(nd, adj):
        r["holm_p"] = a
    rows += nd
    # sensitivities
    common = T[T["NDVI_E1"].notna() & T["NDVI_late"].notna()]
    rows.append(analyse(common, "NDVI_E1", "Sensitivity: H4a on the H4b spills", ci=False, extras=False))
    T2 = T.assign(NDVI_late_either=T[["NDVI_E2", "NDVI_spring3"]].mean(axis=1, skipna=True))
    rows.append(
        analyse(
            T2, "NDVI_late_either", "Sensitivity: late effect with one of springs +2/+3 allowed", ci=False, extras=False
        )
    )
    cr = T[T["commodity_group"].isin(["Crude oil", "Refined product"])]
    rows.append(analyse(cr, "NDVI_E1", "Sensitivity: crude vs refined only, H4a", ci=False, extras=False))
    rows.append(analyse(cr, "NDVI_late", "Sensitivity: crude vs refined only, H4b", ci=False, extras=False))
    noS = [t for t in TERMS if t != "landsat"]
    for s in ("Sentinel-2", "Landsat"):
        for y, h in (("NDVI_E1", "H4a"), ("NDVI_late", "H4b")):
            rows.append(
                analyse(T[T["sensor"] == s], y, f"Sensitivity: {s} only, {h}", terms=noS, ci=False, extras=False)
            )
    res = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print(
        "\n",
        res[
            [
                "analysis",
                "n",
                "clusters",
                "slope",
                "wild_lo95",
                "wild_hi95",
                "wild_p_one_sided",
                "hc3_lo95",
                "hc3_hi95",
                "hc3_p_one_sided",
                "huber_slope",
                "huber_p_one_sided",
                "loo_min",
                "loo_max",
                "smallest_detectable_slope",
                "sesoi_minus002_wild_p",
                "sesoi_minus002_hc3_p",
                "holm_p",
                "slope_pct_of_spots_ndvi",
                "terms_dropped_no_variation",
            ]
        ]
        .round(4)
        .to_string(),
    )

    # ---- secondary: springs to recovery (discrete-time hazard)
    spr = pd.concat(
        [
            pd.read_csv(R / d / "spill_springs.csv").query("index == 'NDVI'").assign(sensor=s)
            for s, d in (("Sentinel-2", "h2_sentinel2_v2"), ("Landsat", "h2_landsat_v2"))
        ]
    )
    H = T[T["NDVI_E1"].notna()]
    pp = []
    for sid, r in H.iterrows():
        t = spr[(spr["spill_id"] == sid) & (spr["sensor"] == r["sensor"])]
        b = t.loc[t["status"] == "before", "d"].mean()
        fa = int(r["first_after"])
        for kk, yr in enumerate(range(fa, 2027), start=1):
            v = t.loc[(t["status"] == "after") & (t["year"] == yr), "d"].dropna()
            if v.empty:
                break
            ev = int(v.iloc[0] - b >= 0)
            pp.append(
                {
                    "spill_id": sid,
                    "k": kk,
                    "event": ev,
                    "log10_barrels": r["log10_barrels"],
                    "landsat": r["landsat"],
                    "ecoregion": r["ecoregion"],
                    "big": r["barrels"] >= 50,
                }
            )
            if ev:
                break
    pp = pd.DataFrame(pp)
    pp["k2"] = (pp["k"] == 2).astype(float)
    pp["k3"] = (pp["k"] >= 3).astype(float)
    print(
        f"\nhazard: {pp.spill_id.nunique()} spills, {len(pp)} spill-springs at risk, {int(pp.event.sum())} recoveries; by spring:",
        pp.groupby("k")["event"].agg(["size", "sum"]).T.to_dict(),
    )
    haz = {}
    try:
        Xh = sm.add_constant(pp[["k2", "k3", "log10_barrels", "landsat"]])
        g = sm.GLM(pp["event"], Xh, family=sm.families.Binomial()).fit(
            cov_type="cluster", cov_kwds={"groups": pd.factorize(pp["ecoregion"])[0]}
        )
        bb, se = g.params["log10_barrels"], g.bse["log10_barrels"]
        haz = {
            "analysis": "Secondary: springs to recovery (discrete-time hazard)",
            "outcome": "NDVI recovery (BACI effect >= 0)",
            "n": pp.spill_id.nunique(),
            "clusters": pp.ecoregion.nunique(),
            "slope": bb,
            "se_cr1": se,
            "hazard_odds_ratio_per_tenfold": float(np.exp(bb)),
            "hazard_or_lo95": float(np.exp(bb - 1.96 * se)),
            "hazard_or_hi95": float(np.exp(bb + 1.96 * se)),
            "hazard_p_one_sided": float(stats.norm.cdf(bb / se)),
            "spill_springs_at_risk": len(pp),
            "recoveries": int(pp.event.sum()),
        }
        print(g.summary().tables[1])
    except Exception as ex:
        print("hazard model failed:", repr(ex))
    km = []
    for big, gg in pp.groupby("big"):
        S, out = 1.0, {"group": "50 barrels or more" if big else "under 50 barrels", "spills": gg.spill_id.nunique()}
        for kk in (1, 2, 3):
            at = gg[gg["k"] == kk]
            if len(at):
                S *= 1 - at["event"].mean()
            out[f"recovered_by_spring_{kk}"] = 1 - S
            out[f"at_risk_spring_{kk}"] = len(at)
        km.append(out)
    km = pd.DataFrame(km)
    print(km.round(3).to_string())
    if haz:
        rows.append(haz)

    # ---- secondary: photo-check labels (descriptive)
    ph = T[T["NDVI_E1"].notna()].copy()
    ph["photo_damage"] = ph["photo_damage"].fillna("not checked")
    desc = ph.groupby("photo_damage").agg(
        spills=("NDVI_E1", "size"),
        median_barrels=("barrels", "median"),
        mean_E1=("NDVI_E1", "mean"),
        late_n=("NDVI_late", "count"),
        mean_late=("NDVI_late", "mean"),
    )
    print("\nphoto-check labels among H4a spills:\n", desc.round(4).to_string())
    print(
        ph[ph["photo_damage"] != "not checked"][
            ["sensor", "barrels", "NDVI_E1", "NDVI_late", "photo_damage", "photo_what"]
        ]
        .round(4)
        .to_string()
    )

    res = pd.DataFrame(rows)
    res.to_csv(OUT / "h4_results.csv", index=False)
    km.to_csv(OUT / "h4_recovery_by_size.csv", index=False)
    desc.to_csv(OUT / "h4_photo_labels.csv")
    print("\nwrote h4_results.csv, h4_recovery_by_size.csv, h4_photo_labels.csv")


INPUTS = {}
for _d in ("h2_sentinel2_v2", "h2_landsat_v2"):
    for _f in ("spills_population.csv", "effects.csv", "spill_springs.csv"):
        INPUTS[f"{_d}/{_f}"] = R / _d / _f
INPUTS["spills_statewide_v2.gpkg"] = ZS / "spills_statewide_v2.gpkg"
INPUTS["spills_2010_v2.gpkg"] = ZS / "spills_2010_v2.gpkg"
INPUTS["every_spill.csv"] = R / "every_spill" / "every_spill.csv"
for _p in ("", "_rematch", "_rematch_n", "_rematch_u"):
    INPUTS[f"spills_2010{_p}_fixed.csv"] = ST / f"spills_2010{_p}_fixed.csv"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True, type=Path, help="folder for the outputs (not the original results/h4)")
    a = ap.parse_args(argv)
    out = a.out.resolve()
    if out == (R / "h4").resolve():
        sys.exit("Refusing to write into the original results/h4 folder: give another --out folder.")
    with logged_run(out, "run_log_H4_rebuild.txt", inputs=INPUTS, script=__file__, json_name="provenance_H4.json"):
        print("H4 rebuild: analysis/h4_spill_size.py; output folder", out)
        print("=== STEP 1: build the spill table and count every drop")
        build_table(out)
        print()
        print("=== STEP 2: run H4 once, as frozen")
        run_tests(out)
    print("wrote run_log_H4_rebuild.txt and provenance_H4.json in", out)


if __name__ == "__main__":
    main()
