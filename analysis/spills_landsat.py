"""Plan D30: the spill test back to 2010 with Landsat 5, 7, 8 and 9 (springs 2008-2026).

The same steps as spills.py (Sentinel-2, mid-2018 on), on the 2010+ spill list (spills/spills_since_2010.py; 170 spills
on a line within 100 m, outputs/zones/statewide/spills_2010.gpkg) measured in Landsat Collection 2 surface reflectance,
with TM and ETM+ harmonized to OLI (Roy et al. 2016; extract/part2.py):
  - indices NDVI, NDMI, SAVI, MNDWI and BSI. Landsat has no red-edge band, so NDRE and S2REP can't be measured; every
    result says so;
  - main zone: the 100 m circle (rings 0-25, 25-50 and 50-100 m pooled by pixel count, about 35 Landsat pixels), kept
    in a pass when it has at least 15 clear pixels; the 50 m circle (about 9 pixels, at least 4) beside it;
  - one image per site and pass (pass = date and WRS path; scenes overlap along a path);
  - matching (D18) strict, and broader (NLCD group, no soil rule) as the sensitivity check. Terrain is area-weighted
    over the circle's rings and soil is the outer ring's main class (spills_2010_fixed); land cover is the circle's
    main class in the Landsat rows;
  - E1, the three fake-spill tests and the permutation p-values as in spills.py (one-sided for a decline in NDVI, NDMI
    and SAVI; two-sided for MNDWI and BSI, which have no settled direction at a spill), for all spills, spills of 50 barrels or
    more, spills before mid-2018 (new with Landsat) and spills from mid-2018 on (also in Sentinel-2);
  - the detection test (D29) as in spill_detection.py, on NDVI and NDMI (no NDRE in Landsat);
  - the cross-sensor check: spills in both records (same spill id and report number), correlation of the Landsat and
    Sentinel-2 NDVI E1 values (Sentinel-2: spills_9springs, strict, 50 m circle), across spills only.
Per-spill tables carry 'hidden_until_photo_check' in their names and are not opened before Group B's photo check.
SUMMARY.md and the csv tables without that tag hold results across spills only.
Writes outputs/results/spills_landsat_2010/ (or --out).
D48 (Oct 18, 2026; --h2, and --h3 --natural): the re-matched spills (spills_2010_v2) on natural land, as in spills.py,
with the 50 m circle (strict matching) for H2, the Landsat replication of Sentinel-2's test.
Plan D50 point 5 (Oct 21, 2026), as in spills.py: spill events before the test rules, the randomization test with the
spill site exchangeable with its own spots, and the median spill beside the mean. --every-spill-placebo adds to the
every-spill exploration a same-line placebo (spots on a spill's own line as fake spills) and a time placebo (the date
moved two years earlier), from the saved readings and the exports already on disk (no Earth Engine).
Usage: python spills_landsat.py [--out <folder>] [--hand-m 2] [--slope-deg 2] [--draws 10000] [--boot 2000] [--allow-missing]
       python spills_landsat.py --h2 | --h3 [--natural]
       python spills_landsat.py --every-spill-placebo
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyogrio

sys.path.insert(0, str(Path(__file__).resolve().parent))
import spill_detection as det  # noqa: E402
from corridor import one_image_per_pass  # noqa: E402
from spills import (
    D50_SEED,
    H2_OUT,
    H3_V2_OUT,
    H3_V2_SUMMARY,
    V2_PARTS,
    apply_events,  # noqa: E402
    calendar_effects,
    check_flags,
    colocated,
    effect,
    event_meta,
    events_line,
    events_table,
    exchange_cell,
    exchange_rows,
    h2_combined,
    h2_report,
    h2_saved,
    h3_combined,
    h3_meta_s2,
    h3_report,
    kept_by_rules,
    label,
    match,
    median_interval,
    merged_in,
    old_h2,
    population_lines,
    same_pass_springs,
    second_after,
    spring_values,
    v2_inputs,
    v2_record,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.config import P, SPILL_R  # noqa: E402
from common.land_cover import read_export  # noqa: E402

STATS = P / "outputs" / "geog392_zone_stats"
ZONES = P / "outputs" / "zones" / "statewide" / "spills_2010.gpkg"
S2 = SPILL_R / "spills_9springs"
INDICES = ["NDVI", "NDMI", "SAVI", "MNDWI", "BSI"]
DETECT = ["NDVI", "NDMI"]
# fake-spill p-values: a loss of green or moisture is the expected direction for NDVI, NDMI and SAVI (one-sided, as in
# spills.py); MNDWI and BSI have no settled direction at a spill, so they are two-sided
TAIL = {"NDVI": "low", "NDMI": "low", "SAVI": "low", "MNDWI": "two", "BSI": "two"}
SPRINGS = list(range(2008, 2027))
RING_AREA = {"0-25": 1.0, "25-50": 3.0, "50-100": 12.0}  # pi*25^2 units
CIRCLES = {"100m": (["0-25", "25-50", "50-100"], 15), "50m": (["0-25", "25-50"], 4)}
# H3 (--h3): each ring alone, with about 45% of its nominal 30 m pixels as the minimum, the circles' share of nominal
# (4 of the 50 m circle's 8.7, 15 of the 100 m circle's 34.9). Earth Engine counts every pixel touching a ring, so the
# real share is lower (about 17-34%; see spills.H3_GEOMETRY). Matching still uses the 50 m circle.
H3_RINGS = {"0-25": (["0-25"], 1), "25-50": (["25-50"], 3), "50-100": (["50-100"], 12), "100-200": (["100-200"], 47)}
H3_INDICES = ["NDVI", "NDMI", "SAVI"]  # indices that fall at a spill (BSI and MNDWI rise; see spills.py)
MATCHING = {"strict": dict(broad_landcover=False, soil=True), "broader": dict(broad_landcover=True, soil=False)}
S2_START = pd.Timestamp("2018-05-01")  # first Sentinel-2 spring in the project is 2018
NO_RED_EDGE = "Landsat has no red-edge band: NDRE and S2REP are not measured here."


def read_passes(files, zones: dict = CIRCLES, keep_sites: set | None = None) -> dict:
    """Each zone's value in every clear pass, and its pixels by land cover, one export at a time. Each pass's image is
    chosen per site once over the circles' rings (the circles, as published) and once over the four H3 rings (H3).
    keep_sites (D48 runs): only these sites."""
    keep = {"zone_id", "landcover", "date", "image", "orbit"} | {f"{i}_{s}" for i in INDICES for s in ("mean", "count")}
    image_rings = {
        "circles": {r for c, _ in CIRCLES.values() for r in c},
        "h3": {r for c, _ in H3_RINGS.values() for r in c},
    }
    group = {z: "circles" if z in CIRCLES else "h3" for z in zones}
    parts = {c: ([], []) for c in zones}
    for f in files:
        d = read_export(f, keep)
        d[["site_id", "ring"]] = d["zone_id"].str.rsplit("_r", n=1, expand=True)
        if keep_sites is not None:
            d = d[d["site_id"].isin(keep_sites)]
        chosen = {}
        for name in sorted(set(group.values())):
            x = one_image_per_pass(d[d["ring"].isin(image_rings[name])], "site_id")
            chosen[name] = x.sort_values(
                ["NDVI_count", "image"], ascending=[False, True], kind="stable"
            ).drop_duplicates(["zone_id", "landcover", "date", "orbit"])
        d = chosen[group[next(iter(zones))]]
        for c, (circle, min_px) in zones.items():
            s = chosen[group[c]]
            s = s[s["ring"].isin(circle)]
            lc = s.groupby(["site_id", "landcover"])["NDVI_count"].sum().rename("pixels").reset_index()
            g = s.assign(**{f"{i}_w": s[f"{i}_mean"] * s[f"{i}_count"] for i in INDICES}).groupby(
                ["site_id", "date", "orbit"]
            )
            v = pd.DataFrame({i: g[f"{i}_w"].sum() / g[f"{i}_count"].sum().replace(0, np.nan) for i in INDICES})
            v["pixels"] = g["NDVI_count"].sum()
            v = v[v["pixels"] >= min_px].reset_index()
            v["year"] = v["date"].str[:4].astype(int)
            parts[c][0].append(v)
            parts[c][1].append(lc)
        print(
            f"  {f.name}: {d['site_id'].nunique():,} sites, {d.groupby(['site_id', 'date', 'orbit']).ngroups:,} site passes",
            flush=True,
        )
    out = {}
    for c, (v, lc) in parts.items():
        out[c] = (
            pd.concat(v, ignore_index=True),
            pd.concat(lc).groupby(["site_id", "landcover"])["pixels"].sum().reset_index(),
        )
    return out


def site_traits(landcover: pd.DataFrame, circle: list, fixed: pd.DataFrame | None = None) -> pd.DataFrame:
    main_lc = (
        landcover.sort_values(["pixels", "landcover"], ascending=[False, True], kind="stable")
        .drop_duplicates("site_id")
        .set_index("site_id")["landcover"]
    )  # ties go to the lower class number, every run
    fixed = (pd.read_csv(STATS / "spills_2010_fixed.csv") if fixed is None else fixed).copy()
    fixed[["site_id", "ring"]] = fixed["zone_id"].str.rsplit("_r", n=1, expand=True)
    fixed = fixed[fixed["ring"].isin(circle)].copy()
    area = fixed["ring"].map(RING_AREA)
    num = fixed[["hand_m_mean", "slope_deg_mean"]].mul(area, axis=0).groupby(fixed["site_id"]).sum(min_count=1)
    terrain = num.div(area.groupby(fixed["site_id"]).sum(), axis=0).rename(
        columns={"hand_m_mean": "hand_m", "slope_deg_mean": "slope_deg"}
    )
    soil = fixed[fixed["ring"] == circle[-1]].set_index("site_id")["soil_texture_mode"].rename("soil")
    return terrain.join(soil).join(main_lc.rename("landcover"))


def run(passes, landcover, circle, sites, spills, a, matching, fixed=None, eligible=None):
    traits = site_traits(landcover, circle, fixed)
    m, reasons = match(sites, traits, a.hand_m, a.slope_deg, eligible=eligible, **MATCHING[matching])
    springs_rows, effect_rows, placebo_rows = [], [], []
    spring_vals = {i: spring_values(passes, i) for i in INDICES}
    by_site = {s: g.set_index(["date", "orbit"]) for s, g in passes.groupby("site_id")}
    for spill_id, mine in m.groupby("spill_id"):
        site, date = f"{spill_id}_spill", spills.loc[spill_id, "date"]
        same = mine.loc[mine["kind"] == "same line", "site_id"].tolist()
        regional = mine.loc[mine["kind"] == "regional", "site_id"].tolist()
        for index in INDICES:
            if same:
                t = label(same_pass_springs(by_site, site, same, index), date)
                springs_rows += [{"spill_id": spill_id, "index": index, **r} for r in t.to_dict("records")]
                e1, eall, nb, na = effect(t)
                e2 = second_after(t)
                if eligible is not None:  # D48: E1 and E2 on the calendar springs after
                    e1, e2 = calendar_effects(t, date)
                pre = t[t["status"] == "before"]
                effect_rows.append(
                    {
                        "spill_id": spill_id,
                        "index": index,
                        "E1": e1,
                        "E2": e2,
                        "E_all": eall,
                        "springs_before": nb,
                        "springs_after": na,
                        "spots": len(same),
                        "spots_before": float(pre["spots"].mean()) if len(pre) else np.nan,
                    }
                )
                for fake in same:
                    others = [x for x in same if x != fake]
                    if others:
                        tf = label(same_pass_springs(by_site, fake, others, index), date)
                        f1, f2 = (
                            calendar_effects(tf, date) if eligible is not None else (effect(tf)[0], second_after(tf))
                        )
                        placebo_rows.append(
                            {
                                "spill_id": spill_id,
                                "index": index,
                                "test": "same-line spot",
                                "site_id": fake,
                                "E1": f1,
                                "E2": f2,
                            }
                        )
                placebo_rows += exchange_rows(by_site, spill_id, site, same, index, date, eligible is not None)  # D50
                moved = date - pd.DateOffset(years=2)
                ts = label(same_pass_springs(by_site, site, same, index), moved)
                s1, s2 = calendar_effects(ts, moved) if eligible is not None else (effect(ts)[0], second_after(ts))
                placebo_rows.append(
                    {"spill_id": spill_id, "index": index, "test": "date two years earlier", "E1": s1, "E2": s2}
                )
            V = spring_vals[index]
            for fake in regional:
                others = [x for x in regional if x != fake and x in V.index]
                if fake in V.index and others:
                    t = pd.DataFrame({"year": V.columns, "d": (V.loc[fake] - V.loc[others].mean()).to_numpy()})
                    e1f, _, _, _ = effect(label(t, date))
                    placebo_rows.append(
                        {"spill_id": spill_id, "index": index, "test": "regional spot", "site_id": fake, "E1": e1f}
                    )
    eff = pd.DataFrame(effect_rows).merge(
        spills[["date", "barrels", "commodity_group", "cause", "ecoregion", "reports"]],
        left_on="spill_id",
        right_index=True,
        how="left",
    )
    return m, reasons, pd.DataFrame(springs_rows), eff, pd.DataFrame(placebo_rows), by_site


def perm_p(sub, fakes, rng, draws, tail):
    """As spills.perm_p (one fake per spill, drawn at random, many times), with the tail chosen per index: 'low' asks
    how often fake sets are at least as negative as the real mean; 'two' doubles the smaller tail."""
    pool = {s: g["E1"].dropna().to_numpy() for s, g in fakes.groupby("spill_id")}
    spills = [s for s in sub["spill_id"] if s in pool and len(pool[s])]
    if len(spills) < 3:
        return "n/a"
    real = sub.set_index("spill_id").loc[spills, "E1"].mean()
    sims = np.array([np.mean([pool[s][rng.integers(len(pool[s]))] for s in spills]) for _ in range(draws)])
    lo, hi = (np.sum(sims <= real) + 1) / (draws + 1), (np.sum(sims >= real) + 1) / (draws + 1)
    p = lo if tail == "low" else min(1.0, 2 * min(lo, hi))
    return f"{p:.4f} (n={len(spills)}{'' if tail == 'low' else ', two-sided'})"


def across(eff, pla, rng, draws, config):
    """Across spills, per index and group: mean E1 (bootstrap), median, Wilcoxon, the fake-spill p-values and the date
    moved two years. Plan D50: the median's bootstrap interval and the randomization test, from their own generator."""
    from scipy import stats

    rng50 = np.random.default_rng(D50_SEED)
    rows = []
    groups = [
        ("all", lambda e: e),
        ("50 barrels or more", lambda e: e[e["barrels"] >= 50]),
        ("2010 to mid-2018 (new with Landsat)", lambda e: e[e["date"] < S2_START]),
        ("mid-2018 on (also in Sentinel-2)", lambda e: e[e["date"] >= S2_START]),
    ]
    for index in INDICES:
        e = eff[eff["index"] == index].dropna(subset=["E1"])
        for name, pick in groups:
            sub = pick(e)
            if len(sub) < 3:
                continue
            boot = [rng.choice(sub["E1"].to_numpy(), len(sub)).mean() for _ in range(2000)]
            shift = pla[
                (pla["index"] == index)
                & (pla["test"] == "date two years earlier")
                & pla["spill_id"].isin(sub["spill_id"])
            ]["E1"].dropna()
            md = median_interval(sub["E1"], rng50)
            ex = exchange_cell(sub.set_index("spill_id")["E1"], pla[pla["index"] == index], "E1", rng50, TAIL[index])
            rows.append(
                {
                    **config,
                    "index": index,
                    "spills": name,
                    "n": len(sub),
                    "mean_E1": sub["E1"].mean(),
                    "lo95": float(np.quantile(boot, 0.025)),
                    "hi95": float(np.quantile(boot, 0.975)),
                    "median_E1": sub["E1"].median(),
                    "median_lo95": md["lo95"],
                    "median_hi95": md["hi95"],
                    "randomization_p": ex[0],
                    "randomization_n_enter": ex[1],
                    "randomization": ex[2],
                    "wilcoxon_p": stats.wilcoxon(sub["E1"]).pvalue,
                    "perm_p_same_line": perm_p(
                        sub, pla[(pla["index"] == index) & (pla["test"] == "same-line spot")], rng, draws, TAIL[index]
                    ),
                    "perm_p_regional": perm_p(
                        sub, pla[(pla["index"] == index) & (pla["test"] == "regional spot")], rng, draws, TAIL[index]
                    ),
                    "date_shift_mean_E1": shift.mean(),
                    "date_shift_n": len(shift),
                }
            )
    return rows


def detection(by_site, m, spills, a, rng, config):
    """D29 on the Landsat record: score = (first spring after - before median) / pooled spread; flag at <= threshold."""
    rows, scores = [], []
    for index in DETECT:
        s = det.series(by_site, m, spills, index)
        if s.empty:
            continue
        s = s[(s["springs_before"] >= 2) & s["first_after"].notna()].copy()
        dev = np.concatenate([np.abs(np.asarray(v) - md) for v, md in zip(s["before_values"], s["before_median"])])
        spread = 1.4826 * np.median(dev)
        s["score"] = (s["first_after"] - s["before_median"]) / spread
        scores.append(s.drop(columns="before_values").assign(pooled_spread=spread, **config))
        for subset, part in (("all spills", s), ("50 barrels or more", s[s["barrels"] >= 50])):
            d_, fa, area, n_real, n_fake = det.rates(part, a.threshold)
            ids = part["spill_id"].unique()
            groups = part.groupby("spill_id").indices
            boot = []
            for _ in range(a.boot):
                pick = rng.choice(ids, len(ids))
                boot.append(det.rates(part.iloc[np.concatenate([groups[i] for i in pick])], a.threshold)[:3])
            lo, hi = np.nanpercentile(np.array(boot, float), [2.5, 97.5], axis=0)
            rows.append(
                {
                    **config,
                    "index": index,
                    "spills": subset,
                    "real_spills": n_real,
                    "fake_spills": n_fake,
                    "pooled_spread": spread,
                    "detection_rate": d_,
                    "det_lo": lo[0],
                    "det_hi": hi[0],
                    "false_alarm_rate": fa,
                    "fa_lo": lo[1],
                    "fa_hi": hi[1],
                    "roc_area": area,
                    "auc_lo": lo[2],
                    "auc_hi": hi[2],
                }
            )
    return rows, scores


def cross_sensor(eff_l, spills, rng):
    """Landsat against Sentinel-2 NDVI E1 for spills in both records, across spills only."""
    from scipy import stats

    s2 = pd.read_csv(S2 / "effects.csv")
    s2 = s2[s2["index"] == "NDVI"][["spill_id", "E1"]].rename(columns={"E1": "E1_s2"})
    s2_ids = pd.read_parquet(P / "outputs" / "agent" / "spills.parquet")[["spill_id", "report_number"]]
    s2 = s2.merge(s2_ids, on="spill_id")
    l8 = eff_l[eff_l["index"] == "NDVI"][["spill_id", "E1"]].rename(columns={"E1": "E1_landsat"})
    l8 = l8.merge(spills[["report_number"]], left_on="spill_id", right_index=True)
    j = l8.merge(s2, on=["spill_id", "report_number"]).dropna()
    if len(j) < 5:
        return {"n": len(j)}
    boot = []
    for _ in range(2000):
        k = j.iloc[rng.integers(0, len(j), len(j))]
        boot.append(stats.spearmanr(k["E1_landsat"], k["E1_s2"]).statistic)
    lo, hi = np.nanpercentile(boot, [2.5, 97.5])
    return {
        "n": len(j),
        "pearson_r": stats.pearsonr(j["E1_landsat"], j["E1_s2"]).statistic,
        "spearman_rho": stats.spearmanr(j["E1_landsat"], j["E1_s2"]).statistic,
        "rho_lo": lo,
        "rho_hi": hi,
        "same_sign_share": float((np.sign(j["E1_landsat"]) == np.sign(j["E1_s2"])).mean()),
        "mean_E1_landsat": j["E1_landsat"].mean(),
        "mean_E1_s2": j["E1_s2"].mean(),
    }


def h3(a):
    """H3 in Landsat: every distance ring alone, against the spots matched on the 50 m circle (strict), into
    --out/<ring>/, then spills.h3_report (the same tests and decision rule as Sentinel-2)."""
    files = [STATS / f"spills_2010_landsat_per_image_{y}.csv" for y in a.springs]
    missing = [f.name for f in files if not f.exists()]
    if missing and not a.allow_missing:
        raise SystemExit(
            f"springs not synced yet: {missing} (every spring is always measured; --allow-missing for a test)"
        )
    files = [f for f in files if f.exists()]
    spills = pyogrio.read_dataframe(ZONES, layer="spills_matched", read_geometry=False).set_index("spill_id")
    spills["date"] = pd.to_datetime(spills["date"])
    sites = pyogrio.read_dataframe(ZONES, layer="sites", read_geometry=False)
    spills, sites = apply_events(spills, events_table(), sites)  # plan D50 (a), before the tests
    if a.h3_report_only:
        effects = {r: pd.read_csv(a.out / r / "effects.csv") for r in H3_RINGS}
        placebos = {r: pd.read_csv(a.out / r / "placebos.csv") for r in H3_RINGS}
        springs = {r: pd.read_csv(a.out / r / "spill_springs.csv") for r in H3_RINGS}
    else:
        print(f"H3: {len(spills)} spills, {len(sites):,} sites; reading {len(files)} springs:")
        data = read_passes(files, {"50m": CIRCLES["50m"], **H3_RINGS})
        effects, placebos, springs = {}, {}, {}
        for ring in H3_RINGS:
            m, reasons, sp, eff, pla, by_site = run(
                data[ring][0], data["50m"][1], CIRCLES["50m"][0], sites, spills, a, "strict"
            )
            (a.out / ring).mkdir(parents=True, exist_ok=True)
            m.to_csv(a.out / ring / "matches.csv", index=False)
            eff.to_csv(a.out / ring / "effects.csv", index=False)
            pla.to_csv(a.out / ring / "placebos.csv", index=False)
            sp.to_csv(a.out / ring / "spill_springs.csv", index=False)
            effects[ring], placebos[ring], springs[ring] = eff, pla, sp
            print(
                f"  ring {ring} m: {eff.loc[eff['index'] == 'NDVI', 'E1'].notna().sum()} spills with an NDVI E1",
                flush=True,
            )
    geom = pyogrio.read_dataframe(ZONES, layer="spills_matched").set_index("spill_id")
    meta = event_meta(
        pd.DataFrame(
            {
                "x": geom.geometry.x,
                "y": geom.geometry.y,
                "date": pd.to_datetime(geom["date"]),
                "barrels": geom["barrels"],
            }
        )
    )  # EPSG:6579, meters; D50 event values
    merged = colocated(meta.loc[meta.index.isin(effects[next(iter(H3_RINGS))]["spill_id"])])
    s2_reports = set(h3_meta_s2()["report_number"])
    independent = set(spills.index[~spills["report_number"].astype(str).isin(s2_reports)])
    h3_report(
        effects,
        placebos,
        springs,
        a.out,
        "Landsat 5/7/8/9, 30 m, spills since 2010",
        H3_INDICES,
        kept_by_rules("Landsat (2010 on)", "spills_2010_v2"),
        merged,
        independent,
    )
    h3_combined()


def main(a):
    files = [STATS / f"spills_2010_landsat_per_image_{y}.csv" for y in a.springs]
    missing = [f.name for f in files if not f.exists()]
    if missing and not a.allow_missing:
        raise SystemExit(
            f"springs not synced yet: {missing} (every spring is always measured; --allow-missing for a test)"
        )
    files = [f for f in files if f.exists()]
    a.out.mkdir(parents=True, exist_ok=True)
    spills = pyogrio.read_dataframe(ZONES, layer="spills_matched", read_geometry=False).set_index("spill_id")
    spills["date"] = pd.to_datetime(spills["date"])
    sites = pyogrio.read_dataframe(ZONES, layer="sites", read_geometry=False)
    spills, sites = apply_events(spills, events_table(), sites)  # plan D50 (a), before the tests
    print(f"{len(spills)} spills, {len(sites):,} sites; reading {len(files)} springs:")
    data = read_passes(files)
    rng = np.random.default_rng(392)
    summary, detect, all_scores, matched, cross = [], [], [], [], {}
    for circle, (passes, landcover) in data.items():
        passes.to_parquet(a.out / f"site_passes_{circle}_hidden_until_photo_check.parquet", index=False)
        for matching in MATCHING:
            config = {"circle": circle, "matching": matching}
            tag = f"{circle}_{matching}"
            m, reasons, sp, eff, pla, by_site = run(passes, landcover, CIRCLES[circle][0], sites, spills, a, matching)
            n_same = m[m["kind"] == "same line"].groupby("spill_id").size()
            matched.append(
                {
                    **config,
                    "spills_with_same_line_spots": int((n_same > 0).sum()),
                    "median_spots": float(n_same.median()) if len(n_same) else 0,
                    "left_out": "; ".join(f"{k} {v:,}" for k, v in reasons["reason"].value_counts().items())
                    if len(reasons)
                    else "",
                }
            )
            m.to_csv(a.out / f"matches_{tag}.csv", index=False)
            sp.to_csv(a.out / f"spill_springs_{tag}_hidden_until_photo_check.csv", index=False)
            eff.to_csv(a.out / f"effects_{tag}_hidden_until_photo_check.csv", index=False)
            pla.to_csv(a.out / f"placebos_{tag}.csv", index=False)
            summary += across(eff, pla, rng, a.draws, config)
            if matching == "strict":
                r, s = detection(by_site, m, spills, a, rng, config)
                detect += r
                all_scores += s
                cross[circle] = cross_sensor(eff, spills, rng)
            print(f"  {tag}: {int((n_same > 0).sum())} spills matched", flush=True)
    pd.DataFrame(summary).to_csv(a.out / "summary.csv", index=False)
    pd.DataFrame(detect).to_csv(a.out / "detection.csv", index=False)
    pd.DataFrame(matched).to_csv(a.out / "matching.csv", index=False)
    pd.DataFrame([{"landsat_circle": k, **v} for k, v in cross.items()]).to_csv(a.out / "cross_sensor.csv", index=False)
    if all_scores:
        pd.concat(all_scores).to_csv(a.out / "detection_scores_hidden_until_photo_check.csv", index=False)
    write_summary(a, files, pd.DataFrame(summary), pd.DataFrame(detect), pd.DataFrame(matched), cross)


def write_summary(a, files, t, d, mt, cross):
    springs = sorted(int(f.stem.rsplit("_", 1)[1]) for f in files)
    L = [
        f"# Spills back to 2010 in Landsat (plan D30; {pd.Timestamp.today():%Y-%m-%d})",
        "",
        f"Springs {springs[0]}-{springs[-1]} ({len(springs)} of {len(SPRINGS)}"
        f"{'' if len(springs) == len(SPRINGS) else ': TEST RUN, NOT ALL SPRINGS'}). Landsat 5/7/8/9 surface reflectance, "
        f"TM and ETM+ harmonized to OLI (Roy et al. 2016). {NO_RED_EDGE} E1 = first spring after minus the mean of the "
        "springs before, spill circle minus its matched same-line spots in the same pass. Negative NDVI = lost more green. "
        "Across spills; each spill's own values are in the effects files and in outputs/checks/Spill results by spill.xlsx. First results, not findings.",
        "",
        "## Matching",
        "",
        "| Circle | Matching | Spills with same-line spots | Median spots | Left out (site checks) |",
        "|---|---|---|---|---|",
    ]
    for r in mt.itertuples():
        L.append(
            f"| {r.circle} | {r.matching} | {r.spills_with_same_line_spots} | {r.median_spots:.0f} | {r.left_out} |"
        )
    for circle in CIRCLES:
        for matching in MATCHING:
            sub = t[(t["circle"] == circle) & (t["matching"] == matching)] if len(t) else t
            if sub.empty:
                continue
            main = " (main)" if (circle, matching) == ("100m", "strict") else ""
            L += [
                "",
                f"## {circle} circle, {matching} matching{main}",
                "",
                "| Index | Spills | n | Mean E1 [95%] | Median [95%] | Wilcoxon p | Fake spills: randomization p (D50) | "
                "Fake spills p, same line (before D50, too narrow) | Fake spills p, regional | Date two years earlier |",
                "|---|---|---|---|---|---|---|---|---|---|",
            ]
            for r in sub.itertuples():
                L.append(
                    f"| {r.index} | {r.spills} | {r.n} | {r.mean_E1:+.4f} [{r.lo95:+.4f}, {r.hi95:+.4f}] | {r.median_E1:+.4f} "
                    f"[{r.median_lo95:+.4f}, {r.median_hi95:+.4f}] | {r.wilcoxon_p:.3f} | {r.randomization} | "
                    f"{r.perm_p_same_line} | {r.perm_p_regional} | {r.date_shift_mean_E1:+.4f} (n={r.date_shift_n}) |"
                )
    if len(d):
        L += [
            "",
            "## Detection test (D29) on the Landsat record, strict matching",
            "",
            f"Flag at {a.threshold:g} pooled spreads below the site's own springs before. Fake spills = matched spots on the "
            "real date. Read the ROC area first (plan D50): the fake spills vary less than real spills, so the "
            "false-alarm rate is understated and a rate at a fixed share of fakes is inflated.",
            "",
            "| Circle | Index | Spills | Real / fake | ROC area [95%] | Detection [95%] | False alarms [95%] (understated) |",
            "|---|---|---|---|---|---|---|",
        ]
        for r in d.itertuples():
            L.append(
                f"| {r.circle} | {r.index} | {r.spills} | {r.real_spills} / {r.fake_spills} | {r.roc_area:.2f} [{r.auc_lo:.2f}, {r.auc_hi:.2f}] | "
                f"{r.detection_rate:.0%} [{r.det_lo:.0%}, {r.det_hi:.0%}] | {r.false_alarm_rate:.0%} [{r.fa_lo:.0%}, {r.fa_hi:.0%}] |"
            )
    L += [
        "",
        "## Cross-sensor check: the same spills in Landsat and Sentinel-2 (NDVI E1, strict)",
        "",
        "Sentinel-2: spills_9springs (50 m circle, 10 m pixels). Across spills only.",
        "",
        "| Landsat circle | Spills in both | Spearman rho [95%] | Pearson r | Same sign | Mean E1 Landsat / Sentinel-2 |",
        "|---|---|---|---|---|---|",
    ]
    for circle, c in cross.items():
        if c.get("n", 0) >= 5:
            L.append(
                f"| {circle} | {c['n']} | {c['spearman_rho']:.2f} [{c['rho_lo']:.2f}, {c['rho_hi']:.2f}] | {c['pearson_r']:.2f} | "
                f"{c['same_sign_share']:.0%} | {c['mean_E1_landsat']:+.4f} / {c['mean_E1_s2']:+.4f} |"
            )
        else:
            L.append(f"| {circle} | {c.get('n', 0)} | too few | | | |")
    (a.out / "SUMMARY.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


# ---- D48: the re-matched spills on natural land ---------------------------------------------------------------------
def v2_files_and_fixed(springs):
    """The Landsat exports (each spring, each of the four uploads) and fixed values for the v2 sites."""
    files = [STATS / f"spills_2010{part}_landsat_per_image_{y}.csv" for y in springs for part in V2_PARTS]
    missing = [f.name for f in files if not f.exists()]
    if missing:
        raise SystemExit(f"exports not synced: {missing}")
    fixed = pd.concat([pd.read_csv(STATS / f"spills_2010{part}_fixed.csv") for part in V2_PARTS], ignore_index=True)
    return files, fixed.drop_duplicates("zone_id")


def h2(a):
    """H2 in Landsat (D48): the 50 m circle with strict matching; the main run, the 90%-natural sensitivity and the
    wetland group, then spills.h2_report (with the spills not in the Sentinel-2 set as the independent part) and
    h2_combined."""
    from spills import NATURAL_STRICT

    files, fixed = v2_files_and_fixed(a.springs)
    a.out.mkdir(parents=True, exist_ok=True)
    inputs, pop = v2_inputs("Landsat", files, fixed)
    spills = inputs["spills"]
    s2_reports = set(v2_record("spills_statewide_v2")[1]["report_number"])
    independent = set(spills.index[~spills["report_number"].isin(s2_reports)])
    if a.h2_report_only:
        runs = h2_saved(a.out)
    else:
        runs, data = {}, None
        for name, kw in (("main", {}), ("strict", {"threshold": NATURAL_STRICT}), ("wetland", {"wetland": True})):
            run_inputs = inputs if name == "main" else v2_inputs("Landsat", files, fixed, **kw)[0]
            if data is None:
                print(f"H2 Landsat: reading {len(files)} exports:")
                data = read_passes(files, {"50m": CIRCLES["50m"]}, set(inputs["sites"]["site_id"]))
            passes, landcover = data["50m"]
            m, reasons, sp, eff, pla, _ = run(
                passes,
                landcover,
                CIRCLES["50m"][0],
                run_inputs["sites"],
                spills,
                a,
                "strict",
                fixed,
                run_inputs["eligible"],
            )
            out = a.out if name == "main" else a.out / name
            out.mkdir(parents=True, exist_ok=True)
            for tab, x in (
                ("matches", m),
                ("left_out", reasons),
                ("spill_springs", sp),
                ("effects", eff),
                ("placebos", pla),
            ):
                x.to_csv(out / f"{tab}.csv", index=False)
            runs[name] = (eff, pla)
            print(f"  {name}: {eff.loc[eff['index'] == 'NDVI', 'E1'].notna().sum()} spills with an NDVI E1", flush=True)
    pop.to_csv(a.out / "spills_population.csv")
    h2_report(
        runs, pop, spills, a.out, "Landsat", np.random.default_rng(392), old=old_h2("Landsat"), independent=independent
    )
    h2_combined()


def h3_natural(a):
    """H3 again in Landsat on the re-matched spills on natural land (D48): every ring of the spill site and its spots
    at least half natural."""
    files, fixed = v2_files_and_fixed(a.springs)
    inputs, pop = v2_inputs("Landsat", files, fixed, rings=True)
    spills = inputs["spills"]
    a.out.mkdir(parents=True, exist_ok=True)
    if a.h3_report_only:
        effects = {r: pd.read_csv(a.out / r / "effects.csv") for r in H3_RINGS}
        placebos = {r: pd.read_csv(a.out / r / "placebos.csv") for r in H3_RINGS}
        springs = {r: pd.read_csv(a.out / r / "spill_springs.csv") for r in H3_RINGS}
    else:
        print(f"H3 (D48) Landsat: reading {len(files)} exports:")
        data = read_passes(files, {"50m": CIRCLES["50m"], **H3_RINGS}, set(inputs["sites"]["site_id"]))
        effects, placebos, springs = {}, {}, {}
        for ring in H3_RINGS:
            m, reasons, sp, eff, pla, _ = run(
                data[ring][0],
                data["50m"][1],
                CIRCLES["50m"][0],
                inputs["sites"],
                spills,
                a,
                "strict",
                fixed,
                inputs["eligible"],
            )
            (a.out / ring).mkdir(parents=True, exist_ok=True)
            for tab, x in (
                ("matches", m),
                ("left_out", reasons),
                ("spill_springs", sp),
                ("effects", eff),
                ("placebos", pla),
            ):
                x.to_csv(a.out / ring / f"{tab}.csv", index=False)
            effects[ring], placebos[ring], springs[ring] = eff, pla, sp
            print(
                f"  ring {ring} m: {eff.loc[eff['index'] == 'NDVI', 'E1'].notna().sum()} spills with an NDVI E1",
                flush=True,
            )
    pop.to_csv(a.out / "spills_population.csv")
    all_rings = pd.concat([effects[r].assign(ring=r) for r in H3_RINGS])
    merged = merged_in(all_rings, spills, rings=True)
    s2_spills = v2_record("spills_statewide_v2")[1]
    independent = set(spills.index[~spills["report_number"].isin(set(s2_spills["report_number"]))])
    h3_report(
        effects,
        placebos,
        springs,
        a.out,
        "Landsat 5/7/8/9, 30 m, re-matched spills on natural land (D48)",
        H3_INDICES,
        None,
        merged,
        independent,
        combined=H3_V2_SUMMARY,
    )
    with open(a.out / "SUMMARY.md", "a", encoding="utf-8") as fh:
        fh.write("\n" + "\n".join(population_lines(pop, all_rings, merged, rings=True)))
    h3_combined(H3_V2_OUT, H3_V2_SUMMARY, "re-matched spills on natural land, D48")


# ---- Every spill, explored (Oct 21, 2026) ---------------------------------------------------------------------------
# Every spill is examined with no prior judgment: NAIP imagery and readings, whatever the land cover.
EVERY_OUT = SPILL_R / "every_spill"
NLCD_NAMES = {
    11: "Open water",
    21: "Developed, open space",
    22: "Developed, low",
    23: "Developed, medium",
    24: "Developed, high",
    31: "Barren",
    41: "Deciduous forest",
    42: "Evergreen forest",
    43: "Mixed forest",
    52: "Shrub/scrub",
    71: "Grassland",
    81: "Pasture/hay",
    82: "Cultivated crops",
    90: "Woody wetlands",
    95: "Herbaceous wetlands",
}
EVERY_INDICES = {"Landsat": ["NDVI", "NDMI", "SAVI", "MNDWI", "BSI"], "Sentinel-2": ["NDVI", "NDMI", "NDRE", "BSI"]}
NAIP_MIN_DAYS = 60  # the after photo: at least this long after the spill (as the photo check)


def spill_readings(sensor, passes, sites, spills) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Every spill's readings in one sensor, whatever its land cover: its own 50 m circle each spring (the median of the
    spring's clear passes, spills.spring_values) and, where its line has other spots (any land cover), the spill minus
    the spots' mean in the same passes (spills.same_pass_springs); each spring labeled before/after the spill
    (spills.label). Returns (spring rows, one row per spill and index with the before/after summaries)."""
    from spills import calendar_effects, label, same_pass_springs, spring_values

    by_site = {s: g.set_index(["date", "orbit"]) for s, g in passes.groupby("site_id")}
    rows, summ = [], []
    for index in EVERY_INDICES[sensor]:
        own = spring_values(passes, index)
        for sid, r in spills.iterrows():
            site, date = f"{sid}_spill", pd.Timestamp(r["date"])
            if site not in own.index:
                continue
            t = pd.DataFrame({"year": own.columns, "own": own.loc[site].to_numpy()}).dropna()
            spots = sites.loc[(sites["spill_id"] == sid) & (sites["site"] == "candidate"), "site_id"].tolist()
            spots = [s for s in spots if s in by_site]
            d = same_pass_springs(by_site, site, spots, index) if spots else pd.DataFrame()
            t = t.merge(d.reindex(columns=["year", "d", "spots", "passes"]), on="year", how="left")
            t = label(t, date)
            o1, o2 = calendar_effects(t.assign(d=t["own"]), date)  # the site's own change
            e1, e2 = calendar_effects(t, date) if t["d"].notna().any() else (np.nan, np.nan)  # against its spots
            pre, post = t[t["status"] == "before"], t[t["status"] == "after"].sort_values("year")
            summ.append(
                {
                    "spill_id": sid,
                    "sensor": sensor,
                    "index": index,
                    "spots": len(spots),
                    "own_before": pre["own"].mean(),
                    "own_first_after": post["own"].iloc[0] if len(post) else np.nan,
                    "own_change_E1": o1,
                    "own_change_E2": o2,
                    "vs_spots_E1": e1,
                    "vs_spots_E2": e2,
                    "springs_before": len(pre),
                    "springs_after": len(post),
                }
            )
            rows += [{"spill_id": sid, "sensor": sensor, "index": index, **x} for x in t.to_dict("records")]
        print(f"  {sensor} {index}: done", flush=True)
    return pd.DataFrame(rows), pd.DataFrame(summ)


def naip_photos(spills: pd.DataFrame, out: Path) -> dict:
    """Each spill's NAIP photos (discovery/photo_check.py): the last flight before the spill and the first one at least
    NAIP_MIN_DAYS after it, from the same season when there is one (within 45 days of the calendar year, as the photo
    check), else the first after; whichever exist. A 200 m square, both photos stretched together (one alone with its
    own stretch), with the 50 m circle, saved as out/naip/<spill>_before.png and _after.png. Raw downloads are cached in
    out/naip cache. Returns {spill_id: {"before": date or None, "after": date or None}}."""
    import hashlib
    import ee

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "discovery"))
    import photo_check as pc
    from common.config import EE_PROJECT

    ee.Initialize(project=EE_PROJECT)
    pts = pd.DataFrame(
        {"site_id": [f"{s}_spill" for s in spills.index], "x": spills["x"].to_numpy(), "y": spills["y"].to_numpy()}
    )
    dates = pc.point_dates(ee, pts)
    chips, when = [], {}
    for sid, r in spills.iterrows():
        have = dates.loc[dates["site_id"] == f"{sid}_spill", "date"].drop_duplicates().sort_values()
        date = pd.Timestamp(r["date"])
        before, after = have[have < date], have[have >= date + pd.Timedelta(days=NAIP_MIN_DAYS)]
        a = before.iloc[-1] if len(before) else None
        same = [
            x
            for x in after
            if a is not None
            and x.year > a.year
            and min(abs(x.dayofyear - a.dayofyear), 365 - abs(x.dayofyear - a.dayofyear)) <= 45
        ]
        b = same[0] if same else (after.iloc[0] if len(after) else None)
        when[sid] = {"before": a, "after": b}
        for photo, d in (("A", a), ("B", b)):
            if d is not None:
                chips.append(
                    {
                        "spill_id": sid,
                        "site_id": f"{sid}_spill",
                        "x": r["x"],
                        "y": r["y"],
                        "photo": photo,
                        "year": d.year,
                        "date_shown": d,
                    }
                )
    chips = pd.DataFrame(chips)
    tiles = pc.chip_tiles(ee, chips)
    cache = out / "naip cache"
    cache.mkdir(parents=True, exist_ok=True)
    raw = {}
    for r, t in zip(chips.itertuples(), tiles):
        ref = r.date_shown + pd.Timedelta(days=1) if r.photo == "A" else r.date_shown
        order, _ = pc.stack(t, r.photo, ref, 0)
        if not order:
            continue
        tag = hashlib.sha1(f"{r.site_id}|{r.photo}|{'|'.join(u['id'] for u in order)}".encode()).hexdigest()[:10]
        f = cache / f"{r.site_id}_{r.photo}_{tag}.npy"
        raw[(r.spill_id, r.photo)] = np.load(f) if f.exists() else pc.thumb(ee, r.x, r.y, order)
        if not f.exists():
            np.save(f, raw[(r.spill_id, r.photo)])
    (out / "naip").mkdir(parents=True, exist_ok=True)
    for sid in spills.index:
        a, b = raw.get((sid, "A")), raw.get((sid, "B"))
        if a is None and b is None:
            continue
        sa, sb = pc.stretch(a if a is not None else b, b if b is not None else a)
        for rgb, have, ab in ((sa, a is not None, "before"), (sb, b is not None, "after")):
            if have:
                pc.save_png(rgb, out / "naip" / f"{sid}_{ab}.png")
            else:
                when[sid][ab] = None
    n2 = sum(1 for w in when.values() if w["before"] is not None and w["after"] is not None)
    n1 = sum(1 for w in when.values() if (w["before"] is None) != (w["after"] is None))
    print(f"NAIP: {n2} spills with photos before and after, {n1} with one of the two", flush=True)
    return when


def every_spill_atlas(out: Path = EVERY_OUT):
    """The atlas from the saved every-spill files (every_spill.csv, readings.csv, naip/): one page per spill, by date,
    with its NAIP photos before and after (whichever exist), NDVI each spring in both satellites with the spots on its
    line, and its readings table. Photos are embedded at 300 px so the PDF stays light."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.ticker import MaxNLocator
    from PIL import Image

    t = pd.read_csv(out / "every_spill.csv", parse_dates=["date"]).set_index("spill_id")
    readings = pd.read_csv(out / "readings.csv")

    def fmt(v, k=3):
        return "" if pd.isna(v) else f"{v:+.{k}f}"

    with PdfPages(out / "atlas.pdf") as pdf:
        for sid, r in t.sort_values("date").iterrows():
            fig = plt.figure(figsize=(11, 8.5))
            date = r["date"]
            bbl = f"{r['barrels']:g} barrels" if pd.notna(r["barrels"]) else "barrels not reported"
            prod = r["commodity_group"] if isinstance(r["commodity_group"], str) else "product not reported"
            fig.text(
                0.04,
                0.955,
                f"{sid} · {date:%B %d, %Y} · {bbl} · {prod}",
                fontsize=15,
                fontweight="bold",
                color="#500000",
            )
            fig.text(
                0.04,
                0.925,
                f"{r['ecoregion']} · cause: {str(r['cause']).lower()} · land cover at the site: "
                f"{r['land_cover'] if isinstance(r['land_cover'], str) else 'unknown'}",
                fontsize=10,
                color="#333333",
            )
            for k, ab in enumerate(("before", "after")):
                ax = fig.add_axes([0.04 + k * 0.235, 0.47, 0.22, 0.4])
                f = out / "naip" / f"{sid}_{ab}.png"
                d = r.get(f"naip_{ab}")
                if f.exists():
                    ax.imshow(np.asarray(Image.open(f).convert("RGB").resize((300, 300), Image.LANCZOS)))
                    ax.set_title(
                        f"NAIP {ab}: {pd.Timestamp(d):%b %Y}" if isinstance(d, str) else f"NAIP {ab}", fontsize=10
                    )
                else:
                    ax.text(
                        0.5,
                        0.5,
                        f"no NAIP photo {ab}\nthe spill" + (" yet" if ab == "after" else ""),
                        ha="center",
                        va="center",
                        fontsize=10,
                        color="#5f5f5f",
                        transform=ax.transAxes,
                    )
                ax.set_xticks([])
                ax.set_yticks([])
            ax = fig.add_axes([0.56, 0.5, 0.41, 0.36])
            x = (date - pd.Timestamp(f"{date.year}-01-01")).days / 365.25 + date.year
            for sensor, color in (("Landsat", "#8a8580"), ("Sentinel-2", "#500000")):
                d = readings[
                    (readings["spill_id"] == sid) & (readings["sensor"] == sensor) & (readings["index"] == "NDVI")
                ].sort_values("year")
                if len(d):
                    ax.plot(d["year"], d["own"], color=color, lw=1.6, marker="o", ms=3, label=f"spill site, {sensor}")
                    if d["spots"].notna().any():
                        ax.plot(d["year"], d["spots"], color=color, lw=1, ls="--", label=f"spots on its line, {sensor}")
            ax.axvline(x, color="#1a1a1a", lw=0.8, ls=":")
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.set_title("NDVI each spring (dotted line: the spill)", fontsize=10, loc="left")
            ax.tick_params(labelsize=8)
            ax.legend(fontsize=7, frameon=False, loc="lower left")
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            cols = ["Sensor", "Index", "Before (mean)", "First spring after", "Change", "Change vs. spots", "Spots"]
            body = []
            for sensor, tag in (("Landsat", "L"), ("Sentinel-2", "S")):
                for index in EVERY_INDICES[sensor]:
                    bef, aft = r.get(f"{tag}_{index}_own_before"), r.get(f"{tag}_{index}_own_first_after")
                    if pd.isna(bef) and pd.isna(aft):
                        continue
                    body.append(
                        [
                            sensor,
                            index,
                            fmt(bef),
                            fmt(aft),
                            fmt(r.get(f"{tag}_{index}_own_change_E1")),
                            fmt(r.get(f"{tag}_{index}_vs_spots_E1")),
                            "" if pd.isna(r.get(f"{tag}_spots")) else f"{int(r[f'{tag}_spots'])}",
                        ]
                    )
            ax = fig.add_axes([0.04, 0.07, 0.93, 0.33])
            ax.axis("off")
            if body:
                tb = ax.table(cellText=body, colLabels=cols, loc="upper left", cellLoc="center", colLoc="center")
                tb.auto_set_font_size(False)
                tb.set_fontsize(9)
                tb.scale(1, 1.25)
            else:
                ax.text(0, 0.9, "No satellite readings for this site.", fontsize=10)
            pd_ = r.get("photo_dmg")
            check = (
                ""
                if not isinstance(pd_, str) or pd_ == "not checked"
                else f"Hand check: {pd_}{(' (' + r['photo_what'] + ')') if isinstance(r.get('photo_what'), str) and r['photo_what'] else ''}. "
            )
            fig.text(
                0.04,
                0.03,
                check + "Change = first spring after minus the springs before; vs. spots = the same, spill "
                "minus the mean of the other spots on its line (any land cover) in the same images. Exploratory.",
                fontsize=8,
                color="#5f5f5f",
            )
            pdf.savefig(fig)
            plt.close(fig)
    print(f"atlas: {len(t)} pages, {(out / 'atlas.pdf').stat().st_size / 1e6:.0f} MB", flush=True)


def every_spill(a):
    """Every spill report (175; 174 places), whatever its land cover, with no test and no pass/fail rule: its NAIP
    photos before and after (naip_photos) and its readings in both satellites (spill_readings): Landsat 2008-2026 (NDVI,
    NDMI, SAVI, MNDWI, BSI; 50 m circle) and Sentinel-2 2018-2026 (NDVI, NDMI, NDRE, BSI; 50 m circle, 10 m). Writes
    EVERY_OUT: every_spill.csv / .xlsx (one row per spill), readings.csv (every spring), naip/ (the photos), atlas.pdf
    (one page per spill: photos, NDVI over time, readings table) and SUMMARY.md."""
    import spills as s2m

    out = EVERY_OUT
    (out / "naip").mkdir(parents=True, exist_ok=True)
    sites, spills = v2_record("spills_2010_v2")
    sites2, spills2 = v2_record("spills_statewide_v2")
    files, _ = v2_files_and_fixed(a.springs)
    print(f"every spill, Landsat: {len(files)} exports, {len(set(sites['site_id'])):,} sites", flush=True)
    passes_l, lc_l = read_passes(files, {"50m": CIRCLES["50m"]}, set(sites["site_id"]))["50m"]
    files2, _ = s2m.s2_files_and_fixed()
    print("every spill, Sentinel-2:", flush=True)
    passes_s, _ = s2m.site_passes(None, files2, set(sites2["site_id"]))
    sp_l, sum_l = spill_readings("Landsat", passes_l, sites, spills)
    sp_s, sum_s = spill_readings("Sentinel-2", passes_s, sites2, spills2.loc[spills2.index.isin(spills.index)])
    readings = pd.concat([sp_l, sp_s], ignore_index=True)
    readings.to_csv(out / "readings.csv", index=False)
    summ = pd.concat([sum_l, sum_s], ignore_index=True)
    photos = naip_photos(spills, out)

    # one row per spill
    lc = (
        lc_l[lc_l["site_id"].str.endswith("_spill")]
        .sort_values(["pixels", "landcover"], ascending=[False, True], kind="stable")
        .drop_duplicates("site_id")
    )
    main_lc = lc.assign(spill_id=lc["site_id"].str[: -len("_spill")]).set_index("spill_id")["landcover"]
    t = spills[["date", "barrels", "commodity_group", "cause", "ecoregion"]].copy()
    t["land_cover"] = t.index.map(main_lc).map(NLCD_NAMES)
    for (sensor, index), g in summ.groupby(["sensor", "index"]):
        tag = "L" if sensor == "Landsat" else "S"
        g = g.set_index("spill_id")
        for col in ("own_before", "own_first_after", "own_change_E1", "vs_spots_E1", "vs_spots_E2"):
            t[f"{tag}_{index}_{col}"] = g[col]
        if index == "NDVI":
            t[f"{tag}_spots"] = g["spots"]
    t["naip_before"] = [
        photos[s]["before"].date() if photos.get(s, {}).get("before") is not None else None for s in t.index
    ]
    t["naip_after"] = [
        photos[s]["after"].date() if photos.get(s, {}).get("after") is not None else None for s in t.index
    ]
    web = P / "outputs" / "maps" / "Group 10 map data" / "Group 10 map data.gpkg"
    sp = pyogrio.read_dataframe(web, layer="spills", read_geometry=False).set_index("spill_id")
    t = t.join(sp[["test_group", "photo_dmg", "photo_what"]])
    t.index.name = "spill_id"
    t.reset_index().to_csv(out / "every_spill.csv", index=False)
    t.reset_index().to_excel(out / "every_spill.xlsx", index=False)

    every_spill_atlas(out)
    pd.concat(
        [
            spill_placebos("Landsat", passes_l, sites, spills, readings),
            spill_placebos("Sentinel-2", passes_s, sites2, spills2.loc[spills2.index.isin(spills.index)], readings),
        ],
        ignore_index=True,
    ).to_csv(out / "placebos.csv", index=False)
    every_spill_summary(out)


# Plan D50 (f): the every-spill exploration's chance level, from saved tables only (no Earth Engine)
PLACEBO_DRAWS = 2000


def spill_placebos(sensor, passes, sites, spills, readings) -> pd.DataFrame:
    """Plan D50 (f) for one sensor, on D50 events (apply_events): per event and index, E1 against the spots on its line
    (any land cover, as spill_readings) for (1) the real site at the event's date, (2) each spot on the line as a fake
    spill on that date, against the other spots (never the real site, which may be damaged): the same-line placebo, and
    (3) the real site with the date moved two years earlier, from the saved readings: the time placebo."""
    spills, sites = apply_events(spills, events_table(), sites)
    by_site = {s: g.set_index(["date", "orbit"]) for s, g in passes.groupby("site_id")}
    rd = readings[readings["sensor"] == sensor]
    rows = []
    for sid, r in spills.iterrows():
        date, site = pd.Timestamp(r["date"]), f"{sid}_spill"
        spots = [
            s for s in sites.loc[(sites["spill_id"] == sid) & (sites["site"] == "candidate"), "site_id"] if s in by_site
        ]
        moved = date - pd.DateOffset(years=2)
        for index in EVERY_INDICES[sensor]:
            if site in by_site and spots:
                e1, _ = calendar_effects(label(same_pass_springs(by_site, site, spots, index), date), date)
                rows.append(
                    {"spill_id": sid, "sensor": sensor, "index": index, "test": "real", "site_id": site, "E1": e1}
                )
            for fake in spots:
                others = [s for s in spots if s != fake]
                if others:
                    e1, _ = calendar_effects(label(same_pass_springs(by_site, fake, others, index), date), date)
                    rows.append(
                        {
                            "spill_id": sid,
                            "sensor": sensor,
                            "index": index,
                            "test": "same-line spot",
                            "site_id": fake,
                            "E1": e1,
                        }
                    )
            t = rd[(rd["spill_id"] == sid) & (rd["index"] == index)][["year", "d"]].dropna()
            if len(t):
                e1, _ = calendar_effects(label(t.reset_index(drop=True), moved), moved)
                rows.append(
                    {
                        "spill_id": sid,
                        "sensor": sensor,
                        "index": index,
                        "test": "date two years earlier",
                        "site_id": site,
                        "E1": e1,
                    }
                )
    print(f"  placebos {sensor}: {spills.shape[0]} events", flush=True)
    return pd.DataFrame(rows)


def placebo_shares(pla: pd.DataFrame, rng, draws: int = PLACEBO_DRAWS) -> pd.DataFrame:
    """Per sensor and index: the share of events below their spots at the real date, against the same-line placebo (one
    fake per event per draw, among the events that have fakes; mean and 95% range of the draws' shares, with the real
    share on those same events) and the time placebo."""
    rows = []
    for (sensor, index), g in pla.groupby(["sensor", "index"], sort=False):
        real = g[g["test"] == "real"].set_index("spill_id")["E1"].dropna()
        fakes = {s: f["E1"].dropna().to_numpy() for s, f in g[g["test"] == "same-line spot"].groupby("spill_id")}
        fakes = {s: v for s, v in fakes.items() if len(v)}
        moved = g[g["test"] == "date two years earlier"]["E1"].dropna()
        row = {"sensor": sensor, "index": index, "real_n": len(real), "real_share_below": float((real < 0).mean())}
        if len(fakes) >= 5:
            ids = list(fakes)
            share = np.array([np.mean([fakes[s][rng.integers(len(fakes[s]))] < 0 for s in ids]) for _ in range(draws)])
            same = real[real.index.isin(ids)]
            row |= {
                "placebo_events": len(ids),
                "placebo_fakes": int(sum(len(v) for v in fakes.values())),
                "placebo_share_below": float(share.mean()),
                "placebo_lo95": float(np.quantile(share, 0.025)),
                "placebo_hi95": float(np.quantile(share, 0.975)),
                "real_share_below_same_events": float((same < 0).mean()),
                "real_n_same_events": len(same),
            }
        row |= {"time_n": len(moved), "time_share_below": float((moved < 0).mean()) if len(moved) else np.nan}
        rows.append(row)
    return pd.DataFrame(rows)


def every_spill_placebos(a):
    """--every-spill-placebo: plan D50 (f) on the saved every-spill files, reading the passes again from the exports
    on disk (readings.csv holds only the spill sites, not the spots on their lines), then every_spill_summary."""
    import spills as s2m

    out = EVERY_OUT
    readings = pd.read_csv(out / "readings.csv")
    sites, spills = v2_record("spills_2010_v2")
    sites2, spills2 = v2_record("spills_statewide_v2")
    files, _ = v2_files_and_fixed(a.springs)
    print(f"every-spill placebos, Landsat: {len(files)} exports", flush=True)
    passes_l = read_passes(files, {"50m": CIRCLES["50m"]}, set(sites["site_id"]))["50m"][0]
    pla = [spill_placebos("Landsat", passes_l, sites, spills, readings)]
    del passes_l
    files2, _ = s2m.s2_files_and_fixed()
    print("every-spill placebos, Sentinel-2:", flush=True)
    passes_s, _ = s2m.site_passes(None, files2, set(sites2["site_id"]))
    pla.append(spill_placebos("Sentinel-2", passes_s, sites2, spills2.loc[spills2.index.isin(spills.index)], readings))
    pd.concat(pla, ignore_index=True).to_csv(out / "placebos.csv", index=False)
    every_spill_summary(out)


def every_spill_summary(out: Path = EVERY_OUT):
    """The every-spill SUMMARY.md from its saved files (every_spill.csv, and placebos.csv when it exists: D50 f)."""
    t = pd.read_csv(out / "every_spill.csv").set_index("spill_id")
    n = len(t)
    L = [
        "# Every spill, explored: NAIP photos and readings (no test, no pass/fail)",
        "",
        "Oct 21: every spill is examined with no prior judgment, whatever the land cover, with NAIP imagery and readings.",
        "",
        f"Spill reports: {n}. NAIP photos: {int((t['naip_before'].notna() & t['naip_after'].notna()).sum())} before and after, "
        f"{int((t['naip_before'].notna() != t['naip_after'].notna()).sum())} one of the two. With Landsat NDVI readings before and after: "
        f"{int(t['L_NDVI_own_change_E1'].notna().sum())}; Sentinel-2: {int(t['S_NDVI_own_change_E1'].notna().sum())}. "
        f"With other spots on their line: {int((t['L_spots'] > 0).sum())}.",
        "",
        "Spill events (plan D50): " + events_line(events_table(), set(t.index)) + " The tables below are per report, "
        "as first run; the chance levels further down are per event.",
        "",
        "Medians across every spill (change = first spring after minus before):",
        "",
    ]
    for sensor, tag in (("Landsat", "L"), ("Sentinel-2", "S")):
        for index in EVERY_INDICES[sensor]:
            own, vs = t[f"{tag}_{index}_own_change_E1"].dropna(), t[f"{tag}_{index}_vs_spots_E1"].dropna()
            if len(own):
                L.append(
                    f"- {sensor} {index}: own change {own.median():+.4f} (n={len(own)}, {(own < 0).mean():.0%} fell); "
                    f"vs. spots {vs.median():+.4f} (n={len(vs)}, {(vs < 0).mean():.0%} below their spots)"
                )
    f = out / "placebos.csv"
    if f.exists():
        sh = placebo_shares(pd.read_csv(f), np.random.default_rng(D50_SEED))
        sh.to_csv(out / "placebo_shares.csv", index=False)
        L += [
            "",
            "## How many would sit below their spots by chance? (plan D50 f)",
            "",
            "Same-line placebo: each spot on a spill's own line (the candidate spots, any land cover) treated as a "
            f"fake spill on the real date, against the other spots on the line (never the real site); one fake per "
            f"event per draw, {PLACEBO_DRAWS:,} draws (mean and 95% range of the draws' shares). Time placebo: the real "
            "site against its spots with the date moved two years earlier. Per D50 event. Exploratory: no matching, "
            "no pass/fail.",
            "",
            "| sensor | index | real date: share below their spots (events) | same events, real | same-line placebo: "
            "share below [95% of draws] (events, fakes) | time placebo, two years earlier: share below (events) |",
            "|---|---|---|---|---|---|",
        ]
        for r in sh.to_dict("records"):
            L.append(
                f"| {r['sensor']} | {r['index']} | {r['real_share_below']:.0%} ({r['real_n']}) | "
                + (
                    f"{r['real_share_below_same_events']:.0%} ({r['real_n_same_events']}) | {r['placebo_share_below']:.0%} "
                    f"[{r['placebo_lo95']:.0%}, {r['placebo_hi95']:.0%}] ({r['placebo_events']}, {r['placebo_fakes']})"
                    if pd.notna(r.get("placebo_share_below", np.nan))
                    else " | too few"
                )
                + f" | {r['time_share_below']:.0%} ({r['time_n']}) |"
            )
    else:
        L += ["", "Chance levels (plan D50 f): not yet run (python analysis/spills_landsat.py --every-spill-placebo)."]
    L += [
        "",
        "Files: every_spill.csv/.xlsx (one row per spill), readings.csv (every spring, both satellites, every index), "
        "naip/ (before and after photos), atlas.pdf (one page per spill), placebos.csv and placebo_shares.csv (D50 f).",
    ]
    (out / "SUMMARY.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--every-spill-atlas", action="store_true", help="rebuild the every-spill atlas from its saved files"
    )
    ap.add_argument(
        "--every-spill",
        action="store_true",
        help="every spill, any land cover, no test: NAIP photos and readings (EVERY_OUT)",
    )
    ap.add_argument(
        "--every-spill-placebo",
        action="store_true",
        help="plan D50 (f): the every-spill chance levels "
        "(same-line and time placebos) from the saved files and exports, no Earth Engine",
    )
    ap.add_argument("--out", type=Path, default=SPILL_R / "spills_landsat_2010")
    ap.add_argument("--springs", nargs="+", type=int, default=SPRINGS)
    ap.add_argument("--hand-m", type=float, default=2.0)
    ap.add_argument("--slope-deg", type=float, default=2.0)
    ap.add_argument("--draws", type=int, default=10000)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--threshold", type=float, default=-2.0)
    ap.add_argument("--allow-missing", action="store_true", help="test on the springs synced so far")
    ap.add_argument(
        "--h3-report-only", action="store_true", help="with --h3: rebuild the H3 reports from the saved rings"
    )
    ap.add_argument(
        "--h3",
        action="store_true",
        help="H3: every distance ring alone (strict matching on the 50 m "
        "circle), then the ordered tests (default --out outputs/results/spills_landsat_2010_rings)",
    )
    ap.add_argument(
        "--h2",
        action="store_true",
        help="H2 (D48): re-matched spills on natural land, E1 and E2, 50 m "
        "circle (default --out outputs/results/h2_landsat_v2)",
    )
    ap.add_argument("--h2-report-only", action="store_true", help="with --h2: rebuild the reports from the saved runs")
    ap.add_argument("--natural", action="store_true", help="with --h3: re-matched spills on natural land (D48)")
    args = ap.parse_args()
    check_flags(ap, args)
    if args.every_spill_atlas:
        every_spill_atlas()
    elif args.every_spill_placebo:
        every_spill_placebos(args)
    elif args.every_spill:
        every_spill(args)
    elif args.h2:
        if args.out == SPILL_R / "spills_landsat_2010":
            args.out = SPILL_R / H2_OUT["Landsat"]
        h2(args)
    elif args.h3:
        if args.out == SPILL_R / "spills_landsat_2010":
            args.out = SPILL_R / (H3_V2_OUT["Landsat"] if args.natural else "spills_landsat_2010_rings")
        h3_natural(args) if args.natural else h3(args)
    else:
        main(args)
