"""Part 3, the spill question (Q2): did vegetation at reported spills decline more than at matched comparison spots?

Analysis plan v1.7, Section 7. Reads the spill zones' image-by-image tables (extract/run_springs.py, 10 m), the
sites (zones/spill_zones.py) and the fixed values, then:
  1. measures every site's 50 m circle in every clear pass: its 0-25 and 25-50 m rings pooled by pixel count, all
     land cover together, one tile image per site and pass (D17);
  2. matches comparison spots (7.2). Same-line spots must lie in the same ecoregion, share the spill site's main land
     cover class (NLCD) and soil texture class, have similar terrain (height above drainage within --hand-m and slope
     within --slope-deg, D18), and have no other reported spill within 1 km. The nearest passing spots are kept, from
     0.5 km out to 3 km each way, up to 3 per side. Regional spots must pass the same land cover, soil, terrain and
     spill-free rules; up to 10 are kept at random;
  3. for every spill, spring and index: the spill circle minus the mean of its same-line spots in the same pass, then
     the median over the spring's passes (BACI from same-image pairs, 7.5). Each spring is labeled before, during or
     after the spill, with its years from the spill;
  4. the effect of each spill: the first spring after minus the mean of the springs before (E1), and all springs after
     minus all before (E_all). A negative NDVI effect means the site lost more green than its comparison spots;
  5. checks (7.3): whether the comparison spots tracked the spill site before the spill (flagged, never dropped);
  6. across all spills: the mean and median effect with bootstrap intervals and a Wilcoxon signed-rank test, overall
     and for spills of 50 barrels or more (H2), and a linear model of E1 on log barrels, commodity, cause and terrain;
  7. fake-spill tests (7.6) for permutation p-values: (a) each matched same-line spot treated as the spill, with the
     other matched spots as its comparison (placebo in space); (b) each matched regional spot treated as the spill on
     the real date, with the other regional spots as its comparison (spring values); (c) the real site with the date
     moved two years earlier.
Writes, in --out: site_passes.parquet, matches.csv, spill_springs.csv, effects.csv, placebos.csv and SUMMARY.md.

H3 (--h3): the same steps for each distance ring alone (0-25, 25-50, 50-100 and 100-200 m), every ring against the
same matched spots (matching always uses the 50 m circle), into --out/<ring>/; then the ordered tests across spills in
--out/SUMMARY.md (h3_report): Page's L test, neighboring-ring Wilcoxon tests with Holm's adjustment and a mixed model,
with the fake spills (each matched same-line spot as the spill) as the negative control.

D48 (Oct 18, 2026; --h2, and --h3 --natural): the re-matched spills (spills_statewide_v2: each spill against spots on
its corrected line; D37 rule 2 as amended, has a corrected line, and rule 3) on natural land only (common/land_cover.py;
zones/site_landcover.py --natural). A spill site or spot counts when its 50 m circle (H2) or every ring (H3) is at least
half natural; a spill with no natural spot left is dropped and counted. H2: E1 (first spring after) and E2 (second
spring after), each the spill minus its spots minus the same difference averaged over the springs before; one-sided t
and Wilcoxon tests, the placebo-in-space control with one fake spill per spill per draw and the date moved two years.
Supported for greenness when NDVI E1 and E2 are both below zero (one-sided t p < 0.05, an intersection-union test,
Berger 1982) and beyond the fake spills (placebo p < 0.05); fully supported when NDMI passes too. Spills of 50 barrels
or more decide; all spills, sites at least 90% natural and wetland spills (descriptive) are reported beside.

Plan D50 point 5 (Oct 21, 2026, written before the rerun): (a) across all 175 PHMSA reports, reports within 50 m and
30 days are one event (earliest date, barrels summed, exact duplicates once, every report ID kept), applied before the
test rules (spill_events, apply_events; outputs/results/spill_events); (b) the fake-spill test is a randomization test
with the spill site exchangeable with its own spots (exchange_test; the placebo-in-space p, which compared a spot only
with the other spots and so varied too little, is kept beside for the record); (c) the median spill (bootstrap
interval) beside every mean.
Usage: python spills.py [--out outputs/results/spills_9springs] [--hand-m 2] [--slope-deg 2]
       python spills.py --h3 [--natural] [--out outputs/results/spills_9springs_rings]
       python spills.py --h2
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from corridor import one_image_per_pass  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.config import P, R, S, SPILL_R  # noqa: E402
from common.land_cover import MIN_NATURAL, read_export  # noqa: E402
from common.stats import (
    ordered_effect_tests,
    placebo_in_space,
    slope_test,
    smallest_detectable,  # noqa: E402
    unit_slopes,
)

STATS = P / "outputs" / "geog392_zone_stats"
AGENT = P / "outputs" / "agent"
INDICES = ["NDVI", "NDMI", "NDRE", "BSI"]
CIRCLE = ["0-25", "25-50"]
RINGS = ["0-25", "25-50", "50-100", "100-200"]  # H3: each ring alone, from the spill point out
RING_PX = {"0-25": 19.6, "25-50": 58.9, "50-100": 235.6, "100-200": 942.5}  # nominal 10 m pixels: pi*(r2^2-r1^2)/100
MIN_SHARE = 20 / 78.5  # the 50 m circle's rule (20 clear of ~78 nominal pixels) as a share of each zone's nominal
# area; Earth Engine counts every pixel touching a zone, so the real share is lower and
# differs by ring (about 17% at 0-25 m to 23% at 100-200 m; H3_GEOMETRY)
SPRING = ("03-01", "05-01")
_RAW = {}  # each export's rows, read once per run (H3 measures four zones from the same files)


def _clean(d: pd.DataFrame) -> pd.DataFrame:
    """One tile image per site and pass (D17), and one row per zone, class, date and orbit."""
    d = one_image_per_pass(d, "site_id")
    return d.sort_values(["NDVI_count", "image"], ascending=[False, True], kind="stable").drop_duplicates(
        ["zone_id", "landcover", "date", "orbit"]
    )


def site_passes(zone: list | None = None, files: list | None = None, keep_sites: set | None = None) -> pd.DataFrame:
    """Every site's value in every clear pass, spring by spring (one export at a time): the 50 m circle, or with zone a
    list of rings (H3: one ring), pooled by pixel count. A pass counts when its clear pixels reach the circle's share
    (20 of about 78). Land cover for matching always comes from the 50 m circle, so every zone gets the same spots.
    files: the exports to read (default: the first spill set's); keep_sites: only these sites (D48 runs: the re-matched
    sites, which leaves out spots on a wrong line and the first re-match upload's stale sites)."""
    zone = zone or CIRCLE
    min_px = round(MIN_SHARE * sum(RING_PX[r] for r in zone))
    out = []
    for f in files or sorted(STATS.glob("spills_v1_per_image_*_10m.csv")):
        if f not in _RAW:
            keep = {"zone_id", "landcover", "date", "image", "orbit"} | {
                f"{i}_{s}" for i in INDICES for s in ("mean", "count")
            }
            raw = read_export(f, keep)
            raw[["site_id", "ring"]] = raw["zone_id"].str.rsplit("_r", n=1, expand=True)
            _RAW[f] = raw[raw["ring"].isin(set(CIRCLE) | set(RINGS))]
        raw = _RAW[f]
        if keep_sites is not None:
            raw = raw[raw["site_id"].isin(keep_sites)]
        circle = _clean(raw[raw["ring"].isin(CIRCLE)])
        lc = circle.groupby(["site_id", "landcover"])["NDVI_count"].sum().rename("pixels").reset_index()
        if list(zone) == CIRCLE:
            d = circle
        else:  # H3: each pass's tile image chosen once over all four rings, so every ring of a pass
            key = (f, "rings", None if keep_sites is None else hash(frozenset(keep_sites)))  # same image
            if key not in _RAW:
                _RAW[key] = _clean(raw[raw["ring"].isin(RINGS)])
            d = _RAW[key]
            d = d[d["ring"].isin(zone)]
        g = d.assign(**{f"{i}_w": d[f"{i}_mean"] * d[f"{i}_count"] for i in INDICES}).groupby(
            ["site_id", "date", "orbit"]
        )
        v = pd.DataFrame({i: g[f"{i}_w"].sum() / g[f"{i}_count"].sum() for i in INDICES})
        v["pixels"] = g["NDVI_count"].sum()
        v = v[v["pixels"] >= min_px].reset_index()
        v["year"] = v["date"].str[:4].astype(int)
        out.append((v, lc))
        print(f"  {f.name}: {v['site_id'].nunique():,} sites, {len(v):,} site passes", flush=True)
    passes = pd.concat([o[0] for o in out], ignore_index=True)
    landcover = pd.concat([o[1] for o in out]).groupby(["site_id", "landcover"])["pixels"].sum().reset_index()
    return passes, landcover


def site_traits(landcover: pd.DataFrame, fixed: pd.DataFrame | None = None) -> pd.DataFrame:
    """Main land cover class, soil texture class, height above drainage and slope of every site's 50 m circle (fixed:
    the fixed-values table, default the first spill set's)."""
    main = (
        landcover.sort_values(["pixels", "landcover"], ascending=[False, True], kind="stable")
        .drop_duplicates("site_id")
        .set_index("site_id")["landcover"]
    )  # ties go to the lower class number, every run
    fixed = pd.read_csv(STATS / "sample_v1_b50_and_spills_v1_fixed.csv") if fixed is None else fixed
    fixed = fixed[fixed["zone_id"].str.contains(r"_r(?:0-25|25-50)$")].copy()
    fixed[["site_id", "ring"]] = fixed["zone_id"].str.rsplit("_r", n=1, expand=True)
    area = fixed["ring"].map({"0-25": 1.0, "25-50": 3.0})  # ring areas: pi*25^2 and pi*(50^2-25^2)
    num = fixed[["hand_m_mean", "slope_deg_mean"]].mul(area, axis=0).groupby(fixed["site_id"]).sum()
    terrain = num.div(area.groupby(fixed["site_id"]).sum(), axis=0).rename(
        columns={"hand_m_mean": "hand_m", "slope_deg_mean": "slope_deg"}
    )
    soil = fixed[fixed["ring"] == "25-50"].set_index("site_id")["soil_texture_mode"].rename("soil")
    return terrain.join(soil).join(main.rename("landcover"))


def match(
    sites: pd.DataFrame,
    traits: pd.DataFrame,
    hand_m: float,
    slope_deg: float,
    seed: int = 392,
    broad_landcover: bool = False,
    soil: bool = True,
    eligible: set | None = None,
):
    """The comparison spots of every spill (7.2), and why the others were left out. eligible (D48): only these sites
    may be a spill site or a spot (natural land); a spill whose own site is not in it is left out."""
    rng = np.random.default_rng(seed)
    s = sites.join(traits, on="site_id")
    rows, reasons = [], []
    for spill_id, g in s.groupby("spill_id"):
        me = g[g["site"] == "spill"]
        if me.empty or me[["landcover", "soil", "hand_m", "slope_deg"]].isna().any(axis=None):
            reasons.append({"spill_id": spill_id, "reason": "spill site not measured"})
            continue
        me = me.iloc[0]
        if eligible is not None and me["site_id"] not in eligible:
            reasons.append({"spill_id": spill_id, "reason": "spill site not natural land"})
            continue

        def why(r):
            if eligible is not None and r["site_id"] not in eligible:
                return "not natural land"
            if not r["same_ecoregion"]:
                return "other ecoregion"
            if r["other_spill_within_1km"]:
                return "another spill within 1 km"
            same_lc = (
                (r["landcover"] // 10 == me["landcover"] // 10)
                if broad_landcover
                else (r["landcover"] == me["landcover"])
            )
            if pd.isna(r["landcover"]) or not same_lc:  # broad: the NLCD group, such as any forest (41-43)
                return "other land cover"
            if soil and r["soil"] != me["soil"]:
                return "other soil texture"
            if abs(r["hand_m"] - me["hand_m"]) > hand_m or abs(r["slope_deg"] - me["slope_deg"]) > slope_deg:
                return "other terrain"
            return ""

        cand = g[g["site"] == "candidate"].copy()
        cand["why"] = cand.apply(why, axis=1)
        for side, part in cand.groupby(np.sign(cand["offset_m"])):
            ok = part[part["why"] == ""].sort_values("offset_m", key=np.abs).head(3)
            rows += [{"spill_id": spill_id, "site_id": x, "kind": "same line"} for x in ok["site_id"]]
        reg = g[g["site"] == "regional"].copy()
        reg["why"] = reg.apply(why, axis=1)
        ok = reg[reg["why"] == ""]
        pick = ok.iloc[rng.permutation(len(ok))[:10]] if len(ok) else ok
        rows += [{"spill_id": spill_id, "site_id": x, "kind": "regional"} for x in pick["site_id"]]
        reasons += [{"spill_id": spill_id, "reason": w} for w in pd.concat([cand["why"], reg["why"]]) if w]
    return pd.DataFrame(rows), pd.DataFrame(reasons)


def spring_status(year: int, date: pd.Timestamp) -> str:
    if pd.Timestamp(f"{year}-{SPRING[1]}") < date:
        return "before"
    if pd.Timestamp(f"{year}-{SPRING[0]}") > date:
        return "after"
    return "during"


def label(t: pd.DataFrame, date: pd.Timestamp) -> pd.DataFrame:
    t = t.copy()
    t["status"] = [spring_status(int(y), date) for y in t["year"]]
    first_after = t.loc[t["status"] == "after", "year"].min()
    last_before = t.loc[t["status"] == "before", "year"].max()
    t["years_from_spill"] = np.where(
        t["status"] == "after",
        t["year"] - first_after + 1,
        np.where(t["status"] == "before", t["year"] - last_before - 1, 0),
    )
    return t


def effect(t: pd.DataFrame, col: str = "d") -> tuple[float, float, int, int]:
    """E1: the first spring after minus the mean of the springs before; E_all: all after minus all before."""
    before, after = t.loc[t["status"] == "before", col].dropna(), t[t["status"] == "after"].dropna(subset=[col])
    if before.empty or after.empty:
        return np.nan, np.nan, len(before), len(after)
    first = after.loc[after["years_from_spill"] == 1, col]
    e1 = float(first.iloc[0] - before.mean()) if len(first) else np.nan
    return e1, float(after[col].mean() - before.mean()), len(before), len(after)


def second_after(t: pd.DataFrame, col: str = "d") -> float:
    """E2 (D48): the second spring after the spill (12 or more months later) minus the mean of the springs before."""
    before = t.loc[t["status"] == "before", col].dropna()
    second = t.loc[(t["status"] == "after") & (t["years_from_spill"] == 2), col].dropna()
    return float(second.iloc[0] - before.mean()) if len(before) and len(second) else np.nan


def same_pass_springs(by_site, spill_site, spots, index):
    """Spill circle minus the mean of its spots in the same pass, then the median over each spring's passes."""
    empty = pd.DataFrame(columns=["year", "d", "passes"])
    if spill_site not in by_site or not any(s in by_site for s in spots):
        return empty
    a = by_site[spill_site][[index, "year"]]
    b = (
        pd.concat([by_site[s][index] for s in spots if s in by_site])
        .groupby(level=["date", "orbit"])
        .mean()
        .rename("spots")
    )
    j = a.join(b, how="inner").dropna()
    if j.empty:
        return empty
    j["d"] = j[index] - j["spots"]
    g = j.groupby("year")
    return pd.DataFrame({"d": g["d"].median(), "passes": g.size(), "spots": g["spots"].median()}).reset_index()


def spring_values(passes, index):
    return passes.groupby(["site_id", "year"])[index].median().unstack("year")


def main(a, inputs: dict | None = None):
    """One run over the spills. inputs (D48 runs, from v2_inputs): sites, spills, files, fixed and eligible; without
    it, the first spill set as first run (agent tables)."""
    a.out.mkdir(parents=True, exist_ok=True)
    zone = getattr(a, "zone", None)
    if inputs is None:
        sites = pd.read_parquet(AGENT / "spill_sites.parquet")
        spills = pd.read_parquet(AGENT / "spills.parquet").set_index("spill_id")
        spills, sites = apply_events(spills, events_table(), sites)  # D50 (a), before the test rules
        files = fixed = eligible = None
    else:
        sites, spills, files, fixed, eligible = (inputs[k] for k in ("sites", "spills", "files", "fixed", "eligible"))
    print(f"measuring every site's {'50 m circle' if not zone else ' + '.join(zone) + ' m ring'} in every pass:")
    passes, landcover = site_passes(zone, files, None if inputs is None else set(sites["site_id"]))
    passes.to_parquet(a.out / "site_passes.parquet", index=False)
    traits = site_traits(landcover, fixed)
    m, reasons = match(
        sites, traits, a.hand_m, a.slope_deg, broad_landcover=a.broad_landcover, soil=not a.no_soil, eligible=eligible
    )
    m.to_csv(a.out / "matches.csv", index=False)
    reasons.to_csv(a.out / "left_out.csv", index=False)
    n_same = m[m["kind"] == "same line"].groupby("spill_id").size()
    print(
        f"matched: {int((n_same > 0).sum())} of {sites['spill_id'].nunique()} spills have same-line spots "
        f"(median {int(n_same.median()) if len(n_same) else 0} each); left out: "
        f"{reasons['reason'].value_counts().to_dict() if len(reasons) else {}}"
    )

    springs_rows, effect_rows, placebo_rows = [], [], []
    spring_vals = {i: spring_values(passes, i) for i in INDICES}
    by_site = {s: g.set_index(["date", "orbit"]) for s, g in passes.groupby("site_id")}
    for spill_id, mine in m.groupby("spill_id"):
        site = f"{spill_id}_spill"
        date = pd.Timestamp(spills.loc[spill_id, "date"])
        same = mine.loc[mine["kind"] == "same line", "site_id"].tolist()
        regional = mine.loc[mine["kind"] == "regional", "site_id"].tolist()
        for index in INDICES:
            if same:
                t = label(same_pass_springs(by_site, site, same, index), date)
                springs_rows += [{"spill_id": spill_id, "index": index, **r} for r in t.to_dict("records")]
                e1, eall, nb, na = effect(t)
                e2 = second_after(t)
                if inputs is not None:  # D48: E1 and E2 on the calendar springs after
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
                        "pre_spread": float(pre["d"].std()) if len(pre) > 1 else np.nan,
                    }
                )
                # (a) placebo in space: each matched spot as the spill, the other spots as its comparison
                for k, fake in enumerate(same):
                    others = [x for x in same if x != fake]
                    if others:
                        tf = label(same_pass_springs(by_site, fake, others, index), date)
                        f1, f2 = calendar_effects(tf, date) if inputs is not None else (effect(tf)[0], second_after(tf))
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
                placebo_rows += exchange_rows(by_site, spill_id, site, same, index, date, inputs is not None)
                # (c) the real site with the date moved two years earlier
                moved = date - pd.DateOffset(years=2)
                ts = label(same_pass_springs(by_site, site, same, index), moved)
                s1, s2 = calendar_effects(ts, moved) if inputs is not None else (effect(ts)[0], second_after(ts))
                placebo_rows.append(
                    {"spill_id": spill_id, "index": index, "test": "date two years earlier", "E1": s1, "E2": s2}
                )
            # (b) regional spots as if they spilled on the real date, against the other regional spots (spring values)
            V = spring_vals[index]
            for fake in regional:
                others = [x for x in regional if x != fake and x in V.index]
                if fake in V.index and others:
                    t = pd.DataFrame({"year": V.columns, "d": (V.loc[fake] - V.loc[others].mean()).to_numpy()})
                    e1f, _, _, _ = effect(label(t, date))
                    placebo_rows.append(
                        {"spill_id": spill_id, "index": index, "test": "regional spot", "site_id": fake, "E1": e1f}
                    )

    sp = pd.DataFrame(springs_rows)
    eff = pd.DataFrame(effect_rows).merge(
        spills[["barrels", "commodity_group", "cause", "ecoregion", "reports"]],
        left_on="spill_id",
        right_index=True,
        how="left",
    )
    terrain = traits[["hand_m", "slope_deg"]].rename_axis("site_id").reset_index()
    terrain = terrain[terrain["site_id"].str.endswith("_spill")].assign(
        spill_id=lambda x: x["site_id"].str[: -len("_spill")]
    )
    eff = eff.merge(terrain[["spill_id", "hand_m", "slope_deg"]], on="spill_id", how="left")
    pla = pd.DataFrame(placebo_rows)
    sp.to_csv(a.out / "spill_springs.csv", index=False)
    eff.to_csv(a.out / "effects.csv", index=False)
    pla.to_csv(a.out / "placebos.csv", index=False)
    if inputs is None:
        summarize(eff, pla, a)
    return eff, pla, sp, m, reasons


def summarize(eff, pla, a, draws=10000):
    from scipy import stats

    rng = np.random.default_rng(392)
    rng50 = np.random.default_rng(D50_SEED)
    table = []
    lines = [
        "# Spill results: the spill site minus its matched same-line spots, before and after",
        "",
        f"Matching (D18): same ecoregion, {'land cover group (NLCD level 1)' if a.broad_landcover else 'land cover class'}"
        f"{'' if a.no_soil else ' and soil texture'}; height above drainage within {a.hand_m} m and slope "
        f"within {a.slope_deg} degrees; no other spill within 1 km. E1 = first spring after minus the mean of the "
        "springs before. Negative NDVI = lost more green than its comparison spots. First results, not findings.",
        "",
        D50_NOTE,
        "",
    ]
    for index in INDICES:
        e = eff[(eff["index"] == index)].dropna(subset=["E1"])
        if e.empty:
            continue
        lines += [
            f"## {index}",
            "",
            "| spills | n | mean E1 [95% bootstrap] | median E1 [95% bootstrap] | Wilcoxon p "
            "(two-sided) | fake spills: randomization p (D50; spills that enter) | permutation p, same-line spots "
            "(before D50, too narrow) | permutation p, regional spots | date two years earlier: mean E1 |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for label_, sub in [("all", e), ("50 barrels or more (H2)", e[e["barrels"] >= 50])]:
            if len(sub) < 3:
                continue
            boot = [rng.choice(sub["E1"].to_numpy(), len(sub)).mean() for _ in range(2000)]
            w = stats.wilcoxon(sub["E1"]).pvalue
            tail = "two" if index == "BSI" else "low"  # bare soil should rise at a spill, so test both ways
            p_same = perm_p(sub, pla[(pla["index"] == index) & (pla["test"] == "same-line spot")], rng, draws, tail)
            p_reg = perm_p(sub, pla[(pla["index"] == index) & (pla["test"] == "regional spot")], rng, draws, tail)
            shift = pla[
                (pla["index"] == index)
                & (pla["test"] == "date two years earlier")
                & pla["spill_id"].isin(sub["spill_id"])
            ]["E1"].dropna()
            md = median_interval(sub["E1"], rng50)
            ex = exchange_cell(sub.set_index("spill_id")["E1"], pla[pla["index"] == index], "E1", rng50, tail)
            table.append(
                {
                    "index": index,
                    "spills": label_,
                    "n": len(sub),
                    "mean_E1": sub["E1"].mean(),
                    "lo95": float(np.quantile(boot, 0.025)),
                    "hi95": float(np.quantile(boot, 0.975)),
                    "median_E1": sub["E1"].median(),
                    "median_lo95": md["lo95"],
                    "median_hi95": md["hi95"],
                    "wilcoxon_p": w,
                    "randomization_p": ex[0],
                    "randomization_n_enter": ex[1],
                    "perm_p_same_line": p_same,
                    "perm_p_regional": p_reg,
                    "date_shift_mean_E1": shift.mean(),
                    "date_shift_n": len(shift),
                }
            )
            lines.append(
                f"| {label_} | {len(sub)} | {sub['E1'].mean():+.4f} [{np.quantile(boot, 0.025):+.4f}, "
                f"{np.quantile(boot, 0.975):+.4f}] | {md['median']:+.4f} [{md['lo95']:+.4f}, {md['hi95']:+.4f}] | "
                f"{w:.3f} | {ex[2]} | {p_same} | {p_reg} | {shift.mean():+.4f} (n={len(shift)}) |"
            )
        lines.append("")
    e = eff[(eff["index"] == "NDVI")].dropna(subset=["E1"])
    if len(e) >= 12:
        import statsmodels.formula.api as smf

        d = e.assign(
            log_barrels=np.log10(e["barrels"].clip(lower=1)), excavation=e["cause"].str.contains("EXCAVATION", na=False)
        )
        fit = smf.ols("E1 ~ log_barrels + C(commodity_group) + excavation + hand_m + slope_deg", data=d).fit(
            cov_type="HC3"
        )
        lines += [
            "## What goes with a larger NDVI effect (linear model, robust errors)",
            "",
            "| term | estimate | 95% interval | p |",
            "|---|---|---|---|",
        ]
        ci = fit.conf_int()
        lines += [
            f"| {k} | {fit.params[k]:+.4f} | [{ci.loc[k, 0]:+.4f}, {ci.loc[k, 1]:+.4f}] | {fit.pvalues[k]:.3f} |"
            for k in fit.params.index
        ]
        lines += ["", f"n = {int(fit.nobs)} spills, R2 = {fit.rsquared:.2f}."]
    (a.out / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    pd.DataFrame(table).to_csv(a.out / "summary.csv", index=False)
    print(f"wrote {a.out}")


def perm_p(sub, fakes, rng, draws, tail="low"):
    """The share of fake sets (one fake per spill, drawn at random) whose mean E1 is at least as negative as the real mean.
    tail="two" doubles the smaller tail instead, for an index with no settled direction at a spill (BSI)."""
    pool = {s: g["E1"].dropna().to_numpy() for s, g in fakes.groupby("spill_id")}
    spills = [s for s in sub["spill_id"] if s in pool and len(pool[s])]
    if len(spills) < 3:
        return "n/a"
    real = sub.set_index("spill_id").loc[spills, "E1"].mean()
    sims = np.array([np.mean([pool[s][rng.integers(len(pool[s]))] for s in spills]) for _ in range(draws)])
    lo, hi = (np.sum(sims <= real) + 1) / (draws + 1), (np.sum(sims >= real) + 1) / (draws + 1)
    p = lo if tail == "low" else min(1.0, 2 * min(lo, hi))
    return f"{p:.4f} (n={len(spills)}{'' if tail == 'low' else ', two-sided'})"


H3_RULE = (
    "H3 counts as supported for an index when Page's test is significant across all spills (one-sided p < 0.05) "
    "and the fake spills show no such ordering (p >= 0.05); the neighboring-ring tests show where the effect "
    "falls off. Set on Oct 18, 2026, before the rings were measured."
)
H3_RULE_REVISED = (
    "After the Oct 18 independent review (so post hoc, written after the first run): H3 is supported for an "
    "index when the two-stage slope test is significant after Holm's adjustment across the indices and "
    "both sensors (one-sided p < 0.05; NDVI is the primary index, as in the plan's H1 and H2), and the real "
    "mean slope lies above the placebo-in-space distribution of fake spills (p < 0.05). The time placebo "
    "and the event study check the before-after assumption; they are reported, not part of the rule."
)
H3_D50 = (
    "Plan D50 (Oct 21, before this rerun): 'above the fake spills' is now the randomization test with the spill "
    "site exchangeable with its own spots (one-sided p < 0.05 on the mean slope); the placebo-in-space p, which "
    "compared a spot only with the other spots and so varied too little, is kept beside for the record."
)
H3_METHODS = (
    "Main test (common/stats.py, after the review): the two-stage summary-measures test (Matthews et al. 1990): "
    "each spill's least-squares slope of E1 on log10 distance (each ring's area-weighted mean distance from the "
    "spill point), then a one-sided t test and Wilcoxon signed-rank test (Wilcoxon 1945) across spills, with t "
    "and BCa bootstrap intervals (Efron and Tibshirani 1993). Controls: placebo-in-space inference (Abadie et "
    "al. 2010), one fake spill per spill per draw (fakes of one spill share their comparison spots and are not "
    "independent), and the time placebo (the real site with the date moved two years earlier), with an event "
    "study by ring. Neighboring rings: one-sided Wilcoxon signed-rank tests on the per-spill differences, "
    "Holm-adjusted (Holm 1979). Specified first (D47) and kept for the record: Page's L test (Page 1963) and a "
    "random-intercept mixed model (Laird and Ware 1982); the review found both too liberal here (neighboring "
    "rings are highly correlated; spills fade at different rates). Design: before-after-control-impact "
    "(Stewart-Oaten et al. 1986)."
)
H3_GEOMETRY = (
    "Earth Engine counts every pixel that touches a ring, so neighboring rings share their edge pixels and a "
    "ring's clear-pixel minimum is a smaller share of its real count for the small rings (about 17% at 0-25 m, "
    "23% at 100-200 m in Sentinel-2; Landsat 17-34%). At 30 m the 0-25 and 25-50 m Landsat rings draw on "
    "largely the same pixels, so Landsat does not resolve the fall-off below about 50 m; Sentinel-2 (10 m) "
    "leads the inner rings. The data-rules group applies D37 rule 5 to the spill site only, not to its "
    "comparison spots."
)
FAKE = "fake spills (negative control)"
H3_INDICES = ["NDVI", "NDMI", "NDRE"]  # indices that fall at a spill; bare soil (BSI) and water (MNDWI) rise, so the
# one-sided "weakens outward" test does not apply to them
MERGE_M = 50  # reports this close, with the same first spring after, are one site in H3


def kept_by_rules(record: str, source: str) -> set:
    """Spills that pass D37 rules 2-3 (same product as the matched line, could show, on the pipe) and whose spill site
    passes rule 5 (not mostly crops, water or pavement), from data_rules.py."""
    rules = pd.read_csv(R / "data_rules" / "spill_rules.csv")
    keep = set(rules.loc[(rules["record"] == record) & rules["keep"].astype(bool), "spill_id"])
    land = pd.read_csv(R / "data_rules" / "site_landcover_rule.csv")
    ok = land[(land["source"] == source) & (land["site"] == "spill") & land["land_ok"].astype(bool)]
    return keep & set(ok["site_id"].str[: -len("_spill")])


def first_spring_after(date) -> int:
    """The first spring wholly after a spill (spring_status's 'after')."""
    d = pd.Timestamp(date)
    return d.year if d < pd.Timestamp(f"{d.year}-{SPRING[0]}") else d.year + 1


def colocated(meta: pd.DataFrame) -> dict:
    """Spill reports that are one site for H3: within MERGE_M of each other with the same first spring after (the
    satellites see one site and one spring). meta: index spill_id; columns x, y (m), date, barrels. Returns
    {kept: [merged]} for each group of two or more; the report with the most barrels is kept. Since plan D50 this runs
    on events (apply_events), so it only joins events at one place more than 30 days apart (S028 and S031)."""
    m = meta.assign(first=[first_spring_after(d) for d in meta["date"]]).sort_values(
        ["barrels", "date"], ascending=[False, True], kind="stable"
    )
    done, groups = set(), {}
    for s, r in m.iterrows():
        if s in done:
            continue
        near = m[
            (m["first"] == r["first"]) & (np.hypot(m["x"] - r["x"], m["y"] - r["y"]) <= MERGE_M) & ~m.index.isin(done)
        ]
        done |= set(near.index)
        if len(near) > 1:
            groups[s] = [x for x in near.index if x != s]
    return groups


# ---- Plan D50 point 5 (Oct 21, 2026): spill events, a fair fake-spill test and the typical spill ------------------
EVENT_M, EVENT_DAYS = 50, 30  # reports this close in space and in time are one spill event
EVENTS_SOURCE = "spills_2010_v2"  # every re-matched PHMSA report since 2010 (175): events are built on all of them
EVENTS_OUT = "spill_events"
EXCHANGE = "spill site exchangeable"  # placebo rows: a spot as the spill, against the other spots and the real site
EXCHANGE_DRAWS = 9999
D50_SEED = 50  # the D50 draws have their own generator, so every earlier number keeps its draws
D50_NOTE = (
    "**Plan D50 (Oct 21, 2026; rules written before this rerun).** (a) Spill reports within 50 m and 30 days "
    "of each other are one event (earliest date, barrels summed, exact duplicates once), across all 175 reports "
    "and before the test rules (results/spill_events). (b) The fake-spill test is a randomization test: with no "
    "spill effect the spill site is exchangeable with its own matched spots, so each draw gives each spill's "
    "label to one of its locations at random (a spot is then compared with the other spots and the real site) "
    "and recomputes the group statistic; p = (1 + draws at least as extreme) / (draws + 1), 9,999 draws. A spill "
    "with one spot enters as a sign flip. The earlier fake-spill p (a spot against the other spots only) varied "
    "about 2.5 times less than real spills, so it was too small; it is kept beside for the record. (c) The median "
    "spill, with a bootstrap interval, beside every mean."
)
_EVENTS = {}


def spill_events(reports: pd.DataFrame) -> pd.DataFrame:
    """Plan D50 (a): reports within EVENT_M of each other and within EVENT_DAYS are one event (linked in chains),
    whatever was tested. reports: index spill_id; columns x, y (m), date, barrels, cause and, optionally, keep_rules
    (D37 rules 2-3). Per report: its event's representative (event_id: the first report that passes the rules, then the
    earliest, the largest, the lowest ID), the event's earliest date and barrels (summed, an exact duplicate - same
    place, date, barrels and cause - counted once), every report ID, and place_id (reports within EVENT_M whatever their
    dates: one place for the satellites). rank orders the reports, so a record without the representative uses the next."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    r = reports.copy()
    r["date"] = pd.to_datetime(r["date"])
    x, y = r["x"].to_numpy(float), r["y"].to_numpy(float)
    near = np.hypot(x[:, None] - x[None], y[:, None] - y[None]) <= EVENT_M
    days = np.abs((r["date"].to_numpy()[:, None] - r["date"].to_numpy()[None]) / np.timedelta64(1, "D"))
    keep = r["keep_rules"].astype(bool).to_numpy() if "keep_rules" in r else np.ones(len(r), bool)
    order = pd.DataFrame(
        {"fails": ~keep, "date": r["date"].to_numpy(), "less": -r["barrels"].fillna(0).to_numpy(), "id": r.index}
    ).sort_values(["fails", "date", "less", "id"], kind="stable")
    r["rank"] = pd.Series(np.arange(len(r)), index=order["id"].to_numpy())
    r["event"] = connected_components(csr_matrix(near & (days <= EVENT_DAYS)), directed=False)[1]
    r["place"] = connected_components(csr_matrix(near), directed=False)[1]
    r = r.assign(id=r.index, _x=r["x"].round(1), _y=r["y"].round(1)).sort_values("rank")
    r["exact_duplicate"] = r.duplicated(["event", "_x", "_y", "date", "barrels", "cause"])
    g = r.groupby("event")
    out = pd.DataFrame(
        {
            "event_id": r["event"].map(g["id"].first()),
            "event_date": r["event"].map(g["date"].min()),
            "event_barrels": r["event"].map(r[~r["exact_duplicate"]].groupby("event")["barrels"].sum(min_count=1)),
            "reports": r["event"].map(g["id"].agg(lambda v: "; ".join(sorted(v)))),
            "n_reports": r["event"].map(g.size()),
            "exact_duplicate": r["exact_duplicate"],
            "place_id": r["place"].map(r.groupby("place")["id"].first()),
            "rank": r["rank"],
        },
        index=r.index,
    ).loc[reports.index]
    out.index.name = "spill_id"
    return out


def events_table(write: bool = True) -> pd.DataFrame:
    """The D50 events of every re-matched report (EVENTS_SOURCE), built once per run and written to
    results/spill_events (events.csv, SUMMARY.md)."""
    if "table" not in _EVENTS:
        sites, rep = v2_record(EVENTS_SOURCE)
        ev = spill_events(rep[["x", "y", "date", "barrels", "cause", "keep_rules"]])
        _EVENTS["table"] = ev
        if write:
            out = SPILL_R / EVENTS_OUT
            out.mkdir(parents=True, exist_ok=True)
            try:  # runs side by side write the same table; one may find it busy
                ev.join(rep[["date", "barrels", "cause", "report_number", "keep_rules"]]).to_csv(out / "events.csv")
            except OSError as e:
                print(f"events.csv not rewritten ({e})", flush=True)
            (out / "SUMMARY.md").write_text(
                "\n".join(
                    [
                        "# Spill events (plan D50 point 5)",
                        "",
                        events_line(ev),
                        "",
                        f"Rule (D50, written before any rerun): PHMSA reports within {EVENT_M} m and {EVENT_DAYS} days of each "
                        "other are one event (linked in chains), across all reports, before the test rules: the earliest "
                        "report's date, the barrels summed (an exact duplicate, same coordinates, date, barrels and cause, "
                        "counted once), every report ID kept. The event is measured at its representative report's site: the "
                        "first that passes D37 rules 2-3, then the earliest, the largest. Its size class (50 barrels or more) "
                        "uses the summed barrels. Events at one place more than 30 days apart stay two events; where both have "
                        "the same first spring after, the satellites see one site and one spring, so the tests still count "
                        "them once (spills.colocated, the rule before D50).",
                        "",
                        "events.csv: one row per report (event_id, event_date, event_barrels, reports, exact_duplicate, "
                        "place_id, rank, and the report's own date, barrels, cause and report number).",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
    return _EVENTS["table"]


def events_line(ev: pd.DataFrame, ids=None) -> str:
    """One sentence: how many reports, events and places (of ids, default every report), and the events of two or more."""
    e = ev if ids is None else ev.loc[ev.index.isin(ids)]
    multi = e[e["n_reports"] > 1].drop_duplicates("event_id").sort_values("event_date")
    parts = [
        f"{r['reports'].replace('; ', ' + ')} ({r['event_date']:%Y-%m-%d}, {r['event_barrels']:,.0f} barrels"
        + (
            ", one exact duplicate counted once"
            if e.loc[e["event_id"] == r["event_id"], "exact_duplicate"].any()
            else ""
        )
        + ")"
        for _, r in multi.iterrows()
    ]
    places = e.groupby("place_id")["event_id"].nunique()
    shared = places[places > 1]
    return (
        f"{len(e)} spill reports are {e['event_id'].nunique()} events (D50: within {EVENT_M} m and {EVENT_DAYS} days) "
        f"at {e['place_id'].nunique()} places. Events of two or more reports: "
        + ("; ".join(parts) or "none")
        + "."
        + (
            " Places with two events more than 30 days apart: "
            + "; ".join(" and ".join(sorted(e.loc[e["place_id"] == p, "event_id"].unique())) for p in shared.index)
            + "."
            if len(shared)
            else ""
        )
    )


def apply_events(spills: pd.DataFrame, ev: pd.DataFrame, sites: pd.DataFrame | None = None):
    """Plan D50 (a) on one record's spill table (index spill_id; date, barrels): one row per event, its best-ranked
    report in this record, with the event's earliest date, summed barrels and every report ID (reports; the report's
    own values in report_date and report_barrels). The other reports of an event, and their sites, leave the record.
    Returns (spills, sites)."""
    missing = sorted(set(spills.index) - set(ev.index))
    if missing:
        raise ValueError(f"reports not in the D50 event table: {missing}")
    e = ev.loc[spills.index]
    reps = set(e.sort_values("rank").drop_duplicates("event_id").index)
    out = spills.loc[[s for s in spills.index if s in reps]].copy()
    out["report_date"], out["report_barrels"] = out["date"], out["barrels"]
    out["date"] = pd.to_datetime(ev.loc[out.index, "event_date"]).to_numpy()
    out["barrels"] = ev.loc[out.index, "event_barrels"].to_numpy()
    out["reports"] = ev.loc[out.index, "reports"].to_numpy()
    return out, (None if sites is None else sites[sites["spill_id"].isin(out.index)].reset_index(drop=True))


def event_meta(meta: pd.DataFrame) -> pd.DataFrame:
    """colocated()'s table (index spill_id; x, y, date, barrels) with each report's D50 event date and barrels."""
    ev = events_table()
    return meta.assign(
        date=pd.to_datetime(ev.loc[meta.index, "event_date"]).to_numpy(),
        barrels=ev.loc[meta.index, "event_barrels"].to_numpy(),
    )


def exchange_rows(by_site, spill_id, site, spots, index, date, calendar: bool) -> list:
    """The other labelings of plan D50's randomization test: each matched spot as the spill, against the other spots
    and the real spill site in the same passes (E1, E2 as the real spill's; calendar: D48's calendar springs)."""
    rows = []
    for fake in spots:
        others = [site] + [x for x in spots if x != fake]
        tf = label(same_pass_springs(by_site, fake, others, index), date)
        f1, f2 = calendar_effects(tf, date) if calendar else (effect(tf)[0], second_after(tf))
        rows.append({"spill_id": spill_id, "index": index, "test": EXCHANGE, "site_id": fake, "E1": f1, "E2": f2})
    return rows


def exchange_test(
    real: pd.Series, alts: pd.Series, rng, draws: int = EXCHANGE_DRAWS, alternative: str = "less", min_spills: int = 5
) -> dict:
    """Plan D50 (b): the fake-spill test as a randomization test (Fisher's sharp null of no spill effect, under which
    the spill site is exchangeable with its own matched spots). real: each spill's value; alts: the value with a spot
    labeled as the spill, indexed (spill_id, site_id). Each draw gives each spill's label to one of its locations at
    random and recomputes the group mean; p = (1 + draws at least as extreme) / (draws + 1). A spill with no spot value
    keeps its real value in every draw, which cannot change the comparison, so only spills with a spot value enter
    (with one spot, a sign flip). alternative: "less" (H2, a loss), "greater" (H3, fading outward) or "two-sided"."""
    if alternative not in ("less", "greater", "two-sided"):
        raise ValueError(f"alternative must be less, greater or two-sided, not {alternative}")
    real = real.dropna()
    pools = {s: g.to_numpy(float) for s, g in alts.dropna().groupby(level=0)}
    enter = [s for s in real.index if s in pools]
    if len(enter) < min_spills:
        return {"n": len(real), "n_enter": len(enter)}
    vals = [np.concatenate([[real[s]], pools[s]]) for s in enter]
    lens = np.array([len(v) for v in vals])
    pad = np.full((len(enter), lens.max()), np.nan)
    for i, v in enumerate(vals):
        pad[i, : len(v)] = v
    pick = rng.integers(0, lens, size=(draws, len(enter)))
    fixed = float(real.drop(enter).sum())
    means = (pad[np.arange(len(enter)), pick].sum(axis=1) + fixed) / len(real)
    obs, tol = float(real.mean()), 1e-12
    lo, hi = (1 + np.sum(means <= obs + tol)) / (draws + 1), (1 + np.sum(means >= obs - tol)) / (draws + 1)
    p = lo if alternative == "less" else hi if alternative == "greater" else min(1.0, 2 * min(lo, hi))
    return {
        "n": len(real),
        "n_enter": len(enter),
        "labels": int(lens.sum()),
        "real_mean": obs,
        "perm_mean": float(means.mean()),
        "perm_lo95": float(np.quantile(means, 0.025)),
        "perm_hi95": float(np.quantile(means, 0.975)),
        "p": float(p),
        "draws": draws,
        "alternative": alternative,
    }


def exchange_cell(real: pd.Series, pla: pd.DataFrame, measure: str, rng, tail: str = "low") -> tuple:
    """exchange_test on one index's placebo rows (tail "low" or "two", as perm_p): (p, spills that enter, table text)."""
    alts = (
        pla[pla["test"] == EXCHANGE].set_index(["spill_id", "site_id"])[measure] if len(pla) else pd.Series(dtype=float)
    )
    r = exchange_test(real, alts, rng, alternative="less" if tail == "low" else "two-sided")
    if "p" not in r:
        return np.nan, r["n_enter"], f"too few ({r['n_enter']} of {r['n']} spills have spots)"
    return (
        r["p"],
        r["n_enter"],
        f"{_p(r['p'])} ({r['n_enter']} of {r['n']} spills{'' if tail == 'low' else ', two-sided'})",
    )


def median_interval(values, rng, boot: int = 4000) -> dict:
    """Plan D50 (c): the median (the typical spill) with a 95% percentile bootstrap interval over spills."""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if len(v) < 3:
        return {"median": float(np.median(v)) if len(v) else np.nan, "lo95": np.nan, "hi95": np.nan}
    m = np.median(v[rng.integers(0, len(v), (boot, len(v)))], axis=1)
    return {"median": float(np.median(v)), "lo95": float(np.quantile(m, 0.025)), "hi95": float(np.quantile(m, 0.975))}


def h3_tables(effects: dict, placebos: dict, index: str, drop=()) -> tuple:
    """For one index: spills x rings of E1 (wide), each spill's barrels, (spill, fake site) x rings for the fake spills
    and spills x rings for the time placebo, without the spills in drop (merged into another). effects and placebos map
    each ring, from the spill point out, to that ring's effects.csv and placebos.csv tables."""
    rings = list(effects)
    e = pd.concat([effects[r][effects[r]["index"] == index].assign(ring=r) for r in rings])
    e = e[~e["spill_id"].isin(drop)]
    wide = e.pivot(index="spill_id", columns="ring", values="E1").reindex(columns=rings)  # raises on duplicates
    barrels = e.drop_duplicates("spill_id").set_index("spill_id")["barrels"]
    p = pd.concat([placebos[r][placebos[r]["index"] == index].assign(ring=r) for r in rings])
    p = p[~p["spill_id"].isin(drop)]
    f = p[p["test"] == "same-line spot"]
    fwide = f.pivot(index=["spill_id", "site_id"], columns="ring", values="E1").reindex(columns=rings)
    t = p[p["test"] == "date two years earlier"]
    twide = t.pivot(index="spill_id", columns="ring", values="E1").reindex(columns=rings)
    return wide, barrels, fwide, twide


def h3_exchange_wide(placebos: dict, index: str, drop=()) -> pd.DataFrame:
    """Plan D50 (b) for H3: (spill, spot) x rings of E1 with the spot labeled as the spill (against the other spots and
    the real site), for exchange_test on the slopes; empty for runs made before D50."""
    rings = list(placebos)
    p = pd.concat(
        [placebos[r][(placebos[r]["index"] == index) & (placebos[r]["test"] == EXCHANGE)].assign(ring=r) for r in rings]
    )
    if p.empty:
        return pd.DataFrame(columns=rings, index=pd.MultiIndex.from_tuples([], names=["spill_id", "site_id"]))
    p = p[~p["spill_id"].isin(drop)]
    return p.pivot(index=["spill_id", "site_id"], columns="ring", values="E1").reindex(columns=rings)


def ids_reports(eff: pd.DataFrame) -> set:
    """Every PHMSA report behind the spills of an effects table (D50's reports column)."""
    return {x for v in eff["reports"].dropna() for x in str(v).split("; ")}


def h3_typical(groups: list, effects: dict, index: str, rng, boot: int = 4000) -> tuple[list, list]:
    """Plan D50 (c) for H3: the typical spill, each ring's median E1 and the median slope with 95% bootstrap intervals,
    for each group; for greenness indices also the median and the mean as a % of the spots' own level before (the 0-25
    m ring's spots, as the handout). Returns (summary lines, h3_tests rows)."""
    rings = list(effects)
    e0 = effects[rings[0]]
    e0 = e0[e0["index"] == index].set_index("spill_id")
    L = [
        "",
        "Typical spill (D50): each ring's median E1 [95% bootstrap]"
        + ("; as a % of the spots' greenness before, the median (and the mean)" if index in GREENNESS else "")
        + "; and the median slope [95% bootstrap]:",
        "",
        "| spills | n | " + " | ".join(f"{r} m median E1" for r in rings) + " | median slope |",
        "|---|---|" + "---|" * len(rings) + "---|",
    ]
    rows = []
    for g, w in groups:
        w = w.dropna()
        if len(w) < 5:
            continue
        level = float(e0.loc[e0.index.isin(w.index), "spots_before"].mean()) if "spots_before" in e0 else np.nan
        cells = []
        for r in rings:
            md = median_interval(w[r], rng, boot)
            pct = (
                (100 * md["median"] / level, 100 * float(w[r].mean()) / level)
                if index in GREENNESS and pd.notna(level) and level > 0
                else (np.nan, np.nan)
            )
            cells.append(
                f"{md['median']:+.4f} [{md['lo95']:+.4f}, {md['hi95']:+.4f}]"
                + (f"; {pct[0]:+.1f}% ({pct[1]:+.1f}%)" if pd.notna(pct[0]) else "")
            )
            rows.append(
                {
                    "index": index,
                    "group": g,
                    "n": len(w),
                    "test": "ring median",
                    "ring": r,
                    **md,
                    "median_pct_of_spots": pct[0],
                    "mean_pct_of_spots": pct[1],
                    "spots_level": level,
                }
            )
        ms = median_interval(unit_slopes(w), rng, boot)
        rows.append({"index": index, "group": g, "n": len(w), "test": "median slope", **ms})
        L.append(
            f"| {g} | {len(w)} | "
            + " | ".join(cells)
            + f" | {ms['median']:+.4f} [{ms['lo95']:+.4f}, {ms['hi95']:+.4f}] |"
        )
    return L, rows


def h3_groups(wide: pd.DataFrame, barrels: pd.Series, kept: set, independent=None) -> list:
    """The groups H3 reports: all spills, spills of 50 barrels or more, spills whose site passes the data rules, and
    (Landsat) the spills that are not in the Sentinel-2 set."""
    g = [("all spills", wide), ("50 barrels or more (H2's group)", wide[wide.index.map(barrels).fillna(0) >= 50])]
    if kept is not None:  # D48 runs apply the rules to every spill, so there is no separate group
        g.append(("spill site passes the data rules (D37 rules 2, 3 and 5)", wide[wide.index.isin(kept)]))
    if independent is not None:
        g.append(("not in the Sentinel-2 set (independent replication)", wide[wide.index.isin(independent)]))
    return g


def event_study(springs: dict, index: str, units, rng, years=(-3, -2, -1, 1, 2), boot: int = 4000) -> pd.DataFrame:
    """Each ring's spill-minus-spots difference by spring relative to the spill (-1 = the last spring before, 1 = the
    first after), minus that spill's mean over its springs before, averaged over spills with a bootstrap interval. Rings
    that ran parallel before the spill sit near zero at -3 to -1 (the before-after assumption)."""
    rows = []
    for ring, sp in springs.items():
        s = sp[(sp["index"] == index) & sp["spill_id"].isin(units)]
        base = s[s["status"] == "before"].groupby("spill_id")["d"].mean()
        s = s.assign(rel=s["d"] - s["spill_id"].map(base))
        for k in years:
            v = s.loc[s["years_from_spill"] == k, "rel"].dropna().to_numpy(float)
            row = {"ring": ring, "spring": k, "n": len(v)}
            if len(v) >= 5:
                bm = v[rng.integers(0, len(v), (boot, len(v)))].mean(axis=1)
                row |= {
                    "mean": float(v.mean()),
                    "lo95": float(np.quantile(bm, 0.025)),
                    "hi95": float(np.quantile(bm, 0.975)),
                }
            rows.append(row)
    return pd.DataFrame(rows)


def _p(p: float) -> str:
    return "< 0.0001" if p < 1e-4 else f"{p:.4f}"


def h3_report(
    effects: dict,
    placebos: dict,
    springs: dict,
    out: Path,
    title: str,
    indices: list,
    kept: set,
    merged: dict,
    independent=None,
    boot: int = 4000,
    combined: str = "h3_SUMMARY.md",
):
    """H3's SUMMARY.md and h3_tests.csv for one sensor: the main two-stage test by group, the two controls, the
    neighboring rings, the event study (NDVI) and, for the record, D47's first tests and rule."""
    from statsmodels.stats.multitest import multipletests

    rng = np.random.default_rng(392)
    rng50 = np.random.default_rng(D50_SEED)
    rings = list(effects)
    drop = {x for v in merged.values() for x in v}
    rows, L = (
        [],
        [
            f"# H3: does the spill effect fade with distance from the spill point? ({title})",
            "",
            f"Each ring ({', '.join(rings)} m from the reported spill point) is measured alone, against the same "
            "matched same-line spots (E1 = the spill site minus its spots, first spring after minus the mean of the "
            "springs before; negative = lost more than its spots). Only spills with an E1 in every ring count "
            "(paired). " + H3_METHODS,
            "",
            "**Decision rule (revised, post hoc).** " + H3_RULE_REVISED + " " + H3_D50,
            "",
            "**Decision rule as first set (D47), kept for the record.** " + H3_RULE,
            "",
            D50_NOTE,
            "",
            "**Spill events (D50 a).** "
            + (
                events_line(events_table(), ids_reports(effects[rings[0]]))
                if "reports" in effects[rings[0]]
                else "not applied in this run."
            ),
            "",
            "**Geometry and data notes.** "
            + (H3_GEOMETRY if kept is not None else H3_GEOMETRY.split(" The data-rules")[0])
            + " Events at one place with the same first spring after are one site for the satellites. Spill "
            f"reports merged into one site (within {MERGE_M} m, same first spring after; the largest kept): "
            + ("; ".join(f"{k} (with {', '.join(v)})" for k, v in merged.items()) or "none")
            + ".",
            "",
            "First results, not findings. Holm's adjustment across both sensors and the verdicts are in "
            f"results/{combined}.",
            "",
        ],
    )
    main_p = {}
    for index in indices:
        if not any((effects[r]["index"] == index).any() for r in rings):
            continue
        wide, barrels, fwide, twide = h3_tables(effects, placebos, index, drop)
        res = {g: ordered_effect_tests(w, rng, boot) for g, w in h3_groups(wide, barrels, kept, independent)}
        real_slopes = unit_slopes(wide)
        place = placebo_in_space(real_slopes, unit_slopes(fwide), rng)
        timep = slope_test(unit_slopes(twide), rng, boot, alternative="two-sided")
        exch = exchange_test(
            real_slopes, unit_slopes(h3_exchange_wide(placebos, index, drop)), rng50, alternative="greater"
        )
        main_p[index] = res["all spills"].get("slopes", {}).get("t_p", np.nan)
        L += [
            f"## {index}",
            "",
            "Main test: each spill's slope of E1 on log10 distance (positive = fades outward), per tenfold distance.",
            "",
            "| spills | n | "
            + " | ".join(f"{r} m mean E1 [95%]" for r in rings)
            + " | mean slope [95% t; BCa] | one-sided t p | Wilcoxon p | share of spills fading |",
            "|---|---|" + "---|" * len(rings) + "---|---|---|---|",
        ]
        for g, t in res.items():
            if "slopes" not in t or "mean_slope" not in t["slopes"]:
                L.append(f"| {g} | {t['n']} | " + " | ".join("" for _ in rings) + " | too few | | | |")
                rows.append({"index": index, "group": g, "n": t["n"], "test": "too few"})
                continue
            s = t["slopes"]
            L.append(
                f"| {g} | {t['n']} | "
                + " | ".join(f"{b['mean']:+.4f} [{b['lo95']:+.4f}, {b['hi95']:+.4f}]" for b in t["by_ring"])
                + f" | {s['mean_slope']:+.4f} [{s['t_lo95']:+.4f}, {s['t_hi95']:+.4f}; {s['bca_lo95']:+.4f}, "
                f"{s['bca_hi95']:+.4f}] | {_p(s['t_p'])} | {_p(s['wilcoxon_p'])} | {s['share_fading']:.0%} |"
            )
            rows += [{"index": index, "group": g, "n": t["n"], "test": "ring mean", **b} for b in t["by_ring"]]
            rows += [
                {"index": index, "group": g, "n": t["n"], "test": "slope test", **s},
                {"index": index, "group": g, "n": t["n"], "test": "page (D47)", **t["page"]},
                {
                    "index": index,
                    "group": g,
                    "n": t["n"],
                    "test": "mixed model (D47)",
                    **{k: v for k, v in t["mixed"].items() if k != "warnings"},
                },
            ]
            rows += [{"index": index, "group": g, "n": t["n"], "test": "neighboring rings", **q} for q in t["pairs"]]
        tl, tr = h3_typical(h3_groups(wide, barrels, kept, independent), effects, index, rng50, boot)
        L += tl
        rows += tr
        rows += [
            {"index": index, "group": "all spills", "test": "placebo in space", **place},
            {"index": index, "group": "all spills", "test": "time placebo", **timep},
            {"index": index, "group": "all spills", "test": "randomization", **exch},
        ]
        loo = leave_one_out(real_slopes)
        if loo:
            rows.append({"index": index, "group": "all spills", "test": "leave one out", **loo})
            L += [
                "",
                f"Leaving one spill out at a time (all spills, {loo['n']} spills): one-sided t p from "
                f"{_p(loo['p_min'])} to {_p(loo['p_max'])}, largest without {loo['worst']}.",
                "",
            ]
        L += ["", "Controls:", ""]
        if "p" in exch:
            L.append(
                f"- Fake spills, randomization test (D50; the spill site exchangeable with its own spots, "
                f"{exch['draws']:,} draws; {exch['n_enter']} of {exch['n']} spills enter, {exch['labels']} labelings): "
                f"real mean slope {exch['real_mean']:+.4f} against the draws' {exch['perm_mean']:+.4f} "
                f"[{exch['perm_lo95']:+.4f}, {exch['perm_hi95']:+.4f}], one-sided p {_p(exch['p'])}."
            )
        else:
            L.append(
                f"- Fake spills, randomization test (D50): too few spills with spots in every ring "
                f"({exch['n_enter']} of {exch['n']})."
            )
        if "p" in place:
            L.append(
                f"- Before D50, kept for the record (too narrow: a spot against the other spots only): fake spills, "
                f"one per spill per draw ({place['n_spills']} spills, {place['n_fakes']} fakes, 2,000 "
                f"draws): real mean slope {place['real_mean_slope']:+.4f} against the fakes' "
                f"{place['fake_mean_slope']:+.4f} [{place['fake_lo95']:+.4f}, {place['fake_hi95']:+.4f}], placebo p "
                f"{_p(place['p'])}; a fake draw reaches one-sided p < 0.05 in {place['fake_false_alarm_rate']:.1%} "
                "of draws (about 5% if the control behaves)."
            )
        if "mean_slope" in timep:
            L.append(
                f"- Time placebo (the real sites, date moved two years earlier; {timep['n']} spills): mean slope "
                f"{timep['mean_slope']:+.4f} [{timep['t_lo95']:+.4f}, {timep['t_hi95']:+.4f}], two-sided t p "
                f"{_p(timep['t_p'])}. A negative slope means the inner rings were gaining on the outer rings "
                "before the spill, which works against H3 (conservative)."
            )
        L += [
            "",
            "Neighboring rings (inner minus outer E1; negative = the inner ring lost more):",
            "",
            "| spills | rings | mean difference [95%] | share with the inner ring more negative | Wilcoxon p | Holm p |",
            "|---|---|---|---|---|---|",
        ]
        for g, t in res.items():
            for q in t.get("pairs", []):
                L.append(
                    f"| {g} | {q['inner']} vs {q['outer']} m | {q['mean_difference']:+.4f} [{q['lo95']:+.4f}, "
                    f"{q['hi95']:+.4f}] | {q['share_inner_more_negative']:.0%} | {_p(q['wilcoxon_p'])} | {_p(q['holm_p'])} |"
                )
        real = res["all spills"]
        fakes_page = ordered_effect_tests(fwide, rng, boot).get("page", {})
        if "page" in real and fakes_page:
            ok = real["page"]["p"] < 0.05 and fakes_page["p"] >= 0.05
            L += [
                "",
                f"For the record (D47 as first run): Page's L, all spills p {_p(real['page']['p'])}; fake spills "
                f"(rows treated as independent) p {_p(fakes_page['p'])}; random-intercept mixed-model slope "
                f"{real['mixed']['slope']:+.4f}, p {_p(real['mixed']['p'])}. By the first rule: "
                f"{'supported' if ok else 'not supported'}.",
            ]
            rows.append({"index": index, "group": FAKE, "test": "page (D47)", **fakes_page})
        if index == "NDVI" and springs:
            ev = event_study(springs, index, wide.dropna().index, rng)
            rows += [{"index": index, "group": "all spills", "test": "event study", **r} for r in ev.to_dict("records")]
            years = sorted(ev["spring"].unique())
            L += [
                "",
                "Event study (NDVI): each ring's spill-minus-spots difference by spring from the spill, minus the "
                "spill's own mean before (springs -3 to -1 should sit near zero if the rings ran parallel):",
                "",
                "| ring | " + " | ".join(f"spring {k:+d}" for k in years) + " |",
                "|---|" + "---|" * len(years),
            ]
            for ring in rings:
                cells = []
                for k in years:
                    r = ev[(ev["ring"] == ring) & (ev["spring"] == k)].iloc[0]
                    cells.append(
                        f"{r['mean']:+.4f} [{r['lo95']:+.4f}, {r['hi95']:+.4f}] (n {int(r['n'])})"
                        if pd.notna(r.get("mean", np.nan))
                        else f"n {int(r['n'])}"
                    )
                L.append(f"| {ring} m | " + " | ".join(cells) + " |")
        L.append("")
    if main_p:
        holm = multipletests(list(main_p.values()), method="holm")[1]
        L += (
            [
                "## This sensor's indices, Holm-adjusted (main test, all spills)",
                "",
                "| index | one-sided t p | Holm p |",
                "|---|---|---|",
            ]
            + [f"| {i} | {_p(p)} | {_p(h)} |" for (i, p), h in zip(main_p.items(), holm)]
            + [""]
        )
    (out / "SUMMARY.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    pd.DataFrame(rows).to_csv(out / "h3_tests.csv", index=False)
    print(f"wrote {out / 'SUMMARY.md'}")


H3_OUT = {"Sentinel-2": "spills_9springs_rings", "Landsat": "spills_landsat_2010_rings"}


def holm_with(main: pd.DataFrame, key: tuple, p_new: float) -> float:
    """The Holm-adjusted p of one test when its raw p is replaced by p_new and the other tests stay as they are."""
    from statsmodels.stats.multitest import multipletests

    p = main.set_index(["sensor", "index"])["t_p"].copy()
    p.loc[key] = p_new
    return float(pd.Series(multipletests(p.to_numpy(), method="holm")[1], index=p.index).loc[key])


def leave_one_out(slopes: pd.Series) -> dict:
    """The main test's one-sided t p with each spill left out in turn: its range, and the spill whose removal raises
    it most (how much the verdict rests on one spill)."""
    from scipy import stats

    s = slopes.dropna()
    if len(s) < 6:
        return {}
    p = pd.Series({k: stats.ttest_1samp(s.drop(k), 0.0, alternative="greater").pvalue for k in s.index})
    return {"n": len(s), "p_min": float(p.min()), "p_max": float(p.max()), "worst": str(p.idxmax())}


def h3_combined(outs: dict = H3_OUT, name: str = "h3_SUMMARY.md", note: str = ""):
    """The H3 verdicts across both sensors (results/h3_SUMMARY.md, or name): the main test's p-values Holm-adjusted
    across the indices of both sensors, the placebo-in-space p, and the first rule's verdict beside the revised one."""
    from statsmodels.stats.multitest import multipletests

    parts = []
    for sensor, folder in outs.items():
        f = SPILL_R / folder / "h3_tests.csv"
        if f.exists():
            parts.append(pd.read_csv(f).assign(sensor=sensor))
    if len(parts) < 2:
        return
    t = pd.concat(parts, ignore_index=True)
    main = t[(t["test"] == "slope test") & (t["group"] == "all spills")].copy()
    main["holm_p"] = multipletests(main["t_p"], method="holm")[1]
    place = t[t["test"] == "placebo in space"].set_index(["sensor", "index"])["p"]
    exch = t[t["test"] == "randomization"].set_index(["sensor", "index"])  # D50 (b)
    med = t[(t["test"] == "median slope") & (t["group"] == "all spills")].set_index(["sensor", "index"])  # D50 (c)
    loo = (
        t[t["test"] == "leave one out"].set_index(["sensor", "index"])
        if "p_max" in t.columns
        else pd.DataFrame(columns=["p_max", "worst"])
    )
    timep = t[t["test"] == "time placebo"].set_index(["sensor", "index"])
    page = t[(t["test"] == "page (D47)")]
    L = [
        "# H3 across both sensors" + (f" ({note})" if note else ""),
        "",
        "**Revised rule (post hoc).** " + H3_RULE_REVISED + " " + H3_D50,
        "",
        "**First rule (D47), for the record.** " + H3_RULE,
        "",
        D50_NOTE,
        "",
        "| sensor | index | role | spills | mean slope per tenfold distance [95%] | median slope [95% bootstrap] | "
        "one-sided t p | Holm p (6 tests) | fake spills: randomization p (D50; spills that enter) | placebo-in-space p "
        "(before D50, too narrow) | time placebo slope, two-sided p | verdict (revised rule, D50 control) | verdict "
        "(first rule) | leaving one spill out: largest p, Holm p then |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for _, r in main.iterrows():
        k = (r["sensor"], r["index"])
        pp = place.get(k, np.nan)
        ex = exch.loc[k] if k in exch.index and pd.notna(exch.loc[k].get("p", np.nan)) else None
        control = ex["p"] if ex is not None else pp  # runs made before D50 keep their own control
        ok = r["holm_p"] < 0.05 and control < 0.05
        pg = page[(page["sensor"] == r["sensor"]) & (page["index"] == r["index"])].set_index("group")["p"]
        first = pg.get("all spills", np.nan) < 0.05 and pg.get(FAKE, np.nan) >= 0.05
        tp = timep.loc[k] if k in timep.index else None
        md = med.loc[k] if k in med.index else None
        L.append(
            f"| {r['sensor']} | {r['index']} | {'primary' if r['index'] == 'NDVI' else 'secondary'} | {int(r['n'])} | "
            f"{r['mean_slope']:+.4f} [{r['t_lo95']:+.4f}, {r['t_hi95']:+.4f}] | "
            + (f"{md['median']:+.4f} [{md['lo95']:+.4f}, {md['hi95']:+.4f}]" if md is not None else "")
            + f" | {_p(r['t_p'])} | {_p(r['holm_p'])} | "
            + (f"{_p(ex['p'])} ({int(ex['n_enter'])} of {int(ex['n'])})" if ex is not None else "not run")
            + f" | {_p(pp)} | "
            + (f"{tp['mean_slope']:+.4f}, {_p(tp['t_p'])}" if tp is not None else "")
            + f" | {'supported' if ok else 'not supported'} | {'supported' if first else 'not supported'} | "
            + (
                lambda w: (
                    f"{_p(w)} without {loo.loc[k, 'worst']}, Holm {_p(min(1.0, holm_with(main, k, w)))}"
                    if pd.notna(w)
                    else ""
                )
            )(loo["p_max"].get(k, np.nan))
            + " |"
        )
    if name != "h3_SUMMARY.md":  # D48: the earlier result beside, never replaced
        old = []
        for sensor, folder in H3_OUT.items():
            f = SPILL_R / folder / "h3_tests.csv"
            if f.exists():
                o = pd.read_csv(f)
                old.append(o[(o["test"] == "slope test") & (o["group"] == "all spills")].assign(sensor=sensor))
        if old:
            o = pd.concat(old, ignore_index=True)
            o["holm_p"] = multipletests(o["t_p"], method="holm")[1]
            L += [
                "",
                "Before D48 (first spill set, all land; results/h3_SUMMARY.md), kept beside:",
                "",
                "| sensor | index | spills | mean slope [95%] | Holm p |",
                "|---|---|---|---|---|",
            ]
            L += [
                f"| {r['sensor']} | {r['index']} | {int(r['n'])} | {r['mean_slope']:+.4f} [{r['t_lo95']:+.4f}, "
                f"{r['t_hi95']:+.4f}] | {_p(r['holm_p'])} |"
                for _, r in o.iterrows()
            ]
    L += [
        "",
        "Per-sensor tables, controls, neighboring rings, the typical spill and the event study: "
        + " and ".join(f"results/{f}/SUMMARY.md" for f in outs.values())
        + f". The results before plan D50: "
        f"results/before_D50/{name}. First results, not findings.",
    ]
    (SPILL_R / name).write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"wrote {SPILL_R / name}")


def h3_meta_s2() -> pd.DataFrame:
    """The Sentinel-2 spills' position (EPSG:6579, m), date and barrels, for colocated()."""
    import geopandas as gpd

    s = pd.read_parquet(AGENT / "spills.parquet")
    g = gpd.GeoSeries(gpd.points_from_xy(s["lon"], s["lat"]), crs=4326).to_crs(6579)
    return pd.DataFrame(
        {
            "x": g.x.to_numpy(),
            "y": g.y.to_numpy(),
            "date": pd.to_datetime(s["date"]).to_numpy(),
            "barrels": s["barrels"].to_numpy(),
            "report_number": s["report_number"].astype(str).to_numpy(),
        },
        index=s["spill_id"],
    )


def h3(a):
    """H3 in Sentinel-2: every ring measured alone (main, into --out/<ring>/) unless --h3-report-only, then h3_report and
    h3_combined."""
    import copy

    if not a.h3_report_only:
        for ring in RINGS:
            sub = copy.copy(a)
            sub.out, sub.zone = a.out / ring, [ring]
            print(f"ring {ring} m:", flush=True)
            main(sub)
    effects = {r: pd.read_csv(a.out / r / "effects.csv") for r in RINGS}
    placebos = {r: pd.read_csv(a.out / r / "placebos.csv") for r in RINGS}
    springs = {r: pd.read_csv(a.out / r / "spill_springs.csv") for r in RINGS}
    meta = event_meta(h3_meta_s2())
    merged = colocated(meta.loc[meta.index.isin(effects[RINGS[0]]["spill_id"])])
    h3_report(
        effects,
        placebos,
        springs,
        a.out,
        "Sentinel-2, 10 m, spills since mid-2018",
        H3_INDICES,
        kept_by_rules("Sentinel-2 (mid-2018 on)", "spills_statewide_v2"),
        merged,
    )
    h3_combined()


# ---- D48: the re-matched spills on natural land (H2, and H3 again) --------------------------------------------------
V2_ROLES = ("spill", "first match = corrected line", "corrected line", "added spill (never matched)")
V2_SOURCE = {"Sentinel-2": "spills_statewide_v2", "Landsat": "spills_2010_v2"}
V2_PARTS = ("", "_rematch", "_rematch_n", "_rematch_u")  # the first spill set's exports and the three re-match uploads
NATURAL_TABLE = S / "site_landcover_natural.csv"
NATURAL_STRICT = 0.9  # sensitivity, added when D48 was coded (Oct 18, before any run): sites at least 90% natural
H2_OUT = {"Sentinel-2": "h2_sentinel2_v2", "Landsat": "h2_landsat_v2"}
H3_V2_OUT = {"Sentinel-2": "spills_9springs_rings_v2", "Landsat": "spills_landsat_2010_rings_v2"}
H3_V2_SUMMARY = "h3_v2_SUMMARY.md"
H2_INDICES = {"Sentinel-2": ["NDVI", "NDMI", "NDRE"], "Landsat": ["NDVI", "NDMI", "SAVI"]}
H2_DECIDE = ("NDVI", "NDMI")  # NDVI decides greenness; NDMI as well for "fully supported"; the others are secondary
H2_GROUP = "50 barrels or more (rule group)"
INDEPENDENT = "not in the Sentinel-2 set"
GREENNESS = ("NDVI", "NDRE", "SAVI")  # indices whose spots' level is a greenness, so the effect reads as a share of it
H2_RULE = (
    "D48 (approved Oct 18, 2026, before any of these tests was run). H2 is supported for greenness when, "
    "for spills of 50 barrels or more in Sentinel-2, NDVI E1 and NDVI E2 are both below zero (one-sided t test p < "
    "0.05 each; an intersection-union test, so no further adjustment; Berger 1982) and each lies beyond the fake "
    "spills (placebo-in-space p < 0.05). Fully supported only if NDMI passes the same way. The Wilcoxon test is "
    "reported beside the t test. Landsat is the replication, with the Landsat spills not in the Sentinel-2 set as "
    "its independent part; secondary indices are Holm-adjusted (Holm 1979). Added after the first run, after an "
    "independent review (Oct 18; reporting only, every verdict unchanged): the independent part (the approved "
    "draft asked for it, the first report left it out), the label 'too few spills to decide' (a test the rule "
    "needs could not run and none that ran failed), the percent only for greenness indices, how many spills the "
    "fake-spill control covers, and E1 and E2 tied to the calendar first and second springs after (no spill "
    "changed)."
)
H2_D50 = (
    "Plan D50 (Oct 21, 2026, before this rerun): 'beyond the fake spills' is now the randomization test with the "
    "spill site exchangeable with its own spots (one-sided p < 0.05); the placebo-in-space p is kept beside, "
    "for the record only. Spills are D50 events (summed barrels decide the 50-barrel group). The rule is "
    "otherwise unchanged."
)


def on_calendar(t: pd.DataFrame, date) -> bool:
    """D48: E1 and E2 are the calendar first and second springs after the spill. label() counts the springs after from
    the first one with data, so when the calendar first spring has none, E1 and E2 are left empty instead."""
    after = t.loc[t["status"] == "after", "year"] if len(t) else pd.Series(dtype=int)
    return after.empty or int(after.min()) == first_spring_after(date)


def calendar_effects(t: pd.DataFrame, date) -> tuple:
    """E1 and E2 of one labeled series, empty when the calendar first spring after has no data (on_calendar)."""
    if not on_calendar(t, date):
        return np.nan, np.nan
    return effect(t)[0], second_after(t)


def v2_record(source: str):
    """The re-matched spills (zones/spill_rematch.py) and their sites, for D48. Sites: each spill's own site and the spots
    on its corrected line (line_role in V2_ROLES; spots left on a first-matched line of another product are out).
    Spills: date, barrels, product, cause, ecoregion, report number and position (EPSG:6579, m), with D37 rule 2 as
    amended (has a corrected line) and rule 3 (could show; on the pipe), keep_rules = both."""
    import pyogrio
    from data_rules import spill_rules

    gpkg = S / f"{source}.gpkg"
    sites = pyogrio.read_dataframe(gpkg, layer="sites", read_geometry=False)
    sites = sites[sites["line_role"].isin(V2_ROLES)].reset_index(drop=True)
    g = pyogrio.read_dataframe(gpkg, layer="spills_matched").to_crs(6579)
    rules = spill_rules(g.drop(columns="geometry")).set_index("spill_id")
    # Product = what PHMSA says spilled (phmsa_product: "Crude oil" or "Refined product" for all 175). Until Nov 7, 2026
    # this read spills_matched's commodity_group, which is the product code of the FIRST-matched Railroad Commission
    # line (spill_zones.py), not the spill: 8 of the 35 H4 spills were labelled "Natural gas" or "Highly volatile
    # liquid" that way (audit FIXLIST #26 item 7).
    spills = pd.DataFrame(
        {
            "date": pd.to_datetime(g["date"]).to_numpy(),
            "barrels": g["barrels"].to_numpy(),
            "commodity_group": g["phmsa_product"].to_numpy(),
            "cause": g["cause"].to_numpy(),
            "ecoregion": g["ecoregion"].to_numpy(),
            "report_number": g["report_number"].astype(str).to_numpy(),
            "x": g.geometry.x.to_numpy(),
            "y": g.geometry.y.to_numpy(),
            "has_corrected_line": (g["rrc_line_corrected"].notna() & (g["corrected_by"] != "none found")).to_numpy(),
        },
        index=pd.Index(g["spill_id"], name="spill_id"),
    )
    spills["can_show"], spills["on_pipe"] = rules["can_show"], rules["on_pipe"]
    spills["keep_rules"] = spills["has_corrected_line"] & spills["can_show"] & spills["on_pipe"]
    return sites, spills


def natural_shares(source: str) -> pd.DataFrame:
    """Per site of one v2 GeoPackage (zones/site_landcover.py --natural): the 50 m circle's natural and wetland shares
    (its two rings weighted by area, 1:3) and the smallest natural share of the four H3 rings."""
    t = pd.read_csv(NATURAL_TABLE)
    t = t[t["source"] == source]
    if t.duplicated(["site_id", "ring"]).any():
        raise ValueError(f"{NATURAL_TABLE.name}: duplicate site and ring rows for {source}")
    nat = t.pivot(index="site_id", columns="ring", values="natural")
    wet = t.pivot(index="site_id", columns="ring", values="wetland")
    return pd.DataFrame(
        {
            "circle_natural": (nat["0-25"] + 3 * nat["25-50"]) / 4,
            "circle_wetland": (wet["0-25"] + 3 * wet["25-50"]) / 4,
            "rings_natural_min": nat[RINGS].min(axis=1),
        }
    )


def v2_inputs(
    sensor: str,
    files: list,
    fixed: pd.DataFrame,
    rings: bool = False,
    threshold: float = MIN_NATURAL,
    wetland: bool = False,
):
    """The D48 inputs for main() (or spills_landsat.run): sites of spills that pass rules 2 and 3, the spills, the
    exports and fixed values, and the eligible sites (natural land: the 50 m circle, or with rings every H3 ring, at
    least threshold natural). wetland: the separate wetland group instead, spill sites whose circle is half or more
    wetland, against spots that are half or more natural or wetland. Also a table of every spill and where it stands.
    Plan D50 (a): the record's reports become events first (apply_events), so the rules and the tests see events."""
    sites, spills = v2_record(V2_SOURCE[sensor])
    spills, sites = apply_events(spills, events_table(), sites)
    sh = natural_shares(V2_SOURCE[sensor])
    share = sh["rings_natural_min"] if rings else sh["circle_natural"]
    if wetland:
        spill_sites = set(sh.index[sh["circle_wetland"] >= 0.5])
        spots = set(sh.index[sh["circle_natural"] + sh["circle_wetland"] >= 0.5])
        eligible = {s for s in spots if not s.endswith("_spill")} | {s for s in spill_sites if s.endswith("_spill")}
    else:
        eligible = set(share.index[share >= threshold])
    pop = spills[["date", "barrels", "reports", "has_corrected_line", "can_show", "on_pipe", "keep_rules"]].copy()
    own = sh.reindex([f"{s}_spill" for s in pop.index])
    pop["spill_circle_natural"] = own["circle_natural"].to_numpy()
    pop["spill_circle_wetland"] = own["circle_wetland"].to_numpy()
    pop["spill_rings_natural_min"] = own["rings_natural_min"].to_numpy()
    pop["spill_site_eligible"] = [f"{s}_spill" in eligible for s in pop.index]
    keep = pop.index[pop["keep_rules"]]
    sites = sites[sites["spill_id"].isin(keep)].reset_index(drop=True)
    cand = sites[sites["site"] == "candidate"]
    pop["natural_line_spots"] = (
        pop.index.map(cand.assign(ok=cand["site_id"].isin(eligible)).groupby("spill_id")["ok"].sum())
        .fillna(0)
        .astype(int)
    )
    return {"sites": sites, "spills": spills, "files": files, "fixed": fixed, "eligible": eligible}, pop


def s2_files_and_fixed():
    """The Sentinel-2 exports (every spring 2018-2026, each of the four uploads) and fixed values for the v2 sites."""
    files = [STATS / f"spills_v1{part}_per_image_{y}_10m.csv" for y in range(2018, 2027) for part in V2_PARTS]
    missing = [f.name for f in files if not f.exists()]
    if missing:
        raise SystemExit(f"exports not synced: {missing}")
    fixed = pd.concat(
        [
            pd.read_csv(STATS / ("sample_v1_b50_and_spills_v1_fixed.csv" if not part else f"spills_v1{part}_fixed.csv"))
            for part in V2_PARTS
        ],
        ignore_index=True,
    )
    return files, fixed.drop_duplicates("zone_id")


def merged_in(eff: pd.DataFrame, spills: pd.DataFrame, rings: bool = False) -> dict:
    """Co-located reports (colocated) among the spills of one run that have an NDVI E1 (with rings: in every ring)."""
    e = eff[eff["index"] == "NDVI"]
    if rings:
        have = e.groupby("spill_id")["E1"].apply(lambda v: v.notna().all() and len(v) == len(RINGS))
        ids = have.index[have]
    else:
        ids = e.loc[e["E1"].notna(), "spill_id"].unique()
    return colocated(spills.loc[spills.index.isin(ids)])


def population_lines(pop: pd.DataFrame, eff: pd.DataFrame, merged: dict, rings: bool = False) -> list:
    """Where every re-matched spill went: the rules, natural land, matching, and an E1 and E2 to test."""
    e = eff[eff["index"] == "NDVI"]
    if rings:  # H3: an E1 in every ring (eff holds every ring's rows)
        full = e.groupby("spill_id")["E1"].apply(lambda v: v.notna().all() and len(v) == len(RINGS))
        have = pd.DataFrame({"E1": np.where(full, 0.0, np.nan), "E2": np.nan}, index=full.index)
    else:
        have = e.set_index("spill_id")[["E1", "E2"]]
    drop = {x for v in merged.values() for x in v}
    k = pop[pop["keep_rules"]]
    nat = k[k["spill_site_eligible"]]
    matched = set(eff["spill_id"])
    no_spot = nat[~nat.index.isin(matched)]
    e1 = [s for s in nat.index if s in have.index and pd.notna(have.loc[s, "E1"]) and s not in drop]
    e2 = [s for s in e1 if pd.notna(have.loc[s, "E2"])]
    wet = int((k["spill_circle_wetland"] >= 0.5).sum())
    events = (
        (events_line(events_table(), {x for v in pop["reports"] for x in str(v).split("; ")}) + " ")
        if "reports" in pop
        else ""
    )
    return [
        f"{events}Re-matched spill events: {len(pop)}. No corrected line: {int((~pop['has_corrected_line']).sum())}; nothing "
        f"reached soil or water and nothing burned, or at a station: {int((pop['has_corrected_line'] & ~pop['keep_rules']).sum())}. "
        f"Of the {len(k)} that pass rules 2 and 3, the spill site is natural land at {len(nat)} "
        f"({'every ring' if rings else 'the 50 m circle'} at least half natural); {wet} are mostly wetland "
        f"({'not part of H3' if rings else 'reported on their own below'}). Of the {len(nat)}, {len(no_spot)} have no "
        f"comparison spot: {int((no_spot['natural_line_spots'] == 0).sum())} because no spot on their line is natural "
        f"land, {int((no_spot['natural_line_spots'] > 0).sum())} because their natural spots differ in land cover "
        f"class, soil or terrain (D18). With springs on both sides: {len(e1)} spills have an E1"
        + (" in every ring" if rings else f" and {len(e2)} an E2")
        + f" (events at one place with the same first "
        f"spring after counted once: {len(drop)} merged"
        + (f", {'; '.join(f'{a} with {b}' for a, v in merged.items() for b in v)}" if drop else "")
        + ").",
        "",
    ]


def h2_rows(eff, pla, index: str, groups: dict, rng, boot: int, draws: int, rng50=None) -> list:
    """For one index: E1 and E2 for each group of spills: mean, t and BCa intervals, one-sided t and Wilcoxon tests, the
    effect as a share of the spots' own level before (greenness indices), the smallest detectable mean, the fake
    spills (one per spill per draw, among the spills with two or more spots) and the date moved two years. Plan D50:
    the median with a bootstrap interval (and as a share of the spots' level) and the randomization test (exchange_*;
    every spill with a spot enters), from their own generator rng50."""
    rng50 = np.random.default_rng(D50_SEED) if rng50 is None else rng50
    rows = []
    e = eff[eff["index"] == index].set_index("spill_id")
    p = pla[pla["index"] == index]
    alts = p[p["test"] == EXCHANGE].set_index(["spill_id", "site_id"]) if (p["test"] == EXCHANGE).any() else None
    for g, ids in groups.items():
        for E in ("E1", "E2"):
            v = e.loc[e.index.isin(ids), E].dropna()
            st = slope_test(v, rng, boot, alternative="less")
            row = {"index": index, "group": g, "measure": E, "n": len(v)}
            if "mean_slope" in st:
                level = e.loc[v.index, "spots_before"].mean()
                share = (
                    (lambda x: float(100 * x / level))
                    if index in GREENNESS and level and level > 0
                    else (lambda x: np.nan)
                )
                row |= {
                    "mean": st["mean_slope"],
                    "t_lo95": st["t_lo95"],
                    "t_hi95": st["t_hi95"],
                    "bca_lo95": st["bca_lo95"],
                    "bca_hi95": st["bca_hi95"],
                    "t_p": st["t_p"],
                    "wilcoxon_p": st["wilcoxon_p"],
                    "share_below_zero": float((v < 0).mean()),
                    "pct_of_spots_level": share(st["mean_slope"]),
                    "smallest_detectable": -smallest_detectable(v),
                }
                md = median_interval(v, rng50, boot)
                row |= {
                    "median": md["median"],
                    "median_lo95": md["lo95"],
                    "median_hi95": md["hi95"],
                    "pct_lo95": share(st["t_lo95"]),
                    "pct_hi95": share(st["t_hi95"]),
                    "median_pct": share(md["median"]),
                    "median_pct_lo95": share(md["lo95"]),
                    "median_pct_hi95": share(md["hi95"]),
                }
                ex = exchange_test(
                    v, alts[E] if alts is not None else pd.Series(dtype=float), rng50, alternative="less"
                )
                row |= {f"exchange_{k}": x for k, x in ex.items() if k != "alternative"}
                fakes = p[p["test"] == "same-line spot"].set_index(["spill_id", "site_id"])[E]
                # sensitivity (the audit's scratch version): the real value pooled with the earlier fakes (a spot
                # against the other spots only), so a spill with one spot cannot change label
                ex2 = exchange_test(v, fakes, rng50, alternative="less")
                row |= {"exchange_twospot_p": ex2.get("p", np.nan), "exchange_twospot_n_enter": ex2["n_enter"]}
                pl = placebo_in_space(v, fakes, rng, draws, alternative="less")
                row |= {f"placebo_{k}": x for k, x in pl.items()}
                shift = p[(p["test"] == "date two years earlier") & p["spill_id"].isin(v.index)][E].dropna()
                ts = slope_test(shift, rng, boot, alternative="two-sided")
                row |= {
                    "time_placebo_n": ts["n"],
                    "time_placebo_mean": ts.get("mean_slope", np.nan),
                    "time_placebo_p": ts.get("t_p", np.nan),
                }
            rows.append(row)
    return rows


def _placebo_cell(r: dict) -> str:
    """The fake-spill p with how many of the group's spills it covers (only spills with two or more spots have fakes)."""
    pp, k, n = r.get("placebo_p", np.nan), r.get("placebo_n_spills", np.nan), int(r["n"])
    cover = f"{int(k) if pd.notna(k) else 0} of {n} spills"
    if pd.isna(pp):
        return f"too few ({cover} have fakes)"
    return f"{_p(pp)} ({cover}; {r['placebo_fake_false_alarm_rate']:.0%} of fake draws reach p < 0.05)"


def _exchange_text(r: dict) -> str:
    """Plan D50's randomization p with how many of the group's spills enter (every spill with a matched spot)."""
    pp, k, n = r.get("exchange_p", np.nan), r.get("exchange_n_enter", np.nan), int(r["n"])
    cover = f"{int(k) if pd.notna(k) else 0} of {n} spills"
    return f"too few ({cover} have spots)" if pd.isna(pp) else f"{_p(pp)} ({cover})"


def _typical_text(r: dict) -> str:
    """Plan D50's median spill [95% bootstrap]."""
    return (
        f"{r['median']:+.4f} [{r['median_lo95']:+.4f}, {r['median_hi95']:+.4f}]"
        if pd.notna(r.get("median", np.nan))
        else ""
    )


def _pct_text(r: dict) -> str:
    """The mean [95% t] and the median [95% bootstrap] as a % of the spots' level before (greenness indices)."""
    if pd.isna(r.get("pct_of_spots_level", np.nan)):
        return ""
    s = f"mean {r['pct_of_spots_level']:+.1f}%"
    if pd.notna(r.get("pct_lo95", np.nan)):
        s += f" [{r['pct_lo95']:+.1f}, {r['pct_hi95']:+.1f}]"
    if pd.notna(r.get("median_pct", np.nan)):
        s += f"; median {r['median_pct']:+.1f}% [{r['median_pct_lo95']:+.1f}, {r['median_pct_hi95']:+.1f}]"
    return s


def h2_report(
    runs: dict,
    pop: pd.DataFrame,
    spills: pd.DataFrame,
    out: Path,
    sensor: str,
    rng,
    boot: int = 4000,
    draws: int = 2000,
    old: dict | None = None,
    independent: set | None = None,
):
    """H2's SUMMARY.md and h2_tests.csv for one sensor. runs: {"main": (eff, pla), "strict": ..., "wetland": ...};
    independent (Landsat): the spills not in the Sentinel-2 set, reported as the replication's independent part."""
    from statsmodels.stats.multitest import multipletests

    rng50 = np.random.default_rng(D50_SEED)
    merged = {name: merged_in(e, spills) for name, (e, _) in runs.items()}
    eff, pla = runs["main"]
    drop = {x for v in merged["main"].values() for x in v}
    bar = eff.drop_duplicates("spill_id").set_index("spill_id")["barrels"]
    ids = set(bar.index) - drop
    big = {s for s in ids if bar[s] >= 50}
    groups = {H2_GROUP: big, "all spills": ids}
    if independent is not None:
        groups |= {
            f"{INDEPENDENT}, 50 barrels or more": big & independent,
            f"{INDEPENDENT}, all spills": ids & independent,
        }
    rows = []
    for index in H2_INDICES[sensor]:
        rows += h2_rows(eff, pla, index, groups, rng, boot, draws, rng50)
        if "strict" in runs:
            e9, p9 = runs["strict"]
            d9 = {x for v in merged["strict"].values() for x in v}
            b9 = e9.drop_duplicates("spill_id").set_index("spill_id")["barrels"]
            i9 = set(b9.index) - d9
            rows += h2_rows(
                e9,
                p9,
                index,
                {"90% natural, 50 barrels or more": {s for s in i9 if b9[s] >= 50}, "90% natural, all spills": i9},
                rng,
                boot,
                draws,
                rng50,
            )
    t = pd.DataFrame(rows)
    sec = t[(t["group"] == H2_GROUP) & ~t["index"].isin(H2_DECIDE) & t["t_p"].notna()]
    t["holm_p_secondary"] = np.nan
    if len(sec):
        t.loc[sec.index, "holm_p_secondary"] = multipletests(sec["t_p"], method="holm")[1]
    t.to_csv(out / "h2_tests.csv", index=False)
    L = [
        f"# H2: do spills of 50 barrels or more lower greenness and moisture for at least a growing season? ({sensor})",
        "",
        f"**Verdict under D48 ({'decides H2' if sensor == 'Sentinel-2' else 'the replication'}; D50 control): "
        f"{h2_words(h2_verdict(t))}.** With the fake-spill control before D50: "
        f"{h2_words(h2_verdict(t, control='placebo_p'))}.",
        "",
        "**Rule.** " + H2_RULE + " " + H2_D50,
        "",
        D50_NOTE,
        "",
        "E1 = the first spring after the spill, E2 = the second spring after (12 or more months later); each is the "
        "spill site minus the mean of its matched same-line spots in the same passes, minus that difference averaged "
        "over the springs before (BACI; Stewart-Oaten et al. 1986). Negative = lost more than its spots. Natural land "
        "only (D48), judged from the land cover of each site (Annual NLCD 1985 and the year before the spill); the "
        "pixels inside a kept site are not yet filtered one by one (that needs the Annual NLCD exports in the queue).",
        "",
    ]
    L += population_lines(pop, eff, merged["main"])
    if independent is not None:
        L += [
            f"Overlap with Sentinel-2: {len(big - independent)} of the {len(big)} spills of 50 barrels or more are also in "
            f"the Sentinel-2 set (same PHMSA report), so the Landsat test is not independent of it; the "
            f"{len(big & independent)} that are not are reported as the independent part.",
            "",
        ]
    L += [
        "| index | spills | measure | n | mean [95% t] | median, the typical spill [95% bootstrap] | % of the spots' "
        "index before | one-sided t p | Wilcoxon p | fake spills: randomization p (D50; spills that enter) | fake "
        "spills before D50 (too narrow; spills with two or more spots) | date two years earlier: mean, p | smallest "
        "detectable | Holm p (secondary) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in t.to_dict("records"):
        if pd.isna(r.get("mean", np.nan)):
            L.append(f"| {r['index']} | {r['group']} | {r['measure']} | {r['n']} | too few | | | | | | | | | |")
            continue
        L.append(
            f"| {r['index']} | {r['group']} | {r['measure']} | {r['n']} | {r['mean']:+.4f} [{r['t_lo95']:+.4f}, "
            f"{r['t_hi95']:+.4f}] | {_typical_text(r)} | {_pct_text(r)} | {_p(r['t_p'])} | {_p(r['wilcoxon_p'])} | "
            f"{_exchange_text(r)} | {_placebo_cell(r)} | {r['time_placebo_mean']:+.4f}, {_p(r['time_placebo_p'])} | "
            f"{r['smallest_detectable']:+.4f} | "
            + (_p(r["holm_p_secondary"]) if pd.notna(r["holm_p_secondary"]) else "")
            + " |"
        )
    L += [
        "",
        "Reading the controls: the randomization test (D50) uses every spill with at least one matched spot (one "
        "spot: a sign flip; h2_tests.csv also holds exchange_twospot_p, the narrower version in which only spills "
        "with two or more spots change label). The fake-spill control before D50 could only use spills with two or more matched spots "
        "and compared a spot with the other spots only, so it varied too little and its p was too small; it is kept "
        "for the record. The date moved two years earlier compares springs before the spill with "
        "earlier ones; a value away from zero there is a shift shared by many spills in those years, not the spill, "
        "and makes a pass that is close to 0.05 less certain. For a spill dated in March or April, the moved date's "
        "second spring after is the real spill's own spring, so the E2 time placebo is partly contaminated.",
    ]
    if "strict" in runs:
        a_, b_ = (
            t[(t["index"] == "NDVI") & (t["group"] == g) & (t["measure"] == "E1")]["mean"]
            for g in (H2_GROUP, "90% natural, 50 barrels or more")
        )
        if len(a_) and len(b_) and pd.notna(a_.iloc[0]) and pd.notna(b_.iloc[0]):
            L += [
                "",
                f"Sites at least 90% natural (sensitivity): NDVI E1 for spills of 50 barrels or more is "
                f"{b_.iloc[0]:+.4f}, against {a_.iloc[0]:+.4f} with the half-natural rule"
                f" ({'same direction' if np.sign(a_.iloc[0]) == np.sign(b_.iloc[0]) else 'opposite direction'}, "
                f"{'smaller' if abs(b_.iloc[0]) < abs(a_.iloc[0]) else 'larger'} in size).",
            ]
    if "wetland" in runs:
        we, _ = runs["wetland"]
        wd = {x for v in merged["wetland"].values() for x in v}
        we = we[~we["spill_id"].isin(wd)]
        L += ["", "Wetland spills (descriptive; D48 keeps them apart from dry land):", ""]
        for index in ("NDVI", "NDMI"):
            for E in ("E1", "E2"):
                v = we.loc[(we["index"] == index), E].dropna()
                md = median_interval(v, rng50, boot)
                L.append(
                    f"- {index} {E}: "
                    + (
                        f"mean {v.mean():+.4f}, median {v.median():+.4f}"
                        + (f" [{md['lo95']:+.4f}, {md['hi95']:+.4f}]" if pd.notna(md["lo95"]) else "")
                        + f", {len(v)} spills"
                        if len(v)
                        else "no spill with this measure"
                    )
                )
    if old:
        L += [
            "",
            "Earlier result, kept and never replaced (first spill set, all land, before D48; spills of 50 barrels "
            "or more; E1 only"
            + ("; Landsat 50 m circle, strict matching" if sensor == "Landsat" else "")
            + "): "
            + "; ".join(f"{k} {v:+.4f}" for k, v in old.items())
            + ".",
        ]
    L += [
        "",
        "First results, not findings. The verdict across both sensors is in results/h2_SUMMARY.md; the results "
        "before plan D50 are in results/before_D50.",
    ]
    (out / "SUMMARY.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"wrote {out / 'SUMMARY.md'}")
    return t


def h2_verdict(t: pd.DataFrame, group: str = H2_GROUP, control: str | None = None) -> dict:
    """D48's rule on one sensor's h2_tests table: each of NDVI E1 and E2 (and NDMI for 'fully') below zero with one-sided
    t p < 0.05 and beyond the fake spills (p < 0.05). untestable: a test the rule needs could not be run (too few spills
    or fakes) and none that ran failed, so the data cannot decide; a test that ran and failed decides 'not supported'.
    control: the fake-spill column; by default plan D50's randomization p (exchange_p) when the table has it, else the
    placebo-in-space p (tables made before D50)."""
    control = control or ("exchange_p" if "exchange_p" in t.columns else "placebo_p")

    def check(index):
        r = t[(t["index"] == index) & (t["group"] == group)].set_index("measure")
        ps = [
            r.loc[E, k] if E in r.index and k in r.columns else np.nan for E in ("E1", "E2") for k in ("t_p", control)
        ]
        return all(pd.notna(x) and x < 0.05 for x in ps), any(pd.notna(x) and x >= 0.05 for x in ps)

    green, green_failed = check("NDVI")
    moist, _ = check("NDMI")
    return {"greenness": green, "fully": green and moist, "untestable": not green and not green_failed}


def h2_words(v: dict) -> str:
    return (
        "fully supported"
        if v["fully"]
        else "supported for greenness"
        if v["greenness"]
        else "too few spills to decide"
        if v["untestable"]
        else "not supported"
    )


def h2_combined():
    """H2 across both sensors (results/h2_SUMMARY.md): the verdict first (Sentinel-2 decides), then each sensor's tests
    for the rule group, Landsat's independent part, and the smallest detectable effects."""
    parts = {s: SPILL_R / f / "h2_tests.csv" for s, f in H2_OUT.items()}
    if not all(f.exists() for f in parts.values()):
        return
    t = {s: pd.read_csv(f) for s, f in parts.items()}
    v = {s: h2_words(h2_verdict(x)) for s, x in t.items()}

    def row(s, group, index, E):
        r = t[s][(t[s]["group"] == group) & (t[s]["index"] == index) & (t[s]["measure"] == E)]
        return r.iloc[0] if len(r) else None

    def said(r):
        if r is None or pd.isna(r.get("mean", np.nan)):
            return "too few spills"
        ex = r.get("exchange_p", np.nan)
        return (
            f"{r['mean']:+.3f}, median {r.get('median', np.nan):+.3f} (n {int(r['n'])}, one-sided p "
            f"{_p(r['t_p']) if r['t_p'] < 0.001 else round(r['t_p'], 3)}, randomization p "
            + (f"{_p(ex) if ex < 0.001 else round(ex, 3)}" if pd.notna(ex) else "too few")
            + f", smallest detectable {r['smallest_detectable']:+.3f})"
        )

    s2e1, s2e2 = row("Sentinel-2", H2_GROUP, "NDVI", "E1"), row("Sentinel-2", H2_GROUP, "NDVI", "E2")
    le1, le2 = row("Landsat", H2_GROUP, "NDVI", "E1"), row("Landsat", H2_GROUP, "NDVI", "E2")
    ie1 = row("Landsat", f"{INDEPENDENT}, 50 barrels or more", "NDVI", "E1")
    ie2 = row("Landsat", f"{INDEPENDENT}, 50 barrels or more", "NDVI", "E2")
    before = {s: h2_words(h2_verdict(x, control="placebo_p")) for s, x in t.items()}
    head = [
        "| sensor | spills | index | measure | n | mean [95% t] | median, the typical spill [95% bootstrap] | % of "
        "the spots' greenness before | one-sided t p | fake spills: randomization p (D50; spills that enter) | fake "
        "spills before D50 (too narrow) | smallest detectable |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]

    def table(groups_by_sensor):
        out = []
        for s in t:
            for g in groups_by_sensor(s):
                for index in H2_DECIDE:
                    for E in ("E1", "E2"):
                        r = row(s, g, index, E)
                        if r is None:
                            continue
                        if pd.isna(r.get("mean", np.nan)):
                            out.append(f"| {s} | {g} | {index} | {E} | {int(r['n'])} | too few | | | | | | |")
                            continue
                        d = r.to_dict()
                        out.append(
                            f"| {s} | {g} | {index} | {E} | {int(r['n'])} | {r['mean']:+.4f} [{r['t_lo95']:+.4f}, "
                            f"{r['t_hi95']:+.4f}] | {_typical_text(d)} | {_pct_text(d)} | {_p(r['t_p'])} | "
                            f"{_exchange_text(d)} | {_placebo_cell(d)} | {r['smallest_detectable']:+.4f} |"
                        )
        return out

    L = (
        [
            "# H2 across both sensors (D48, with plan D50)",
            "",
            f"**H2 under D48 with D50's fake-spill control: {v['Sentinel-2']}.** Sentinel-2 decides: NDVI E1 {said(s2e1)}, "
            f"E2 {said(s2e2)}. Landsat, the replication, is {v['Landsat']}: NDVI E1 {said(le1)}, E2 {said(le2)}; its "
            f"spills not in the Sentinel-2 set (the independent part): E1 {said(ie1)}, E2 {said(ie2)}. With the control "
            f"before D50: Sentinel-2 {before['Sentinel-2']}, Landsat {before['Landsat']}.",
            "",
            "**Rule.** " + H2_RULE + " " + H2_D50,
            "",
            D50_NOTE,
            "",
        ]
        + head
        + table(lambda s: [H2_GROUP] + ([f"{INDEPENDENT}, 50 barrels or more"] if s == "Landsat" else []))
    )

    def two(s, E):
        r = row(s, H2_GROUP, "NDVI", E)
        p, k = (
            (r.get("exchange_twospot_p", np.nan), r.get("exchange_twospot_n_enter", np.nan))
            if r is not None
            else (np.nan, np.nan)
        )
        return f"{E} {_p(p)} ({int(k)} of {int(r['n'])} spills)" if pd.notna(p) else f"{E} too few"

    L += [
        "",
        "Sensitivity of the D50 control (the audit's scratch version): the real value pooled only with the earlier "
        "fakes (a spot against the other spots), so a spill with one spot cannot change label; NDVI, 50 barrels or "
        "more: " + "; ".join(f"{s} " + ", ".join(two(s, E) for E in ("E1", "E2")) for s in t) + ".",
    ]
    L += (
        ["", "All spills on natural land (any size; the spill headline, not the H2 rule group):", ""]
        + head
        + table(lambda s: ["all spills"])
    )
    L += [
        "",
        "Per-sensor tables (all spills, sites at least 90% natural, wetland spills, secondary indices with Holm's "
        "adjustment, the date moved two years and how to read the controls): "
        + " and ".join(f"results/{f}/SUMMARY.md" for f in H2_OUT.values())
        + ". The results before plan D50: "
        "results/before_D50/h2_SUMMARY.md. First results, not findings.",
    ]
    (SPILL_R / "h2_SUMMARY.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"wrote {SPILL_R / 'h2_SUMMARY.md'}")


def old_h2(sensor: str) -> dict:
    """The first spill set's E1 for spills of 50 barrels or more (all land, before D48), to show beside."""
    f = SPILL_R / ("spills_9springs" if sensor == "Sentinel-2" else "spills_landsat_2010") / "summary.csv"
    if not f.exists():
        return {}
    s = pd.read_csv(f)
    if "circle" in s.columns:
        s = s[(s["circle"] == "50m") & (s["matching"] == "strict")]
    s = s[s["spills"].str.startswith("50 barrels")]
    return {f"{r['index']} E1 (n {int(r['n'])})": r["mean_E1"] for _, r in s.iterrows() if r["index"] in H2_DECIDE}


def h2_saved(out: Path) -> dict:
    """The saved H2 runs of one sensor (main, strict, wetland), for --h2-report-only."""
    return {
        name: (pd.read_csv(f / "effects.csv"), pd.read_csv(f / "placebos.csv"))
        for name, f in (("main", out), ("strict", out / "strict"), ("wetland", out / "wetland"))
        if (f / "effects.csv").exists()
    }


def h2(a):
    """H2 in Sentinel-2 (D48): the main run, the 90%-natural sensitivity and the wetland group, then the report."""
    import copy

    files, fixed = s2_files_and_fixed()
    inputs, pop = v2_inputs("Sentinel-2", files, fixed)
    if a.h2_report_only:
        runs = h2_saved(a.out)
    else:
        runs = {}
        for name, kw in (("main", {}), ("strict", {"threshold": NATURAL_STRICT}), ("wetland", {"wetland": True})):
            run_inputs = inputs if name == "main" else v2_inputs("Sentinel-2", files, fixed, **kw)[0]
            sub = copy.copy(a)
            sub.out = a.out if name == "main" else a.out / name
            print(f"H2 Sentinel-2, {name}:", flush=True)
            eff, pla, _, _, _ = main(sub, run_inputs)
            runs[name] = (eff, pla)
    pop.to_csv(a.out / "spills_population.csv")
    h2_report(runs, pop, inputs["spills"], a.out, "Sentinel-2", np.random.default_rng(392), old=old_h2("Sentinel-2"))
    h2_combined()


def h3_natural(a):
    """H3 again on the re-matched spills on natural land (D48): every ring measured alone, every ring of the spill site
    and its spots at least half natural."""
    import copy

    files, fixed = s2_files_and_fixed()
    inputs, pop = v2_inputs("Sentinel-2", files, fixed, rings=True)
    if not a.h3_report_only:
        for ring in RINGS:
            sub = copy.copy(a)
            sub.out, sub.zone = a.out / ring, [ring]
            print(f"ring {ring} m:", flush=True)
            main(sub, inputs)
    pop.to_csv(a.out / "spills_population.csv")
    effects = {r: pd.read_csv(a.out / r / "effects.csv") for r in RINGS}
    placebos = {r: pd.read_csv(a.out / r / "placebos.csv") for r in RINGS}
    springs = {r: pd.read_csv(a.out / r / "spill_springs.csv") for r in RINGS}
    all_rings = pd.concat([effects[r].assign(ring=r) for r in RINGS])
    merged = merged_in(all_rings, inputs["spills"], rings=True)
    h3_report(
        effects,
        placebos,
        springs,
        a.out,
        "Sentinel-2, 10 m, re-matched spills on natural land (D48)",
        H3_INDICES,
        None,
        merged,
        combined=H3_V2_SUMMARY,
    )
    with open(a.out / "SUMMARY.md", "a", encoding="utf-8") as fh:
        fh.write("\n" + "\n".join(population_lines(pop, all_rings, merged, rings=True)))
    h3_combined(H3_V2_OUT, H3_V2_SUMMARY, "re-matched spills on natural land, D48")


def check_flags(ap, args):
    """D48's runs never write over the earlier results: refuse flags that only make sense together."""
    if args.natural and not args.h3:
        ap.error("--natural needs --h3")
    if args.h2_report_only and not args.h2:
        ap.error("--h2-report-only needs --h2")
    if args.h3_report_only and not args.h3:
        ap.error("--h3-report-only needs --h3")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=SPILL_R / "spills_9springs")
    ap.add_argument(
        "--h3-report-only", action="store_true", help="with --h3: rebuild the H3 reports from the saved rings"
    )
    ap.add_argument(
        "--h3",
        action="store_true",
        help="H3: every distance ring alone, then the ordered tests (default "
        "--out outputs/results/spills_9springs_rings)",
    )
    ap.add_argument("--hand-m", type=float, default=2.0)
    ap.add_argument("--slope-deg", type=float, default=2.0)
    ap.add_argument(
        "--broad-landcover",
        action="store_true",
        help="match the NLCD group (any forest, any grassland) instead of the class",
    )
    ap.add_argument("--no-soil", action="store_true", help="do not require the same soil texture class")
    ap.add_argument(
        "--h2",
        action="store_true",
        help="H2 (D48): re-matched spills on natural land, E1 and E2 (default --out outputs/results/h2_sentinel2_v2)",
    )
    ap.add_argument("--h2-report-only", action="store_true", help="with --h2: rebuild the reports from the saved runs")
    ap.add_argument(
        "--natural",
        action="store_true",
        help="with --h3: the re-matched spills on natural land (D48; "
        "default --out outputs/results/spills_9springs_rings_v2)",
    )
    args = ap.parse_args()
    check_flags(ap, args)
    if args.h2:
        if args.out == SPILL_R / "spills_9springs":
            args.out = SPILL_R / H2_OUT["Sentinel-2"]
        args.out.mkdir(parents=True, exist_ok=True)
        h2(args)
    elif args.h3:
        if args.out == SPILL_R / "spills_9springs":
            args.out = SPILL_R / (H3_V2_OUT["Sentinel-2"] if args.natural else "spills_9springs_rings")
        args.out.mkdir(parents=True, exist_ok=True)
        h3_natural(args) if args.natural else h3(args)
    else:
        main(args)
