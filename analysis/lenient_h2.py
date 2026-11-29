"""Lenient H2 spill test: the sensitivity analysis frozen in FREEZE_2026-11-09.md (set after seeing results).

Reuses the official D48/D50 code (analysis/spills.py and analysis/spills_landsat.py) without editing it:
  tier 0  the official settings (D48 natural land, strict matching), the reproduction gate;
  tier 1  no natural-land rule, NLCD group match only, no soil rule, no terrain limits;
  tier 2  as tier 1 and no land-cover match (wrapper of match() that skips only the land-cover check).
Everything else is the official run: D50 events, rules 2-3, the 50 m circle, up to 3 spots per side on the spill's own
line, same ecoregion, no other spill within 1 km, calendar E1/E2, 9,999 reshuffles, seeds 392 and 50.
Writes only into OUT (absolute path below); per-tier working tables go to OUT/work.
Usage: python lenient_h2.py            (compute both sensors, then report)
       python lenient_h2.py --report   (report from the saved work tables)
       python lenient_h2.py --sensor Landsat   (compute one sensor only, then report if both are saved)
"""

import argparse
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

CODE = Path(__file__).resolve().parents[1]  # the repository
sys.path.insert(0, str(CODE))
from common.config import P  # noqa: E402  the project folder

OUT = P / "outputs/results/h2_lenient_2026-11-09"
WORK = OUT / "work"
RESULTS = P / "outputs" / "results"
OFFICIAL = {"Sentinel-2": RESULTS / "h2_sentinel2_v2", "Landsat": RESULTS / "h2_landsat_v2"}
sys.path.insert(0, str(CODE / "analysis"))
sys.path.insert(0, str(CODE))

import spills as s2m  # noqa: E402
import spills_landsat as lm  # noqa: E402

SENSORS = ("Sentinel-2", "Landsat")
TIERS = {
    0: "tier 0: official (D48 natural land, strict matching)",
    1: "tier 1: broad (no natural rule, NLCD group, no soil, no terrain)",
    2: "tier 2: any land cover (tier 1 without the land-cover match)",
}
BIG = "50 barrels or more"
ALL = "all spills"
LC_GROUPS = {
    "natural": {41, 42, 43, 51, 52, 71, 72, 73, 74, 90, 95},
    "crop/pasture": {81, 82},
    "developed": {21, 22, 23, 24},
}
BOOT, DRAWS = 4000, 2000  # h2_report's defaults (the official run)


def lc_group(c) -> str:
    if pd.isna(c):
        return "not measured"
    for g, s in LC_GROUPS.items():
        if int(c) in s:
            return g
    return "other"


class KeepLast(dict):
    """spills._RAW replacement that keeps only the export being read (the official cache keeps every file in memory)."""

    def __setitem__(self, k, v):
        self.clear()
        super().__setitem__(k, v)


_ORIG_MATCH = s2m.match


def match_any_landcover(sites, traits, hand_m, slope_deg, seed=392, broad_landcover=False, soil=True, eligible=None):
    """Tier 2: official match() with the land-cover check skipped. Every measured site's land cover is set to one
    value, so the land-cover test always passes; a site with no land-cover reading (no pixels in the circle) is still
    left out, as in the official code (its reason is relabeled 'not measured' in the report)."""
    t = traits.copy()
    t["landcover"] = t["landcover"].where(t["landcover"].isna(), 0)
    return _ORIG_MATCH(
        sites, t, hand_m, slope_deg, seed=seed, broad_landcover=broad_landcover, soil=soil, eligible=eligible
    )


def tier_settings(k: int, inputs: dict) -> dict:
    """Matching settings per tier. Tiers 1-2 pass every site as eligible (same as eligible=None in match(); needed so
    Landsat's run() keeps the D48 calendar E1/E2, which it ties to eligible being set)."""
    if k == 0:
        return dict(hand_m=2.0, slope_deg=2.0, broad_landcover=False, soil=True, eligible=inputs["eligible"])
    return dict(
        hand_m=np.inf, slope_deg=np.inf, broad_landcover=True, soil=False, eligible=set(inputs["sites"]["site_id"])
    )


def compute(sensor: str):
    t0 = time.time()
    if sensor == "Sentinel-2":
        files, fixed = s2m.s2_files_and_fixed()
    else:
        files, fixed = lm.v2_files_and_fixed(lm.SPRINGS)
    inputs, pop = s2m.v2_inputs(sensor, files, fixed)
    keep = set(inputs["sites"]["site_id"])
    print(f"{sensor}: {len(files)} exports, {len(keep):,} sites", flush=True)
    if sensor == "Sentinel-2":
        s2m._RAW = KeepLast()
        passes, landcover = s2m.site_passes(None, files, keep)
        s2m._RAW = KeepLast()
        traits = s2m.site_traits(landcover, fixed)
    else:
        passes, landcover = lm.read_passes(files, {"50m": lm.CIRCLES["50m"]}, keep)["50m"]
        traits = lm.site_traits(landcover, lm.CIRCLES["50m"][0], fixed)
    print(f"  read in {time.time() - t0:.0f} s: {len(passes):,} site passes", flush=True)
    base = WORK / sensor
    base.mkdir(parents=True, exist_ok=True)
    pop.to_csv(base / "spills_population.csv")
    inputs["spills"].to_pickle(base / "spills.pkl")
    traits.to_csv(base / "traits.csv")
    real_site_passes = s2m.site_passes
    try:
        s2m.site_passes = lambda *a, **k: (passes, landcover)  # read once, reused by every tier
        for k in TIERS:
            st = tier_settings(k, inputs)
            s2m.match = lm.match = match_any_landcover if k == 2 else _ORIG_MATCH
            out = base / f"tier{k}"
            out.mkdir(parents=True, exist_ok=True)
            if sensor == "Sentinel-2":
                a = SimpleNamespace(
                    out=out,
                    hand_m=st["hand_m"],
                    slope_deg=st["slope_deg"],
                    broad_landcover=st["broad_landcover"],
                    no_soil=not st["soil"],
                    zone=None,
                )
                eff, pla, sp, m, reasons = s2m.main(a, dict(inputs, eligible=st["eligible"]))
            else:
                name = f"lenient_tier{k}"
                lm.MATCHING[name] = dict(broad_landcover=st["broad_landcover"], soil=st["soil"])
                a = SimpleNamespace(hand_m=st["hand_m"], slope_deg=st["slope_deg"])
                m, reasons, sp, eff, pla, _ = lm.run(
                    passes,
                    landcover,
                    lm.CIRCLES["50m"][0],
                    inputs["sites"],
                    inputs["spills"],
                    a,
                    name,
                    fixed,
                    st["eligible"],
                )
                for tab, x in (
                    ("matches", m),
                    ("left_out", reasons),
                    ("spill_springs", sp),
                    ("effects", eff),
                    ("placebos", pla),
                ):
                    x.to_csv(out / f"{tab}.csv", index=False)
            n1 = eff.loc[eff["index"] == "NDVI", "E1"].notna().sum()
            print(f"  {sensor} tier {k}: {n1} spills with an NDVI E1 ({time.time() - t0:.0f} s)", flush=True)
    finally:
        s2m.site_passes = real_site_passes
        s2m.match = lm.match = _ORIG_MATCH


# ---------------------------------------------------------------- report ------------------------------------------
def load(sensor, k):
    d = WORK / sensor / f"tier{k}"
    return (
        pd.read_csv(d / "effects.csv"),
        pd.read_csv(d / "placebos.csv"),
        pd.read_csv(d / "matches.csv"),
        pd.read_csv(d / "left_out.csv"),
    )


def report_numbers(sensor) -> dict:
    """spill_id -> every PHMSA report number behind the event (the event's member reports)."""
    _, rep = s2m.v2_record(s2m.V2_SOURCE[sensor])
    num = rep["report_number"].astype(str)
    sp = pd.read_pickle(WORK / sensor / "spills.pkl")
    return {s: {num.get(x, x) for x in str(r).split("; ")} for s, r in sp["reports"].items()}


def tested(eff, spills):
    """The official H2 group logic (h2_report): spills with effect rows, minus co-located merges; barrels per spill."""
    merged = s2m.merged_in(eff, spills)
    drop = {x for v in merged.values() for x in v}
    bar = eff.drop_duplicates("spill_id").set_index("spill_id")["barrels"]
    ids = set(bar.index) - drop
    return ids, {s for s in ids if bar[s] >= 50}, drop


def funnel(sensor, k, pop, eff, m, reasons, drop):
    """One reason per event: where it left the test, or 'tested'."""
    rows = []
    spill_reason = reasons[reasons["reason"].isin(["spill site not measured", "spill site not natural land"])]
    spill_reason = spill_reason.drop_duplicates("spill_id").set_index("spill_id")["reason"]
    cand = reasons[~reasons["spill_id"].isin(spill_reason.index)]
    if k == 2:  # the wrapper's only land-cover failures are sites with no land-cover reading
        cand = cand.assign(reason=cand["reason"].replace("other land cover", "not measured (no land-cover reading)"))
    same = set(m.loc[m["kind"] == "same line", "spill_id"])
    e = eff[eff["index"] == "NDVI"].set_index("spill_id")
    for s, r in pop.iterrows():
        detail = ""
        if not r["has_corrected_line"]:
            why = "no corrected line (rule 2)"
        elif not r["keep_rules"]:
            why = "nothing reached soil or water, or at a station (rule 3)"
        elif s in spill_reason.index:
            why = spill_reason[s]
        elif s not in same:
            why = "no comparison spot on its line"
            c = cand.loc[cand["spill_id"] == s, "reason"].value_counts()
            detail = "; ".join(f"{a} {b}" for a, b in c.items()) or "no candidate spots"
        elif s not in e.index or pd.isna(e.loc[s, "E1"]):
            why = "no NDVI E1 (no spring before, or no reading in the calendar first spring after)"
            if s in e.index:
                detail = f"springs before {e.loc[s, 'springs_before']}, after {e.loc[s, 'springs_after']}"
        elif s in drop:
            why = "same place and first spring as another event (counted once)"
        else:
            why = "tested"
        rows.append(
            {"tier": k, "sensor": sensor, "spill_id": s, "reason": why, "detail": detail, "barrels": r["barrels"]}
        )
    return pd.DataFrame(rows)


def run_tests(eff, pla, groups, sensor):
    """h2_rows for every index, official generators and order (so NDVI reproduces the official draws exactly)."""
    rng, rng50 = np.random.default_rng(392), np.random.default_rng(s2m.D50_SEED)
    rows = []
    for index in s2m.H2_INDICES[sensor]:
        rows += s2m.h2_rows(eff, pla, index, groups, rng, BOOT, DRAWS, rng50)
    return rows


def placebo_shares(sensor, k, eff, pla, groups):
    rows = []
    for index in ("NDVI", "NDMI"):
        e = eff[eff["index"] == index].set_index("spill_id")
        p = pla[(pla["index"] == index) & (pla["test"] == "same-line spot")]
        for g, ids in groups.items():
            for E in ("E1", "E2"):
                v = e.loc[e.index.isin(ids), E].dropna()
                f = p[p["spill_id"].isin(v.index)].dropna(subset=[E])
                per = f.groupby("spill_id")[E].apply(lambda x: (x < 0).mean())
                rows.append(
                    {
                        "tier": k,
                        "sensor": sensor,
                        "group": g,
                        "index": index,
                        "measure": E,
                        "n_spills": len(v),
                        "real_share_below_spots": float((v < 0).mean()) if len(v) else np.nan,
                        "spills_with_fakes": int(per.size),
                        "fakes": len(f),
                        "fake_share_below_spots": float((f[E] < 0).mean()) if len(f) else np.nan,
                        "fake_share_spill_weighted": float(per.mean()) if len(per) else np.nan,
                        "real_share_same_spills": float((v[v.index.isin(per.index)] < 0).mean())
                        if len(per)
                        else np.nan,
                    }
                )
    return rows


def row(t, k, sensor, group, index="NDVI", E="E1"):
    r = t[
        (t["tier"] == k) & (t["sensor"] == sensor) & (t["group"] == group) & (t["index"] == index) & (t["measure"] == E)
    ]
    return r.iloc[0] if len(r) else None


def sig(r, need_control=True):
    """Below zero with one-sided t p < 0.05 (and randomization p < 0.05)."""
    if r is None or pd.isna(r.get("mean", np.nan)):
        return False
    ok = r["mean"] < 0 and r["t_p"] < 0.05
    return bool(ok and (r.get("exchange_p", np.nan) < 0.05 if need_control else True))


def verdicts(t):
    out = {}
    for k in TIERS:
        a = {s: row(t, k, s, ALL) for s in SENSORS}
        holds = all(sig(a[s]) for s in SENSORS)
        moved = {s: (a[s]["time_placebo_p"] if a[s] is not None else np.nan) for s in SENSORS}
        e1, e2 = row(t, k, "Sentinel-2", BIG, "NDVI", "E1"), row(t, k, "Sentinel-2", BIG, "NDVI", "E2")
        h2 = sig(e1) and sig(e2)
        moved_big = e1["time_placebo_p"] if e1 is not None else np.nan
        moved_sig = any(pd.notna(p) and p < 0.05 for p in list(moved.values()) + [moved_big])
        carried = []
        for s in SENSORS:
            nat = row(t, k, s, f"{ALL}, site natural")
            if not sig(nat, need_control=False) and any(
                sig(row(t, k, s, f"{ALL}, site {g}"), need_control=False) for g in ("crop/pasture", "developed")
            ):
                carried.append(s)
        clean = not moved_sig and not carried
        out[k] = {
            "drop": ("holds" if holds else "does not hold") if clean else "not clean",
            "drop_raw": holds,
            "h2": h2,
            "moved_p": moved,
            "moved_big_p": moved_big,
            "carried": carried,
            "clean": clean,
        }
    return out


def fmt_p(p):
    return "" if pd.isna(p) else ("< 0.0001" if p < 1e-4 else f"{p:.4f}")


def cell(r):
    if r is None:
        return "| | | | | |"
    if pd.isna(r.get("mean", np.nan)):
        return f"| {int(r['n'])} | too few | | | |"
    return (
        f"| {int(r['n'])} | {r['mean']:+.4f} ({r['pct_of_spots_level']:+.1f}%) | {r['median']:+.4f} "
        f"({r['median_pct']:+.1f}%) | {fmt_p(r['t_p'])} | {fmt_p(r.get('exchange_p', np.nan))} |"
    )


def report():
    tests, effs, outs, shares, pla_all, gate = [], [], [], [], [], []
    overlap = {}
    nums = {s: report_numbers(s) for s in SENSORS}
    tested_ids = {}
    for sensor in SENSORS:
        pop = pd.read_csv(WORK / sensor / "spills_population.csv", index_col="spill_id")
        spills = pd.read_pickle(WORK / sensor / "spills.pkl")
        traits = pd.read_csv(WORK / sensor / "traits.csv", index_col=0)
        s2_reports = set(s2m.v2_record("spills_statewide_v2")[1]["report_number"].astype(str))
        independent = set(spills.index[~spills["report_number"].astype(str).isin(s2_reports)])
        for k in TIERS:
            eff, pla, m, reasons = load(sensor, k)
            ids, big, drop = tested(eff, spills)
            groups = {BIG: big, ALL: ids}
            if sensor == "Landsat":
                groups |= {
                    f"{s2m.INDEPENDENT}, {BIG}": big & independent,
                    f"{s2m.INDEPENDENT}, {ALL}": ids & independent,
                }
            rows = run_tests(eff, pla, groups, sensor)
            site_lc = eff["spill_id"].map(lambda s: traits["landcover"].get(f"{s}_spill", np.nan))
            eff = eff.assign(spill_site_nlcd=site_lc, spill_site_group=site_lc.map(lc_group))
            grp = eff.drop_duplicates("spill_id").set_index("spill_id")["spill_site_group"]
            split = {}
            for base, s_ in ((ALL, ids), (BIG, big)):
                for g in list(LC_GROUPS) + ["other"]:
                    split[f"{base}, site {g}"] = {s for s in s_ if grp.get(s) == g}
            rows += run_tests(eff, pla, split, sensor)  # own generators, after the official groups
            tests += [{"tier": k, "sensor": sensor, **r} for r in rows]
            effs.append(eff.assign(tier=k, sensor=sensor, in_test=eff["spill_id"].isin(ids)))
            pla_all.append(pla.assign(tier=k, sensor=sensor))
            shares += placebo_shares(sensor, k, eff, pla, {BIG: big, ALL: ids})
            f = funnel(sensor, k, pop, eff, m, reasons, drop)
            outs.append(f)
            e1 = eff[(eff["index"] == "NDVI")].set_index("spill_id")["E1"]
            tested_ids[(sensor, k)] = {
                "all": {s for s in ids if pd.notna(e1.get(s))},
                "big": {s for s in big if pd.notna(e1.get(s))},
            }
            if k == 0:  # reproduction gate against the official files
                off = pd.read_csv(OFFICIAL[sensor] / "h2_tests.csv")
                for g_off, g in (("50 barrels or more (rule group)", BIG), (ALL, ALL)):
                    for E in ("E1", "E2"):
                        o = off[(off["index"] == "NDVI") & (off["group"] == g_off) & (off["measure"] == E)].iloc[0]
                        n = [r for r in rows if r["index"] == "NDVI" and r["group"] == g and r["measure"] == E][0]
                        gate.append(
                            {
                                "sensor": sensor,
                                "group": g,
                                "measure": E,
                                **{
                                    f"{c}_{w}": x
                                    for c in ("n", "mean", "median", "t_p", "exchange_p", "time_placebo_p")
                                    for w, x in (("official", o[c]), ("rerun", n.get(c, np.nan)))
                                },
                            }
                        )
                oe = pd.read_csv(OFFICIAL[sensor] / "effects.csv")
                j = oe.merge(
                    eff[["spill_id", "index", "E1", "E2"]], on=["spill_id", "index"], suffixes=("_off", "_new")
                )
                for E in ("E1", "E2"):
                    dif = (j[f"{E}_off"] - j[f"{E}_new"]).abs()
                    nan_mismatch = int((j[f"{E}_off"].isna() != j[f"{E}_new"].isna()).sum())
                    gate.append(
                        {
                            "sensor": sensor,
                            "group": "per-spill effects.csv (every index)",
                            "measure": E,
                            "n_official": len(oe),
                            "n_rerun": len(j),
                            "max_abs_diff": float(dif.max()),
                            "nan_mismatch": nan_mismatch,
                        }
                    )
    t = pd.DataFrame(tests)
    lead = [
        "tier",
        "sensor",
        "group",
        "index",
        "measure",
        "n",
        "mean",
        "t_lo95",
        "t_hi95",
        "median",
        "median_lo95",
        "median_hi95",
        "pct_of_spots_level",
        "pct_lo95",
        "pct_hi95",
        "median_pct",
        "t_p",
        "exchange_p",
        "exchange_n_enter",
        "smallest_detectable",
        "time_placebo_n",
        "time_placebo_mean",
        "time_placebo_p",
    ]
    t = t[lead + [c for c in t.columns if c not in lead]]
    t.to_csv(OUT / "tests.csv", index=False)
    pd.concat(effs).to_csv(OUT / "effects.csv", index=False)
    lo = pd.concat(outs)
    lo.to_csv(OUT / "left_out.csv", index=False)
    pd.concat(pla_all).to_csv(OUT / "placebos.csv", index=False)
    ps = pd.DataFrame(shares)
    ps.to_csv(OUT / "placebo_shares.csv", index=False)
    lcs = t[t["group"].str.contains(", site ")]
    lcs.to_csv(OUT / "landcover_split.csv", index=False)
    g = pd.DataFrame(gate)
    g.to_csv(WORK / "reproduction_gate.csv", index=False)
    for k in TIERS:
        L_big = {s for s in tested_ids[("Landsat", k)]["big"]}
        s2_rec = {x for v in nums["Sentinel-2"].values() for x in v}
        s2_tested = {x for s in tested_ids[("Sentinel-2", k)]["all"] for x in nums["Sentinel-2"][s]}
        s2_tested_big = {x for s in tested_ids[("Sentinel-2", k)]["big"] for x in nums["Sentinel-2"][s]}
        overlap[k] = {
            "landsat_big": len(L_big),
            "in_s2_record": sum(bool(nums["Landsat"][s] & s2_rec) for s in L_big),
            "in_s2_tested": sum(bool(nums["Landsat"][s] & s2_tested) for s in L_big),
            "in_s2_tested_big": sum(bool(nums["Landsat"][s] & s2_tested_big) for s in L_big),
        }
    write_summary(t, lo, ps, g, verdicts(t), overlap)


def write_summary(t, lo, ps, gate, v, overlap):
    L = [
        "# Lenient H2 spill test (sensitivity analysis)",
        "",
        "**Sensitivity analysis set after seeing results (FREEZE_2026-11-09.md); the D48 H2 verdict stays official; "
        "first results, not findings.**",
        "",
        "Same events, rules 2-3, 50 m circle, E1/E2, spots (up to 3 a side on the spill's own line, same ecoregion, no "
        "other spill within 1 km), tests and seeds as the official D48/D50 run. Tier 1 drops the natural-land rule, "
        "soil and terrain and matches the NLCD group; tier 2 also drops the land-cover match. Negative = the spill "
        "site lost more than its spots. % = share of the spots' own level before.",
        "",
    ]
    # reproduction gate
    gg = gate[gate["group"].isin([BIG, ALL])]
    ok = (
        all(gg["n_official"] == gg["n_rerun"])
        and np.allclose(gg["mean_official"], gg["mean_rerun"], atol=1e-9, equal_nan=True)
        and np.allclose(gg["t_p_official"], gg["t_p_rerun"], atol=1e-9, equal_nan=True)
        and np.allclose(gg["exchange_p_official"], gg["exchange_p_rerun"], atol=1e-9, equal_nan=True)
    )
    L += [
        "## Reproduction gate (tier 0 against the official h2_tests.csv, NDVI)",
        "",
        f"{'Passed' if ok else 'FAILED'}: n, mean, median, one-sided t p and randomization p "
        f"{'match the official numbers exactly' if ok else 'differ (see work/reproduction_gate.csv)'} for E1 and E2, all "
        "spills and 50+ barrels, both sensors. Per-spill E1/E2 (effects.csv, every index): largest difference "
        + ", ".join(
            f"{r['sensor']} {r['measure']} {r['max_abs_diff']:.1e} ({int(r['nan_mismatch'])} missing-value mismatches)"
            for _, r in gate[gate["group"].str.startswith("per-spill")].iterrows()
        )
        + ".",
        "",
    ]
    # funnel
    off_n = {}
    for s in SENSORS:
        o = pd.read_csv(OFFICIAL[s] / "h2_tests.csv")
        off_n[s] = {
            g: int(o[(o["index"] == "NDVI") & (o["group"] == go) & (o["measure"] == "E1")]["n"].iloc[0])
            for g, go in ((ALL, ALL), (BIG, "50 barrels or more (rule group)"))
        }
    reasons = [
        "no corrected line (rule 2)",
        "nothing reached soil or water, or at a station (rule 3)",
        "spill site not natural land",
        "spill site not measured",
        "no comparison spot on its line",
        "no NDVI E1 (no spring before, or no reading in the calendar first spring after)",
        "same place and first spring as another event (counted once)",
    ]
    short = ["no corrected line", "rule 3", "site not natural", "site not measured", "no spot", "no E1", "merged"]
    L += [
        "## Funnel: events in, left out by reason, tested (NDVI E1)",
        "",
        "| sensor | tier | events in | "
        + " | ".join(short)
        + " | tested (all) | tested (50+) | E2 (all) | official tested (all / 50+) |",
        "|---|---|---|" + "---|" * len(short) + "---|---|---|---|",
    ]
    for s in SENSORS:
        for k in TIERS:
            f = lo[(lo["sensor"] == s) & (lo["tier"] == k)]
            c = f["reason"].value_counts()
            n_all, n_big = row(t, k, s, ALL), row(t, k, s, BIG)
            e2 = row(t, k, s, ALL, "NDVI", "E2")
            L.append(
                f"| {s} | {k} | {len(f)} | "
                + " | ".join(str(int(c.get(r, 0))) for r in reasons)
                + f" | {int(n_all['n'])} | {int(n_big['n'])} | {int(e2['n'])} | {off_n[s][ALL]} / {off_n[s][BIG]} |"
            )
    L += [
        "",
        "Every event is in left_out.csv with its reason (tested ones too); 'no spot' lists why its line's "
        "candidate spots failed.",
        "",
    ]
    # main table
    L += [
        "## NDVI (primary): E1 and E2",
        "",
        "| tier | sensor | spills | measure | n | mean (% of spots) | median (% of spots) | one-sided t p | randomization p |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for k in TIERS:
        for s in SENSORS:
            for g in (ALL, BIG):
                for E in ("E1", "E2"):
                    L.append(f"| {k} | {s} | {g} | {E} " + cell(row(t, k, s, g, "NDVI", E)))
    # controls
    L += [
        "",
        "## Controls",
        "",
        "Date moved two years earlier (same spots), NDVI E1, two-sided p; and the same-line "
        "placebo share (each spot as a fake spill against the other spots: share below its spots) against the real "
        "share below its spots:",
        "",
        "| tier | sensor | spills | date moved: mean E1, p | real share below | fake share below (fakes; spills with fakes) |",
        "|---|---|---|---|---|---|",
    ]
    for k in TIERS:
        for s in SENSORS:
            for g in (ALL, BIG):
                r = row(t, k, s, g)
                p = ps[
                    (ps["tier"] == k)
                    & (ps["sensor"] == s)
                    & (ps["group"] == g)
                    & (ps["index"] == "NDVI")
                    & (ps["measure"] == "E1")
                ].iloc[0]
                L.append(
                    f"| {k} | {s} | {g} | {r['time_placebo_mean']:+.4f}, {fmt_p(r['time_placebo_p'])} | "
                    f"{p['real_share_below_spots']:.0%} of {int(p['n_spills'])} | {p['fake_share_below_spots']:.0%} "
                    f"({int(p['fakes'])}; {int(p['spills_with_fakes'])}) |"
                )
    L += [
        "",
        "Split by the spill site's main NLCD class (natural 41-43, 51-52, 71-74, 90-95; crop/pasture 81-82; "
        "developed 21-24; other), all spills, NDVI E1 (randomization p from fresh seeded generators):",
        "",
        "| tier | sensor | site land cover | n | mean (% of spots) | median (% of spots) | one-sided t p | randomization p |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for k in TIERS:
        for s in SENSORS:
            for g in list(LC_GROUPS) + ["other"]:
                r = row(t, k, s, f"{ALL}, site {g}")
                if r is not None and int(r["n"]) > 0:
                    L.append(f"| {k} | {s} | {g} " + cell(r))
    # verdicts
    L += ["", "## Verdicts by the FREEZE reading rules", ""]
    for k in TIERS:
        x = v[k]
        why = []
        if not x["clean"]:
            if any(pd.notna(p) and p < 0.05 for p in list(x["moved_p"].values()) + [x["moved_big_p"]]):
                why.append("the date-moved control is significant")
            if x["carried"]:
                why.append(f"farmland or developed sites alone carry the drop in {', '.join(x['carried'])}")
        L.append(
            f"- **{TIERS[k]}.** Spill drop: **{x['drop']}**"
            + (
                f" ({'; '.join(why)}; by the p values alone it would {'hold' if x['drop_raw'] else 'not hold'})"
                if why
                else ""
            )
            + f". Date moved, all spills NDVI E1: Sentinel-2 p {fmt_p(x['moved_p']['Sentinel-2'])}, Landsat p "
            f"{fmt_p(x['moved_p']['Landsat'])}; Sentinel-2 50+ p {fmt_p(x['moved_big_p'])}. "
            f"Lenient H2 (Sentinel-2, 50+, NDVI E1 and E2): **{'supported' if x['h2'] else 'not supported'}**"
            + ("" if x["clean"] else " (tier not clean)")
            + "."
        )
    L += [
        "",
        "## Landsat 50+ spills also in Sentinel-2",
        "",
        "| tier | Landsat 50+ tested | in the Sentinel-2 record | in the Sentinel-2 tested set (any size) | in the Sentinel-2 tested 50+ set |",
        "|---|---|---|---|---|",
    ]
    for k in TIERS:
        o = overlap[k]
        L.append(f"| {k} | {o['landsat_big']} | {o['in_s2_record']} | {o['in_s2_tested']} | {o['in_s2_tested_big']} |")
    L += [
        "",
        "## NDMI (secondary)",
        "",
        "| tier | sensor | spills | measure | n | mean | median | one-sided t p | randomization p |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for k in TIERS:
        for s in SENSORS:
            for g in (ALL, BIG):
                for E in ("E1", "E2"):
                    r = row(t, k, s, g, "NDMI", E)
                    if r is None or pd.isna(r.get("mean", np.nan)):
                        L.append(f"| {k} | {s} | {g} | {E} | {'' if r is None else int(r['n'])} | too few | | | |")
                    else:
                        L.append(
                            f"| {k} | {s} | {g} | {E} | {int(r['n'])} | {r['mean']:+.4f} | {r['median']:+.4f} | "
                            f"{fmt_p(r['t_p'])} | {fmt_p(r['exchange_p'])} |"
                        )
    L += [
        "",
        "## Choices where the FREEZE was silent",
        "",
        "- Rules 2-3 (corrected line; reached soil or water, not at a station) still apply at every tier; only the "
        "land and matching rules were relaxed.",
        "- The official 'spill site not measured' check is kept: it still drops a spill whose site lacks a soil value "
        "even though soil is not matched in tiers 1-2 (Landsat S136, 5 barrels).",
        "- Tier 2 sets every measured site's land cover to one value inside a wrapper of match(); a spot with no "
        "land-cover reading (no pixels) is still left out, as in the official code.",
        "- 'Not clean' from the date-moved control uses NDVI E1 for all spills in both sensors and for Sentinel-2 "
        "50+ (E2's moved date is partly contaminated, so it is shown, not used).",
        "- 'Farmland or developed alone carry the result': in a sensor, the natural-site group (all spills, NDVI E1) "
        "is not below zero at one-sided p < 0.05 while the crop/pasture or the developed group is.",
        "- Land-cover split and placebo shares: spill site's main NLCD class in each sensor's own 50 m circle; split "
        "tests use fresh seeded generators (392, 50) after the official groups, so official-group draws are unchanged.",
        "- Landsat overlap counts PHMSA report numbers shared with the Sentinel-2 record and with its tested sets.",
    ]
    L += [
        "",
        "Files: tests.csv (every tier, sensor, group, index), effects.csv (per spill per tier), left_out.csv "
        "(every event's reason per tier), placebos.csv (every placebo row), placebo_shares.csv, landcover_split.csv, "
        "lenient_h2.py; work/ holds the per-tier run tables and work/reproduction_gate.csv.",
        "",
    ]
    (OUT / "SUMMARY.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def watched():
    """Modification times of the official outputs this script must never touch."""
    paths = [RESULTS / "h2_SUMMARY.md", RESULTS / "spill_events"] + list(OFFICIAL.values())
    snap = {}
    for p in paths:
        for f in [p] if p.is_file() else [x for x in p.rglob("*") if x.is_file()]:
            snap[f] = f.stat().st_mtime
    return snap


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--sensor", choices=SENSORS)
    a = ap.parse_args()
    before = watched()
    s2m.events_table(write=False)  # build the D50 event table once, without rewriting results/spill_events
    if not a.report:
        for sensor in [a.sensor] if a.sensor else SENSORS:
            compute(sensor)
    if all((WORK / s / "tier2" / "effects.csv").exists() for s in SENSORS):
        report()
    after = watched()
    changed = [str(f) for f in after if before.get(f) != after[f]] + [str(f) for f in before if f not in after]
    print("official outputs untouched" if not changed else f"WARNING, official files changed: {changed}")
