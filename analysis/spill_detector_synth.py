"""Plan D38: the synthetic-control detector. Each spill against a blend of sites that tracked it before.

Gap 6's synthetic control (spill_synth.py, Abadie et al. 2010) found a clear average effect but never scored single
spills; D33's detectors compare a spill with spots on its mapped line, so a spill whose line is missing from the map, or
mapped with the wrong product, has no fair comparison. Here each unit (a real spill's 50 m circle, or a fake spill: a
spot treated as a spill on the same date) gets its own counterfactual:
  1. donor pool: every measured site in the spill's zones file (same-line spots and the regional pool on other lines in
     its ecoregion), none within 1 km of another spill, never the unit itself or the real spill;
  2. spring NDVI levels (median of each spring's clear passes), each site taken as departures from its own mean over the
     springs before the spill (a demeaned synthetic control, so a donor can track the ups and downs of a site that is
     greener or browner overall);
  3. the 10 donors that track the unit most closely before the spill (lowest error), blended with non-negative weights
     summing to 1; at least 4 springs before, and the unit and donors measured in the first spring after;
  4. score = (unit minus its blend, first spring after) / the blend's error before the spill, that error floored at the
     median error of its ecoregion's units (20 or more; else statewide), so a lucky fit cannot inflate a score.
Comparison 1: the same real and fake spills as D33's baseline A (strict same-line spots as fakes), A beside it.
Comparison 2: every spill with 4 springs before, line or no line, with up to 8 random pool sites per spill as fakes;
and by size (under 50 barrels, 50 or more). D37 rule 3 applies (spills that can show, on the pipe); rule 2 does not.
D37 rule 5 (since Oct 11) applies to units and donors alike: no site whose 50 m circle is mostly crops or hay, 10% or
more open water, or more than 10% paved (--no-land-rule turns it off).
Records: Landsat springs 2008-2026 (main) and Sentinel-2 springs 2018-2026 (check). Measures as D33, 2,000 bootstrap
draws over spills. Each spill's fake spills are its own seeded random order of its whole pool (before rule 5), taking
the first 8 that pass the rules, so a run with and without rule 5 differ only by the rule; the bootstrap has its own
generator. Every run also writes the same detector without rule 5 (without rule 5/) and a like-for-like comparison on
the spills both score (paired bootstrap), and each ecoregion's floor and how often it binds (independent method review, Oct 11).
Writes outputs/results/spill_detector_synth/: SUMMARY.md, detectors.csv, scores.csv, floors.csv, rule5_paired.csv,
false_alarms.csv (the share of fake spills flagged at -2, by spring scored and by ecoregion).
Plan D50 (Oct 21, 2026): the summary leads with the ROC area; the "caught at 10% fakes" rates stay, labeled as
inflated (spill_detector.D50_LEAD). --summary-only rewrites both SUMMARY.md files from the saved tables.
Usage: python spill_detector_synth.py [--boot 2000] [--summary-only]
"""

import argparse
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import pyogrio

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import data_rules  # noqa: E402
from common.config import AGENT, R, S, SPILL_R  # noqa: E402
from spill_detector import D50_LEAD, INFLATED, auc, evaluate, saved_date  # noqa: E402
from spill_synth import weights  # noqa: E402
from spills import spring_status  # noqa: E402

OUT = R / "spill_detector_synth"
DONORS, MIN_BEFORE, FAKES = 10, 4, 8


def levels(passes: pd.DataFrame, index: str = "NDVI") -> pd.DataFrame:
    """Springs x sites: the median of each spring's clear passes."""
    return passes.groupby(["year", "site_id"])[index].median().unstack("site_id").sort_index()


def fit(lv: pd.DataFrame, unit: str, pool: list, date: pd.Timestamp):
    """One unit against its synthetic control: (gap in the first spring after, error before, springs before)."""
    if unit not in lv:
        return None
    status = pd.Series([spring_status(int(y), date) for y in lv.index], index=lv.index)
    pre = [y for y in lv.index[status == "before"] if pd.notna(lv.at[y, unit])]
    after = [y for y in lv.index[status == "after"]]
    if len(pre) < MIN_BEFORE or not after or pd.isna(lv.at[after[0], unit]):
        return None
    first = after[0]
    pool = [p for p in pool if p in lv and p != unit]
    d = lv.loc[pre + [first], pool]
    pool = list(d.columns[d.notna().all()])
    if len(pool) < 3:
        return None
    y = lv.loc[pre, unit].to_numpy(float)
    X = lv.loc[pre, pool].to_numpy(float)
    y0, X0 = y - y.mean(), X - X.mean(axis=0)
    err = np.sqrt(((X0 - y0[:, None]) ** 2).mean(axis=0))
    keep = np.argsort(err)[:DONORS]
    w = weights(y0, X0[:, keep])
    pre_err = float(np.sqrt(((y0 - X0[:, keep] @ w) ** 2).mean()))
    post = (lv.at[first, unit] - y.mean()) - (
        lv.loc[first, [pool[k] for k in keep]].to_numpy(float) - X[:, keep].mean(axis=0)
    ) @ w
    return float(post), pre_err, len(pre)


def score(rows: pd.DataFrame) -> pd.DataFrame:
    """Gap over the error before, the error floored at the median of the unit's ecoregion (statewide if under 20)."""
    floor = data_rules.spread_by_ecoregion(rows, rows["ecoregion"], lambda g: float(g["pre_err"].median()))
    return rows.assign(floor=floor, S=rows["gap"] / np.maximum(rows["pre_err"], floor))


def run(record, lv, sites, spills, dates, a_scores, rng, boot, land=None):
    eco = spills.set_index("spill_id")["ecoregion"]
    bbl = spills.set_index("spill_id")["barrels"]
    usable = sites[~sites["other_spill_within_1km"].astype(bool) & (sites["site"] != "spill")]
    whole = usable.groupby("spill_id")["site_id"].apply(sorted).to_dict()  # each spill's pool before rule 5
    keep = set(data_rules.spill_rules(spills).query("can_show and on_pipe")["spill_id"])  # D37 rule 3
    if land is not None:  # D37 rule 5
        usable = usable[usable["site_id"].isin(land)]
        keep = {s for s in keep if f"{s}_spill" in land}
        if a_scores is not None:
            a_scores = a_scores[a_scores["site_id"].isin(land)]
    pools = usable.groupby("spill_id")["site_id"].apply(list).to_dict()
    out, rows = [], []
    for name, units in [("same units as baseline A", a_scores), ("every spill with 4 springs before", None)]:
        res = []
        for sid in sorted(keep & set(pools) & set(dates.index)):
            if units is not None:
                mine = units[units["spill_id"] == sid]
                cases = [(r.site_id, r.kind) for r in mine.itertuples()]
            else:
                ok = set(pools[sid])  # the spill's own seeded order of its whole pool, first 8 that pass
                order = np.random.default_rng([392, zlib.crc32(sid.encode())]).permutation(whole[sid])
                fakes = [f for f in order if f in ok][:FAKES]
                cases = [(f"{sid}_spill", "spill")] + [(f, "fake") for f in fakes]
            for unit, kind in cases:
                r = fit(lv, unit, [p for p in pools[sid] if p != unit], dates[sid])
                if r is not None:
                    res.append(
                        {
                            "spill_id": sid,
                            "site_id": unit,
                            "kind": kind,
                            "gap": r[0],
                            "pre_err": r[1],
                            "springs_before": r[2],
                            "ecoregion": eco.get(sid),
                            "barrels": bbl.get(sid),
                        }
                    )
        s = score(pd.DataFrame(res))
        s = s[s.groupby("spill_id")["kind"].transform(lambda k: (k == "spill").any() and (k == "fake").any())]
        out.append(s.assign(record=record, comparison=name))
        sets = [("synthetic control", s, "S")]
        if units is not None:
            both = s.merge(units[["spill_id", "site_id", "kind", "A"]], on=["spill_id", "site_id", "kind"]).dropna(
                subset=["A"]
            )
            sets = [("synthetic control", both, "S"), ("baseline A (D33)", both, "A")]
        else:
            sets += [
                ("synthetic control, under 50 barrels", s[s["barrels"] < 50], "S"),
                ("synthetic control, 50 barrels or more", s[s["barrels"] >= 50], "S"),
            ]
        for det, d, col in sets:
            if d["kind"].eq("spill").sum() >= 5:
                rows.append(
                    {
                        "record": record,
                        "comparison": name,
                        "detector": det,
                        "median_springs_before": float(d.loc[d["kind"] == "spill", "springs_before"].median()),
                        **evaluate(d, col, rng, boot),
                    }
                )
    return pd.concat(out, ignore_index=True), rows


def paired(new: pd.DataFrame, old: pd.DataFrame, rng, boot: int) -> dict:
    """ROC area with and without rule 5 on the spills both runs score, and the paired difference (bootstrap over
    spills, each spill with its own fakes in each run)."""
    common = sorted(set(new.loc[new["kind"] == "spill", "spill_id"]) & set(old.loc[old["kind"] == "spill", "spill_id"]))
    gn = {k: v for k, v in new[new["spill_id"].isin(common)].groupby("spill_id")}
    go = {k: v for k, v in old[old["spill_id"].isin(common)].groupby("spill_id")}

    def roc(g, ids):
        d = pd.concat([g[i] for i in ids])
        return auc(d.loc[d["kind"] == "spill", "S"].to_numpy(), d.loc[d["kind"] == "fake", "S"].to_numpy())

    ids = np.array(common)
    a, b = roc(gn, ids), roc(go, ids)
    diff = [roc(gn, k) - roc(go, k) for k in (rng.choice(ids, len(ids)) for _ in range(boot))]
    lo, hi = np.percentile(diff, [2.5, 97.5])
    dropped = old[~old["spill_id"].isin(common)]
    n_drop = int((dropped["kind"] == "spill").sum())
    return {
        "spills_both": len(common),
        "roc_with_rule5": a,
        "roc_without_rule5": b,
        "difference": a - b,
        "difference_lo": lo,
        "difference_hi": hi,
        "spills_only_without": n_drop,
        "roc_spills_only_without": auc(
            dropped.loc[dropped["kind"] == "spill", "S"].to_numpy(),
            dropped.loc[dropped["kind"] == "fake", "S"].to_numpy(),
        )
        if n_drop
        else np.nan,
    }


def floors(s: pd.DataFrame) -> pd.DataFrame:
    """Each ecoregion's floor and how often it binds (the unit's own error before is below it)."""
    return (
        s.assign(binds=s["pre_err"] < s["floor"])
        .groupby(["record", "ecoregion"])
        .agg(units=("S", "size"), floor=("floor", "first"), share_where_floor_binds=("binds", "mean"))
        .reset_index()
    )


def main(a):
    runs = {rule5: one(a, rule5, out_dir) for rule5, out_dir in ((True, OUT), (False, OUT / "without rule 5"))}
    rng = np.random.default_rng(393)
    every = "every spill with 4 springs before"
    pr = pd.DataFrame(
        [
            {
                "record": rec,
                **paired(
                    *[s[(s["record"] == rec) & (s["comparison"] == every)] for s in (runs[True], runs[False])],
                    rng,
                    a.boot,
                ),
            }
            for rec in ("Landsat", "Sentinel-2")
        ]
    )
    pr.to_csv(OUT / "rule5_paired.csv", index=False)
    fl = floors(runs[True][runs[True]["comparison"] == every])
    fl.to_csv(OUT / "floors.csv", index=False)
    # the -2 flag's false-alarm rate is not one number: by the spring scored and by ecoregion (fake spills only)
    dates = pd.concat(
        [
            pd.to_datetime(
                pyogrio.read_dataframe(S / "spills_2010.gpkg", layer="spills_matched", read_geometry=False).set_index(
                    "spill_id"
                )["date"]
            ).rename("Landsat"),
            pd.to_datetime(pd.read_parquet(AGENT / "spills.parquet").set_index("spill_id")["date"]).rename(
                "Sentinel-2"
            ),
        ],
        axis=1,
    )
    fk = runs[True][(runs[True]["comparison"] == every) & (runs[True]["kind"] == "fake")].copy()
    fk["date"] = [dates.at[s, r] if s in dates.index else pd.NaT for s, r in zip(fk["spill_id"], fk["record"])]
    fk["scored_spring"] = [d.year if pd.Timestamp(f"{d.year}-03-01") > d else d.year + 1 for d in fk["date"]]
    fk["flagged"] = fk["S"] <= -2
    fa = pd.concat(
        [
            fk.groupby(["record", k])["flagged"]
            .agg(["size", "mean"])
            .reset_index()
            .rename(columns={k: "group", "size": "fake_spills", "mean": "share_flagged_at_minus2"})
            .assign(by=k)
            for k in ("scored_spring", "ecoregion")
        ],
        ignore_index=True,
    )
    fa.to_csv(OUT / "false_alarms.csv", index=False)
    tail_summary(pr, fl, fa)


def tail_summary(pr: pd.DataFrame, fl: pd.DataFrame, fa: pd.DataFrame):
    """The like-for-like, floor and false-alarm sections, appended to OUT/SUMMARY.md."""
    L = [
        "## What rule 5 changed, like for like",
        "",
        "Same detector and the same seeded fake spills, with and without rule 5. On the spills both runs score:",
        "",
        "| Record | Spills both score | ROC with rule 5 | ROC without | Difference [95%] | "
        "Spills only without rule 5 (their ROC) |",
        "|---|---|---|---|---|---|",
    ]
    for _, x in pr.iterrows():
        L.append(
            f"| {x['record']} | {x['spills_both']} | {x['roc_with_rule5']:.2f} | {x['roc_without_rule5']:.2f} | "
            f"{x['difference']:+.2f} [{x['difference_lo']:+.2f}, {x['difference_hi']:+.2f}] | "
            f"{x['spills_only_without']} ({x['roc_spills_only_without']:.2f}) |"
        )
    L += [
        "",
        "## Ecoregion floors (every spill, with rule 5)",
        "",
        "The score's denominator is the larger of the unit's own error before the spill and its ecoregion's median "
        "error (the floor). Where the floor binds often, it sets the scores in that ecoregion.",
        "",
        "| Record | Ecoregion | Units | Floor (NDVI) | Floor binds |",
        "|---|---|---|---|---|",
    ]
    for _, x in fl.iterrows():
        L.append(
            f"| {x['record']} | {x['ecoregion']} | {x['units']} | {x['floor']:.4f} | {x['share_where_floor_binds']:.0%} |"
        )
    L += [
        "",
        "## False alarms at -2, by spring scored and by ecoregion (fake spills, with rule 5)",
        "",
        "A flag means more in a spring or region where fake spills are rarely flagged. Groups under 20 fake spills "
        "are noisy. These rates come from fake spills, which vary less than real spills (plan D50), so they are "
        "lower bounds.",
        "",
        "| Record | By | Group | Fake spills | Flagged at -2 |",
        "|---|---|---|---|---|",
    ]
    for _, x in fa.iterrows():
        g = int(x["group"]) if x["by"] == "scored_spring" else x["group"]
        L.append(
            f"| {x['record']} | {x['by'].replace('_', ' ')} | {g} | {x['fake_spills']} | "
            f"{x['share_flagged_at_minus2']:.0%} |"
        )
    with open(OUT / "SUMMARY.md", "a", encoding="utf-8") as f:
        f.write("\n" + "\n".join(L) + "\n")
    print("\n".join(L))


def one(a, rule5: bool, out_dir: Path) -> pd.DataFrame:
    """One full run, with or without rule 5, into out_dir; returns its scores."""
    rng = np.random.default_rng(392)  # the bootstrap's own generator
    out_dir.mkdir(parents=True, exist_ok=True)
    a.no_land_rule = not rule5
    land = (lambda src: None) if a.no_land_rule else data_rules.land_ok_sites
    a_all = pd.read_csv(R / "spill_detector" / "scores.csv")
    all_scores, rows = [], []
    # Landsat, 2010 on
    spills = pyogrio.read_dataframe(S / "spills_2010.gpkg", layer="spills_matched", read_geometry=False)
    sites = pyogrio.read_dataframe(S / "spills_2010.gpkg", layer="sites", read_geometry=False)
    dates = pd.to_datetime(spills.set_index("spill_id")["date"])
    lv = levels(pd.read_parquet(SPILL_R / "spills_landsat_2010" / "site_passes_50m_hidden_until_photo_check.parquet"))
    s, r = run(
        "Landsat", lv, sites, spills, dates, a_all[a_all["record"] == "Landsat"], rng, a.boot, land("spills_2010")
    )
    all_scores.append(s)
    rows += r
    # Sentinel-2, mid-2018 on
    spills = pyogrio.read_dataframe(S / "spills_statewide.gpkg", layer="spills_matched", read_geometry=False)
    sites = pyogrio.read_dataframe(S / "spills_statewide.gpkg", layer="sites", read_geometry=False)
    dates = pd.to_datetime(pd.read_parquet(AGENT / "spills.parquet").set_index("spill_id")["date"])
    lv = levels(pd.read_parquet(SPILL_R / "spills_9springs" / "site_passes.parquet"))
    s, r = run(
        "Sentinel-2",
        lv,
        sites,
        spills,
        dates,
        a_all[a_all["record"] == "Sentinel-2"],
        rng,
        a.boot,
        land("spills_statewide"),
    )
    all_scores.append(s)
    rows += r
    t = pd.DataFrame(rows)
    t.to_csv(out_dir / "detectors.csv", index=False)
    pd.concat(all_scores, ignore_index=True).to_csv(out_dir / "scores.csv", index=False)
    head_summary(t, out_dir, a.no_land_rule)
    return pd.concat(all_scores, ignore_index=True)


def head_summary(t: pd.DataFrame, out_dir: Path, no_land_rule: bool, run_date: str | None = None):
    """out_dir/SUMMARY.md's detector tables (run_date: the saved run's date, for --summary-only)."""
    pct = lambda r, n: f"{r[n]:.0%} [{r[n + '_lo']:.0%}, {r[n + '_hi']:.0%}]"  # noqa: E731
    L = [
        f"# The synthetic-control detector (plan D38; {run_date or f'{pd.Timestamp.today():%Y-%m-%d}'}"
        + ("; summary rewritten for plan D50" if run_date else "")
        + ")",
        "",
        D50_LEAD,
        "",
        "Each real or fake spill against a blend of the 10 sites that tracked it best before the spill (its same-line "
        "spots and its regional pool; no mapped line needed). Score = the first spring after, minus the blend, over the "
        "blend's error before (floored at its ecoregion's median). Lower = more suspicious. 95% intervals from 2,000 "
        "draws of spills. Plan D37 rule 3 applies"
        + (
            "."
            if no_land_rule
            else ", and rule 5 (no sites in mostly crops or "
            "hay, open water, or pavement), to real and fake spills and donors alike."
        )
        + " First results, not findings.",
        "",
    ]
    for record in ("Landsat", "Sentinel-2"):
        L += [
            f"## {record}",
            "",
            "| Spills compared | Detector | Springs before (median) | Real / fake | ROC area | "
            f"{INFLATED} | Caught / fake at -2 |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for _, x in t[t["record"] == record].iterrows():
            L.append(
                f"| {x['comparison']} | {x['detector']} | {x['median_springs_before']:.0f} | {x['real_spills']} / "
                f"{x['fake_spills']} | {x['roc_area']:.2f} [{x['roc_area_lo']:.2f}, {x['roc_area_hi']:.2f}] | "
                f"{pct(x, 'flagged_at_10pct_fake')} | {pct(x, 'flagged_at_5pct_fake')} | "
                f"{x['flagged_at_minus2']:.0%} / {x['fake_flagged_at_minus2']:.0%} |"
            )
        L.append("")
    (out_dir / "SUMMARY.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--summary-only", action="store_true", help="rewrite both SUMMARY.md files from the saved tables")
    args = ap.parse_args()
    if args.summary_only:
        for no_rule, d in ((False, OUT), (True, OUT / "without rule 5")):
            head_summary(pd.read_csv(d / "detectors.csv"), d, no_rule, saved_date(d / "detectors.csv"))
        tail_summary(*(pd.read_csv(OUT / f) for f in ("rule5_paired.csv", "floors.csv", "false_alarms.csv")))
    else:
        main(args)
