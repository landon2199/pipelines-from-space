"""Plan D33: a sharper spill detector. Does it catch more spills without more false alarms?

D29 (spill_detection.py) flags one spill from one index in the first spring after it. This compares that baseline with
three upgrades, all on the same footing: real spills against fake spills (every matched same-line spot treated as a
spill, against the other spots), the site's 50 m circle minus its spots in the same pass.
  A  baseline: NDVI, first spring after minus the median of the springs before, in pooled spreads (D29);
  B  several indices: the mean of the standardized scores of NDVI, red-edge NDRE (Sentinel-2 only) and BSI with its
     sign turned (bare soil should rise at a spill);
  C  persistence: the less extreme of the first and second springs after (both must drop); BC is C applied to B;
  D  every clear pass (Sentinel-2 spill series, a year either side of the spill): the median anomaly of the passes
     15-180 days after, in pooled spreads of the passes before; DB is D applied to B's indices.
A score is more negative the more the site lost (BSI turned so a rise counts as a loss). Measures: the ROC area
(chance a real spill scores lower than a fake one), and the share of real spills flagged when the threshold lets
through 10% (and 5%) of fake spills, with 2,000 bootstrap draws over spills (fakes go with their spill; the threshold
is set again in each draw); D29's fixed threshold of -2 beside them. Records: Landsat (50 m circle, strict matching,
springs 2008-2026; the main one, most spills) and Sentinel-2 (50 m circle, strict, springs 2018-2026, and the series).
Plan D37's data rules apply: spills on a line carrying a different product, with no soil contamination or at a
station or tank farm are left out (data_rules.py), and each ecoregion pools its own spread.
Writes outputs/results/spill_detector/: SUMMARY.md, detectors.csv, scores.csv (each site's scores).
Plan D50 (Oct 21, 2026): the summary leads with the ROC area; "caught at 10% fakes" stays, labeled as inflated (the
fake spills vary about 2.5 times less than real spills, so a threshold set on them is too lenient). --summary-only
rewrites SUMMARY.md from the saved detectors.csv.
Usage: python spill_detector.py [--boot 2000] [--summary-only]
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyogrio

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import data_rules  # noqa: E402
import spill_series as ss  # noqa: E402
from common.config import AGENT, R, S, SPILL_R, STATS  # noqa: E402
from spills import label, same_pass_springs  # noqa: E402

OUT = R / "spill_detector"
SPREAD = 1.4826  # MAD to standard deviation for normal data
AFTER = (15, 180)  # days after the spill for the every-pass detector
FLIP = {"BSI"}  # indices where a spill should raise the value


def spring_series(passes: pd.DataFrame, matches: pd.DataFrame, dates: pd.Series, indices: list) -> pd.DataFrame:
    """Per real or fake spill and index: the springs before, the first and the second spring after (circle minus spots)."""
    by_site = {s: g.set_index(["date", "orbit"]) for s, g in passes.groupby("site_id")}
    rows = []
    for spill_id, mine in matches[matches["kind"] == "same line"].groupby("spill_id"):
        if spill_id not in dates.index:
            continue
        date = dates[spill_id]
        spots = mine["site_id"].tolist()
        cases = [(f"{spill_id}_spill", spots, "spill")] + [(s, [o for o in spots if o != s], "fake") for s in spots]
        for site, others, kind in cases:
            if not others:
                continue
            for index in indices:
                t = label(same_pass_springs(by_site, site, others, index), date)
                before = t.loc[t["status"] == "before", "d"].dropna().to_numpy()
                after = t[t["status"] == "after"].set_index("years_from_spill")["d"]
                rows.append(
                    {
                        "spill_id": spill_id,
                        "site_id": site,
                        "kind": kind,
                        "index": index,
                        "before": before,
                        "first": after.get(1, np.nan),
                        "second": after.get(2, np.nan),
                    }
                )
    return pd.DataFrame(rows)


def pooled_spread(g: pd.DataFrame) -> float:
    return SPREAD * np.median(np.concatenate([np.abs(b - m) for b, m in zip(g["before"], g["med"])]))


def standardize(t: pd.DataFrame, ecoregion: pd.Series | None = None) -> pd.DataFrame:
    """Scores in pooled spreads per index (D29's rule), BSI turned; units need 2 or more springs before. With
    ecoregion (spill_id -> ecoregion), each ecoregion pools its own spread (plan D37, rule 4)."""
    t = t[t["before"].apply(len) >= 2].copy()
    t["med"] = t["before"].apply(np.median)
    out = []
    for index, g in t.groupby("index"):
        spread = (
            pooled_spread(g)
            if ecoregion is None
            else data_rules.spread_by_ecoregion(g, g["spill_id"].map(ecoregion), pooled_spread)
        )
        sign = -1 if index in FLIP else 1
        out.append(
            g.assign(
                s1=sign * (g["first"] - g["med"]) / spread, s2=sign * (g["second"] - g["med"]) / spread, spread=spread
            )
        )
    return pd.concat(out, ignore_index=True)


def spring_detectors(z: pd.DataFrame, combo: list) -> pd.DataFrame:
    w1 = z.pivot_table(index=["spill_id", "site_id", "kind"], columns="index", values="s1")
    w2 = z.pivot_table(index=["spill_id", "site_id", "kind"], columns="index", values="s2")
    d = pd.DataFrame(index=w1.index)
    d["A"] = w1["NDVI"]
    d["B"] = w1[combo].mean(axis=1, skipna=False)
    d["C"] = np.fmax(w1["NDVI"], w2["NDVI"].reindex(w1.index))  # NaN when there is no second spring after
    d["BC"] = np.fmax(d["B"], w2.reindex(w1.index)[combo].mean(axis=1, skipna=False))
    d.loc[w2["NDVI"].reindex(w1.index).isna(), "C"] = np.nan
    d.loc[w2.reindex(w1.index)[combo].isna().any(axis=1), "BC"] = np.nan
    return d.reset_index()


def every_pass(
    dates: pd.Series, matches: pd.DataFrame, combo: list, ecoregion: pd.Series | None = None
) -> pd.DataFrame:
    """D and DB from the Sentinel-2 spill series: real spills and fake spills, pass by pass (spreads by ecoregion when
    ecoregion is given, as in standardize)."""
    files = sorted(STATS.glob("spills_v1_series_*.csv"))
    v = ss.site_passes(files)
    m = matches[(matches["kind"] == "same line") & matches["spill_id"].isin(v["spill_id"].unique())]
    pairs = [m.assign(unit=m["spill_id"] + "_spill", focal=m["spill_id"] + "_spill", spot=m["site_id"])]
    for spill_id, g in m.groupby("spill_id"):
        for s in g["site_id"]:
            others = g[g["site_id"] != s]["site_id"]
            pairs.append(pd.DataFrame({"unit": s, "spill_id": spill_id, "focal": s, "spot": others}))
    d = ss.differences(v, pd.concat(pairs, ignore_index=True), dates)
    d["kind"] = np.where(d["unit"].str.endswith("_spill"), "spill", "fake")
    rows = []
    for index in combo:
        before = d[d["days"] < 0]
        dev = (before[index] - before.groupby("unit")[index].transform("median")).abs()
        spread = SPREAD * np.median(dev.dropna())
        aft = d[d["days"].between(*AFTER)].groupby(["spill_id", "unit", "kind"])[index]
        med = aft.median()
        if ecoregion is None:
            sc = (med / spread).where(aft.count() >= 3)
        else:
            eco_b = before["spill_id"].map(ecoregion)
            units = before.groupby(eco_b)["unit"].nunique()
            own = {
                e: SPREAD * np.median(dev[eco_b == e].dropna()) for e in units.index if units[e] >= data_rules.MIN_SITES
            }
            sp = med.index.get_level_values("spill_id").map(ecoregion).map(own).fillna(spread)
            sc = (med / np.asarray(sp, float)).where(aft.count() >= 3)
        rows.append((-sc if index in FLIP else sc).rename(index))
    w = pd.concat(rows, axis=1)
    out = pd.DataFrame({"D": w["NDVI"], "DB": w[combo].mean(axis=1, skipna=False)}, index=w.index).reset_index()
    return out.rename(columns={"unit": "site_id"})


def auc(real, fake):
    if len(real) == 0 or len(fake) == 0:
        return np.nan
    r, f = np.asarray(real)[:, None], np.asarray(fake)[None, :]
    return float(((r < f).sum() + 0.5 * (r == f).sum()) / (r.size * f.size))


def measures(real, fake):
    real, fake = np.asarray(real, float), np.asarray(fake, float)
    t10, t5 = np.quantile(fake, 0.10), np.quantile(fake, 0.05)
    return [auc(real, fake), (real <= t10).mean(), (real <= t5).mean(), (real <= -2).mean(), (fake <= -2).mean()]


def evaluate(scores: pd.DataFrame, col: str, rng, boot: int) -> dict:
    s = scores.dropna(subset=[col])
    groups = s.groupby("spill_id").indices
    ids = np.array(list(groups))
    real = s["kind"].to_numpy() == "spill"
    x = s[col].to_numpy()
    est = measures(x[real], x[~real])
    draws = []
    for _ in range(boot):
        k = np.concatenate([groups[i] for i in rng.choice(ids, len(ids))])
        if real[k].any() and (~real[k]).any():
            draws.append(measures(x[k][real[k]], x[k][~real[k]]))
    lo, hi = np.nanpercentile(np.array(draws, float), [2.5, 97.5], axis=0)
    names = ["roc_area", "flagged_at_10pct_fake", "flagged_at_5pct_fake", "flagged_at_minus2", "fake_flagged_at_minus2"]
    out = {"real_spills": int(real.sum()), "fake_spills": int((~real).sum())}
    for n, e, a, b in zip(names, est, lo, hi):
        out.update({n: e, f"{n}_lo": a, f"{n}_hi": b})
    return out


D50_LEAD = (
    "**Read the ROC area first (plan D50, Oct 21, 2026).** ROC area = the chance a real spill scores lower than "
    "a fake one (0.5 = a coin flip). The fake spills (matched spots against the other spots) vary about 2.5 times "
    "less than real spills, so a threshold set at a share of the fakes is too lenient: 'caught at 10% (5%) fake' "
    "is INFLATED and kept only for the record (Sentinel-2 BSI in spill_detector_combined, for example: ROC area "
    "0.47, no better than a coin flip, yet 18% 'caught' at 10% fakes, where a fair control would give about "
    "10%). Several detectors were compared on the same spills with no held-out set, so the best ROC area is "
    "optimistic too."
)
INFLATED = "Caught at 10% fake (inflated, D50) | Caught at 5% fake (inflated, D50)"
NAMES = {
    "A": "A. Baseline: NDVI, first spring after",
    "B": "B. Several indices together, first spring after",
    "C": "C. NDVI, first and second springs both drop",
    "BC": "B + C: several indices, both springs drop",
    "D": "D. NDVI, every clear pass 15-180 days after",
    "DB": "D + B: several indices, every clear pass",
}


def main(a):
    global OUT
    OUT = a.out or OUT
    rng = np.random.default_rng(392)
    OUT.mkdir(parents=True, exist_ok=True)
    spills_rule, spread_rule = a.rules in ("all", "spills"), a.rules in ("all", "spreads")
    rows, all_scores = [], []
    # Landsat, 2010 on
    lst = pyogrio.read_dataframe(S / "spills_2010.gpkg", layer="spills_matched", read_geometry=False)
    dates_l = pd.to_datetime(lst.set_index("spill_id")["date"])
    eco_l = lst.set_index("spill_id")["ecoregion"]
    pl = pd.read_parquet(SPILL_R / "spills_landsat_2010" / "site_passes_50m_hidden_until_photo_check.parquet")
    ml = pd.read_csv(SPILL_R / "spills_landsat_2010" / "matches_50m_strict.csv")
    if spills_rule:  # plan D37, rules 2 and 3
        ml = ml[ml["spill_id"].isin(data_rules.kept_spills(S / "spills_2010.gpkg"))]
    zl = standardize(spring_series(pl, ml, dates_l, ["NDVI", "BSI"]), eco_l if spread_rule else None)
    dl = spring_detectors(zl, ["NDVI", "BSI"]).assign(record="Landsat")
    # Sentinel-2, mid-2018 on
    dates_s = pd.to_datetime(pd.read_parquet(AGENT / "spills.parquet").set_index("spill_id")["date"])
    sst = pyogrio.read_dataframe(S / "spills_statewide.gpkg", layer="spills_matched", read_geometry=False)
    eco_s = sst.set_index("spill_id")["ecoregion"]
    ps = pd.read_parquet(SPILL_R / "spills_9springs" / "site_passes.parquet")
    ms = pd.read_csv(SPILL_R / "spills_9springs" / "matches.csv")
    if spills_rule:
        ms = ms[ms["spill_id"].isin(data_rules.kept_spills(S / "spills_statewide.gpkg"))]
    zs = standardize(spring_series(ps, ms, dates_s, ["NDVI", "NDRE", "BSI"]), eco_s if spread_rule else None)
    ds = spring_detectors(zs, ["NDVI", "NDRE", "BSI"]).assign(record="Sentinel-2")
    de = every_pass(dates_s, ms, ["NDVI", "NDRE", "BSI"], eco_s if spread_rule else None).assign(record="Sentinel-2")
    ds = ds.merge(de, on=["spill_id", "site_id", "kind", "record"], how="outer")
    for record, d in (("Landsat", dl), ("Sentinel-2", ds)):
        all_scores.append(d)
        for col in [c for c in NAMES if c in d]:
            rows.append(
                {
                    "record": record,
                    "detector": col,
                    "name": NAMES[col],
                    "set": "all with this detector",
                    **evaluate(d, col, rng, a.boot),
                }
            )
        for col in ("C", "BC"):  # the baseline on the same spills (those with a second spring)
            same = d[d[col].notna()]
            rows.append(
                {
                    "record": record,
                    "detector": "A",
                    "name": NAMES["A"],
                    "set": f"same spills as {col}",
                    **evaluate(same, "A", rng, a.boot),
                }
            )
        if "D" in d:
            same = d[d["D"].notna()]
            rows.append(
                {
                    "record": record,
                    "detector": "A",
                    "name": NAMES["A"],
                    "set": "same spills as D",
                    **evaluate(same, "A", rng, a.boot),
                }
            )
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "detectors.csv", index=False)
    pd.concat(all_scores, ignore_index=True).to_csv(OUT / "scores.csv", index=False)
    summary(t)


def saved_date(f: Path) -> str:
    """The day of the run whose saved table f is (for a summary rewritten from it): the date in the title of the
    SUMMARY.md beside it, else the file's date."""
    import re

    s = f.parent / "SUMMARY.md"
    m = re.search(r"\d{4}-\d{2}-\d{2}", s.read_text(encoding="utf-8").split("\n", 1)[0]) if s.exists() else None
    return m.group(0) if m else f"{pd.Timestamp(f.stat().st_mtime, unit='s'):%Y-%m-%d}"


def summary(t: pd.DataFrame, run_date: str | None = None):
    """SUMMARY.md from the detectors table; run_date: the date of the run whose numbers these are (--summary-only)."""
    pct = lambda r, n: f"{r[n]:.0%} [{r[n + '_lo']:.0%}, {r[n + '_hi']:.0%}]"  # noqa: E731
    L = [
        f"# A sharper spill detector (plan D33; {run_date or f'{pd.Timestamp.today():%Y-%m-%d}'}"
        + ("; summary rewritten for plan D50" if run_date else "")
        + ")",
        "",
        D50_LEAD,
        "",
        "Real spills against fake spills (each matched same-line spot treated as a spill). Score = how far the site "
        "fell below its own springs (or passes) before, in pooled spreads; lower = more suspicious. 'Caught at 10% "
        "fake' = share of real spills caught when the threshold lets through 10% of the fake spills (inflated, see "
        "above). 95% intervals from 2,000 draws of spills. Plan D37's data rules apply (spills on the right line that "
        "can show; spreads by ecoregion; outputs/results/data_rules). First results, not findings.",
        "",
    ]
    for record in ("Landsat", "Sentinel-2"):
        L += [
            f"## {record}",
            "",
            f"| Detector | Spills compared | Real / fake | ROC area | {INFLATED} | Caught / fake at -2 |",
            "|---|---|---|---|---|---|---|",
        ]
        for _, r in t[t["record"] == record].iterrows():
            L.append(
                f"| {r['name']} | {r['set']} | {r['real_spills']} / {r['fake_spills']} | "
                f"{r['roc_area']:.2f} [{r['roc_area_lo']:.2f}, {r['roc_area_hi']:.2f}] | {pct(r, 'flagged_at_10pct_fake')} | "
                f"{pct(r, 'flagged_at_5pct_fake')} | {r['flagged_at_minus2']:.0%} / {r['fake_flagged_at_minus2']:.0%} |"
            )
        L.append("")
    land = t[(t["record"] == "Landsat") & (t["set"] == "all with this detector")]
    best = land.loc[land["roc_area"].idxmax()]
    L += [
        f"Highest ROC area on the Landsat record: **{best['name']}** ({best['roc_area']:.2f}). It was chosen after "
        "comparing these detectors (plan D33); the Sentinel-2 rows are the check. Landsat has no red-edge band, so its "
        "'several indices' means NDVI and BSI; Sentinel-2's means NDVI, NDRE and BSI."
    ]
    (OUT / "SUMMARY.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument(
        "--rules",
        choices=["all", "spills", "spreads", "none"],
        default="all",
        help="plan D37 rules to apply: all (default), only the spill rules (2-3), only spreads by ecoregion (4), none",
    )
    ap.add_argument("--out", type=Path, help="output folder (default outputs/results/spill_detector)")
    ap.add_argument("--summary-only", action="store_true", help="rewrite SUMMARY.md from the saved detectors.csv")
    args = ap.parse_args()
    if args.summary_only:
        OUT = args.out or OUT
        summary(pd.read_csv(OUT / "detectors.csv"), saved_date(OUT / "detectors.csv"))
    else:
        main(args)
