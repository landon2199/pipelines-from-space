"""Plan D35: the combined spill detector. Landsat and Sentinel-2 together give each spill a longer record of normal years.

The spill sites and same-line spots are the same places, with the same IDs, in the Sentinel-2 record (spills since
mid-2018, springs 2018-2026, 10 m) and the Landsat record (spills since 2010, springs 2008-2026, 30 m). For every spill
and every one of its matched same-line spots (Landsat strict matches, used in both records; each spot is also a fake
spill against the other spots), the 50 m circle minus its spots in the same pass, median per spring:
  1. the conversion at the spill circles: in 2018-2026, Landsat's per-spring difference against Sentinel-2's for the
     same site and spring, a reduced major axis line per index, with a bootstrap over spills (its own line, not the
     corridor's: a 50 m circle and a 100 m band blur differently at 30 m);
  2. the combined record: Sentinel-2's spring where it measured the site, otherwise Landsat's put on the Sentinel-2
     scale (2008-2017, missing Sentinel-2 springs, and spills not in the Sentinel-2 list);
  3. the detector: first spring after minus the median of the springs before, in pooled spreads (D29/D33's baseline
     rule; BSI turned so a rise counts as a loss), for the combined record, Landsat alone and Sentinel-2 alone;
  4. the comparison on the same spills: ROC area, real spills caught when 10% and 5% of fake spills are flagged, and the
     -2 threshold, with 2,000 bootstrap draws over spills; and how many springs before each spill each record has.
Plan D37's data rules apply: only spills on a line carrying their product, with soil contamination and on the pipe
(data_rules.py); each ecoregion pools its own spread.
Writes outputs/results/spill_detector_combined/: SUMMARY.md, fit.csv, detectors.csv, scores.csv.
Plan D50 (Oct 21, 2026): the summary leads with the ROC area; the "caught at 10% fakes" rates stay, labeled as
inflated (spill_detector.D50_LEAD). --summary-only rewrites SUMMARY.md from the saved fit.csv and detectors.csv.
Usage: python spill_detector_combined.py [--boot 2000] [--summary-only]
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
from common.config import R, S, SPILL_R  # noqa: E402
from spill_detector import D50_LEAD, INFLATED, evaluate, pooled_spread, saved_date  # noqa: E402
from spills import label, same_pass_springs  # noqa: E402

OUT = R / "spill_detector_combined"
INDICES = ["NDVI", "BSI"]  # NDVI main; BSI beside it (both satellites have both)
FLIP = {"BSI"}
OVERLAP = range(2018, 2027)


def spring_diffs(passes: pd.DataFrame, matches: pd.DataFrame, index: str) -> pd.DataFrame:
    """Per spill, site (the spill itself or a spot as a fake spill) and spring: circle minus the other spots."""
    by_site = {s: g.set_index(["date", "orbit"]) for s, g in passes.groupby("site_id")}
    rows = []
    for spill_id, mine in matches[matches["kind"] == "same line"].groupby("spill_id"):
        spots = mine["site_id"].tolist()
        cases = [(f"{spill_id}_spill", spots, "spill")] + [(s, [o for o in spots if o != s], "fake") for s in spots]
        for site, others, kind in cases:
            if others and site in by_site:
                t = same_pass_springs(by_site, site, others, index)
                rows += [
                    {"spill_id": spill_id, "site_id": site, "kind": kind, "year": int(r.year), "d": r.d}
                    for r in t.itertuples()
                ]
    return pd.DataFrame(rows)


def rma(x, y):
    r = np.corrcoef(x, y)[0, 1]
    slope = np.sign(r) * y.std() / x.std()
    return slope, y.mean() - slope * x.mean(), r


def conversion(pairs: pd.DataFrame, rng, boot: int) -> dict:
    x, y = pairs["landsat"].to_numpy(), pairs["s2"].to_numpy()
    slope, icpt, r = rma(x, y)
    groups = pairs.groupby("spill_id").indices
    ids = np.array(list(groups))
    draws = []
    for _ in range(boot):
        k = np.concatenate([groups[i] for i in rng.choice(ids, len(ids))])
        draws.append(rma(x[k], y[k])[:2])
    lo, hi = np.percentile(np.array(draws), [2.5, 97.5], axis=0)
    return {
        "slope": slope,
        "slope_lo": lo[0],
        "slope_hi": hi[0],
        "intercept": icpt,
        "intercept_lo": lo[1],
        "intercept_hi": hi[1],
        "r": r,
        "site_springs": len(pairs),
        "spills": len(ids),
    }


def scores(series: pd.DataFrame, dates: pd.Series, index: str, record: str, ecoregion: pd.Series) -> pd.DataFrame:
    """D29's rule on one record: (first spring after - median of the springs before) / pooled spread, each ecoregion
    pooling its own spread (plan D37, rule 4)."""
    rows = []
    for (spill_id, site_id, kind), t in series.groupby(["spill_id", "site_id", "kind"]):
        t = label(t[["year", "d"]].sort_values("year").reset_index(drop=True), dates[spill_id])
        before = t.loc[t["status"] == "before", "d"].dropna().to_numpy()
        first = t.loc[(t["status"] == "after") & (t["years_from_spill"] == 1), "d"].dropna()
        if len(before) >= 2 and len(first):
            rows.append(
                {
                    "spill_id": spill_id,
                    "site_id": site_id,
                    "kind": kind,
                    "before": before,
                    "first": float(first.iloc[0]),
                    "springs_before": len(before),
                }
            )
    s = pd.DataFrame(rows)
    s["med"] = s["before"].apply(np.median)
    spread = data_rules.spread_by_ecoregion(s, s["spill_id"].map(ecoregion), pooled_spread)
    sign = -1 if index in FLIP else 1
    return s.assign(score=sign * (s["first"] - s["med"]) / spread, record=record, index=index, spread=spread).drop(
        columns=["before", "med"]
    )


def main(a):
    rng = np.random.default_rng(392)
    OUT.mkdir(parents=True, exist_ok=True)
    spills = pyogrio.read_dataframe(S / "spills_2010.gpkg", layer="spills_matched", read_geometry=False)
    dates = pd.to_datetime(spills.set_index("spill_id")["date"])
    eco = spills.set_index("spill_id")["ecoregion"]
    matches = pd.read_csv(SPILL_R / "spills_landsat_2010" / "matches_50m_strict.csv")
    matches = matches[matches["spill_id"].isin(data_rules.kept_spills(S / "spills_2010.gpkg"))]  # plan D37, rules 2-3
    pl = pd.read_parquet(SPILL_R / "spills_landsat_2010" / "site_passes_50m_hidden_until_photo_check.parquet")
    ps = pd.read_parquet(SPILL_R / "spills_9springs" / "site_passes.parquet")
    fits, all_scores, rows = [], [], []
    for index in INDICES:
        L, S2 = spring_diffs(pl, matches, index), spring_diffs(ps, matches, index)
        key = ["spill_id", "site_id", "kind", "year"]
        pairs = L.merge(S2, on=key, suffixes=("_l", "_s")).rename(columns={"d_l": "landsat", "d_s": "s2"})
        pairs = pairs[pairs["year"].isin(OVERLAP)].dropna(subset=["landsat", "s2"])
        f = conversion(pairs, rng, a.boot)
        fits.append({"index": index, **f})
        conv = L.assign(d=f["intercept"] + f["slope"] * L["d"])
        comb = conv.merge(S2[key + ["d"]], on=key, how="outer", suffixes=("_l", "_s"))
        comb["d"] = comb["d_s"].where(comb["d_s"].notna(), comb["d_l"])  # Sentinel-2 where it measured
        comb = comb.drop(columns=["d_l", "d_s"])
        recs = {
            "Landsat alone": scores(L, dates, index, "Landsat alone", eco),
            "Sentinel-2 alone": scores(S2, dates, index, "Sentinel-2 alone", eco),
            "Combined": scores(comb, dates, index, "Combined", eco),
        }
        all_scores += list(recs.values())
        units = ["spill_id", "site_id", "kind"]
        for label_, names in [
            ("all spills since 2010", ["Landsat alone", "Combined"]),
            ("spills since mid-2018 (in both records)", ["Sentinel-2 alone", "Landsat alone", "Combined"]),
        ]:
            common = recs[names[0]][units]
            for n in names[1:]:
                common = common.merge(recs[n][units], on=units)
            for n in names:
                sc = recs[n].merge(common, on=units)
                rows.append(
                    {
                        "index": index,
                        "spills": label_,
                        "record": n,
                        "median_springs_before": float(sc.loc[sc["kind"] == "spill", "springs_before"].median()),
                        **evaluate(sc, "score", rng, a.boot),
                    }
                )
    fits, t = pd.DataFrame(fits), pd.DataFrame(rows)
    fits.to_csv(OUT / "fit.csv", index=False)
    t.to_csv(OUT / "detectors.csv", index=False)
    pd.concat(all_scores, ignore_index=True).to_csv(OUT / "scores.csv", index=False)
    write_summary(fits, t)


def write_summary(fits: pd.DataFrame, t: pd.DataFrame, run_date: str | None = None):
    """SUMMARY.md from the fit and detectors tables (run_date: the saved run's date, for --summary-only)."""
    pct = lambda r, n: f"{r[n]:.0%} [{r[n + '_lo']:.0%}, {r[n + '_hi']:.0%}]"  # noqa: E731
    L_ = [
        f"# The combined spill detector: Landsat and Sentinel-2 together (plan D35; "
        f"{run_date or f'{pd.Timestamp.today():%Y-%m-%d}'}"
        + ("; summary rewritten for plan D50" if run_date else "")
        + ")",
        "",
        D50_LEAD,
        "",
        "Each spill's record of normal springs before it uses Sentinel-2 where it measured the site and Landsat, put on "
        "the Sentinel-2 scale, everywhere else. Fake spills (matched same-line spots) get the same kind of record. Same "
        "rule as D29/D33: first spring after minus the median of the springs before, in pooled spreads. Plan D37's "
        "data rules apply (spills on the right line that can show; spreads by ecoregion; outputs/results/data_rules). "
        "First results, not findings.",
        "",
        "## The conversion at the spill circles (2018-2026, both satellites)",
        "",
        "| Index | Site-springs | Spills | r | Slope [95%] | Intercept [95%] |",
        "|---|---|---|---|---|---|",
    ]
    for r in fits.itertuples():
        L_.append(
            f"| {r.index} | {r.site_springs:,} | {r.spills} | {r.r:.2f} | {r.slope:.2f} [{r.slope_lo:.2f}, {r.slope_hi:.2f}] | "
            f"{r.intercept:+.4f} [{r.intercept_lo:+.4f}, {r.intercept_hi:+.4f}] |"
        )
    for index in INDICES:
        L_ += [
            "",
            f"## {index}",
            "",
            f"| Spills | Record | Springs before (median) | Real / fake | ROC area | {INFLATED} | "
            "Caught / fake at -2 |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for _, r in t[t["index"] == index].iterrows():
            L_.append(
                f"| {r['spills']} | {r['record']} | {r['median_springs_before']:.0f} | {r['real_spills']} / {r['fake_spills']} | "
                f"{r['roc_area']:.2f} [{r['roc_area_lo']:.2f}, {r['roc_area_hi']:.2f}] | {pct(r, 'flagged_at_10pct_fake')} | "
                f"{pct(r, 'flagged_at_5pct_fake')} | {r['flagged_at_minus2']:.0%} / {r['fake_flagged_at_minus2']:.0%} |"
            )
    (OUT / "SUMMARY.md").write_text("\n".join(L_) + "\n", encoding="utf-8")
    print("\n".join(L_))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument(
        "--summary-only", action="store_true", help="rewrite SUMMARY.md from the saved fit.csv and detectors.csv"
    )
    args = ap.parse_args()
    if args.summary_only:
        write_summary(
            pd.read_csv(OUT / "fit.csv"), pd.read_csv(OUT / "detectors.csv"), saved_date(OUT / "detectors.csv")
        )
    else:
        main(args)
