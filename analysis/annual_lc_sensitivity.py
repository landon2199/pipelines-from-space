"""Sensitivity test: the D50 headline with yearly land-cover maps (Annual NLCD) instead of NLCD 2021 (Nov 14, 2026).

Added Nov 14: match land cover with an updated map for every year, not one 2021 map for every spring. Reads the Sentinel-2 census exports made in October with Annual
NLCD (plan D46; archived off Drive in ~/.geog392/ee_exports_archive/annual_lc_wall, or the folder named by GEOG392_LC_ARCHIVE, 9 of 11 ecoregions)
and rebuilds the headline "per km of corridor ground" with the exact recipe of fix_2_17_wet_springs.py (which matched
headline_D50/headline.csv): D37 rule 1, each segment's median over springs 2018-2026, weight piece_m / n_census,
weighted medians, % less = -gap / comparison x 100, 2,000 permit draws then 2,000 25 km block draws, seed 392, the
wider interval reported. The gap per segment and spring is every_pipeline_record.gap_and_comparison's: each land-cover
class of the 0-50 m band against the same class of its comparison ring, weighted by the smaller pixel count, at least
20 matched pixels.

Versions:
  check        NLCD 2021, all 11 ecoregions (today's headline; must reproduce headline_D50/headline.csv)
  nlcd2021_9   NLCD 2021, the 9 ecoregions with yearly exports
  before       Annual NLCD, the map from before the pipeline was cut (lc_before; D46's choice)
  prev_year    Annual NLCD, the map from the year before each spring (landcover; spring 2026 uses 2025)
plus the three 9-region versions on the segments all three keep (no intervals).
Also checks that every zone's pixel total is the same in the yearly and the NLCD 2021 file of each region and spring.
Writes outputs/results/annual_lc/sensitivity_2026-11/: results.csv, pixel_check.csv, land_change.csv,
segment_spring_yearly.parquet. Nothing else is touched.
Usage: python annual_lc_sensitivity.py [--draws 2000]
"""

import argparse
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fix_2_17_wet_springs as f17  # noqa: E402
from common.land_cover import collapse  # noqa: E402
from common.rings import segment_of  # noqa: E402
from strip_diagram import COMP  # noqa: E402

from common.config import P  # noqa: E402  the project folder

STATS = P / "outputs" / "geog392_zone_stats"
ARCHIVE = Path(
    os.environ.get("GEOG392_LC_ARCHIVE", "").strip().strip('"')
    or Path.home() / ".geog392" / "ee_exports_archive" / "annual_lc_wall"
)
OUT = P / "outputs" / "results" / "annual_lc" / "sensitivity_2026-11"
HEADLINE = P / "outputs" / "results" / "every_pipeline_record" / "headline_D50" / "headline.csv"
YEARS = f17.YEARS
MIN_PX = 20
COLS = ["zone_id", "landcover", "lc_before", "NDVI_mean", "NDVI_count"]


def yearly_file(r: str, y: int) -> Path:
    """The yearly-map export of one region and spring: the October file in the archive, or the Nov 15 rerun of the
    two regions whose October jobs were lost (annual_lc_wall_<region>_nov15_wall_<spring>.csv on Drive)."""
    old = ARCHIVE / f"annual_lc_wall_{r}_wall_{y}.csv"
    return old if old.exists() else STATS / f"annual_lc_wall_{r}_nov15_wall_{y}.csv"


def gaps(d: pd.DataFrame) -> pd.DataFrame:
    """every_pipeline_record.gap_and_comparison on a table already collapsed to one landcover column."""
    m, n = "NDVI_mean", "NDVI_count"
    d = d.assign(segment_id=segment_of(d["zone_id"]), which=np.where(d["zone_id"].str.endswith(COMP), "comp", "ring"))
    w = d.pivot_table(index=["segment_id", "landcover"], columns="which", values=[m, n], aggfunc="first")
    both = w.dropna()
    wt = np.minimum(both[(n, "ring")], both[(n, "comp")])
    den = wt.groupby(level=0).sum()
    ok = den.index[den >= MIN_PX]
    gap = ((both[(m, "ring")] - both[(m, "comp")]) * wt).groupby(level=0).sum() / den
    comp = (both[(m, "comp")] * wt).groupby(level=0).sum() / den
    return pd.DataFrame({"gap": gap, "comp": comp}).reindex(ok)


def build(regions):
    """Per segment and spring, the gap and comparison NDVI under each yearly map; plus the pixel and change checks."""
    cols = {"before": {}, "prev_year": {}}
    pix, change = [], []
    for r in regions:
        for y in YEARS:
            a = pd.read_csv(yearly_file(r, y), usecols=COLS)
            old = pd.read_csv(STATS / f"wall_{r}_wall_{y}.csv", usecols=["zone_id", "NDVI_count"])
            ta, to = a.groupby("zone_id")["NDVI_count"].sum(), old.groupby("zone_id")["NDVI_count"].sum()
            j = pd.concat([ta.rename("yearly"), to.rename("nlcd2021")], axis=1).fillna(0)
            diff = (j["yearly"] - j["nlcd2021"]).abs()
            pix.append(
                {
                    "region": r,
                    "spring": y,
                    "zones": len(j),
                    "zones_equal": int((diff == 0).sum()),
                    "zones_only_one_file": int(((j["yearly"] == 0) ^ (j["nlcd2021"] == 0)).sum()),
                    "max_abs_diff_px": float(diff.max()),
                    "pixels_yearly": float(j["yearly"].sum()),
                    "pixels_nlcd2021": float(j["nlcd2021"].sum()),
                }
            )
            ring = ~a["zone_id"].str.endswith(COMP)
            moved = a["landcover"] != a["lc_before"]
            for where, sel in (("0-50 m band", ring), ("comparison ring", ~ring)):
                change.append(
                    {
                        "region": r,
                        "spring": y,
                        "where": where,
                        "pixels": float(a.loc[sel, "NDVI_count"].sum()),
                        "class_changed_since_before_map": float(a.loc[sel & moved, "NDVI_count"].sum()),
                    }
                )
            for key, match in (("before", "lc_before"), ("prev_year", "landcover")):
                g = gaps(collapse(a, match))
                cols[key].setdefault(f"S{y}", []).append(g["gap"])
                cols[key].setdefault(f"S{y}_comp", []).append(g["comp"])
            print(f"  {r} {y}: {len(j):,} zones, {int((diff == 0).sum()):,} equal pixel totals", flush=True)
    tables = {k: pd.DataFrame({c: pd.concat(v) for c, v in cs.items()}) for k, cs in cols.items()}
    return tables, pd.DataFrame(pix), pd.DataFrame(change)


def run(d0, app, permits, sh, eco, draws):
    """fix_2_17_wet_springs.run with the ecoregions added as groups (the draws and their order are unchanged)."""
    Y = np.array(YEARS)
    before = np.isfinite(app)[:, None] & (Y[None, :] < app[:, None])
    d = d0[["segment_id", "piece_m"]].copy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        d["gap"] = np.nanmedian(np.where(before, np.nan, d0[[f"S{y}" for y in YEARS]].to_numpy(float)), 1)
        d["comp"] = np.nanmedian(np.where(before, np.nan, d0[[f"S{y}_comp" for y in YEARS]].to_numpy(float)), 1)
    d = d.merge(permits, on="segment_id", how="left").dropna(subset=["gap", "comp"])
    d = d.merge(sh, on="segment_id", how="left").merge(eco, on="segment_id", how="left")
    w = d["piece_m"].to_numpy(float) / d["n_census"].to_numpy(float)
    shared = d["n_lines"].to_numpy() >= 2
    groups = {
        "Texas": np.arange(len(d)),
        "Texas, lone pipes": np.flatnonzero(~shared),
        "Texas, shared corridors": np.flatnonzero(shared),
    }
    for e in sorted(d["ecoregion"].dropna().unique()):
        groups[e] = np.flatnonzero(d["ecoregion"].to_numpy() == e)
    gv, cv = d["gap"].to_numpy(float), d["comp"].to_numpy(float)

    def sort(v):
        return {k: (i[np.argsort(v[i], kind="stable")], np.sort(v[i], kind="stable")) for k, i in groups.items()}

    gs, cs = sort(gv), sort(cv)
    g0, c0 = f17.medians(gs, w), f17.medians(cs, w)
    rows = {
        k: {
            "segments": len(groups[k]),
            "ground_km": w[groups[k]].sum() / 1000,
            "gap": g0[k],
            "comparison_ndvi": c0[k],
            "pct_less": -g0[k] / c0[k] * 100,
        }
        for k in groups
    }
    if draws:
        permit = pd.factorize(
            d["T4PERMIT"].fillna("(none)").where(d["T4PERMIT"].astype(str).str.strip() != "", "(none)")
        )[0]
        xy = d[["x", "y"]].to_numpy(float)
        blocks = pd.factorize(
            pd.Series(np.floor(xy[:, 0] / (f17.BLOCK_KM * 1000)).astype(int)).astype(str)
            + "_"
            + pd.Series(np.floor(xy[:, 1] / (f17.BLOCK_KM * 1000)).astype(int)).astype(str)
        )[0]
        rng = np.random.default_rng(392)
        rng.choice(len(d), min(20_000, len(d)), replace=False)  # the correlogram's draw
        for label, codes in (("permit", permit), ("block", blocks)):
            n = codes.max() + 1
            pct = {k: np.empty(draws) for k in groups}
            for b in range(draws):
                ww = w * np.bincount(rng.integers(0, n, n), minlength=n)[codes]
                g, c = f17.medians(gs, ww), f17.medians(cs, ww)
                for k in groups:
                    pct[k][b] = -g[k] / c[k] * 100
            for k in groups:
                rows[k][f"{label}_lo95"], rows[k][f"{label}_hi95"] = np.percentile(pct[k], [2.5, 97.5])
        for k in groups:
            wide = (
                "permit"
                if rows[k]["permit_hi95"] - rows[k]["permit_lo95"] >= rows[k]["block_hi95"] - rows[k]["block_lo95"]
                else "block"
            )
            rows[k]["lo95"], rows[k]["hi95"] = rows[k][f"{wide}_lo95"], rows[k][f"{wide}_hi95"]
            rows[k]["interval_from"] = wide
    return rows


def main(a):
    OUT.mkdir(parents=True, exist_ok=True)
    d0, app, permits, sh = f17.base()
    eco = pd.read_parquet(
        P / "outputs" / "results" / "every_pipeline_record" / "segment_spring.parquet",
        columns=["segment_id", "ecoregion", "region"],
    )
    assert (eco["segment_id"].to_numpy() == d0["segment_id"].to_numpy()).all()
    regions = sorted(eco["region"].unique())
    regions = [r for r in regions if all(yearly_file(r, y).exists() for y in YEARS)]
    print(f"{len(regions)} regions with all nine yearly Sentinel-2 springs: {regions}", flush=True)
    in9 = eco["region"].isin(regions).to_numpy()
    eco = eco[["segment_id", "ecoregion"]]
    out = []

    def keep(name, rows):
        for k, r in rows.items():
            out.append({"version": name, "group": k, **r})
        print(name, {k: round(r["pct_less"], 4) for k, r in rows.items() if k == "Texas"}, flush=True)

    # 1. the check: today's headline from the same code
    rows = run(d0, app, permits, sh, eco, a.draws)
    keep("check: NLCD 2021, 11 ecoregions", rows)
    h = pd.read_csv(HEADLINE)
    h = h[(h["estimand"] == "per km of corridor ground") & h["clusters"].str.startswith("T-4")].set_index("group")
    bad = [
        k
        for k, r in rows.items()
        if k in h.index and (abs(r["pct_less"] - h.loc[k, "pct_less"]) > 1e-9 or r["segments"] != h.loc[k, "segments"])
    ]
    print("check against headline.csv:", "every group matches" if not bad else f"MISMATCH {bad}", flush=True)
    if bad:
        raise SystemExit("the rebuild does not reproduce headline_D50; stopping")

    # 2. NLCD 2021 on the 9 regions
    cols = [f"S{y}" for y in YEARS] + [f"S{y}_comp" for y in YEARS]
    d9 = d0.copy()
    d9.loc[~in9, cols] = np.nan
    keep(f"NLCD 2021, {len(regions)} ecoregions", run(d9, app, permits, sh, eco, a.draws))

    # 3. the yearly maps on the 9 regions
    tables, pix, change = build(regions)
    pix.to_csv(OUT / "pixel_check.csv", index=False)
    change.to_csv(OUT / "land_change.csv", index=False)
    yearly = {}
    for key, name in (
        ("before", f"Annual NLCD, map from before the pipeline, {len(regions)} ecoregions"),
        ("prev_year", f"Annual NLCD, map from the year before each spring, {len(regions)} ecoregions"),
    ):
        t = tables[key]
        dk = d0[["segment_id", "piece_m"]].join(t, on="segment_id")
        dk.loc[~in9, cols] = np.nan
        yearly[key] = dk
        keep(name, run(dk, app, permits, sh, eco, a.draws))
    pd.concat({k: v.set_index("segment_id")[cols] for k, v in yearly.items()}, axis=1).to_parquet(
        OUT / "segment_spring_yearly.parquet"
    )

    # 4. the same segments under all three maps (point estimates only)
    def valid(d):
        Y = np.array(YEARS)
        bef = np.isfinite(app)[:, None] & (Y[None, :] < app[:, None])
        ok_g = np.isfinite(np.where(bef, np.nan, d[[f"S{y}" for y in YEARS]].to_numpy(float))).any(1)
        ok_c = np.isfinite(np.where(bef, np.nan, d[[f"S{y}_comp" for y in YEARS]].to_numpy(float))).any(1)
        return ok_g & ok_c

    common = valid(d9) & valid(yearly["before"]) & valid(yearly["prev_year"])
    for name, d in (
        ("NLCD 2021", d9),
        ("before the pipeline", yearly["before"]),
        ("year before each spring", yearly["prev_year"]),
    ):
        dc = d.copy()
        dc.loc[~common, cols] = np.nan
        keep(f"same segments: {name}", run(dc, app, permits, sh, eco, 0))

    t = pd.DataFrame(out)
    t.to_csv(OUT / "results.csv", index=False)
    pd.set_option("display.width", 250)
    print(t[t["group"] == "Texas"].to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--draws", type=int, default=2000)
    main(ap.parse_args())
