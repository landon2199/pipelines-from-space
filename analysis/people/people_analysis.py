"""People analysis, step 2 (Nov 20, 2026): the green gap against income, home value and land value.

Same machinery as every_pipeline_record.py --vulnerability (copied, not changed): each measured segment's % less green
is its 2018-2026 median gap (rule 1) over ONE statewide baseline; km of corridor ground as weights; in each stratum the
difference of ground-weighted medians (both sides 5 km or more), averaged with the strata's km; 95% intervals the wider
of whole pipeline systems (T-4 permits) and 25 km blocks, 2,000 draws each (plan D50), the same draws throughout.

Measures (each segment takes the value of the unit its midpoint falls in):
  - tract median household income, ACS 2018-2022 B19013 (direction: lowest-income class minus highest, so + = less
    green beside the pipe where incomes are lower, as poverty was in vulnerability/);
  - tract median home value, ACS 2018-2022 B25077 (lowest minus highest);
  - parcel land value per acre, TxGIO 2026 appraisal (land value / acres) of the parcel at the midpoint (lowest minus
    highest).
Classes: quintiles over the units (tracts or parcels) that hold measured segments. For each measure: class 1 vs class 5
in several strata; each class against class 5 within the same pipeline system and ecoregion (the profile) and its
least-squares slope per class step (the gradient); each class's level (ecoregion-standardized) and their slope.
Also, beside vs nearby: land value per acre of parcels the line crosses against parcels in the same segments'
comparison rings that no measured line crosses, within the same county and parcel size class.
Writes CSVs to the people results folder (OUT below). Usage: python people_analysis.py [--draws N] [--only income|homevalue|land|beside]
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import config  # noqa: E402

try:
    import memguard  # noqa: E402,F401  (optional local memory guard; not needed to run)
except ImportError:
    memguard = None

OUT = config.R / "people_2026-11-20"

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

CODE = config.CODE
sys.path.insert(0, str(CODE / "analysis"))
sys.path.insert(0, str(CODE))
import every_pipeline_record as epr  # noqa: E402
import ecoregion_bootstrap as eb  # noqa: E402
from common.stats import wmedian  # noqa: E402

PROJ = config.P
ACS = PROJ / "data" / "acs"
# Parcel values from the TxGIO StratMap 2026 appraisal fields, prepared outside this repo: a SQLite file with one table,
# `parcel` (county, prop_id, land, mkt, imp, acres). Only these columns are read.
PARCEL_VALUES = Path(os.environ.get("GEOG392_PARCEL_VALUES", PROJ / "data" / "parcels" / "parcel_values.sqlite"))
K = 5
SIZE_EDGES = [0, 1, 5, 20, 100, 500, np.inf]  # acres, for like-sized parcels


def acs_table(table: str) -> pd.Series:
    """Tract estimate (GEOID -> value) from the ACS table-based summary file (pipe-delimited). Census codes for no
    estimate (negative values) are NaN."""
    f = ACS / f"acsdt5y2022-{table.lower()}.dat"
    d = pd.read_csv(f, sep="|", dtype=str)
    d = d[d["GEO_ID"].str.startswith("1400000US48")]
    v = pd.to_numeric(d[f"{table.upper()}_E001"], errors="coerce")
    return pd.Series(v.where(v >= 0).to_numpy(), index=d["GEO_ID"].str[-11:].to_numpy())


def parcel_values() -> pd.DataFrame:
    """Values for parcels the analysis touches, by (county, prop_id). Only value columns are selected."""
    import sqlite3

    keys = (
        pd.concat(
            [
                pd.read_parquet(OUT / f"parcels_{n}.parquet", columns=["county", "prop_id"])
                for n in ("mid", "crossed", "nearby")
            ]
        )
        .dropna()
        .drop_duplicates()
    )
    con = sqlite3.connect(f"file:{PARCEL_VALUES.as_posix()}?mode=ro", uri=True)
    v = pd.read_sql(
        "SELECT county, prop_id, land, mkt, imp, acres AS acres_cad FROM parcel WHERE prop_id IS NOT NULL", con
    )
    con.close()
    keys["county"] = keys["county"].str.upper()
    v["county"] = v["county"].str.upper()
    v = v.merge(keys, on=["county", "prop_id"])
    dup = v.duplicated(["county", "prop_id"], keep=False)
    v = v[~dup]  # an ID used twice in one county cannot be matched safely
    return v


def per_acre(df: pd.DataFrame, values: pd.DataFrame) -> pd.DataFrame:
    df = df.assign(county=df["county"].str.upper()).merge(values, on=["county", "prop_id"], how="left")
    a = df["acres"].where(df["acres"] > 0)
    df["land_per_acre"] = (df["land"] / a).where((df["land"] > 0) & (a >= 0.01))
    df["mkt_per_acre"] = (df["mkt"] / a).where((df["mkt"] > 0) & (a >= 0.01))
    return df


class Base:
    """Everything vulnerability() sets up, once."""

    def __init__(self, draws: int):
        d = epr.load()
        e = eb.data().set_index("segment_id")
        sh = eb.sharing().set_index("segment_id")
        ground = e["piece_m"] / sh["n_census"].reindex(e.index).fillna(1)
        self.base = wmedian(e["comp"].to_numpy(float), ground.to_numpy(float))
        self.seg = seg = d["segment_id"]
        self.w = (d["piece_m"] / seg.map(sh["n_census"]).fillna(1)).to_numpy(float) / 1000
        self.pct = (-100 * seg.map(e["gap"]) / self.base).to_numpy(float)
        self.codes = epr.permit_codes(d)
        self.eco = d["ecoregion"].fillna("").to_numpy(str)
        tr = pd.read_csv(epr.VULN_OUT / "segment_tract.csv", dtype={"GEOID": str}).set_index("segment_id")["GEOID"]
        self.geoid = seg.map(tr).fillna("").to_numpy(str)
        svi = pd.read_csv(
            epr.SVI / "Texas.csv", dtype={"FIPS": str}, usecols=["FIPS", "E_TOTPOP", "AREA_SQMI", "EP_POV150"]
        )
        svi["GEOID"] = svi["FIPS"].str.zfill(11)
        svi = svi.set_index("GEOID")
        self.popden = (
            pd.Series(self.geoid).map(svi["E_TOTPOP"] / svi["AREA_SQMI"].where(svi["AREA_SQMI"] > 0)).to_numpy(float)
        )
        self.pov = pd.Series(self.geoid).map(svi["EP_POV150"].where(svi["EP_POV150"] >= 0)).to_numpy(float)
        self.county = np.array([g[:5] for g in self.geoid])
        self.keep = (self.w > 0) & (self.eco != "") & np.isfinite(self.pct)
        _, self.block_km = eb.block_size(pd.read_csv(eb.D50 / "correlogram.csv"))
        xy = np.column_stack([seg.map(sh["x"]).to_numpy(float), seg.map(sh["y"]).to_numpy(float)])
        self.xy = xy
        rng = np.random.default_rng(392)
        self.clusters = {}
        for name, cl in [("systems", self.codes), ("blocks", eb.spatial_blocks(np.nan_to_num(xy), self.block_km))]:
            k = cl.max() + 1
            self.clusters[name] = (cl, [np.bincount(rng.integers(0, k, k), minlength=k) for _ in range(draws)])
        tracts_in = pd.Series(
            self.popden[self.keep & (self.geoid != "")], index=self.geoid[self.keep & (self.geoid != "")]
        )
        cut = tracts_in[~tracts_in.index.duplicated()].quantile([1 / 3, 2 / 3]).to_numpy()
        p = self.popden
        self.dens = np.where(np.isnan(p), "?", np.where(p <= cut[0], "rural", np.where(p <= cut[1], "mid", "dense")))

    # ---- copied from vulnerability() ---------------------------------------------------------------------------
    def build(self, vals, strata, lo, hi, rows):
        w = self.w
        o = np.flatnonzero(np.isfinite(vals) & rows)
        o = o[np.argsort(vals[o], kind="stable")]
        wo, lo_, hi_, cells = w[o], lo[o], hi[o], []
        names, inv = np.unique(strata[o], return_inverse=True)
        by = np.argsort(inv, kind="stable")
        edges = np.searchsorted(inv[by], np.arange(len(names) + 1))
        for i in range(len(names)):
            m = by[edges[i] : edges[i + 1]]
            a, b = m[lo_[m]], m[hi_[m]]
            if wo[a].sum() >= 5 and wo[b].sum() >= 5:
                cells.append((a, b, wo[m].sum()))
        return vals[o], wo, o, cells

    @staticmethod
    def diff(b, mu=None, cl=None):
        xs, wo, o, cells = b
        ws = wo if mu is None else wo * mu[cl[o]]
        num = den = 0.0
        for a, h, km in cells:
            if ws[a].sum() > 0 and ws[h].sum() > 0:
                x, y = epr._sorted_wmedian(xs[a], ws[a]), epr._sorted_wmedian(xs[h], ws[h])
                num, den = num + km * (y - x), den + km
        return num / den if den else np.nan

    def level(self, vals, sel):
        keep, w, eco = self.keep, self.w, self.eco
        o = np.flatnonzero(np.isfinite(vals) & keep)
        o = o[np.argsort(vals[o], kind="stable")]
        xs, wo, st = vals[o], w[o], eco[o]
        cells = [(np.flatnonzero((st == s) & sel[o]), w[keep & (eco == s)].sum()) for s in np.unique(st)]

        def f(mu=None, cl=None):
            ws = wo if mu is None else wo * mu[cl[o]]
            num = den = 0.0
            for idx, km in cells:
                if ws[idx].sum() >= 5:
                    num, den = num + km * epr._sorted_wmedian(xs[idx], ws[idx]), den + km
            return num / den if den else np.nan

        return f

    def interval(self, f):
        """Estimate, wider 95% interval (with each), and each clustering's draws (aligned across calls)."""
        each = {}
        for name, (cl, mult) in self.clusters.items():
            boots = np.array([f(mu, cl) for mu in mult])
            lo, hi = np.nanquantile(boots, [0.025, 0.975]) if np.isfinite(boots).any() else (np.nan, np.nan)
            each[name] = (lo, hi, boots)
        return f(), self.wider(each), {n: c[2] for n, c in each.items()}

    @staticmethod
    def wider(each):
        lo, hi, _ = max(each.values(), key=lambda c: c[1] - c[0] if np.isfinite(c[1] - c[0]) else -np.inf)
        return {
            "lo95": lo,
            "hi95": hi,
            **{f"{s}95_{n}": c[i] for n, c in each.items() for i, s in enumerate(("lo", "hi"))},
        }

    def cat(self, a, b):
        return np.char.add(np.char.add(np.asarray(a).astype(str), "|"), np.asarray(b).astype(str))


def slope_rows(points: list, draws: list, label: dict) -> dict:
    """Least-squares slope per class step of `points` (estimates) with its interval from aligned draws."""
    xs = np.arange(1, len(points) + 1, dtype=float)

    def sl(ys):
        ys = np.asarray(ys, float)
        ok = np.isfinite(ys)
        return np.polyfit(xs[ok], ys[ok], 1)[0] if ok.sum() >= 3 else np.nan

    each = {}
    for name in draws[0]:
        mat = np.column_stack([d[name] for d in draws])
        boots = np.array([sl(r) for r in mat])
        each[name] = (*np.nanquantile(boots, [0.025, 0.975]), boots)
    return {**label, "estimate": sl(points), **Base.wider(each)}


def class_tests(B: Base, x: np.ndarray, units: np.ndarray, name: str, label: str, out_prefix: str):
    """Quintiles of x over distinct units holding measured segments; lowest class vs highest; profile; levels."""
    ok = B.keep & np.isfinite(x) & (units != "")
    u = pd.Series(x[ok], index=units[ok])
    u = u[~u.index.duplicated()]
    q = u.quantile(np.arange(1, K) / K).to_numpy()
    bins = np.where(np.isfinite(x) & (units != ""), np.digitize(x, q), -1)  # 0 = lowest class
    edges = pd.DataFrame(
        {
            "measure": label,
            "class": np.arange(1, K + 1),
            "from": np.r_[u.min(), q],
            "to": np.r_[q, u.max()],
            "units": [int(((np.digitize(u.to_numpy(), q)) == j).sum()) for j in range(K)],
            "km": [B.w[B.keep & (bins == j)].sum() for j in range(K)],
            "segments": [int((B.keep & (bins == j)).sum()) for j in range(K)],
        }
    )
    low, high = bins == 0, bins == K - 1
    keep, eco, codes = B.keep, B.eco, B.codes
    comps = {
        "no strata": (np.full(len(x), "Texas"), keep),
        "same ecoregion": (eco, keep),
        "same pipeline system and ecoregion": (B.cat(eco, codes), keep),
        "same ecoregion and density (rural/mid/dense tracts)": (B.cat(eco, B.dens), keep),
        "same ecoregion, without the five metro cores": (eco, keep & ~np.isin(B.county, epr.METRO_CORES)),
        "same ecoregion, rural tracts only": (eco, keep & (B.dens == "rural")),
    }
    if name != "EP_POV150":
        pq = pd.Series(B.pov[ok], index=units[ok])
        pq = np.nanquantile(pq[~pq.index.duplicated()].to_numpy(), [0.25, 0.5, 0.75])
        pov4 = np.where(np.isfinite(B.pov), np.digitize(B.pov, pq), -1)
        comps["same pipeline system, ecoregion and poverty quarter"] = (
            B.cat(B.cat(eco, codes), pov4),
            keep & (pov4 >= 0),
        )
    tests = []
    for cname, (strata, rows) in comps.items():
        b = B.build(B.pct, strata, high, low, rows)  # diff = median(low class) - median(high class)
        est, ci, _ = B.interval(lambda mu=None, cl=None, b=b: B.diff(b, mu, cl))
        tests.append(
            {
                "variable": name,
                "measure": label,
                "comparison": f"class 1 minus class {K}, {cname}",
                "estimate": est,
                **ci,
                "strata": len(b[3]),
                "km": sum(c[2] for c in b[3]),
            }
        )
        print(f"    {label}: {cname}: {est:+.2f} [{ci['lo95']:+.2f}, {ci['hi95']:+.2f}]", flush=True)
    # profile within the same pipeline system and ecoregion: each class against the highest class
    prof, prof_draws = [], []
    strata = B.cat(eco, codes)
    for j in range(K - 1):
        b = B.build(B.pct, strata, high, bins == j, keep)
        est, ci, each = B.interval(lambda mu=None, cl=None, b=b: B.diff(b, mu, cl))
        prof.append(
            {
                "variable": name,
                "measure": label,
                "class": j + 1,
                "minus_class": K,
                "estimate": est,
                **ci,
                "strata": len(b[3]),
                "km": sum(c[2] for c in b[3]),
            }
        )
        prof_draws.append(each)
    zero = {n: np.zeros(len(B.clusters[n][1])) for n in B.clusters}
    tests.append(
        slope_rows(
            [p["estimate"] for p in prof] + [0.0],
            prof_draws + [zero],
            {
                "variable": name,
                "measure": label,
                "comparison": "gradient per class step (class 1 to 5), same pipeline system and ecoregion",
                "strata": np.nan,
                "km": np.nan,
            },
        )
    )
    # levels
    levels, lev_draws = [], []
    for j in range(K):
        est, ci, each = B.interval(B.level(B.pct, bins == j))
        levels.append({"variable": name, "measure": label, "class": j + 1, "pct_less": est, **ci})
        lev_draws.append(each)
    tests.append(
        slope_rows(
            [lv["pct_less"] for lv in levels],
            lev_draws,
            {
                "variable": name,
                "measure": label,
                "comparison": "gradient per class step of the levels, same ecoregion (standardized)",
                "strata": np.nan,
                "km": np.nan,
            },
        )
    )
    for t in tests[-2:]:
        print(f"    {label}: {t['comparison']}: {t['estimate']:+.3f} [{t['lo95']:+.3f}, {t['hi95']:+.3f}]", flush=True)
    pd.DataFrame(tests).to_csv(OUT / f"{out_prefix}_tests.csv", index=False)
    pd.DataFrame(prof).to_csv(OUT / f"{out_prefix}_profile.csv", index=False)
    pd.DataFrame(levels).to_csv(OUT / f"{out_prefix}_levels.csv", index=False)
    edges.to_csv(OUT / f"{out_prefix}_classes.csv", index=False)


def beside_vs_nearby(B: Base, draws: int):
    """Land value per acre: parcels the line crosses vs parcels in the same segments' comparison rings (no measured
    line crosses them). Each parcel once. Cells: county x size class; in each cell the difference of median
    log(value per acre), crossed minus nearby, both sides 5 parcels or more; averaged with the crossed parcels as
    weights; shown as a percent (exp - 1). Intervals: whole pipeline systems and 25 km blocks of the segment each
    parcel was first found with, the wider of the two."""
    vals = parcel_values()
    seg_ix = pd.Series(np.arange(len(B.seg)), index=B.seg.to_numpy())
    rows = []
    for side in ("crossed", "nearby"):
        df = per_acre(pd.read_parquet(OUT / f"parcels_{side}.parquet"), vals)
        df = df[df["segment_id"].map(seg_ix).notna()]
        df = df.sort_values("segment_id").drop_duplicates("pfid")
        rows.append(df.assign(side=side))
    p = pd.concat(rows, ignore_index=True)
    p = p.drop_duplicates("pfid", keep="first")  # crossed first: a parcel in both sets counts as crossed
    p["size"] = pd.cut(p["acres"], SIZE_EDGES, right=False, labels=["<1", "1-5", "5-20", "20-100", "100-500", "500+"])
    p["size_fine"] = np.floor(np.log2(p["acres"].where(p["acres"] >= 0.01)) * 2)  # half-doubling size bins
    out = []
    variants = [
        ("land_per_acre", "size", "crossed minus nearby, same county and size class"),
        ("mkt_per_acre", "size", "crossed minus nearby, same county and size class"),
        ("land_per_acre", "size_fine", "crossed minus nearby, same county and fine size class (x1.41 bins)"),
        ("land_per_acre", "size_5plus", "crossed minus nearby, same county and size class, parcels of 5+ acres"),
    ]
    p["size_5plus"] = p["size"].where(p["acres"] >= 5)
    for measure, sizecol, cname in variants:
        q = p[np.isfinite(p[measure]) & p[sizecol].notna()].copy()
        ii = q["segment_id"].map(seg_ix).to_numpy(int)
        y = np.log(q[measure].to_numpy(float))
        cell = (q["county"] + "|" + q[sizecol].astype(str)).to_numpy()
        crossed = (q["side"] == "crossed").to_numpy()
        names, inv = np.unique(cell, return_inverse=True)
        groups = [np.flatnonzero(inv == k) for k in range(len(names))]
        cells = [(g[crossed[g]], g[~crossed[g]]) for g in groups]
        cells = [
            (a[np.argsort(y[a], kind="stable")], b[np.argsort(y[b], kind="stable")])
            for a, b in cells
            if len(a) >= 5 and len(b) >= 5
        ]

        def f(mu=None, cl=None, cells=cells, y=y, ii=ii):
            num = den = 0.0
            for a, b in cells:
                if mu is None:
                    wa, wb = np.ones(len(a)), np.ones(len(b))
                else:
                    wa, wb = mu[cl[ii[a]]].astype(float), mu[cl[ii[b]]].astype(float)
                if wa.sum() == 0 or wb.sum() == 0:
                    continue
                da = epr._sorted_wmedian(y[a], wa)
                db = epr._sorted_wmedian(y[b], wb)
                num, den = num + wa.sum() * (da - db), den + wa.sum()
            return num / den if den else np.nan

        est, ci, _ = B.interval(f)
        pctf = lambda v: 100 * (np.exp(v) - 1)  # noqa: E731
        out.append(
            {
                "measure": measure,
                "comparison": cname,
                "estimate_pct": pctf(est),
                "lo95_pct": pctf(ci["lo95"]),
                "hi95_pct": pctf(ci["hi95"]),
                "lo95_systems_pct": pctf(ci["lo95_systems"]),
                "hi95_systems_pct": pctf(ci["hi95_systems"]),
                "lo95_blocks_pct": pctf(ci["lo95_blocks"]),
                "hi95_blocks_pct": pctf(ci["hi95_blocks"]),
                "cells": len(cells),
                "parcels_crossed": int(sum(len(a) for a, _ in cells)),
                "parcels_nearby": int(sum(len(b) for _, b in cells)),
                "median_crossed": float(np.exp(np.median(y[crossed]))),
                "median_nearby": float(np.exp(np.median(y[~crossed]))),
            }
        )
        print(
            f"    beside vs nearby {measure}: {out[-1]['estimate_pct']:+.1f}% [{out[-1]['lo95_pct']:+.1f}, {out[-1]['hi95_pct']:+.1f}]",
            flush=True,
        )
    pd.DataFrame(out).to_csv(OUT / "land_beside_vs_nearby.csv", index=False)
    cov = p.groupby("side").agg(
        parcels=("pfid", "size"), with_land_value=("land_per_acre", lambda s: int(s.notna().sum()))
    )
    cov.to_csv(OUT / "land_beside_vs_nearby_coverage.csv")
    size_tab = (
        p.groupby(["side", "size"], observed=True)
        .agg(parcels=("pfid", "size"), median_land_per_acre=("land_per_acre", "median"))
        .reset_index()
    )
    size_tab.to_csv(OUT / "land_beside_vs_nearby_by_size.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    if a.only == "figure":
        return people_figure()
    B = Base(a.draws)
    print(
        f"base ready: {int(B.keep.sum()):,} segments, {B.w[B.keep].sum():,.0f} km, baseline {B.base:.3f}, "
        f"blocks {B.block_km} km",
        flush=True,
    )
    if a.only in ("", "income"):
        inc = acs_table("B19013")
        x = pd.Series(B.geoid).map(inc).to_numpy(float)
        class_tests(B, x, B.geoid, "B19013", "Median household income (tract)", "income")
    if a.only in ("", "homevalue"):
        hv = acs_table("B25077")
        x = pd.Series(B.geoid).map(hv).to_numpy(float)
        class_tests(B, x, B.geoid, "B25077", "Median home value (tract)", "homevalue")
    if a.only in ("", "land"):
        mid = per_acre(pd.read_parquet(OUT / "parcels_mid.parquet"), parcel_values())
        mid = mid.set_index("segment_id")
        x = B.seg.map(mid["land_per_acre"]).to_numpy(float)
        units = B.seg.map(mid["pfid"]).fillna(-1).astype(np.int64).astype(str).replace("-1", "").to_numpy(str)
        class_tests(B, x, units, "land_per_acre", "Land value per acre (parcel at the midpoint)", "landvalue")
        pd.DataFrame({"segment_id": B.seg, "land_per_acre": x}).to_parquet(
            OUT / "segment_land_value.parquet", index=False
        )
    if a.only in ("", "beside"):
        beside_vs_nearby(B, a.draws)
    if a.only in ("", "flood"):
        flood_test(B)
    if a.only in ("", "sites"):
        sites_test(B)


def sites_test(B: Base):
    """Share of segments with any home (0.5+) or 10+ homes within 250 m, or a school within 1 km: lasting hot spots
    (hot_most) and new hot spots against the other segments the hot spot test covered. Counts segments (not km), as
    sites_summary.csv does; the interval resamples whole systems or 25 km blocks (wider of the two)."""
    h = pd.read_csv(OUT / "sites_hot_spots.csv").set_index("segment_id")
    idx = B.seg.map(pd.Series(np.arange(len(h)), index=h.index)).to_numpy(float)
    ok = np.isfinite(idx)
    hh = h.iloc[idx[ok].astype(int)]
    rows = []
    for grp in ("hot_most", "hot_new"):
        g = hh[grp].to_numpy(bool)
        for name, ind in [
            ("any home within 250 m", hh["homes"].to_numpy() >= 0.5),
            ("10+ homes within 250 m", hh["homes"].to_numpy() >= 10),
            ("school within 1 km", hh["school_within_1km"].to_numpy() > 0),
        ]:

            def share(wt, sel):
                return 100 * (wt * ind * sel).sum() / (wt * sel).sum()

            def f(mu=None, cl=None):
                wt = np.ones(len(g)) if mu is None else mu[cl[ok]].astype(float)
                return share(wt, g) - share(wt, ~g)

            est, ci, _ = B.interval(f)
            one = np.ones(len(g))
            rows.append(
                {
                    "group": "lasting hot spots" if grp == "hot_most" else "new hot spots 2026",
                    "measure": name,
                    "share_hot": share(one, g),
                    "share_other": share(one, ~g),
                    "n_hot": int(g.sum()),
                    "n_other": int((~g).sum()),
                    "difference_points": est,
                    **ci,
                }
            )
    o = pd.DataFrame(rows)
    o.to_csv(OUT / "sites_tests.csv", index=False)
    print(o.round(2).to_string(), flush=True)


def flood_test(B: Base):
    """Segments whose midpoint is in FEMA's 1% annual chance zone (sfha or floodway) against segments in minimal-hazard
    zone X, like with like. + = less green beside the pipe in the flood zone. Also km of corridor ground by class."""
    f = pd.read_parquet(OUT / "segment_flood.parquet").set_index("segment_id")["cls"]
    cls = B.seg.map(f).fillna("none").to_numpy(str)
    wet, dry = np.isin(cls, ["sfha", "fw"]), cls == "min"
    rows = []
    for cname, strata in [
        ("no strata", np.full(len(cls), "Texas")),
        ("same ecoregion", B.eco),
        ("same pipeline system and ecoregion", B.cat(B.eco, B.codes)),
        ("same pipeline system, ecoregion and density", B.cat(B.cat(B.eco, B.codes), B.dens)),
    ]:
        b = B.build(B.pct, strata, dry, wet, B.keep)
        est, ci, _ = B.interval(lambda mu=None, cl=None, b=b: B.diff(b, mu, cl))
        rows.append(
            {
                "comparison": f"1% flood zone minus minimal-hazard zone X, {cname}",
                "estimate": est,
                **ci,
                "strata": len(b[3]),
                "km": sum(c[2] for c in b[3]),
            }
        )
        print(f"    flood: {cname}: {est:+.2f} [{ci['lo95']:+.2f}, {ci['hi95']:+.2f}]", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "flood_tests.csv", index=False)
    km = (
        pd.DataFrame({"cls": cls[B.keep], "km": B.w[B.keep]})
        .groupby("cls")
        .agg(km=("km", "sum"), segments=("km", "size"))
    )
    km["share_of_km"] = km["km"] / km["km"].sum()
    km.to_csv(OUT / "flood_km.csv")


def people_figure():
    """StoryMap fig10 and fig11, phone sizing (Nov 20 review): 8 x 6 in at 200 dpi, titles 23 pt, labels 16 pt, smallest
    text 15 pt. fig10: each income fifth against the richest fifth, same pipeline system and ecoregion
    (income_profile.csv, income_classes.csv). Story theme copied from storymap_2026/figures/make_figures.py."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties

    INK, MUTED, GRID, PAGE = "#1C1917", "#4A4542", "#e4e1db", "#FAF9F6"
    TITLE, LAB, SMALL, PADX, FW, FH = 23, 16, 15, 0.03, 8, 6
    plt.rcParams.update(
        {
            "font.family": "Segoe UI",
            "font.size": 11,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.edgecolor": GRID,
            "savefig.dpi": 200,
            "figure.facecolor": PAGE,
            "axes.facecolor": PAGE,
            "savefig.facecolor": PAGE,
            "text.parse_math": False,
        }
    )

    def tw(fig, s, size, weight="normal"):  # width of one line, inches
        fp = FontProperties(family="Segoe UI", size=size, weight=weight)
        return fig.canvas.get_renderer().get_text_width_height_descent(s, fp, False)[0] / fig.dpi

    def wrap_to(fig, text, size, width_in, weight="normal"):  # greedy word wrap by measured width; "\n" kept
        out = []
        for para in text.split("\n"):
            line = ""
            for word in para.split(" "):
                t = (line + " " + word).strip()
                if line and tw(fig, t, size, weight) > width_in * 0.97:
                    out.append(line)
                    line = word
                else:
                    line = t
            out.append(line)
        return "\n".join(out)

    def y0(fig, t):
        return t.get_window_extent(fig.canvas.get_renderer()).y0 / fig.bbox.height

    def head(fig, title, sub):
        w = FW * (1 - 2 * PADX)
        t = fig.text(
            PADX,
            0.985,
            wrap_to(fig, title, TITLE, w, "bold"),
            fontsize=TITLE,
            fontweight="bold",
            va="top",
            linespacing=1.15,
        )
        s = fig.text(
            PADX,
            y0(fig, t) - 0.012,
            wrap_to(fig, sub, SMALL, w),
            fontsize=SMALL,
            color=MUTED,
            va="top",
            linespacing=1.25,
        )
        return y0(fig, s) - 0.012

    def foot(fig, text, size=SMALL, color=MUTED):
        t = fig.text(
            PADX,
            0.012,
            wrap_to(fig, text, size, FW * (1 - 2 * PADX)),
            fontsize=size,
            color=color,
            va="bottom",
            linespacing=1.25,
        )
        return t.get_window_extent(fig.canvas.get_renderer()).y1 / fig.bbox.height + 0.01

    def panel(fig, title, sub, note, xlabel, left_in):
        """Header, footnote and x label placed from the figure edges; returns the axes between them."""
        top = head(fig, title, sub)
        nb = foot(fig, note)
        xl = fig.text(
            PADX,
            nb,
            wrap_to(fig, xlabel, LAB, FW * (1 - 2 * PADX)),
            fontsize=LAB,
            color=INK,
            va="bottom",
            linespacing=1.2,
        )
        bot = xl.get_window_extent(fig.canvas.get_renderer()).y1 / fig.bbox.height + 0.058
        return fig.add_axes([left_in / FW, bot, (FW - left_in - 0.15) / FW, top - 0.01 - bot])

    def style(ax):
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="y", length=0, labelsize=LAB)
        ax.tick_params(axis="x", labelsize=LAB)

    def above_dot(ax, x, y, text):  # value label just above its dot, centred
        ax.annotate(
            text, (x, y), xytext=(0, 9), textcoords="offset points", ha="center", va="bottom", fontsize=LAB, color=INK
        )

    pr = pd.read_csv(OUT / "income_profile.csv").sort_values("class")
    cl = pd.read_csv(OUT / "income_classes.csv").set_index("class")
    names = {1: "Lowest income fifth", 2: "Second fifth", 3: "Middle fifth", 4: "Fourth fifth"}
    lab = [names[c] + "\n" + f"${cl.at[c, 'from']:,.0f} to ${cl.at[c, 'to']:,.0f}" for c in pr["class"]]
    lab[0] = names[1] + "\n" + f"under ${cl.at[1, 'to']:,.0f}"
    fig = plt.figure(figsize=(FW, FH))
    left = max(tw(fig, ln, LAB) for s in lab for ln in s.split("\n")) + 0.3
    ax = panel(
        fig,
        "The gap is smallest in the richest neighborhoods",
        "Census tracts in fifths by median household income (ACS 2018-2022), compared within the same "
        "pipeline system and ecoregion, springs 2018-2026.",
        "An association, not a cause. Tract values describe everyone in a tract, not the people right beside the pipe.",
        "Points of % less green beside the pipe, compared with the richest fifth (dot) and 95% interval (bar)",
        left,
    )
    y = np.arange(len(pr))[::-1]
    ax.hlines(y, pr["lo95"], pr["hi95"], color="#D96B52", lw=4)
    ax.plot(pr["estimate"], y, "o", color="#b2182b", ms=9, mec="white", mew=1.5)
    for yi, v in zip(y, pr["estimate"]):
        above_dot(ax, v, yi, f"+{v:.1f}")
    ax.axvline(0, color=MUTED, lw=1.2)
    ax.text(
        0.06,
        len(pr) + 0.3,
        f"Richest fifth\n(${cl.at[5, 'from']:,.0f} and up) = 0",
        color=MUTED,
        fontsize=SMALL,
        va="top",
    )
    ax.set_yticks(y, lab)
    ax.set_ylim(-0.6, len(pr) + 0.35)
    ax.set_xlim(-0.15, 3.1)
    style(ax)
    out = config.PUBLISH / "storymap_2026" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "fig10_people_income.png")
    plt.close(fig)
    print("wrote", out / "fig10_people_income.png", flush=True)

    # fig11: land a measured line crosses against land in the comparison ring (land_beside_vs_nearby.csv)
    b = pd.read_csv(OUT / "land_beside_vs_nearby.csv")
    b = b[b["measure"] == "land_per_acre"].reset_index(drop=True)
    names = {
        "crossed minus nearby, same county and size class": "Same county and parcel size (6 size classes)",
        "crossed minus nearby, same county and fine size class (x1.41 bins)": "Same county, finer size classes (each about 1.4 times the last)",
        "crossed minus nearby, same county and size class, parcels of 5+ acres": "Same county and size, parcels of 5 acres or more",
    }
    LEFT = 3.0
    fig = plt.figure(figsize=(FW, FH))
    b["label"] = b["comparison"].map(names).map(lambda s: wrap_to(fig, s, LAB, LEFT - 0.3))
    ax = panel(
        fig,
        "Land a pipeline crosses is appraised lower than similar land nearby",
        "Parcels a measured pipeline crosses against parcels 500-1,000 m away with no pipeline within "
        "500 m. County appraisal values, TxGIO StratMap Land Parcels 2026.",
        "An association, not a cause: pipelines may have been routed across cheaper land. "
        "37 counties, including Harris, Dallas and Bexar, publish no land values.",
        "% difference in typical land value per acre, crossed parcels against nearby (dot) and 95% interval (bar)",
        LEFT,
    )
    y = np.arange(len(b))[::-1]
    ax.hlines(y, b["lo95_pct"], b["hi95_pct"], color="#D96B52", lw=4)
    ax.plot(b["estimate_pct"], y, "o", color="#b2182b", ms=9, mec="white", mew=1.5)
    for yi, v in zip(y, b["estimate_pct"]):
        above_dot(ax, v, yi, f"{v:.1f}%")
    ax.axvline(0, color=MUTED, lw=1.2)
    ax.text(-0.5, -0.5, "Same as nearby land = 0", color=MUTED, fontsize=SMALL, ha="right", va="center")
    ax.set_yticks(y, b["label"])
    ax.set_ylim(-0.8, len(b) - 0.3)
    ax.set_xlim(-25, 2)
    style(ax)
    fig.savefig(out / "fig11_land_value.png")
    plt.close(fig)
    print("wrote", out / "fig11_land_value.png", flush=True)


if __name__ == "__main__":
    main()
