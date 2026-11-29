"""Is the data on disk biasing the results? (exploratory, Oct 25, 2026): the holes in the Landsat springs, which pipe is
measured, what reweighting to the whole network does to four results, and the drop-outs inside the measured half.

REBUILT Nov 27, 2026 from the code in outputs/results/exploration_2026-10-25/run_log_H.txt (its step 1, step 2 and step 3;
step 0, a look at what the GeoPackages hold, only printed and is not rebuilt); exploratory, does not decide H1-H5. The
logic is the logged one; nothing was improved. Point estimates only, as in the log (no bootstrap). The log's inline code
piped its printed output into the log; here the same lines go to <out>/run_log_h_rebuild.txt (common/provenance.py).
In the log, step 1 wrote its table to a scratch folder and the table was moved into the results folder afterwards
(H_all_segments.parquet); here it is written into --out and step 2 reads it from there.

What it asks
  1. step1_all_segments: every segment of the network (all 11 GeoPackages, 1,235,524 segments, 577,763 km), its
     attributes and its midpoint's 2022 census tract with the SVI 2022 poverty and age 65+ values.
  2. step2_checks:
     Check 1  holes: share of each ecoregion's comparison km measured in each spring 2008-2026; a cell is a hole when it is
              under 0.8 of the median of the neighbouring springs (+-2, same sensor).                       -> H_holes.csv
     Check 2  which pipe is measured: km shares of the measured half against the whole network, by ecoregion,
              commodity, service, status, top-10 operators, poverty quarter and age quarter.          -> H_representation.csv
     Check 3  reweighting the measured half to the whole network (by ecoregion x poverty quarter, or by ecoregion x
              commodity): (a) the statewide % less green per km of corridor ground, (b) the poverty top-minus-bottom
              quarter gap in the same ecoregion and in the same system and ecoregion (the stated test), (c) HVL minus other
              lines in the same ecoregion and land cover.                                                -> H_reweighted.csv
     Check 4  drop-outs inside the measured half (no tract, SVI -999, fails the 20-pixel rule).            -> H_dropouts.csv
  3. step3_holes_and_trends (printed only): the 2012 and 2015 holes by poverty quarter, the 2008-2017 vulnerability trend
     per decade with and without 2012 and 2015, the rule-1 strips by spring.

Inputs (all through common.config)
  the statewide zone files' segments layers (zones/statewide), data/svi/Texas.csv and tl_2022_48_tract.zip,
  results/every_pipeline_record/segment_spring.parquet and strips.csv (through every_pipeline_record.load() and
  ecoregion_bootstrap.data()), headline_D50/sharing.csv (ecoregion_bootstrap.sharing()), results/map_conversion/
  by_region_spring.csv (on_s2_scale), results/exploration_2026-10-12/3_segment_class.parquet, results/vulnerability/
  by_spring.csv.
  The stale-cache guard: every_pipeline_record.load() silently rebuilds segment_spring.parquet when it is not "fresh". The
  script checks every_pipeline_record.fresh() first and stops, never rebuilding it, and it stops if sharing.csv is missing.

Outputs, in the folder named by --out (the 5 saved H_ files, plus run_log_h_rebuild.txt and provenance_h.json):
  H_all_segments.parquet, H_holes.csv, H_representation.csv, H_reweighted.csv, H_dropouts.csv.

Usage: python analysis/exploration/h_data_bias_check.py [--out FOLDER] [--steps NAME [NAME ...]]
The default folder is results/exploration_2026-10-25, the saved result; the script refuses to write there while the saved
run_log_H.txt is in it (the saved results are never overwritten by accident): name another folder with --out, or pass
--overwrite-saved on purpose. --steps runs only the named steps (step 2 reads the table step 1 wrote into --out).
Seeds: none (no random numbers).
Run time: about 3 minutes; peak memory a few GB (the 1.2 million-segment table and the segment-by-spring matrices).
Note: the quarter cutoffs of step 2 are the quarters of poverty and age over the tracts that hold a measured segment with a
% less green (12.0, 21.1, 32.05 for poverty). Step 3 writes the poverty cutoffs in by hand, as the log did.
"""

import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pyogrio

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import ecoregion_bootstrap as eb  # noqa: E402
import every_pipeline_record as epr  # noqa: E402
from common import config as cfg  # noqa: E402
from common.provenance import logged_run  # noqa: E402
from common.stats import wmedian  # noqa: E402

SAVED = "exploration_2026-10-25"
S, R, P = cfg.S, cfg.R, cfg.P
SVI = P / "data" / "svi"


# ---------------------------------------------------------------------------------------------------------- step 1
def step1_all_segments(OUT):
    """step 1: every segment of the network (all 11 GeoPackages), its attributes and its midpoint's 2022 tract + SVI 2022."""
    import geopandas as gpd

    t0 = time.time()
    cols = [
        "segment_id",
        "line_uid",
        "ecoregion",
        "piece_m",
        "has_zones",
        "has_comparison",
        "dup_geometry",
        "commodity_group",
        "service",
        "status",
        "OPER_NM",
        "T4PERMIT",
    ]
    parts = [pyogrio.read_dataframe(f, layer="segments", columns=cols) for f in sorted(S.glob("[0-9][0-9]_*.gpkg"))]
    g = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), geometry="geometry", crs=parts[0].crs)
    print("features", len(g), "unique segment_id", g.segment_id.nunique(), "km", round(g.piece_m.sum() / 1000))
    print("dup_geometry values", g.dup_geometry.value_counts(dropna=False).to_dict())
    g = g.drop_duplicates("segment_id")
    g["geometry"] = g.geometry.representative_point()  # same midpoint rule as every_pipeline_record._tracts
    vc = ["EP_POV150", "EP_AGE65"]
    svi = pd.read_csv(SVI / "Texas.csv", dtype={"FIPS": str}, usecols=["FIPS"] + vc)
    svi["GEOID"] = svi["FIPS"].str.zfill(11)
    for c in vc:
        svi[c + "_raw"] = svi[c]
        svi[c] = svi[c].where(svi[c] >= 0)
    tr = gpd.read_file(f"zip://{SVI / 'tl_2022_48_tract.zip'}").to_crs(g.crs)[["GEOID", "geometry"]]
    j = gpd.sjoin(g[["segment_id", "geometry"]], tr, predicate="within", how="left").drop_duplicates("segment_id")
    a = pd.DataFrame(g.drop(columns="geometry")).merge(j[["segment_id", "GEOID"]], on="segment_id", how="left")
    a = a.merge(svi[["GEOID"] + vc + [c + "_raw" for c in vc]], on="GEOID", how="left")
    a.to_parquet(OUT / "H_all_segments.parquet", index=False)
    print(
        "rows",
        len(a),
        "no tract",
        int(a.GEOID.isna().sum()),
        "tract but no SVI row",
        int((a.GEOID.notna() & a.EP_POV150_raw.isna()).sum()),
    )
    print("km by has_comparison", (a.groupby("has_comparison").piece_m.sum() / 1000).round(0).to_dict())
    print(
        "km by dup_geometry x has_comparison",
        (a.groupby(["dup_geometry", "has_comparison"]).piece_m.sum() / 1000).round(0).to_dict(),
    )
    print("short pieces (<1000 m) km", round(a.loc[a.piece_m < 999.5, "piece_m"].sum() / 1000))
    print(f"{time.time() - t0:.0f} s")


# ---------------------------------------------------------------------------------------------------------- step 2
def step2_checks(OUT):
    """step 2: checks 1-4. Point estimates only (no bootstrap intervals)."""
    warnings.simplefilter("ignore")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.max_rows", 300)
    A = pd.read_parquet(OUT / "H_all_segments.parquet")
    A["km"] = A.piece_m / 1000
    A["cmd"] = A.commodity_group.map(
        {"Highly volatile liquid": "HVL", "Natural gas": "gas", "Crude oil": "crude"}
    ).fillna("other")
    d = epr.load()
    e = eb.data().set_index("segment_id")
    sh = eb.sharing().set_index("segment_id")
    seg = d["segment_id"]
    ground_e = e["piece_m"] / sh["n_census"].reindex(e.index).fillna(1)
    base = wmedian(e["comp"].to_numpy(float), ground_e.to_numpy(float))
    w = (d["piece_m"] / seg.map(sh["n_census"]).fillna(1)).to_numpy(float) / 1000
    pct = (-100 * seg.map(e["gap"]) / base).to_numpy(float)
    eco = d["ecoregion"].fillna("").to_numpy(str)
    Ai = A.set_index("segment_id")
    geoid = seg.map(Ai["GEOID"]).fillna("").to_numpy(str)
    keep = (w > 0) & (eco != "") & (geoid != "")
    print("baseline", round(base, 4), "measured segments", len(d))

    # ---------- quarters, as vulnerability(): over tracts that hold measured segments with a % less green
    Q = {}
    for v in ["EP_POV150", "EP_AGE65"]:
        x = seg.map(Ai[v]).to_numpy(float)
        tr = pd.DataFrame({"GEOID": geoid, v: x})[keep & np.isfinite(pct)].drop_duplicates("GEOID")
        Q[v] = tr[v].quantile([0.25, 0.5, 0.75]).to_numpy()
        print(v, "cutoffs", Q[v].round(2), "tracts", len(tr))

    def quarter(x, q):
        b = np.where(np.isfinite(x), np.digitize(x, q) + 1, 0)  # 1..4 as dose_response (digitize); 0 = no value
        return np.where(b == 0, "none", "Q" + b.astype(str))

    for v, nm in [("EP_POV150", "pov_q"), ("EP_AGE65", "age_q")]:
        A[nm] = quarter(A[v].to_numpy(float), Q[v])
        A.loc[A.GEOID.isna(), nm] = "no tract"

    # ================= CHECK 1: holes per spring x ecoregion =================
    m = epr.on_s2_scale(d)
    km_seg = d["piece_m"].to_numpy(float) / 1000
    rows = []
    for j, y in enumerate(epr.YEARS):
        ok = np.isfinite(m[:, j])
        for s in sorted(set(eco)):
            sel = ok & (eco == s)
            rows.append(
                {
                    "spring": int(y),
                    "sensor": "Landsat" if y < 2018 else "Sentinel-2",
                    "ecoregion": s,
                    "segments": int(sel.sum()),
                    "km": km_seg[sel].sum(),
                    "share_of_comparison_km": km_seg[sel].sum() / km_seg[eco == s].sum(),
                }
            )
    H1 = pd.DataFrame(rows)

    def nb(g):
        g = g.sort_values("spring").copy()
        out = []
        for i, r in g.iterrows():
            n = g[(abs(g.spring - r.spring) <= 2) & (g.spring != r.spring) & (g.sensor == r.sensor)]
            out.append(r.km / n.km.median() if len(n) else np.nan)
        g["ratio_to_neighbours"] = out
        return g

    H1 = pd.concat([nb(g) for _, g in H1.groupby("ecoregion")])
    H1["hole"] = H1.ratio_to_neighbours < 0.8
    H1.to_csv(OUT / "H_holes.csv", index=False)
    print("\nCHECK 1: share of each ecoregion comparison km measured, by spring (rows) x ecoregion (cols)")
    print(
        H1.pivot(index="spring", columns="ecoregion", values="share_of_comparison_km")
        .round(2)
        .rename(columns=lambda c: c[:12])
        .to_string()
    )
    print("statewide segments/km by spring:\n", H1.groupby("spring")[["segments", "km"]].sum().round(0).T.to_string())
    print(
        "cells with ratio to neighbouring springs (+-2, same sensor) < 0.8:\n",
        H1[H1.hole][["spring", "ecoregion", "segments", "km", "share_of_comparison_km", "ratio_to_neighbours"]]
        .round(3)
        .to_string(),
    )
    print(
        "lowest 10 cells by share:\n",
        H1.nsmallest(10, "share_of_comparison_km")[
            ["spring", "ecoregion", "segments", "share_of_comparison_km", "ratio_to_neighbours"]
        ]
        .round(3)
        .to_string(),
    )

    # ================= CHECK 2: measured vs full network km shares =================
    A["meas"] = A.has_comparison.astype(bool)
    top10 = A.groupby("OPER_NM").km.sum().nlargest(10).index
    A["oper10"] = np.where(A.OPER_NM.isin(top10), A.OPER_NM.astype(str).str.strip(), "(all other operators)")
    A["svc_status"] = A.service.fillna("?") + " / " + A.status.fillna("?")
    H2 = []
    for dim in ["ecoregion", "cmd", "service", "status", "svc_status", "oper10", "pov_q", "age_q"]:
        g = A.groupby([dim, "meas"]).km.sum().unstack(fill_value=0)
        t = pd.DataFrame({"dimension": dim, "category": g.index, "km_full": g.sum(1), "km_measured": g[True]})
        t["share_full"] = t.km_full / t.km_full.sum()
        t["share_measured"] = t.km_measured / t.km_measured.sum()
        t["measured_over_full"] = t.share_measured / t.share_full
        t["pct_of_category_measured"] = t.km_measured / t.km_full
        H2.append(t.reset_index(drop=True))
    H2 = pd.concat(H2, ignore_index=True)
    H2.to_csv(OUT / "H_representation.csv", index=False)
    print("\nCHECK 2: km shares, measured (has_comparison) vs full network (577,763 km)")
    print(H2.assign(category=H2.category.astype(str).str[:34]).round(3).to_string())

    # ================= CHECK 3: reweighting =================
    rowsA = A.set_index("segment_id").reindex(seg)
    cmd = rowsA["cmd"].fillna("other").to_numpy(str)
    povq = rowsA["pov_q"].fillna("no tract").to_numpy(str)
    an = (w > 0) & (eco != "") & np.isfinite(pct)  # rows that carry a % less green

    def factors(cellA, cellD):
        # factor per cell = full-network share of pipe km / share of pipe km among the rows with a % less green;
        # applied to each segment's corridor-ground weight
        full = A.groupby(cellA).km.sum()
        full = full / full.sum()
        ms = pd.Series(km_seg[an]).groupby(cellD[an]).sum()
        ms = ms / ms.sum()
        f = (full / ms).reindex(ms.index).fillna(0)
        return pd.Series(cellD).map(f).fillna(0).to_numpy(float), full, ms

    def cat(*a):
        out = np.asarray(a[0]).astype(str)
        for x in a[1:]:
            out = np.char.add(np.char.add(out, "|"), np.asarray(x).astype(str))
        return out

    A["c_pov"] = cat(A.ecoregion.to_numpy(), A.pov_q.to_numpy())
    A["c_cmd"] = cat(A.ecoregion.to_numpy(), A.cmd.to_numpy())
    f_pov, fullp, msp = factors("c_pov", cat(eco, povq))
    f_cmd, fullc, msc = factors("c_cmd", cat(eco, cmd))
    print(
        "\nfull-network cells with no measured km (weight lost): eco x pov",
        round(float(fullp[~fullp.index.isin(msp.index)].sum()), 4),
        "; eco x commodity",
        round(float(fullc[~fullc.index.isin(msc.index)].sum()), 4),
    )
    print(
        "factor range eco x pov:",
        np.round(np.nanpercentile(f_pov[an], [0, 5, 50, 95, 100]), 2),
        " eco x cmd:",
        np.round(np.nanpercentile(f_cmd[an], [0, 5, 50, 95, 100]), 2),
    )
    fw = pd.DataFrame({"cell": cat(eco, povq)[an], "f": f_pov[an]}).drop_duplicates("cell").sort_values("f")
    print("eco x pov factors, extremes:\n", pd.concat([fw.head(6), fw.tail(6)]).round(2).to_string())
    fw = pd.DataFrame({"cell": cat(eco, cmd)[an], "f": f_cmd[an]}).drop_duplicates("cell").sort_values("f")
    print("eco x commodity factors, extremes:\n", pd.concat([fw.head(6), fw.tail(6)]).round(2).to_string())
    WTS = {"as is": np.ones(len(d)), "eco x poverty quarter": f_pov, "eco x commodity": f_cmd}

    # (a) headline: -wmedian(gap)/wmedian(comp) over eb.data rows, ground weights
    ok = seg.isin(e.index).to_numpy()
    gap_ = seg.map(e["gap"]).to_numpy(float)
    comp_ = seg.map(e["comp"]).to_numpy(float)
    res = []
    for k, f in WTS.items():
        ww = w * f
        s = ok & (ww > 0)
        res.append(
            {
                "statistic": "(a) statewide % less green per km of corridor ground",
                "weights": k,
                "estimate": -wmedian(gap_[s], ww[s]) / wmedian(comp_[s], ww[s]) * 100,
            }
        )

    # (b) poverty top minus bottom quarter, as vulnerability(): same ecoregion; also the stated test (system x ecoregion)
    x = seg.map(Ai["EP_POV150"]).to_numpy(float)
    q = Q["EP_POV150"]
    lo, hi = x <= q[0], x >= q[2]
    codes = epr.permit_codes(d)

    def vdiff(strata, wt, rows=keep):
        o = np.flatnonzero(np.isfinite(pct) & rows)
        o = o[np.argsort(pct[o], kind="stable")]
        xs, wo, st = pct[o], wt[o], strata[o]
        num = den = 0.0
        names, inv = np.unique(st, return_inverse=True)
        by = np.argsort(inv, kind="stable")
        edges = np.searchsorted(inv[by], np.arange(len(names) + 1))
        for i in range(len(names)):
            mm = by[edges[i] : edges[i + 1]]
            a, b = mm[lo[o][mm]], mm[hi[o][mm]]
            if wo[a].sum() >= 5 and wo[b].sum() >= 5:
                km = wo[mm].sum()
                num += km * (epr._sorted_wmedian(xs[b], wo[b]) - epr._sorted_wmedian(xs[a], wo[a]))
                den += km
        return num / den

    for k, f in WTS.items():
        res.append(
            {
                "statistic": "(b) poverty top-bottom quarter, same ecoregion",
                "weights": k,
                "estimate": vdiff(eco, w * f),
            }
        )
        res.append(
            {
                "statistic": "(b2) poverty top-bottom quarter, same system and ecoregion (stated test)",
                "weights": k,
                "estimate": vdiff(cat(eco, codes), w * f),
            }
        )

    # (c) HVL minus other within ecoregion x land cover, as run_log_D
    sc = pd.read_parquet(R / "exploration_2026-10-12" / "3_segment_class.parquet")
    sc = sc.sort_values("ring_px", ascending=False).drop_duplicates("segment_id").set_index("segment_id")
    lc = seg.map(sc["landcover"]).to_numpy(float)
    validD = (w > 0) & (eco != "") & np.isfinite(pct) & np.isfinite(lc)
    strD = cat(eco, np.where(np.isfinite(lc), lc.astype(object), "?").astype(str))
    com_raw = seg.map(Ai["commodity_group"]).fillna("?").to_numpy(str)
    G = com_raw == "Highly volatile liquid"

    def ddiff(wt):
        o = np.flatnonzero(validD)
        o = o[np.argsort(pct[o], kind="stable")]
        xs, wo, g, st = pct[o], wt[o], G[o], strD[o]
        num = den = 0.0
        names, inv = np.unique(st, return_inverse=True)
        by = np.argsort(inv, kind="stable")
        edges = np.searchsorted(inv[by], np.arange(len(names) + 1))
        for i in range(len(names)):
            mm = by[edges[i] : edges[i + 1]]
            a, b = mm[g[mm]], mm[~g[mm]]
            if wo[a].sum() >= 5 and wo[b].sum() >= 5:
                km = wo[mm].sum()
                num += km * (epr._sorted_wmedian(xs[a], wo[a]) - epr._sorted_wmedian(xs[b], wo[b]))
                den += km
        return num / den

    for k, f in WTS.items():
        res.append(
            {
                "statistic": "(c) HVL minus other lines, same ecoregion x land cover",
                "weights": k,
                "estimate": ddiff(w * f),
            }
        )
    H3 = pd.DataFrame(res)
    H3["moved_by"] = H3.estimate - H3.groupby("statistic").estimate.transform("first")
    H3.to_csv(OUT / "H_reweighted.csv", index=False)
    print("\nCHECK 3: reweighted point estimates (points of % less green)\n", H3.round(3).to_string())

    # ================= CHECK 4: drop-outs inside the measured half =================
    pov_meas = povq
    km_tot = km_seg.sum()
    notract = geoid == ""
    raw_p = seg.map(Ai["EP_POV150_raw"]).to_numpy(float)
    raw_a = seg.map(Ai["EP_AGE65_raw"]).to_numpy(float)
    m999p = (~notract) & ~(raw_p >= 0)
    m999a = (~notract) & ~(raw_a >= 0)
    fail = ~np.isfinite(pct)  # no Sentinel-2 spring passes the >= 20 matched-pixel rule
    s2 = np.column_stack([d[f"S{y}"].to_numpy(float) for y in epr.S2_YEARS])
    spring_fail = (~np.isfinite(s2) * km_seg[:, None]).sum() / (km_tot * s2.shape[1])
    ls_ = np.column_stack([d[f"L{y}"].to_numpy(float) for y in epr.LANDSAT_YEARS])
    spring_fail_l = (~np.isfinite(ls_) * km_seg[:, None]).sum() / (km_tot * ls_.shape[1])
    print("\nCHECK 4: share of measured km (296,191 km)")
    for nm, s in [
        ("no tract", notract),
        ("SVI -999 poverty", m999p),
        ("SVI -999 age 65+", m999a),
        ("no % less green (fails >=20 px rule every S2 spring)", fail),
        ("any of these", notract | m999p | m999a | fail),
    ]:
        print(f"  {nm}: {km_seg[s].sum():,.0f} km = {100 * km_seg[s].sum() / km_tot:.3f}%  ({int(s.sum())} segments)")
    print(
        f"  segment-springs failing the pixel rule: Sentinel-2 {100 * spring_fail:.2f}% of km-springs, "
        f"Landsat 2008-2017 {100 * spring_fail_l:.2f}%"
    )
    H4 = []
    for qq in ["Q1", "Q2", "Q3", "Q4", "none", "no tract"]:
        s = pov_meas == qq
        H4.append(
            {
                "poverty_quarter": qq,
                "km": km_seg[s].sum(),
                "km_no_pct_less": km_seg[s & fail].sum(),
                "share_no_pct_less": km_seg[s & fail].sum() / km_seg[s].sum() if s.any() else np.nan,
                "share_S2_springs_failing": (~np.isfinite(s2[s]) * km_seg[s, None]).sum() / (km_seg[s].sum() * 9)
                if s.any()
                else np.nan,
                "share_Landsat_springs_failing": (~np.isfinite(ls_[s]) * km_seg[s, None]).sum() / (km_seg[s].sum() * 10)
                if s.any()
                else np.nan,
            }
        )
    H4 = pd.DataFrame(H4)
    H4.to_csv(OUT / "H_dropouts.csv", index=False)
    print(H4.round(4).to_string())
    print("within-ecoregion share of S2 springs failing the pixel rule, Q1 vs Q4:")
    for s_ in sorted(set(eco)):
        r = []
        for qq in ["Q1", "Q4"]:
            s = (pov_meas == qq) & (eco == s_)
            r.append((~np.isfinite(s2[s]) * km_seg[s, None]).sum() / max(km_seg[s].sum() * 9, 1e-9))
        print(f"  {s_[:30]:30s} Q1 {r[0]:.3f}  Q4 {r[1]:.3f}")


# ---------------------------------------------------------------------------------------------------------- step 3
def step3_holes_and_trends(OUT):
    """step 3: do the 2012 / 2015 holes touch the trends and the strip dating (angle B)? Printed only."""
    warnings.simplefilter("ignore")
    A = pd.read_parquet(OUT / "H_all_segments.parquet").set_index("segment_id")
    d = epr.load()
    seg = d["segment_id"]
    x = seg.map(A["EP_POV150"]).to_numpy(float)
    q = np.array([12.0, 21.1, 32.05])
    pq = np.where(np.isfinite(x), np.digitize(x, q) + 1, 0)
    for y in (2012, 2015):
        miss = ~np.isfinite(d[f"L{y}"].to_numpy(float))
        print(
            y,
            "share of km missing by poverty quarter 1-4:",
            [round(float(miss[pq == k].mean()), 3) for k in (1, 2, 3, 4)],
        )
    # vulnerability trend per decade 2008-2017 (same ecoregion) from the saved per-spring points, with and without 2012/2015
    bs = pd.read_csv(R / "vulnerability" / "by_spring.csv")
    for v in ("EP_POV150", "EP_AGE65"):
        b = bs[(bs.variable == v) & (bs.year <= 2017)]
        full = np.polyfit(b.year, b.estimate, 1)[0] * 10
        nb = b[~b.year.isin([2012, 2015])]
        print(
            v,
            "2008-2017 trend per decade: all springs",
            round(full, 3),
            "; without 2012 and 2015",
            round(np.polyfit(nb.year, nb.estimate, 1)[0] * 10, 3),
            "; 2012 point",
            round(float(b.loc[b.year == 2012, "estimate"].iloc[0]), 3),
            "2015 point",
            round(float(b.loc[b.year == 2015, "estimate"].iloc[0]), 3),
        )
    st = pd.read_csv(epr.OUT / "strips.csv", usecols=["segment_id", "appeared", "km"])
    print("rule-1 strips by spring dated (km):\n", st.groupby("appeared").km.sum().round(0).to_string())


STEPS = [step1_all_segments, step2_checks, step3_holes_and_trends]

INPUTS = {
    "segment_spring": epr.OUT / "segment_spring.parquet",
    "strips": epr.OUT / "strips.csv",
    "sharing": eb.D50 / "sharing.csv",
    "svi": SVI / "Texas.csv",
    "tracts": SVI / "tl_2022_48_tract.zip",
    "segment_class": R / "exploration_2026-10-12" / "3_segment_class.parquet",
    "map_conversion": R / "map_conversion" / "by_region_spring.csv",
    "vulnerability_by_spring": R / "vulnerability" / "by_spring.csv",
}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=R / SAVED, help=f"output folder (default results/{SAVED})")
    ap.add_argument(
        "--overwrite-saved", action="store_true", help="write into a folder that holds the saved run_log_H.txt"
    )
    ap.add_argument(
        "--steps", nargs="+", choices=[s.__name__ for s in STEPS], help="run only these steps (default: all, in order)"
    )
    a = ap.parse_args(argv)
    out = a.out
    if (out / "run_log_H.txt").exists() and not a.overwrite_saved:
        raise SystemExit(
            f"{out} holds the saved results (run_log_H.txt). Name another folder with --out, or pass --overwrite-saved."
        )
    cache = epr.OUT / "segment_spring.parquet"
    if not epr.fresh(cache):
        raise SystemExit(
            f"{cache} is not fresh (every_pipeline_record.fresh() is False): load() would rebuild it. Stopping; "
            "see the stale-cache warning in RUN_ORDER.md."
        )
    if not (eb.D50 / "sharing.csv").exists():
        raise SystemExit(f"{eb.D50 / 'sharing.csv'} is missing: sharing() would rebuild it through load(). Stopping.")
    out.mkdir(parents=True, exist_ok=True)
    chosen = [s for s in STEPS if a.steps is None or s.__name__ in a.steps]
    with logged_run(out, "run_log_h_rebuild.txt", inputs=INPUTS, script=__file__, json_name="provenance_h.json"):
        for step in chosen:
            print(f"==================== {step.__name__} ====================", flush=True)
            step(out)


if __name__ == "__main__":
    main()
