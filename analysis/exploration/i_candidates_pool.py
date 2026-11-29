"""Screen candidate patterns on the EXPLORE half only (exploratory, Oct 25, 2026): honest screening, step 3 (before the freeze).

REBUILT Nov 27, 2026 from the code in outputs/results/exploration_2026-10-25/run_log_I.txt (Block 3a rerun, Block 3b rerun, Block 3c);
exploratory, does not decide H1-H5. The logic and the seeds are the logged ones; nothing was improved. Blocks 3a, 3b and 3c each
defined their own copy of cand_stat(); the 3b copy (it adds `value` and `kind`) gives the same numbers for the median statistic
the 3a copy used, so one function is used here.

What it asks
  Which simple contrasts (side A minus side B of a candidate factor, inside strata) look like something on the EXPLORE half, so
  that nine "fresh" candidates could be frozen (I_candidates.md) before the CONFIRM half is ever opened? The CONFIRM rows are
  dropped at load time and never read. Nothing here is a test: the EXPLORE values are what was seen, not evidence.
  Statistic of a candidate: the sum of sign x S_term over its terms; S_term is the km-weighted average, over strata, of
  [ground-weighted median of the value on side A minus the same on side B], only strata where A and B each have at least 5 km of
  ground. Interval: 2,000 draws resampling whole T-4 permits, then 2,000 resampling 25 km blocks (one default_rng(392) stream,
  permits first); the reported interval is the wider; p is two-sided from that clustering.
  Round 1 (14 patterns, statewide cuts), round 2 (11 patterns, greenness split within each stratum, contrasts re-run inside each
  other's classes), round 3 (5 patterns, the proposal's Question 1 factors: status, commodity, size by region, year).
  Also the QUALITY_CD (mapped-position class) tables by poverty quarter and by commodity group.

Inputs: --features (C_features.parquet), --split (I_split.csv of i_split.py; default: --out's I_split.csv), and, through i_setup.py,
the segment GeoPackages, the SVI table, strips.csv, 3_segment_class.parquet and segment_spring.parquet (plain file reads;
every_pipeline_record.load() is never called). The fixed-value files listing that block 3c printed is not rebuilt (a print only).

Outputs, in the folder named by --out: I_quality_cd_by_poverty.csv, I_quality_cd_by_commodity.csv, I_explore_pool.csv,
I_explore_pool_round2.csv, I_explore_pool_round3.csv, run_log_I_pool_rebuild.txt, provenance_I_pool.json.

Usage: python analysis/exploration/i_candidates_pool.py [--out FOLDER] [--features PARQUET] [--split CSV]
The default folder is results/exploration_2026-10-25, the saved result; the script refuses to write there while the saved
run_log_I.txt is in it: name another folder with --out, or pass --overwrite-saved on purpose.
Seeds: default_rng(392) in every cand_stat call. Run time: about 7 minutes in the log; peak memory 2 to 3 GB.
"""

import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import config as cfg  # noqa: E402
from common.provenance import logged_run  # noqa: E402
from i_setup import EPR_OUT, ORIGINAL, load_explore, segment_columns  # noqa: E402

KEPT_CUTS = (
    0.1748,
    0.814,
)  # comparison kept share q25 / q75, fixed from EXPLORE in block 3a (I_candidates.md: do not recompute)
EL = ["ecoregion", "landcover"]
ELC = ["ecoregion", "landcover", "commodity_group"]
WEST_ECO = ["Chihuahuan Deserts", "High Plains", "Southwestern Tablelands", "Edwards Plateau"]
EAST_ECO = [
    "South Central Plains",
    "East Central Texas Plains",
    "Texas Blackland Prairies",
    "Western Gulf Coastal Plain",
]


def strat_rank(D, col, scols):
    """each row's ground-weighted percentile (0-1) of `col` within its stratum on this half; NaN where col is missing"""
    out = np.full(len(D), np.nan)
    key = D[scols].astype(str).agg(" | ".join, axis=1).to_numpy()
    v = D[col].to_numpy(float)
    ww = D["ground_km"].to_numpy(float)
    for kk in np.unique(key):
        ii = np.flatnonzero((key == kk) & np.isfinite(v))
        if len(ii) == 0:
            continue
        o = ii[np.argsort(v[ii], kind="stable")]
        c = np.cumsum(ww[o])
        out[o] = (c - ww[o] / 2) / c[-1]
    return out


def cand_stat(D, terms, value="pct_less", kind="median", draws=2000, seed=392, min_km=5.0):
    """D: one half. terms: list of (sign, maskA, maskB, strata_cols, subset_mask or None). Statistic = sum of sign x S_term, where
    S_term = km-weighted average over strata of [ground-weighted median (or mean) of `value` on A - same on B], using only strata
    where A and B each have >= min_km ground km in D (fixed from the unresampled data); a stratum's weight is its A+B ground km
    (re-weighted in each draw). Intervals: 2,000 draws resampling whole T-4 permits, then 2,000 resampling 25 km blocks (one
    default_rng(seed) stream, systems first); reported interval = the wider; p (two-sided) from that clustering."""
    y_ = D[value].to_numpy(float)
    w_ = D["ground_km"].to_numpy(float)
    groups = []
    for ti, (sg, mA, mB, scols, sub) in enumerate(terms):
        keep = np.ones(len(D), bool) if sub is None else np.asarray(sub, bool)
        key = D[scols].astype(str).agg(" | ".join, axis=1).to_numpy()
        for kk in np.unique(key[keep & (np.asarray(mA) | np.asarray(mB))]):
            iA = np.flatnonzero(keep & np.asarray(mA) & (key == kk))
            iB = np.flatnonzero(keep & np.asarray(mB) & (key == kk))
            if w_[iA].sum() >= min_km and w_[iB].sum() >= min_km:
                groups.append(
                    (ti, sg, kk, iA[np.argsort(y_[iA], kind="stable")], iB[np.argsort(y_[iB], kind="stable")])
                )

    def evaluate(MW):
        nd = 1 if MW is None else MW.shape[0]
        num = {ti: np.zeros(nd) for ti in range(len(terms))}
        den = {ti: np.zeros(nd) for ti in range(len(terms))}
        for ti, sg, kk, iA, iB in groups:
            meds, tot = [], np.zeros(nd)
            for ii in (iA, iB):
                W = w_[ii][None, :] if MW is None else w_[ii][None, :] * MW[:, ii]
                c = np.cumsum(W, axis=1)
                T = c[:, -1]
                if kind == "median":
                    pos = np.minimum((c < T[:, None] / 2).sum(axis=1), len(ii) - 1)
                    med = y_[ii][pos]
                else:
                    med = (W * y_[ii][None, :]).sum(axis=1) / np.where(T > 0, T, 1)
                meds.append(np.where(T > 0, med, np.nan))
                tot += T
            dlt = meds[0] - meds[1]
            ok = np.isfinite(dlt)
            num[ti] += np.where(ok, dlt * tot, 0)
            den[ti] += np.where(ok, tot, 0)
        return sum(terms[ti][0] * num[ti] / den[ti] for ti in range(len(terms)))

    point = float(evaluate(None)[0])
    rng = np.random.default_rng(seed)
    res = {}
    for name, cl in [("systems", D["permit_code"].to_numpy()), ("blocks", D["block"].to_numpy())]:
        _, inv = np.unique(cl, return_inverse=True)
        k = inv.max() + 1
        mult = np.stack([np.bincount(rng.integers(0, k, k), minlength=k) for _ in range(draws)]).astype(float)
        st_ = np.concatenate([evaluate(mult[i : i + 250][:, inv]) for i in range(0, draws, 250)])
        lo, hi = np.nanpercentile(st_, [2.5, 97.5])
        nb = np.isfinite(st_).sum()
        p = min(1.0, 2 * min((1 + (st_ <= 0).sum()) / (nb + 1), (1 + (st_ >= 0).sum()) / (nb + 1)))
        res[name] = (lo, hi, p)
    wide = max(res, key=lambda n_: res[n_][1] - res[n_][0])
    kmA = sum(w_[g[3]].sum() for g in groups)
    kmB = sum(w_[g[4]].sum() for g in groups)
    return {
        "estimate": point,
        "lo95": res[wide][0],
        "hi95": res[wide][1],
        "p": res[wide][2],
        "interval_from": wide,
        "lo_sys": res["systems"][0],
        "hi_sys": res["systems"][1],
        "lo_blk": res["blocks"][0],
        "hi_blk": res["blocks"][1],
        "strata_used": len(groups),
        "km_A": kmA,
        "km_B": kmB,
    }


def run_pool(D, pool, rows, t0=None):
    """Run every candidate of `pool` ({name: (terms, kwargs)}) and print one line each."""
    for nm, (terms, kw) in pool.items():
        t1 = time.time()
        r_ = cand_stat(
            D,
            [
                (sg, np.asarray(a), np.asarray(b_), sc, None if sb is None else np.asarray(sb))
                for sg, a, b_, sc, sb in terms
            ],
            **kw,
        )
        rows.append({"candidate": nm, **r_})
        print(
            f"  {nm}: {r_['estimate']:+.2f} [{r_['lo95']:+.2f}, {r_['hi95']:+.2f}] ({r_['interval_from']}), p {r_['p']:.4f}; "
            f"strata {r_['strata_used']}; km A {r_['km_A']:,.0f} / B {r_['km_B']:,.0f}  ({time.time() - t1:.0f} s)",
            flush=True,
        )


# ------------------------------------------------------------------------------------------------------- block 3a
def block_3a(s, out):
    """QUALITY_CD tables, fixed cutpoints, round 1 of the candidate pool."""
    f, w, y_raw = s.f, s.w, s.y_raw
    print("\n===== Block 3a =====")
    q = segment_columns(["segment_id", "QUALITY_CD", "location_accuracy"]).reset_index(drop=True)
    print("QUALITY_CD x location_accuracy, all 296,191 comparison segments (no outcome used):")
    print(pd.crosstab(q["QUALITY_CD"], q["location_accuracy"]).to_string())
    f["QUALITY_CD"] = f["segment_id"].map(q.set_index("segment_id")["QUALITY_CD"])
    tracts = f.drop_duplicates("GEOID")
    qp = tracts["EP_POV150"].quantile([0.25, 0.5, 0.75]).to_numpy()
    f["pov_q"] = np.where(
        f["EP_POV150"].isna(), "missing", "Q" + pd.Series(np.digitize(f["EP_POV150"], qp, right=True) + 1).astype(str)
    )
    print(f"EXPLORE tract poverty quartile cuts (EP_POV150, tracts): {np.round(qp, 2)}")
    qlab = {"E": "E within 50 ft", "V": "V 51-300 ft", "G": "G 301-500 ft", "P": "P 501-1,000 ft", "U": "U unknown"}
    for by in ["pov_q", "commodity_group"]:
        t = (
            f.pivot_table(index=by, columns="QUALITY_CD", values="ground_km", aggfunc="sum")
            .fillna(0)
            .rename(columns=qlab)
        )
        share = t.div(t.sum(axis=1), axis=0) * 100
        print(f"\nQUALITY_CD by {by}, EXPLORE ground km (left) and row % (right):")
        print(pd.concat([t.round(0), share.round(1).add_suffix(" %")], axis=1).to_string())
        pd.concat([t, share.add_suffix(" %")], axis=1).to_csv(
            out / f"I_quality_cd_by_{'poverty' if by == 'pov_q' else 'commodity'}.csv"
        )

    def wq(col, qs):
        v = f[col].to_numpy(float)
        ok = np.isfinite(v)
        oo = np.argsort(v[ok])
        cc = np.cumsum(w[ok][oo]) / w[ok].sum()
        return [round(float(v[ok][oo][np.searchsorted(cc, q_)]), 4) for q_ in qs]

    CUT = {
        "green_q20_q80": wq("green_landsat", [0.2, 0.8]),
        "kept_q25_q75": wq("comparison_kept_share", [0.25, 0.75]),
        "popden_t33_t67": wq("log_popden", [1 / 3, 2 / 3]),
        "hisp_tract_q25_q75": [round(float(x), 4) for x in tracts["EP_HISP"].quantile([0.25, 0.75])],
    }
    print("\nfixed cutpoints (EXPLORE, ground-weighted unless 'tract'):", CUT)
    if tuple(CUT["kept_q25_q75"]) != KEPT_CUTS:
        print(f"  NOTE: the comparison kept share cuts differ from the frozen {KEPT_CUTS}")

    D = f.copy()
    D["pct_less"] = y_raw  # raw outcome (medians), not winsorized
    g20, g80 = CUT["green_q20_q80"]
    k25, k75 = CUT["kept_q25_q75"]
    p33, p67 = CUT["popden_t33_t67"]
    h25, h75 = CUT["hisp_tract_q25_q75"]
    G = D["green_landsat"]
    K = D["comparison_kept_share"]
    n_lines = D["n_lines"]
    pool = {
        "P1 greener surroundings (Landsat-era top vs bottom fifth)": [(+1, G >= g80, G <= g20, EL, None)],
        "P2 shared corridor (>=3 lines within 50 m vs 1)": [(+1, n_lines >= 3, n_lines == 1, EL, None)],
        "P3 large pipe (>=16 in vs <8.625 in)": [(+1, D["diameter_in"] >= 16, D["diameter_in"] < 8.625, EL, None)],
        "P4 denser tract (top vs bottom third of log density)": [
            (+1, D["log_popden"] >= p67, D["log_popden"] <= p33, EL, None)
        ],
        "P5 no cropland in ring vs some (0.10-0.60)": [
            (+1, D["crop_share"] == 0, D["crop_share"].between(0.10, 0.60), EL, None)
        ],
        "P6 crowded surroundings (comparison kept share bottom vs top quarter)": [(+1, K <= k25, K >= k75, EL, None)],
        "P7 accurate location (QUALITY_CD E vs G/P)": [
            (+1, D["QUALITY_CD"] == "E", D["QUALITY_CD"].isin(["G", "P"]), ELC, None)
        ],
        "P8 Hispanic share (top vs bottom tract quarter)": [(+1, D["EP_HISP"] >= h75, D["EP_HISP"] <= h25, EL, None)],
        "P9 greenness x crowding (P1 where kept<=q25 minus P1 where kept>=q75)": [
            (+1, G >= g80, G <= g20, EL, K <= k25),
            (-1, G >= g80, G <= g20, EL, K >= k75),
        ],
        "P10 pasture share of ring (>=0.5 vs <=0.1), within ecoregion": [
            (+1, D["share_pasture"] >= 0.5, D["share_pasture"] <= 0.1, ["ecoregion"], None)
        ],
        "P11 forest share of ring (>=0.5 vs <=0.05), within ecoregion": [
            (+1, D["share_forest"] >= 0.5, D["share_forest"] <= 0.05, ["ecoregion"], None)
        ],
        "P12 metro county vs not": [(+1, D["metro"] == 1, D["metro"] == 0, EL, None)],
        "P13 transmission vs gathering": [(+1, D["service"] == "Transmission", D["service"] == "Gathering", EL, None)],
        "P14 greenness x shared corridor (P1 where >=3 lines minus P1 where 1 line)": [
            (+1, G >= g80, G <= g20, EL, n_lines >= 3),
            (-1, G >= g80, G <= g20, EL, n_lines == 1),
        ],
    }
    rows = []
    run_pool(D, {k: (v, {}) for k, v in pool.items()}, rows)
    pd.DataFrame(rows).to_csv(out / "I_explore_pool.csv", index=False)


# ------------------------------------------------------------------------------------------------------- block 3b
def prepare_3b(s):
    """The definitions block 3b adds (and block 3c repeats): QUALITY_CD, diameter and line-count classes, the within-stratum
    greenness rank, region masks. Returns D (the EXPLORE rows with the raw outcome) and the masks."""
    f, y_raw = s.f, s.y_raw
    q = segment_columns(["segment_id", "QUALITY_CD"]).set_index("segment_id")
    f["QUALITY_CD"] = f["segment_id"].map(q["QUALITY_CD"])
    f["diam_c"] = (
        pd.cut(f["diameter_in"], [-np.inf, 8.625, 16, np.inf], right=False, labels=["<8.625", "8.625-16", ">=16"])
        .astype(object)
        .where(f["diameter_in"].notna(), "unknown")
        .astype(str)
    )
    f["lines_c"] = np.select([f["n_lines"] == 1, f["n_lines"] == 2], ["1", "2"], "3+")
    D = f.copy()
    D["pct_less"] = y_raw
    D["green_r"] = strat_rank(D, "green_landsat", EL)
    WEST = D["ecoregion"].isin(WEST_ECO)
    EAST = D["ecoregion"].isin(EAST_ECO)
    D["strip_pct"] = 100 * D["new_strip"]
    return D, WEST, EAST


def block_3b(s, out):
    """Round 2 of the candidate pool."""
    print("\n===== Block 3b =====")
    D, WEST, EAST = prepare_3b(s)
    GR = D["green_r"]
    K = D["comparison_kept_share"]
    k25, k75 = KEPT_CUTS
    NC = D["mostly_crops"] != 1
    big, small = D["diameter_in"] >= 16, D["diameter_in"] < 8.625
    qe, qgp = D["QUALITY_CD"] == "E", D["QUALITY_CD"].isin(["G", "P"])
    pool = {
        "R1 greener surroundings, within-stratum top vs bottom fifth": ([(+1, GR >= 0.8, GR <= 0.2, EL, None)], {}),
        "R2 R1 where kept<=q25 minus R1 where kept>=q75": (
            [(+1, GR >= 0.8, GR <= 0.2, EL, K <= k25), (-1, GR >= 0.8, GR <= 0.2, EL, K >= k75)],
            {},
        ),
        "R3 R1 in 4 western ecoregions minus R1 in 4 eastern": (
            [(+1, GR >= 0.8, GR <= 0.2, EL, WEST), (-1, GR >= 0.8, GR <= 0.2, EL, EAST)],
            {},
        ),
        "R4 large pipe >=16 vs <8.625 in, within eco x lc x lines class": (
            [(+1, big, small, EL + ["lines_c"], None)],
            {},
        ),
        "R5 large pipe, within eco x lc x lines x service": ([(+1, big, small, EL + ["lines_c", "service"], None)], {}),
        "R6 transmission vs gathering, within eco x lc x diameter class": (
            [(+1, D["service"] == "Transmission", D["service"] == "Gathering", EL + ["diam_c"], None)],
            {},
        ),
        "R7 shared corridor 3+ vs 1 line, within eco x lc x diameter class": (
            [(+1, D["lines_c"] == "3+", D["lines_c"] == "1", EL + ["diam_c"], None)],
            {},
        ),
        "R8 QUALITY_CD E vs G/P, within eco x lc x commodity x service": (
            [(+1, qe, qgp, EL + ["commodity_group", "service"], None)],
            {},
        ),
        "R9 QUALITY_CD E vs G/P, within eco x lc x diameter class x lines class": (
            [(+1, qe, qgp, EL + ["diam_c", "lines_c"], None)],
            {},
        ),
        "R10 strip km share (pct), large vs small pipe, not mostly crops, within eco x lc": (
            [(+1, big & NC, small & NC, EL, None)],
            {"value": "strip_pct", "kind": "mean"},
        ),
        "R11 no cropland in ring vs 0.10-0.60, within eco x lc x diameter class": (
            [(+1, D["crop_share"] == 0, D["crop_share"].between(0.10, 0.60), EL + ["diam_c"], None)],
            {},
        ),
    }
    rows = []
    run_pool(D, pool, rows)
    pd.DataFrame(rows).to_csv(out / "I_explore_pool_round2.csv", index=False)


# ------------------------------------------------------------------------------------------------------- block 3c
def block_3c(s, out):
    """Round 3: the proposal's Question 1 factors (status, commodity, size by region, year)."""
    f = s.f
    print("\n===== Block 3c =====")
    D, WEST, EAST = prepare_3b(s)
    base = float(np.nanmedian(-100 * f["gap"] / f["pct_less"]))
    print(f"statewide baseline recovered from C_features: {base:.6f}")
    big, small = D["diameter_in"] >= 16, D["diameter_in"] < 8.625
    pool = {
        "S1 abandoned vs in service, within eco x lc x diameter class": (
            [(+1, D["status"] == "Abandoned", D["status"] == "In service", EL + ["diam_c"], None)],
            {},
        ),
        "S2 crude oil vs natural gas, within eco x lc x diameter class x service": (
            [
                (
                    +1,
                    D["commodity_group"] == "Crude oil",
                    D["commodity_group"] == "Natural gas",
                    EL + ["diam_c", "service"],
                    None,
                )
            ],
            {},
        ),
        "S3 large pipe (R4) in 4 western ecoregions minus in 4 eastern": (
            [(+1, big, small, EL + ["lines_c"], WEST), (-1, big, small, EL + ["lines_c"], EAST)],
            {},
        ),
    }
    rows = []
    run_pool(D, pool, rows)

    # year: each EXPLORE segment's median % less green over springs 2024-2026 (A) vs 2018-2020 (B), rule 1 applied (springs before
    # the segment's strip year dropped), same segments on both sides (needs both), long form, strata eco x lc.
    sc_ = ["segment_id"] + [f"S{y_}" for y_ in range(2018, 2027)]
    ss = (
        pd.read_parquet(EPR_OUT / "segment_spring.parquet", columns=sc_)
        .set_index("segment_id")
        .reindex(D["segment_id"])
    )
    app = (
        D["segment_id"]
        .map(
            pd.read_csv(EPR_OUT / "strips.csv", usecols=["segment_id", "appeared"]).set_index("segment_id")["appeared"]
        )
        .to_numpy(float)
    )

    def per_med(years):
        M = np.column_stack([ss[f"S{y_}"].to_numpy(float) for y_ in years])
        before = np.isfinite(app)[:, None] & (np.array(years)[None, :] < app[:, None])
        return -100 * np.nanmedian(np.where(before, np.nan, M), axis=1) / base

    late, early = per_med([2024, 2025, 2026]), per_med([2018, 2019, 2020])
    both = np.isfinite(late) & np.isfinite(early)
    LD = pd.concat(
        [
            D.loc[both].assign(pct_period=late[both], period="late"),
            D.loc[both].assign(pct_period=early[both], period="early"),
        ],
        ignore_index=True,
    )
    print(
        f"year contrast: {both.sum():,} EXPLORE segments with both periods ({D.loc[both, 'ground_km'].sum():,.0f} km)"
    )
    is_late, is_early = LD["period"] == "late", LD["period"] == "early"
    year_pool = {
        "S4 year: springs 2024-2026 vs 2018-2020, same segments, within eco x lc": (
            [(+1, is_late, is_early, EL, None)],
            {"value": "pct_period"},
        ),
        "S5 year x diameter: S4 for >=16 in minus S4 for <8.625 in": (
            [
                (+1, is_late, is_early, EL, LD["diameter_in"] >= 16),
                (-1, is_late, is_early, EL, LD["diameter_in"] < 8.625),
            ],
            {"value": "pct_period"},
        ),
    }
    run_pool(LD, year_pool, rows)
    pd.DataFrame(rows).to_csv(out / "I_explore_pool_round3.csv", index=False)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=cfg.R / ORIGINAL, help=f"output folder (default results/{ORIGINAL})")
    ap.add_argument("--features", type=Path, default=None, help="C_features.parquet (default: the saved one)")
    ap.add_argument("--split", type=Path, default=None, help="I_split.csv (default: --out's)")
    ap.add_argument(
        "--overwrite-saved", action="store_true", help="write into a folder that holds the saved run_log_I.txt"
    )
    a = ap.parse_args(argv)
    out = a.out
    if (out / "run_log_I.txt").exists() and not a.overwrite_saved:
        raise SystemExit(
            f"{out} holds the saved results (run_log_I.txt). Name another folder with --out, or pass --overwrite-saved."
        )
    feats = a.features or cfg.R / ORIGINAL / "C_features.parquet"
    split = a.split or out / "I_split.csv"
    out.mkdir(parents=True, exist_ok=True)
    warnings.filterwarnings("ignore")
    with logged_run(
        out,
        "run_log_I_pool_rebuild.txt",
        inputs={"C_features": feats, "I_split": split, "strips": EPR_OUT / "strips.csv"},
        script=__file__,
        json_name="provenance_I_pool.json",
    ):
        t0 = time.time()
        s = load_explore(feats, split)
        block_3a(s, out)
        block_3b(s, out)
        block_3c(s, out)
        print(f"DONE ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
