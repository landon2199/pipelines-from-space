"""Does rule 1 date real pipelines? (exploratory, Oct 25, 2026): section A of the exploration folder.

REBUILT Nov 27, 2026 from the code in outputs/results/exploration_2026-10-25/run_log_A.txt (STEP 4, STEP 5, STEP 6 and
the final figure, STEP 7b); exploratory. The logic and the seeds are the logged ones; nothing was improved. STEPS 1 to 3 of
that log only printed lists of candidate system and operator names (they wrote no file; their choices are the matching rules
below, which the log's STEP 4 states). STEPS 6 and 7 drew earlier layouts of the figure that STEP 7b replaced; only the
STEP 7b layout is drawn here.

What it asks
  Rule 1 (analysis/every_pipeline_record.py) gives each 1 km segment the spring a strip appeared (strips.csv, `appeared`,
  after the crop filter). Take 31 named major new Texas pipelines with a published in-service date. Match each to Railroad
  Commission segments by operator, T-4 permit, system or subsystem name, diameter and county (never by a strip date). A
  pipeline is "dated" when the median `appeared` year of its dated segments (at least 3) falls within one year of its
  in-service year (two years for medium or low confidence dates). Compared with: random in-service years (5,000 draws), old
  lines of the same operators and commodities (T-4 permit bootstrap), the statewide rate; corridor sharing with an earlier
  named line (midpoint within 100 m) is reported for each pipeline, with a second look at the misses.

Inputs (through common.config)
  every_pipeline_record/strips.csv and headline_D50/sharing.csv, the statewide segment GeoPackages (zones/statewide), and the
  hand-made lookup A_pipelines_inservice.csv (31 pipelines, in-service dates with confidence). The lookup came from web
  search summaries on Oct 25 and cannot be rebuilt from code: it is kept as a recorded input in
  analysis/exploration/inputs/ with its method and sources (A_sources_note.md, source_urls column) (--inservice).
  No Earth Engine and no network. analysis/every_pipeline_record.load() is not used.

Outputs, in the folder named by --out: A_matches.csv, A_matched_segments.csv, A_scores.csv, A_offsets.png, plus
run_log_A_rebuild.txt and provenance_A.json. A_pipelines_inservice.csv and A_sources_note.md are inputs, not outputs.

Usage: python analysis/exploration/a_rule1_dating.py [--out FOLDER] [--inservice CSV]
The default folder is results/exploration_2026-10-25, the saved result; the script refuses to write there while the saved
run_log_A.txt is in it (the saved results are never overwritten by accident): name another folder with --out, or pass
--overwrite-saved on purpose.
Seeds: 392 (the pipeline bootstrap, the old-line bootstrap, the chance check).
Run time: a few minutes; peak memory about 3 GB (all segment geometries are held once).
"""

import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import config as cfg  # noqa: E402
from common.provenance import logged_run  # noqa: E402

ORIGINAL = "exploration_2026-10-25"
SEG_COLS = [
    "segment_id",
    "has_comparison",
    "piece_m",
    "OPER_NM",
    "SYS_NM",
    "SUBSYS_NM",
    "T4PERMIT",
    "commodity_group",
    "diameter_in",
    "COUNTY",
    "line_uid",
    "status",
    "service",
    "ecoregion",
]
EPR = cfg.R / "every_pipeline_record"
STRIPS = EPR / "strips.csv"
SHARING = EPR / "headline_D50" / "sharing.csv"

# County FIPS codes shown by name in A_matches.csv (top_counties).
FIPS = {
    "065": "Carson", "201": "Harris", "071": "Chambers", "389": "Reeves", "371": "Pecos", "475": "Ward",
    "355": "Nueces", "249": "Jim Wells", "473": "Waller", "335": "Mitchell", "141": "El Paso",
    "377": "Presidio", "229": "Hudspeth", "109": "Culberson", "043": "Brewster", "103": "Crane",
    "495": "Winkler", "301": "Loving", "409": "San Patricio", "061": "Cameron", "273": "Kleberg",
    "283": "La Salle", "297": "Live Oak", "039": "Brazoria", "321": "Matagorda", "481": "Wharton",
    "157": "Fort Bend", "329": "Midland", "461": "Upton", "139": "Ellis", "035": "Bosque",
    "181": "Grayson", "147": "Fannin", "067": "Cass", "277": "Lamar", "353": "Nolan", "441": "Taylor",
    "133": "Eastland", "425": "Somervell", "251": "Johnson", "105": "Crockett", "465": "Val Verde",
    "271": "Kinney", "507": "Zavala", "123": "DeWitt", "255": "Karnes", "025": "Bee", "291": "Liberty",
    "015": "Austin", "135": "Ector", "383": "Reagan", "415": "Scurry", "173": "Glasscock", "317": "Martin",
}  # fmt: skip


def load_attributes():
    """STEP 1: segment attributes of every feature (not only the measured ones)."""
    files = sorted(cfg.S.glob("[0-9][0-9]_*.gpkg"))
    import pyogrio

    seg = pd.concat(
        [pyogrio.read_dataframe(f, layer="segments", read_geometry=False, columns=SEG_COLS) for f in files],
        ignore_index=True,
    )
    print(len(seg), "features; measured:", int((seg.has_comparison == 1).sum()))
    return seg


# ---------------------------------------------------------------------------------------------------------- STEP 4
def pipeline_rules(seg):
    """The matching rule of each of the 31 named pipelines: id -> (quality, method text, mask over seg).
    Diameters and subsystems were chosen from the name and diameter tables of STEPS 1 to 3, never from strip dates."""

    def U(c):
        return seg[c].fillna("").str.upper().str.strip()

    OP, SY, SB, PM, D = U("OPER_NM"), U("SYS_NM"), U("SUBSYS_NM"), seg.T4PERMIT.astype(str), seg.diameter_in
    NONE = pd.Series(False, index=seg.index)
    return {
        1: ("operator+route", "operator DOUBLE EAGLE PIPELINE LLC, 12.75 in subsystems Gardendale/Karnes-Three Rivers, Karnes-Helena (the new 140 mi 12 in build; existing Copano 14/16 in CDE line left out)",
            OP.str.contains("DOUBLE EAGLE PIPELINE") & (D == 12.75)),
        2: ("uncertain", "operator KINDER MORGAN CRUDE AND COND. LLC, system KMCC, all except the Wharton-Sweeny lateral; mixes 65 mi new pipe with 113 mi converted gas pipe that the RRC layer does not separate",
            OP.str.contains("KINDER MORGAN CRUDE & COND", regex=False) & (SY == "KMCC") & ~SB.str.contains("WHARTON TO SWEENY")),
        3: ("operator+route", "KMCC subsystem 12in WHARTON TO SWEENY (Wharton, Matagorda, Brazoria), 43 km = 27 mi",
            OP.str.contains("KINDER MORGAN CRUDE & COND", regex=False) & SB.str.contains("WHARTON TO SWEENY")),
        4: ("exact name", "subsystem TEXAS EXPRESS PIPELINE (Enterprise, permit 08551, 20 in)", SB == "TEXAS EXPRESS PIPELINE"),
        5: ("exact name", "subsystem BRIDGETEX (Magellan, permit 08804, 20 in)", SB == "BRIDGETEX"),
        6: ("exact name", "system CACTUS PIPELINE (Plains, permit 10591, 20 in)", SY == "CACTUS PIPELINE"),
        7: ("uncertain", "operator PERMIAN EXPRESS PARTNERS LLC, all lines; mostly older Sunoco lines, new PE II pieces not separable; no date, not scored",
            OP.str.contains("PERMIAN EXPRESS PARTNERS")),
        8: ("unmatched", "no separate PE3 lines; same Permian Express Partners set as PE II; no date, not scored", NONE),
        9: ("exact name", "system COMANCHE TRAIL PIPELINE (Energy Transfer, permit 09379, 42 in)", SY == "COMANCHE TRAIL PIPELINE"),
        10: ("exact name", "Energy Transfer subsystem 20170002 TRANS PECOS 42IN AKA WAHA TO OJ (Pecos, Presidio, Brewster)",
             SB.str.contains("TRANS PECOS 42IN")),
        11: ("exact name", "system ROADRUNNER (ONEOK WesTex, permit 09491), 30 in", (SY == "ROADRUNNER") & (D == 30)),
        12: ("operator+route", "WWM system AGUA BLANCA PIPELINE, 36 in subsystems AGUA BLANCA PIPELINE + ORLA CONNECTOR (about 122 km = 76 mi, Orla to Waha); later 42 in expansions left out",
             (SY == "AGUA BLANCA PIPELINE") & SB.isin(["AGUA BLANCA PIPELINE", "ORLA CONNECTOR"]) & (D == 36)),
        13: ("unmatched", "no Cheniere operator or 48 in line in San Patricio Co. in the RRC layer (interstate FERC line likely not mapped)", NONE),
        14: ("exact name", "operator VALLEY CROSSING PIPELINE, LLC (48 in Agua Dulce-Brownsville, 42 in pieces)", OP.str.contains("VALLEY CROSSING")),
        15: ("exact name", "subsystem SHIN OAK MAINLINE (Enterprise, permit 09743, 24 in); the 2025 Bahia 30 in line and older permits filed under system SHIN OAK left out",
             SB == "SHIN OAK MAINLINE"),
        16: ("exact name", "subsystem GULF COAST EXPRESS (Kinder Morgan Texas, permit 09822, 42 in)", (SB == "GULF COAST EXPRESS") & (D == 42)),
        17: ("exact name", "system CACTUS II PIPELINE (Plains, permit 10590, 26 in)", SY == "CACTUS II PIPELINE"),
        18: ("exact name", "system GRAND PRIX (Targa, permit 09746), subsystems WEST (24 in) and SOUTH (30 in); DAYTONA loop (2024) and Delaware extensions left out",
             (SY == "GRAND PRIX") & SB.isin(["WEST", "SOUTH"])),
        19: ("exact name", "system GRAY OAK PIPELINE (Enbridge Gray Oak, permit 09879), 20-30 in main legs; High Plains Drifter and small laterals left out",
             (SY == "GRAY OAK PIPELINE") & (D >= 20) & ~SB.str.contains("HIGH PLAINS DRIFTER")),
        20: ("exact name", "system EPIC CRUDE PIPELINE SYSTEM (now Plains, permit 09835), legs of 16 in and larger", (SY == "EPIC CRUDE PIPELINE SYSTEM") & (D >= 16)),
        21: ("exact name", "system EPIC NGL SYSTEM (now Phillips 66, permit 09817), legs of 16 in and larger; no in-service date, not scored",
             (SY == "EPIC NGL SYSTEM") & (D >= 16)),
        22: ("exact name", "system MIDLAND TO SEALY SYSTEM (Enterprise Crude, permit 09437, 24 in)", SY == "MIDLAND TO SEALY SYSTEM"),
        23: ("exact name", "operator WINK TO WEBSTER PIPELINE LLC (permits 10036, 10053; 36 in)", OP.str.contains("WINK TO WEBSTER")),
        24: ("exact name", "Energy Transfer subsystems S541 LONE STAR EXPRESS II 24IN (permit 09189)", SB.str.contains("LONE STAR EXPRESS II 24IN")),
        25: ("exact name", "subsystem WHISTLER MAINLINE (WWM, permit 10074, 42 in)", SB == "WHISTLER MAINLINE"),
        26: ("exact name", "Kinder Morgan Texas subsystem PERMIAN HIGHWAY PIPELINE (permit 09970, 42 in); NOT the unrelated small-operator system of the same name used on Oct 12",
             OP.str.contains("KINDER MORGAN TEXAS") & (SB == "PERMIAN HIGHWAY PIPELINE")),
        27: ("exact name", "system MATTERHORN EXPRESS PIPELINE (WWM, permit 10355), MXP MAINLINE 42 in + MXP WAHA TO RANKIN 36 in",
             (SY == "MATTERHORN EXPRESS PIPELINE") & SB.isin(["MXP MAINLINE", "MXP WAHA TO RANKIN"])),
        28: ("exact name", "system ADCC PIPELINE (WWM, permit 10384)", SY == "ADCC PIPELINE"),
        29: ("operator+route", "Energy Transfer permit 10370 subsystems named 2026000xx HB (Waha-Panther-China Lake-Sweetwater-Cisco-De Cordova-Maypearl, 42 in) + 20260002 Midland Co. 36 in lateral",
             (PM == "10370") & (SB.str.contains(r"^20260001\d HB ") | SB.str.contains("20260002 MIDLAND COUNTY 36IN"))),
        30: ("exact name", "subsystem BLACKCOMB MAINLINE (WWM, permit 10643, 42 in)", SB == "BLACKCOMB MAINLINE"),
        31: ("operator+route", "Gulf South (Boardwalk) system 819, 42 in, Fannin-Lamar-Franklin-Titus-Morris-Cass toward Louisiana; Gulf Crossing is the Boardwalk 42 in Sherman-Tallulah line",
             (SY == "819") & (D == 42) & OP.str.contains("GULF SOUTH")),
    }  # fmt: skip


def step4_match(seg, lk, out):
    """STEP 4: match the 31 named pipelines to RRC segments (no strip dates used); write A_matches.csv and
    A_matched_segments.csv."""
    rules = pipeline_rules(seg)
    rows, ms = [], []
    for _, r in lk.iterrows():
        q, how, m = rules[r.id]
        s = seg[m.values]
        km_all = s.piece_m.sum() / 1000
        meas = s[s.has_comparison == 1]
        stated_km = r.length_miles * 1.609344 if pd.notna(r.length_miles) else np.nan
        top = s.groupby("COUNTY").piece_m.sum().sort_values(ascending=False).index[:8]
        rows.append(
            dict(
                id=r.id,
                pipeline=r["name"],
                match_quality=q,
                match_method=how,
                operators="; ".join(sorted(s.OPER_NM.dropna().unique()))[:120],
                permits=",".join(sorted(s.T4PERMIT.astype(str).unique())),
                diameters_in=",".join(map(str, sorted(s.diameter_in.dropna().unique()))),
                segments=len(s),
                km=round(km_all, 1),
                stated_km=round(stated_km, 1) if pd.notna(stated_km) else np.nan,
                km_over_stated=round(km_all / stated_km, 2) if pd.notna(stated_km) and stated_km > 0 else np.nan,
                measured_segments=len(meas),
                measured_km=round(meas.piece_m.sum() / 1000, 1),
                measured_share=round(meas.piece_m.sum() / max(s.piece_m.sum(), 1), 2),
                top_counties=", ".join(FIPS.get(c, c) for c in top),
            )
        )
        ms.append(pd.DataFrame({"segment_id": meas.segment_id.values, "pipeline_id": r.id, "pipeline": r["name"]}))
    M = pd.DataFrame(rows)
    seg_out = pd.concat(ms, ignore_index=True)
    dup = seg_out.segment_id.duplicated(keep=False)
    print(
        "measured segments matched to more than one pipeline:",
        int(dup.sum()),
        seg_out[dup].pipeline.value_counts().to_dict(),
    )
    M.to_csv(out / "A_matches.csv", index=False)
    seg_out.to_csv(out / "A_matched_segments.csv", index=False)
    pd.set_option("display.width", 260)
    pd.set_option("display.max_colwidth", 70)
    print(M[["id", "pipeline", "match_quality", "segments", "km", "stated_km", "km_over_stated", "measured_km", "measured_share", "top_counties"]].to_string(index=False))  # fmt: skip


# ---------------------------------------------------------------------------------------------------------- STEP 5
def step5_score(seg, inservice, out):
    """STEP 5: geometry-based corridor sharing (matched pipelines and candidate old lines), the per-pipeline score,
    false positives and the bootstraps; write A_scores.csv. Returns the matched-segment table (STEP 6 and 7b read it)."""
    import pyogrio
    import shapely

    meas = seg[seg.has_comparison == 1].copy()
    st = pd.read_csv(STRIPS)[["segment_id", "appeared", "appeared_before_crop_filter", "mostly_crops", "km"]]
    sh = pd.read_csv(SHARING)[["segment_id", "x", "y", "n_lines", "twin"]]
    meas = meas.merge(st, on="segment_id").merge(sh, on="segment_id")
    print(
        "measured segments", len(meas),
        "| rule-1 dated after crop filter:", int(meas.appeared.notna().sum()), f"({meas.appeared.notna().mean():.1%})",
        "| before crop filter:", int(meas.appeared_before_crop_filter.notna().sum()), f"({meas.appeared_before_crop_filter.notna().mean():.1%})",
        "| by km after filter:", f"{meas.loc[meas.appeared.notna(), 'km'].sum() / meas.km.sum():.1%}",
    )  # fmt: skip
    print("appeared range", meas.appeared.min(), meas.appeared.max())
    lk = pd.read_csv(inservice)
    M = pd.read_csv(out / "A_matches.csv")
    ms = pd.read_csv(out / "A_matched_segments.csv")
    lk["year"] = lk.in_service.str[:4].astype(float)
    ms = ms.merge(meas, on="segment_id")
    # --- geometry of measured segments (for corridor sharing between named lines, and old lines near new ones)
    geo = pd.concat(
        [
            pyogrio.read_dataframe(f, layer="segments", columns=["segment_id"], where="has_comparison = 1")
            for f in sorted(glob.glob(str(cfg.S / "[0-9][0-9]_*.gpkg")))
        ]
    )
    g = dict(zip(geo.segment_id, geo.geometry.values))
    newids = ms.segment_id.values
    tree = shapely.STRtree([g[i] for i in newids])

    def near_new(ids, dist):
        pts = shapely.points(meas.set_index("segment_id").loc[ids, ["x", "y"]].values)
        return tree.query(pts, predicate="dwithin", distance=dist)  # (point index, new-segment index)

    # co-location of each named pipeline with an EARLIER named pipeline (midpoint within 100 m of its line)
    yr = dict(zip(lk.id, lk.year))
    pid = ms.pipeline_id.values
    idx = near_new(ms.segment_id.values, 100.0)
    earlier = {}
    for a, b in zip(*idx):
        if pid[a] != pid[b] and pd.notna(yr[pid[b]]) and pd.notna(yr[pid[a]]) and yr[pid[b]] < yr[pid[a]]:
            earlier.setdefault(a, set()).add(pid[b])
    ms["near_earlier_named"] = [
        ";".join(lk.set_index("id").loc[sorted(earlier[i]), "name"].str.split(" \\(").str[0]) if i in earlier else ""
        for i in range(len(ms))
    ]
    later = {}
    for a, b in zip(*idx):
        if pid[a] != pid[b] and pd.notna(yr[pid[b]]) and pd.notna(yr[pid[a]]) and yr[pid[b]] > yr[pid[a]]:
            later.setdefault(a, set()).add(pid[b])
    ms["near_later_named"] = [
        ";".join(lk.set_index("id").loc[sorted(later[i]), "name"].str.split(" \\(").str[0]) if i in later else ""
        for i in range(len(ms))
    ]

    # --- per-pipeline scores
    def wmed(v):
        v = np.sort(np.asarray(v))
        return float(v[(len(v) - 1) // 2]) if len(v) else np.nan  # lower median, segments are about 1 km each

    rows = []
    for _, r in lk.iterrows():
        s = ms[ms.pipeline_id == r.id]
        q = M.set_index("id").loc[r.id, "match_quality"]
        d = s[s.appeared.notna()]
        off = (d.appeared - r.year).values
        conf_extra = 0 if r.confidence == "high" else 1
        scorable = (q != "unmatched") and pd.notna(r.year) and (2012 <= r.year <= 2025) and s.km.sum() >= 20
        why = "" if scorable else (
            "no RRC match" if q == "unmatched"
            else "no in-service date" if pd.isna(r.year)
            else "in service before rule 1 can date (first datable spring 2011)" if r.year < 2012
            else "built after last datable spring (2024)" if r.year > 2025
            else "under 20 measured km"
        )  # fmt: skip
        med = wmed(d.appeared) if len(d) >= 3 else np.nan
        row = dict(
            id=r.id,
            pipeline=r["name"],
            in_service=r.in_service,
            confidence=r.confidence,
            match_quality=q,
            scorable=scorable,
            not_scorable_why=why,
            measured_km=round(s.km.sum(), 1),
            crop_km=round(s.loc[s.mostly_crops == True, "km"].sum(), 1),
            dated_km=round(d.km.sum(), 1),
            dated_share=round(d.km.sum() / s.km.sum(), 3) if len(s) else np.nan,
            share_corridor_shared_50m=round((s.n_lines >= 2).mean(), 2) if len(s) else np.nan,
            share_near_earlier_named_100m=round((s.near_earlier_named != "").mean(), 2) if len(s) else np.nan,
            median_appeared=med,
            median_offset=med - r.year if pd.notna(med) else np.nan,
            share_dated_km_within_pm1=round(np.mean(np.abs(off) <= 1), 2) if len(off) else np.nan,
            offsets_q25_q75=f"{np.percentile(off, 25):.0f} to {np.percentile(off, 75):.0f}" if len(off) else "",
        )
        for tol in (0, 1, 2):
            w = tol + conf_extra
            row[f"dated_pm{tol}"] = bool(scorable and pd.notna(med) and abs(med - r.year) <= w)
        rows.append(row)
    S = pd.DataFrame(rows)
    S.to_csv(out / "A_scores.csv", index=False)
    pd.set_option("display.width", 280)
    pd.set_option("display.max_colwidth", 45)
    print(S[["id", "pipeline", "in_service", "confidence", "match_quality", "scorable", "measured_km", "dated_share", "median_appeared", "median_offset", "share_dated_km_within_pm1", "share_near_earlier_named_100m", "dated_pm0", "dated_pm1", "dated_pm2", "not_scorable_why"]].to_string(index=False))  # fmt: skip
    sc = S[S.scorable]
    print(
        "\nscorable pipelines:",
        len(sc),
        "| dated at +-0/+-1/+-2 (medium/low confidence get one extra year):",
        int(sc.dated_pm0.sum()),
        int(sc.dated_pm1.sum()),
        int(sc.dated_pm2.sum()),
    )
    ex = sc[sc.match_quality != "uncertain"]
    print("excluding uncertain matches:", len(ex), "| dated +-1:", int(ex.dated_pm1.sum()))
    hi = sc[sc.confidence == "high"]
    print("high-confidence dates only:", len(hi), "| dated +-1:", int(hi.dated_pm1.sum()))
    # strict: no confidence widening
    strict = sc.apply(lambda r: pd.notna(r.median_appeared) and abs(r.median_offset) <= 1, axis=1)
    print("strict +-1 for every pipeline (no widening):", int(strict.sum()), "of", len(sc))
    print(
        "km: scorable measured",
        round(sc.measured_km.sum()),
        "dated",
        round(sc.dated_km.sum()),
        f"share {sc.dated_km.sum() / sc.measured_km.sum():.1%}",
    )
    offs = np.concatenate(
        [
            (ms[(ms.pipeline_id == i) & ms.appeared.notna()].appeared - lk.set_index("id").loc[i, "year"]).values
            for i in sc.id
        ]
    )
    print(
        "pooled dated-segment offsets: median",
        np.median(offs),
        "IQR",
        np.percentile(offs, [25, 75]),
        f"share within +-1: {np.mean(np.abs(offs) <= 1):.1%}",
    )
    print("median of per-pipeline median offsets:", sc.median_offset.median())
    # bootstrap pipelines
    rng = np.random.default_rng(392)
    n = len(sc)
    dd = sc.dated_pm1.values.astype(float)
    km = sc.measured_km.values
    dk = sc.dated_km.values
    b1, b2 = [], []
    for _ in range(2000):
        i = rng.integers(0, n, n)
        b1.append(dd[i].mean())
        b2.append(dk[i].sum() / km[i].sum())
    print(
        f"dated share of pipelines (+-1): {dd.mean():.0%} [{np.percentile(b1, 2.5):.0%}, {np.percentile(b1, 97.5):.0%}] (2,000 pipeline resamples, n={n})"
    )
    print(f"km share dated: {dk.sum() / km.sum():.1%} [{np.percentile(b2, 2.5):.1%}, {np.percentile(b2, 97.5):.1%}]")
    # --- false positives: likely-old lines of the same operators and commodities
    ops = set(ms.OPER_NM.dropna())
    cmd = set(ms.commodity_group.dropna())
    newsys = set(zip(ms.OPER_NM, ms.SYS_NM))
    old = meas[meas.OPER_NM.isin(ops) & meas.commodity_group.isin(cmd) & ~meas.segment_id.isin(ms.segment_id)].copy()
    yc = old.SUBSYS_NM.fillna("").str.extract(r"^((?:19|20)\d{2})\d{2,5}\b")[0].astype(float)
    old = old[
        ~pd.Series(list(zip(old.OPER_NM, old.SYS_NM)), index=old.index).isin(newsys)
    ]  # drop every system that holds a named new line
    old = old[~(yc.reindex(old.index) >= 2005)]  # drop subsystems whose name code says 2005 or later
    old = old[old.T4PERMIT.astype(str) < "08000"]  # keep permits issued before about 2011
    old = old[~old.SUBSYS_NM.fillna("").str.upper().str.contains("BAHIA|DAYTONA|EXPANSION|LOOP|NEW |202|201")]
    print("\nold comparison set: operators", old.OPER_NM.nunique(), "segments", len(old), "km", round(old.km.sum()))
    i = near_new(old.segment_id.values, 200.0)
    nearset = set(old.segment_id.values[np.unique(i[0])])
    old["near_new_200m"] = old.segment_id.isin(nearset)

    def rate(x):
        return x.loc[x.appeared.notna(), "km"].sum() / x.km.sum()

    rb = []
    perm = old.T4PERMIT.astype(str).values
    up = np.unique(perm)
    code = np.searchsorted(up, perm)
    dkm = np.where(old.appeared.notna(), old.km, 0.0)
    kmv = old.km.values
    for _ in range(2000):  # same generator as the pipeline bootstrap above: its draws continue
        mlt = np.bincount(rng.integers(0, len(up), len(up)), minlength=len(up))[code]
        rb.append((dkm * mlt).sum() / (kmv * mlt).sum())
    far = old[~old.near_new_200m]
    print(
        f"old lines dated share: all {rate(old):.2%} [{np.percentile(rb, 2.5):.2%}, {np.percentile(rb, 97.5):.2%}] (resampling T-4 permits) | away from new named lines (>200 m) {rate(far):.2%} ({round(far.km.sum())} km) | within 200 m of a new named line {rate(old[old.near_new_200m]):.2%} ({round(old[old.near_new_200m].km.sum())} km)"
    )
    print(
        f"statewide base rate (all measured, after crop filter): {rate(meas):.2%} by km; before crop filter {meas.loc[meas.appeared_before_crop_filter.notna(), 'km'].sum() / meas.km.sum():.2%}"
    )
    print(
        f"named new pipelines (scorable) dated km share {sc.dated_km.sum() / sc.measured_km.sum():.1%}; ratio to old lines {sc.dated_km.sum() / sc.measured_km.sum() / rate(old):.1f}x, to far-from-new old lines {sc.dated_km.sum() / sc.measured_km.sum() / rate(far):.1f}x"
    )
    od = old[old.appeared.notna()]
    print("old-line dates by spring:", od.appeared.value_counts().sort_index().astype(int).to_dict())
    print(
        "old-line dated km by operator (top 8):",
        od.groupby("OPER_NM").km.sum().sort_values(ascending=False).head(8).round(0).to_dict(),
    )
    return ms


# ---------------------------------------------------------------------------------------------------------- STEP 6
def step6_checks(ms, inservice, out):
    """STEP 6: chance check (random in-service years), corridor attribution, misses explained; adds columns to
    A_scores.csv (read back from the file STEP 5 wrote, as the log did)."""
    S = pd.read_csv(out / "A_scores.csv")
    lk = pd.read_csv(inservice)
    lk["year"] = lk.in_service.str[:4].astype(float)
    yr = dict(zip(lk.id, lk.year))
    nm = dict(zip(lk.id, lk.name.str.split(" \\(").str[0]))
    # 1) chance: give every scorable pipeline a random in-service year 2012-2025 (its own dated segments fixed)
    sc = S[S.scorable].copy()
    rng = np.random.default_rng(392)
    med = sc.median_appeared.values
    w = np.where(sc.confidence == "high", 1, 2)
    hits = [
        int(np.sum(np.abs(med - rng.integers(2012, 2026, len(sc))) <= w)) for _ in range(5000)
    ]  # NaN medians never hit
    obs = int(sc.dated_pm1.sum())
    print(
        f"chance check: random years give {np.mean(hits):.1f} dated of {len(sc)} (95% {np.percentile(hits, 2.5):.0f}-{np.percentile(hits, 97.5):.0f}); observed {obs}; P(random >= observed) = {np.mean(np.array(hits) >= obs):.4f}"
    )
    # 2) stricter: also require at least 5% of measured km dated
    sc["dated_pm1_and_5pct"] = sc.dated_pm1 & (sc.dated_share >= 0.05)
    print("dated (+-1 widened) AND at least 5% of km dated:", int(sc.dated_pm1_and_5pct.sum()), "of", len(sc))
    # 3) corridor attribution for pipelines laid beside an earlier named line
    ex = []
    for i in S.id:
        s = ms[ms.pipeline_id == i]
        nearE = s[s.near_earlier_named != ""]
        if len(nearE) == 0:
            ex.append(("", np.nan, np.nan, np.nan))
            continue
        first = nearE.near_earlier_named.str.split(";").explode().value_counts().index[0]
        fid = [k for k, v in nm.items() if v == first][0]
        dn = nearE[nearE.appeared.notna()]
        df_ = s[(s.near_earlier_named == "") & s.appeared.notna()]
        ex.append((
            first,
            round(len(dn) / len(nearE), 3),
            float(np.sort(dn.appeared)[(len(dn) - 1) // 2]) - yr[fid] if len(dn) >= 3 else np.nan,
            round(len(df_) / max(len(s) - len(nearE), 1), 3),
        ))  # fmt: skip
    S["main_earlier_neighbour"] = [e[0] for e in ex]
    S["dated_share_near_earlier"] = [e[1] for e in ex]
    S["near_earlier_median_offset_vs_that_line"] = [e[2] for e in ex]
    S["dated_share_not_near_earlier"] = [e[3] for e in ex]
    # 4) misses: crop share, main ecoregion
    eco = ms.groupby("pipeline_id").ecoregion.agg(lambda x: x.value_counts().index[0])
    crop = ms.groupby("pipeline_id").mostly_crops.mean()
    S["main_ecoregion"] = S.id.map(eco)
    S["share_mostly_crops"] = S.id.map(crop).round(2)
    S = S.merge(sc[["id", "dated_pm1_and_5pct"]], on="id", how="left")
    S["dated_pm1_and_5pct"] = S.dated_pm1_and_5pct.fillna(False).astype(bool)
    S.to_csv(out / "A_scores.csv", index=False)
    pd.set_option("display.width", 280)
    pd.set_option("display.max_colwidth", 40)
    print(S[["pipeline", "scorable", "dated_pm1", "dated_share", "median_offset", "main_earlier_neighbour", "share_near_earlier_named_100m", "dated_share_near_earlier", "near_earlier_median_offset_vs_that_line", "dated_share_not_near_earlier", "main_ecoregion", "share_mostly_crops"]].to_string(index=False))  # fmt: skip


# ---------------------------------------------------------------------------------------------------------- STEP 7b
def step7b_figure(ms, inservice, out):
    """STEP 7b: A_offsets.png (the final layout; STEPS 6 and 7 drew earlier ones)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    S = pd.read_csv(out / "A_scores.csv")
    lk = pd.read_csv(inservice)
    lk["year"] = lk.in_service.str[:4].astype(float)
    yr = dict(zip(lk.id, lk.year))
    nm = dict(
        zip(
            lk.id,
            lk.name.str.split(" \\(").str[0].str.replace(" Pipeline", "").str.replace(" 24-inch expansion", " 24 in"),
        )
    )
    F = S[S.scorable].sort_values(["in_service", "id"], ascending=False)
    fig, ax = plt.subplots(figsize=(12, 8.5), dpi=150)
    ax.axvspan(-1.5, 1.5, color="#e8eef7", zorder=0)
    ax.axvline(0, color="#9aa7b8", lw=1, zorder=1)
    labs = []
    for k, (_, r) in enumerate(F.iterrows()):
        s = ms[(ms.pipeline_id == r.id) & ms.appeared.notna()]
        off = (s.appeared - yr[r.id]).value_counts()
        ax.scatter(
            off.index,
            [k] * len(off),
            s=12 + off.values * 9,
            color="#7f8c9d",
            alpha=0.75,
            edgecolor="white",
            lw=0.8,
            zorder=2,
        )
        if pd.notna(r.median_offset):
            ax.plot(
                [r.median_offset] * 2,
                [k - 0.35, k + 0.35],
                color="#c0392b" if r.dated_pm1 else "#222222",
                lw=3,
                zorder=3,
            )
        labs.append(f"{nm[r.id]} ({r.in_service[:4]})")
        ax.text(
            12.6, k, f"{r.dated_share:.0%} of {r.measured_km:.0f} km", ha="left", va="center", fontsize=9, color="#555"
        )
    ax.set_yticks(range(len(F)))
    ax.set_yticklabels(labs, fontsize=10)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(-14, 12.4)
    ax.set_ylim(-0.8, len(F) - 0.2)
    ax.set_xlabel("Spring the strip appeared minus in-service year (years)", fontsize=10.5)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    fig.text(
        0.01,
        0.975,
        f"Rule 1 dates {int(F.dated_pm1.sum())} of {len(F)} measurable new Texas pipelines to their construction",
        fontsize=14,
        va="top",
    )
    fig.text(
        0.01,
        0.94,
        "Grey dots: dated 1 km segments (bigger = more). Bar: median; red = inside the window (shaded = +-1 year; +-2 for medium/low-confidence dates).\nRight: share of measured km with a date. Black bars: Cactus II, Whistler, Wink to Webster, Lone Star Express sit in older corridors.",
        fontsize=9,
        color="#555",
        va="top",
    )
    plt.subplots_adjust(left=0.26, right=0.88, top=0.88, bottom=0.07)
    fig.savefig(out / "A_offsets.png")
    print("figure redrawn")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=cfg.R / ORIGINAL, help=f"output folder (default results/{ORIGINAL})")
    ap.add_argument(
        "--inservice",
        type=Path,
        default=Path(__file__).resolve().parent / "inputs" / "A_pipelines_inservice.csv",
        help="the hand-made in-service lookup (default: analysis/exploration/inputs/, a copy of the saved one)",
    )
    ap.add_argument(
        "--overwrite-saved", action="store_true", help="write into a folder that holds the saved run_log_A.txt"
    )
    a = ap.parse_args(argv)
    out = a.out
    if (out / "run_log_A.txt").exists() and not a.overwrite_saved:
        raise SystemExit(
            f"{out} holds the saved results (run_log_A.txt). Name another folder with --out, or pass --overwrite-saved."
        )
    out.mkdir(parents=True, exist_ok=True)
    with logged_run(
        out,
        "run_log_A_rebuild.txt",
        inputs={"strips": STRIPS, "sharing": SHARING, "inservice_lookup": a.inservice},
        script=__file__,
        json_name="provenance_A.json",
    ):
        seg = load_attributes()
        lk = pd.read_csv(a.inservice)
        print("==================== step4_match ====================", flush=True)
        step4_match(seg, lk, out)
        print("==================== step5_score ====================", flush=True)
        ms = step5_score(seg, a.inservice, out)
        print("==================== step6_checks ====================", flush=True)
        step6_checks(ms, a.inservice, out)
        print("==================== step7b_figure ====================", flush=True)
        step7b_figure(ms, a.inservice, out)


if __name__ == "__main__":
    main()
