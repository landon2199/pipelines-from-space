"""The spill test spill by spill: what the satellites found at each spill, for the team to check by hand in photos.

Joins every spill's own results: the plan D37 data rules (kept or left out, and why; how its pipe was found; rule 5,
land where a spill can show), the synthetic-control detector's score (D38, the detector to quote; flagged at -2 or
lower), and the older measures (E1: spill circle minus its matched spots, 50 m circle, strict matching; D29 score),
from Landsat (2010 on) and Sentinel-2 (mid-2018 on). Writes one Excel file into outputs/checks.
Usage: python spill_preview.py [--out <xlsx path>]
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
from common.config import AGENT, R, S, SPILL_R  # noqa: E402

LANDSAT = SPILL_R / "spills_landsat_2010"
FLAG = -2.0
SYNTH = "every spill with 4 springs before"


def scores(path: Path, **only) -> pd.DataFrame:
    d = pd.read_csv(path)
    for k, v in only.items():
        d = d[d[k] == v]
    d = d[d["kind"] == "spill"]
    return d.pivot_table(index="spill_id", columns="index", values="score", aggfunc="first")


def flag(s: pd.Series) -> np.ndarray:
    return np.where(s.isna(), "not measured", np.where(s <= FLAG, "FLAGGED", "not flagged"))


def main(a):
    out = a.out.resolve()
    lst = pyogrio.read_dataframe(S / "spills_2010.gpkg", layer="spills_matched", read_geometry=False)
    t = lst[["spill_id", "report_number", "date", "barrels", "commodity_group", "cause", "ecoregion"]].copy()
    t["date"] = pd.to_datetime(t["date"]).dt.date
    le = pd.read_csv(LANDSAT / "effects_50m_strict_hidden_until_photo_check.csv")
    le = le.pivot_table(index="spill_id", columns="index", values="E1", aggfunc="first")
    ls = scores(LANDSAT / "detection_scores_hidden_until_photo_check.csv", circle="50m", matching="strict")
    se = pd.read_csv(SPILL_R / "spills_9springs" / "effects.csv").pivot_table(
        index="spill_id", columns="index", values="E1"
    )
    ss = scores(SPILL_R / "spill_detection" / "scores_hidden_until_photo_check.csv")
    s2_ids = pd.read_parquet(AGENT / "spills.parquet", columns=["spill_id", "report_number"])
    same = t.merge(s2_ids, on=["spill_id", "report_number"], how="left", indicator=True)["_merge"].eq("both").to_numpy()

    # plan D37: data rules 2-3 (right line, can show, on the pipe) and 5 (land where a spill can show)
    rules = data_rules.spill_rules(lst).set_index("spill_id")
    audit = data_rules.line_audit(S / "spills_2010.gpkg").set_index("spill_id")
    land = data_rules.landcover_rule("spills_2010").set_index("site_id")
    site = t["spill_id"] + "_spill"
    t["Kept by data rules 2-3 (D37)"] = t["spill_id"].map(rules["keep"]).map({True: "kept", False: "left out"})
    t["Left out because"] = t["spill_id"].map(rules["left_out_because"]).fillna("")
    t["Land at the spill (rule 5)"] = site.map(land["land_ok"]).map({True: "can show", False: "left out"})
    t["Rule 5: left out because"] = site.map(land["land_left_out_because"]).fillna("")

    # plan D38: the synthetic-control detector, every spill it can score (the detector to quote)
    syn = pd.read_csv(R / "spill_detector_synth" / "scores.csv")
    syn = syn[(syn["comparison"] == SYNTH) & (syn["kind"] == "spill")]
    ls_s = syn[syn["record"] == "Landsat"].set_index("spill_id")["S"]
    st = pyogrio.read_dataframe(S / "spills_statewide.gpkg", layer="spills_matched", read_geometry=False)
    s2_s = (
        syn[syn["record"] == "Sentinel-2"]
        .merge(st[["spill_id", "report_number"]], on="spill_id")
        .set_index("report_number")["S"]
    )
    t["Detector score, Landsat (D38)"] = t["spill_id"].map(ls_s).round(2)
    t["Detector flag, Landsat (D38)"] = flag(t["Detector score, Landsat (D38)"])
    t["Detector score, Sentinel-2 (D38)"] = t["report_number"].map(s2_s).round(2)
    t["Detector flag, Sentinel-2 (D38)"] = flag(t["Detector score, Sentinel-2 (D38)"])
    t["Pipe found by (line audit)"] = t["spill_id"].map(audit["corrected_by"])
    t["State product code differs from PHMSA"] = (
        t["spill_id"].map(audit["product_code_conflict"]).map({True: "yes", False: ""})
    )
    t["Crops or hay (% of 50 m circle)"] = (100 * site.map(land["crop_or_hay_share"])).round(0)
    t["Open water (%)"] = (100 * site.map(land["water_share"])).round(0)
    t["Impervious (%)"] = site.map(land["impervious_pct"]).round(0)

    # older measures, kept for comparison
    cols = {
        "Landsat NDVI change (E1)": t["spill_id"].map(le.get("NDVI")),
        "Landsat bare soil change (BSI E1)": t["spill_id"].map(le.get("BSI")),
        "Older score, Landsat NDVI (D29)": t["spill_id"].map(ls.get("NDVI")),
        "Sentinel-2 NDVI change (E1)": np.where(same, t["spill_id"].map(se.get("NDVI")), np.nan),
        "Sentinel-2 red-edge change (NDRE E1)": np.where(same, t["spill_id"].map(se.get("NDRE")), np.nan),
        "Older score, Sentinel-2 NDVI (D29)": np.where(same, t["spill_id"].map(ss.get("NDVI")), np.nan),
        "Older score, Sentinel-2 NDRE (D29)": np.where(same, t["spill_id"].map(ss.get("NDRE")), np.nan),
    }
    for k, v in cols.items():
        t[k] = pd.to_numeric(pd.Series(v, index=t.index), errors="coerce").round(4)
    t["Older flag, Landsat (D29)"] = flag(t["Older score, Landsat NDVI (D29)"])
    t["Older flag, Sentinel-2 (D29, NDVI or NDRE)"] = np.where(
        t["Older score, Sentinel-2 NDVI (D29)"].isna() & t["Older score, Sentinel-2 NDRE (D29)"].isna(),
        "not measured",
        np.where(
            (t["Older score, Sentinel-2 NDVI (D29)"] <= FLAG) | (t["Older score, Sentinel-2 NDRE (D29)"] <= FLAG),
            "FLAGGED",
            "not flagged",
        ),
    )
    t = t.sort_values("date")

    det = pd.read_csv(R / "spill_detector_synth" / "detectors.csv").set_index(["record", "comparison", "detector"])
    rate = det.loc[("Landsat", SYNTH, "synthetic control")]
    counts = pd.DataFrame(
        {
            "": [
                "Spills on the list (matched to a line)",
                "Kept by data rules 2-3 (D37)",
                "On land where a spill can show (rule 5)",
                "Scored by the detector, Landsat (D38)",
                "Flagged by the detector, Landsat (D38)",
                "Scored by the detector, Sentinel-2 (D38)",
                "Flagged by the detector, Sentinel-2 (D38)",
            ],
            "Count": [
                len(t),
                int((t["Kept by data rules 2-3 (D37)"] == "kept").sum()),
                int((t["Land at the spill (rule 5)"] == "can show").sum()),
                int(t["Detector score, Landsat (D38)"].notna().sum()),
                int((t["Detector flag, Landsat (D38)"] == "FLAGGED").sum()),
                int(t["Detector score, Sentinel-2 (D38)"].notna().sum()),
                int((t["Detector flag, Sentinel-2 (D38)"] == "FLAGGED").sum()),
            ],
        }
    )
    readme = pd.DataFrame(
        {
            "How to read this": [
                "What the satellites found at each reported spill, to check by hand against the aerial photos. One row per "
                "spill on the Landsat list (2010 on). First results, not findings.",
                "Data rules (plan D37): 'kept' = on the pipe its PHMSA report names, something reached soil or water or it "
                "burned, and on the pipe rather than at a station. Rule 5: 'can show' = its 50 m circle is less than half "
                "crops or hay, under 10% open water and no more than 10% paved (NLCD from before the spill).",
                f"Detector score (D38, the detector to quote): how far the spill site fell below a blend of the 10 sites that "
                f"tracked it best before the spill, in units of how well the blend tracked it. FLAGGED = {FLAG:g} or lower. In "
                f"the tests (Landsat, {int(rate['real_spills'])} spills), {rate['flagged_at_minus2']:.0%} of real spills and "
                f"{rate['fake_flagged_at_minus2']:.0%} of fake spills were flagged, so a flag is a lead to check, not proof, and "
                "no flag doesn't mean no damage. 'not measured' = left out by the rules, or not enough clear springs.",
                "Pipe found by: how the spill's pipe was confirmed or corrected (PHMSA's pipe name first, then the nearest line "
                "of its product). The Railroad Commission's codes are kept as published.",
                "Older measures, kept for comparison: change (E1) = the spill site minus its matched spots on the same line, "
                "first spring after minus the springs before (negative NDVI or NDRE = lost more plant cover than nearby; "
                "positive BSI = more bare soil). Older score (D29) = that drop in units of normal spring-to-spring spread.",
                "Landsat: 50 m circle, springs 2008-2026. Sentinel-2: 50 m circle, springs 2018-2026, spills since mid-2018.",
            ]
        }
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(out, engine="openpyxl") as x:
        readme.to_excel(x, sheet_name="Read me", index=False)
        counts.to_excel(x, sheet_name="Counts", index=False)
        t.to_excel(x, sheet_name="Spills", index=False)
        for ws in x.book.worksheets:
            ws.freeze_panes = "A2"
            for col in ws.columns:
                ws.column_dimensions[col[0].column_letter].width = min(
                    80 if ws.title == "Read me" else 24, max(len(str(c.value or "")) for c in col) + 2
                )
    print(f"wrote {out}")
    print(counts.to_string(index=False))


P_SHARED = AGENT.parents[1]
if __name__ == "__main__":
    from common.config import retired

    retired(
        "analysis/spill_preview.py",
        "It writes 'Spill results by spill.xlsx' by the Oct 11 rules (170 spills); that workbook was taken out of the shared folder on Nov 14.",
        "the spills layer of the Project database (publish/project_database.py): 172 events",
    )
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=P_SHARED / "outputs" / "checks" / "Spill results by spill.xlsx")
    main(ap.parse_args())
