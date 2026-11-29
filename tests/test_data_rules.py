"""Tests for analysis/data_rules.py (plan D37) on made-up data. Run from the repository folder: python -m pytest tests"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import data_rules  # noqa: E402

YEARS = np.arange(2008, 2027)


def series(seg, values):
    return pd.DataFrame({"segment_id": seg, "year": YEARS, "diff_same_lc": values})


def test_a_new_strip_is_found_and_its_springs_before_left_out():
    rng = np.random.default_rng(0)
    new = np.where(YEARS >= 2019, -0.08, 0.0) + rng.normal(0, 0.004, len(YEARS))  # dug in 2019
    old = -0.08 + rng.normal(0, 0.004, len(YEARS))  # there all along
    flat = rng.normal(0, 0.004, len(YEARS))  # grass: never shows
    d = pd.concat([series("new", new), series("old", old), series("flat", flat)])
    s = data_rules.strip_appeared(d).set_index("segment_id")
    assert s.loc["new", "appeared"] == 2019
    assert np.isnan(s.loc["old", "appeared"]) and np.isnan(s.loc["flat", "appeared"])
    kept = data_rules.before_strip_removed(d, s.reset_index()[["segment_id", "appeared"]])
    assert kept.loc[kept["segment_id"] == "new", "year"].min() == 2019
    assert (kept["segment_id"] != "new").sum() == 2 * len(YEARS)  # the others keep every spring


def test_spill_rules_flag_wrong_product_nothing_reached_and_stations(monkeypatch):
    m = pd.DataFrame(
        {
            "spill_id": list("abcdef"),
            "report_number": list("123456"),
            "commodity": ["CRUDE OIL", "CRUDE OIL", "REFINED AND/OR PETROLEUM PRODUCT"] + ["CRUDE OIL"] * 3,
            "commodity_group": ["Crude oil", "Natural gas", "Refined product"] + ["Crude oil"] * 3,
        }
    )
    ph = pd.DataFrame(
        {
            "report_number": list("123456"),
            "SOIL_CONTAMINATION": ["YES", "YES", "NO", "YES", "NO", "NO"],
            "WATER_CONTAM_IND": ["NO", "NO", "NO", "NO", "YES", "NO"],
            "IGNITE_IND": ["NO", "NO", "NO", "NO", "NO", "YES"],
            "SYSTEM_PART_INVOLVED": ["ONSHORE PIPELINE, INCLUDING VALVE SITES"] * 3
            + ["ONSHORE PUMP/METER STATION EQUIPMENT AND PIPING"]
            + ["ONSHORE PIPELINE, INCLUDING VALVE SITES"] * 2,
        }
    )
    monkeypatch.setattr(data_rules, "phmsa", lambda: ph)
    r = data_rules.spill_rules(m).set_index("spill_id")
    assert list(r["keep"]) == [True, False, False, False, True, True]  # e: reached water; f: burned
    assert r.loc["b", "left_out_because"] == "line carries a different product"
    assert r.loc["c", "left_out_because"] == "nothing reached soil or water, no fire"
    assert r.loc["d", "left_out_because"] == "at a station or tank farm"


def test_spread_by_ecoregion_uses_its_own_or_the_statewide():
    t = pd.DataFrame({"v": np.r_[np.ones(25), 3 * np.ones(25), 10 * np.ones(5)]})
    eco = pd.Series(["dry"] * 25 + ["wet"] * 25 + ["tiny"] * 5)
    sp = data_rules.spread_by_ecoregion(t, eco, lambda g: float(g["v"].mean()))
    statewide = t["v"].mean()
    assert (sp[:25] == 1).all() and (sp[25:50] == 3).all() and np.allclose(sp[50:], statewide)


def test_landcover_rule_leaves_out_farm_water_and_pavement(tmp_path, monkeypatch):
    lc = pd.DataFrame(
        {
            "source": "spills_2010_v2",
            "site_id": ["ok", "farm", "edge", "water", "road", "other"],
            "site": "regional",
            "crop_or_hay_share": [0.2, 0.6, 0.5, 0.0, 0.0, 0.9],
            "water_share": [0.0, 0.0, 0.0, 0.1, 0.0, 0.0],
            "impervious_pct": [3.0, 0.0, 0.0, 0.0, 10.5, 0.0],
        }
    )
    lc.loc[5, "source"] = "spills_statewide_v2"  # another GeoPackage's site: not read
    f = tmp_path / "lc.csv"
    lc.to_csv(f, index=False)
    monkeypatch.setattr(data_rules, "LANDCOVER", f)
    r = data_rules.landcover_rule("spills_2010").set_index("site_id")  # the v1 stem reads its v2 rows
    assert list(r.index) == ["ok", "farm", "edge", "water", "road"]
    assert r["land_ok"].to_dict() == {"ok": True, "farm": False, "edge": False, "water": False, "road": False}
    assert r.loc["water", "land_left_out_because"] == "open water"
    assert r.loc["road", "land_left_out_because"] == "paved or built"
    assert data_rules.land_ok_sites("spills_2010_v2") == {"ok"}


def test_landcover_rule_leaves_out_a_site_with_no_land_cover(tmp_path, monkeypatch):
    lc = pd.DataFrame(
        {
            "source": "spills_2010_v2",
            "site_id": ["ok", "none"],
            "site": "regional",
            "crop_or_hay_share": [0.0, np.nan],
            "water_share": [0.0, np.nan],
            "impervious_pct": [0.0, np.nan],
        }
    )
    f = tmp_path / "lc.csv"
    lc.to_csv(f, index=False)
    monkeypatch.setattr(data_rules, "LANDCOVER", f)
    r = data_rules.landcover_rule("spills_2010_v2").set_index("site_id")
    assert r["land_ok"].to_dict() == {"ok": True, "none": False}
    assert r.loc["none", "land_left_out_because"] == "no land cover"
