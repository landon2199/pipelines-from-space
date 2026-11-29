"""H3's tests (common.stats and spills.py) on made-up spills with a known answer.

The first version (Oct 18, commit 3de08b2) checked false alarms only with independent noise. The independent review the
same day showed that real rings are highly correlated next to each other and that spills fade at different rates, which
makes Page's L test and a random-intercept mixed model too liberal; these tests now check the main (two-stage) test
under that structure, the placebo-in-space control with fakes that mirror each other, co-located spills and the
spring timing."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from common.stats import RING_DISTANCE_M, ordered_effect_tests, placebo_in_space, slope_test, unit_slopes

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
spills = pytest.importorskip("spills")
RINGS = ["0-25", "25-50", "50-100", "100-200"]
LOGD = np.log10([RING_DISTANCE_M[r] for r in RINGS])


def made_up(n, seed, mean_slope=0.0, slope_sd=0.0, rho=0.0, sd=(0.03, 0.03, 0.03, 0.03)):
    """n spills x 4 rings: a spill level, a per-spill slope on log10 distance (mean mean_slope, spread slope_sd), and
    ring noise with correlation rho between neighboring rings (rho^|i-j|) and standard deviations sd."""
    rng = np.random.default_rng(seed)
    sd = np.asarray(sd)
    cov = np.array([[rho ** abs(i - j) for j in range(4)] for i in range(4)]) * np.outer(sd, sd)
    slope = rng.normal(mean_slope, slope_sd, (n, 1))
    x = rng.normal(0, 0.03, (n, 1)) + slope * (LOGD - LOGD.mean()) + rng.multivariate_normal(np.zeros(4), cov, n)
    return pd.DataFrame(x, columns=RINGS)


def test_ring_distances_are_area_weighted():
    assert [round(RING_DISTANCE_M[r], 2) for r in RINGS] == [16.67, 38.89, 77.78, 155.56]


def test_unit_slopes_recover_a_known_slope():
    w = pd.DataFrame([0.05 * (LOGD - LOGD.mean()) - 0.02, 0.10 * LOGD], columns=RINGS, index=["a", "b"])
    assert unit_slopes(w).round(10).tolist() == [0.05, 0.10]


def test_a_real_fall_off_is_found():
    t = ordered_effect_tests(
        made_up(40, 1, mean_slope=0.06, slope_sd=0.03, rho=0.9), np.random.default_rng(0), boot=500
    )
    assert t["n"] == 40 and t["slopes"]["t_p"] < 0.001 and t["slopes"]["wilcoxon_p"] < 0.001
    assert t["slopes"]["t_lo95"] > 0 and t["slopes"]["bca_lo95"] > 0
    assert t["pairs"][0]["inner"] == "0-25" and t["pairs"][0]["outer"] == "25-50"


def test_the_main_test_keeps_about_five_percent_false_alarms_where_page_does_not():
    """No fall-off on average, but correlated neighboring rings (0.9), noisier inner rings and spills that fade at
    different rates: the two-stage test stays near 5%; Page's L, which assumes exchangeable rings, does not."""
    rng = np.random.default_rng(7)
    main, page = [], []
    for s in range(300):
        d = made_up(40, s, slope_sd=0.04, rho=0.9, sd=(0.05, 0.04, 0.03, 0.03))
        main.append(slope_test(unit_slopes(d), rng, boot=50)["t_p"] < 0.05)
        from scipy.stats import page_trend_test

        page.append(page_trend_test(d.to_numpy(), predicted_ranks=[1, 2, 3, 4]).pvalue < 0.05)
    assert 0.02 <= np.mean(main) <= 0.09
    assert np.mean(page) > np.mean(main) + 0.03


def test_a_reversed_fall_off_is_not_counted():
    t = ordered_effect_tests(made_up(40, 2, mean_slope=-0.06, rho=0.5), np.random.default_rng(0), boot=200)
    assert t["slopes"]["t_p"] > 0.9 and t["slopes"]["mean_slope"] < 0


def test_only_spills_measured_in_every_ring_count():
    d = made_up(20, 3, mean_slope=0.05)
    d.iloc[:4, 2] = np.nan
    assert ordered_effect_tests(d, np.random.default_rng(0), boot=100)["n"] == 16
    assert ordered_effect_tests(d.iloc[:4], np.random.default_rng(0)) == {"rings": RINGS, "n": 0}


def mirror_fakes(n, seed, mean_slope=0.0):
    """Two fakes per spill that are exact mirror images (a two-spot spill's fakes), plus each spill's real slope."""
    rng = np.random.default_rng(seed)
    real = pd.Series(rng.normal(mean_slope, 0.04, n), index=[f"S{i}" for i in range(n)])
    f = rng.normal(0, 0.04, n)
    fakes = pd.Series(
        np.concatenate([f, -f]),
        index=pd.MultiIndex.from_tuples([(s, "a") for s in real.index] + [(s, "b") for s in real.index]),
    )
    return real, fakes


def test_placebo_in_space_uses_one_fake_per_spill():
    real, fakes = mirror_fakes(30, 4, mean_slope=0.05)
    p = placebo_in_space(real, fakes, np.random.default_rng(0), draws=500)
    assert p["n_spills"] == 30 and p["n_fakes"] == 60 and p["p"] < 0.01
    assert abs(p["fake_mean_slope"]) < 0.01 and p["fake_false_alarm_rate"] < 0.15
    real0, fakes0 = mirror_fakes(30, 5)
    assert placebo_in_space(real0, fakes0, np.random.default_rng(0), draws=500)["p"] > 0.05


def test_spring_timing_and_colocated_spills():
    assert [spills.first_spring_after(d) for d in ["2014-02-10", "2014-03-15", "2014-10-01"]] == [2014, 2015, 2015]
    meta = pd.DataFrame(
        {
            "x": [0, 0, 30, 200, 10],
            "y": [0, 5, 0, 0, 0],
            "date": pd.to_datetime(["2014-09-25", "2014-09-30", "2015-06-01", "2014-09-20", "2016-06-05"]),
            "barrels": [10, 128, 50, 40, 5],
        },
        index=["A", "B", "C", "D", "E"],
    )
    # A and B: same site, same first spring (the larger report is kept); C and E: 20 m apart but different first
    # springs (2016, 2017); D: same spring as A and B but 200 m away
    assert spills.colocated(meta) == {"B": ["A"]}


def test_spill_events_join_reports_within_50_m_and_30_days():
    """Plan D50 (a), on the audit's cases: same place 5 days apart (S121 tested, S122 left out by the line rules), an
    exact duplicate (S113 = S114), 11 m apart on one day (S015, S017), and one place 129 days apart (S028, S031)."""
    r = pd.DataFrame(
        {
            "x": [0, 0, 1000, 1000, 5000, 5011, 9000, 9000],
            "y": [0, 0, 0, 0, 0, 0, 0, 0],
            "date": pd.to_datetime(
                [
                    "2014-09-30",
                    "2014-09-25",
                    "2015-03-11",
                    "2015-03-11",
                    "2025-03-05",
                    "2025-03-05",
                    "2023-04-10",
                    "2023-08-17",
                ]
            ),
            "barrels": [10, 128, 25, 25, 1464, 660, 10, 10],
            "cause": ["C", "C", "C", "C", "O", "O", "C", "C"],
            "keep_rules": [True, False, True, True, True, True, True, True],
        },
        index=["S121", "S122", "S113", "S114", "S015", "S017", "S031", "S028"],
    )
    ev = spills.spill_events(r)
    assert ev.loc["S122", "event_id"] == "S121"  # the report that passes the rules is measured
    assert ev.loc["S121", "event_date"] == pd.Timestamp("2014-09-25") and ev.loc["S121", "event_barrels"] == 138
    assert ev.loc["S114", "event_barrels"] == 25 and ev.loc["S114", "exact_duplicate"]  # counted once
    assert ev.loc["S017", "event_id"] == "S015" and ev.loc["S017", "event_barrels"] == 2124
    assert ev.loc["S028", "event_id"] == "S028" and ev.loc["S031", "event_id"] == "S031"  # 129 days: two events
    assert ev.loc["S028", "place_id"] == ev.loc["S031", "place_id"]  # ... at one place
    assert ev["event_id"].nunique() == 5 and ev["place_id"].nunique() == 4
    sites = pd.DataFrame({"spill_id": ["S121", "S122", "S113", "S114"], "site_id": ["a", "b", "c", "d"]})
    rec, kept = spills.apply_events(r.loc[["S121", "S122", "S113", "S114"], ["date", "barrels"]], ev, sites)
    assert list(rec.index) == ["S121", "S113"] and list(kept["site_id"]) == ["a", "c"]
    assert rec.loc["S121", "barrels"] == 138 and rec.loc["S121", "date"] == pd.Timestamp("2014-09-25")
    assert rec.loc["S121", "reports"] == "S121; S122" and rec.loc["S121", "report_barrels"] == 10
    # a chain: A-B 40 m and 20 days apart, B-C 40 m and 20 days apart: one event even though A-C are 80 m, 40 days
    c = pd.DataFrame(
        {
            "x": [0, 40, 80],
            "y": 0,
            "date": pd.to_datetime(["2020-01-01", "2020-01-21", "2020-02-10"]),
            "barrels": [1, 2, 3],
            "cause": "C",
        },
        index=["A", "B", "C"],
    )
    assert spills.spill_events(c)["event_id"].nunique() == 1
    with pytest.raises(ValueError):  # every report must be in the event table
        spills.apply_events(pd.DataFrame({"date": [pd.Timestamp("2020-01-01")], "barrels": [1]}, index=["Z"]), ev)


def test_h3_tables_groups_and_event_study():
    effects, placebos, springs = {}, {}, {}
    for k, r in enumerate(RINGS):
        effects[r] = pd.DataFrame(
            {
                "spill_id": ["S1", "S2", "S3", "S4", "S1"],
                "index": ["NDVI"] * 4 + ["NDMI"],
                "E1": [-0.05 + k / 100, -0.04 + k / 100, -0.03 + k / 100, -0.03, 0.0],
                "barrels": [10, 60, 500, 70, 10],
            }
        )
        placebos[r] = pd.DataFrame(
            {
                "spill_id": ["S1", "S1", "S2", "S2", "S1"],
                "index": "NDVI",
                "test": [
                    "same-line spot",
                    "same-line spot",
                    "same-line spot",
                    "regional spot",
                    "date two years earlier",
                ],
                "site_id": ["S1_a", "S1_b", "S2_a", "S2_r", np.nan],
                "E1": [0.01, -0.01, 0.0, 0.5, 0.02],
            }
        )
        springs[r] = pd.DataFrame(
            {
                "spill_id": ["S1"] * 4,
                "index": "NDVI",
                "status": ["before", "before", "after", "after"],
                "years_from_spill": [-2, -1, 1, 2],
                "d": [0.01, -0.01, -0.05 + k / 100, -0.02],
            }
        )
    wide, barrels, fwide, twide = spills.h3_tables(effects, placebos, "NDVI", drop={"S4"})
    assert list(wide.columns) == RINGS and list(wide.index) == ["S1", "S2", "S3"]
    assert list(fwide.index) == [("S1", "S1_a"), ("S1", "S1_b"), ("S2", "S2_a")]  # regional spots left out
    assert list(twide.index) == ["S1"] and twide.loc["S1", "0-25"] == pytest.approx(0.02)
    g = dict(spills.h3_groups(wide, barrels, kept={"S2", "S3"}, independent={"S3"}))
    assert list(g["50 barrels or more (H2's group)"].index) == ["S2", "S3"]
    assert list(g["spill site passes the data rules (D37 rules 2, 3 and 5)"].index) == ["S2", "S3"]
    assert list(g["not in the Sentinel-2 set (independent replication)"].index) == ["S3"]
    big = {r: pd.concat([springs[r].assign(spill_id=f"S{i}") for i in range(6)]) for r in RINGS}
    ev = spills.event_study(big, "NDVI", [f"S{i}" for i in range(6)], np.random.default_rng(0), boot=50)
    first = ev[(ev["ring"] == "0-25") & (ev["spring"] == 1)].iloc[0]
    assert first["n"] == 6 and first["mean"] == pytest.approx(-0.05)  # relative to the mean of the springs before
    with pytest.raises(ValueError):  # a duplicated row is an error, not an average
        effects["0-25"] = pd.concat([effects["0-25"], effects["0-25"].iloc[:1]])
        spills.h3_tables(effects, placebos, "NDVI")


def test_the_data_rule_names_exist():
    for record, source in [
        ("Sentinel-2 (mid-2018 on)", "spills_statewide_v2"),
        ("Landsat (2010 on)", "spills_2010_v2"),
    ]:
        try:
            kept = spills.kept_by_rules(record, source)
        except FileNotFoundError:
            pytest.skip("data_rules outputs not on this computer")
        assert len(kept) > 10
