"""D48's tests (H2 and the natural-land rule) on made-up data with a known answer, written before the tests were run."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from common.land_cover import natural_pixel
from common.stats import placebo_in_space, slope_test, smallest_detectable

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
spills = pytest.importorskip("spills")


def test_natural_pixel_rule():
    # forest before, shrub later: natural; crops, water, built up, barren or wetland later: not
    assert natural_pixel([41, 41, 41, 41, 41, 41, 41], [52, 82, 11, 23, 31, 95, 71]).tolist() == [
        True,
        False,
        False,
        False,
        False,
        False,
        True,
    ]
    # crops, wetland, barren or developed before: not natural, whatever comes later
    assert natural_pixel([82, 90, 31, 21], [71, 71, 71, 71]).tolist() == [False] * 4
    # a later "developed, open space" counts only on the pipe's own strip
    assert natural_pixel(71, 21).item() and not natural_pixel(71, 21, on_strip=False).item()


def test_natural_shares_weight_the_circle_by_area(tmp_path, monkeypatch):
    rows = [
        ("spills_statewide_v2", "S1_spill", r, n, w)
        for r, n, w in [("0-25", 1.0, 0.0), ("25-50", 0.2, 0.4), ("50-100", 0.9, 0.0), ("100-200", 0.6, 0.0)]
    ]
    f = tmp_path / "nat.csv"
    pd.DataFrame(rows, columns=["source", "site_id", "ring", "natural", "wetland"]).to_csv(f, index=False)
    monkeypatch.setattr(spills, "NATURAL_TABLE", f)
    sh = spills.natural_shares("spills_statewide_v2").loc["S1_spill"]
    assert sh["circle_natural"] == pytest.approx((1.0 + 3 * 0.2) / 4)  # 0.4: the ring areas are 1:3
    assert sh["circle_wetland"] == pytest.approx(0.3)
    assert sh["rings_natural_min"] == pytest.approx(0.2)


def springs(values, years, spill_year):
    t = pd.DataFrame({"year": years, "d": values})
    return spills.label(t, pd.Timestamp(f"{spill_year}-06-15"))


def test_second_spring_after():
    t = springs([0.0, 0.02, -0.10, -0.06, -0.01], [2018, 2019, 2021, 2022, 2023], 2020)
    # springs before: 2018, 2019 (mean 0.01); first after 2021, second after 2022
    assert spills.effect(t)[0] == pytest.approx(-0.11)
    assert spills.second_after(t) == pytest.approx(-0.07)
    # no second spring after: no E2
    assert np.isnan(spills.second_after(springs([0.0, -0.1], [2019, 2021], 2020)))


def test_same_pass_springs_keeps_the_spots_level():
    idx = pd.MultiIndex.from_tuples([("2019-03-10", 1), ("2019-04-02", 1)], names=["date", "orbit"])
    site = lambda v: pd.DataFrame({"NDVI": v, "year": [2019, 2019]}, index=idx)  # noqa: E731
    out = spills.same_pass_springs(
        {"s": site([0.30, 0.34]), "a": site([0.40, 0.44]), "b": site([0.50, 0.54])}, "s", ["a", "b"], "NDVI"
    )
    assert out["d"].tolist() == pytest.approx([-0.15]) and out["spots"].tolist() == pytest.approx([0.47])


def test_match_leaves_out_land_that_is_not_natural():
    sites = pd.DataFrame(
        {
            "spill_id": ["S1"] * 4 + ["S2"] * 2,
            "site_id": ["S1_spill", "S1_up_0500", "S1_down_0500", "S1_up_1000", "S2_spill", "S2_up_0500"],
            "site": ["spill", "candidate", "candidate", "candidate", "spill", "candidate"],
            "offset_m": [0, 500, -500, 1000, 0, 500],
            "same_ecoregion": True,
            "other_spill_within_1km": False,
        }
    )
    traits = pd.DataFrame({"hand_m": 1.0, "slope_deg": 1.0, "soil": 5, "landcover": 52}, index=sites["site_id"])
    eligible = {"S1_spill", "S1_up_0500", "S1_up_1000", "S2_up_0500"}
    m, why = spills.match(sites, traits, 2, 2, eligible=eligible)
    assert sorted(m["site_id"]) == ["S1_up_0500", "S1_up_1000"]
    assert set(why["reason"]) == {"not natural land", "spill site not natural land"}


def test_placebo_less_counts_fakes_at_least_as_negative():
    real = pd.Series([-0.05] * 10, index=[f"s{i}" for i in range(10)])
    rng = np.random.default_rng(0)
    fakes = pd.Series(
        rng.normal(0, 0.02, 30),
        index=pd.MultiIndex.from_tuples([(f"s{i}", f"f{k}") for i in range(10) for k in range(3)]),
    )
    assert placebo_in_space(real, fakes, np.random.default_rng(1), 500, alternative="less")["p"] < 0.01
    assert placebo_in_space(-real, fakes, np.random.default_rng(1), 500, alternative="less")["p"] > 0.9


def test_one_sided_t_has_about_five_percent_false_alarms():
    rng = np.random.default_rng(392)
    hits = np.mean([slope_test(rng.normal(0, 0.05, 30), rng, 50, alternative="less")["t_p"] < 0.05 for _ in range(400)])
    assert 0.02 < hits < 0.09


def test_smallest_detectable_matches_the_formula():
    v = np.array([0.1, -0.1] * 10)
    from scipy import stats

    want = (stats.t.ppf(0.95, 19) + stats.t.ppf(0.8, 19)) * v.std(ddof=1) / np.sqrt(20)
    assert smallest_detectable(v) == pytest.approx(want)


def verdict_table(e1=(0.01, 0.01), e2=(0.01, 0.01), ndmi=(0.01, 0.01)):
    rows = []
    for index, (tp, pp) in (("NDVI", e1), ("NDVI", e2), ("NDMI", ndmi), ("NDMI", ndmi)):
        rows.append({"index": index, "group": spills.H2_GROUP, "t_p": tp, "placebo_p": pp})
    t = pd.DataFrame(rows)
    t["measure"] = ["E1", "E2", "E1", "E2"]
    return t


def test_h2_needs_both_springs_and_the_fake_spills():
    assert spills.h2_verdict(verdict_table()) == {"greenness": True, "fully": True, "untestable": False}
    assert spills.h2_verdict(verdict_table(e2=(0.2, 0.01)))["greenness"] is False  # E2 fails: not supported
    assert spills.h2_verdict(verdict_table(e1=(0.01, 0.3)))["greenness"] is False  # within the fakes: not supported
    assert spills.h2_verdict(verdict_table(ndmi=(0.4, 0.4))) == {"greenness": True, "fully": False, "untestable": False}
    # a test the rule needs could not be run and none failed: too few to decide, not "not supported"
    v = spills.h2_verdict(verdict_table(e2=(0.01, float("nan"))))
    assert v["greenness"] is False and v["untestable"] is True and spills.h2_words(v) == "too few spills to decide"
    v = spills.h2_verdict(verdict_table(e2=(0.09, float("nan"))))
    assert v["untestable"] is False and spills.h2_words(v) == "not supported"


def test_e1_and_e2_stay_on_the_calendar_springs():
    # spill on 2020-06-15: the calendar first spring after is 2021; with no 2021 data, label() would call 2022 the first
    t = springs([0.0, 0.02, -0.06, -0.01], [2018, 2019, 2022, 2023], 2020)
    assert spills.effect(t)[0] == pytest.approx(-0.07)  # the old count: 2022 taken as the first spring after
    e1, e2 = spills.calendar_effects(t, pd.Timestamp("2020-06-15"))
    assert np.isnan(e1) and np.isnan(e2)
    t = springs([0.0, 0.02, -0.10, -0.06], [2018, 2019, 2021, 2022], 2020)
    assert spills.calendar_effects(t, pd.Timestamp("2020-06-15")) == pytest.approx((-0.11, -0.07))


def test_randomization_test_with_the_spill_site_exchangeable():
    """Plan D50 (b): about 5% false alarms when the spill site is exchangeable with its spots, a real loss found, a
    one-spot spill entering as a sign flip, and a spill with no spot value unable to change p."""
    rng = np.random.default_rng(50)
    ids = [f"s{i}" for i in range(20)]

    def made_up(effect):
        real = pd.Series(rng.normal(effect, 0.05, 20), index=ids)
        alts = pd.Series(
            rng.normal(0, 0.05, 60), index=pd.MultiIndex.from_tuples([(s, f"f{k}") for s in ids for k in range(3)])
        )
        return real, alts

    hits = np.mean([spills.exchange_test(*made_up(0.0), rng, 499)["p"] < 0.05 for _ in range(300)])
    assert 0.02 <= hits <= 0.08
    real, alts = made_up(-0.06)
    r = spills.exchange_test(real, alts, rng, 999)
    assert r["p"] < 0.01 and r["n_enter"] == 20 and r["labels"] == 80 and r["p"] >= 1 / 1000
    one = pd.Series(-real.to_numpy(), index=pd.MultiIndex.from_tuples([(s, "f") for s in ids]))
    flip = spills.exchange_test(real, one, np.random.default_rng(1), 999)
    assert flip["perm_mean"] == pytest.approx(0, abs=0.01) and flip["p"] < 0.01
    extra = pd.concat([real, pd.Series({"lonely": -5.0})])  # no spot: same p, n counts it, n_enter not
    a = spills.exchange_test(real, alts, np.random.default_rng(2), 999)
    b = spills.exchange_test(extra, alts, np.random.default_rng(2), 999)
    assert a["p"] == b["p"] and b["n"] == 21 and b["n_enter"] == 20
    assert "p" not in spills.exchange_test(real.iloc[:3], alts, rng, 99)  # too few spills enter
    with pytest.raises(ValueError):
        spills.exchange_test(real, alts, rng, 99, alternative="sideways")


def test_median_interval_and_the_d50_control_in_the_verdict():
    m = spills.median_interval(list(range(20)) + [1000.0], np.random.default_rng(0), 500)  # one outlier barely moves it
    assert m["median"] == 10.0 and m["lo95"] <= 10.0 <= m["hi95"] and m["hi95"] < 20
    t = verdict_table()
    t["exchange_p"] = [0.01, 0.01, 0.01, 0.01]
    assert spills.h2_verdict(t)["greenness"] is True
    t.loc[t["measure"] == "E1", "exchange_p"] = 0.2  # D50's control decides when it is there
    assert spills.h2_verdict(t)["greenness"] is False
    assert spills.h2_verdict(t, control="placebo_p")["greenness"] is True


def test_placebo_refuses_an_unknown_direction():
    real = pd.Series([-0.05] * 6, index=[f"s{i}" for i in range(6)])
    fakes = pd.Series(0.0, index=pd.MultiIndex.from_tuples([(f"s{i}", "f") for i in range(6)]))
    with pytest.raises(ValueError):
        placebo_in_space(real, fakes, np.random.default_rng(0), 10, alternative="two-sided")
