"""Test for analysis/landsat_scaling.py (plan D34) on made-up data with a known line: Sentinel-2 gap = 0.001 + 1.4 x
Landsat gap. The fit should find the line, the scaled Landsat should land on Sentinel-2 in the shared springs, and
the summary should carry the fit, the check and the trend. Run from the repository folder: python -m pytest tests"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import landsat_scaling  # noqa: E402

SLOPE, ICPT = 1.4, 0.001


def tables(rng):
    n = 300
    seg = pd.DataFrame(
        {"segment_id": np.arange(n), "stratum": rng.choice(["a", "b", "c"], n), "weight": rng.uniform(10, 200, n)}
    )
    rows = []
    for year in range(2008, 2027):
        signal = rng.normal(-0.005 - 0.0002 * (year - 2008), 0.004, n)  # a slow downward drift
        rows.append(
            seg.assign(
                year=year, landsat=signal + rng.normal(0, 1e-5, n), s2=ICPT + SLOPE * signal + rng.normal(0, 1e-5, n)
            )
        )
    d = pd.concat(rows, ignore_index=True).assign(ring="0-50 m", index="NDVI")
    ls = d.rename(columns={"landsat": "diff_same_lc"}).drop(columns="s2")
    s2 = d[d["year"] >= 2018].rename(columns={"s2": "diff_same_lc"}).drop(columns="landsat")
    return ls, s2


def test_scaling_finds_the_line(tmp_path, monkeypatch):
    ls, s2 = tables(np.random.default_rng(1))
    (tmp_path / "s2").mkdir()
    ls.to_csv(tmp_path / "landsat.csv", index=False)
    s2.to_csv(tmp_path / "s2" / "segment_spring.csv", index=False)
    monkeypatch.setattr(landsat_scaling, "CORRIDOR", tmp_path / "s2")
    monkeypatch.setattr(landsat_scaling, "OUT", tmp_path / "out")
    monkeypatch.setattr(
        landsat_scaling.data_rules, "load_strips", lambda: pd.DataFrame({"segment_id": [], "appeared": []})
    )
    landsat_scaling.main(type("A", (), {"landsat": tmp_path / "landsat.csv", "boot": 50})())

    fit = pd.read_csv(tmp_path / "out" / "fit.csv").iloc[0]
    assert abs(fit["slope"] - SLOPE) < 0.01 and abs(fit["intercept"] - ICPT) < 1e-4 and fit["r"] > 0.99
    assert fit["slope_lo"] <= fit["slope"] <= fit["slope_hi"]

    by = pd.read_csv(tmp_path / "out" / "by_spring.csv")
    assert sorted(by["year"]) == list(range(2008, 2027))
    both = by.dropna(subset=["s2"])
    assert len(both) == 9 and (both["landsat_scaled"] - both["s2"]).abs().max() < 1e-4

    trend = pd.read_csv(tmp_path / "out" / "trend.csv").iloc[0]
    assert trend["springs"] == 19 and trend["slope_per_decade"] < 0  # the drift, on the Sentinel-2 scale

    summary = (tmp_path / "out" / "SUMMARY.md").read_text(encoding="utf-8")
    assert "Check of the scaling" in summary and "| NDVI | 9 |" in summary
