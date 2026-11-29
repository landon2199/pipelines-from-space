"""The numbers on the talk slides, recomputed from the saved results and checked against tests/expected_talk_numbers.json.

WHAT THE PINNED VALUES ARE. The pre-fix values: the results as they stood on Oct 22, 2026, when the talk numbers were
fixed (see "_meaning" in the JSON). A later fix that moves a number makes this test fail on purpose. Moving the number
is then a decision: read the failure, then update the pins in one step (below).

TO UPDATE THE PINS (one step):    python tests/test_talk_numbers.py --update [--slow]
It recomputes every pinned value from the data folder, writes tests/expected_talk_numbers.json and stamps the date.
Without --slow the interval is kept as it was. Commit the JSON with a line saying why the numbers moved.

WHERE THE DATA ARE. Environment variable GEOG392_TALK_DATA = the `results` folder (default: common.config.R, the
project lead's Drive copy, or whatever GEOG392_PROJECT names). The zones for the interval are read from
<results>/../zones/statewide. If the data are absent every test here is skipped, so the normal run stays fast.

TWO TIERS.
  fast (runs whenever the data are present, about half a minute):
    D50 per-km headline for Texas, lone pipe, shared pipe; H4a slope and HC3 standard error; the deciding rows of
    H2, H3 and H5 read from their result tables.
  slow (set GEOG392_TALK_SLOW=1): the D50 Texas permit-cluster interval, 2,000 draws, seed 392.

The D50 and H4a code is the independent re-implementation in audit/repro/repro_check.py and repro_interval.py (written
without the repo's helpers, so it checks the repo rather than repeating it).

WHICH H2 / H3 / H5 ROWS AND WHY (the rows that decide a verdict; the rule is in each SUMMARY.md):
  H2 (needs NDVI E1 and E2 both below zero, one-sided t p < 0.05, and beyond the fake spills, exchange p < 0.05):
    h2_sentinel2_v2 and h2_landsat_v2, NDVI, "50 barrels or more (rule group)", E1 and E2. Sentinel-2 E2 (t p 0.089,
    exchange p 0.069) is the row that makes H2 "not supported" there; Landsat passes on both rows.
  H3 (the two-stage slope test significant after Holm across 6 tests, and the randomization p < 0.05):
    spills_9springs_rings_v2 and spills_landsat_2010_rings_v2, group "all spills", test "slope test" (mean_slope, t_p)
    and "randomization" (p), for NDVI and NDMI (NDMI is the index that does not pass) plus the secondary index of each
    sensor. The Holm p is recomputed here from the six slope-test p values.
  H5 (h5/h5_results.csv): the "primary" row (AUC 0.650, interval includes 0.5, p 0.046: "supported, but only just")
    and "(a) M2 beats M1" (Holm p 0.169: "satellites add something: no").
"""

import json
import os
import sys
import time
import warnings
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config as cfg  # noqa: E402

PINS = Path(__file__).with_name("expected_talk_numbers.json")
YEARS = list(range(2018, 2027))
SLOW = os.environ.get("GEOG392_TALK_SLOW", "") not in ("", "0")
H2_GROUP = "50 barrels or more (rule group)"
H3_FILES = {"Sentinel-2": "spills_9springs_rings_v2", "Landsat": "spills_landsat_2010_rings_v2"}
H3_INDICES = {"Sentinel-2": ["NDVI", "NDMI", "NDRE"], "Landsat": ["NDVI", "NDMI", "SAVI"]}


def data_folder():
    return Path(os.environ.get("GEOG392_TALK_DATA", "").strip().strip('"') or cfg.R)


# ----------------------------------------------------------------------------------------- recomputation


def _wmed(v, w):
    o = np.argsort(v, kind="stable")
    v, w = v[o], w[o]
    c = np.cumsum(w)
    return v[min(np.searchsorted(c, c[-1] / 2), len(v) - 1)]


def compute_d50(R):
    """Per km of corridor ground, Texas / lone / shared: n segments, gap, comparison, percent (repro_check.py)."""
    import pyarrow.parquet as pq

    E = R / "every_pipeline_record"
    cols = ["segment_id", "piece_m"] + [f"S{y}" for y in YEARS] + [f"S{y}_comp" for y in YEARS]
    d = pd.read_parquet(
        E / "segment_spring.parquet",
        columns=[c for c in cols if c in pq.read_schema(E / "segment_spring.parquet").names],
    )
    sh = pd.read_csv(E / "headline_D50" / "sharing.csv", usecols=["segment_id", "n_lines", "n_census"])
    st = pd.read_csv(E / "strips.csv", usecols=["segment_id", "appeared"]).set_index("segment_id")["appeared"]
    app = d["segment_id"].map(st).to_numpy(float)
    Y = np.array(YEARS)
    before = np.isfinite(app)[:, None] & (Y[None, :] < app[:, None])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        g = np.nanmedian(np.where(before, np.nan, d[[f"S{y}" for y in YEARS]].to_numpy(float)), 1)
        c = np.nanmedian(np.where(before, np.nan, d[[f"S{y}_comp" for y in YEARS]].to_numpy(float)), 1)
    x = pd.DataFrame({"segment_id": d["segment_id"], "g": g, "c": c, "L": d["piece_m"].to_numpy(float)}).dropna()
    x = x.merge(sh, on="segment_id", how="left")
    w = (x["L"] / x["n_census"]).to_numpy(float)
    out = {}
    for name, m in [
        ("texas", np.ones(len(x), bool)),
        ("lone", (x["n_lines"] < 2).to_numpy()),
        ("shared", (x["n_lines"] >= 2).to_numpy()),
    ]:
        gg, cc = _wmed(x["g"].to_numpy(float)[m], w[m]), _wmed(x["c"].to_numpy(float)[m], w[m])
        out[name] = {
            "n_segments": int(m.sum()),
            "gap": float(gg),
            "comparison": float(cc),
            "percent": float(-gg / cc * 100),
        }
    return out


def compute_h4a(R):
    """H4a: OLS of NDVI_E1 on log10 barrels + covariates, HC3 standard error of the barrels slope (repro_check.py)."""
    t = pd.read_csv(R / "h4" / "h4_spill_table.csv")
    t = t[t["in_H4a"].astype(str) == "True"].dropna(subset=["NDVI_E1"])
    X = np.column_stack(
        [np.ones(len(t)), t["log10_barrels"], t["crude"], t["excavation"], t["hand_m"], t["slope_deg"], t["landsat"]]
    ).astype(float)
    y = t["NDVI_E1"].to_numpy(float)
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ b
    XtXi = np.linalg.inv(X.T @ X)
    h = np.einsum("ij,jk,ik->i", X, XtXi, X)
    hc3 = XtXi @ (X.T * (e / (1 - h)) ** 2) @ X @ XtXi
    return {"n": int(len(t)), "slope": float(b[1]), "hc3_se": float(np.sqrt(hc3[1, 1])), "df": int(len(t) - X.shape[1])}


def compute_interval(R, draws=2000):
    """D50 Texas permit-cluster interval for the percent: 2,000 draws, seed 392, after the correlogram's one choice call."""
    import pyogrio

    E, S = R / "every_pipeline_record", R.parent / "zones" / "statewide"
    d = pd.read_parquet(
        E / "segment_spring.parquet",
        columns=["segment_id", "piece_m"] + [f"S{y}" for y in YEARS] + [f"S{y}_comp" for y in YEARS],
    )
    st = pd.read_csv(E / "strips.csv", usecols=["segment_id", "appeared"]).set_index("segment_id")["appeared"]
    app = d["segment_id"].map(st).to_numpy(float)
    Y = np.array(YEARS)
    before = np.isfinite(app)[:, None] & (Y[None, :] < app[:, None])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        d["gap"] = np.nanmedian(np.where(before, np.nan, d[[f"S{y}" for y in YEARS]].to_numpy(float)), 1)
        d["comp"] = np.nanmedian(np.where(before, np.nan, d[[f"S{y}_comp" for y in YEARS]].to_numpy(float)), 1)
    d = d[["segment_id", "piece_m", "gap", "comp"]]
    permits = pd.concat(
        [
            pyogrio.read_dataframe(
                f, layer="segments", read_geometry=False, columns=["segment_id", "T4PERMIT"], where="has_comparison = 1"
            )
            for f in sorted(S.glob("[0-9][0-9]_*.gpkg"))
        ]
    )
    d = d.merge(permits, on="segment_id", how="left").dropna(subset=["gap", "comp"])
    d = d.merge(
        pd.read_csv(E / "headline_D50" / "sharing.csv", usecols=["segment_id", "n_census"]), on="segment_id", how="left"
    )
    permit = pd.factorize(d["T4PERMIT"].fillna("(none)").where(d["T4PERMIT"].astype(str).str.strip() != "", "(none)"))[
        0
    ]
    w = d["piece_m"].to_numpy(float) / d["n_census"].to_numpy(float)
    rng = np.random.default_rng(392)
    rng.choice(len(d), min(20_000, len(d)), replace=False)  # the correlogram's draw
    og, oc = np.argsort(d["gap"].to_numpy(float), kind="stable"), np.argsort(d["comp"].to_numpy(float), kind="stable")
    sg, sc = d["gap"].to_numpy(float)[og], d["comp"].to_numpy(float)[oc]

    def med(sv, o, ww):
        c = np.cumsum(ww[o])
        return sv[min(np.searchsorted(c, c[-1] / 2), len(sv) - 1)]

    n = int(permit.max() + 1)
    pct = np.empty(draws)
    for b in range(draws):
        ww = w * np.bincount(rng.integers(0, n, n), minlength=n)[permit]
        pct[b] = -med(sg, og, ww) / med(sc, oc, ww) * 100
    lo, hi = np.percentile(pct, [2.5, 97.5])
    return {"n_segments": int(len(d)), "n_permit_clusters": n, "draws": draws, "lo": float(lo), "hi": float(hi)}


def _row(df, **where):
    m = np.ones(len(df), bool)
    for k, v in where.items():
        m &= (df[k] == v).to_numpy()
    assert m.sum() == 1, f"expected one row for {where}, found {int(m.sum())}"
    return df[m].iloc[0]


def holm(p):
    """Holm-adjusted p values (step-down, capped at 1)."""
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.minimum(1.0, np.maximum.accumulate((len(p) - np.arange(len(p))) * p[o]))
    out = np.empty(len(p))
    out[o] = adj
    return out


def read_rows(R):
    """The deciding rows of H2, H3 and H5, read from their result tables (see the module docstring)."""
    rows = {"h2": {}, "h3": {}, "h5": {}}
    for sensor, folder in [("Sentinel-2", "h2_sentinel2_v2"), ("Landsat", "h2_landsat_v2")]:
        t = pd.read_csv(R / folder / "h2_tests.csv")
        for m in ("E1", "E2"):
            r = _row(t, index="NDVI", group=H2_GROUP, measure=m)
            rows["h2"][f"{sensor} NDVI {m}"] = {k: float(r[k]) for k in ("n", "mean", "t_p", "exchange_p")}
    pvals, keys = [], []
    for sensor, folder in H3_FILES.items():
        t = pd.read_csv(R / folder / "h3_tests.csv")
        for ix in H3_INDICES[sensor]:
            s = _row(t, index=ix, group="all spills", test="slope test")
            z = _row(t, index=ix, group="all spills", test="randomization")
            rows["h3"][f"{sensor} {ix}"] = {
                "n": float(s["n"]),
                "mean_slope": float(s["mean_slope"]),
                "t_p": float(s["t_p"]),
                "randomization_p": float(z["p"]),
            }
            pvals.append(float(s["t_p"]))
            keys.append(f"{sensor} {ix}")
    for k, h in zip(keys, holm(pvals)):
        rows["h3"][k]["holm_p_of_6"] = float(h)
    t = pd.read_csv(R / "h5" / "h5_results.csv")
    for name in ("primary", "(a) M2 beats M1"):
        r = _row(t, test=name)
        rows["h5"][name] = {
            k: (None if pd.isna(r[k]) else float(r[k]))
            for k in ("n_pos", "n_neg", "auc", "p", "lo95", "hi95", "p_holm")
        }
    return rows


# ----------------------------------------------------------------------------------------- the pins

TOL = {"rel": 1e-9, "abs": 1e-12}


def load_pins():
    return json.loads(PINS.read_text(encoding="utf-8"))


def same(got, want, path=""):
    """Compare a nested dict of numbers to the pins; returns a list of difference lines."""
    bad = []
    if isinstance(want, dict):
        for k, v in want.items():
            if str(k).startswith("_"):
                continue
            if k not in got:
                bad.append(f"{path}{k}: missing")
            else:
                bad += same(got[k], v, f"{path}{k}.")
    elif want is None:
        if got is not None:
            bad.append(f"{path[:-1]}: pinned None, got {got!r}")
    elif not np.isclose(got, want, rtol=TOL["rel"], atol=TOL["abs"]):
        bad.append(f"{path[:-1]}: pinned {want!r}, got {got!r}, difference {got - want:+.3e}")
    return bad


@pytest.fixture(scope="module")
def R():
    r = data_folder()
    need = [
        r / "every_pipeline_record" / "segment_spring.parquet",
        r / "every_pipeline_record" / "strips.csv",
        r / "every_pipeline_record" / "headline_D50" / "sharing.csv",
        r / "h4" / "h4_spill_table.csv",
        r / "h5" / "h5_results.csv",
        r / "h2_landsat_v2" / "h2_tests.csv",
    ]
    gone = [str(p) for p in need if not p.exists()]
    if gone:
        pytest.skip(f"talk-number data not found under {r} (set GEOG392_TALK_DATA): {gone[0]} ...")
    return r


def _fail(what, bad):
    pytest.fail(
        what + " differs from tests/expected_talk_numbers.json (pre-fix, Oct 22 values). If a fix moved it on "
        "purpose, update the pins: python tests/test_talk_numbers.py --update [--slow]\n  " + "\n  ".join(bad)
    )


@pytest.fixture(scope="module")
def pins():
    return load_pins()


def test_d50_headline_per_km(R, pins):
    bad = same(compute_d50(R), pins["d50"], "d50.")
    if bad:
        _fail("The D50 per-km headline (Texas, lone, shared)", bad)


def test_h4a_slope(R, pins):
    bad = same(compute_h4a(R), pins["h4a"], "h4a.")
    if bad:
        _fail("The H4a slope and HC3 standard error", bad)


def test_deciding_rows_h2_h3_h5(R, pins):
    bad = same(read_rows(R), pins["rows"], "rows.")
    if bad:
        _fail("A deciding H2/H3/H5 row", bad)


def test_pinned_values_say_what_they_are(pins):
    """The JSON must keep saying the first pins are the pre-fix values, and hold the brief's headline numbers."""
    assert "pre-fix" in pins["_meaning"].lower() and "Oct 22" in pins["_meaning"]
    v = pins["_pre_fix_oct22"]
    assert v["d50_texas_percent"] == pytest.approx(1.7648868, abs=5e-8)
    assert v["d50_lone_percent"] == pytest.approx(1.3236948, abs=5e-8)
    assert v["d50_shared_percent"] == pytest.approx(2.8064980, abs=5e-8)
    assert v["interval_lo"] == pytest.approx(1.6058840, abs=5e-8)
    assert v["interval_hi"] == pytest.approx(1.9419857, abs=5e-8)
    assert v["h4a_slope"] == pytest.approx(-0.0204649983, abs=5e-11)
    assert v["h4a_hc3_se"] == pytest.approx(0.0203458381, abs=5e-11)


@pytest.mark.skipif(not SLOW, reason="slow tier: set GEOG392_TALK_SLOW=1 (2,000-draw permit interval, reads the zones)")
def test_d50_texas_interval(R, pins):
    S = R.parent / "zones" / "statewide"
    if not list(S.glob("[0-9][0-9]_*.gpkg")):
        pytest.skip(f"no zone GeoPackages under {S}")
    bad = same(compute_interval(R, pins["interval"]["draws"]), pins["interval"], "interval.")
    if bad:
        _fail("The D50 Texas permit interval", bad)


# ----------------------------------------------------------------------------------------- --update


def update(slow):
    R = data_folder()
    old = load_pins() if PINS.exists() else {}
    t0 = time.time()
    new = {k: v for k, v in old.items()}
    new["d50"], new["h4a"], new["rows"] = compute_d50(R), compute_h4a(R), read_rows(R)
    redo_interval = slow or "interval" not in new
    if redo_interval:
        new["interval"] = compute_interval(R)
    if "_meaning" not in new:
        new["_meaning"] = (
            "PRE-FIX values: the results as they stood on Oct 22, 2026, when the talk numbers were fixed. "
            "'_pre_fix_oct22' keeps the headline numbers as first pinned and --update never changes it; "
            "the other blocks are the live pins and each --update adds a line to '_history'."
        )
        new["_pre_fix_oct22"] = {
            "d50_texas_percent": new["d50"]["texas"]["percent"],
            "d50_lone_percent": new["d50"]["lone"]["percent"],
            "d50_shared_percent": new["d50"]["shared"]["percent"],
            "interval_lo": new["interval"]["lo"],
            "interval_hi": new["interval"]["hi"],
            "h4a_slope": new["h4a"]["slope"],
            "h4a_hc3_se": new["h4a"]["hc3_se"],
        }
    note = "interval recomputed" if redo_interval else "interval kept"
    new["_history"] = new.get("_history", []) + [f"{date.today().isoformat()}: pinned from {R} ({note})"]
    PINS.write_text(json.dumps(new, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {PINS} in {time.time() - t0:.0f} s from {R}")


if __name__ == "__main__":
    if "--update" in sys.argv:
        update("--slow" in sys.argv)
    else:
        sys.exit("python tests/test_talk_numbers.py --update [--slow]   (otherwise run it with pytest)")
