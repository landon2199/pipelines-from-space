"""The 2008-2026 trend on every pipeline, adjusted for how green each spring was.

Added Oct 12. The open exploration found the corridor gap is wider in green springs (2019 and 2020 were the two
greenest springs and had the widest gaps), so part of the "trend" may be weather. This script:
  1. measures each ecoregion's greenness every spring 2008-2026: the length-weighted median NDVI of the comparison land
     (500-1,000 m from the pipe, no pipeline within 500 m) over the segments D37 rule 1 keeps (with its crop filter),
     as a departure from the ecoregion's own mean within each satellite's years (Landsat 2008-2017, Sentinel-2
     2018-2026), so the two satellites' different NDVI levels cancel; Landsat departures are put on the Sentinel-2
     scale with the ecoregion's map slope (map_conversion.py, spring 2026);
  2. fits, over the 11 ecoregions x 19 springs, gap = ecoregion + beta x greenness departure + trend x year (least
     squares weighted by each ecoregion's km), with standard errors clustered by spring (19 clusters; the ecoregions
     share each spring's weather), and the same with a separate beta for each satellite's years as a check;
  3. removes beta x the ecoregion's departure from every segment's gap and recomputes the statewide length-weighted
     median every spring (rule 1), for the network as it stood and for pipelines there the whole record;
  4. tests the trend raw and adjusted, 2008-2026 and within each satellite's years: Theil-Sen per decade with
     Kendall's tau, and the Mann-Kendall test with Hamed and Rao's (1998, J. Hydrology 204: 182-196) correction for
     springs that resemble their neighbors.
Writes outputs/results/weather_adjusted_trend/: ecoregion_spring.csv, model.csv, by_spring.csv, trends.csv,
figure.png, SUMMARY.md.
Usage: python weather_adjusted_trend.py
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import every_pipeline_record as epr  # noqa: E402
from common.config import R  # noqa: E402
from common.stats import wmedian  # noqa: E402

OUT = R / "weather_adjusted_trend"
YEARS = epr.YEARS
LANDSAT = YEARS <= 2017
RECORDS = {"rule1": "Network as it stood each spring (D37 rule 1)", "whole": "Only pipelines there the whole record"}


def data():
    d = epr.load()
    rec = epr.on_s2_scale(d)
    comp = np.hstack(
        [
            np.column_stack([d[f"L{y}_comp"].to_numpy(float) for y in epr.LANDSAT_YEARS]),
            np.column_stack([d[f"S{y}_comp"].to_numpy(float) for y in epr.S2_YEARS]),
        ]
    )
    st = pd.read_csv(epr.OUT / "strips.csv", usecols=["segment_id", "appeared"]).set_index("segment_id")["appeared"]
    appeared = d["segment_id"].map(st).to_numpy(float)
    before = np.isfinite(appeared)[:, None] & (YEARS[None, :] < appeared[:, None])
    kept = {"rule1": np.where(before, np.nan, rec), "whole": np.where(np.isfinite(appeared)[:, None], np.nan, rec)}
    return d, kept, np.where(before, np.nan, comp)


def ecoregion_springs(d, gap, comp):
    line = pd.read_csv(R / "map_conversion" / "by_region_spring.csv")
    slope = line[line["spring"] == 2026].set_index("region")["slope"]
    w = d["piece_m"].to_numpy(float)
    rows = []
    for e, idx in d.groupby("ecoregion").indices.items():
        region = d["region"].iloc[idx[0]]
        for j, y in enumerate(YEARS):
            g, c = gap[idx, j], comp[idx, j]
            okg, okc = np.isfinite(g), np.isfinite(c)
            rows.append(
                {
                    "ecoregion": e,
                    "region": region,
                    "year": int(y),
                    "km": w[idx].sum() / 1000,
                    "gap": wmedian(g[okg], w[idx][okg]),
                    "greenness": wmedian(c[okc], w[idx][okc]),
                }
            )
    t = pd.DataFrame(rows)
    t["era"] = np.where(t["year"] <= 2017, "Landsat", "Sentinel-2")
    t["departure"] = t["greenness"] - t.groupby(["ecoregion", "era"])["greenness"].transform("mean")
    t.loc[t["era"] == "Landsat", "departure"] *= t.loc[t["era"] == "Landsat", "region"].map(slope)
    return t


def fit(t, split=False):
    """Weighted least squares with ecoregion effects; standard errors clustered by spring (CR1)."""
    eco = pd.get_dummies(t["ecoregion"], dtype=float).to_numpy()
    yr = (t["year"].to_numpy(float) - 2017) / 10  # trend per decade
    if split:
        lan = (t["era"] == "Landsat").to_numpy(float)
        X = np.column_stack([t["departure"] * lan, t["departure"] * (1 - lan), yr, eco])
        names = ["beta_landsat_years", "beta_sentinel2_years", "trend_per_decade"]
    else:
        X = np.column_stack([t["departure"], yr, eco])
        names = ["beta", "trend_per_decade"]
    y, w = t["gap"].to_numpy(float), t["km"].to_numpy(float)
    W = w / w.mean()
    XtW = X.T * W
    A = np.linalg.pinv(XtW @ X)
    b = A @ XtW @ y
    u = y - X @ b
    meat = np.zeros((X.shape[1], X.shape[1]))
    clusters = t["year"].to_numpy()
    for c in np.unique(clusters):
        m = clusters == c
        s = (X[m].T * W[m]) @ u[m]
        meat += np.outer(s, s)
    G, n, k = len(np.unique(clusters)), len(y), X.shape[1]
    V = A @ meat @ A * G / (G - 1) * (n - 1) / (n - k)
    se = np.sqrt(np.diag(V))
    tcrit = stats.t.ppf(0.975, G - 1)
    return pd.DataFrame(
        [
            {
                "term": nm,
                "estimate": b[i],
                "se": se[i],
                "lo95": b[i] - tcrit * se[i],
                "hi95": b[i] + tcrit * se[i],
                "p": 2 * stats.t.sf(abs(b[i] / se[i]), G - 1),
            }
            for i, nm in enumerate(names)
        ]
    )


def mk_hamed_rao(y, t):
    """Mann-Kendall with Hamed and Rao's variance correction for autocorrelation (ranks of the Sen-detrended series,
    lags whose autocorrelation is significant at 5%)."""
    ok = np.isfinite(y)
    y, t = y[ok], t[ok]
    n = len(y)
    s = sum(np.sign(y[j] - y[i]) for i in range(n - 1) for j in range(i + 1, n))
    var0 = n * (n - 1) * (2 * n + 5) / 18
    slope = stats.theilslopes(y, t).slope
    r = stats.rankdata(y - slope * t)
    r = r - r.mean()
    acf = np.array([np.sum(r[:-k] * r[k:]) / np.sum(r * r) for k in range(1, n)])
    sig = np.abs(acf) > stats.norm.ppf(0.975) / np.sqrt(n)
    k = np.arange(1, n)
    ratio = 1 + 2 / (n * (n - 1) * (n - 2)) * np.sum(((n - k) * (n - k - 1) * (n - k - 2) * acf)[sig])
    var = var0 * max(ratio, 1e-9)
    z = (s - np.sign(s)) / np.sqrt(var) if s != 0 else 0.0
    z0 = (s - np.sign(s)) / np.sqrt(var0) if s != 0 else 0.0
    return {"mk_p": 2 * stats.norm.sf(abs(z0)), "mk_p_hamed_rao": 2 * stats.norm.sf(abs(z)), "variance_ratio": ratio}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    warnings.simplefilter("ignore", RuntimeWarning)
    d, kept, comp = data()
    t = ecoregion_springs(d, kept["rule1"], comp)
    t.to_csv(OUT / "ecoregion_spring.csv", index=False)
    m1, m2 = fit(t), fit(t, split=True)
    model = pd.concat([m1.assign(model="one beta"), m2.assign(model="a beta for each satellite's years")])
    model.to_csv(OUT / "model.csv", index=False)
    beta = m1.set_index("term").loc["beta", "estimate"]

    dep = t.pivot(index="ecoregion", columns="year", values="departure")
    seg_dep = dep.reindex(d["ecoregion"]).to_numpy(float)  # each segment's ecoregion departure, every spring
    w = d["piece_m"].to_numpy(float)
    rows = []
    for j, y in enumerate(YEARS):
        row = {
            "year": int(y),
            "sensor": "Landsat" if y <= 2017 else "Sentinel-2",
            "statewide_departure": np.average(
                dep[y], weights=t[t["year"] == y].set_index("ecoregion").loc[dep.index, "km"]
            ),
        }
        for key, g in kept.items():
            ok = np.isfinite(g[:, j])
            row[f"{key}_raw"] = wmedian(g[ok, j], w[ok])
            adj = g[:, j] - beta * seg_dep[:, j]
            row[f"{key}_adjusted"] = wmedian(adj[ok], w[ok])
        rows.append(row)
    by = pd.DataFrame(rows)
    by.to_csv(OUT / "by_spring.csv", index=False)

    tr = []
    for key, name in RECORDS.items():
        for kind in ("raw", "adjusted"):
            v = by[f"{key}_{kind}"].to_numpy(float)
            for a, b in ((2008, 2026), (2008, 2017), (2018, 2026)):
                m = (YEARS >= a) & (YEARS <= b)
                ts, tau = stats.theilslopes(v[m], YEARS[m]), stats.kendalltau(YEARS[m], v[m])
                tr.append(
                    {
                        "record": name,
                        "series": kind,
                        "first": a,
                        "last": b,
                        "per_decade": ts.slope * 10,
                        "lo": ts.low_slope * 10,
                        "hi": ts.high_slope * 10,
                        "tau": tau.statistic,
                        **mk_hamed_rao(v[m], YEARS[m].astype(float)),
                    }
                )
    trends = pd.DataFrame(tr)
    trends.to_csv(OUT / "trends.csv", index=False)
    figure(by, beta)
    summary(t, model, by, trends, beta)


def figure(by, beta):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), dpi=200, gridspec_kw={"width_ratios": [1.6, 1]})
    ax = axes[0]
    ax.axhline(0, color="#ccc", lw=0.8)
    ax.axvspan(2017.5, 2026.5, color="#f3eee9", lw=0, zorder=0)
    ax.plot(by["year"], by["rule1_raw"], "-o", ms=3, color="#9a9a9a", label="As measured (rule 1)")
    ax.plot(
        by["year"], by["rule1_adjusted"], "-o", ms=3, color="#500000", lw=1.8, label="Adjusted for spring greenness"
    )
    ax.plot(
        by["year"],
        by["whole_adjusted"],
        "--",
        color="#4a90c8",
        lw=1.2,
        label="Adjusted, only pipelines there the whole record",
    )
    ax.set_xticks(range(2008, 2027, 2))
    ax.tick_params(labelsize=7.5)
    ax.set_ylabel("0-50 m NDVI gap (Sentinel-2 scale)", fontsize=8)
    ax.set_title("Every pipeline with clean comparison land, every spring", fontsize=9, loc="left")
    ax.legend(fontsize=7, frameon=False, loc="lower left")
    ax = axes[1]
    ax.bar(by["year"], by["statewide_departure"], color=np.where(by["statewide_departure"] > 0, "#2e6b3a", "#c47c2b"))
    ax.axhline(0, color="#999", lw=0.8)
    ax.set_xticks(range(2008, 2027, 3))
    ax.tick_params(labelsize=7.5)
    ax.set_title(
        f"How green each spring was (nearby land, departure)\nbeta = {beta:+.4f} gap per 1.0 NDVI greener",
        fontsize=9,
        loc="left",
    )
    for a in axes:
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
    fig.savefig(OUT / "figure.png", facecolor="white", bbox_inches="tight")
    plt.close(fig)


def summary(t, model, by, trends, beta):
    def row(rec, kind, a, b):
        r = trends[
            (trends["record"] == rec) & (trends["series"] == kind) & (trends["first"] == a) & (trends["last"] == b)
        ].iloc[0]
        return (
            f"{r['per_decade']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}], tau {r['tau']:+.2f}, Mann-Kendall p "
            f"{r['mk_p']:.3f}, Hamed-Rao p {r['mk_p_hamed_rao']:.3f}"
        )

    L = [
        f"# Weather-adjusted trend, every pipeline ({pd.Timestamp.today():%Y-%m-%d})",
        "",
        "Every segment with clean comparison land; D37 rule 1 with its crop filter. Greenness = the comparison land's "
        "NDVI, as a departure from the ecoregion's mean within each satellite's years. First results, not findings.",
        "",
        "## How much a green spring moves the gap (11 ecoregions x 19 springs; SEs clustered by spring)",
        "",
        "| Model | Term | Estimate [95%] | p |",
        "|---|---|---|---|",
    ]
    L += [
        f"| {r.model} | {r.term} | {r.estimate:+.4f} [{r.lo95:+.4f}, {r.hi95:+.4f}] | {r.p:.4f} |"
        for r in model.itertuples()
    ]
    L += [
        "",
        f"A spring 0.05 NDVI greener than usual widens the gap by about {abs(beta) * 0.05:.4f} NDVI "
        f"(the network's gap is about 0.008). The model's trend term is the trend with greenness held fixed.",
        "",
        "## Trends of the statewide series (Theil-Sen per decade [95%])",
        "",
    ]
    for rec in RECORDS.values():
        L.append(f"**{rec}**")
        for a, b in ((2008, 2026), (2008, 2017), (2018, 2026)):
            L.append(f"- {a}-{b}: as measured {row(rec, 'raw', a, b)}; adjusted {row(rec, 'adjusted', a, b)}")
        L.append("")
    L += [
        "| Spring | Greenness departure | Rule 1, as measured | Rule 1, adjusted | Whole record, as measured | Whole record, adjusted |",
        "|---|---|---|---|---|---|",
    ]
    L += [
        f"| {r.year} | {r.statewide_departure:+.3f} | {r.rule1_raw:+.4f} | {r.rule1_adjusted:+.4f} | {r.whole_raw:+.4f} | "
        f"{r.whole_adjusted:+.4f} |"
        for r in by.itertuples()
    ]
    L += [
        "",
        "Hamed-Rao p corrects the Mann-Kendall test when springs resemble their neighbors (variance_ratio in "
        "trends.csv; above 1 means neighbors resemble each other and the plain test is too confident).",
        "",
        "Files: ecoregion_spring.csv, model.csv, by_spring.csv, trends.csv, figure.png.",
    ]
    (OUT / "SUMMARY.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
