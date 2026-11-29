"""Four ways to express the land beside pipelines, and what each region's normal noise means for finding spills.

Added Oct 12: deserts have little NDVI to begin with, so compare every option for putting ecoregion gaps on a
comparable footing.
The corridor gap (every pipeline with clean comparison land, Sentinel-2 2018-2026 pooled, D37 rule 1;
every_pipeline_record.py), per ecoregion and for Texas, four ways:
  1. NDVI gap, raw;
  2. % of the nearby land's NDVI (what Results at a glance reports);
  3. plant-cover points: the gap as fractional vegetation cover, FVC = (NDVI - soil) / (full - soil) (Gutman and
     Ignatov 1998, Int. J. Remote Sens. 19: 1533-1543; Carlson and Ripley 1997, Remote Sens. Environ. 62: 241-252),
     so one point is 1% of the ground;
  4. % of the nearby land's plant cover: the points over the nearby land's own FVC.
Reference values come from our own data (Sentinel-2 springs 2018-2026, every zone, band or comparison ring, with at
least 20 pixels of the class): bare soil = the pixel-weighted 5th percentile of NLCD 31 (barren) zone means in each
ecoregion, the statewide value where an ecoregion has fewer than 200 such zones; full cover = the statewide
pixel-weighted 98th percentile of NLCD 41-43 (forest) zone means. Sensitivity: soil at the 2nd and 10th percentiles,
full cover at the 95th and 99.5th; each estimate's range over the nine combinations.
Intervals: the bootstrap over whole pipeline systems (ecoregion_bootstrap.py: T-4 permits, 4,000 draws, percentile).
Trend: the statewide record 2008-2026 (rule 1) in plant-cover points beside NDVI, Theil-Sen and Kendall's tau.
Needles: the spill detector's ecoregion floors (spill_detector_synth/floors.csv, Landsat record, put on the
Sentinel-2 scale with the sample's slope). A spill is flagged at a score of -2, so where the floor binds it must lower
the 50 m circle's NDVI by about twice the floor: shown in NDVI, plant-cover points and % of the nearby land's plant
cover (the corridor comparison land's NDVI stands in for the land around spills).
Writes outputs/results/calibration_options/: endmembers.csv, by_ecoregion.csv, sensitivity.csv, trend.csv,
needles.csv, figure.png, SUMMARY.md.
Usage: python calibration_options.py [--draws 4000]
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import data_rules  # noqa: E402
import ecoregion_bootstrap as eb  # noqa: E402
import every_pipeline_record as epr  # noqa: E402
from common.config import R, STATS  # noqa: E402
from common.land_cover import read_export  # noqa: E402

OUT = R / "calibration_options"
SOIL_Q, FULL_Q = [0.02, 0.05, 0.10], [0.95, 0.98, 0.995]
MAIN_SOIL, MAIN_FULL = 0.05, 0.98
MIN_ZONES, MIN_PX = 200, 20
FLAG = 2.0  # spill score that flags (detectors.csv: flagged_at_minus2)
MEASURES = ["NDVI gap", "% of nearby NDVI", "Plant-cover points", "% of nearby plant cover"]


def wquantile(v, w, q):
    o = np.argsort(v)
    c = np.cumsum(w[o])
    return float(v[o][min(np.searchsorted(c, q * c[-1]), len(v) - 1)])


def reference_values() -> pd.DataFrame:
    """Bare-soil and full-cover NDVI from the Sentinel-2 zone means (cached in endmembers_zones.parquet)."""
    cache = OUT / "endmembers_zones.parquet"
    if cache.exists():
        z = pd.read_parquet(cache)
    else:
        parts = []
        for f in sorted(STATS.glob("wall_*_wall_20[12][0-9].csv")):
            if "_landsat_wall_" in f.name or int(f.stem[-4:]) < 2018:
                continue
            d = read_export(f, ["landcover", "NDVI_mean", "NDVI_count"], match="landcover")
            d = d[d["landcover"].isin([31, 41, 42, 43]) & (d["NDVI_count"] >= MIN_PX)]
            parts.append(d.assign(region=f.name[len("wall_") : -len("_wall_2026.csv")], spring=int(f.stem[-4:])))
        z = pd.concat(parts, ignore_index=True)
        z.to_parquet(cache, index=False)
    bare, forest = z[z["landcover"] == 31], z[z["landcover"] != 31]
    rows = []
    for region in sorted(z["region"].unique()) + ["Texas"]:
        b = bare if region == "Texas" else bare[bare["region"] == region]
        fallback = len(b) < MIN_ZONES
        b = bare if fallback else b
        row = {
            "region": region,
            "bare_zones": int((bare if region == "Texas" else bare[bare["region"] == region]).shape[0]),
            "soil_from": "statewide" if fallback else "this ecoregion",
        }
        for q in SOIL_Q:
            row[f"soil_p{q * 100:g}"] = wquantile(b["NDVI_mean"].to_numpy(float), b["NDVI_count"].to_numpy(float), q)
        for q in FULL_Q:
            row[f"full_p{q * 100:g}"] = wquantile(
                forest["NDVI_mean"].to_numpy(float), forest["NDVI_count"].to_numpy(float), q
            )
        rows.append(row)
    return pd.DataFrame(rows)


def measures(gap, comp, dfvc, fvc):
    """The four measures from group medians (gap and comp in NDVI; dfvc and fvc as fractions)."""
    return np.array([gap, -gap / comp * 100, -dfvc * 100, -dfvc / fvc * 100])


def main(a):
    OUT.mkdir(parents=True, exist_ok=True)
    ref = reference_values()
    ref.to_csv(OUT / "endmembers.csv", index=False)
    refi = ref.set_index("region")
    d = eb.data()
    full = epr.load()[["segment_id", "region"]]
    d = d.merge(full, on="segment_id", how="left")
    w = d["piece_m"].to_numpy(float)
    gap, comp = d["gap"].to_numpy(float), d["comp"].to_numpy(float)

    def fvc_arrays(sq, fq):
        s = d["region"].map(refi[f"soil_p{sq * 100:g}"]).to_numpy(float)
        v = refi.loc["Texas", f"full_p{fq * 100:g}"]
        return gap / (v - s), (comp - s) / (v - s)

    groups = {e: np.flatnonzero(d["ecoregion"].to_numpy() == e) for e in sorted(d["ecoregion"].unique())}
    groups["Texas"] = np.arange(len(d))
    names = list(groups)
    dfvc, fvc = fvc_arrays(MAIN_SOIL, MAIN_FULL)
    med = {k: eb.Medians(x, groups) for k, x in (("gap", gap), ("comp", comp), ("dfvc", dfvc), ("fvc", fvc))}
    est = {k: m(w) for k, m in med.items()}
    point = {g: measures(est["gap"][g], est["comp"][g], est["dfvc"][g], est["fvc"][g]) for g in names}

    # bootstrap over whole pipeline systems (T-4 permits), as in ecoregion_bootstrap.py
    rng = np.random.default_rng(392)
    codes, uniq = pd.factorize(d["T4PERMIT"].fillna("(none)"))
    n = len(uniq)
    draws = np.empty((a.draws, len(names), 4))
    for b in range(a.draws):
        ww = w * np.bincount(rng.integers(0, n, n), minlength=n)[codes]
        e = {k: m(ww) for k, m in med.items()}
        draws[b] = [measures(e["gap"][g], e["comp"][g], e["dfvc"][g], e["fvc"][g]) for g in names]

    # sensitivity to the reference values: point estimates over the nine combinations
    sens = []
    for sq in SOIL_Q:
        for fq in FULL_Q:
            x, y = fvc_arrays(sq, fq)
            mx, my = eb.Medians(x, groups)(w), eb.Medians(y, groups)(w)
            for g in names:
                sens.append(
                    {
                        "soil_q": sq,
                        "full_q": fq,
                        "group": g,
                        "points": -mx[g] * 100,
                        "pct_cover": -mx[g] / my[g] * 100,
                        "nearby_cover": my[g] * 100,
                    }
                )
    sens = pd.DataFrame(sens)
    sens.to_csv(OUT / "sensitivity.csv", index=False)
    rng_ = sens.groupby("group").agg(
        points_min=("points", "min"),
        points_max=("points", "max"),
        pct_cover_min=("pct_cover", "min"),
        pct_cover_max=("pct_cover", "max"),
    )

    rows = []
    for j, g in enumerate(names):
        r = {
            "ecoregion": g,
            "km": w[groups[g]].sum() / 1000,
            "nearby_ndvi": est["comp"][g],
            "nearby_cover_pct": est["fvc"][g] * 100,
        }
        for k, mname in enumerate(MEASURES):
            lo, hi = np.percentile(draws[:, j, k], [2.5, 97.5])
            r |= {mname: point[g][k], f"{mname} lo95": lo, f"{mname} hi95": hi}
        r |= rng_.loc[g].to_dict()
        r["pct_cover_unstable"] = est["fvc"][g] < 0.10
        rows.append(r)
    by = pd.DataFrame(rows)
    by.to_csv(OUT / "by_ecoregion.csv", index=False)

    tr = trend_in_cover(refi)
    nd = needles(by, refi)
    figure(by, tr, nd)
    summary(ref, by, tr, nd, a.draws, n)


def trend_in_cover(refi) -> pd.DataFrame:
    """The statewide record 2008-2026 (rule 1, Sentinel-2 scale) in NDVI and in plant-cover points."""
    d = epr.load()
    rec = epr.on_s2_scale(d)
    st = pd.read_csv(epr.OUT / "strips.csv", usecols=["segment_id", "appeared"]).set_index("segment_id")["appeared"]
    appeared = d["segment_id"].map(st).to_numpy(float)
    kept = np.where(np.isfinite(appeared)[:, None] & (epr.YEARS[None, :] < appeared[:, None]), np.nan, rec)
    s = d["region"].map(refi[f"soil_p{MAIN_SOIL * 100:g}"]).to_numpy(float)
    v = refi.loc["Texas", f"full_p{MAIN_FULL * 100:g}"]
    w = d["piece_m"].to_numpy(float)
    ndvi, _ = epr.yearly(kept, w)
    pts, _ = epr.yearly(-kept / (v - s)[:, None] * 100, w)
    t = pd.DataFrame({"year": epr.YEARS, "ndvi_gap": ndvi, "plant_cover_points_less": pts})
    t.to_csv(OUT / "trend.csv", index=False)
    return t


def needles(by, refi) -> pd.DataFrame:
    """The smallest drop at a spill circle the detector flags, where the ecoregion's floor binds."""
    floors = pd.read_csv(R / "spill_detector_synth" / "floors.csv")
    ls = floors[floors["record"] == "Landsat"].set_index("ecoregion")
    s2 = floors[floors["record"] == "Sentinel-2"].set_index("ecoregion")
    slope = epr.FIT["slope"]
    v = refi.loc["Texas", f"full_p{MAIN_FULL * 100:g}"]
    region_of = {r.split("_", 1)[1].replace("_", " ").title(): r for r in refi.index if r != "Texas"}
    b = by.set_index("ecoregion")
    rows = []
    for e in ls.index:
        s = refi.loc[region_of[e], f"soil_p{MAIN_SOIL * 100:g}"]
        row = {
            "ecoregion": e,
            "nearby_cover_pct": b.loc[e, "nearby_cover_pct"],
            "corridor_points": b.loc[e, "Plant-cover points"],
        }
        for tag, f, k in (("landsat", ls, slope), ("s2", s2, 1.0)):  # Landsat floors put on the Sentinel-2 scale
            if e not in f.index:
                continue
            drop = FLAG * f.loc[e, "floor"] * k
            row |= {
                f"{tag}_spills_and_fakes": int(f.loc[e, "units"]),
                f"{tag}_floor_ndvi": f.loc[e, "floor"] * k,
                f"{tag}_floor_from": "statewide" if f.loc[e, "units"] < data_rules.MIN_SITES else "this ecoregion",
                f"{tag}_drop_ndvi": drop,
                f"{tag}_drop_points": drop / (v - s) * 100,
                f"{tag}_drop_pct_of_cover": drop / (b.loc[e, "nearby_ndvi"] - s) * 100,
            }
        rows.append(row)
    t = pd.DataFrame(rows).sort_values("landsat_drop_pct_of_cover")
    t.to_csv(OUT / "needles.csv", index=False)
    return t


def figure(by, tr, nd):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    order = by[by["ecoregion"] != "Texas"].sort_values("nearby_ndvi")["ecoregion"].tolist() + ["Texas"]
    b = by.set_index("ecoregion").loc[order]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8.4), dpi=200, gridspec_kw={"hspace": 0.42, "wspace": 0.12})
    y = np.arange(len(order))
    titles = {
        "NDVI gap": "1. NDVI gap (raw)",
        "% of nearby NDVI": "2. % less than the nearby land's NDVI\n(Results at a glance)",
        "Plant-cover points": "3. Plant-cover points less\n(% of the ground covered by plants)",
        "% of nearby plant cover": "4. % less than the nearby land's plant cover",
    }
    for ax, mname in zip([axes[0, 0], axes[0, 1], axes[0, 2], axes[1, 0]], MEASURES):
        sign = -1 if mname == "NDVI gap" else 1
        x, lo, hi = sign * b[mname], sign * b[f"{mname} lo95"], sign * b[f"{mname} hi95"]
        ax.hlines(y, np.minimum(lo, hi), np.maximum(lo, hi), color="#500000", lw=2)
        if mname in ("Plant-cover points", "% of nearby plant cover"):
            k = "points" if mname == "Plant-cover points" else "pct_cover"
            ax.hlines(y + 0.28, b[f"{k}_min"], b[f"{k}_max"], color="#c49a6c", lw=1.2)
        ax.scatter(x, y, color="#500000", s=22, zorder=3, edgecolor="white", lw=0.6)
        ax.set_title(titles[mname], fontsize=9, loc="left")
        ax.set_yticks(y)
        ax.set_yticklabels(
            [f"{e} (NDVI {b.loc[e, 'nearby_ndvi']:.2f})" for e in order] if ax in (axes[0, 0], axes[1, 0]) else [],
            fontsize=7,
        )
        ax.tick_params(axis="x", labelsize=7)
        ax.axhline(len(order) - 1.5, color="#dddddd", lw=0.8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0, 0].set_xlabel("NDVI less than nearby land", fontsize=7.5)
    axes[0, 2].text(
        0.98,
        0.02,
        "tan: range over the soil and\nfull-cover reference values",
        transform=axes[0, 2].transAxes,
        ha="right",
        fontsize=7,
        color="#8a6a45",
    )

    ax = axes[1, 1]
    ax.plot(
        tr["year"], tr["plant_cover_points_less"], "-o", ms=3, color="#500000", label="Plant-cover points less (left)"
    )
    ax2 = ax.twinx()
    ax2.plot(tr["year"], -tr["ndvi_gap"], "-o", ms=2.5, color="#9a9a9a", label="NDVI less (right)")
    ax.set_title("5. Texas 2008-2026 (rule 1): the lines\ncoincide; converting only rescales", fontsize=9, loc="left")
    ax.set_xticks(range(2008, 2027, 3))
    ax.tick_params(labelsize=7)
    ax2.tick_params(labelsize=7)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7, frameon=False, loc="upper left")

    ax = axes[1, 2]
    t = nd.set_index("ecoregion")
    yy = np.arange(len(t))
    ax.barh(yy + 0.19, t["landsat_drop_pct_of_cover"], color="#4a90c8", height=0.36, label="Landsat (spills 2010+)")
    ax.barh(
        yy - 0.19,
        t["s2_drop_pct_of_cover"],
        color="#9cc3e4",
        height=0.36,
        label="Sentinel-2 (2018+; pale = statewide floor)",
    )
    for i, (e, r) in enumerate(t.iterrows()):
        ax.text(
            r["landsat_drop_pct_of_cover"] + 1, i + 0.19, f"{r['landsat_drop_points']:.1f} pts", va="center", fontsize=6
        )
        ax.text(
            r["s2_drop_pct_of_cover"] + 1,
            i - 0.19,
            f"{r['s2_drop_points']:.1f} pts" + (" *" if r["s2_floor_from"] == "statewide" else ""),
            va="center",
            fontsize=6,
            color="#555",
        )
    ax.legend(fontsize=6.5, frameon=False, loc="upper left", bbox_to_anchor=(0, -0.13), ncol=2)
    ax.set_xlim(0, t["landsat_drop_pct_of_cover"].max() * 1.32)
    ax.set_yticks(yy)
    ax.set_yticklabels(t.index, fontsize=7)
    ax.yaxis.tick_right()
    ax.tick_params(axis="x", labelsize=7)
    ax.set_xlabel("% of the nearby land's plant cover", fontsize=7.5)
    ax.set_title(
        "6. Needles: the smallest spill the detector flags\n(labels: plant-cover points; * statewide floor)",
        fontsize=9,
        loc="left",
    )
    for s in ("top", "left"):
        ax.spines[s].set_visible(False)
    fig.suptitle(
        "Every pipeline with clean comparison land, Sentinel-2 2018-2026, four ways to measure; 95% intervals from "
        "resampling whole pipeline systems",
        fontsize=10,
        x=0.01,
        ha="left",
    )
    fig.savefig(OUT / "figure.png", facecolor="white", bbox_inches="tight")
    plt.close(fig)


def summary(ref, by, tr, nd, draws, n_clusters):
    b = by.set_index("ecoregion")
    order = by[by["ecoregion"] != "Texas"].sort_values("nearby_ndvi")["ecoregion"].tolist() + ["Texas"]
    tx = ref.set_index("region").loc["Texas"]
    t_ndvi = epr.trend(tr["year"].to_numpy(), tr["ndvi_gap"].to_numpy(float))
    t_pts = epr.trend(tr["year"].to_numpy(), tr["plant_cover_points_less"].to_numpy(float))

    def ci(r, m, f="{:.1f}"):
        return f"{f.format(r[m])} [{f.format(r[m + ' lo95'])}, {f.format(r[m + ' hi95'])}]"

    L = [
        f"# Four ways to measure the land beside pipelines, and the needles ({pd.Timestamp.today():%Y-%m-%d})",
        "",
        f"Every segment with clean comparison land; Sentinel-2 2018-2026 pooled; D37 rule 1. 95% intervals from {draws:,} "
        f"draws of whole pipeline systems ({n_clusters:,} T-4 permits). First results, not findings.",
        "",
        f"Reference values from our own zones: full cover NDVI {tx['full_p98']:.3f} (forest, 98th percentile; "
        f"{tx['full_p95']:.3f}-{tx['full_p99.5']:.3f} at 95th-99.5th); bare soil statewide {tx['soil_p5']:.3f} "
        f"({tx['soil_p2']:.3f}-{tx['soil_p10']:.3f} at 2nd-10th). Per ecoregion in endmembers.csv.",
        "",
        "| Ecoregion | Nearby NDVI | Nearby plant cover | 1. NDVI gap | 2. % of nearby NDVI | 3. Plant-cover points less "
        "(reference range) | 4. % of nearby plant cover (reference range) |",
        "|---|---|---|---|---|---|---|",
    ]
    for e in order:
        r = b.loc[e]
        flag = " (unstable: nearby cover under 10%)" if r["pct_cover_unstable"] else ""
        L.append(
            f"| {e} | {r['nearby_ndvi']:.3f} | {r['nearby_cover_pct']:.0f}% | {ci(r, 'NDVI gap', '{:+.4f}')} | "
            f"{ci(r, '% of nearby NDVI')}% | {ci(r, 'Plant-cover points')} ({r['points_min']:.1f}-{r['points_max']:.1f}) | "
            f"{ci(r, '% of nearby plant cover')}% ({r['pct_cover_min']:.0f}-{r['pct_cover_max']:.0f}){flag} |"
        )
    L += [
        "",
        "## Trend, Texas 2008-2026 (rule 1)",
        "",
        f"- NDVI: {t_ndvi['per_decade']:+.4f} per decade [{t_ndvi['lo']:+.4f}, {t_ndvi['hi']:+.4f}], tau {t_ndvi['tau']:+.2f} (p {t_ndvi['p']:.3f}).",
        f"- Plant-cover points less: {t_pts['per_decade']:+.2f} per decade [{t_pts['lo']:+.2f}, {t_pts['hi']:+.2f}], "
        f"tau {t_pts['tau']:+.2f} (p {t_pts['p']:.3f}).",
        "",
        "## Needles: the smallest spill the detector flags (score -2 where the ecoregion floor binds)",
        "",
        "| Ecoregion | Landsat: spills and fakes | Landsat: smallest flagged drop, NDVI / points / % of cover | "
        "Sentinel-2: spills and fakes | Sentinel-2: same | Corridor gap (points) |",
        "|---|---|---|---|---|---|",
    ]
    for r in nd.to_dict("records"):
        star = " (statewide floor)" if r["s2_floor_from"] == "statewide" else ""
        L.append(
            f"| {r['ecoregion']} | {r['landsat_spills_and_fakes']} | {r['landsat_drop_ndvi']:.4f} / {r['landsat_drop_points']:.1f} / "
            f"{r['landsat_drop_pct_of_cover']:.0f}% | {r['s2_spills_and_fakes']} | {r['s2_drop_ndvi']:.4f} / "
            f"{r['s2_drop_points']:.1f} / {r['s2_drop_pct_of_cover']:.0f}%{star} | {r['corridor_points']:.1f} |"
        )
    L += [
        "",
        "Reading it: measures 1-2 are in NDVI, which counts bare soil as a little green and flattens in dense forest; "
        "3-4 convert to the share of ground covered by plants. 3 compares regions on the same footing (points of ground); "
        "4 says how much of what grows there is missing, and it is least certain where little grows. The needles table "
        "uses the corridor comparison land as a stand-in for the land around spills. Bare-soil values are low "
        "percentiles of barren-zone means; where barren land is mostly regrowing patches (East Texas) they read a little "
        "green, which moves little there because the nearby land is far above soil.",
        "",
        "Files: endmembers.csv, by_ecoregion.csv, sensitivity.csv, trend.csv, needles.csv, figure.png.",
    ]
    (OUT / "SUMMARY.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--draws", type=int, default=4000)
    main(ap.parse_args())
