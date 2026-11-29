"""Open exploration of every pipeline with clean comparison land (Oct 12).

Seven questions, each on the whole network (outputs/agent/network_segments.parquet and the wall-to-wall exports):
  1. systems   Do the springs D37 rule 1 dates a new strip to match when named pipelines were built? Every segment of
               a named system: the share with a dated strip and the springs they date to.
  2. healing   After a strip appears, how does its gap change? Event study: the length-weighted median gap (Sentinel-2
               scale) by years since the strip appeared, statewide and for three vegetation groups.
  3. landcover Which land shows pipelines most? Each segment's gap within one NLCD class (band and comparison ring
               both >= 20 pixels of it), median over its Sentinel-2 springs; per class, the pixel-weighted median and
               % of the comparison land's NDVI, intervals from resampling whole pipeline systems (1,000 draws).
  4. mapping   Does a badly mapped line hide its strip? Gap by mapping accuracy, raw and standardized to the
               statewide mix of ecoregion x pipe size (direct standardization over cells, as plan D27).
  5. abandoned Do abandoned lines heal? In service against abandoned, raw and standardized the same way.
  6. weather   Is the gap bigger in green springs? Per ecoregion and Sentinel-2 spring, the gap against the comparison
               land's NDVI, both as departures from the ecoregion's own mean; slope and a permutation p (springs
               shuffled within each ecoregion, 10,000 times).
  7. crops     Are rule 1's "new strips" in cropland a crop change rather than a pipeline? Cropland share (NLCD 81-82)
               of each segment's 0-50 m band, for the dated strips and for the most extreme gaps.
Writes outputs/results/exploration_2026-10-12/: one CSV per question, figure_<question>.png and SUMMARY.md.
Usage: python explore_network.py
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pyogrio

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import every_pipeline_record as epr  # noqa: E402
from common.config import P, R, S, STATS  # noqa: E402
from common.land_cover import read_export  # noqa: E402
from common.rings import segment_of  # noqa: E402
from common.stats import wmedian  # noqa: E402
from strip_diagram import COMP  # noqa: E402

OUT = R / "exploration_2026-10-12"
AGENT = P / "outputs" / "agent"
YEARS = epr.YEARS
NLCD = {
    11: "Open water",
    21: "Developed, open space",
    22: "Developed, low",
    31: "Barren",
    41: "Deciduous forest",
    42: "Evergreen forest",
    43: "Mixed forest",
    52: "Shrub/scrub",
    71: "Grassland/herbaceous",
    81: "Pasture/hay",
    82: "Cultivated crops",
    90: "Woody wetlands",
    95: "Herbaceous wetlands",
}
GROUPS = {
    "Desert and brush (Chihuahuan, Edwards Plateau, Southern Texas Plains)": [
        "Chihuahuan Deserts",
        "Edwards Plateau",
        "Southern Texas Plains",
    ],
    "East Texas forest (South Central Plains, East Central Texas Plains)": [
        "South Central Plains",
        "East Central Texas Plains",
    ],
    "Plains, prairie and coast (the other six)": [
        "High Plains",
        "Southwestern Tablelands",
        "Central Great Plains",
        "Cross Timbers",
        "Texas Blackland Prairies",
        "Western Gulf Coastal Plain",
    ],
}
SYSTEMS = [
    "GCX",
    "GRAY OAK PIPELINE",
    "SHIN OAK",
    "WHISTLER PIPELINE",
    "BLACKCOMB PIPELINE",
    "EPIC CRUDE PIPELINE SYSTEM",
    "PERMIAN HIGHWAY PIPELINE",
    "CACTUS II",
    "MATTERHORN EXPRESS",
    "TILDEN",
    "MAVERICK SYSTEM",
    "EAGLE FORD WEST",
    "EAGLE FORD EAST",
    "EAGLE FORD DILLEY",
]
rng = np.random.default_rng(392)


def network() -> pd.DataFrame:
    seg = pd.read_parquet(AGENT / "network_segments.parquet")
    lab = pd.concat(
        [
            pyogrio.read_dataframe(
                f,
                layer="segments",
                read_geometry=False,
                where="has_comparison = 1",
                columns=["segment_id", "OPER_NM", "SYS_NM"],
            )
            for f in sorted(S.glob("[0-9][0-9]_*.gpkg"))
        ]
    )
    return seg.merge(lab, on="segment_id", how="left")


def boot_by_permit(seg: pd.DataFrame, stat, draws=1000) -> tuple[float, float]:
    codes, uniq = pd.factorize(seg["T4PERMIT"].fillna("(none)"))
    n = len(uniq)
    out = [stat(np.bincount(rng.integers(0, n, n), minlength=n)[codes]) for _ in range(draws)]
    return tuple(np.nanpercentile(out, [2.5, 97.5]))


# ---- 1. named systems --------------------------------------------------------------------------------------------
def systems(seg):
    rows = []
    for name in SYSTEMS:
        s = seg[seg["SYS_NM"].str.upper().str.strip() == name]
        if s.empty:
            s = seg[
                seg["SYS_NM"].str.upper().str.contains(name.split()[0], na=False, regex=False)
                & seg["SYS_NM"].str.upper().str.contains(name.split()[-1], na=False, regex=False)
            ]
        if s.empty:
            rows.append({"system": name, "segments": 0})
            continue
        dated = s["strip_appeared"].dropna().astype(int)
        km_by_year = s.dropna(subset=["strip_appeared"]).groupby(s["strip_appeared"].dropna().astype(int))["km"].sum()
        rows.append(
            {
                "system": name,
                "operators": "; ".join(sorted(s["OPER_NM"].dropna().unique())[:3]),
                "segments": len(s),
                "km": s["km"].sum(),
                "share_dated": len(dated) / len(s),
                "most_common_spring": int(km_by_year.idxmax()) if len(km_by_year) else None,
                "share_at_that_spring": km_by_year.max() / km_by_year.sum() if len(km_by_year) else None,
                "springs": ", ".join(f"{y}: {n}" for y, n in dated.value_counts().sort_index().items()),
            }
        )
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "1_systems.csv", index=False)
    return t


# ---- 2. healing --------------------------------------------------------------------------------------------------
def healing(seg):
    new = seg.dropna(subset=["strip_appeared"])
    gaps = new[[f"gap_{y}" for y in YEARS]].to_numpy(float)
    k = YEARS[None, :] - new["strip_appeared"].to_numpy(float)[:, None]
    w = np.repeat(new["piece_m"].to_numpy(float)[:, None], len(YEARS), 1)
    eco = np.repeat(new["ecoregion"].to_numpy()[:, None], len(YEARS), 1)
    rows = []
    for label, members in [("Texas", None)] + list(GROUPS.items()):
        m = np.ones_like(k, bool) if members is None else np.isin(eco, members)
        for kk in range(-8, 16):
            sel = m & (k == kk) & np.isfinite(gaps)
            if sel.sum() >= 30:
                rows.append(
                    {
                        "group": label,
                        "years_since": kk,
                        "segment_springs": int(sel.sum()),
                        "median_gap": wmedian(gaps[sel], w[sel]),
                    }
                )
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "2_healing.csv", index=False)
    return t


# ---- 3. land cover -----------------------------------------------------------------------------------------------
def by_class(seg):
    cache = OUT / "3_segment_class.parquet"
    if not cache.exists():
        parts = []
        for f in sorted(STATS.glob("wall_*_wall_20[12][0-9].csv")):
            if "_landsat_wall_" in f.name or int(f.stem[-4:]) < 2018:
                continue
            d = read_export(f, ["zone_id", "landcover", "NDVI_mean", "NDVI_count"])
            d = d.assign(
                segment_id=segment_of(d["zone_id"]), which=np.where(d["zone_id"].str.endswith(COMP), "comp", "ring")
            )
            w = d.pivot_table(
                index=["segment_id", "landcover"], columns="which", values=["NDVI_mean", "NDVI_count"], aggfunc="first"
            ).dropna()
            w.columns = [f"{a}_{b}" for a, b in w.columns]
            w = w[(w["NDVI_count_ring"] >= 20) & (w["NDVI_count_comp"] >= 20)].reset_index()
            parts.append(w.assign(year=int(f.stem[-4:]), diff=w["NDVI_mean_ring"] - w["NDVI_mean_comp"]))
        c = pd.concat(parts, ignore_index=True)
        c = (
            c.groupby(["segment_id", "landcover"])
            .agg(
                diff=("diff", "median"),
                comp=("NDVI_mean_comp", "median"),
                ring_px=("NDVI_count_ring", "median"),
                springs=("year", "size"),
            )
            .reset_index()
        )
        c = c[c["springs"] >= 3]
        c.to_parquet(cache, index=False)
    c = pd.read_parquet(cache).merge(seg[["segment_id", "T4PERMIT", "strip_appeared"]], on="segment_id")
    rows = []
    for lc, part in c.groupby("landcover"):
        if lc not in NLCD or len(part) < 300:
            continue
        v, cp, wt = part["diff"].to_numpy(float), part["comp"].to_numpy(float), part["ring_px"].to_numpy(float)
        est = -wmedian(v, wt) / wmedian(cp, wt) * 100
        lo, hi = boot_by_permit(
            part, lambda m: -wmedian(v, wt * m) / wmedian(cp, wt * m) * 100 if (wt * m).sum() else np.nan
        )
        rows.append(
            {
                "landcover": NLCD[lc],
                "nlcd": lc,
                "segments": len(part),
                "gap": wmedian(v, wt),
                "comparison_ndvi": wmedian(cp, wt),
                "pct_less": est,
                "lo95": lo,
                "hi95": hi,
            }
        )
    t = pd.DataFrame(rows).sort_values("pct_less", ascending=False)
    t.to_csv(OUT / "3_landcover.csv", index=False)
    return t


# ---- 4 and 5: standardized comparisons ---------------------------------------------------------------------------
def standardized(seg, col, groups):
    """Each group's % of nearby NDVI, raw and directly standardized to the statewide km mix of ecoregion x pipe size."""
    s = seg.dropna(subset=["gap_s2", "comparison_ndvi"])
    s = s[s["diameter_class"] != "Not recorded"]
    mix = s.groupby(["ecoregion", "diameter_class"])["piece_m"].sum()
    mix = mix / mix.sum()
    rows = []
    for g in groups:
        part = s[s[col] == g]

        def raw(m=None):
            ww = part["piece_m"].to_numpy(float) * (1 if m is None else m)
            return (
                -wmedian(part["gap_s2"].to_numpy(float), ww)
                / wmedian(part["comparison_ndvi"].to_numpy(float), ww)
                * 100
            )

        def std(m=None):
            p = part.assign(ww=part["piece_m"].to_numpy(float) * (1 if m is None else m))
            tot, wsum = 0.0, 0.0
            for (e, dcl), cell in p.groupby(["ecoregion", "diameter_class"]):
                if (cell["ww"] > 0).sum() >= 10 and (e, dcl) in mix.index:
                    gp = wmedian(cell["gap_s2"].to_numpy(float), cell["ww"].to_numpy(float))
                    cp = wmedian(cell["comparison_ndvi"].to_numpy(float), cell["ww"].to_numpy(float))
                    tot += mix[(e, dcl)] * (-gp / cp * 100)
                    wsum += mix[(e, dcl)]
            return tot / wsum if wsum else np.nan

        codes, uniq = pd.factorize(part["T4PERMIT"].fillna("(none)"))
        n = len(uniq)
        draws = [(raw(m), std(m)) for m in (np.bincount(rng.integers(0, n, n), minlength=n)[codes] for _ in range(300))]
        draws = np.array(draws)
        rows.append(
            {
                col: g,
                "segments": len(part),
                "km": part["piece_m"].sum() / 1000,
                "pct_less_raw": raw(),
                "raw_lo95": np.nanpercentile(draws[:, 0], 2.5),
                "raw_hi95": np.nanpercentile(draws[:, 0], 97.5),
                "pct_less_standardized": std(),
                "std_lo95": np.nanpercentile(draws[:, 1], 2.5),
                "std_hi95": np.nanpercentile(draws[:, 1], 97.5),
            }
        )
    return pd.DataFrame(rows)


# ---- 6. weather --------------------------------------------------------------------------------------------------
def weather():
    d = epr.load()
    st = pd.read_csv(epr.OUT / "strips.csv", usecols=["segment_id", "appeared"]).set_index("segment_id")["appeared"]
    app = d["segment_id"].map(st).to_numpy(float)
    rows = []
    for y in epr.S2_YEARS:
        keep = ~(np.isfinite(app) & (y < app))
        for e, idx in d[keep].groupby("ecoregion").indices.items():
            part = d[keep].iloc[idx]
            g, c, w = part[f"S{y}"].to_numpy(float), part[f"S{y}_comp"].to_numpy(float), part["piece_m"].to_numpy(float)
            ok = np.isfinite(g) & np.isfinite(c)
            rows.append(
                {"ecoregion": e, "year": y, "gap": wmedian(g[ok], w[ok]), "comparison_ndvi": wmedian(c[ok], w[ok])}
            )
    t = pd.DataFrame(rows)
    for c in ("gap", "comparison_ndvi"):
        t[f"{c}_departure"] = t[c] - t.groupby("ecoregion")[c].transform("mean")
    x, y = t["comparison_ndvi_departure"].to_numpy(), t["gap_departure"].to_numpy()
    slope = np.polyfit(x, y, 1)[0]
    r = np.corrcoef(x, y)[0, 1]
    perm = []
    for _ in range(10000):
        yy = t.groupby("ecoregion")["gap_departure"].transform(lambda s: rng.permutation(s.to_numpy())).to_numpy()
        perm.append(np.polyfit(x, yy, 1)[0])
    p = (np.sum(np.abs(perm) >= abs(slope)) + 1) / (len(perm) + 1)
    t.to_csv(OUT / "6_weather.csv", index=False)
    return t, {"slope": slope, "r": r, "p": p}


# ---- 7. crops ----------------------------------------------------------------------------------------------------
def crops(seg):
    parts = []
    for f in sorted(STATS.glob("wall_*_wall_2026.csv")):
        if "_landsat_wall_" in f.name:
            continue
        d = read_export(f, ["zone_id", "landcover", "NDVI_count"], match="landcover")
        d = d[~d["zone_id"].str.endswith(COMP)].assign(segment_id=lambda x: segment_of(x["zone_id"]))
        tot = d.groupby("segment_id")["NDVI_count"].sum()
        crop = d[d["landcover"].isin([81, 82])].groupby("segment_id")["NDVI_count"].sum()
        parts.append(pd.DataFrame({"crop_share": (crop.reindex(tot.index).fillna(0) / tot)}))
    cs = pd.concat(parts)
    s = seg.merge(cs, left_on="segment_id", right_index=True, how="left")
    s["dated"] = s["strip_appeared"].notna()
    by = (
        s.groupby(["ecoregion", "dated"])
        .agg(segments=("segment_id", "size"), mostly_crops=("crop_share", lambda v: (v >= 0.5).mean()))
        .reset_index()
    )
    extreme = s.dropna(subset=["gap_s2"]).nsmallest(500, "gap_s2")
    out = {
        "by": by,
        "extreme_mostly_crops": (extreme["crop_share"] >= 0.5).mean(),
        "all_mostly_crops": (s["crop_share"] >= 0.5).mean(),
        "dated_mostly_crops": (s.loc[s["dated"], "crop_share"] >= 0.5).mean(),
        "hp2024_mostly_crops": (
            s[(s["ecoregion"] == "High Plains") & (s["strip_appeared"] == 2024)]["crop_share"] >= 0.5
        ).mean(),
        "extreme_ecoregions": extreme["ecoregion"].value_counts().head(4).to_dict(),
    }
    by.to_csv(OUT / "7_crops.csv", index=False)
    s[["segment_id", "crop_share"]].to_parquet(OUT / "7_crop_share.parquet", index=False)
    return out


def figures(heal, lc, wx):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.4, 3.9), dpi=200)
    for (g, part), c in zip(heal.groupby("group", sort=False), ["#2b2b2b", "#c47c2b", "#2e6b3a", "#4a90c8"]):
        ax.plot(
            part["years_since"],
            part["median_gap"],
            "-o",
            ms=2.8,
            lw=1.4 if g != "Texas" else 2.2,
            color=c,
            label=g if g == "Texas" else g.split(" (")[0],
        )
    ax.axvline(0, color="#999", lw=0.8, ls=(0, (3, 2)))
    ax.axhline(0, color="#ccc", lw=0.8)
    ax.set_xlabel("Springs since the cleared strip appeared (D37 rule 1)", fontsize=8)
    ax.set_ylabel("0-50 m NDVI gap\n(Sentinel-2 scale)", fontsize=8)
    ax.set_title(
        "New pipeline strips, every pipeline with clean comparison land: the drop, then partial recovery",
        fontsize=8.5,
        loc="left",
    )
    ax.legend(fontsize=7, frameon=False)
    ax.tick_params(labelsize=7.5)
    fig.savefig(OUT / "figure_2_healing.png", facecolor="white", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=200)
    t = lc.iloc[::-1]
    y = np.arange(len(t))
    ax.hlines(y, t["lo95"], t["hi95"], color="#500000", lw=2)
    ax.scatter(t["pct_less"], y, color="#500000", s=22, zorder=3, edgecolor="white", lw=0.6)
    ax.axvline(0, color="#999", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{a} ({b:,})" for a, b in zip(t["landcover"], t["segments"])], fontsize=7.5)
    ax.set_xlabel("% less NDVI than the same land class nearby (Sentinel-2 2018-2026)", fontsize=8)
    ax.set_title(
        "Pipelines by the land they cross (segments with that class in both band and comparison land)",
        fontsize=8.5,
        loc="left",
    )
    ax.tick_params(axis="x", labelsize=7.5)
    fig.savefig(OUT / "figure_3_landcover.png", facecolor="white", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.2, 4), dpi=200)
    ax.scatter(wx["comparison_ndvi_departure"], wx["gap_departure"], s=14, color="#500000", alpha=0.7)
    b = np.polyfit(wx["comparison_ndvi_departure"], wx["gap_departure"], 1)
    xx = np.linspace(wx["comparison_ndvi_departure"].min(), wx["comparison_ndvi_departure"].max(), 10)
    ax.plot(xx, np.polyval(b, xx), color="#2b2b2b", lw=1)
    ax.axhline(0, color="#ccc", lw=0.8)
    ax.axvline(0, color="#ccc", lw=0.8)
    ax.set_xlabel("Spring greener than the ecoregion's usual (nearby land NDVI)", fontsize=8)
    ax.set_ylabel("Gap departure (more negative = strip further behind)", fontsize=8)
    ax.set_title("Each ecoregion's springs 2018-2026", fontsize=8.5, loc="left")
    ax.tick_params(labelsize=7.5)
    fig.savefig(OUT / "figure_6_weather.png", facecolor="white", bbox_inches="tight")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    warnings.simplefilter("ignore", RuntimeWarning)
    seg = network()
    sy = systems(seg)
    print("1 done", flush=True)
    heal = healing(seg)
    print("2 done", flush=True)
    lc = by_class(seg)
    print("3 done", flush=True)
    acc = standardized(seg, "location_accuracy", ["Within 50 ft", "51-300 ft", "301-500 ft", "501-1,000 ft", "Unknown"])
    acc.to_csv(OUT / "4_mapping.csv", index=False)
    print("4 done", flush=True)
    ab = standardized(seg, "status", ["In service", "Abandoned"])
    ab.to_csv(OUT / "5_abandoned.csv", index=False)
    print("5 done", flush=True)
    wx, wfit = weather()
    print("6 done", flush=True)
    cr = crops(seg)
    print("7 done", flush=True)
    figures(heal, lc, wx)
    summary(sy, heal, lc, acc, ab, wfit, cr)


def summary(sy, heal, lc, acc, ab, wfit, cr):
    L = [
        f"# Exploring every pipeline ({pd.Timestamp.today():%Y-%m-%d})",
        "",
        "Every 1 km segment with clean comparison land. Exploration, not pre-registered tests: leads to check, not findings.",
        "",
        "## 1. Do the satellite-dated strips match named pipelines?",
        "",
        "| System | Operators | Segments | Share with a dated strip | Most common spring (share of dated km) | All dated springs |",
        "|---|---|---|---|---|---|",
    ]
    for r in sy.to_dict("records"):
        if not r.get("segments"):
            L.append(f"| {r['system']} | - | 0 | - | - | - |")
            continue
        L.append(
            f"| {r['system']} | {r['operators']} | {r['segments']} | {r['share_dated']:.0%} | "
            f"{r['most_common_spring']} ({r['share_at_that_spring']:.0%}) | {r['springs']} |"
        )
    t = heal[heal["group"] == "Texas"].set_index("years_since")["median_gap"]
    L += [
        "",
        "## 2. Healing: gap by springs since the strip appeared (Texas)",
        "",
        " | ".join(f"{k:+d}: {v:+.4f}" for k, v in t.items()),
        "",
        "By group: 2_healing.csv and figure_2_healing.png. Rule 1 picks the spring with the largest lasting drop, so the "
        "springs right around it are selected to differ; read the shape after +1.",
        "",
        "## 3. By land cover (each class against the same class nearby)",
        "",
        "| Land cover | Segments | Gap | Nearby NDVI | % less [95%] |",
        "|---|---|---|---|---|",
    ]
    L += [
        f"| {r.landcover} | {r.segments:,} | {r.gap:+.4f} | {r.comparison_ndvi:.3f} | {r.pct_less:.1f} [{r.lo95:.1f}, {r.hi95:.1f}] |"
        for r in lc.itertuples()
    ]
    for title, t in (("## 4. Mapping accuracy", acc), ("## 5. In service and abandoned", ab)):
        col = t.columns[0]
        L += [
            "",
            title,
            "",
            f"| {col} | km | % less, raw [95%] | % less at the statewide mix of ecoregion x pipe size [95%] |",
            "|---|---|---|---|",
        ]
        L += [
            f"| {r[col]} | {r['km']:,.0f} | {r['pct_less_raw']:.2f} [{r['raw_lo95']:.2f}, {r['raw_hi95']:.2f}] | "
            f"{r['pct_less_standardized']:.2f} [{r['std_lo95']:.2f}, {r['std_hi95']:.2f}] |"
            for r in t.to_dict("records")
        ]
    L += [
        "",
        "## 6. Weather: is the gap bigger in green springs?",
        "",
        f"Across the 99 ecoregion-springs (Sentinel-2 2018-2026, as departures from each ecoregion's mean): slope "
        f"{wfit['slope']:+.4f} gap per 1.0 NDVI of greener nearby land, r {wfit['r']:+.2f}, permutation p {wfit['p']:.4f}.",
        "",
        "## 7. Crops",
        "",
        f"Segments whose 0-50 m band is mostly crops or hay (NLCD 81-82, 2026 band): all {cr['all_mostly_crops']:.0%}; "
        f"with a dated strip {cr['dated_mostly_crops']:.0%}; High Plains strips dated 2024 {cr['hp2024_mostly_crops']:.0%}; "
        f"the 500 most negative gaps {cr['extreme_mostly_crops']:.0%} (ecoregions: {cr['extreme_ecoregions']}).",
        "",
        "Files: 1_systems.csv, 2_healing.csv, 3_landcover.csv, 4_mapping.csv, 5_abandoned.csv, 6_weather.csv, 7_crops.csv, figures.",
    ]
    (OUT / "SUMMARY.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
