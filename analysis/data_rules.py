"""Plan D37: data rules. Measure only where a pipeline is and a spill can show.

Oct 11: places with no pipeline add noise; basic GIS and data rules remove it. Shared by the corridor,
trend and spill scripts:
  1. No pipeline, no measurement. The Railroad Commission's map has no construction dates, so strip_appeared() reads,
     from each segment's Landsat record (0-50 m NDVI gap, same land cover, 2008-2026), the spring its cleared strip
     appeared: a drop of 0.03 or more that stayed (median of the springs after minus the median before, at least 3
     springs on each side, at least 3 spreads), from no visible strip (median before above -0.01).
     before_strip_removed() leaves out a segment's springs before that. Segments that never show a strip stay in.
     Crop filter (Oct 12, after the open exploration found two-thirds of the High Plains strips dated 2024 in
     cropland): where the 0-50 m band is mostly crops or hay (rule 5's threshold, NLCD 81-82, NLCD 2021 as in the
     exports), plowing, harvest and rotation drop NDVI as much as a new strip, so no strip is dated there and the
     segment stays in every spring (no_dates_in_cropland, band_cropland).
  2. The right line. zones/spill_rematch.py finds each spill's pipe (PHMSA's pipe name first, then the nearest line
     within 100 m carrying the same product) and records it beside the published match, codes kept as published;
     line_audit() reads that record. spill_rules() flags spills whose current line carries a
     different product; they stay out of the detectors until the re-matched lines' spots are measured.
  3. A spill that can show. spill_rules() flags spills where, by PHMSA's report, nothing reached soil or water and
     nothing burned, and spills at pump or meter stations and tank farms rather than on the pipe.
  4. Spreads by ecoregion. spread_by_ecoregion() gives each real or fake spill its ecoregion's spread (the statewide
     one when the ecoregion has fewer than 20 sites).
  5. Land where a spill can show. Oct 11: early suspected sites were mostly water or bare farm land. landcover_rule() leaves
     out a site (spill, candidate or regional spot) whose 50 m circle is half or more cultivated crops or pasture/hay
     (NLCD classes 82, 81), 10% or more open water (11; a 30 m pixel is 11.5% of the circle, so in practice most of
     one water pixel), or more than 10% impervious: there, plowing, harvest, mowing, rising water or pavement change
     plant cover as much as a spill. Land cover as it was before the spill (the last NLCD survey from an earlier year),
     on NLCD's own grid (zones/site_landcover.py). A site with no land cover is left out.
Run on its own, it writes outputs/results/data_rules/: strip_appeared.csv, spill_rules.csv, spill_line_audit.csv and
SUMMARY.md (what each rule removes, and what rule 1 does to the corridor gap).
Usage: python data_rules.py [--boot 500]
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.codes import product_of  # noqa: E402
from common.config import CORRIDOR, P, R, S, SAMPLE  # noqa: E402
from common.gaps import read_ring  # noqa: E402
from common.land_cover import read_export  # noqa: E402
from common.stats import bootstrap, strata_groups, wmedian  # noqa: E402

OUT = R / "data_rules"
STRIPS = OUT / "strip_appeared.csv"
BAND_CROPS = OUT / "band_cropland.csv"  # rule 1's crop filter: crop share of each 0-50 m band
LANDSAT = R / "corridor_sample_v1_landsat_19springs" / "segment_spring.csv"
PHMSA = P / "data" / "phmsa" / "accident_hazardous_liquid_jan2010_present.txt"
COLS = ["segment_id", "year", "ring", "index", "diff_same_lc"]
DROP, SPREADS, NO_STRIP, SIDE = -0.03, -3, -0.01, 3  # rule 1
MIN_SITES = 20  # rule 4
LANDCOVER = S / "site_landcover_nlcd.csv"  # rule 5
CROP_MAX, WATER_MAX, IMPERVIOUS_MAX = 0.5, 0.10, 10.0  # rule 5: left out at >= 50% crops/hay, >= 10% water, > 10% paved


# ---- rule 1: no pipeline, no measurement ---------------------------------------------------------------------------
def strip_appeared(d: pd.DataFrame) -> pd.DataFrame:
    """Per segment: its largest lasting drop in the 0-50 m gap, and the spring its strip appeared if that drop counts."""
    out = []
    for seg, g in d.dropna(subset=["diff_same_lc"]).groupby("segment_id"):
        g = g.sort_values("year")
        y, v = g["year"].to_numpy(), g["diff_same_lc"].to_numpy(float)
        best = None
        for k in np.unique(y):
            before, after = v[y < k], v[y >= k]
            if len(before) < SIDE or len(after) < SIDE:
                continue
            drop = np.median(after) - np.median(before)
            if best is None or drop < best[1]:
                best = (int(k), drop, np.median(before))
        if best is None:
            out.append({"segment_id": seg, "springs": len(v)})
            continue
        k, drop, pre = best
        resid = np.concatenate([v[y < k] - np.median(v[y < k]), v[y >= k] - np.median(v[y >= k])])
        spread = 1.4826 * np.median(np.abs(resid))
        score = drop / spread if spread > 0 else np.nan
        hit = drop <= DROP and score <= SPREADS and pre > NO_STRIP
        out.append(
            {
                "segment_id": seg,
                "springs": len(v),
                "largest_drop_spring": k,
                "drop": drop,
                "before": pre,
                "score": score,
                "appeared": k if hit else np.nan,
            }
        )
    return pd.DataFrame(out)


def band_cropland() -> pd.DataFrame:
    """Each segment's share of its 0-50 m band in crops or hay (NLCD 81-82), from the pixel counts in the wall-to-wall
    Sentinel-2 exports (every segment with clean comparison land, so every sample segment too). Cached."""
    if not BAND_CROPS.exists():
        from common.config import STATS
        from common.rings import segment_of

        parts = []
        for f in sorted(STATS.glob("wall_*_wall_2026.csv")):
            if "_landsat_wall_" in f.name or f.name.startswith("wall_v3_"):  # the v2 census only (v3 IDs differ)
                continue
            d = read_export(f, ["zone_id", "landcover", "NDVI_count"], match="landcover")  # crops now
            d = d[d["zone_id"].str.endswith("_r0-50")].assign(segment_id=lambda x: segment_of(x["zone_id"]))
            tot = d.groupby("segment_id")["NDVI_count"].sum()
            crop = (
                d[d["landcover"].isin([81, 82])].groupby("segment_id")["NDVI_count"].sum().reindex(tot.index).fillna(0)
            )
            parts.append(pd.DataFrame({"segment_id": tot.index, "crop_share": (crop / tot).to_numpy()}))
        OUT.mkdir(parents=True, exist_ok=True)
        pd.concat(parts, ignore_index=True).to_csv(BAND_CROPS, index=False)
    return pd.read_csv(BAND_CROPS)


def no_dates_in_cropland(strips: pd.DataFrame) -> pd.DataFrame:
    """Rule 1's crop filter: no strip is dated where the band is mostly crops or hay; the date the drop alone would
    give is kept as appeared_before_crop_filter."""
    share = strips["segment_id"].map(band_cropland().set_index("segment_id")["crop_share"])
    crops = share >= CROP_MAX
    return strips.assign(
        band_crop_share=share,
        mostly_crops=crops,
        appeared_before_crop_filter=strips["appeared"],
        appeared=strips["appeared"].where(~crops),
    )


def load_strips() -> pd.DataFrame:
    if not STRIPS.exists():
        OUT.mkdir(parents=True, exist_ok=True)
        no_dates_in_cropland(strip_appeared(read_ring(LANDSAT, "0-50 m", ["NDVI"], COLS))).to_csv(STRIPS, index=False)
    return pd.read_csv(STRIPS, usecols=["segment_id", "appeared"])


def before_strip_removed(d: pd.DataFrame, strips: pd.DataFrame | None = None) -> pd.DataFrame:
    """The rows of a segment-spring table from springs when the segment's pipeline is known or assumed to exist."""
    strips = load_strips() if strips is None else strips
    a = d["segment_id"].map(strips.set_index("segment_id")["appeared"])
    return d[a.isna() | (d["year"].astype(int) >= a)]


# ---- rules 2 and 3: spills -----------------------------------------------------------------------------------------
def report_key(s: pd.Series) -> pd.Series:
    """PHMSA report numbers as text keys ("20150133"), also from numbers read as floats ("20150133.0")."""
    return s.astype("string").str.strip().str.replace(r"\.0$", "", regex=True)


def phmsa() -> pd.DataFrame:
    """PHMSA's accident table, one row per report, the report number read as text (a key, never a number)."""
    d = pd.read_csv(
        PHMSA,
        sep="\t",
        encoding="latin1",
        low_memory=False,
        dtype={"REPORT_NUMBER": str},
        usecols=["REPORT_NUMBER", "SOIL_CONTAMINATION", "WATER_CONTAM_IND", "IGNITE_IND", "SYSTEM_PART_INVOLVED"],
    )
    d = d.assign(report_number=report_key(d["REPORT_NUMBER"])).drop(columns="REPORT_NUMBER")
    if d["report_number"].isna().any() or d["report_number"].duplicated().any():
        raise ValueError(f"{PHMSA.name}: report numbers missing or repeated; the spill join needs one row per report")
    return d


def spill_rules(matched: pd.DataFrame) -> pd.DataFrame:
    """Per spill: same product as its matched line; could show (reached soil or water, or burned); on the pipe;
    keep = all three. (Rule 3 first read soil alone; amended Oct 11 after reading the four spills it left out: one
    burned at King Ranch, two reached a marsh or a creek.) Every spill must find its PHMSA report: a spill without
    one would otherwise pass rule 3 by default, so the join is checked (one report per spill) and a miss stops here."""
    m = matched.assign(report_number=report_key(matched["report_number"])).merge(
        phmsa().assign(report_number=lambda d: report_key(d["report_number"])),
        on="report_number",
        how="left",
        validate="many_to_one",
        indicator=True,
    )
    missing = m.loc[m["_merge"] != "both", "spill_id"]
    if len(missing):
        raise ValueError(
            f"{len(missing)} spill(s) have no PHMSA report in {PHMSA.name}: {', '.join(map(str, missing[:10]))}"
        )
    m = m.drop(columns="_merge")
    yes = lambda c: m[c].fillna("").str.upper() == "YES"  # noqa: E731
    m["same_product"] = m["commodity"].map(product_of) == m["commodity_group"]
    m["can_show"] = (
        (m["SOIL_CONTAMINATION"].fillna("").str.upper() != "NO") | yes("WATER_CONTAM_IND") | yes("IGNITE_IND")
    )
    m["on_pipe"] = m["SYSTEM_PART_INVOLVED"].fillna("").str.upper().str.startswith("ONSHORE PIPELINE")
    m["keep"] = m["same_product"] & m["can_show"] & m["on_pipe"]
    why = {
        "same_product": "line carries a different product",
        "can_show": "nothing reached soil or water, no fire",
        "on_pipe": "at a station or tank farm",
    }
    m["left_out_because"] = m.apply(lambda r: "; ".join(t for c, t in why.items() if not r[c]), axis=1)
    return m[
        ["spill_id", "commodity", "commodity_group", "same_product", "can_show", "on_pipe", "keep", "left_out_because"]
    ]


def kept_spills(gpkg: Path) -> set:
    import pyogrio

    return set(
        spill_rules(pyogrio.read_dataframe(gpkg, layer="spills_matched", read_geometry=False)).query("keep")["spill_id"]
    )


def line_audit(gpkg: Path) -> pd.DataFrame:
    """Rule 2's record for each spill (zones/spill_rematch.py): the first match as published, the corrected line, how it
    was found and any product-code conflict."""
    return pd.read_csv(gpkg.with_name(gpkg.stem + "_line_audit.csv"))


# ---- rule 4: spreads by ecoregion ----------------------------------------------------------------------------------
def spread_by_ecoregion(t: pd.DataFrame, ecoregion: pd.Series, spread_of) -> pd.Series:
    """Each row's spread: spread_of(rows) over the rows of its ecoregion, or over all rows when its ecoregion has
    fewer than MIN_SITES rows. ecoregion is aligned with t."""
    statewide = spread_of(t)
    out = pd.Series(statewide, index=t.index, dtype=float)
    for eco, idx in t.groupby(ecoregion.values).groups.items():
        if len(idx) >= MIN_SITES:
            out.loc[idx] = spread_of(t.loc[idx])
    return out


# ---- rule 5: land where a spill can show ---------------------------------------------------------------------------
def landcover_rule(source: str) -> pd.DataFrame:
    """Rule 5 for every site of one spill GeoPackage (source = its stem, e.g. "spills_2010_v2"): land-cover shares in
    the 50 m circle, land_ok, and land_left_out_because. Site IDs of spills_2010.gpkg are the same places in
    spills_2010_v2 (likewise statewide), so the v1 GeoPackages use their v2 rows."""
    lc = pd.read_csv(LANDCOVER)
    lc = lc[lc["source"] == (source if source.endswith("_v2") else source + "_v2")].copy()
    crop = lc["crop_or_hay_share"] >= CROP_MAX
    water = lc["water_share"] >= WATER_MAX
    paved = lc["impervious_pct"] > IMPERVIOUS_MAX
    unknown = lc[["crop_or_hay_share", "water_share", "impervious_pct"]].isna().any(axis=1)
    lc["land_ok"] = ~(crop | water | paved | unknown)
    lc["land_left_out_because"] = [
        "; ".join(
            t
            for f, t in ((c, "mostly crops or hay"), (w, "open water"), (p, "paved or built"), (u, "no land cover"))
            if f
        )
        for c, w, p, u in zip(crop, water, paved, unknown)
    ]
    return lc[
        ["site_id", "site", "crop_or_hay_share", "water_share", "impervious_pct", "land_ok", "land_left_out_because"]
    ]


def land_ok_sites(source: str) -> set:
    """Site IDs of one spill GeoPackage that pass rule 5."""
    r = landcover_rule(source)
    return set(r.loc[r["land_ok"], "site_id"])


# ---- run on its own: what each rule removes ------------------------------------------------------------------------
def main(a):
    rng = np.random.default_rng(392)
    OUT.mkdir(parents=True, exist_ok=True)
    ls = read_ring(LANDSAT, "0-50 m", ["NDVI"], COLS)
    strips = no_dates_in_cropland(strip_appeared(ls))
    strips.to_csv(STRIPS, index=False)
    cropped = strips[strips["appeared_before_crop_filter"].notna() & strips["mostly_crops"]]
    w = pd.read_csv(SAMPLE / "sample_segments.csv", usecols=["segment_id", "weight", "stratum", "ecoregion"])
    st = strips.merge(w, on="segment_id")
    hit = st[st["appeared"].notna()]
    share = hit["weight"].sum() / st["weight"].sum()
    s2 = read_ring(CORRIDOR / "segment_spring.csv", "0-50 m", ["NDVI"], COLS)
    kept_ls, kept_s2 = before_strip_removed(ls, strips), before_strip_removed(s2, strips)

    def gap(d):
        seg = (
            d.groupby("segment_id")["diff_same_lc"]
            .median()
            .rename("v")
            .reset_index()
            .merge(w, on="segment_id")
            .dropna()
        )
        v, ww = seg["v"].to_numpy(float), seg["weight"].to_numpy(float)
        draws = bootstrap(lambda k: wmedian(v[k], ww[k]), strata_groups(seg["stratum"]), a.boot, rng)
        return wmedian(v, ww), *np.percentile(draws, [2.5, 97.5]), len(seg)

    g0, g1 = gap(s2), gap(kept_s2)
    pd.DataFrame(
        [dict(zip(["gap", "lo95", "hi95", "segments"], g)) | {"rule1": r} for g, r in ((g0, False), (g1, True))]
    ).to_csv(OUT / "corridor_gap.csv", index=False)  # the Sentinel-2 corridor gap before and after rule 1 (handout)
    L = [
        f"# Data rules (plan D37; {pd.Timestamp.today():%Y-%m-%d})",
        "",
        "## 1. No pipeline, no measurement",
        "",
        f"Segments whose cleared strip appeared during the record: {len(hit):,} of {len(st):,} "
        f"({share:.1%} of the network, weighted). Their springs before it are left out: {len(ls) - len(kept_ls):,} of "
        f"{len(ls):,} Landsat segment-springs (2008-2026) and {len(s2) - len(kept_s2):,} of {len(s2):,} Sentinel-2 "
        "segment-springs (2018-2026).",
        "",
        "| Spring the strip appeared | " + " | ".join(str(int(y)) for y in sorted(hit["appeared"].unique())) + " |",
        "|---|" + "---|" * hit["appeared"].nunique(),
        "| Segments | " + " | ".join(str(n) for n in hit.groupby("appeared").size()) + " |",
        "",
        "By ecoregion (share of its network): "
        + "; ".join(
            f"{e} {v:.1%}"
            for e, v in (hit.groupby("ecoregion")["weight"].sum() / st.groupby("ecoregion")["weight"].sum())
            .fillna(0)
            .sort_values(ascending=False)
            .items()
        )
        + ".",
        "",
        "The first and last springs a strip can appear in (2011, 2024) collect noise: with only 3 springs on one side, "
        "a dry or wet spring can pass for a strip. The team's NAIP check will say how many are real.",
        "",
        f"Crop filter (Oct 12): {len(cropped):,} more segments had a drop that would have dated a strip, but their band "
        f"is {CROP_MAX:.0%} or more crops or hay, so no strip is dated and they stay in every spring "
        f"({', '.join(f'{int(y)}: {n}' for y, n in cropped['appeared_before_crop_filter'].value_counts().sort_index().items())}). "
        f"Sample segments with a mostly-crop band: {int(strips['mostly_crops'].sum()):,} of {len(strips):,}.",
        "",
        "Sentinel-2 corridor gap (0-50 m, NDVI, same land cover, 2018-2026, each segment's median spring):",
        "",
        "| | Gap [95%] | Segments |",
        "|---|---|---|",
        f"| Before the rule | {g0[0]:+.4f} [{g0[1]:+.4f}, {g0[2]:+.4f}] | {g0[3]:,} |",
        f"| After (springs before a strip appeared left out) | {g1[0]:+.4f} [{g1[1]:+.4f}, {g1[2]:+.4f}] | {g1[3]:,} |",
        "",
        "## 2 and 3. Spills on the right line, and spills that can show",
        "",
    ]
    rules, rem = [], []
    for name, f in [
        ("Landsat (2010 on)", S / "spills_2010.gpkg"),
        ("Sentinel-2 (mid-2018 on)", S / "spills_statewide.gpkg"),
    ]:
        import pyogrio

        r = spill_rules(pyogrio.read_dataframe(f, layer="spills_matched", read_geometry=False)).assign(record=name)
        rm = line_audit(f).assign(record=name)
        rules.append(r)
        rem.append(rm)
        out = r[~r["keep"]]
        L += [
            f"**{name}:** {len(r)} spills; {int(r['keep'].sum())} kept. Left out: "
            f"{int((~r['same_product']).sum())} on a line carrying a different product, "
            f"{int((~r['can_show']).sum())} where nothing reached soil or water and nothing burned, "
            f"{int((~r['on_pipe']).sum())} at a station or tank farm "
            f"({len(out)} spills in all, some for more than one reason). Line audit (rule 2, PHMSA's pipe name "
            "first, then the nearest line of its product): "
            + "; ".join(f"{k} {n}" for k, n in rm["corrected_by"].value_counts().items())
            + f"; the corrected line's Railroad Commission product code conflicts with PHMSA for "
            f"{int(rm['product_code_conflict'].sum())} (codes kept as published).",
            "",
        ]
    pd.concat(rules).to_csv(OUT / "spill_rules.csv", index=False)
    pd.concat(rem).to_csv(OUT / "spill_line_audit.csv", index=False)
    # spills the state map misses: no mapped line of their PHMSA name or product nearby (Landsat list, 2010 on)
    import pyogrio

    aud = line_audit(S / "spills_2010.gpkg")
    pts = (
        pd.concat(
            [
                pyogrio.read_dataframe(S / "spills_2010_v2.gpkg", layer=k)[["spill_id", "geometry"]]
                for k in ("spills_matched", "spills_unmatched")
            ]
        )
        .drop_duplicates("spill_id")
        .to_crs(4326)
    )
    pts = pd.DataFrame(
        {"spill_id": pts["spill_id"], "latitude": pts.geometry.y.round(5), "longitude": pts.geometry.x.round(5)}
    )
    miss = aud[aud["corrected_by"] == "none found"].merge(pts, on="spill_id", how="left")
    miss[
        [
            "spill_id",
            "report_number",
            "latitude",
            "longitude",
            "phmsa_product",
            "phmsa_pipe_name",
            "phmsa_diameter_in",
            "phmsa_installation_year",
            "match_issue",
            "lines_within_100m",
            "products_within_100m",
        ]
    ].to_csv(OUT / "spills_without_a_mapped_line.csv", index=False)
    conflict = aud[aud["product_code_conflict"].astype(bool)]
    L += [
        f"Spills the state map misses (Landsat list): {len(miss)} have no mapped line of their PHMSA pipe name within "
        f"500 m or of their product within 100 m ({int((miss['lines_within_100m'] == 0).sum())} of them no mapped line "
        f"of any kind within 100 m): spills_without_a_mapped_line.csv. Another {len(conflict)} sit on the pipe PHMSA "
        "names, whose Railroad Commission product code differs from PHMSA's (spill_line_audit.csv, "
        "product_code_conflict).",
        "",
    ]
    (OUT / "spill_rematch.csv").unlink(missing_ok=True)  # replaced by spill_line_audit.csv
    L += [
        "The spills re-matched to a new line need that line's same-line spots measured (November's Earth Engine "
        "quota); until then they stay out of the detectors.",
        "",
        "## 4. Spreads by ecoregion",
        "",
        f"Applied in spill_detector.py and spill_detector_combined.py: each ecoregion with {MIN_SITES} or more sites "
        "(real and fake spills) gets its own spread; smaller ones use the statewide spread.",
        "",
        "## 5. Land where a spill can show",
        "",
        f"A site is left out when its 50 m circle is {CROP_MAX:.0%} or more crops or pasture/hay, {WATER_MAX:.0%} or "
        f"more open water (a 30 m pixel is 11.5% of the circle, so in practice most of one water pixel), or more than "
        f"{IMPERVIOUS_MAX:.0f}% impervious. Land cover: the last NLCD survey from a year before the site's spill date "
        "(2001-2021), on NLCD's own grid.",
        "",
        "| Record | Kind of site | Sites | Left out | Mostly crops or hay | Open water | Paved or built |",
        "|---|---|---|---|---|---|---|",
    ]
    lands = []
    for src in ("spills_2010_v2", "spills_statewide_v2"):
        r = landcover_rule(src).assign(source=src)
        lands.append(r)
        for kind, g in r.groupby("site"):
            why = g["land_left_out_because"]
            L.append(
                f"| {src} | {kind} | {len(g):,} | {int((~g['land_ok']).sum()):,} ({(~g['land_ok']).mean():.0%}) | "
                f"{int(why.str.contains('crops').sum()):,} | {int(why.str.contains('water').sum()):,} | "
                f"{int(why.str.contains('paved').sum()):,} |"
            )
    pd.concat(lands).to_csv(OUT / "site_landcover_rule.csv", index=False)
    L += ["", "A site can be left out for more than one reason."]
    (OUT / "SUMMARY.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--boot", type=int, default=500)
    main(ap.parse_args())
