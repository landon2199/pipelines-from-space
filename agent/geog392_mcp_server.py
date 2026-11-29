"""GEOG 392 pipeline project: an MCP server over the statewide results (every pipeline with clean comparison land,
the sample of 3,499 segments, and the spills).

An AI agent (Claude Code, the Gemini CLI, Antigravity, or a local model through Ollama in our dashboard) calls these
tools. The tools do the GIS and the math, so the agent never reads raw data: it asks questions and gets small, checked
answers. `verify` recomputes the last answer a second, independent way, so every answer can be checked before anyone
trusts it. The tables come from analysis/agent_tables.py (the sample and the spills) and analysis/network_tables.py
(every pipeline), in outputs/agent/.

Tools
  list_tables       what the agent can query, with row counts and columns
  query_zones       read-only SQL over the tables (DuckDB, no file or network access)
  network_summary   every pipeline with clean comparison land, measured in full, per km of corridor ground (plan D50):
                    statewide, by ecoregion, lone pipes against shared corridors, commodity, service, diameter, status
                    or accuracy, four ways (NDVI or plant cover), with 95% intervals
  network_record    every pipeline, every spring 2008-2026, per km of ground and per km of pipe, with the trend and the
                    sample's check
  needles           per ecoregion, the smallest spill the detector can flag
  corridor_summary  the sample's weighted answer (image by image), statewide or by ecoregion, commodity, service, diameter, status or accuracy
  distance_profile  how far from the pipe the effect reaches: the weighted gap in every 50 m band to 500 m
  segment           everything about one segment: labels, place, fixed values, its gaps spring by spring
  hot_spots         Gi* hot spots on the segment midpoints: open source by default, ArcGIS Pro (ArcPy) as an option
  spill_timeline    one spill event against its matched comparison spots, spring by spring (before-after-control-impact)
  spill_summary     the change at spill events on natural land (plans D48 and D50), Sentinel-2 or Landsat: mean, median,
                    intervals, the one-sided t test and the randomization (fake-spill) test
  left_out          what the statewide build covers and leaves out, with the reasons
  verify            recompute the last answer independently and say whether it agrees

Run it with the project's Python:  python geog392_mcp_server.py
"""

import functools
import json
import os
import re
import sqlite3
import subprocess
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pyogrio
from mcp.server.mcpserver import MCPServer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.config import P as PROJECT, SPILL_AGENT  # noqa: E402

AGENT = PROJECT / "outputs" / "agent"
ZONES = PROJECT / "outputs" / "zones"
RUNS = Path(os.environ.get("GEOG392_RUNS", Path.home() / ".geog392" / "agent_runs"))
ARCPY_PYTHON = Path(
    os.environ.get("ARCPY_PYTHON", "C:/Program Files/ArcGIS/Pro/bin/Python/envs/arcgispro-py3/python.exe")
)
HERE = Path(__file__).resolve().parent
MAX_ROWS = 200
GROUPS = ["ecoregion", "commodity_group", "service", "diameter_class", "status", "location_accuracy"]

INSTRUCTIONS = """\
You are working with GEOG 392 Group 10's statewide results: "Pipelines from Space" (can satellites see differences along pipelines and at spills?). Every Texas Railroad
Commission pipeline was cut into 1 km segments; each segment has rings beside the pipe (0-50, 50-100, 100-250,
250-500 m) and a clean comparison ring 500-1,000 m away that has no pipeline within 500 m. A gap is a ring minus its
own comparison ring, like-for-like land cover; negative means less than normal land.
Two kinds of results:
- Every pipeline: all 296,191 segments with a clean comparison ring (about half of the 577,763 km of mapped pipe on
  land) are measured in full, every spring 2008-2026 (one median composite per spring; Landsat through 2017 put on the
  Sentinel-2 scale). Use network_summary, network_record and needles for "how much", "where" and "since when". The
  headline is per km of corridor ground: where several pipelines share one corridor, each segment counts 1 / the
  measured lines within 50 m, so shared ground counts about once (Texas: 1.76% less green than nearby land, 95% 1.61
  to 1.94). These are a census of those pipes; the intervals come from resampling whole pipeline systems (T-4 permits)
  or 25 km blocks of ground, whichever is wider.
- The sample: 3,499 of those segments measured image by image in Sentinel-2 (2018-2026), in ten 50 m bands, in more
  indices. Use corridor_summary, distance_profile, segment and hot_spots for those.
- Spills: 175 PHMSA reports since 2010 are 172 spill events (reports within 50 m and 30 days are one event); 82 fall in
  the Sentinel-2 years. Only events on natural land with a matched comparison spot on the same pipeline and a spring
  on both sides can be tested: 18 in Sentinel-2, 34 in Landsat. Use spill_summary and spill_timeline. A change at a
  reported spill site is an association, not a cause: cleanup and digging change the ground too.
The other half of the pipe (crowded oilfields with no clean land nearby, and pieces under 1 km) is only sampled, and is
not in these tables: say so when it matters (left_out). Say which kind of result each number comes from. These are
first results, not findings. Prefer the tools over guessing, report numbers with their 95% intervals, and call verify
after any answer you report. Project rules: every spring is always measured; anything left out is counted and stated."""

server = MCPServer(name="geog392-pipelines", instructions=INSTRUCTIONS)
LAST: dict = {}  # the last answer, so verify can recompute it


def tool(fn):
    """Register a tool whose input mistakes come back as plain text. The MCP library replaces an exception's message
    with 'Error executing tool', so a model that sent a wrong column or parameter could not read why and correct it."""

    @functools.wraps(fn)
    def run(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except (ValueError, duckdb.Error) as e:
            LAST.clear()  # nothing to verify: no answer was given
            hint = " Call list_tables for the tables and their columns." if isinstance(e, duckdb.Error) else ""
            return f"Could not run {fn.__name__}: {' '.join(str(e).split())[:700]}{hint} No answer was given: correct the call and try again."

    return server.tool()(run)


DESCRIPTIONS = {
    "segments": "the 3,499 sampled 1 km segments: Railroad Commission fields as published plus clean labels (commodity, "
    "commodity_group, service, diameter_in, diameter_class, status, location_accuracy, ecoregion, county_fips), "
    "weight and stratum, lon/lat of the midpoint, fixed values (elevation_m, slope_deg, hand_m, twi, water_share, "
    "soil_texture) and typical 0-50 m gaps over the measured springs (NDVI_gap_0_50, NDRE_gap_0_50, NDMI_gap_0_50, "
    "BSI_gap_0_50 ... like-for-like land cover; *_all_ground = all land cover pooled)",
    "segment_springs": "one row per segment, spring (year), ring and index: diff_same_lc (like-for-like land cover), "
    "diff_all (all ground), passes (clear satellite passes), doy_median",
    "statewide": "weighted medians with 95% stratified-bootstrap intervals: springs ('all springs' or a year), scope "
    "('statewide' or a grouping such as ecoregion), group, ring, index, measure, segments, weighted_median, lo95, hi95",
    "coverage": "Part 1's statewide coverage: every piece of pipe kept or left out, by ecoregion, commodity_group, "
    "diameter_class, status and location_accuracy, with the reason, pieces, lines and km",
    "spills": "the 82 PHMSA spill REPORTS of the Sentinel-2 years as first matched to a mapped line (the sample's working "
    "table; commodity here is the matched line's, not PHMSA's): spill_id, date, barrels, commodity, cause, "
    "ecoregion, line_uid, location_accuracy, distance_to_line_m, lon, lat. For counts and results use spill_events",
    "spill_events": "the 172 spill EVENTS since 2010 (175 PHMSA reports; reports within 50 m and 30 days are one event): "
    "spill_id, date, barrels (summed), barrels_50_or_more, reports, place_id, product (PHMSA's), cause, "
    "ecoregion, test_group (tested on natural land, natural land but not testable, or left out and why), "
    "s2_set (in the Sentinel-2 years: 82), each tested event's own s2_/ls_ NDVI and NDMI E1 and E2, lon, lat",
    "spill_sites": "every site: the spill itself ('spill'), comparison spots every 0.5 km along the same line out to 3 km "
    "('candidate'), and spots on similar lines in the same ecoregion ('regional'); offset_m, same_ecoregion, "
    "other_spill_within_1km, lon, lat",
    "spill_springs": "per site, spring (year), circle radius_m (50 or 100) and index (NDVI, NDMI, NDRE, BSI): value "
    "(median over the spring's clear passes), passes, pixels_median",
    "lst_springs": "per zone and spring: lst_c, the median Landsat 8/9 surface temperature (deg C) over clear passes; "
    "zone_id is <segment_id>_r<inner>-<outer> or <site_id>_r<inner>-<outer>",
    "drought": "per zone and spring: pdsi (Palmer Drought Severity Index), spei90d, spi90d (gridMET; negative = drier)",
    "band_profile": "the statewide distance profile from the ten-band design: weighted gap in every 50 m band from 0 to "
    "500 m, with 95% intervals (springs, ring, index, measure, segments, weighted_median, lo95, hi95)",
    "band_springs": "one row per segment, spring, 50 m band (ring) and index: diff_same_lc, diff_all, passes",
    "spill_effects": "per spill event on natural land with matched spots, index and sensor ('Sentinel-2' or 'Landsat'): "
    "E1 and E2 (the first and second spring after minus the springs before, spill minus its matched "
    "same-line spots), E_all, springs_before, springs_after, spots, spots_before (the spots' own level "
    "before), barrels, commodity_group, cause, ecoregion, reports, hand_m, slope_deg; in_test is False "
    "for an event counted once with another at the same place",
    "spill_baci": "per spill event, index, sensor and spring (year): d, the spill's 50 m circle minus the mean of its "
    "matched same-line spots in the same passes (median over the spring), passes, spots, status "
    "(before/during/after), years_from_spill",
    "spill_matches": "which comparison spots were matched to each spill event: spill_id, site_id, kind ('same line' or "
    "'regional'), sensor",
    "spill_summary": "the tests across spill events on natural land, per sensor, index, group ('all spills', '50 barrels "
    "or more (rule group)', the 90%-natural groups, Landsat's spills not in the Sentinel-2 set) and "
    "measure (E1, E2): n, mean, t_lo95, t_hi95, median, median_lo95, median_hi95, pct_of_spots_level and "
    "median_pct (% of the spots' greenness before), t_p (one-sided), exchange_p (randomization test "
    "against fake spills, plan D50), time_placebo_mean and time_placebo_p (date moved two years), "
    "smallest_detectable",
    "network_segments": "EVERY 1 km segment with clean comparison land (296,191; a census, no sampling weights: weight by "
    "ground_m = piece_m / n_census, plan D50's corridor ground; n_lines, n_census, twin, ground_weight, "
    "sharing 'lone pipe' or 'shared corridor'): labels, T4PERMIT (pipeline system), line_uid, ecoregion, lon/lat; strip_appeared (the spring "
    "its cleared strip appeared, D37 rule 1 with its crop filter: leave out earlier springs); gap_s2 and comparison_ndvi "
    "(NDVI, Sentinel-2 2018-2026 pooled after rule 1), cover_gap_points and nearby_cover_pct (the "
    "same as plant cover, % of ground); gap_2008 ... gap_2026 (each spring's 0-50 m NDVI gap on the "
    "Sentinel-2 scale, rule 1 not applied)",
    "network_record": "every pipeline, every spring 2008-2026: the median gap per km of corridor ground as the network "
    "stood (gap_ground_rule1, the headline's weighting) and per km of pipe for every segment, the "
    "network as it stood (rule 1) and only pipelines there the whole record; segments; the sample's "
    "estimate and 95% interval as measured, and whether the per-pipe value falls inside it",
    "network_ecoregions": "the headline table (plan D50), per km of corridor ground: kind 'statewide' (Texas), "
    "'ecoregion' or 'sharing' (Texas, lone pipes; Texas, shared corridors); segments, ground_km, "
    "nearby_ndvi, ndvi_gap and pct_of_nearby_ndvi with the headline 95% interval (interval_from: "
    "T-4 permits or 25 km blocks, the wider), and pct_per_km_of_pipe with its interval",
    "network_pairs": "every pair of ecoregions PER KM OF MAPPED PIPE (not the ground-weighted headline): difference in "
    "% of nearby NDVI, 95% interval, p and Holm-adjusted p, differ (adjusted p < 0.05), for each "
    "clustering (T-4 permit is the main one)",
    "network_needles": "per ecoregion: the smallest drop at a spill's 50 m circle the detector flags (score -2 at the "
    "ecoregion floor), in NDVI, plant-cover points and % of the nearby plant cover, Landsat and "
    "Sentinel-2 (s2_floor_from says when the statewide floor stands in); computed Oct 12, before "
    "plan D50: corridor_points and nearby_cover_pct are per km of mapped pipe",
    "measured_how": "km and pieces of mapped pipe on land per ecoregion by how it is measured: in full, sampled (crowded, "
    "no clean comparison land; pieces 100 m to 1 km) or not measured (pieces under 100 m)",
}

_TABLES: dict[str, pd.DataFrame] | None = None


def _read_tables() -> dict[str, pd.DataFrame]:
    found = {
        name: d / f"{name}.parquet"
        for d in (SPILL_AGENT, AGENT)
        for name in DESCRIPTIONS
        if (d / f"{name}.parquet").exists()
    }
    return {name: pd.read_parquet(f) for name, f in found.items()}


def tables() -> dict[str, pd.DataFrame]:
    global _TABLES
    if _TABLES is None:
        _TABLES = _read_tables()
    return _TABLES


def duck() -> duckdb.DuckDBPyConnection:
    """A fresh in-memory database holding the tables, locked so SQL cannot read files or the network."""
    con = duckdb.connect()
    for name, df in tables().items():
        con.register(name, df)
    con.execute("SET enable_external_access = false")
    con.execute("SET lock_configuration = true")
    return con


READ_ONLY = re.compile(r"^\s*(select|with)\b", re.I | re.S)
FORBIDDEN = re.compile(
    r"\b(insert|update|delete|create|drop|alter|attach|detach|copy|install|load|pragma|export|import|call|set|reset)\b",
    re.I,
)


def _clean_sql(sql: str) -> str:
    sql = re.sub(r"--[^\n]*", " ", sql)
    sql = re.sub(r"/\*.*?\*/", " ", sql, flags=re.S).strip().rstrip(";").strip()
    if ";" in sql:
        raise ValueError("Send one statement at a time.")
    if not READ_ONLY.match(sql) or FORBIDDEN.search(sql):
        raise ValueError("Only read-only SELECT or WITH queries are allowed.")
    return sql


def _as_text(df: pd.DataFrame, limit: int) -> str:
    shown = df.head(limit)
    note = f"{len(df):,} rows" + (f" (showing the first {limit})" if len(df) > limit else "")
    return note + "\n" + shown.to_csv(index=False, float_format="%.6g")


def _wmedian(v: np.ndarray, w: np.ndarray) -> float:
    o = np.argsort(v)
    c = np.cumsum(w[o])
    return float(v[o][np.searchsorted(c, c[-1] / 2)])


@tool
def list_tables() -> str:
    """List the tables the agent can query with query_zones: name, row count, what it holds, and columns."""
    return "\n".join(
        f"{name} ({len(df):,} rows): {DESCRIPTIONS[name]}\n  columns: {', '.join(df.columns)}"
        for name, df in tables().items()
    )


@tool
def query_zones(sql: str, max_rows: int = 50) -> str:
    """Run one read-only SQL query (DuckDB dialect) over the tables and return the result as CSV.

    Tables: network_segments (every pipeline), network_record, network_ecoregions, network_pairs, network_needles,
    measured_how, segments (the sample), segment_springs, statewide, coverage, spill_events (the 172 spill events),
    spill_effects, spill_baci, spill_matches, spill_summary, spills (82 reports, the sample's working table),
    spill_sites, spill_springs, lst_springs, drought.
    Example: SELECT test_group, COUNT(*) AS events FROM spill_events GROUP BY 1 ORDER BY 2 DESC
    For summary numbers use network_summary (every pipeline, weighted by corridor ground) or corridor_summary (the
    sample, with its sampling weights); a plain median here is unweighted.
    """
    sql = _clean_sql(sql)
    df = duck().execute(sql).df()
    LAST.clear()
    LAST.update(tool="query_zones", sql=sql, result=df)
    return _as_text(df, min(max_rows, MAX_ROWS))


@tool
def corridor_summary(
    index: str = "NDVI",
    ring: str = "0-50 m",
    by: str = "statewide",
    measure: str = "same land cover",
    springs: str = "all springs",
) -> str:
    """The SAMPLE's weighted answer (3,499 segments, image by image, 2018-2026) to "is the ground beside the pipe
    different from normal land?", with 95% intervals. For every pipeline measured in full, use network_summary; use this
    one for the indices and rings only the sample has.

    index: NDVI, NDRE, NDMI, BSI, SAVI, S2REP or MNDWI. ring: '0-50 m', '50-100 m', '100-250 m' or '250-500 m'.
    by: 'statewide' or one of ecoregion, commodity_group, service, diameter_class, status, location_accuracy.
    measure: 'same land cover' (like-for-like, the main measure) or 'all ground'. springs: 'all springs' or a year.
    """
    st = tables()["statewide"]
    rows = st[
        (st["index"] == index)
        & (st["ring"] == ring)
        & (st["measure"] == measure)
        & (st["springs"].astype(str) == str(springs))
        & (st["scope"] == by)
    ]
    if rows.empty:
        raise ValueError(f"no rows for index={index}, ring={ring}, by={by}, measure={measure}, springs={springs}")
    rows = rows.sort_values("weighted_median")[["group", "segments", "weighted_median", "lo95", "hi95"]]
    LAST.clear()
    LAST.update(
        tool="corridor_summary", index=index, ring=ring, by=by, measure=measure, springs=str(springs), result=rows
    )
    shown = rows.assign(
        differs_from_zero=np.where(
            rows["hi95"] < 0,
            "yes, below 0",
            np.where(rows["lo95"] > 0, "yes, above 0", np.where(rows["lo95"].isna(), "no interval", "no")),
        )
    )
    head = (
        f"{index}, {ring} ring minus its comparison ring ({measure}), {springs}, by {by}. Weighted median of each "
        f"segment's typical gap; 95% stratified-bootstrap interval where computed. Values are in {index} units "
        f"(one index value minus another), not percent.\n"
    )
    note = ""
    if len(rows) == 1:  # one group: read it out, with its unit, so the agent does not turn it into a percent
        r1, d1 = rows.iloc[0], shown.iloc[0]["differs_from_zero"]
        note = (
            f"\nReading it: in the sample, the {index} gap for {r1['group']} is {r1['weighted_median']:+.5f} {index} units"
            + ("" if pd.isna(r1["lo95"]) else f" (95% {r1['lo95']:+.5f} to {r1['hi95']:+.5f})")
            + f", not a percent. Different from zero: {d1}.\n"
        )
    big = rows.dropna(subset=["lo95"])
    big = big[big["segments"] >= 100]
    if len(big) >= 2:  # the plain-language comparison, so the agent does not have to judge intervals
        lo, hi = big.iloc[0], big.iloc[-1]
        overlap = not (lo["hi95"] < hi["lo95"] or hi["hi95"] < lo["lo95"])
        note = (
            f"\nReading it: among groups with at least 100 segments, the most negative is {lo['group']} "
            f"({lo['weighted_median']:+.4f}, 95% {lo['lo95']:+.4f} to {lo['hi95']:+.4f}) and the least negative is "
            f"{hi['group']} ({hi['weighted_median']:+.4f}, 95% {hi['lo95']:+.4f} to {hi['hi95']:+.4f}). Their intervals "
            f"{'overlap, so this sample cannot tell them apart' if overlap else 'do not overlap, so the two groups differ'}.\n"
        )
    std = PROJECT / "outputs" / "results" / "size_standardized" / "estimates.csv"
    if (
        by not in ("statewide", "diameter_class")
        and ring == "0-50 m"
        and measure == "same land cover"
        and str(springs) == "all springs"
        and std.exists()
    ):
        s = pd.read_csv(std)
        s = s[(s["index"] == index) & (s["scope"] == by)].dropna(subset=["size_standardized"])
        if len(s):  # plan D27: bigger pipes have wider clearings, so compare groups at one size mix
            note += (
                "\nAt the statewide mix of pipe sizes (plan D27). Bigger pipes have wider clearings and the band is "
                "the same width for every pipe, so compare groups with these values: "
                + "; ".join(
                    f"{r.group} {r.size_standardized:+.4f} (95% {r.std_lo95:+.4f} to {r.std_hi95:+.4f})"
                    for r in s.sort_values("size_standardized").itertuples()
                )
                + ".\n"
            )
    return head + shown.to_csv(index=False, float_format="%.5f") + note


@tool
def distance_profile(index: str = "NDVI", measure: str = "same land cover") -> str:
    """How far from the pipe does the corridor effect reach? The weighted gap in every 50 m band from 0 to 500 m.

    index: NDVI, NDRE or NDMI. measure: 'same land cover' (like-for-like) or 'all ground'. The "Reading it" line names
    how far the unbroken run of bands below zero reaches from the pipe, and any isolated band farther out, so the
    agent does not have to judge intervals.
    """
    if "band_profile" not in tables():
        raise ValueError("the ten-band profile is not built yet (analysis/agent_tables.py --bands ...)")
    b = tables()["band_profile"]
    rows = b[(b["index"] == index) & (b["measure"] == measure) & (b["springs"].astype(str) == "all springs")].copy()
    if rows.empty:
        raise ValueError(f"no profile for index={index}, measure={measure}")
    rows["inner_m"] = rows["ring"].str.split("-").str[0].astype(int)
    rows = rows.sort_values("inner_m")[["ring", "segments", "weighted_median", "lo95", "hi95"]]
    LAST.clear()
    LAST.update(tool="distance_profile", index=index, measure=measure, result=rows)
    is_below = (rows["hi95"] < 0).tolist()
    run = next((k for k, b in enumerate(is_below) if not b), len(is_below))  # bands below zero, counted from the pipe
    reach = (
        f"the gap is clearly below zero in every band from the pipe out to the {rows.iloc[run - 1]['ring']} band"
        if run
        else "the band beside the pipe is not clearly below zero"
    )
    fades = f"; the first band whose interval includes zero is {rows.iloc[run]['ring']}" if run < len(rows) else ""
    isolated = [r for r, b in zip(rows["ring"].iloc[run:], is_below[run:]) if b]
    if isolated:
        fades += (
            f"; farther out, {', '.join(isolated)} {'is' if len(isolated) == 1 else 'are'} below zero on its own, "
            "which may be chance among ten bands"
        )
    springs = sorted(tables()["band_springs"]["year"].unique()) if "band_springs" in tables() else []
    return (
        f"{index} gap by distance from the pipe ({measure}), ten 50 m bands, springs {springs}.\n"
        + rows.to_csv(index=False, float_format="%.5f")
        + f"\nReading it: {reach}{fades}.\n"
    )


@tool
def segment(segment_id: str) -> str:
    """Everything about one segment: labels, place, fixed values, and its gaps in every measured spring."""
    seg = tables()["segments"]
    s = seg[seg["segment_id"] == segment_id]
    if s.empty:
        raise ValueError(f"{segment_id} is not a sampled segment; try query_zones on segments")
    r = s.iloc[0]
    ss = tables()["segment_springs"]
    mine = ss[(ss["segment_id"] == segment_id) & (ss["index"].isin(["NDVI", "NDMI", "NDRE"]))]
    t = mine.pivot_table(index=["ring", "year"], columns="index", values="diff_same_lc").reset_index()
    t["inner"] = t["ring"].str.split("-").str[0].astype(int)
    t = t.sort_values(["inner", "year"]).drop(columns="inner")
    dr = tables()["drought"]
    d = dr[dr["zone_id"] == f"{segment_id}_r0-50"][["year", "pdsi", "spei90d"]].sort_values("year")
    LAST.clear()
    LAST.update(
        tool="segment",
        segment_id=segment_id,
        result=float(r["NDVI_gap_0_50"]) if pd.notna(r["NDVI_gap_0_50"]) else None,
    )
    lines = [
        f"Segment {segment_id}: {r['commodity']} ({r['service']}), {r['diameter_in']} in ({r['diameter_class']}), "
        f"{r['status']}; operator {r['OPER_NM']}; mapped {r['location_accuracy']}; {r['ecoregion']}; county FIPS "
        f"{r['county_fips']}; stations {r['start_station']} to {r['end_station']}; midpoint {r['lat']}, {r['lon']}.",
        f"Sampling weight {r['weight']:.1f} (stands for that many segments of its stratum, {r['stratum']}).",
        f"Fixed values (0-50 m ring): elevation {r['elevation_m']:.0f} m, slope {r['slope_deg']:.1f} deg, height above "
        f"drainage {r['hand_m']:.1f} m, wetness index {r['twi']:.1f}, water share {r['water_share']:.2f}, soil texture class "
        f"{r['soil_texture']:.0f}.",
        f"Typical 0-50 m gap over {r['springs_measured']:.0f} springs (like-for-like land cover): NDVI {r['NDVI_gap_0_50']:+.4f}, "
        f"NDRE {r['NDRE_gap_0_50']:+.4f}, NDMI {r['NDMI_gap_0_50']:+.4f}.",
        "Gaps by ring and spring:",
        t.to_csv(index=False, float_format="%.4f"),
        "Spring drought at the segment (negative = drier):",
        d.to_csv(index=False, float_format="%.2f"),
    ]
    return "\n".join(lines)


def _hot_spot_bins_open(field: str) -> tuple[dict[int, int], str]:
    """Gi* with NumPy/SciPy (analysis/gi_star.py), 8 nearest neighbors and the FDR correction. On the same input it
    reproduces ArcGIS Pro's Hot Spot Analysis exactly (checked Oct 9: identical z-scores and bins)."""
    import sys

    sys.path.insert(0, str(HERE.parent / "analysis"))
    from gi_star import gi_bins

    pts = pyogrio.read_dataframe(AGENT / "segment_points.gpkg", columns=["segment_id", field]).dropna(subset=[field])
    _, b = gi_bins(np.c_[pts.geometry.x, pts.geometry.y], pts[field].to_numpy(), k=8)
    pts["Gi_Bin"] = b
    RUNS.mkdir(parents=True, exist_ok=True)
    gpkg, layer = RUNS / "hotspots_open.gpkg", f"hotspots_{field.lower()}"
    pyogrio.write_dataframe(pts, gpkg, layer=layer)
    counts = pd.Series(b).value_counts()
    return {int(k): int(v) for k, v in counts.items()}, str(gpkg / layer)


def _hot_spot_bins(field: str) -> tuple[dict[int, int], str]:
    src = AGENT / "segment_points.gpkg"
    if not ARCPY_PYTHON.exists():
        raise RuntimeError(
            "ArcGIS Pro is not installed on this computer, so hot_spots is unavailable here. "
            "Run it on the desktop, or set ARCPY_PYTHON to ArcGIS Pro's python.exe."
        )
    RUNS.mkdir(parents=True, exist_ok=True)
    gdb = RUNS / "agent.gdb"
    run = subprocess.run(
        [str(ARCPY_PYTHON), str(HERE / "arcgis_hotspots.py"), str(src), "segment_points", field, str(gdb)],
        capture_output=True,
        text=True,
        timeout=1200,
    )
    lines = [l for l in run.stdout.strip().splitlines() if l.startswith("{")]
    if run.returncode != 0 or not lines:
        raise RuntimeError(f"ArcGIS Pro could not run the analysis: {(run.stderr or run.stdout)[-800:]}")
    out = json.loads(lines[-1])
    return {int(k): v for k, v in out["bins"].items()}, out["output"]


BIN_NAMES = {
    3: "hot spot, 99% confidence",
    2: "hot spot, 95%",
    1: "hot spot, 90%",
    0: "not significant",
    -1: "cold spot, 90%",
    -2: "cold spot, 95%",
    -3: "cold spot, 99% confidence",
}


@tool
def hot_spots(field: str = "NDVI_diff_0_50", engine: str = "open") -> str:
    """Getis-Ord Gi* hot spots on the sampled segments' midpoints.

    field: NDVI_diff_0_50 (the NDVI gap), NDRE_gap_0_50, NDMI_gap_0_50 or BSI_gap_0_50. With an NDVI gap, a COLD spot
    is a cluster of segments whose corridor is much less green than normal land.
    engine: 'open' (default; NumPy/SciPy, 8 nearest neighbors, false discovery rate correction, seconds; identical to
    ArcGIS Pro's Hot Spot Analysis with the same settings) or 'arcgis' (ArcGIS Pro's Optimized Hot Spot Analysis, which
    picks its own distance band; a minute or two, only where ArcGIS Pro is installed).
    """
    allowed = ("NDVI_diff_0_50", "NDRE_gap_0_50", "NDMI_gap_0_50", "BSI_gap_0_50")
    if field not in allowed:
        raise ValueError(f"field must be one of {allowed}")
    if engine not in ("open", "arcgis"):
        raise ValueError("engine must be 'open' or 'arcgis'")
    bins, output = _hot_spot_bins_open(field) if engine == "open" else _hot_spot_bins(field)
    LAST.clear()
    LAST.update(tool="hot_spots", field=field, result=bins, output=output)
    name = (
        "Gi* (open source, 8 nearest neighbors, FDR)" if engine == "open" else "ArcGIS Pro Optimized Hot Spot Analysis"
    )
    rows = [f"{BIN_NAMES[b]}: {bins.get(b, 0)} segments" for b in (3, 2, 1, 0, -1, -2, -3)]
    return f"{name} on {field} ({sum(bins.values())} segments)\n" + "\n".join(rows) + f"\nOutput: {output}"


SPILL_SENSORS = {"Sentinel-2": ("NDVI", "NDMI", "NDRE", "BSI"), "Landsat": ("NDVI", "NDMI", "SAVI", "MNDWI", "BSI")}
H2_GROUP = "50 barrels or more (rule group)"
GREENNESS = ("NDVI", "NDRE", "SAVI")


def _spill_args(index: str, sensor: str, tested_only: bool = False):
    if sensor not in SPILL_SENSORS:
        raise ValueError("sensor must be 'Sentinel-2' or 'Landsat'")
    allowed = SPILL_SENSORS[sensor]
    if tested_only:
        s = tables()["spill_summary"]
        allowed = tuple(i for i in allowed if ((s["sensor"] == sensor) & (s["index"] == i)).any())
    if index not in allowed:
        raise ValueError(f"index must be one of {', '.join(allowed)} for {sensor}")


def _event(spill_id: str, sensor: str) -> pd.Series:
    """The spill event with this id, or the event a report with this id belongs to."""
    ev = tables()["spill_events"]
    hit = ev[ev["spill_id"] == spill_id]
    if hit.empty:
        hit = ev[ev["reports"].astype(str).str.split("; ").apply(lambda r: spill_id in r)]
    if hit.empty:
        e = tables()["spill_effects"]
        raise ValueError(
            f"No spill {spill_id}. Events with a {sensor} comparison: "
            f"{', '.join(sorted(e.loc[e['sensor'] == sensor, 'spill_id'].unique()))}. All 172 events: "
            "query_zones on spill_events."
        )
    return hit.iloc[0]


@tool
def spill_timeline(spill_id: str, index: str = "NDVI", sensor: str = "Sentinel-2") -> str:
    """One spill event against its matched comparison spots on the same pipeline, spring by spring (before-after-
    control-impact, analysis/spills.py; plans D48 and D50: the spill site and its spots are natural land of the same
    land cover class and soil, with similar terrain). sensor: 'Sentinel-2' (events since 2018; index NDVI, NDMI, NDRE or
    BSI) or 'Landsat' (events since 2010; index NDVI, NDMI, SAVI, MNDWI or BSI). Each spring's value d is the spill's
    50 m circle minus the mean of its matched spots in the same satellite passes (median over the spring), labeled
    before, during or after the spill. E1 is the first spring after minus the mean of the springs before, E2 the second
    spring after; a negative NDVI E1 means the spill site lost more green than its comparison spots. An association at a
    reported spill, not a cause."""
    _spill_args(index, sensor)
    T = tables()
    i = _event(spill_id, sensor)
    sid = i["spill_id"]
    LAST.clear()
    m = T["spill_matches"]
    spots = m[(m["spill_id"] == sid) & (m["kind"] == "same line") & (m["sensor"] == sensor)]["site_id"].tolist()
    eff = T["spill_effects"]
    e = eff[(eff["spill_id"] == sid) & (eff["index"] == index) & (eff["sensor"] == sensor)]
    reports = f"; reports {i['reports']} counted as one event" if "; " in str(i["reports"]) else ""
    product = i["product"] if isinstance(i["product"], str) and i["product"] else "product not reported"
    head = f"Spill event {sid}: {i['date']}, {i['barrels']:,.0f} barrels, {product} ({i['cause']}), {i['ecoregion']}{reports}. "
    if e.empty:
        LAST.update(tool="spill_timeline", spill_id=sid, index=index, sensor=sensor, result=None)
        other = "Landsat" if sensor == "Sentinel-2" else "Sentinel-2"
        has_other = ((eff["spill_id"] == sid) & (eff["sensor"] == other)).any()
        why = (
            f"it has a matched comparison only in {other} (try sensor='{other}')"
            if has_other
            else f"where it stands in the tests: {i['test_group']}"
        )
        return head + f"No {sensor} before-and-after comparison for this event: {why}."
    e = e.iloc[0]
    b = T["spill_baci"]
    tl = b[(b["spill_id"] == sid) & (b["index"] == index) & (b["sensor"] == sensor)].sort_values("year")
    E1, E2 = (None if pd.isna(e[k]) else float(e[k]) for k in ("E1", "E2"))
    LAST.update(tool="spill_timeline", spill_id=sid, index=index, sensor=sensor, result=(E1, E2))

    def said(E, which):  # one plain sentence, so the change is not retold as a level or as site against spots
        return (
            f"{which} spring after the spill, the gap between the spill site and its matched spots (site minus spots) "
            f"was {abs(E):.4f} {index} {'lower' if E < 0 else 'higher'} than that same gap averaged over the springs "
            f"before ({'E1' if which == 'First' else 'E2'} = {E:+.4f} {index})"
        )

    parts = [
        said(E1, "First") if E1 is not None else "No measured first spring after the spill, so no E1",
        said(E2, "Second") if E2 is not None else "no E2 (no measured second spring after)",
    ]
    level = e["spots_before"]
    if E1 is not None and index in GREENNESS and pd.notna(level) and level > 0:
        parts.append(f"E1 is {100 * E1 / level:+.1f}% of its spots' own {index} before ({level:.3f})")
    once = (
        ""
        if bool(e["in_test"])
        else (
            " Another event at the same place shares its first spring after, so the tests "
            "across spills count the two once (the other event's values)."
        )
    )
    return (
        head
        + f"{len(spots)} matched same-line spot{'' if len(spots) == 1 else 's'} on natural land ({sensor}).\n"
        + "; ".join(parts)
        + "."
        + once
        + "\nOne event is an example, not a test (the tests across events are in spill_summary). An association "
        "at a reported spill, not a cause: cleanup and digging change the ground too.\n"
        + f"Spring by spring, the spill site's {index} minus the mean of its matched spots (a difference, not an "
        f"{index} value; E1 and E2 above are this difference after the spill minus its mean before):\n"
        + tl[["year", "status", "years_from_spill", "d", "passes"]]
        .rename(columns={"d": "site_minus_spots"})
        .to_csv(index=False, float_format="%.4f")
    )


@tool
def spill_summary(index: str = "NDVI", sensor: str = "Sentinel-2") -> str:
    """The change at spill EVENTS ON NATURAL LAND across spills (plans D48 and D50; results/h2_SUMMARY.md): E1 (first
    spring after minus the springs before, spill site minus its matched same-line spots) and E2 (second spring after),
    for all tested spills and for spills of 50 barrels or more (the H2 rule group): the mean with its 95% t interval,
    the median (the typical spill) with a bootstrap interval, both as % of the spots' own greenness before, a one-sided
    t test, the randomization test against fake spills (the spill's label given to one of its own spots at random), the
    check with each date moved two years earlier (which should show nothing) and the smallest mean the test could
    detect. Only events on natural land with a matched spot and a spring on both sides can be tested: 18 of the 82
    events of the Sentinel-2 years, 34 of the 172 events since 2010 in Landsat.
    sensor: 'Sentinel-2' (index NDVI, NDMI or NDRE; it decides H2) or 'Landsat' (NDVI, NDMI or SAVI; the replication)."""
    _spill_args(index, sensor, tested_only=True)
    s = tables()["spill_summary"]
    s = s[(s["index"] == index) & (s["sensor"] == sensor)]
    key = s[s["group"].isin(["all spills", H2_GROUP])]
    LAST.clear()
    LAST.update(
        tool="spill_summary",
        index=index,
        sensor=sensor,
        result={
            (r["group"], r["measure"]): (int(r["n"]), float(r["mean"]), float(r["median"])) for _, r in key.iterrows()
        },
    )
    row = {(r["group"], r["measure"]): r for _, r in key.iterrows()}
    a = row[("all spills", "E1")]
    ev = tables()["spill_events"]
    pool = (
        f"the {int((ev['s2_set'] == 'yes').sum())} events of the Sentinel-2 years"
        if sensor == "Sentinel-2"
        else f"the {len(ev)} events since 2010"
    )
    if a["t_hi95"] < 0 and a["exchange_p"] < 0.05:
        pct = (
            f" As a share of the spots' own {index} before: mean {a['pct_of_spots_level']:+.1f}%, median "
            f"{a['median_pct']:+.1f}%."
            if pd.notna(a["pct_of_spots_level"])
            else ""
        )
        reading = (
            f"Reading it: at the {int(a['n'])} spill events on natural land that could be tested in {sensor} (of "
            f"{pool}), {index} at the spill site fell more than at its matched spots on the same pipeline in the "
            f"first spring after: mean {a['mean']:+.4f} (95% {a['t_lo95']:+.4f} to {a['t_hi95']:+.4f}), median "
            f"{a['median']:+.4f}.{pct} Fake spills rarely look this strong (randomization p = {a['exchange_p']:.4f})."
        )
    else:
        reading = (
            f"Reading it: at the {int(a['n'])} spill events on natural land that could be tested in {sensor} (of "
            f"{pool}), the interval includes zero or fake spills look as strong (mean {a['mean']:+.4f}, 95% "
            f"{a['t_lo95']:+.4f} to {a['t_hi95']:+.4f}, randomization p = {a['exchange_p']:.4f}), so there is no "
            f"clear {index} change in the first spring after."
        )
    if index == "NDVI":
        e1, e2 = row[(H2_GROUP, "E1")], row[(H2_GROUP, "E2")]
        passes = all(r["t_p"] < 0.05 and r["exchange_p"] < 0.05 for r in (e1, e2))
        role = "Sentinel-2 decides H2" if sensor == "Sentinel-2" else "Landsat is the replication"
        reading += (
            f" H2 (spills of 50 barrels or more; the rule needs E1 and E2 both below zero, one-sided p < 0.05, "
            f"and beyond the fake spills): E1 {e1['mean']:+.4f} (n {int(e1['n'])}, p {e1['t_p']:.4f}, randomization "
            f"p {e1['exchange_p']:.4f}), E2 {e2['mean']:+.4f} (n {int(e2['n'])}, p {e2['t_p']:.4f}, randomization "
            f"p {e2['exchange_p']:.4f}): {'both pass' if passes else 'not both pass'} in {sensor}, so H2 is "
            f"{'supported for greenness' if passes else 'not supported'} here ({role})."
        )
    reading += (
        " An association at reported spill sites, not a cause: cleanup and digging change the ground too. First "
        "results, not findings."
    )
    names = {
        "t_lo95": "lo95",
        "t_hi95": "hi95",
        "pct_of_spots_level": "mean_pct_of_before",
        "median_pct": "median_pct_of_before",
        "t_p": "one_sided_t_p",
        "exchange_p": "randomization_p",
        "time_placebo_mean": "date_shift_mean",
        "time_placebo_p": "date_shift_p",
    }
    cols = [
        "group",
        "measure",
        "n",
        "mean",
        "lo95",
        "hi95",
        "median",
        "median_lo95",
        "median_hi95",
        "mean_pct_of_before",
        "median_pct_of_before",
        "one_sided_t_p",
        "randomization_p",
        "date_shift_mean",
        "date_shift_p",
        "smallest_detectable",
    ]
    shown = s.rename(columns=names)[cols].copy()
    for c in ("one_sided_t_p", "randomization_p", "date_shift_p"):  # a p below 0.0001 would print as 0.0000
        shown[c] = [("" if pd.isna(v) else "<0.0001" if v < 0.0001 else f"{v:.4f}") for v in shown[c]]
    return (
        f"{index} change at spill events on natural land, {sensor}, spill site minus its matched same-line spots "
        f"(E1 first spring after, E2 second; negative = the spill site lost more):\n"
        + shown.to_csv(index=False, float_format="%.4f")
        + "\n"
        + reading
    )


NETWORK_MEASURES = {
    "% of nearby NDVI": "pct_of_nearby_ndvi",
    "NDVI gap": "ndvi_gap",
    "plant-cover points": "plant_cover_points",
    "% of nearby plant cover": "pct_of_nearby_cover",
}
NETWORK_GROUPS = ("commodity_group", "service", "diameter_class", "status", "location_accuracy")
HEADLINE_GROUPS = ("statewide", "ecoregion", "sharing")  # in plan D50's headline table (network_ecoregions)
SHARING = {"Texas, lone pipes": "lone pipe", "Texas, shared corridors": "shared corridor"}
MAIN_CLUSTERS = "T-4 permit (pipeline system)"
NETWORK_DRAWS = 1000
NETWORK_ARRAYS = ("gap_s2", "comparison_ndvi", "cover_gap_points", "nearby_cover_pct")


def _network_value(gap, comp, cover, nearby, w, col: str) -> float:
    """One group's value of a measure from its segments (medians weighted by corridor ground, plan D50)."""
    if col == "ndvi_gap":
        return _wmedian(gap, w)
    if col == "pct_of_nearby_ndvi":
        return -_wmedian(gap, w) / _wmedian(comp, w) * 100
    if col == "plant_cover_points":
        return -_wmedian(cover, w)
    return -_wmedian(cover, w) / _wmedian(nearby, w) * 100


def _network_groups(by: str, col: str) -> pd.DataFrame:
    """Every pipeline by a label, per km of corridor ground, with 95% intervals from resampling whole pipeline systems
    (T-4 permits)."""
    seg = tables()["network_segments"].dropna(subset=["gap_s2", "comparison_ndvi"])
    need = {"ndvi_gap": (0,), "pct_of_nearby_ndvi": (0, 1), "plant_cover_points": (2,), "pct_of_nearby_cover": (2, 3)}[
        col
    ]
    arrays = {k: seg[NETWORK_ARRAYS[k]].to_numpy(float) for k in need}
    w = seg["ground_m"].to_numpy(float)
    codes, uniq = pd.factorize(seg["T4PERMIT"].fillna("(none)"))
    labels = np.full(len(seg), "Texas") if by == "statewide" else seg[by].astype(str).to_numpy()
    groups = {g: np.flatnonzero(labels == g) for g in sorted(set(labels))}
    orders = {g: {k: idx[np.argsort(a[idx], kind="stable")] for k, a in arrays.items()} for g, idx in groups.items()}

    def med(o, a, ww):
        c = np.cumsum(ww[o])
        return a[o][min(np.searchsorted(c, c[-1] / 2), len(o) - 1)]

    def value(g, ww):
        m = {k: med(orders[g][k], a, ww) for k, a in arrays.items()}
        if col == "ndvi_gap":
            return m[0]
        if col == "pct_of_nearby_ndvi":
            return -m[0] / m[1] * 100
        return -m[2] if col == "plant_cover_points" else -m[2] / m[3] * 100

    rng = np.random.default_rng(392)
    n = len(uniq)
    draws = {g: [] for g in groups}
    for _ in range(NETWORK_DRAWS):
        ww = w * np.bincount(rng.integers(0, n, n), minlength=n)[codes]
        for g in groups:
            draws[g].append(value(g, ww))
    rows = [
        {
            "group": g,
            "segments": len(idx),
            "ground_km": w[idx].sum() / 1000,
            "value": value(g, w),
            "lo95": np.percentile(draws[g], 2.5),
            "hi95": np.percentile(draws[g], 97.5),
        }
        for g, idx in groups.items()
    ]
    return pd.DataFrame(rows)


@tool
def network_summary(
    measure: str = "% of nearby NDVI",
    by: str = "statewide",
    index: str = "NDVI",
    springs: str = "all springs",
    ring: str = "0-50 m",
) -> str:
    """EVERY pipeline with clean comparison land (296,191 one-km segments measured in full, 292,989 with a Sentinel-2
    gap; 2018-2026 pooled, D37 rule 1): how much less green the land within 50 m of the pipe is than nearby land of the
    same type, PER KM OF CORRIDOR GROUND (plan D50, the project's headline: where pipelines share a corridor each
    segment counts 1 / the measured lines within 50 m, so shared ground counts about once), with 95% intervals.

    measure: '% of nearby NDVI' (the headline; Texas 1.76%), 'NDVI gap' (raw), 'plant-cover points' (points of ground
    covered by plants; fractional vegetation cover from the project's own bare-soil and forest values) or
    '% of nearby plant cover' (how much of what grows there is missing; least certain where little grows).
    by: 'statewide', 'ecoregion', 'sharing' (lone pipes against shared corridors), or one of commodity_group, service,
    diameter_class, status, location_accuracy. For the two NDVI measures by statewide, ecoregion or sharing the
    interval is the headline's (the wider of resampling whole pipeline systems, T-4 permits, and 25 km blocks of
    ground); every other combination resamples pipeline systems 1,000 times on the spot (a few seconds). Positive
    values mean less than nearby land, except 'NDVI gap', which is negative when the strip is less green.
    Only NDVI and plant cover, all springs together: for NDMI, NDRE, SAVI or another index, or a ring other than the
    0-50 m strip, use corridor_summary (the sample); for one spring or the change over the years use network_record.
    index, springs and ring are fixed (NDVI, all springs, 0-50 m): any other value is refused with the tool to use.
    """
    # a model that asks for another index, spring or ring must not get the NDVI number back under that label
    if str(index).strip().upper() != "NDVI":
        raise ValueError(
            f"network_summary has no {index}: every pipeline is measured in NDVI and plant cover only. For "
            f"{index} use corridor_summary(index='{index}') (the sample)."
        )
    if str(springs).strip().lower() not in ("all springs", "all", "", "2018-2026"):
        raise ValueError(
            f"network_summary pools the springs 2018-2026 and has no single spring. For spring {springs} use "
            f"network_record (every pipeline, each spring 2008-2026) or corridor_summary(springs='{springs}') "
            f"(the sample, 2018-2026)."
        )
    if str(ring).strip().lower().replace(" ", "") not in ("0-50m", "0-50"):
        raise ValueError(
            f"network_summary covers only the 0-50 m strip. For the {ring} ring use corridor_summary"
            f"(ring='{ring}') or distance_profile (the sample)."
        )
    if measure not in NETWORK_MEASURES:
        raise ValueError(
            f"measure must be one of {list(NETWORK_MEASURES)} (NDVI and plant cover only; for another "
            f"index use corridor_summary)"
        )
    col = NETWORK_MEASURES[measure]
    if by not in HEADLINE_GROUPS + NETWORK_GROUPS:
        raise ValueError(f"by must be one of {HEADLINE_GROUPS + NETWORK_GROUPS}")
    headline = by in HEADLINE_GROUPS and col in ("ndvi_gap", "pct_of_nearby_ndvi")
    eco = tables()["network_ecoregions"]
    if headline:
        e = eco[eco["kind"] == by]
        rows = pd.DataFrame(
            {
                "group": e["ecoregion"].replace(SHARING),
                "segments": e["segments"],
                "ground_km": e["ground_km"],
                "value": e[col],
                "lo95": e[f"{col}_lo95"],
                "hi95": e[f"{col}_hi95"],
                "interval_from": e["interval_from"],
            }
        )
        how = (
            "95% intervals: the wider of resampling whole pipeline systems (T-4 permits) and 25 km blocks of ground "
            "(interval_from says which)."
        )
    else:
        rows = _network_groups(by, col)
        how = "95% intervals from resampling whole pipeline systems (T-4 permits), 1,000 draws computed here."
    rows = rows.sort_values("value", ascending=col == "ndvi_gap").reset_index(drop=True)
    LAST.clear()
    LAST.update(tool="network_summary", measure=measure, by=by, result=rows)
    head = (
        f"Every pipeline with clean comparison land, measured in full ({measure}, 0-50 m band against its own "
        f"500-1,000 m comparison land, same land cover; Sentinel-2 2018-2026, rule 1), by {by}, per km of corridor "
        f"ground (each segment counts 1 / the measured lines within 50 m, so shared ground counts about once). {how}\n"
    )
    note = ""
    if col == "pct_of_nearby_ndvi" and by in ("statewide", "sharing"):
        t, lone, shared = (eco[eco["ecoregion"] == g].iloc[0] for g in ("Texas", *SHARING))

        def say(r, c="pct_of_nearby_ndvi"):
            return f"{r[c]:.2f}% (95% {r[f'{c}_lo95']:.2f} to {r[f'{c}_hi95']:.2f})"

        note = (
            f"\nReading it: along Texas pipelines with clean comparison land, the land within 50 m of the pipe is "
            f"{say(t)} less green than nearby land of the same type, per km of corridor ground "
            f"({int(t['segments']):,} segments, {t['ground_km']:,.0f} km of ground). Lone pipes: {say(lone)}; shared "
            f"corridors: {say(shared)}. Counting every mapped pipe instead (a shared corridor once per pipe): "
            f"{say(t, 'pct_per_km_of_pipe')}. A difference from nearby land, not a cause.\n"
        )
    elif by == "ecoregion" and col == "pct_of_nearby_ndvi":
        p = tables()["network_pairs"]
        p = p[p["clusters"] == MAIN_CLUSTERS]
        top, low = rows.iloc[0], rows.iloc[-1]
        apart = top["lo95"] > low["hi95"]
        note = (
            f"\nReading it: the largest is {top['group']} ({top['value']:.1f}%, 95% {top['lo95']:.1f} to {top['hi95']:.1f}) "
            f"and the smallest {low['group']} ({low['value']:.1f}%, 95% {low['lo95']:.1f} to {low['hi95']:.1f}); their "
            f"intervals {'do not overlap, so they differ' if apart else 'overlap, so they cannot be told apart this way'}. "
            f"The pair tests (network_pairs) are per km of mapped pipe, not this ground-weighted measure: there, "
            f"{int(p['differ'].sum())} of {len(p)} pairs of ecoregions differ after Holm's correction.\n"
        )
    elif len(named := rows[~rows["group"].isin(["Not recorded", "Unknown", "nan"]) & (rows["segments"] >= 100)]) >= 2:
        hi_, lo_ = (named.iloc[0], named.iloc[-1])
        overlap = not (hi_["lo95"] > lo_["hi95"] or lo_["lo95"] > hi_["hi95"])
        note = (
            f"\nReading it: the largest is {hi_['group']} ({hi_['value']:.4g}, 95% {hi_['lo95']:.4g} to {hi_['hi95']:.4g}) "
            f"and the smallest {lo_['group']} ({lo_['value']:.4g}, 95% {lo_['lo95']:.4g} to {lo_['hi95']:.4g}); their "
            f"intervals {'overlap, so they cannot be told apart this way' if overlap else 'do not overlap, so they differ'}.\n"
        )
    if by == "diameter_class":
        note += (
            "Bigger pipes have wider clearings and the band is the same 50 m for every pipe, so part of a size "
            "difference is the cleared width (plan D27).\n"
        )
    if col in ("plant_cover_points", "pct_of_nearby_cover"):
        note += "Plant cover uses the project's bare-soil and full-cover reference values (Oct 12, before plan D50)" + (
            "; least certain where the nearby land has little plant cover (deserts).\n"
            if col == "pct_of_nearby_cover"
            else ".\n"
        )
    note += (
        "Not in these numbers: crowded oilfields with no clean comparison land and pieces under 1 km, about half "
        "the pipe on land (left_out).\n"
    )
    shown = rows.assign(ground_km=rows["ground_km"].round().astype(int))
    return head + shown.to_csv(index=False, float_format="%.5g") + note


def _trend(years, values) -> dict:
    from scipy import stats

    ok = np.isfinite(values)
    ts, tau = stats.theilslopes(values[ok], years[ok]), stats.kendalltau(years[ok], values[ok])
    return {
        "per_decade": ts.slope * 10,
        "lo": ts.low_slope * 10,
        "hi": ts.high_slope * 10,
        "tau": tau.statistic,
        "p": tau.pvalue,
    }


@tool
def network_record(springs: str = "all springs") -> str:
    """EVERY pipeline with clean comparison land, every spring 2008-2026: the median 0-50 m NDVI gap (Landsat through
    2017 on the Sentinel-2 scale; Sentinel-2 from 2018). gap_ground_rule1 is the headline's weighting: per km of
    corridor ground, the network as it stood each spring (D37 rule 1: a segment's springs before its strip appeared
    left out). Beside it, per km of pipe, three ways: every segment on today's map, the network as it stood (rule 1),
    and only pipelines there the whole record; and the sample's estimate as measured with its 95% interval.
    With the trend per decade (Theil-Sen, Kendall's tau) over 2008-2026 and within each satellite's years.

    springs: 'all springs', or one year such as '2015' to get that spring's values read out first."""
    r = tables()["network_record"].sort_values("year")
    one = ""
    if str(springs).strip().lower() not in ("all springs", "all", "") and "-" not in str(springs):
        if not str(springs).strip().isdigit() or int(springs) not in set(r["year"].astype(int)):
            raise ValueError(
                f"springs must be 'all springs' or one year from {int(r['year'].min())} to {int(r['year'].max())}"
            )
        s = r[r["year"].astype(int) == int(springs)].iloc[0]
        one = (
            f"Spring {int(springs)} ({s['sensor']}), NDVI gap in the 0-50 m strip across every pipeline: "
            f"{s['gap_ground_rule1']:.5f} per km of corridor ground (the headline's weighting; quote this one). Per km "
            f"of mapped pipe instead: {s['gap_rule1']:.5f} (network as it stood), {s['gap_whole_record']:.5f} (only "
            f"pipelines there the whole record), {s['gap_every_segment']:.5f} (every segment on today's map).\n\n"
        )
    LAST.clear()
    LAST.update(
        tool="network_record",
        result=r[["year", "gap_ground_rule1", "gap_every_segment", "gap_rule1", "gap_whole_record"]].copy(),
    )
    y = r["year"].to_numpy(int)
    lines = []
    for col, name in (
        ("gap_ground_rule1", "per km of corridor ground, network as it stood (rule 1; the headline's weighting)"),
        ("gap_rule1", "per km of pipe, network as it stood (rule 1)"),
        ("gap_whole_record", "per km of pipe, only pipelines there the whole record"),
        ("gap_every_segment", "per km of pipe, every segment on today's map"),
    ):
        v = r[col].to_numpy(float)
        parts = []
        for a, b in ((2008, 2026), (2008, 2017), (2018, 2026)):
            t = _trend(y[(y >= a) & (y <= b)], v[(y >= a) & (y <= b)])
            parts.append(
                f"{a}-{b} {t['per_decade']:+.4f} per decade (95% {t['lo']:+.4f} to {t['hi']:+.4f}, tau "
                f"{t['tau']:+.2f}, p {t['p']:.3f})"
            )
        lines.append(f"- {name}: " + "; ".join(parts))
    inside = r["inside_sample_interval"].dropna()
    s2 = r[r["year"] >= 2018].sort_values("gap_ground_rule1").iloc[0]
    al, mx = r.sort_values("gap_ground_rule1").iloc[0], r.sort_values("gap_ground_rule1").iloc[-1]
    cols = [
        "year",
        "sensor",
        "gap_ground_rule1",
        "gap_every_segment",
        "gap_rule1",
        "gap_whole_record",
        "segments_rule1",
        "sample_as_measured",
        "sample_lo95",
        "sample_hi95",
        "inside_sample_interval",
    ]
    return (
        one
        + "Every pipeline with clean comparison land, every spring (NDVI gap, 0-50 m minus comparison land; negative = "
        "less green; gap_ground_rule1 is per km of corridor ground, the others per km of pipe):\n"
        + r[cols].to_csv(index=False, float_format="%.5f")
        + "\nTrends (negative = the strip falling further behind nearby land):\n"
        + "\n".join(lines)
        + f"\nReading it: per km of corridor ground, the most negative spring of the Sentinel-2 years (2018-2026) is "
        f"{int(s2['year'])} ({s2['gap_ground_rule1']:.5f}) and of the whole record (2008-2026) {int(al['year'])} "
        f"({al['gap_ground_rule1']:.5f}); the least negative of the whole record is {int(mx['year'])} "
        f"({mx['gap_ground_rule1']:.5f}). The every-pipeline value per km of pipe (as measured, rule 1) falls inside the sample's 95% "
        f"interval in {int(inside.astype(bool).sum())} of {len(inside)} springs, so the sample and the full network agree "
        "(the sample is per pipe, so it is compared with the per-pipe series). The trends "
        "cross the 2018 switch from Landsat to Sentinel-2; within each satellite's years they can differ.\n"
    )


@tool
def needles() -> str:
    """The needle in the haystack, per ecoregion: the smallest drop at a spill's 50 m circle that the spill detector
    flags (a score of -2 where the ecoregion's noise floor binds), in NDVI, in plant-cover points and as % of the nearby
    land's plant cover, for Landsat (spills since 2010) and Sentinel-2 (since 2018), beside the whole corridor's own gap
    in plant-cover points."""
    t = tables()["network_needles"].sort_values("s2_drop_pct_of_cover")
    LAST.clear()
    LAST.update(tool="needles", result=t.copy())
    cols = [
        "ecoregion",
        "landsat_spills_and_fakes",
        "landsat_drop_points",
        "landsat_drop_pct_of_cover",
        "s2_spills_and_fakes",
        "s2_drop_points",
        "s2_drop_pct_of_cover",
        "s2_floor_from",
        "corridor_points",
    ]
    return (
        "Smallest spill the detector flags, per ecoregion (plant-cover points = % of the ground; pct_of_cover = share "
        "of what grows there):\n"
        + t[cols].to_csv(index=False, float_format="%.2f")
        + f"\nReading it: a spill must remove {t['s2_drop_points'].min():.1f}-{t['s2_drop_points'].max():.1f} points of "
        f"plant cover in its 50 m circle to be flagged in Sentinel-2 ({t['landsat_drop_points'].min():.1f}-"
        f"{t['landsat_drop_points'].max():.1f} in Landsat), several times the whole pipeline clearing's own gap "
        f"({t['corridor_points'].min():.1f}-{t['corridor_points'].max():.1f} points). Where s2_floor_from is "
        "'statewide', the ecoregion has too few spills for its own noise estimate. This table was computed Oct 12, "
        "before plan D50: corridor_points is per km of mapped pipe, not the ground-weighted headline, and the "
        "detector's spill counts are reports on all land, not the natural-land tests of spill_summary.\n"
    )


def _coverage() -> dict:
    c = tables()["coverage"]
    total = float(c["km"].sum())
    by = c.groupby(["kept", "reason"], dropna=False)["km"].sum().reset_index()
    seg = tables()["segments"]
    return {"total_km": total, "by_reason": by, "sample": len(seg), "population": float(seg["weight"].sum())}


@tool
def left_out() -> str:
    """What the statewide build covers and what it leaves out, with the reason for each (the project counts everything)."""
    c = _coverage()
    LAST.clear()
    LAST.update(tool="left_out", result=c)
    rows = [
        (
            ("kept" if k else "left out"),
            f"{km:,.0f} km",
            f"{km / c['total_km']:.1%}",
            r if isinstance(r, str) and r else "measured, with a clean comparison ring",
        )
        for k, r, km in c["by_reason"].itertuples(index=False)
    ]
    rows.sort(key=lambda x: -float(x[1].replace(",", "").split()[0]))
    df = pd.DataFrame(rows, columns=["kept", "pipe", "share", "reason"])
    how = ""
    if "measured_how" in tables():
        h = tables()["measured_how"].groupby("how")["km"].sum().sort_values(ascending=False)
        how = (
            "How the mapped pipe on land is measured ("
            + f"{h.sum():,.0f} km): "
            + "; ".join(f"{k} {v:,.0f} km ({v / h.sum():.0%})" for k, v in h.items())
            + ". 'Measured in full' is every pipeline in network_summary and network_record.\n"
        )
    return (
        f"All Railroad Commission pipe: {c['total_km']:,.0f} km.\n"
        + df.to_csv(index=False)
        + f"The Earth Engine sample: {c['sample']:,} segments standing for {c['population']:,.0f} segments with a clean "
        "comparison ring (weights add up to the population).\n" + how
    )


def _same(a: pd.DataFrame, b: pd.DataFrame) -> tuple[bool, str]:
    if a.shape != b.shape:
        return False, f"different shapes: {a.shape} vs {b.shape}"
    a, b = a.reset_index(drop=True).copy(), b.reset_index(drop=True).copy()
    a.columns = b.columns = range(a.shape[1])
    a, b = a.sort_values(list(a.columns), ignore_index=True), b.sort_values(list(b.columns), ignore_index=True)
    for col in a.columns:
        x, y = a[col], b[col]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            if not np.allclose(x.astype(float), y.astype(float), rtol=1e-9, atol=1e-12, equal_nan=True):
                return False, f"column {col} differs"
        elif not (x.astype(str).values == y.astype(str).values).all():
            return False, f"column {col} differs"
    return True, f"{len(a)} rows match"


@server.tool()
def verify() -> str:
    """Recompute the last answer a second, independent way and report whether the two agree.

    network_summary: every value recomputed from the per-segment table with pandas and NumPy (ground weights).
    network_record: every spring's four medians recomputed from the per-segment springs. spill_summary: each group's
    count, mean and median recomputed from the per-event effects. needles: recomputed from the detector's floors and
    the reference values. query_zones: the same SQL in SQLite on freshly read tables. corridor_summary: the weighted medians recomputed from
    the per-segment table with plain NumPy. segment: the labels re-read from the sample GeoPackage with GDAL and the gap
    recomputed as the median of its springs. hot_spots: GDAL re-reads the saved output (open-source or ArcGIS Pro) and recounts it.
    spill_timeline: DuckDB SQL recomputes E1 and E2 from the spring table. left_out: the parts must add up to the
    total, and the measured kilometers must equal the measured pieces in the zone files.
    """
    if not LAST:
        return "Nothing to verify yet: call another tool first."
    tool = LAST["tool"]
    if tool == "query_zones":
        con = sqlite3.connect(":memory:")
        for name, df in _read_tables().items():
            df.to_sql(name, con, index=False)
        try:
            other = pd.read_sql_query(LAST["sql"], con)
        except Exception as e:
            return f"Could not re-run this query in SQLite (it may use DuckDB-only syntax such as MEDIAN): {e}"
        ok, why = _same(LAST["result"], other)
        return f"{'AGREES' if ok else 'DISAGREES'}: DuckDB and SQLite ({why})."
    if tool == "corridor_summary":
        ss = pd.read_parquet(AGENT / "segment_springs.parquet")
        seg = pd.read_parquet(AGENT / "segments.parquet")
        col = "diff_same_lc" if LAST["measure"] == "same land cover" else "diff_all"
        x = ss[(ss["index"] == LAST["index"]) & (ss["ring"] == LAST["ring"])]
        if LAST["springs"] != "all springs":
            x = x[x["year"].astype(str) == LAST["springs"]]
        per = x.groupby("segment_id")[col].median().dropna().rename("v").reset_index().merge(seg, on="segment_id")
        checks = []
        for _, row in LAST["result"].iterrows():
            part = per if LAST["by"] == "statewide" else per[per[LAST["by"]].astype(str) == str(row["group"])]
            est = _wmedian(part["v"].to_numpy(float), part["weight"].to_numpy(float))
            checks.append(abs(est - row["weighted_median"]) < 1e-9 and len(part) == row["segments"])
        ok = all(checks)
        return f"{'AGREES' if ok else 'DISAGREES'}: NumPy recomputation of {len(checks)} weighted medians from the per-segment table ({sum(checks)} match)."
    if tool == "distance_profile":
        bs = pd.read_parquet(AGENT / "band_springs.parquet")
        seg = pd.read_parquet(AGENT / "segments.parquet")[["segment_id", "weight"]]
        col = "diff_same_lc" if LAST["measure"] == "same land cover" else "diff_all"
        x = bs[bs["index"] == LAST["index"]]
        checks = []
        for _, row in LAST["result"].iterrows():
            per = (
                x[x["ring"] == row["ring"]]
                .groupby("segment_id")[col]
                .median()
                .dropna()
                .rename("v")
                .reset_index()
                .merge(seg, on="segment_id")
            )
            est = _wmedian(per["v"].to_numpy(float), per["weight"].to_numpy(float))
            checks.append(abs(est - row["weighted_median"]) < 1e-9 and len(per) == row["segments"])
        ok = all(checks)
        return f"{'AGREES' if ok else 'DISAGREES'}: NumPy recomputation of {len(checks)} band medians from the per-segment table ({sum(checks)} match)."
    if tool == "segment":
        sid = LAST["segment_id"]
        gpkg = pyogrio.read_dataframe(
            ZONES / "sample_v1" / "sample.gpkg", layer="segments", read_geometry=False, where=f"segment_id = '{sid}'"
        )
        ss = pd.read_parquet(AGENT / "segment_springs.parquet")
        v = ss[(ss["segment_id"] == sid) & (ss["index"] == "NDVI") & (ss["ring"] == "0-50 m")]["diff_same_lc"].median()
        mine = LAST["result"]
        same_gap = (mine is None and pd.isna(v)) or (mine is not None and abs(mine - v) < 1e-12)
        return f"{'AGREES' if len(gpkg) == 1 and same_gap else 'DISAGREES'}: GDAL found the segment in the sample file ({len(gpkg)} row); NDVI gap recomputed {v:+.4f} vs reported {mine if mine is None else f'{mine:+.4f}'}."
    if tool == "hot_spots":
        gdb, layer = Path(LAST["output"]).parent, Path(LAST["output"]).name
        recount = pyogrio.read_dataframe(gdb, layer=layer, columns=["Gi_Bin"], read_geometry=False)[
            "Gi_Bin"
        ].value_counts()
        recount = {int(k): int(v) for k, v in recount.items()}
        ok = recount == LAST["result"]
        return f"{'AGREES' if ok else 'DISAGREES'}: GDAL recount of the saved output {recount} vs reported {LAST['result']}."
    if tool == "spill_timeline":
        sql = """SELECT MAX(CASE WHEN status = 'after' AND years_from_spill = 1 THEN d END)
                        - AVG(CASE WHEN status = 'before' THEN d END),
                        MAX(CASE WHEN status = 'after' AND years_from_spill = 2 THEN d END)
                        - AVG(CASE WHEN status = 'before' THEN d END)
                 FROM spill_baci WHERE spill_id = $id AND "index" = $idx AND sensor = $s"""
        other = duck().execute(sql, {"id": LAST["spill_id"], "idx": LAST["index"], "s": LAST["sensor"]}).fetchone()
        mine = LAST["result"] or (None, None)
        ok = all(
            (a is None and b is None) or (a is not None and b is not None and abs(a - b) < 1e-9)
            for a, b in zip(mine, other)
        )
        return (
            f"{'AGREES' if ok else 'DISAGREES'}: DuckDB SQL recomputed E1 and E2 from the spring table: {other[0]}, "
            f"{other[1]} vs reported {mine[0]}, {mine[1]}."
        )
    if tool == "spill_summary":
        e = tables()["spill_effects"]
        e = e[(e["index"] == LAST["index"]) & (e["sensor"] == LAST["sensor"]) & e["in_test"]]
        checks = []
        for (group, measure), (n, mean, med) in LAST["result"].items():
            v = (e if group == "all spills" else e[e["barrels"] >= 50])[measure].dropna().to_numpy(float)
            checks.append(
                len(v) == n and (np.isnan(mean) or np.allclose((v.mean(), np.median(v)), (mean, med), atol=1e-9))
            )
        ok = bool(checks) and all(checks)
        return (
            f"{'AGREES' if ok else 'DISAGREES'}: NumPy recomputed the count, mean and median of each group from the "
            f"per-event effects ({sum(checks)} of {len(checks)} match). The intervals and p-values come from the "
            "bootstrap and the randomization test and are not recomputed here."
        )
    if tool == "network_summary":
        seg = pd.read_parquet(AGENT / "network_segments.parquet").dropna(subset=["gap_s2", "comparison_ndvi"])
        col, by = NETWORK_MEASURES[LAST["measure"]], LAST["by"]
        checks = []
        for _, row in LAST["result"].iterrows():
            part = seg if by == "statewide" else seg[seg[by].astype(str) == str(row["group"])]
            again = _network_value(*(part[c].to_numpy(float) for c in (*NETWORK_ARRAYS, "ground_m")), col)
            checks.append(
                abs(again - row["value"]) <= 1e-9 * max(1.0, abs(again))
                and len(part) == row["segments"]
                and abs(part["ground_m"].sum() / 1000 - row["ground_km"]) < 1e-6 * row["ground_km"]
            )
        ok = all(checks)
        return (
            f"{'AGREES' if ok else 'DISAGREES'}: pandas and NumPy recomputed {len(checks)} values from the per-segment "
            f"table, every pipeline weighted by its corridor ground ({sum(checks)} match). The intervals come from the "
            "bootstrap and are not recomputed here."
        )
    if tool == "network_record":
        seg = pd.read_parquet(AGENT / "network_segments.parquet")
        pipe, ground = seg["piece_m"].to_numpy(float), seg["ground_m"].to_numpy(float)
        appeared = seg["strip_appeared"].to_numpy(float)
        checks = []
        for _, row in LAST["result"].iterrows():
            v = seg[f"gap_{int(row['year'])}"].to_numpy(float)
            rule1 = np.isfinite(v) & ~(np.isfinite(appeared) & (row["year"] < appeared))
            for col, keep, w in (
                ("gap_ground_rule1", rule1, ground),
                ("gap_every_segment", np.isfinite(v), pipe),
                ("gap_rule1", rule1, pipe),
                ("gap_whole_record", np.isfinite(v) & ~np.isfinite(appeared), pipe),
            ):
                checks.append(abs(_wmedian(v[keep], w[keep]) - row[col]) < 1e-9)
        ok = all(checks)
        return (
            f"{'AGREES' if ok else 'DISAGREES'}: NumPy recomputed {len(checks)} spring medians (19 springs, four ways) "
            f"from the per-segment table ({sum(checks)} match)."
        )
    if tool == "needles":
        res = PROJECT / "outputs" / "results"
        fl = pd.read_csv(res / "spill_detector_synth" / "floors.csv")
        slope = pd.read_csv(res / "landsat_scaling" / "fit.csv", index_col="index").loc["NDVI", "slope"]
        ref = pd.read_csv(res / "calibration_options" / "endmembers.csv").set_index("region")
        full = ref.loc["Texas", "full_p98"]
        # the needles were computed Oct 12 against the per-pipe ecoregion table of that day, so check them against it
        eco = pd.read_csv(res / "calibration_options" / "by_ecoregion.csv").set_index("ecoregion")
        checks = []
        for _, r in LAST["result"].iterrows():
            region = next(
                k for k in ref.index if k != "Texas" and k.split("_", 1)[1].replace("_", " ").title() == r["ecoregion"]
            )
            soil = ref.loc[region, "soil_p5"]
            for tag, rec, k in (("landsat", "Landsat", slope), ("s2", "Sentinel-2", 1.0)):
                f = fl[(fl["record"] == rec) & (fl["ecoregion"] == r["ecoregion"])]["floor"].iloc[0]
                drop = 2 * f * k
                checks += [
                    abs(drop - r[f"{tag}_drop_ndvi"]) < 1e-12,
                    abs(drop / (full - soil) * 100 - r[f"{tag}_drop_points"]) < 1e-9,
                    abs(drop / (eco.loc[r["ecoregion"], "nearby_ndvi"] - soil) * 100 - r[f"{tag}_drop_pct_of_cover"])
                    < 1e-9,
                ]
        ok = all(checks)
        return (
            f"{'AGREES' if ok else 'DISAGREES'}: recomputed from the detector's floors, the Landsat-to-Sentinel-2 slope "
            f"and the reference values ({sum(checks)} of {len(checks)} values match)."
        )
    if tool == "left_out":
        c = LAST["result"]
        adds_up = abs(c["by_reason"]["km"].sum() - c["total_km"]) < 1e-6 * c["total_km"]
        measured = 0.0
        for f in sorted((ZONES / "statewide").glob("[0-9]*_*.gpkg")):
            s = pyogrio.read_dataframe(f, layer="segments", read_geometry=False, columns=["piece_m", "has_zones"])
            measured += s.loc[s["has_zones"].astype(bool), "piece_m"].sum() / 1000
        reported = float(c["by_reason"].loc[c["by_reason"]["kept"].astype(bool), "km"].sum())
        same = abs(measured - reported) < 0.001 * reported
        return (
            f"{'AGREES' if adds_up and same else 'DISAGREES'}: parts add up to the total ({adds_up}); measured km in the "
            f"zone files {measured:,.0f} vs coverage table {reported:,.0f}."
        )
    return f"No verifier for {tool}."


if __name__ == "__main__":
    server.run()
