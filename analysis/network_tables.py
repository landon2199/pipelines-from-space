"""Every-pipeline tables for the agents (the results MCP server and the dashboard), beside agent_tables.py's sample.

Oct 12: point the pipelines server at the full results. Nov 14: rebuilt on plan D50's headline (per km of
corridor ground), after the dashboard was found still quoting the per-pipe number from before D50. Reads
every_pipeline_record.py, ecoregion_bootstrap.py and calibration_options.py and writes, in outputs/agent/:
  network_segments.parquet  one row per 1 km segment with clean comparison land (296,191): labels (commodity_group,
                            service, diameter_class, status, location_accuracy), T-4 permit, line, ecoregion, piece_m
                            and km; plan D50's sharing (headline_D50/sharing.csv): n_lines, n_census, twin,
                            ground_weight (1 / n_census), ground_m (piece_m x ground_weight, the weight the headline
                            medians use) and sharing ('lone pipe' or 'shared corridor');
                            midpoint lon/lat; strip_appeared (D37 rule 1: leave out springs before it); the headline
                            values (Sentinel-2 2018-2026 pooled after rule 1): gap_s2 and comparison_ndvi in NDVI,
                            cover_gap_points and nearby_cover_pct as plant cover (calibration_options' reference values);
                            and gap_2008 ... gap_2026, each spring's gap on the Sentinel-2 scale (Landsat through 2017,
                            converted by its ecoregion's map line), rule 1 not applied
  network_record.parquet    every spring 2008-2026: the median gap per km of corridor ground (rule 1) and per km of
                            pipe three ways, segments, and the sample's estimate with its 95% interval
                            (every_pipeline_record/by_spring.csv)
  network_ecoregions.parquet  plan D50's headline (headline_D50/headline.csv): Texas, each ecoregion, and lone pipes
                            against shared corridors; NDVI gap and % of nearby NDVI per km of corridor ground with the
                            headline's 95% interval (the wider of T-4 permits and 25 km blocks), and the same % per km
                            of mapped pipe. main() recomputes every value from network_segments and stops if one differs
  network_pairs.parquet     every pair of ecoregions: difference in % of nearby NDVI PER KM OF MAPPED PIPE, interval,
                            Holm-adjusted p, for each clustering (ecoregion_bootstrap/pairs.csv)
  network_needles.parquet   per ecoregion: the smallest spill the detector flags, Landsat and Sentinel-2
                            (calibration_options/needles.csv, Oct 12, before D50)
  measured_how.parquet      km of mapped pipe on land per ecoregion and how it is measured: in full, sampled (crowded;
                            short pieces) or not measured (how_measured_map.py's groups)
Usage: python network_tables.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyogrio

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import calibration_options as co  # noqa: E402
import ecoregion_bootstrap as eb  # noqa: E402
import every_pipeline_record as epr  # noqa: E402
from common.config import P, S  # noqa: E402
from common.stats import wmedian  # noqa: E402

AGENT = P / "outputs" / "agent"
LABELS = [
    "segment_id",
    "T4PERMIT",
    "commodity_group",
    "service",
    "diameter_class",
    "status",
    "location_accuracy",
    "county_fips",
]


def segments() -> pd.DataFrame:
    d = epr.load()
    rec = epr.on_s2_scale(d)
    out = d[["segment_id", "line_uid", "ecoregion", "region"]].copy()
    out["piece_m"] = d["piece_m"].to_numpy(float)  # the weight the analyses use (km rounds medians at exact ties)
    out["km"] = out["piece_m"] / 1000
    out = out.join(pd.DataFrame(rec, columns=[f"gap_{y}" for y in epr.YEARS]))
    st = pd.read_csv(epr.OUT / "strips.csv", usecols=["segment_id", "appeared"]).rename(
        columns={"appeared": "strip_appeared"}
    )
    out = out.merge(st, on="segment_id", how="left")
    out = out.merge(eb.sharing()[["segment_id", "n_lines", "n_census", "twin"]], on="segment_id", how="left")
    assert out["n_census"].notna().all(), "sharing.csv does not cover every measured segment"
    out["ground_weight"] = 1 / out["n_census"]  # plan D50: shared corridor ground counted about once
    out["ground_m"] = out["piece_m"] * out["ground_weight"]
    out["sharing"] = np.where(out["n_lines"] < 2, "lone pipe", "shared corridor")
    head = eb.data()[["segment_id", "gap", "comp"]].rename(columns={"gap": "gap_s2", "comp": "comparison_ndvi"})
    out = out.merge(head, on="segment_id", how="left")
    ref = pd.read_csv(co.OUT / "endmembers.csv").set_index("region")
    s = out["region"].map(ref[f"soil_p{co.MAIN_SOIL * 100:g}"]).to_numpy(float)
    v = ref.loc["Texas", f"full_p{co.MAIN_FULL * 100:g}"]
    out["cover_gap_points"] = out["gap_s2"] / (v - s) * 100
    out["nearby_cover_pct"] = (out["comparison_ndvi"] - s) / (v - s) * 100
    parts = []
    for f in sorted(S.glob("[0-9][0-9]_*.gpkg")):
        g = pyogrio.read_dataframe(f, layer="segments", columns=LABELS, where="has_comparison = 1")
        mid = g.geometry.interpolate(0.5, normalized=True).to_crs(4326)
        parts.append(
            pd.DataFrame(g.drop(columns="geometry")).assign(
                lon=mid.x.round(6).to_numpy(), lat=mid.y.round(6).to_numpy()
            )
        )
    out = out.merge(pd.concat(parts, ignore_index=True), on="segment_id", how="left")
    first = [
        "segment_id",
        "line_uid",
        "T4PERMIT",
        "ecoregion",
        "commodity_group",
        "service",
        "diameter_class",
        "status",
        "location_accuracy",
        "county_fips",
        "piece_m",
        "km",
        "n_lines",
        "n_census",
        "twin",
        "ground_weight",
        "ground_m",
        "sharing",
        "lon",
        "lat",
        "strip_appeared",
        "gap_s2",
        "comparison_ndvi",
        "cover_gap_points",
        "nearby_cover_pct",
    ]
    return out[first + [f"gap_{y}" for y in epr.YEARS]]


def record() -> pd.DataFrame:
    b = pd.read_csv(epr.OUT / "by_spring.csv")
    names = {
        "gap: Every segment (today's map)": "gap_every_segment",
        "gap: Network as it stood each spring (D37 rule 1)": "gap_rule1",
        "gap: Only pipelines there the whole record": "gap_whole_record",
        "segments: Every segment (today's map)": "segments_every_segment",
        "segments: Network as it stood each spring (D37 rule 1)": "segments_rule1",
        "segments: Only pipelines there the whole record": "segments_whole_record",
        "gap_as_measured_after_rule1": "gap_as_measured_rule1",
        "gap ground: Network as it stood each spring (D37 rule 1)": "gap_ground_rule1",
    }
    return b.rename(columns=names)


SHARING = {"Texas, lone pipes": "lone pipe", "Texas, shared corridors": "shared corridor"}


def ecoregions() -> pd.DataFrame:
    """Plan D50's headline table (ecoregion_bootstrap.py corridor): per km of corridor ground, each group's row from the
    clustering its headline interval comes from (the wider of T-4 permits and 25 km blocks), with the same group's
    per-km-of-mapped-pipe value beside it."""
    h = pd.read_csv(eb.D50 / "headline.csv")
    h = h[h["clusters"] == h["headline_interval_from"]]
    g = h[h["estimand"] == eb.HEADLINE].set_index("group")
    p = h[h["estimand"] == "per km of mapped pipe"].set_index("group").reindex(g.index)
    assert g.index.is_unique and p["pct_less"].notna().all(), "headline.csv: not one headline row per group"
    kind = np.where(g.index == "Texas", "statewide", np.where(g.index.isin(list(SHARING)), "sharing", "ecoregion"))
    return pd.DataFrame(
        {
            "ecoregion": g.index,
            "kind": kind,
            "segments": g["segments"].to_numpy(),
            "km": g["km"].to_numpy(),
            "ground_km": g["ground_km"].to_numpy(),
            "nearby_ndvi": g["comparison_ndvi"].to_numpy(),
            "ndvi_gap": g["gap"].to_numpy(),
            "ndvi_gap_lo95": g["gap_lo95"].to_numpy(),
            "ndvi_gap_hi95": g["gap_hi95"].to_numpy(),
            "pct_of_nearby_ndvi": g["pct_less"].to_numpy(),
            "pct_of_nearby_ndvi_lo95": g["pct_lo95"].to_numpy(),
            "pct_of_nearby_ndvi_hi95": g["pct_hi95"].to_numpy(),
            "interval_from": g["clusters"].to_numpy(),
            "pct_per_km_of_pipe": p["pct_less"].to_numpy(),
            "pct_per_km_of_pipe_lo95": p["pct_lo95"].to_numpy(),
            "pct_per_km_of_pipe_hi95": p["pct_hi95"].to_numpy(),
            "pipe_interval_from": p["clusters"].to_numpy(),
        }
    )


def check(seg: pd.DataFrame, eco: pd.DataFrame):
    """Every headline value recomputed from the per-segment table (ground weights); stops the build if one differs."""
    s = seg.dropna(subset=["gap_s2", "comparison_ndvi"])
    for r in eco.itertuples():
        part = {
            "statewide": s,
            "ecoregion": s[s["ecoregion"] == r.ecoregion],
            "sharing": s[s["sharing"] == SHARING.get(r.ecoregion)],
        }[r.kind]
        w = part["ground_m"].to_numpy(float)
        gap, comp = wmedian(part["gap_s2"].to_numpy(float), w), wmedian(part["comparison_ndvi"].to_numpy(float), w)
        assert len(part) == r.segments, f"{r.ecoregion}: {len(part):,} segments, headline.csv has {r.segments:,}"
        assert abs(w.sum() / 1000 - r.ground_km) < 1e-6 * r.ground_km, f"{r.ecoregion}: ground km differ"
        assert abs(gap - r.ndvi_gap) < 1e-12 and abs(-gap / comp * 100 - r.pct_of_nearby_ndvi) < 1e-9, (
            f"{r.ecoregion}: {-gap / comp * 100:.6f}% from the segments, headline.csv has {r.pct_of_nearby_ndvi:.6f}%"
        )
    t = eco[eco["kind"] == "statewide"].iloc[0]
    print(
        f"  check: {len(eco)} headline rows match the per-segment table; Texas {t['pct_of_nearby_ndvi']:.2f}% "
        f"[{t['pct_of_nearby_ndvi_lo95']:.2f}, {t['pct_of_nearby_ndvi_hi95']:.2f}] per km of corridor ground, "
        f"{int(t['segments']):,} segments"
    )


def measured_how() -> pd.DataFrame:
    rows = []
    for f in sorted(S.glob("[0-9][0-9]_*.gpkg")):
        g = pyogrio.read_dataframe(
            f, layer="segments", read_geometry=False, columns=["ecoregion", "piece_m", "has_zones", "has_comparison"]
        )
        z, c = g["has_zones"].astype(bool), g["has_comparison"].astype(bool)
        g["how"] = np.select(
            [c, z & ~c, ~z & (g["piece_m"] >= 100)],
            ["measured in full", "sampled: crowded, no clean comparison land", "sampled: pieces 100 m to 1 km"],
            "not measured: pieces under 100 m",
        )
        rows.append(
            g.groupby(["ecoregion", "how"])["piece_m"].agg(km=lambda x: x.sum() / 1000, pieces="size").reset_index()
        )
    return pd.concat(rows, ignore_index=True).groupby(["ecoregion", "how"], as_index=False)[["km", "pieces"]].sum()


def main():
    tables = {
        "network_segments": segments(),
        "network_record": record(),
        "network_ecoregions": ecoregions(),
        "network_pairs": pd.read_csv(eb.OUT / "pairs.csv"),
        "network_needles": pd.read_csv(co.OUT / "needles.csv"),
        "measured_how": measured_how(),
    }
    check(tables["network_segments"], tables["network_ecoregions"])  # before anything is written
    AGENT.mkdir(parents=True, exist_ok=True)  # a clean project folder has no outputs/agent yet
    for name, t in tables.items():
        t.to_parquet(AGENT / f"{name}.parquet", index=False)
        print(f"  {name}: {len(t):,} rows, {t.shape[1]} columns")


if __name__ == "__main__":
    main()
