"""D46: for every zone, the year of the Annual NLCD map that shows its land before the pipeline was cut or the spill.

part2 splits every zone's pixels by two land cover classes: the previous year's map (column landcover) and the map from
before (column lc_before), so a cleared strip or a spill scar can be compared with what the land was, not with the
grass or bare ground it became. The year before, by kind of zone:
  - pipeline segments: D37 rule 1 dates a strip to the first spring it shows, Y. The cut fell between spring Y-1 and
    spring Y, so the map of Y-1 may already show it; the segment uses the map of Y-2, the last whole year before the
    cut. A segment whose strip never dates (cut before 2008, never visible, or a band mostly in crops) uses the first
    map, 1985. The census zones (wall_*) take the census's dates (every_pipeline_record/strips.csv, rule 1 with the
    crop filter); the sample's zones take the sample's own record (data_rules/strip_appeared.csv), and the census's
    dates for segments that record does not hold.
  - spill zones (the spill, its same-line spots and its regional spots): the map of the year before the spill.
Writes outputs/zones/land_before/<asset>.csv (key: the segment_id or site_id, that is the zone_id without its ring;
map_year; why). Only zones that do not use 1985 are listed. A table is built once and then read, not rebuilt, so every
export of an asset uses the same years; --rebuild makes it again from the current dates.

Usage: python before_years.py <asset name> [...] [--rebuild]      e.g. wall_24_chihuahuan_deserts sample_v1_b50 spills_v1
"""

import argparse
import sys
from pathlib import Path

import pandas as pd
import pyogrio

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.config import R, S, SAMPLE as SAMPLE_ZONES, SUPPLEMENT, Z  # noqa: E402
from part2 import FIRST_MAP, LAST_MAP  # noqa: E402

OUT = Z / "land_before"
CENSUS = R / "every_pipeline_record" / "strips.csv"
SAMPLE = R / "data_rules" / "strip_appeared.csv"
SAMPLE_SEGMENTS = {"sample_v1": SAMPLE_ZONES, "sample_v2": SUPPLEMENT}  # sample_v1, sample_v1_b50; sample_v2_supp
SPILL_ZONES = {
    "spills_v1": ["spills_statewide", "spills_statewide_v2"],
    "spills_2010": ["spills_2010", "spills_2010_v2"],
}


def _strips(path: Path, region: str | None = None) -> pd.Series:
    """Rule 1's date per segment (NaN: never dates); with a region (e.g. "chihuahuan_deserts"), its segments only."""
    d = pd.read_csv(path, usecols=["segment_id", "appeared"] + (["ecoregion"] if region else []))
    if region:
        d = d[d["ecoregion"].str.lower().str.replace(" ", "_") == region]
        if d.empty:
            raise SystemExit(f"no segments of {region} in {path}")
    return d.set_index("segment_id")["appeared"]


def pipelines(asset: str) -> pd.DataFrame:
    """Segments whose strip rule 1 dates: the map two years before the spring it first shows."""
    if asset.startswith("wall_"):  # wall_24_chihuahuan_deserts: that ecoregion's census segments
        appeared = _strips(CENSUS, asset.split("_", 2)[2])
        why = pd.Series("the census (every_pipeline_record)", index=appeared.index)
    else:
        census = _strips(CENSUS)
        own = _strips(SAMPLE)
        appeared = pd.concat([own, census[~census.index.isin(own.index)]])
        folder = next(v for k, v in SAMPLE_SEGMENTS.items() if asset.startswith(k))
        appeared = appeared[
            appeared.index.isin(pd.read_csv(folder / "sample_segments.csv", usecols=["segment_id"])["segment_id"])
        ]
        why = (
            pd.Series("the sample's record (data_rules)", index=own.index)
            .reindex(appeared.index)
            .fillna("the census (every_pipeline_record)")
        )
    dated = appeared.dropna()
    return pd.DataFrame(
        {
            "key": dated.index,
            "map_year": (dated - 2).clip(FIRST_MAP, LAST_MAP).astype(int).to_numpy(),
            "why": [f"strip first shows in spring {int(y)}, in {w}" for y, w in zip(dated, why[dated.index])],
        }
    )


def spills(asset: str) -> pd.DataFrame:
    """Every site of every spill: the map of the year before the spill."""
    family = next(k for k in SPILL_ZONES if asset.startswith(k))
    z = pd.concat(
        pyogrio.read_dataframe(
            S / f"{g}.gpkg", layer="zones", read_geometry=False, columns=["site_id", "spill_id", "spill_date"]
        )
        for g in SPILL_ZONES[family]
    )
    z = z.drop_duplicates("site_id")
    year = pd.to_datetime(z["spill_date"]).dt.year
    return pd.DataFrame(
        {
            "key": z["site_id"].to_numpy(),
            "map_year": (year - 1).clip(FIRST_MAP, LAST_MAP).to_numpy(),
            "why": [f"spill {s} on {str(d)[:10]}" for s, d in zip(z["spill_id"], z["spill_date"])],
        }
    )


def build(asset: str) -> pd.DataFrame:
    t = spills(asset) if asset.startswith("spills_") else pipelines(asset)
    t = t[t["map_year"] != FIRST_MAP].sort_values("key").reset_index(drop=True)
    OUT.mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT / f"{asset}.csv", index=False)
    return t


def load(asset: str, rebuild: bool = False) -> dict[str, int]:
    """{segment_id or site_id: map year} for one Earth Engine zone asset (its folder name), built the first time."""
    path = OUT / f"{asset}.csv"
    t = build(asset) if rebuild or not path.exists() else pd.read_csv(path, dtype={"key": str})
    return dict(zip(t["key"], t["map_year"].astype(int)))


def main(a):
    for asset in a.assets:
        years = load(asset, a.rebuild)
        counts = pd.Series(list(years.values())).value_counts().sort_index()
        print(
            f"{asset}: {len(years):,} segments or sites use a map other than {FIRST_MAP}"
            + (f" ({', '.join(f'{y}: {n:,}' for y, n in counts.items())})" if len(counts) else "")
            + f" -> {OUT / (asset + '.csv')}"
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("assets", nargs="+", help="zone asset folder names, e.g. wall_24_chihuahuan_deserts")
    ap.add_argument(
        "--rebuild", action="store_true", help="build the tables again from the current strip and spill dates"
    )
    main(ap.parse_args())
