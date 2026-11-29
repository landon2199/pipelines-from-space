"""Plan D34 (3) check: does the sample's Landsat-to-Sentinel-2 line hold on the every-pipeline maps?

The maps use spring median composites (D23; Sentinel-2 at 20 m, Landsat at 30 m), not the sample's image-by-image
measure. Where both satellites mapped the same segments in the same spring (2026 in every ecoregion; 2018-2026 in the
Chihuahuan Deserts), each segment's Landsat map gap (0-50 m NDVI, same land cover) against its Sentinel-2 map gap:
  1. a reduced major axis line per ecoregion and spring (segments unweighted), with r and the number of segments;
  2. the median gap per ecoregion: Sentinel-2, raw Landsat, and Landsat on the Sentinel-2 scale with the sample's line;
  3. from the sample, the line fitted spring by spring (2018-2026), statewide: does one spring of overlap pin it down?
Writes outputs/results/map_conversion/: by_region_spring.csv, sample_by_spring.csv, SUMMARY.md.
Usage: python map_conversion.py
"""

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import landsat_scaling  # noqa: E402
from common.config import CORRIDOR, R, STATS  # noqa: E402
from common.gaps import read_ring  # noqa: E402
from common.land_cover import read_export  # noqa: E402
from strip_diagram import gaps  # noqa: E402

OUT = R / "map_conversion"


def map_gap(region: str, spring: int, landsat: bool) -> pd.Series | None:
    f = STATS / (f"wall_{region}_landsat_wall_{spring}.csv" if landsat else f"wall_{region}_wall_{spring}.csv")
    return gaps(read_export(f), "NDVI")[0] if f.exists() else None


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fit = pd.read_csv(R / "landsat_scaling" / "fit.csv").set_index("index").loc["NDVI"]
    icpt, slope = float(fit["intercept"]), float(fit["slope"])
    rows = []
    for f in sorted(STATS.glob("wall_*_landsat_wall_*.csv")):
        region, spring = re.match(r"wall_(.+)_landsat_wall_(\d{4})\.csv", f.name).groups()
        spring = int(spring)
        if spring < 2018:
            continue
        ls, s2 = map_gap(region, spring, True), map_gap(region, spring, False)
        if s2 is None:
            continue
        p = pd.concat([ls.rename("ls"), s2.rename("s2")], axis=1).dropna()
        if len(p) < 30:
            continue
        b, a_, r = landsat_scaling.wstats(p["ls"].to_numpy(), p["s2"].to_numpy(), np.ones(len(p)))
        rows.append(
            {
                "region": region,
                "spring": spring,
                "segments": len(p),
                "r": r,
                "slope": b,
                "intercept": a_,
                "median_s2": p["s2"].median(),
                "median_landsat": p["ls"].median(),
                "median_landsat_on_s2_scale": (icpt + slope * p["ls"]).median(),
            }
        )
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "by_region_spring.csv", index=False)

    cols = ["segment_id", "year", "ring", "index", "diff_same_lc", "stratum", "weight"]
    s2 = read_ring(CORRIDOR / "segment_spring.csv", "0-50 m", ["NDVI"], cols)
    lsr = read_ring(landsat_scaling.LANDSAT, "0-50 m", ["NDVI"], cols)
    pr = lsr.merge(s2[["segment_id", "year", "diff_same_lc"]], on=["segment_id", "year"], suffixes=("", "_s2")).dropna(
        subset=["diff_same_lc", "diff_same_lc_s2"]
    )
    by = []
    for y, g in pr[pr["year"] >= 2018].groupby("year"):
        b, a_, r = landsat_scaling.wstats(
            g["diff_same_lc"].to_numpy(), g["diff_same_lc_s2"].to_numpy(), g["weight"].to_numpy()
        )
        by.append({"spring": int(y), "segments": len(g), "r": r, "slope": b, "intercept": a_})
    sb = pd.DataFrame(by)
    sb.to_csv(OUT / "sample_by_spring.csv", index=False)

    L = [
        f"# Does the sample's Landsat-to-Sentinel-2 line hold on the maps? (plan D34; {pd.Timestamp.today():%Y-%m-%d})",
        "",
        f"The sample's line (NDVI, 0-50 m gap): Sentinel-2 = {icpt:+.4f} + {slope:.2f} x Landsat. On the maps, every "
        "segment both satellites mapped in the same spring; reduced major axis per ecoregion and spring. First results.",
        "",
        "## 2026, every ecoregion",
        "",
        "| Ecoregion | Segments | r | Map slope | Median gap, Sentinel-2 | Landsat raw | Landsat on the Sentinel-2 scale |",
        "|---|---|---|---|---|---|---|",
    ]
    for x in t[t["spring"] == 2026].itertuples():
        L.append(
            f"| {x.region} | {x.segments:,} | {x.r:.2f} | {x.slope:.2f} | {x.median_s2:+.4f} | {x.median_landsat:+.4f} | "
            f"{x.median_landsat_on_s2_scale:+.4f} |"
        )
    ch = t[t["region"].str.contains("chihuahuan")].sort_values("spring")
    L += [
        "",
        "## Chihuahuan Deserts, every spring 2018-2026 (is one spring of overlap enough?)",
        "",
        "| Spring | Segments | r | Map slope |",
        "|---|---|---|---|",
    ]
    L += [f"| {x.spring} | {x.segments:,} | {x.r:.2f} | {x.slope:.2f} |" for x in ch.itertuples()]
    L += [
        "",
        "## The sample's line, spring by spring (statewide, design-weighted)",
        "",
        "| Spring | Segments | r | Slope |",
        "|---|---|---|---|",
    ]
    L += [f"| {x.spring} | {x.segments:,} | {x.r:.2f} | {x.slope:.2f} |" for x in sb.itertuples()]
    (OUT / "SUMMARY.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
