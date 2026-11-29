"""Spring-level land-cover class table: the input of analysis/landcover_class_test.py (Nov 15, 2026).

For every segment, NLCD 2021 class and Sentinel-2 spring 2018-2026, the NDVI of the 0-50 m band minus the NDVI of the
500-1,000 m comparison ring, using only pixels of that class in both and only when both have 20 or more pixels
(the same steps as explore_network.py section 3). The Sentinel-2 wall exports are the Earth Engine zone statistics
for the 1 km segments, one file per spring; Landsat files and springs before 2018 are skipped.

Input (read only): outputs/geog392_zone_stats/wall_*_wall_2018..2026.csv (99 files, NLCD 2021 layout; a file with the
  D46 column lc_before stops the run). Columns used: zone_id, landcover, NDVI_mean, NDVI_count.
Output: landcover_class_springs.parquet in one file (--out; default outputs/results/landcover_class_test_2026-11-16/),
  4,915,391 rows with segment_id, landcover, year, diff (band minus comparison NDVI), NDVI_mean_comp, NDVI_count_ring.
Usage: python analysis/landcover_class_springs.py [--out FILE]   (env geog392-geoai; reads 99 CSVs, a few minutes)
The code was recovered on Nov 27, 2026 from the scratch script that made the table on Nov 15; the table is identical.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the repository
from common.config import R, STATS  # noqa: E402

OUT = R / "landcover_class_test_2026-11-16" / "landcover_class_springs.parquet"
COMP = "_r500-1000"  # the comparison ring's zone_id suffix


def build_springs(out=OUT):
    parts = []
    t0 = time.time()
    for f in sorted(STATS.glob("wall_*_wall_20[12][0-9].csv")):
        if "_landsat_wall_" in f.name or int(f.stem[-4:]) < 2018:
            continue
        cols = pd.read_csv(f, nrows=0).columns
        assert "lc_before" not in cols, f"{f.name} has lc_before (D46 export); not the Oct 12 NLCD 2021 layout"
        d = pd.read_csv(f, usecols=["zone_id", "landcover", "NDVI_mean", "NDVI_count"])
        d = d.assign(
            segment_id=d["zone_id"].str.rsplit("_r", n=1).str[0],
            which=np.where(d["zone_id"].str.endswith(COMP), "comp", "ring"),
        )
        w = d.pivot_table(
            index=["segment_id", "landcover"], columns="which", values=["NDVI_mean", "NDVI_count"], aggfunc="first"
        ).dropna()
        w.columns = [f"{a}_{b}" for a, b in w.columns]
        w = w[(w["NDVI_count_ring"] >= 20) & (w["NDVI_count_comp"] >= 20)].reset_index()
        parts.append(
            w.assign(year=int(f.stem[-4:]), diff=w["NDVI_mean_ring"] - w["NDVI_mean_comp"])[
                ["segment_id", "landcover", "year", "diff", "NDVI_mean_comp", "NDVI_count_ring"]
            ]
        )
        print(f"  read {f.name} {time.time() - t0:.0f}s", flush=True)
    c = pd.concat(parts, ignore_index=True)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    c.to_parquet(out, index=False)
    print(f"wrote {out}: {c.shape[0]:,} rows, {time.time() - t0:.0f}s")
    return c


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=OUT, metavar="FILE", help="the parquet file to write")
    build_springs(ap.parse_args().out)
