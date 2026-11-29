"""Tree-height profile across one forested pipeline corridor (GIS Day talk, lidar panel). Rebuilt Nov 27, 2026.

What: the median height of the surface above the ground at distances -150 to +150 m from one pipeline segment,
from USGS 3DEP airborne lidar. Height = digital surface model (DSM) minus digital terrain model (DTM), both 2 m
rasters. The segment is 373-000942-35-0-11 (South Central Plains, pine plantation on both sides of a cleared strip).
Fifteen transects, one every 10 m along the segment from -390 to -250 m (measured from the segment's middle), each
perpendicular to the line and sampled every 2 m; the profile is the median over the transects.

Why only "dtm_native": the Planetary Computer's plain "3dep-lidar-dtm" product is misplaced by about 34.6 km in this
project area (found Nov 15, 2026), so the DTM comes from the "3dep-lidar-dtm-native" collection.

Sources: USGS 3DEP lidar project TX_Neches_B2_2016, from the Microsoft Planetary Computer (public, no key). The
item IDs are in sources/lidar_profile_sources.json (two DSM tiles and two DTM tiles, merged at 2 m in NAD83 / UTM
zone 15N). The segment's line comes from the statewide zones (common.config.S). The stretch of the segment used
(-390 to -250 m) was chosen by eye, from a height image, because both sides are plantation there; it is the
constant ALONG_M below and is also in the sources record.

Outputs (in --out, default <project>/outputs/figures/gisday_imagery/):
  lidar_profile_373-000942-35-0-11.npz   offsets_m, median_height_m, transects (15 x 151)
  lidar_profile_373-000942-35-0-11.txt   the headline numbers and a short height table

Numbers the talk quotes (slide 10): the strip where the median height is under 2 m is 58 m wide, and the median
tree height beyond 60 m from the line is 6.6 m. The script prints both and stops if they change.

Usage (Planetary Computer only; about 40 MB of reads):
  python publish/imagery/lidar_profile.py [--out FOLDER]

Needs rasterio, pyproj, geopandas, planetary-computer, requests (all in requirements.txt).
"""

import argparse
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pyproj
import rasterio
from rasterio.merge import merge

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import config  # noqa: E402
from pc_helpers import items_by_id, load_sources, out_folder, signed  # noqa: E402

WINDOW_M = 400  # half-width of the lidar window around the segment's middle, in metres
ALONG_M = (-390, -250)  # chosen by eye: the stretch with plantation on both sides of the cleared strip
STEP_ALONG_M = 10
OFFSETS_M = np.arange(-150, 150.1, 2.0)
EXPECTED = (58, 6.6)  # (width in m of the strip under 2 m, median tree height in m beyond 60 m) quoted on slide 10


def read_segment(segment_id: str) -> np.ndarray:
    """The segment's vertices as (n, 2) longitude, latitude, from the statewide zones."""
    ecoregion = segment_id.split("-")[2]
    gpkg = next(config.S.glob(f"{ecoregion}_*.gpkg"))
    seg = gpd.read_file(gpkg, layer="segments", where=f"segment_id='{segment_id}'")
    if len(seg) != 1:
        raise SystemExit(f"Segment {segment_id} not found in {gpkg.name}")
    return np.array(seg.to_crs(4326).geometry.iloc[0].coords)


def merged_window(items: list[dict], bounds: tuple):
    """The 2 m rasters of `items` merged (first listed wins) over `bounds` -> (array, transform)."""
    srcs = [rasterio.open(signed(it["assets"]["data"]["href"])) for it in items]
    try:
        arr, transform = merge(srcs, bounds=bounds, res=2.0, nodata=np.nan, dtype="float32")
    finally:
        for s in srcs:
            s.close()
    return arr[0], transform


def profile(chm: np.ndarray, transform, pts: np.ndarray) -> np.ndarray:
    """Height along perpendicular transects: rows = transects, columns = OFFSETS_M."""
    d = pts[-1] - pts[0]
    u = d / np.linalg.norm(d)
    normal = np.array([-u[1], u[0]])
    mid = pts.mean(0)
    inv = ~transform
    rows = []
    for s in np.arange(ALONG_M[0], ALONG_M[1] + 0.1, STEP_ALONG_M):
        base = mid + u * s
        row = []
        for o in OFFSETS_M:
            x, y = base + normal * o
            cc, rr = inv * (x, y)
            rr, cc = int(rr), int(cc)
            row.append(chm[rr, cc] if 0 <= rr < chm.shape[0] and 0 <= cc < chm.shape[1] else np.nan)
        rows.append(row)
    return np.array(rows)


def headline(offsets: np.ndarray, med: np.ndarray) -> tuple[int, float]:
    """(width in m of the strip where the median height is under 2 m within 60 m of the line, median height beyond 60 m)."""
    strip = offsets[(med < 2) & (np.abs(offsets) < 60)]
    return int(strip.max() - strip.min() + 2), round(float(np.nanmedian(med[np.abs(offsets) > 60])), 1)


def main(out: Path) -> None:
    rec = load_sources("lidar_profile_sources.json")
    seg_id = rec["segment"]
    ll = read_segment(seg_id)
    to_utm = pyproj.Transformer.from_crs(4326, "EPSG:26915", always_xy=True)
    pts = np.array([to_utm.transform(a, b) for a, b in ll])
    mx, my = pts.mean(0)
    bounds = (mx - WINDOW_M, my - WINDOW_M, mx + WINDOW_M, my + WINDOW_M)

    dsm, t_dsm = merged_window(list(items_by_id("3dep-lidar-dsm", rec["dsm_items"]).values()), bounds)
    dtm, t_dtm = merged_window(list(items_by_id("3dep-lidar-dtm-native", rec["dtm_items"]).values()), bounds)
    assert dsm.shape == dtm.shape and t_dsm == t_dtm, "DSM and DTM windows do not line up"
    print(f"DSM {dsm.shape}, {np.isnan(dsm).mean():.1%} empty; DTM {np.isnan(dtm).mean():.1%} empty")

    prof = profile(dsm - dtm, t_dsm, pts)
    med = np.nanmedian(prof, 0)
    np.savez(out / f"lidar_profile_{seg_id}.npz", offsets_m=OFFSETS_M, median_height_m=med, transects=prof)

    strip_w, tree_h = headline(OFFSETS_M, med)
    lines = [f"{prof.shape[0]} transects; strip under 2 m: {strip_w} m wide; median height beyond 60 m: {tree_h} m"]
    lines += [f"{int(o):5d} m  {h:5.1f} m" for o, h in zip(OFFSETS_M[::5], med[::5])]
    (out / f"lidar_profile_{seg_id}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    if (strip_w, tree_h) != EXPECTED:
        raise SystemExit(f"Slide 10 quotes {EXPECTED}; this run gives {(strip_w, tree_h)}")
    print(f"Matches the talk: {EXPECTED}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", help="output folder (default: <project>/outputs/figures/gisday_imagery)")
    main(out_folder(ap.parse_args().out))
