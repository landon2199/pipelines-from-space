"""Width check, ArcGIS Pro version: a measuring kit per booklet, the same strips as the PDF booklets.

Oct 12: offer a professional, standardized option beside the booklets (reading the printed scale by eye).
Each teammate gets a folder with an ArcGIS Pro project and a file geodatabase holding, for every strip in their
booklet (same W ids, same order):
  - the NAIP photo, the strip's own chip clipped to a 300 m x 300 m north-up window around the measuring spot;
  - a fixed transect: a 240 m line across the mapped pipeline at the segment's midpoint, exactly where the booklet's
    triangles and scale are (ground point = midpoint + reading x ruler_plus_unit, from the key);
  - the mapped pipeline; an empty "edges" point layer; and answer fields on each transect (Strip, Sure, Notes) with
    dropdown domains.
They click the strip's two edges on the transect (snapping to it); width_kit_results.py turns the points into the
same left edge / right edge / width readings as the answer sheets (+ = left of the line's digitized direction).

This script (project venv) writes the photos and a staging GeoPackage; width_kit_arcpy.py (ArcGIS Pro's Python,
called at the end) builds the geodatabases and projects.
Writes outputs/checks/width_check/ArcGIS Pro kit/Booklet A1 (A2, A3)/ and _staging/width_kit.gpkg.
Usage: python geoai/width_kit.py
"""

import subprocess
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import shapely
from rasterio.windows import from_bounds

sys.path.insert(0, str(Path(__file__).resolve().parent))
import width_check as wc  # noqa: E402

KIT = wc.OUT / "ArcGIS Pro kit"
STAGE = KIT / "_staging" / "width_kit.gpkg"
HALF_PHOTO = 150.0  # photo window: 300 m x 300 m around the measuring spot
HALF_TRANSECT = 120.0  # the booklet's scale runs -120 .. +120 m
CRS = "EPSG:6579"
ARCPY = Path(r"C:\Program Files\ArcGIS\Pro\bin\Python\envs\arcgispro-py3\python.exe")


def clip(chip: Path, x: float, y: float, out: Path):
    """The chip's pixels in a north-up square around (x, y), as a small GeoTIFF (EPSG:6579, native NAIP pixels)."""
    with rasterio.open(chip) as src:
        win = from_bounds(x - HALF_PHOTO, y - HALF_PHOTO, x + HALF_PHOTO, y + HALF_PHOTO, src.transform)
        win = win.round_offsets().round_lengths()
        data = src.read(window=win, boundless=True, fill_value=0)
        meta = src.meta | {
            "driver": "GTiff",
            "width": win.width,
            "height": win.height,
            "transform": src.window_transform(win),
            "compress": "lzw",
            "count": data.shape[0],
        }
    out.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(out, "w", **meta) as dst:
        dst.write(data)


def main():
    key = pd.read_csv(wc.KEY)
    _, lines = wc.load_strips()
    root = wc.P
    transects, pipes = [], []
    for r in key.itertuples():
        m = np.array([r.mid_x_6579, r.mid_y_6579])
        u = np.array([r.ruler_plus_unit_x, r.ruler_plus_unit_y])
        a, b = m - HALF_TRANSECT * u, m + HALF_TRANSECT * u  # a = reading -120, b = reading +120
        positions = dict(p.split(":") for p in r.booklet_positions.replace(" ", "").split(";"))
        for booklet, pos in positions.items():
            transects.append(
                {
                    "W_id": r.W_id,
                    "booklet": booklet,
                    "photo_no": int(pos),
                    "shared": bool(r.shared),
                    "geometry": shapely.LineString([a, b]),
                }
            )
            clip(root / r.chip, *m, KIT / f"Booklet {booklet}" / "photos" / f"{r.W_id}.tif")
        box = shapely.box(m[0] - HALF_PHOTO, m[1] - HALF_PHOTO, m[0] + HALF_PHOTO, m[1] + HALF_PHOTO)
        pipes.append({"W_id": r.W_id, "segment_id": r.segment_id, "geometry": lines[r.segment_id].intersection(box)})
        print(f"  {r.W_id}", end="\r", flush=True)
    STAGE.parent.mkdir(parents=True, exist_ok=True)
    gpd.GeoDataFrame(transects, crs=CRS).to_file(STAGE, layer="transects", driver="GPKG")
    gpd.GeoDataFrame(pipes, crs=CRS).to_file(STAGE, layer="pipelines", driver="GPKG")
    print(f"\nwrote {len(transects)} transects and {len(key)} photo windows; building the ArcGIS Pro projects")
    subprocess.run([str(ARCPY), str(Path(__file__).with_name("width_kit_arcpy.py")), str(KIT), str(STAGE)], check=True)


if __name__ == "__main__":
    from common.config import retired

    retired(
        "geoai/width_kit.py",
        "The width check is closed (Nov 8): the cleared-strip figure (about 9%) it calibrated is no longer used, and its files were taken out of the shared folder on Nov 14.",
        "nothing replaces it; the headline is per km of corridor ground (analysis/ecoregion_bootstrap.py --corridor)",
    )
    main()
