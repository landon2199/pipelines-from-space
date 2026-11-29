"""Colour-infrared aerial photos for the talk's title slide (GIS Day talk, title photos). Rebuilt Nov 27, 2026.

What: 1110 x 1620 pixel colour-infrared photos (NAIP 2022; near-infrared shown as red, red as green, green as blue, so
growing plants are red) of real pipeline corridors, each 3,000 m x 4,378 m on the ground (1 km = 370 pixels):
  title_permian_oilfield_cir.png  A Permian Basin oilfield (Chihuahuan Deserts), a grid of well pads, roads and
                                  pipelines. Left photo of the title slide. Nothing drawn on it.
  title_canyon_cir_lines.png      Canyon country in the Southwestern Tablelands, cleared pipeline strips across red,
                                  plant-covered slopes. Right photo of the title slide. The mapped Railroad
                                  Commission lines are drawn on it as white dashes.
  title_marsh_cir.png             (not on the slide; --sites marsh) a Gulf Coast marsh crossing, nothing drawn.
Each photo is a mosaic of 2022 NAIP tiles, two flight dates for the oilfield (May 18 and Sep 27) and the canyon
(Jul 25 and Aug 5), so a colour seam inside a photo is a date difference, not a land difference.

Sources: USDA NAIP from the Microsoft Planetary Computer (public, no key); the mapped lines from the statewide zones
(common.config.S). The images, view centres and sizes are in sources/title_photos_sources.json. The three places were
chosen by eye from a contact sheet of candidates (a search for river crossings, high relief and crowded oilfields
that is not repeated here); their centres are recorded in that file, which is the choice. After drawing, the script
checks the number of mapped lines in each view against the record.

Two routes (--source):
  pc  Planetary Computer (default; no account). Same images, view and drawing as the first build, but the two services
      resample the 0.6 m images to the 2.7 m picture differently, so the photos agree closely and not pixel for pixel
      (compared Nov 27, 2026: 97% and 98% of pixels differ for the oilfield and canyon photos, mean difference 5.7 and
      7.4 of 255). The pixels are averaged down, which came closest to Earth Engine.
  ee  Google Earth Engine, as the first build (one getThumbURL request per photo, newest-year NAIP mosaic with the
      near-infrared band). EXACT (Nov 27, 2026): both PNGs are identical to the saved ones (0 differing pixels), and
      Earth Engine returns the same NAIP images as the record. Needs the earthengine-api package and an Earth Engine
      account; the Google Cloud project is common.config.EE_PROJECT (environment variable GEOG392_EE_PROJECT).

Outputs (in --out, default <project>/outputs/figures/gisday_imagery/): the PNGs above.

Usage (Planetary Computer only; about 150 MB of reads for the two slide photos):
  python publish/imagery/title_photos.py [--out FOLDER] [--source pc|ee] [--sites oilfield,canyon,marsh]

Needs geopandas, pyproj, rasterio, numpy, pillow, planetary-computer (all in requirements.txt); --source ee also earthengine-api.
"""

import argparse
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pyproj
from PIL import Image, ImageDraw
from rasterio.enums import Resampling

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import config  # noqa: E402
from pc_helpers import ee_naip_thumbnail, load_sources, naip_items, naip_mosaic, out_folder  # noqa: E402

CRS = "EPSG:6579"  # NAD83(2011) / Texas Centric Albers Equal Area, the frame of the project's zones
PW, PH = 1110, 1620
STRETCH = (20, 235)  # near-infrared, red, green values mapped to 0-255 between these
# Output file for each place; the marsh was one of the three candidates and is not on the slide. The three places were
# picked by eye from a contact sheet (their centres are in the sources record).
PANELS = {
    "oilfield": ("title_permian_oilfield_cir.png", False),
    "canyon": ("title_canyon_cir_lines.png", True),
    "marsh": ("title_marsh_cir.png", False),
}
DEFAULT_SITES = ("oilfield", "canyon")
SOURCE = "pc"  # "pc" Planetary Computer (default) or "ee" Earth Engine; set by --source


def photo(rec: dict) -> np.ndarray:
    """The colour-infrared photo (uint8, PH x PW x 3) of one record: from the images named in the record (Planetary
    Computer, default) or from Earth Engine's newest-year mosaic (SOURCE = "ee")."""
    x, y = rec["center_epsg6579"]
    w, h = rec["width_m"], rec["height_m"]
    if SOURCE == "ee":
        a, ids = ee_naip_thumbnail(
            x, y, w / 2, h / 2, PW, PH, CRS, ["N", "R", "G"], STRETCH[0], STRETCH[1], need_nir=True
        )
        print(
            "  Earth Engine NAIP images:",
            "same as the record" if ids == rec["naip_images"] else f"DIFFER from the record: {ids}",
        )
        return a
    lon, lat = rec["center_lonlat"]
    its = naip_items(rec["naip_images"], lon, lat)
    raw = naip_mosaic(
        [its[n] for n in rec["naip_images"]],
        CRS,
        (x - w / 2, y - h / 2, x + w / 2, y + h / 2),
        PW,
        PH,
        bands=(4, 1, 2),
        resampling=Resampling.average,
    )
    lo, hi = STRETCH
    return np.clip((raw.astype("float32") - lo) / (hi - lo) * 255, 0, 255).round().astype("uint8")


def draw_lines(im: Image.Image, rec: dict) -> Image.Image:
    """The mapped lines as white dashes (36 m dash every 60 m), as on the title slide."""
    x0, y0 = rec["center_epsg6579"]
    w, h = rec["width_m"], rec["height_m"]
    sc = im.width / w
    d = ImageDraw.Draw(im)

    def f(cx, cy):
        return ((cx - (x0 - w / 2)) * sc, ((y0 + h / 2) - cy) * sc)

    g = gpd.read_file(
        config.S / f"{rec['ecoregion']}.gpkg", layer="segments", bbox=(x0 - 1600, y0 - 2300, x0 + 1600, y0 + 2300)
    )
    for geom in g.geometry:
        for gg in getattr(geom, "geoms", [geom]):
            length = gg.length
            for t in np.arange(0, length, 60):
                a, b = gg.interpolate(t), gg.interpolate(min(t + 36, length))
                d.line([f(a.x, a.y), f(b.x, b.y)], fill=(255, 255, 255), width=5)
    return im


def lines_in_view(rec: dict) -> int:
    x, y = rec["center_epsg6579"]
    w, h = rec["width_m"], rec["height_m"]
    g = gpd.read_file(
        config.S / f"{rec['ecoregion']}.gpkg", layer="segments", bbox=(x - w / 2, y - h / 2, x + w / 2, y + h / 2)
    )
    return int(g.line_uid.nunique())


def main(out: Path, sites, source: str = "pc") -> None:
    global SOURCE
    SOURCE = source
    rec = load_sources("title_photos_sources.json")
    to_ll = pyproj.Transformer.from_crs(CRS, 4326, always_xy=True)
    bad = []
    for name in sites:
        r = rec[name]
        fname, lines = PANELS[name]
        im = Image.fromarray(photo(r))
        if lines:
            im = draw_lines(im, r)
        im.save(out / fname)
        n = lines_in_view(r)
        lon, lat = to_ll.transform(*r["center_epsg6579"])
        ok = (
            n == r["mapped_lines_in_view"]
            and abs(lon - r["center_lonlat"][0]) < 1e-4
            and abs(lat - r["center_lonlat"][1]) < 1e-4
        )
        print(
            f"{name}: {fname}, NAIP {r['naip_dates']}, {n} mapped lines in view ({'matches' if ok else 'DIFFERS from'} the record)",
            flush=True,
        )
        if not ok:
            bad.append(name)
    if bad:
        raise SystemExit(f"Check against sources/title_photos_sources.json failed for {bad}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", help="output folder (default: <project>/outputs/figures/gisday_imagery)")
    ap.add_argument("--sites", default=",".join(DEFAULT_SITES), help="comma list of: oilfield, canyon, marsh")
    ap.add_argument(
        "--source",
        choices=("pc", "ee"),
        default="pc",
        help="pc = Microsoft Planetary Computer, no account (default); ee = Google Earth Engine, as the first build",
    )
    a = ap.parse_args()
    chosen = [s.strip() for s in a.sites.split(",") if s.strip()]
    if any(s not in PANELS for s in chosen):
        raise SystemExit(f"--sites takes {', '.join(PANELS)}")
    main(out_folder(a.out), chosen, a.source)
