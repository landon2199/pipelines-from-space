"""Shared helpers for the GIS Day imagery scripts in this folder (rebuilt Nov 27, 2026).

What: finding items on the Microsoft Planetary Computer (public STAC catalogue, no key; the planetary_computer
package signs each file address), reading small windows from them, and the default output folder. The four
`sources/*.json` records in this folder hold the item IDs and geometry of the panels; the scripts read their inputs
from there, so a rebuild fetches the same items, not whatever the catalogue returns today.

Used by lidar_profile.py, spill_frames.py, coverage_chips.py and title_photos.py. Nothing here is run by itself.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import planetary_computer
import requests
from rasterio.enums import Resampling
from rasterio.transform import from_bounds
from rasterio.vrt import WarpedVRT

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import config  # noqa: E402

SOURCES = Path(__file__).resolve().parent / "sources"
DEFAULT_OUT = config.P / "outputs" / "figures" / "gisday_imagery"
STAC = "https://planetarycomputer.microsoft.com/api/stac/v1"


def load_sources(name: str) -> dict:
    """One of the records in sources/ (item IDs, geometry and the choices made by eye)."""
    return json.loads((SOURCES / name).read_text(encoding="utf-8"))


def out_folder(arg) -> Path:
    """The output folder (created if needed): the --out argument, or the default under the project folder."""
    out = Path(arg) if arg else DEFAULT_OUT
    out.mkdir(parents=True, exist_ok=True)
    return out


def stac_search(body: dict, tries: int = 4) -> list[dict]:
    """POST a STAC search and return the matching items (as dicts). Retries a few times on network errors."""
    for k in range(tries):
        try:
            r = requests.post(f"{STAC}/search", json=body, timeout=90)
            r.raise_for_status()
            return r.json()["features"]
        except requests.RequestException:
            if k == tries - 1:
                raise
            time.sleep(3 * (k + 1))
    return []


def signed(href: str) -> str:
    """The file address with a short-lived read token (the Planetary Computer's public token service)."""
    return planetary_computer.sign(href)


def items_by_id(collection: str, ids: list[str]) -> dict[str, dict]:
    """Items of `collection` with exactly these IDs. Raises if one is missing."""
    got = {f["id"]: f for f in stac_search({"collections": [collection], "ids": list(ids), "limit": len(ids)})}
    missing = [i for i in ids if i not in got]
    if missing:
        raise SystemExit(f"Not in the {collection} catalogue: {missing}")
    return got


def naip_items(names: list[str], lon: float, lat: float, pad: float = 0.05) -> dict[str, dict]:
    """NAIP items for the quarter-quad names in a record (for example m_3009949_sw_14_060_20220611).

    The catalogue ID is the name with a state prefix ("tx_") and sometimes a processing date on the end, so the
    match is on the name. `lon`, `lat` is any point inside the area; `pad` is a search box in degrees around it.
    """
    feats = stac_search({"collections": ["naip"], "bbox": [lon - pad, lat - pad, lon + pad, lat + pad], "limit": 500})
    out = {}
    for name in names:
        hit = [f for f in feats if f["id"] == f"tx_{name}" or f["id"].startswith(f"tx_{name}_")]
        if not hit:
            raise SystemExit(f"NAIP image {name} is not in the Planetary Computer catalogue near {lon}, {lat}")
        out[name] = hit[0]
    return out


def naip_mosaic(
    items: list[dict], crs: str, bounds: tuple, width: int, height: int, bands, resampling=Resampling.nearest
):
    """NAIP images painted onto one grid, later items on top (the order of the record).

    `bounds` = (west, south, east, north) in `crs`; the grid is width x height pixels over those bounds. `bands` are
    1-based band numbers of the NAIP file (1 red, 2 green, 3 blue, 4 near-infrared). Only the needed windows are
    read from the cloud-optimised files. Returns a uint8 array (height, width, len(bands)); 0 where no image covers.
    """
    import rasterio

    transform = from_bounds(*bounds, width, height)
    out = np.zeros((height, width, len(bands)), dtype="uint8")
    for it in items:
        with rasterio.open(signed(it["assets"]["image"]["href"])) as src:
            with WarpedVRT(
                src, crs=crs, transform=transform, width=width, height=height, resampling=resampling, add_alpha=True
            ) as vrt:
                a = vrt.read([*bands, vrt.count])
        inside = a[-1] > 0
        out[inside] = np.moveaxis(a[:-1], 0, -1)[inside]
    return out


def font(size: int):
    """A serif font for labels: Times New Roman if the computer has it, a similar one, or Pillow's default."""
    from PIL import ImageFont

    for name in ("times.ttf", "Times New Roman.ttf", "LiberationSerif-Regular.ttf", "DejaVuSerif.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size)


def ee_init():
    """Sign in to Google Earth Engine for the `--source ee` route and return the `ee` module.

    Needs the earthengine-api package and an Earth Engine account that has run `earthengine authenticate`. The Google
    Cloud project is common.config.EE_PROJECT (environment variable GEOG392_EE_PROJECT). Only small interactive calls
    (computePixels, getThumbURL) are made, never export jobs.
    """
    import ee

    ee.Initialize(project=config.EE_PROJECT)
    return ee


def ee_naip_thumbnail(x, y, hw, hh, width, height, crs, bands, vmin, vmax, need_nir=False):
    """The newest-year NAIP mosaic over a rectangle, as an 8-bit picture from Earth Engine (the first build's route).

    The rectangle is x +- hw, y +- hh in `crs`; the picture is width x height pixels (one getThumbURL request).
    `bands` are NAIP band names (R, G, B, N), `vmin` and `vmax` the display stretch. `need_nir` keeps only images that
    have the near-infrared band. Returns (array height x width x 3, list of the NAIP image IDs used).
    """
    import io

    from PIL import Image

    ee = ee_init()
    reg = ee.Geometry.Rectangle([x - hw, y - hh, x + hw, y + hh], crs, False)
    col = ee.ImageCollection("USDA/NAIP/DOQQ").filterBounds(reg)
    if need_nir:
        col = col.filter(ee.Filter.listContains("system:band_names", "N"))
    yr = ee.Date(col.aggregate_max("system:time_start")).get("year")
    c = col.filter(ee.Filter.calendarRange(yr, yr, "year"))
    ids = c.aggregate_array("system:index").getInfo()
    url = (
        c.mosaic()
        .select(bands)
        .getThumbURL(
            {"region": reg, "dimensions": f"{width}x{height}", "crs": crs, "format": "png", "min": vmin, "max": vmax}
        )
    )
    r = requests.get(url, timeout=300)
    r.raise_for_status()
    return np.asarray(Image.open(io.BytesIO(r.content)).convert("RGB")), ids
