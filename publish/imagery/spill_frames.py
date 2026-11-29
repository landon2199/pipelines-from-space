"""Colour-infrared frames of one reported spill site, before and after (GIS Day talk, spill panel). Rebuilt Nov 27, 2026.

What: eight 600 m x 600 m squares centred on the spill report S067 (PHMSA, reported 2019-07-30, Southern Texas
Plains), drawn in colour infrared (near-infrared as red, red as green, green as blue: growing plants look red, bare
or cleared ground looks pale):
  - NAIP aerial photos of 2018-06-23 and 2022-06-06 (1 m pixels)
  - Sentinel-2 median images (10 m pixels, drawn as square pixels) for Mar-May 2019, Jun-Jul 2019, Sep-Oct 2019,
    Mar-May 2020, Mar-May 2021 and Mar-May 2022. The talk's slide shows 2019 Jun-Jul, 2019 Sep-Oct, 2020 and 2021;
    the Mar-May 2019 and 2022 frames were made the same way but are not on the slide.
Each Sentinel-2 frame is the per-pixel median of all the listed images of the window, after dropping pixels the scene
classification marks as saturated, cloud shadow, cloud (medium or high probability) or cirrus.

Sources: USDA NAIP and Copernicus Sentinel-2 level-2A from the Microsoft Planetary Computer (public, no key). The
exact images are listed in sources/s067_sources.json: NAIP names, and Sentinel-2 images as <sensing time>_<datatake
time>_<tile>. The spill's longitude, latitude and the 600 m box (upper-left corner in UTM zone 14N, rounded to 10 m)
are in the same record. No number is derived from these frames; they are pictures.

Two routes (--source):
  pc  Planetary Computer (default; no account). NAIP frames are identical to the first build; the Sentinel-2 frames
      are not (compared Nov 27, 2026: the .npy arrays differ in every pixel, mean 22 to 160 digital numbers; the
      PNGs differ in 99.4 to 99.9% of pixels, mean 2.7 to 9.2 of 255). The first build read Sentinel-2 from Earth
      Engine, whose images for these dates are the 2023 reprocessing (processing baseline 05.00 or 05.10); the
      catalogue holds that version for only a minority of them and an older one (02.12, 04.00) for the rest. This
      route takes the newest baseline available and removes the +1000 offset of baseline 4.00 and later (the same
      harmonisation Earth Engine applies). Checked on single images: where the catalogue has Earth Engine's baseline,
      every pixel is identical, so the differences come from the changed source version, not from reading or masking.
  ee  Google Earth Engine, as the first build. EXACT (Nov 27, 2026): all six Sentinel-2 .npy, both NAIP .npy and all
      eight PNGs are identical to the saved ones (0 differing pixels), and the image lists equal the record. Needs the
      earthengine-api package and an Earth Engine account (`earthengine authenticate`); the Google Cloud project is
      common.config.EE_PROJECT (environment variable GEOG392_EE_PROJECT). Fourteen small computePixels requests, no
      export jobs.

Outputs (in --out, default <project>/outputs/figures/gisday_imagery/):
  naip_2018.npy, naip_2022.npy            uint8 (600, 600, 3): near-infrared, red, green
  s2_<window>.npy                         float32 (60, 60, 3): B8, B4, B3 as digital numbers (divide by 10,000)
  S067_<name>.png                         the eight 480 x 480 frames
  spill_frames_items.json                 the catalogue item that was read for every image

Usage (the default route reads about 100 MB from the Planetary Computer, a few minutes):
  python publish/imagery/spill_frames.py [--out FOLDER] [--source pc|ee]

Needs rasterio, numpy, pillow, planetary-computer, requests (all in requirements.txt); --source ee also earthengine-api.
"""

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image
from rasterio.enums import Resampling
from rasterio.windows import from_bounds

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pc_helpers import ee_init, load_sources, naip_items, naip_mosaic, out_folder, signed, stac_search  # noqa: E402

PX = 480  # side of each output frame, in pixels
DROP_SCL = (1, 3, 8, 9, 10)  # scene classification: saturated, cloud shadow, cloud medium, cloud high, cirrus
# Frames of the Sentinel-2 windows that use the second stretch (made after looking at the first): the four on the slide.
SECOND_STRETCH = ("s2_2019_june", "s2_2019_fall", "s2_2020_spring", "s2_2021_spring")
# Earth Engine route: the date windows the first build used for the Sentinel-2 medians (end date excluded) and the
# NAIP years. Cloudy images (scene cloud percentage 40 or more) were left out before the median.
S2_WINDOWS = {
    "s2_2019_spring": ("2019-03-01", "2019-05-31"),
    "s2_2019_june": ("2019-06-01", "2019-07-25"),
    "s2_2019_fall": ("2019-09-01", "2019-10-31"),
    "s2_2020_spring": ("2020-03-01", "2020-05-31"),
    "s2_2021_spring": ("2021-03-01", "2021-05-31"),
    "s2_2022_spring": ("2022-03-01", "2022-05-31"),
}
NAIP_YEARS = {"naip_2018": 2018, "naip_2022": 2022}


def baseline_of(item: dict) -> float:
    return float(item["properties"]["s2:processing_baseline"])


def s2_items(ids: list[str], lon: float, lat: float) -> list[dict]:
    """The catalogue item for each Sentinel-2 image of the record (newest processing baseline when there are several)."""
    keys = [(i.split("_")[0], i.rsplit("_", 1)[1]) for i in ids]  # (sensing time, tile)
    days = sorted({datetime.strptime(k[0][:8], "%Y%m%d") for k in keys})
    body = {
        "collections": ["sentinel-2-l2a"],
        "intersects": {"type": "Point", "coordinates": [lon, lat]},
        "datetime": f"{(days[0] - timedelta(days=1)):%Y-%m-%d}T00:00:00Z/{(days[-1] + timedelta(days=1)):%Y-%m-%d}T23:59:59Z",
        "limit": 500,
    }
    feats = stac_search(body)
    picked = []
    for sens, tile in keys:
        hit = [f for f in feats if f["id"].split("_")[2] == sens and f["id"].split("_")[4] == tile]
        if not hit:
            raise SystemExit(f"Sentinel-2 image {sens}_{tile} is not in the Planetary Computer catalogue")
        picked.append(max(hit, key=lambda f: (baseline_of(f), f["id"].rsplit("_", 1)[1])))
    return picked


def read_s2(item: dict, x0: float, y0: float, box_m: int) -> np.ndarray:
    """B8, B4, B3 (as float32, offset removed) and the scene-classification mask of one image: (60, 60, 4)."""
    n = box_m // 10
    bounds = (x0, y0 - box_m, x0 + box_m, y0)
    layers = []
    for key in ("B08", "B04", "B03", "SCL"):
        with rasterio.open(signed(item["assets"][key]["href"])) as ds:
            if ds.crs.to_epsg() != 32614:
                raise SystemExit(f"{item['id']} is not in UTM zone 14N")
            win = from_bounds(*bounds, ds.transform)
            layers.append(
                ds.read(1, window=win, out_shape=(n, n), boundless=True, fill_value=0, resampling=Resampling.nearest)
            )
    return np.stack(layers, -1).astype("float32")


def s2_median(items: list[dict], x0: float, y0: float, box_m: int) -> np.ndarray:
    """Per-pixel median of the masked images, float32 (60, 60, 3): B8, B4, B3."""
    with ThreadPoolExecutor(8) as pool:
        stack = list(pool.map(lambda it: read_s2(it, x0, y0, box_m), items))
    frames = []
    for it, a in zip(items, stack):
        bands, scl = a[..., :3], a[..., 3]
        valid = ~np.isin(scl, DROP_SCL) & (bands > 0).all(-1)
        if baseline_of(it) >= 4.0:
            bands = np.maximum(bands - 1000, 1)  # harmonise: remove the offset of processing baseline 04.00 and later
        frames.append(np.where(valid[..., None], bands, np.nan))
    with np.errstate(all="ignore"):
        return np.nanmedian(np.stack(frames), 0).astype("float32")


def stretch(frames: dict) -> dict:
    """One shared stretch per sensor: 2nd to 98th percentile of each band over all frames, then 0-1."""
    allv = np.concatenate([a.reshape(-1, 3) for a in frames.values()])
    lo, hi = np.nanpercentile(allv, 2, 0), np.nanpercentile(allv, 98, 0)
    return {k: np.clip((a - lo) / (hi - lo), 0, 1) for k, a in frames.items()}


def second_stretch(frames: dict) -> dict:
    """The Sentinel-2 stretch of the four slide frames: shared over them, near-infrared weighted so plants read red."""
    allv = np.concatenate([a.reshape(-1, 3) for a in frames.values()])
    lo, hi = np.percentile(allv, 1, 0), np.percentile(allv, 99.5, 0)
    lo[0] = lo[0] - 0.02
    hi[1:] = hi[1:] * 1.15
    gamma = np.array([0.8, 1.1, 1.1])
    return {k: np.clip((a - lo) / (hi - lo), 0, 1) ** gamma for k, a in frames.items()}


def save_png(v: np.ndarray, path: Path, nearest: bool) -> None:
    img = Image.fromarray(v.astype("uint8"))
    img.resize((PX, PX), Image.NEAREST if nearest else Image.LANCZOS).save(path)


def fetch_pc(rec: dict) -> tuple[dict, dict, dict]:
    """Planetary Computer route: (NAIP arrays, Sentinel-2 arrays, items used)."""
    lon, lat, box = rec["lon"], rec["lat"], rec["box_m"]
    x0, y0 = rec["utm14_ul"]
    used, naip, s2 = {}, {}, {}
    # NAIP: one image per flight covers the whole box, so a plain window read is the frame.
    for tag, names in rec["images"].items():
        if not tag.startswith("naip"):
            continue
        its = naip_items(names, lon, lat)
        used[tag] = [its[n]["id"] for n in names]
        naip[tag] = naip_mosaic(
            [its[n] for n in names], "EPSG:32614", (x0, y0 - box, x0 + box, y0), box, box, bands=(4, 1, 2)
        )
        print(tag, used[tag], flush=True)
    # Sentinel-2: median of the listed images, near-infrared / red / green.
    for tag, ids in rec["images"].items():
        if not tag.startswith("s2"):
            continue
        its = s2_items(ids, lon, lat)
        used[tag] = [f"{it['id']} (baseline {it['properties']['s2:processing_baseline']})" for it in its]
        s2[tag] = s2_median(its, x0, y0, box)
        older = sum(baseline_of(it) < 5.0 for it in its)
        print(tag, len(its), f"images; {older} only in an older processing than the first build's 05.xx", flush=True)
    return naip, s2, used


def fetch_ee(rec: dict) -> tuple[dict, dict, dict]:
    """Earth Engine route (how the first build did it): (NAIP arrays, Sentinel-2 arrays, image IDs used).

    Reads the 600 m box on a fixed UTM 14N grid with computePixels (one small request per frame): NAIP USDA/NAIP/DOQQ
    mosaic of the year, bands N, R, G at 1 m; Sentinel-2 COPERNICUS/S2_SR_HARMONIZED median of the cloud-masked images
    of the window, bands B8, B4, B3 at 10 m. The image IDs Earth Engine returns are compared with the record.
    """
    ee = ee_init()
    lon, lat, box = rec["lon"], rec["lat"], rec["box_m"]
    x0, y0 = rec["utm14_ul"]
    pt = ee.Geometry.Point([lon, lat])

    def pixels(img, scale, n, bands):
        grid = {
            "dimensions": {"width": n, "height": n},
            "affineTransform": {
                "scaleX": scale,
                "shearX": 0,
                "translateX": x0,
                "shearY": 0,
                "scaleY": -scale,
                "translateY": y0,
            },
            "crsCode": "EPSG:32614",
        }
        arr = ee.data.computePixels({"expression": img.select(bands), "fileFormat": "NUMPY_NDARRAY", "grid": grid})
        return np.stack([arr[k] for k in bands], -1)

    used, naip, s2 = {}, {}, {}
    naip_col = ee.ImageCollection("USDA/NAIP/DOQQ").filterBounds(pt)
    for tag, year in NAIP_YEARS.items():
        c = naip_col.filterDate(f"{year}-01-01", f"{year}-12-31")
        used[tag] = c.aggregate_array("system:index").getInfo()
        naip[tag] = pixels(c.mosaic(), 1, box, ["N", "R", "G"])
        print(
            tag,
            used[tag],
            "(same as the record)" if used[tag] == rec["images"][tag] else "(DIFFERS from the record)",
            flush=True,
        )

    def mask(i):
        scl = i.select("SCL")
        return i.updateMask(scl.neq(3).And(scl.neq(8)).And(scl.neq(9)).And(scl.neq(10)).And(scl.neq(1)))

    s2_col = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(pt)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 40))
    )
    for tag, (a, b) in S2_WINDOWS.items():
        c = s2_col.filterDate(a, b).map(mask)
        used[tag] = c.aggregate_array("system:index").getInfo()
        s2[tag] = pixels(c.median(), 10, box // 10, ["B8", "B4", "B3"]).astype("float32")
        print(
            tag,
            len(used[tag]),
            "images",
            "(same as the record)" if used[tag] == rec["images"][tag] else "(DIFFERS from the record)",
            flush=True,
        )
    return naip, s2, used


def main(out: Path, source: str = "pc") -> None:
    rec = load_sources("s067_sources.json")
    naip_raw, s2, used = (fetch_ee if source == "ee" else fetch_pc)(rec)
    for tag, a in {**naip_raw, **s2}.items():
        np.save(out / f"{tag}.npy", a)
    naip = {k: a.astype(float) for k, a in naip_raw.items()}
    (out / "spill_frames_items.json").write_text(json.dumps(used, indent=1), encoding="utf-8")

    # Pictures. Reflectance = digital number / 10,000. First stretch for every frame, then the four slide frames
    # are redrawn with the second stretch (as in the first build).
    reflect = {k: np.nan_to_num(a) / 10000.0 for k, a in s2.items()}
    for k, a in {**stretch(reflect), **stretch(naip)}.items():
        save_png(np.nan_to_num(a) ** 0.9 * 255, out / f"S067_{k}.png", nearest=k.startswith("s2"))
    redo = second_stretch({k: reflect[k] for k in SECOND_STRETCH})
    for k, v in redo.items():
        save_png(v * 255, out / f"S067_{k}.png", nearest=True)
    print("wrote", len(list(out.glob("S067_*.png"))), "frames to", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", help="output folder (default: <project>/outputs/figures/gisday_imagery)")
    ap.add_argument(
        "--source",
        choices=("pc", "ee"),
        default="pc",
        help="pc = Microsoft Planetary Computer, no account (default); ee = Google Earth Engine, as the first build",
    )
    a = ap.parse_args()
    main(out_folder(a.out), a.source)
