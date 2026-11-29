"""S127 before/after NAIP pair for the StoryMap swipe (§2 slide 2). 2026-11-18.

Env: geog392-geoai (miniforge3). Light job: two ~1.2 km chips from USGS NAIP on Planetary Computer (public).
  <geog392-geoai env>/python naip_swipe.py [--list]
  ... naip_swipe.py --segments id1,id2,...   (v4 opening-example candidates: NAIP chip + 19-spring chart each)
  ... naip_swipe.py --opener <segment_id> [--suffix S] [--naip-year YYYY]
      (v4 opening swipe: NAIP photo / Sentinel-2 spring NDVI, same wide 16:9 view; the newest NAIP flight unless
      --naip-year picks one. The StoryMap's pair: --opener 339-000641-35-1-2 --suffix _wide2022 --naip-year 2022)
Picks the last NAIP flight before the spill (2014-04-15) and the first one after it, warps both to the same
1 m UTM grid around the middle of s127_line.gpkg (1 km of line 109-000536 centred on S127), draws the mapped
line (dashed) and a 40 m ring at the spill point, and writes JPEGs to figures/ (small, for ArcGIS storage).
"""

import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import planetary_computer as pc
import pystac_client
import rasterio
from PIL import Image, ImageDraw, ImageFont
from rasterio.warp import Resampling, reproject, transform_bounds
from rasterio.transform import from_origin

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import config  # noqa: E402

HERE = config.PUBLISH / "storymap_2026"
RES = config.R
SPILL = "2014-04-15"
HALF = 600  # m, half the chip width
PX = 1200  # output pixels (1 m)
SPRINGS = [f"L{y}" for y in range(2008, 2018)] + [f"S{y}" for y in range(2018, 2027)]  # the census's 19 springs


def candidates(ids, half=700):
    """v4 opening-example candidates (2026-11-19): for each 1 km segment, the newest NAIP chip with the segment
    (dashed white), its 0-50 m ring (yellow) and every other mapped line nearby (thin cyan), beside its
    19-spring gap chart (census: gap / comparison ring, per spring). Writes candidates/<id>.jpg and a sheet."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    out_dir = HERE / "candidates"
    out_dir.mkdir(parents=True, exist_ok=True)
    seg = gpd.read_parquet(
        RES / "wall_to_wall_2026" / "segments.parquet",
        filters=[("segment_id", "in", ids)],
        columns=[
            "segment_id",
            "line_uid",
            "commodity",
            "service",
            "diameter_in",
            "status",
            "location_accuracy",
            "geometry",
        ],
    )
    sp = pd.read_parquet(
        RES / "every_pipeline_record" / "segment_spring.parquet", filters=[("segment_id", "in", ids)]
    ).set_index("segment_id")
    cat = pystac_client.Client.open("https://planetarycomputer.microsoft.com/api/stac/v1", modifier=pc.sign_inplace)
    tiles, rows = [], []
    for sid in ids:
        s = seg[seg.segment_id == sid]
        utm = s.estimate_utm_crs()
        su = s.to_crs(utm)
        mid = su.geometry.iloc[0].interpolate(0.5, normalized=True)
        bb = (mid.x - half, mid.y - half, mid.x + half, mid.y + half)
        bbox_ll = transform_bounds(utm, "EPSG:4326", *bb)
        near = gpd.read_parquet(
            RES / "wall_to_wall_2026" / "segments.parquet", bbox=bbox_ll, columns=["segment_id", "geometry"]
        ).to_crs(utm)
        found = sorted(cat.search(collections=["naip"], bbox=bbox_ll).items(), key=lambda i: i.datetime)
        item = found[-1]
        px = py = 2 * half  # square chip
        t = from_origin(bb[0], bb[3], 1, 1)
        arr = np.zeros((3, py, px), dtype=np.uint8)
        for it in [i for i in found if i.datetime.year == item.datetime.year][::-1]:  # mosaic tiles of that flight
            tmp = np.zeros_like(arr)
            with rasterio.open(it.assets["image"].href) as src:
                for b in range(3):
                    reproject(
                        rasterio.band(src, b + 1),
                        tmp[b],
                        dst_transform=t,
                        dst_crs=utm,
                        src_nodata=0,
                        dst_nodata=0,
                        resampling=Resampling.bilinear,
                    )
            empty = arr.sum(axis=0) == 0
            arr[:, empty] = tmp[:, empty]
            if not (arr.sum(axis=0) == 0).any():
                break
        im = Image.fromarray(np.moveaxis(arr, 0, -1))
        d = ImageDraw.Draw(im)
        tp = lambda x, y: (x - bb[0], bb[3] - y)
        for g in near.geometry[near.segment_id != sid]:
            for part in getattr(g, "geoms", [g]):
                d.line([tp(*c) for c in part.coords], fill=(0, 220, 255), width=1)
        ring = su.geometry.iloc[0].buffer(50)
        d.line([tp(*c) for c in ring.exterior.coords], fill=(255, 214, 0), width=2)
        pts = [tp(*c) for c in su.geometry.iloc[0].coords]
        line_pts = su.geometry.iloc[0].segmentize(10)
        lp = [tp(*c) for c in line_pts.coords]
        for k in range(0, len(lp) - 1, 2):
            d.line([lp[k], lp[k + 1]], fill=(255, 255, 255), width=2)
        r = sp.loc[sid]
        gaps = np.array([r[c] / r[c + "_comp"] * 100 for c in SPRINGS])
        fig, ax = plt.subplots(figsize=(7, 7), dpi=100)
        cols = ["#8c6d4f"] * 10 + ["#c0392b"] * 9
        ax.bar(range(2008, 2027), gaps, color=cols)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_ylim(min(gaps.min() * 1.15, -5), 5)
        ax.set_ylabel("0-50 m ring vs comparison ring (% of comparison NDVI)")
        ax.set_title(
            f"{sid}: less green in {int((gaps < 0).sum())} of 19 springs\n"
            f"median {np.median(gaps):.1f}%, smallest gap {gaps.max():.1f}%  (brown Landsat, red Sentinel-2)",
            fontsize=10,
        )
        fig.tight_layout()
        cp = out_dir / f"_{sid}_chart.png"
        fig.savefig(cp)
        plt.close(fig)
        chart = Image.open(cp).convert("RGB").resize((px, px))
        cp.unlink()
        tile = Image.new("RGB", (2 * px, px + 60), (250, 249, 246))
        tile.paste(im, (0, 60))
        tile.paste(chart, (px, 60))
        info = s.iloc[0]
        txt = (
            f"{sid}  |  {info.commodity} {info.service}, {info.diameter_in:g} in, {info.status}, "
            f"mapped to {info.location_accuracy}  |  NAIP {item.datetime:%b %Y}  |  yellow = 0-50 m ring, "
            f"cyan = other mapped lines  |  {mid.y:.0f} N {mid.x:.0f} E ({utm.to_string()})"
        )
        ImageDraw.Draw(tile).text((20, 14), txt, font=ImageFont.truetype("segoeui.ttf", 26), fill=(28, 25, 23))
        p = out_dir / f"{sid}.jpg"
        tile.save(p, quality=85)
        tiles.append(tile.resize((tile.width // 2, tile.height // 2)))
        rows.append(
            (
                sid,
                item.datetime.date(),
                round(float(np.median(gaps)), 1),
                round(float(gaps.max()), 1),
                int((gaps < 0).sum()),
                len(near) - 1,
            )
        )
        print(*rows[-1], p.name, round(p.stat().st_size / 1e3), "KB")
    sheet = Image.new("RGB", (tiles[0].width, sum(t.height for t in tiles)), (255, 255, 255))
    y = 0
    for t_ in tiles:
        sheet.paste(t_, (0, y))
        y += t_.height
    sheet.save(out_dir / f"candidates_sheet_{ids[0][:3]}.jpg", quality=80)


def opener(sid, spring=2026, half=700, half_w=1244, naip_year=None):
    # RR-12 (2026-11-21): wide 16:9 view (2,488 x 1,400 m, 1 m pixels) so the swipe fills StoryMaps' wide frame on
    # phone and desktop; the 1 km strip stays whole (it runs north-south). Corner labels, cased lines, clearer legend.
    """v4 opening swipe (2026-11-19): the same 1.4 km square twice, newest NAIP photo and that spring's Sentinel-2
    greenness (NDVI, median of cloud-free scenes 1 March to 30 April, the census's spring window, 10 m pixels shown
    as they are). Segment dashed white, 0-50 m ring yellow on both. Writes figures/opener_naip.jpg and
    figures/opener_ndvi.jpg."""
    from matplotlib import colormaps

    seg = gpd.read_parquet(
        RES / "wall_to_wall_2026" / "segments.parquet",
        filters=[("segment_id", "==", sid)],
        columns=["segment_id", "geometry"],
    )
    utm = seg.estimate_utm_crs()
    g = seg.to_crs(utm).geometry.iloc[0]
    mid = g.interpolate(0.5, normalized=True)
    bb = (mid.x - half_w, mid.y - half, mid.x + half_w, mid.y + half)
    bbox_ll = transform_bounds(utm, "EPSG:4326", *bb)
    cat = pystac_client.Client.open("https://planetarycomputer.microsoft.com/api/stac/v1", modifier=pc.sign_inplace)
    px, py = 2 * half_w, 2 * half
    # NAIP: newest flight, tiles mosaicked
    found = sorted(cat.search(collections=["naip"], bbox=bbox_ll).items(), key=lambda i: i.datetime)
    if naip_year:  # the newest flight changes with what Planetary Computer serves; --naip-year pins one
        found = [i for i in found if i.datetime.year == naip_year]
    naip_item = found[-1]
    arr = np.zeros((3, py, px), dtype=np.uint8)
    for it in [i for i in found if i.datetime.year == naip_item.datetime.year][::-1]:
        tmp = np.zeros_like(arr)
        with rasterio.open(it.assets["image"].href) as src:
            for b in range(3):
                reproject(
                    rasterio.band(src, b + 1),
                    tmp[b],
                    dst_transform=from_origin(bb[0], bb[3], 1, 1),
                    dst_crs=utm,
                    src_nodata=0,
                    dst_nodata=0,
                    resampling=Resampling.bilinear,
                )
        empty = arr.sum(axis=0) == 0
        arr[:, empty] = tmp[:, empty]
    naip = Image.fromarray(np.moveaxis(arr, 0, -1))
    # Sentinel-2 L2A spring median NDVI on a 10 m grid
    n10, m10 = py // 10, -(-px // 10)
    t10 = from_origin(bb[0], bb[3], 10, 10)
    s2 = list(
        cat.search(
            collections=["sentinel-2-l2a"],
            bbox=bbox_ll,
            datetime=f"{spring}-03-01/{spring}-04-30",
            query={"eo:cloud_cover": {"lt": 60}},
        ).items()
    )
    stack = []
    for it in s2:
        bands = {}
        for name, rs in (("B04", Resampling.bilinear), ("B08", Resampling.bilinear), ("SCL", Resampling.nearest)):
            out = np.zeros((n10, m10), dtype=np.float32)
            with rasterio.open(it.assets[name].href) as src:
                reproject(rasterio.band(src, 1), out, dst_transform=t10, dst_crs=utm, resampling=rs)
            bands[name] = out
        off = 1000 if str(it.properties.get("s2:processing_baseline", "0")) >= "04.00" else 0
        red, nir = bands["B04"] - off, bands["B08"] - off
        ok = np.isin(bands["SCL"], [4, 5, 6, 7]) & (red + nir > 0)
        nd = np.where(ok, (nir - red) / np.where(red + nir == 0, 1, red + nir), np.nan)
        if np.isfinite(nd).mean() > 0.5:
            stack.append(nd)
    ndvi = np.nanmedian(np.stack(stack), axis=0)
    lo, hi = 0.2, 0.9
    rgb = (colormaps["BrBG"](np.clip((ndvi - lo) / (hi - lo), 0, 1))[..., :3] * 255).astype(np.uint8)
    rgb[~np.isfinite(ndvi)] = (205, 200, 193)  # no clear pixel in any scene: light grey, not black (RR-12)
    ndvi_im = Image.fromarray(rgb).resize((m10 * 10, py), Image.NEAREST).crop((0, 0, px, py))
    ring_px = g.buffer(50)
    tp = lambda x, y: (x - bb[0], bb[3] - y)
    lp = [tp(*c) for c in g.segmentize(10).coords]
    font = ImageFont.truetype("segoeuib.ttf", 64)
    font2 = ImageFont.truetype("segoeui.ttf", 56)
    sf = ImageFont.truetype("segoeui.ttf", 46)
    labels = {
        "naip": ("Aerial photo (NAIP)", f"{naip_item.datetime:%B %Y}"),
        "ndvi": ("Greenness (Sentinel-2)", f"spring {spring}"),
    }
    dark, cream = (28, 25, 23), (250, 249, 246)
    ring = [tp(*c) for c in ring_px.exterior.coords]
    for tag, im in (("naip", naip), ("ndvi", ndvi_im)):
        d = ImageDraw.Draw(im)
        d.line(ring, fill=dark, width=11)  # casing
        d.line(ring, fill=(255, 212, 0), width=5)
        for k in range(0, len(lp) - 1, 2):
            d.line([lp[k], lp[k + 1]], fill=dark, width=11)
        for k in range(0, len(lp) - 1, 2):
            d.line([lp[k], lp[k + 1]], fill=(255, 255, 255), width=5)
        # pill label beside the ring, upper part, on the left of the strip
        rx = min(x for x, _ in ring)
        ry = min(y for _, y in ring)
        pill = "50 m measured strip"
        pw = d.textlength(pill, font=sf)
        px0, py0 = rx - pw - 70, ry + 0.06 * py
        d.rounded_rectangle([px0 - 18, py0 - 8, px0 + pw + 18, py0 + 60], radius=30, fill=dark)
        d.text((px0, py0), pill, font=sf, fill=(255, 212, 0))
        d.line([(px0 + pw + 18, py0 + 26), (rx - 6, py0 + 26)], fill=(255, 212, 0), width=4)
        # corner label, two lines: NAIP top-left, Sentinel-2 top-right
        l1, l2 = labels[tag]
        w = max(d.textlength(l1, font=font), d.textlength(l2, font=font2))
        x = 60 if tag == "naip" else px - 60 - w
        y = 50
        d.rectangle([x - 24, y - 14, x + w + 24, y + 150], fill=dark)
        d.text((x, y), l1, font=font, fill=cream)
        d.text((x, y + 78), l2, font=font2, fill=cream)
        if tag == "ndvi":  # legend, bottom right, set in from the edge
            lw = 620
            lx, ly = px - lw - 0.06 * px, py - 190
            d.rectangle([lx - 28, ly - 80, lx + lw + 28, ly + 100], fill=dark)
            d.text((lx, ly - 70), "NDVI, a greenness index", font=sf, fill=cream)
            for i in range(lw):
                c = tuple(int(v * 255) for v in colormaps["BrBG"](i / lw)[:3])
                d.line([(lx + i, ly), (lx + i, ly + 30)], fill=c)
            d.text((lx, ly + 38), f"{lo:.1f} (less green)", font=sf, fill=cream)
            t = f"{hi:.1f} (greener)"
            d.text((lx + lw - d.textlength(t, font=sf), ly + 38), t, font=sf, fill=cream)
        out = HERE / "figures" / f"opener_{tag}{OPENER_SUFFIX}.jpg"
        im.save(out, quality=85)
        print(tag, out.name, round(out.stat().st_size / 1e3), "KB")
    print(
        "NAIP",
        naip_item.datetime.date(),
        "| S2 scenes used",
        len(stack),
        "of",
        len(s2),
        "| chip NDVI p5/p50/p95",
        np.round(np.nanpercentile(ndvi, [5, 50, 95]), 3),
    )


if "--segments" in sys.argv:
    candidates(sys.argv[sys.argv.index("--segments") + 1].split(","))
    sys.exit()
OPENER_SUFFIX = sys.argv[sys.argv.index("--suffix") + 1] if "--suffix" in sys.argv else ""
if "--opener" in sys.argv:
    opener(
        sys.argv[sys.argv.index("--opener") + 1],
        naip_year=int(sys.argv[sys.argv.index("--naip-year") + 1]) if "--naip-year" in sys.argv else None,
    )
    sys.exit()

line = gpd.read_file(HERE / "lidar" / "s127_line.gpkg")
utm = line.estimate_utm_crs()
lu = line.to_crs(utm)
mid = lu.geometry.union_all().interpolate(0.5, normalized=True)
x0, y0 = mid.x - HALF, mid.y + HALF
bbox_ll = transform_bounds(utm, "EPSG:4326", mid.x - HALF, mid.y - HALF, mid.x + HALF, mid.y + HALF)

cat = pystac_client.Client.open("https://planetarycomputer.microsoft.com/api/stac/v1", modifier=pc.sign_inplace)
items = sorted(cat.search(collections=["naip"], bbox=bbox_ll).items(), key=lambda i: i.datetime)
for i in items:
    print(i.datetime.date(), i.id, i.properties.get("gsd"))
if "--list" in sys.argv:
    sys.exit()
before = [i for i in items if str(i.datetime.date()) < SPILL][-1]
after = [i for i in items if str(i.datetime.date()) > SPILL][0]

dst_t = from_origin(x0, y0, 2 * HALF / PX, 2 * HALF / PX)


def chip(item):
    with rasterio.open(item.assets["image"].href) as src:
        out = np.zeros((3, PX, PX), dtype=np.uint8)
        for b in range(3):
            reproject(
                rasterio.band(src, b + 1), out[b], dst_transform=dst_t, dst_crs=utm, resampling=Resampling.bilinear
            )
    return Image.fromarray(np.moveaxis(out, 0, -1))


def match_to(src, ref):
    """Per-band histogram match of src to ref (whole chip). Display only: the 2012 flight came after the
    2011 record drought and looks washed out beside 2014; the story text says the colours were matched."""
    a, b = np.asarray(src), np.asarray(ref)
    out = np.empty_like(a)
    for k in range(3):
        sv, si, sc = np.unique(a[..., k].ravel(), return_inverse=True, return_counts=True)
        rv, rc = np.unique(b[..., k].ravel(), return_counts=True)
        out[..., k] = np.interp(np.cumsum(sc) / sc.sum(), np.cumsum(rc) / rc.sum(), rv)[si].reshape(a.shape[:2])
    return Image.fromarray(out)


def to_px(x, y):
    return (x - x0) * PX / (2 * HALF), (y0 - y) * PX / (2 * HALF)


ims = {"after": chip(after)}
ims["before"] = match_to(chip(before), ims["after"])
for tag, item in (("before", before), ("after", after)):
    im = ims[tag]
    d = ImageDraw.Draw(im)
    pts = [
        to_px(x, y)
        for g in lu.geometry
        for x, y in (g.coords if g.geom_type == "LineString" else [c for p in g.geoms for c in p.coords])
    ]
    for k in range(0, len(pts) - 1, 2):  # dashed line
        d.line([pts[k], pts[k + 1]], fill=(255, 255, 255), width=2)
    cx, cy = to_px(mid.x, mid.y)
    r = 40 * PX / (2 * HALF)
    d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(255, 214, 0), width=3)
    label = f"{'Before' if tag == 'before' else 'After'}: {item.datetime:%B %Y}"  # dates labeled (story §2)
    font = ImageFont.truetype("segoeuib.ttf", 34)
    # beside the slider's resting place (centre): the docked StoryMap panel crops the image sides
    x, y = (PX / 2 - 30 - d.textlength(label, font=font), 90) if tag == "before" else (PX / 2 + 30, 90)
    d.rectangle([x - 10, y - 6, x + d.textlength(label, font=font) + 10, y + 46], fill=(28, 25, 23))
    d.text((x, y), label, font=font, fill=(250, 249, 246))
    out = HERE / "figures" / f"s127_naip_{tag}.jpg"
    im.save(out, quality=85)
    print(tag, item.datetime.date(), item.id, out.name, round(out.stat().st_size / 1e3), "KB")
