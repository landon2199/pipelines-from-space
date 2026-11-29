"""Three NAIP photos that show what "measured in full" and "sampled only" look like (GIS Day talk, coverage panel).

Rebuilt Nov 27, 2026.

What: three 1080 x 660 pixel aerial photos (NAIP 2022, natural colour) with the project's own layers drawn on top,
one for each kind of pipeline the census treats differently:
  cov_measured_naip.png  A 1 km segment measured in full (Edwards Plateau): the mapped Railroad Commission line, its
                         0-50 m band (brown) and its 500-1,000 m comparison land (teal, both sides, one zone).
  cov_short_naip.png     One lone 2.46 km line cut into 1 km pieces (brown) and a 463 m end (white, under 1 km, so
                         not measured in full); black ticks mark the cuts; thin white = other mapped lines.
  cov_crowded_naip.png   A Permian Basin oilfield segment with 203 other mapped lines within 500 m (every mapped line
                         in view drawn in brown): too little clean land to compare, so sampled only.
Each photo has a scale bar (500 m) and the NAIP year.

Sources: USDA NAIP from the Microsoft Planetary Computer (public, no key); the segments, rings and mapped lines
from the statewide zones (common.config.S). The NAIP images, view centres and widths are in
sources/cov_chips_sources.json. Which segment and line to show was chosen by eye from a contact sheet of candidates
(the constants FINAL below); the candidate search is not repeated here. After drawing, the script checks the line
length, the pieces, the view centres and the 203 count against that record and stops if one differs.

Two routes (--source):
  pc  Planetary Computer (default; no account). Same images, view and drawing as the first build, but the two services
      resample the 0.6 m images to the 2.4 to 3.7 m picture differently, so the photos agree closely and not pixel for
      pixel (compared Nov 27, 2026: 92%, 94% and 77% of pixels differ for the measured, short and crowded photos,
      mean difference 6.1, 4.0 and 2.5 of 255). The pixels are averaged down, which came closest to Earth Engine.
  ee  Google Earth Engine, as the first build (one getThumbURL request per photo, newest-year NAIP mosaic). EXACT
      (Nov 27, 2026): all three PNGs are identical to the saved ones (0 differing pixels), and Earth Engine returns the
      same NAIP images as the record. Needs the earthengine-api package and an Earth Engine account; the Google Cloud
      project is common.config.EE_PROJECT (environment variable GEOG392_EE_PROJECT).

Outputs (in --out, default <project>/outputs/figures/gisday_imagery/): the three PNGs above.

Usage (Planetary Computer only; about 100 MB of reads):
  python publish/imagery/coverage_chips.py [--out FOLDER] [--source pc|ee]

Needs geopandas, shapely, pyproj, rasterio, pillow, planetary-computer (all in requirements.txt); --source ee also earthengine-api.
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
from pc_helpers import ee_naip_thumbnail, font, load_sources, naip_items, naip_mosaic, out_folder  # noqa: E402

CRS = "EPSG:6579"  # NAD83(2011) / Texas Centric Albers Equal Area, the frame of the project's zones
PW, PH = 1080, 660
# Chosen by eye (contact sheet of candidate sites, Nov 16, 2026): which segment or line shows each case, and the view.
# hw, hh = half width and half height of the view in metres; the short-pieces view is sized from the line.
FINAL = {
    "measured": dict(seg="137-000198-30-0-8", eco="30_edwards_plateau", hw=1300, hh=795),
    "short": dict(line="091-000011", eco="30_edwards_plateau", top_m=850, bottom_m=200),  # room above for a label
    "crowded": dict(seg="371-000320-24-0-0", eco="24_chihuahuan_deserts", hw=1000, hh=612),
}
SOURCE = "pc"  # "pc" Planetary Computer (default) or "ee" Earth Engine; set by --source
BROWN, TEAL, WHITE = (140, 81, 10), (42, 130, 121), (255, 255, 255)  # colour-blind-safe brown and teal pair


def topix(x0, y0, hw, hh):
    """Map coordinates -> picture pixels for a view centred on x0, y0; also the pixels per metre."""
    s = PW / (2 * hw)
    return lambda cx, cy: ((cx - (x0 - hw)) * s, ((y0 + hh) - cy) * s), s


def lines_in(eco, x, y, half, layer="segments"):
    return gpd.read_file(config.S / f"{eco}.gpkg", layer=layer, bbox=(x - half, y - half, x + half, y + half))


def draw_geom(d, g, f, **kw):
    for gg in getattr(g, "geoms", [g]):
        if gg.geom_type == "Polygon":
            d.polygon([f(*c) for c in gg.exterior.coords], **kw)
            for hole in gg.interiors:
                d.polygon([f(*c) for c in hole.coords], outline=kw.get("outline"), width=kw.get("width", 1))
        else:
            d.line([f(*c) for c in gg.coords], fill=kw.get("fill"), width=kw.get("width", 3))


def photo(rec: dict, x, y, hw, hh) -> np.ndarray:
    """The NAIP natural-colour photo of the view: from the images named in the record (Planetary Computer, default) or
    from Earth Engine's newest-year mosaic (SOURCE = "ee")."""
    if SOURCE == "ee":
        a, ids = ee_naip_thumbnail(x, y, hw, hh, PW, PH, CRS, ["R", "G", "B"], 0, 255)
        print(
            "  Earth Engine NAIP images:",
            "same as the record" if ids == rec["naip_images"] else f"DIFFER from the record: {ids}",
        )
        assert a.shape[:2] == (PH, PW), a.shape
        return a
    lon, lat = pyproj.Transformer.from_crs(CRS, 4326, always_xy=True).transform(x, y)
    its = naip_items(rec["naip_images"], lon, lat)
    a = naip_mosaic(
        [its[n] for n in rec["naip_images"]],
        CRS,
        (x - hw, y - hh, x + hw, y + hh),
        PW,
        PH,
        bands=(1, 2, 3),
        resampling=Resampling.average,
    )
    # averaged down: the 0.6 m pixels are blended into the 2.4 to 3.7 m picture pixels, closest to the first build
    assert a.shape[:2] == (PH, PW), a.shape
    return a


def finish(im, s, year, bar_m):
    """Scale bar (bottom left) and the NAIP year (bottom right)."""
    f = font(30)
    d = ImageDraw.Draw(im)
    length = bar_m * s
    d.rectangle([16, PH - 70, 16 + length + 28, PH - 14], fill=WHITE)
    d.text((30, PH - 68), f"{bar_m} m", font=f, fill=(0, 0, 0))
    d.rectangle([30, PH - 30, 30 + length, PH - 22], fill=(0, 0, 0))
    t = f"NAIP {year}"
    w = d.textlength(t, font=f)
    d.rectangle([PW - w - 36, PH - 52, PW - 14, PH - 14], fill=WHITE)
    d.text((PW - w - 26, PH - 50), t, font=f, fill=(0, 0, 0))
    return im


def check(name, got, want, tol=1e-3):
    try:
        ok = bool(np.allclose(got, want, atol=tol))
    except TypeError:  # text, not numbers
        ok = got == want
    print(f"  {name}: {'matches the record' if ok else f'DIFFERS: {got} vs {want}'}")
    return ok


def measured(rec, out):
    """Segment measured in full: line, 0-50 m band, comparison land."""
    c = FINAL["measured"]
    segs = gpd.read_file(config.S / f"{c['eco']}.gpkg", layer="segments", where=f"segment_id='{c['seg']}'")
    mid = segs.geometry.iloc[0].interpolate(0.5, normalized=True)
    x, y = mid.x, mid.y
    im = Image.fromarray(photo(rec, x, y, c["hw"], c["hh"])).convert("RGBA")
    f, s = topix(x, y, c["hw"], c["hh"])
    rings = gpd.read_file(config.S / f"{c['eco']}.gpkg", layer="rings", where=f"segment_id='{c['seg']}'")
    ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    for g in rings[rings.comparison == True].geometry:  # noqa: E712
        draw_geom(d, g, f, fill=TEAL + (70,), outline=TEAL + (255,), width=5)
    for g in rings[rings.outer_m == 50].geometry:
        # Thin white edge just outside the band so the dark brown reads on brown ground. Drawing on the overlay
        # replaces pixels and PIL draws outlines inward, so: white on a slightly grown band, then fill, then brown edge.
        draw_geom(d, g.buffer(4 / s), f, fill=None, outline=WHITE + (255,), width=3)
        draw_geom(d, g, f, fill=BROWN + (60,))
        draw_geom(d, g, f, fill=None, outline=BROWN + (255,), width=5)
    im = Image.alpha_composite(im, ov)
    d = ImageDraw.Draw(im)
    for g in lines_in(c["eco"], x, y, max(c["hw"], c["hh"])).geometry:
        draw_geom(d, g, f, fill=WHITE, width=6)
        draw_geom(d, g, f, fill=BROWN, width=3)
    finish(im.convert("RGB"), s, rec["naip_dates"][-1][:4], 500).save(out / "cov_measured_naip.png")
    return check("measured centre", [x, y], rec["center_epsg6579"], 1e-3)


def short(rec, out):
    """One lone line cut into 1 km pieces; the last piece is shorter."""
    c = dict(FINAL["short"])
    segs = gpd.read_file(config.S / f"{c['eco']}.gpkg", layer="segments", where=f"line_uid='{c['line']}'").sort_values(
        "start_m"
    )
    b = segs.total_bounds
    x = (b[0] + b[2]) / 2
    y = ((b[1] - c["bottom_m"]) + (b[3] + c["top_m"])) / 2
    c["hh"] = ((b[3] + c["top_m"]) - (b[1] - c["bottom_m"])) / 2
    c["hw"] = c["hh"] * PW / PH
    im = Image.fromarray(photo(rec, x, y, c["hw"], c["hh"]))
    f, s = topix(x, y, c["hw"], c["hh"])
    d = ImageDraw.Draw(im)
    for g in lines_in(c["eco"], x, y, max(c["hw"], c["hh"])).geometry:
        draw_geom(d, g, f, fill=(235, 235, 235), width=2)
    for r in segs.itertuples():
        if r.piece_m >= 999:
            draw_geom(d, r.geometry, f, fill=BROWN, width=12)
        else:
            draw_geom(d, r.geometry, f, fill=(0, 0, 0), width=18)
            draw_geom(d, r.geometry, f, fill=WHITE, width=10)
    for r in segs.itertuples():  # tick at each cut
        g = r.geometry
        p = g.interpolate(0)
        q = g.interpolate(min(15, g.length))
        dx, dy = q.x - p.x, q.y - p.y
        n = (dx * dx + dy * dy) ** 0.5
        ox, oy = -dy / n * 110, dx / n * 110
        if r.start_m > 0:
            d.line([f(p.x + ox, p.y + oy), f(p.x - ox, p.y - oy)], fill=(0, 0, 0), width=9)
    finish(im, s, rec["naip_dates"][-1][:4], 500).save(out / "cov_short_naip.png")
    return all(
        [
            check("short centre", [x, y], rec["center_epsg6579"], 1e-3),
            check("short line km", float(segs.line_km.iloc[0]), rec["line_km"]),
            check("short pieces (m)", [round(float(v), 1) for v in segs.piece_m], rec["pieces_m"]),
            check("short segment ids", list(segs.segment_id), rec["segment_ids"]),
        ]
    )


def crowded(rec, out):
    """Every mapped line in view; the number within 500 m of the segment is the 203 on the slide."""
    c = FINAL["crowded"]
    segs = gpd.read_file(config.S / f"{c['eco']}.gpkg", layer="segments", where=f"segment_id='{c['seg']}'")
    mid = segs.geometry.iloc[0].interpolate(0.5, normalized=True)
    x, y = mid.x, mid.y
    im = Image.fromarray(photo(rec, x, y, c["hw"], c["hh"]))
    f, s = topix(x, y, c["hw"], c["hh"])
    d = ImageDraw.Draw(im)
    allg = lines_in(c["eco"], x, y, max(c["hw"], c["hh"]))
    for g in allg.geometry:
        draw_geom(d, g, f, fill=BROWN, width=3)
    finish(im, s, rec["naip_dates"][-1][:4], 500).save(out / "cov_crowded_naip.png")
    near = allg[allg.geometry.distance(segs.geometry.iloc[0]) <= 500]
    n = int(near.line_uid[near.line_uid != segs.line_uid.iloc[0]].nunique())
    return all(
        [
            check("crowded centre", [x, y], rec["center_epsg6579"], 1e-3),
            check("other lines within 500 m", n, rec["other_lines_within_500m"]),
        ]
    )


def main(out: Path, source: str = "pc") -> None:
    global SOURCE
    SOURCE = source
    rec = load_sources("cov_chips_sources.json")
    ok = []
    for name, fn in (("measured", measured), ("short", short), ("crowded", crowded)):
        print(name, rec[name]["naip_dates"], flush=True)
        ok.append(fn(rec[name], out))
    if not all(ok):
        raise SystemExit("A check against sources/cov_chips_sources.json failed (see above)")
    print("wrote 3 photos to", out)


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
