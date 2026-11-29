"""Cover photo and pipeline-network image for the StoryMap (brief_cover_network_2026-11-18.md). 2026-11-18.

Env: geog392-geoai (miniforge3). Run one stage at a time:
  <geog392-geoai env>/python make_cover_network.py cover [--year 2024]
  <geog392-geoai env>/python make_cover_network.py network
  (set GDAL_DATA and PROJ_DATA to <env>\\Library\\share\\gdal and \\proj if GDAL warns)

cover:   segment 407-000015-35-0-20 (line from outputs/zones/sample_v1/sample.gpkg, as lidar_profiles.py reads it),
         newest 0.6 m USGS NAIP flight on Planetary Computer, warped to a north-up UTM grid at native 0.6 m, centred on
         the middle of the line. Writes figures/cover_407_naip_wide.jpg (2400x1350) and cover_407_naip_square.jpg
         (1600x1600). No text, no drawn line.
network: every RRC pipeline line (duplicates flagged in the file are skipped), simplified 50 m, thin dark lines on
         #FAF9F6 with a Texas outline, 2000 px on the long side. Writes figures/fig0_network.png. Length is measured on
         the unsimplified lines in EPSG:3083 and printed first.
"""

import io
import os
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import planetary_computer as pc
import pystac_client
import rasterio
import shapely
from PIL import Image
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import config  # noqa: E402

PROJ = config.P
HERE = PROJ / "outputs" / "publish" / "storymap_2026"
(HERE / "figures").mkdir(parents=True, exist_ok=True)
SEG_ID = "407-000015-35-0-20"
STAC = "https://planetarycomputer.microsoft.com/api/stac/v1"
PIX = 0.6  # m, native NAIP pixel
CW, CH = 2400, 1600  # canvas; wide crop is the middle 2400x1350, square the middle 1600x1600


def save_under(im: Image.Image, path: Path, max_bytes: int) -> int:
    for q in (92, 90, 88, 86, 84, 82, 80, 78, 75, 72, 70):
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=q, optimize=True, progressive=True)
        if buf.tell() <= max_bytes:
            path.write_bytes(buf.getvalue())
            print(f"{path.name}: {im.size[0]}x{im.size[1]} q={q} {buf.tell() / 1e3:.0f} KB")
            return q
    raise SystemExit(f"{path.name} does not fit {max_bytes} bytes even at q=70")


def cover(year: str | None):
    seg = gpd.read_file(
        PROJ / "outputs" / "zones" / "sample_v1" / "sample.gpkg", layer="segments", where=f"segment_id='{SEG_ID}'"
    )
    line = seg.geometry.iloc[0]
    if line.geom_type == "MultiLineString":
        line = shapely.line_merge(line)
    utm = seg.estimate_utm_crs()
    mid = seg.to_crs(utm).geometry.iloc[0]
    mid = (shapely.line_merge(mid) if mid.geom_type == "MultiLineString" else mid).interpolate(0.5, normalized=True)
    x0, y0 = mid.x - CW * PIX / 2, mid.y + CH * PIX / 2
    dst_t = from_origin(x0, y0, PIX, PIX)
    pt = seg.to_crs(4326).geometry.iloc[0].centroid
    cat = pystac_client.Client.open(STAC, modifier=pc.sign_inplace)
    items = sorted(cat.search(collections=["naip"], intersects=pt).items(), key=lambda i: i.datetime)
    items = [i for i in items if i.properties.get("gsd") == 0.6]
    flights = sorted({str(i.datetime.date()) for i in items})
    day = max(f for f in flights if f.startswith(year)) if year else flights[-1]
    use = [i for i in items if str(i.datetime.date()) == day]
    print("0.6 m flights:", flights, "-> using", day, [i.id for i in use])
    out = np.zeros((3, CH, CW), dtype=np.uint8)
    for it in use:
        with rasterio.open(it.assets["image"].href) as src:
            for b in range(3):
                tmp = np.zeros((CH, CW), dtype=np.uint8)
                reproject(
                    rasterio.band(src, b + 1), tmp, dst_transform=dst_t, dst_crs=utm, resampling=Resampling.bilinear
                )
                out[b] = np.where(out[b] == 0, tmp, out[b])
    img = Image.fromarray(np.moveaxis(out, 0, -1))
    print(
        f"UTM {utm.to_string()}; pixel {PIX} m; canvas {CW * PIX:.0f} x {CH * PIX:.0f} m; empty pixels {(out.sum(0) == 0).mean():.4f}"
    )
    fig = HERE / "figures"
    wide = img.crop((0, (CH - 1350) // 2, CW, (CH - 1350) // 2 + 1350))
    sq = img.crop(((CW - 1600) // 2, 0, (CW - 1600) // 2 + 1600, 1600))
    save_under(wide, fig / "cover_407_naip_wide.jpg", 1_000_000)
    save_under(sq, fig / "cover_407_naip_square.jpg", 800_000)
    print(f"wide ground area {2400 * PIX:.0f} x {1350 * PIX:.0f} m; square {1600 * PIX:.0f} x {1600 * PIX:.0f} m")


def network():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = PROJ / "data" / "statewide"
    g = gpd.read_file(d / "pipelines_texas_rrc_20261006.gpkg", columns=["dup_geometry"])
    g = g.to_crs(3083)
    km_all = g.length.sum() / 1000
    keep = ~g["dup_geometry"].astype(bool)
    km_nodup = g.loc[keep].length.sum() / 1000
    print(
        f"length EPSG:3083: all {km_all:,.0f} km; without flagged duplicates {km_nodup:,.0f} km (text says 577,763)",
        flush=True,
    )
    lines = g.loc[keep].geometry.simplify(50)
    outline = gpd.read_file(d / "ecoregions_epa_l3_texas.gpkg").to_crs(3083).dissolve().geometry
    x0, y0, x1, y1 = outline.total_bounds
    w, h = x1 - x0, y1 - y0
    long_px = 2000
    fw, fh = (long_px, long_px * h / w) if w >= h else (long_px * w / h, long_px)
    dpi = 200
    fig = plt.figure(figsize=(fw / dpi, fh / dpi), dpi=dpi, facecolor="#FAF9F6")
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_facecolor("#FAF9F6")
    outline.boundary.plot(ax=ax, color="#8a8580", linewidth=0.6)
    lines.plot(ax=ax, color="#1C1917", linewidth=0.15, alpha=0.6)
    ax.set_xlim(x0 - w * 0.01, x1 + w * 0.01)
    ax.set_ylim(y0 - h * 0.01, y1 + h * 0.01)
    ax.set_aspect("equal")
    ax.axis("off")
    path = HERE / "figures" / "fig0_network.png"
    fig.savefig(path, dpi=dpi, facecolor="#FAF9F6")
    print(f"{path.name}: {path.stat().st_size / 1e3:.0f} KB, {Image.open(path).size}")


def texas():
    """Story cover (CV3, Nov 22).
    Every RRC pipeline (flagged duplicates skipped, as in network) as thin glowing gold lines over shaded terrain
    (Copernicus DEM GLO-90 from Planetary Computer, hillshade at ~800 m), Texas Albers EPSG:3083, Texas brighter than
    its neighbours. Square 2400 px canvas, Texas ~62% of the width, so both the desktop (portrait) and phone
    (landscape) cover crops keep the whole state. Writes figures/cover_texas_network.jpg. No text on the image."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from rasterio.features import geometry_mask
    from rasterio.warp import transform_bounds

    d = PROJ / "data" / "statewide"
    outline = gpd.read_file(d / "ecoregions_epa_l3_texas.gpkg").to_crs(3083).dissolve().geometry
    x0, y0, x1, y1 = outline.total_bounds
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    N = 2400
    span = (x1 - x0) / 0.62
    res = span / N
    dst_t = from_origin(cx - span / 2, cy + span / 2, res, res)
    dem = np.full((N, N), np.nan, dtype=np.float32)
    lon0, lat0, lon1, lat1 = transform_bounds(3083, 4326, cx - span / 2, cy - span / 2, cx + span / 2, cy + span / 2)
    cat = pystac_client.Client.open(STAC, modifier=pc.sign_inplace)
    items = list(cat.search(collections=["cop-dem-glo-90"], bbox=[lon0, lat0, lon1, lat1]).items())
    print(f"DEM tiles: {len(items)}; canvas {span / 1000:.0f} km, {res:.0f} m/px", flush=True)
    for k, it in enumerate(items):
        tmp = np.full((N, N), np.nan, dtype=np.float32)
        href = it.assets["data"].href
        with rasterio.open(href) as src0:  # read the coarsest overview at least ~3x finer than the ~800 m canvas
            ovs = src0.overviews(1)
        lvl = max([i for i, f in enumerate(ovs) if f <= 3] or [None], key=lambda v: -1 if v is None else v)
        with rasterio.open(href, overview_level=lvl) if lvl is not None else rasterio.open(href) as src:
            reproject(
                rasterio.band(src, 1),
                tmp,
                dst_transform=dst_t,
                dst_crs="EPSG:3083",
                resampling=Resampling.average,
                dst_nodata=np.nan,
            )
        dem = np.where(np.isnan(dem), tmp, dem)
        if k % 50 == 0:
            print(f"  {k}/{len(items)}", flush=True)
    land = ~np.isnan(dem) & (dem > 0)
    z = np.nan_to_num(dem, nan=0.0) * 12.0  # vertical exaggeration for an 800 m grid
    gy, gx = np.gradient(z, res)
    slope = np.arctan(np.hypot(gx, gy))
    aspect = np.arctan2(-gx, gy)
    az, alt = np.radians(315), np.radians(45)
    hs = np.clip(np.sin(alt) * np.cos(slope) + np.cos(alt) * np.sin(slope) * np.cos(az - aspect), 0, 1)
    inside = ~geometry_mask(list(outline), (N, N), dst_t)
    base_tx, base_out, sea = np.array([58, 50, 44]), np.array([30, 27, 25]), np.array([14, 20, 26])
    shade = (0.55 + 0.75 * hs)[..., None]
    rgb = np.where(inside[..., None], base_tx * shade, base_out * shade)
    rgb = np.where(land[..., None], rgb, sea)
    rgb = np.clip(rgb, 0, 255).astype(np.uint8)

    g = gpd.read_file(d / "pipelines_texas_rrc_20261006.gpkg", columns=["dup_geometry"]).to_crs(3083)
    lines = g.loc[~g["dup_geometry"].astype(bool)].geometry.simplify(150)
    print(f"pipelines drawn: {len(lines):,}", flush=True)
    dpi = 200
    fig = plt.figure(figsize=(N / dpi, N / dpi), dpi=dpi, facecolor="black")
    ax = fig.add_axes((0, 0, 1, 1))
    ext = (cx - span / 2, cx + span / 2, cy - span / 2, cy + span / 2)
    ax.imshow(rgb, extent=ext, interpolation="bilinear")
    outline.boundary.plot(ax=ax, color="#b9a88f", linewidth=0.5, alpha=0.6)
    for lw, a, c in ((2.4, 0.035, "#ff9f1c"), (1.0, 0.10, "#ffb347"), (0.3, 0.75, "#ffe1a0")):
        lines.plot(ax=ax, color=c, linewidth=lw, alpha=a)
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    ax.axis("off")
    buf = io.BytesIO()
    fig.savefig(buf, dpi=dpi, format="png")
    plt.close(fig)
    im = Image.open(buf).convert("RGB")
    im.save(HERE / "figures" / "cover_texas_network_base.jpg", quality=95)  # input for the inset stage
    save_under(im, HERE / "figures" / "cover_texas_network.jpg", 1_500_000)


def inset():
    """CV3b (Nov 23): small North America locator (Texas in gold) drawn onto the texas cover, in the empty space
    north of the Red River and east of the Panhandle, so the cover gives wide context (winning stories open wide).
    Reads figures/cover_texas_network_base.jpg (written by texas; made once from the current cover if missing),
    writes figures/cover_texas_network.jpg. Natural Earth 110m countries (lecture data). No text on the image.
    The box stays inside both cover crops (phone keeps the middle ~84% of the height, desktop ~88% of the width)."""
    import shutil

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch
    from pyproj import Transformer

    figd = HERE / "figures"
    base = figd / "cover_texas_network_base.jpg"
    if not base.exists():
        shutil.copy(figd / "cover_texas_network.jpg", base)
    img = np.asarray(Image.open(base).convert("RGB"))
    N = img.shape[0]
    d = PROJ / "data" / "statewide"
    tx = gpd.read_file(d / "ecoregions_epa_l3_texas.gpkg").to_crs(3083).dissolve()
    x0, y0, x1, y1 = tx.total_bounds
    cx, cy, span = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 0.62  # same canvas as texas()
    t = Transformer.from_crs(4326, 3083, always_xy=True)
    lx = max(t.transform(-99.55, la)[0] for la in (34.8, 36.5))  # 0.45 deg east of the Panhandle edge
    rx = min(t.transform(-94.6, la)[0] for la in (34.8, 36.5))
    by = max(t.transform(lo, 34.8)[1] for lo in (-99.55, -94.6))  # north of the Red River
    fx0, fx1, fy0 = [(v - (cx - span / 2)) / span for v in (lx, rx)] + [(by - (cy - span / 2)) / span]
    fy1 = 0.86  # top: 14% below the image top, safe for cover boxes up to ~1.4:1 (Nov 23: phone 375 x 374, desktop 675 x 836)
    print(f"inset box (fraction of image): x {fx0:.3f}-{fx1:.3f}, y {fy0:.3f}-{fy1:.3f}", flush=True)

    dpi = 200
    fig = plt.figure(figsize=(N / dpi, N / dpi), dpi=dpi)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.imshow(img, extent=(0, 1, 0, 1), interpolation="none")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.add_patch(
        FancyBboxPatch(
            (fx0, fy0),
            fx1 - fx0,
            fy1 - fy0,
            boxstyle="round,pad=0,rounding_size=0.008",
            facecolor=(14 / 255, 20 / 255, 26 / 255, 0.88),
            edgecolor=(185 / 255, 168 / 255, 143 / 255, 0.55),
            linewidth=1.0,
            transform=ax.transAxes,
        )
    )
    pad = 0.0025  # land runs almost to the frame
    ia = fig.add_axes((fx0 + pad, fy0 + pad, fx1 - fx0 - 2 * pad, fy1 - fy0 - 2 * pad))
    ia.set_facecolor("none")
    ia.axis("off")
    ne = Path(
        os.environ.get("GEOG392_COUNTRIES", PROJ / "data" / "natural_earth" / "ne_110m_admin_0_countries.geojson")
    )
    world = gpd.clip(gpd.read_file(ne), shapely.box(-140, 5, -50, 62)).to_crs(5070)
    txa = tx.to_crs(5070)
    c = txa.geometry.iloc[0].centroid
    bw, bh = (fx1 - fx0 - 2 * pad), (fy1 - fy0 - 2 * pad)
    half_w = 2_700_000
    half_h = half_w * bh / bw
    world.plot(ax=ia, color="#4a423b", edgecolor="#8a7f73", linewidth=0.35)
    txa.plot(ax=ia, color="#ffb347", edgecolor="#ffe1a0", linewidth=0.4)
    ia.set_xlim(c.x - half_w, c.x + half_w)
    ia.set_ylim(c.y - half_h * 0.55, c.y + half_h * 1.45)  # more room north
    ia.set_aspect("equal", adjustable="datalim")  # map fills the whole box
    buf = io.BytesIO()
    fig.savefig(buf, dpi=dpi, format="png")
    plt.close(fig)
    im = Image.open(buf).convert("RGB")
    assert im.size == (N, N), im.size
    save_under(im, figd / "cover_texas_network.jpg", 1_500_000)


def orient():
    """VR-2 (Nov 23): fig0 becomes a 'where we zoom in' map, so the story does not
    show two all-Texas network maps in a row (cover, then fig0). Pale network over Texas, Montgomery County in maroon,
    Houston for reference, and a zoom panel in the empty Mexico corner: the county's pipelines with the swipe view
    (2,488 x 1,400 m, centred on segment 339-000641-35-1-2's midpoint, story_text.md section 2 sources) as a box.
    Overwrites figures/fig0_network.png and .jpg (old copies in figures/archive_before_VR2_2026-11-23/)."""
    import shutil
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patheffects as pe
    from matplotlib.patches import Rectangle

    halo = [pe.withStroke(linewidth=4, foreground="#FAF9F6")]

    figd = HERE / "figures"
    arch = figd / "archive_before_VR2_2026-11-23"
    arch.mkdir(exist_ok=True)
    for n in ("fig0_network.png", "fig0_network.jpg"):
        if (figd / n).exists() and not (arch / n).exists():
            shutil.copy2(figd / n, arch / n)
    d = PROJ / "data" / "statewide"
    g = gpd.read_file(d / "pipelines_texas_rrc_20261006.gpkg", columns=["dup_geometry"]).to_crs(3083)
    g = g.loc[~g["dup_geometry"].astype(bool)]
    tx = gpd.read_file(d / "ecoregions_epa_l3_texas.gpkg").to_crs(3083).dissolve().geometry
    cty = gpd.read_file(PROJ / "outputs" / "publish" / "webmap" / "counties.geojson")
    mont = cty.loc[cty["county"] == "Montgomery County"].to_crs(3083).geometry
    assert len(mont) == 1
    pts = gpd.GeoSeries.from_xy([-95.5154, -95.3698], [30.3975, 29.7604], crs=4326).to_crs(3083)
    site, hou = pts.iloc[0], pts.iloc[1]
    mx0, my0, mx1, my1 = mont.total_bounds
    pad = 0.06 * max(mx1 - mx0, my1 - my0)
    zoom_lines = gpd.clip(g.geometry, shapely.box(mx0 - pad, my0 - pad, mx1 + pad, my1 + pad))
    print(f"lines statewide {len(g):,}; in the zoom window {len(zoom_lines):,}", flush=True)

    bg, grey, maroon, ink = "#FAF9F6", "#B9B3AB", "#500000", "#1C1917"
    x0, y0, x1, y1 = tx.total_bounds
    w, h = x1 - x0, y1 - y0
    dpi = 200
    fig = plt.figure(figsize=(2000 / dpi, 2000 * h / w / dpi), dpi=dpi, facecolor=bg)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_facecolor(bg)
    tx.plot(ax=ax, color="#F1EEE8", edgecolor="#8a8580", linewidth=0.6)
    g.geometry.simplify(50).plot(ax=ax, color=grey, linewidth=0.15, alpha=0.7)
    mont.plot(ax=ax, color=maroon, edgecolor=maroon, linewidth=0.8)
    ax.plot(hou.x, hou.y, "o", ms=8, color=ink, zorder=5)
    ax.annotate(
        "Houston",
        (hou.x, hou.y),
        xytext=(-14, -4),
        textcoords="offset points",
        ha="right",
        va="top",
        fontsize=17,
        color=ink,
        fontweight="bold",
        zorder=6,
        path_effects=halo,
    )
    ax.set_xlim(x0 - w * 0.01, x1 + w * 0.01)
    ax.set_ylim(y0 - h * 0.01, y1 + h * 0.01)
    ax.set_aspect("equal")
    ax.axis("off")

    # zoom panel in the empty south-west corner (Mexico); the maroon county and the maroon panel link the two
    ins = fig.add_axes((0.012, 0.012, 0.305, 0.305))
    ins.set_facecolor(bg)
    mont.plot(ax=ins, color="#F3E6E6", edgecolor=maroon, linewidth=1.6)
    zoom_lines.plot(ax=ins, color="#6E6862", linewidth=0.5, alpha=0.9)
    vw, vh = 2488, 1400
    ins.add_patch(
        Rectangle(
            (site.x - vw / 2, site.y - vh / 2), vw, vh, facecolor="none", edgecolor=maroon, linewidth=2.2, zorder=6
        )
    )
    ins.annotate(
        "swipe view",
        (site.x + vw / 2, site.y),
        xytext=(14, 0),
        textcoords="offset points",
        va="center",
        fontsize=16,
        color=maroon,
        fontweight="bold",
        zorder=7,
        path_effects=halo,
    )
    ins.set_xlim(mx0 - pad, mx1 + pad)
    ins.set_ylim(my0 - pad, my1 + pad)
    ins.set_aspect("equal")
    ins.set_xticks([])
    ins.set_yticks([])
    ins.set_xlabel("")
    ins.set_ylabel("")
    for s in ins.spines.values():
        s.set_color(maroon)
        s.set_linewidth(1.2)
    ins.set_title("Montgomery County", fontsize=17, color=maroon, fontweight="bold", loc="left", pad=6)
    png = figd / "fig0_network.png"
    fig.savefig(png, dpi=dpi, facecolor=bg)
    plt.close(fig)
    im = Image.open(png).convert("RGB")
    print(f"{png.name}: {png.stat().st_size / 1e3:.0f} KB, {im.size}")
    save_under(im, figd / "fig0_network.jpg", 900_000)


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else ""
    if stage == "orient":
        orient()
        sys.exit()
    if stage == "cover":
        cover(sys.argv[sys.argv.index("--year") + 1] if "--year" in sys.argv else None)
    elif stage == "network":
        network()
    elif stage == "texas":
        texas()
    elif stage == "inset":
        inset()
    else:
        sys.exit(__doc__)
