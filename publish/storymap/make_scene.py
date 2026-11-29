"""3D lidar point cloud scene of one forested pipeline crossing for "The Green Gap" StoryMap (section 9, slide 2), 2026-11-18.

Site: segment 407-000015-35-0-20 (East Texas forest). Lidar: USGS 3DEP, project USGS_LPC_TX_East_UTM15_2017_LAS_2018
(the same project lidar_profiles.py used for this segment, see ../lidar_sources.json), read from the Planetary Computer
"3dep-lidar-copc" collection. Only the clip box is streamed (COPC range reads); no whole tile is downloaded.

Clip: a rectangle aligned with the segment's chord, centred on the segment's midpoint, LENGTH m along the pipe by
WIDTH m across it, in the lidar's own CRS. Height above ground (HAG) is computed on a box PAD m larger on every side
(so edge points still have ground around them), then cropped.

Stages (run in this order; every path is absolute):
  1. <pdal env>/python make_scene.py fetch [--radius R]
       stream, filter, HAG, colour, optional Poisson thinning (radius R m), write scene_407.laz + scene_407_stats.json
  2. <pdal env>/python make_scene.py preview
       oblique PNG preview_407.png coloured by HAG
  3. "C:\\Program Files\\ArcGIS\\Pro\\bin\\Python\\envs\\arcgispro-py3\\python.exe" make_scene.py package
       LAS dataset + scene layer package scene_407.slpk (no sign-in, nothing uploaded)

The segment line is read the way lidar_profiles.py reads it (sample.gpkg layer "segments", line_merge when multi-part);
that script is not imported because its imports (planetary_computer, rasterio) are not in the PDAL environment.
Planetary Computer blobs are signed with the public anonymous SAS-token endpoint; the token is never printed or saved.
"""

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import config  # noqa: E402

PROJ = config.P
OUT = PROJ / "outputs" / "publish" / "storymap_2026" / "lidar" / "scene"
OUT.mkdir(parents=True, exist_ok=True)
SEG = "407-000015-35-0-20"
LAS_PROJECT = "USGS_LPC_TX_East_UTM15_2017_LAS_2018"
LENGTH, WIDTH, PAD = 1000.0, 350.0, 30.0
KEEP = (1, 2, 3, 4, 5)  # unclassified (3DEP QL2: mostly vegetation), ground, low/medium/high vegetation
LAZ, STATS, PNG = OUT / "scene_407.laz", OUT / "scene_407_stats.json", OUT / "preview_407.png"
LASD, SLPK = OUT / "scene_407.lasd", OUT / "scene_407.slpk"
HAG_MAX = 25.0  # top of the colour ramp, m (about the tallest pines); taller points get the top colour
PAGE = "#FAF9F6"


def env_paths():
    os.environ.setdefault("GDAL_DATA", str(Path(sys.prefix) / "Library" / "share" / "gdal"))
    os.environ.setdefault("PROJ_DATA", str(Path(sys.prefix) / "Library" / "share" / "proj"))


def frame():
    """Segment line (EPSG:6579), its midpoint and unit direction (start to end)."""
    import geopandas as gpd
    import numpy as np
    import shapely

    s = gpd.read_file(
        PROJ / "outputs" / "zones" / "sample_v1" / "sample.gpkg", layer="segments", where=f"segment_id = '{SEG}'"
    )
    g = s.geometry.iloc[0]
    line = shapely.line_merge(g) if g.geom_type == "MultiLineString" else g
    mid = line.interpolate(0.5, normalized=True)
    (x0, y0), (x1, y1) = line.coords[0], line.coords[-1]
    d = np.array([x1 - x0, y1 - y0])
    d /= np.linalg.norm(d)
    return line, s.crs, np.array([mid.x, mid.y]), d


def rect(c, d, half_len, half_wid):
    import shapely

    n = (-d[1], d[0])  # left of the line direction (lidar_profiles' + side)
    pts = [
        (c[0] + a * d[0] * half_len + b * n[0] * half_wid, c[1] + a * d[1] * half_len + b * n[1] * half_wid)
        for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))
    ]
    return shapely.Polygon(pts)


def sign(href: str) -> str:
    import requests

    acct = href.split("//")[1].split(".")[0]
    cont = href.split(".net/")[1].split("/")[0]
    tok = requests.get(f"https://planetarycomputer.microsoft.com/api/sas/v1/token/{acct}/{cont}", timeout=60).json()[
        "token"
    ]
    return f"{href}?{tok}"


def ramp(h):
    """viridis (perceptually even) on 0..HAG_MAX m, as 16-bit RGB."""
    import numpy as np
    from matplotlib import colormaps

    rgb = colormaps["viridis"](np.clip(h / HAG_MAX, 0, 1))[:, :3]
    return (rgb * 65535).round().astype("uint16")


def fetch(a):
    env_paths()
    import geopandas as gpd
    import numpy as np
    import pdal
    import pystac_client
    from numpy.lib import recfunctions as rfn
    from pyproj import CRS

    line, crs, c, d = frame()
    inner6579 = rect(c, d, LENGTH / 2, WIDTH / 2)
    outer6579 = rect(c, d, LENGTH / 2 + PAD, WIDTH / 2 + PAD)
    g4326 = gpd.GeoSeries([outer6579], crs=crs).to_crs(4326).iloc[0]
    cat = pystac_client.Client.open("https://planetarycomputer.microsoft.com/api/stac/v1")
    items = [
        i
        for i in cat.search(collections=["3dep-lidar-copc"], intersects=g4326).item_collection()
        if i.id.startswith(LAS_PROJECT.replace("_LAS_2018", ""))
    ]
    print(f"{len(items)} COPC tiles: {[i.id for i in items]}", flush=True)
    hrefs = [sign(i.assets["data"].href) for i in items]

    # native CRS of the lidar (read one point's metadata)
    p = pdal.Pipeline(json.dumps([{"type": "readers.copc", "filename": hrefs[0], "count": 1}]))
    p.execute()
    srs = p.metadata["metadata"]["readers.copc"]["srs"]
    wkt = srs["wkt"]
    hcrs = CRS.from_wkt(srs["horizontal"])
    print(f"lidar CRS: {hcrs.name} (EPSG {hcrs.to_epsg()}); vertical: {srs.get('vertical', '')[:80]}", flush=True)
    inner = gpd.GeoSeries([inner6579], crs=crs).to_crs(hcrs).iloc[0]
    outer = gpd.GeoSeries([outer6579], crs=crs).to_crs(hcrs).iloc[0]
    line_n = gpd.GeoSeries([line], crs=crs).to_crs(hcrs).iloc[0]

    stages = []
    for h in hrefs:
        stages.append({"type": "readers.copc", "filename": h, "polygon": outer.wkt, "threads": 8})
    stages += [{"type": "filters.merge"}]
    p = pdal.Pipeline(json.dumps(stages))
    n = p.execute()
    raw = p.arrays[0]
    cls, cnt = np.unique(raw["Classification"], return_counts=True)
    classes_raw = {int(k): int(v) for k, v in zip(cls, cnt)}
    print(f"streamed {n:,} points in the padded box; classes {classes_raw}", flush=True)
    dims_raw = list(raw.dtype.names)

    # drop noise (7, 18) and everything not ground/vegetation, then statistical outliers, then HAG from ground (class 2)
    p = pdal.Pipeline(
        json.dumps(
            [
                {"type": "filters.range", "limits": ",".join(f"Classification[{k}:{k}]" for k in KEEP)},
                {"type": "filters.outlier", "method": "statistical", "mean_k": 12, "multiplier": 3.0},
            ]
        ),
        arrays=[raw],
    )
    p.execute()
    raw = p.arrays[0]
    n_outliers = int((raw["Classification"] == 7).sum())
    print(f"statistical outliers dropped (padded box): {n_outliers:,}", flush=True)
    p = pdal.Pipeline(
        json.dumps(
            [
                {"type": "filters.range", "limits": "Classification![7:7]"},
                {"type": "filters.hag_delaunay"},
                {"type": "filters.range", "limits": "HeightAboveGround[-1.0:60.0]"},
                {"type": "filters.crop", "polygon": inner.wkt},
            ]
        ),
        arrays=[raw],
    )
    p.execute()
    pts = p.arrays[0]
    del raw
    n_full = len(pts)
    area = inner.area
    gnd_full = int((pts["Classification"] == 2).sum())
    print(
        f"after filters + crop: {n_full:,} points, {n_full / area:.2f} pts/m2 (ground {gnd_full / area:.2f}/m2)",
        flush=True,
    )

    if a.radius:
        p = pdal.Pipeline(json.dumps([{"type": "filters.sample", "radius": a.radius}]), arrays=[pts])
        p.execute()
        pts = p.arrays[0]
        print(f"Poisson thinning r={a.radius} m: {len(pts):,} points, {len(pts) / area:.2f} pts/m2", flush=True)

    hag = np.clip(pts["HeightAboveGround"].astype("float64"), 0, None)
    rgb = ramp(hag)
    if "Red" not in pts.dtype.names:
        pts = rfn.append_fields(pts, ["Red", "Green", "Blue"], [rgb[:, 0], rgb[:, 1], rgb[:, 2]], usemask=False)
    else:
        pts["Red"], pts["Green"], pts["Blue"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    pts["HeightAboveGround"] = hag.astype(pts["HeightAboveGround"].dtype)

    w = pdal.Pipeline(
        json.dumps(
            [
                {
                    "type": "writers.las",
                    "filename": str(LAZ),
                    "compression": "laszip",
                    "minor_version": 4,
                    "dataformat_id": 7,
                    "a_srs": wkt,
                    "extra_dims": "HeightAboveGround=float32",
                    "scale_x": 0.01,
                    "scale_y": 0.01,
                    "scale_z": 0.01,
                    "offset_x": "auto",
                    "offset_y": "auto",
                    "offset_z": "auto",
                    "software_id": "Landon Melesky",
                    "system_id": "Landon Melesky",
                }
            ]
        ),
        arrays=[pts],
    )
    w.execute()

    to4326 = gpd.GeoSeries([inner], crs=hcrs).to_crs(4326).iloc[0]
    cls, cnt = np.unique(pts["Classification"], return_counts=True)
    stats = {
        "segment_id": SEG,
        "lidar_project": LAS_PROJECT,
        "copc_items": [i.id for i in items],
        "item_datetime": sorted(
            {str(i.properties.get("datetime") or i.properties.get("start_datetime")) for i in items}
        ),
        "crs_horizontal": f"{hcrs.name} (EPSG:{hcrs.to_epsg()})",
        "crs_wkt": wkt,
        "dims_in_source": dims_raw,
        "clip_box_native": [list(map(lambda v: round(v, 2), xy)) for xy in inner.exterior.coords[:-1]],
        "clip_box_lonlat": [[round(x, 6), round(y, 6)] for x, y in to4326.exterior.coords[:-1]],
        "clip_area_m2": round(area, 1),
        "length_m": LENGTH,
        "width_m": WIDTH,
        "pad_m": PAD,
        "segment_line_native": [[round(x, 2), round(y, 2)] for x, y in line_n.coords],
        "classes_in_padded_box": classes_raw,
        "classes_kept": list(KEEP),
        "outliers_dropped_padded_box": n_outliers,
        "points_after_filters": n_full,
        "density_after_filters_pts_m2": round(n_full / area, 3),
        "ground_density_pts_m2": round(gnd_full / area, 3),
        "thin_radius_m": a.radius,
        "points_final": int(len(pts)),
        "density_final_pts_m2": round(len(pts) / area, 3),
        "classes_final": {int(k): int(v) for k, v in zip(cls, cnt)},
        "hag_p50_p95_p99_max": [round(float(v), 2) for v in np.percentile(hag, [50, 95, 99, 100])],
        "laz_bytes": LAZ.stat().st_size,
    }
    STATS.write_text(json.dumps(stats, indent=1))
    print(json.dumps({k: v for k, v in stats.items() if k not in ("crs_wkt", "segment_line_native")}, indent=1))


def preview(a):
    env_paths()
    # matplotlib's Agg renderer crashes in the PDAL environment (0xc06d007f on any savefig), so points are splatted with NumPy
    import laspy
    import numpy as np
    from PIL import Image

    st = json.loads(STATS.read_text())
    las = laspy.read(LAZ)
    x, y, z = np.asarray(las.x), np.asarray(las.y), np.asarray(las.z)
    h = np.asarray(las["HeightAboveGround"], dtype="float64")
    rgb = np.stack([np.asarray(las.red), np.asarray(las.green), np.asarray(las.blue)], 1) // 256
    ln = np.array(st["segment_line_native"])
    d = ln[-1] - ln[0]
    d /= np.linalg.norm(d)
    nrm = np.array([-d[1], d[0]])
    c = np.array(st["clip_box_native"]).mean(axis=0)
    u = (x - c[0]) * d[0] + (y - c[1]) * d[1]  # along the pipe
    v = (x - c[0]) * nrm[0] + (y - c[1]) * nrm[1]  # across (+ = left)
    gz = np.percentile(z - h, 2)  # ground level reference
    w = (z - gz) * a.vexag
    # camera behind the start end, raised, a little off the pipe axis so the cut reads as a notch
    az = np.radians(a.azimuth)
    cam = np.array([-LENGTH / 2 - a.back, 0.0, a.height])
    fx, fy = np.cos(az), np.sin(az)
    pu, pv = u - cam[0], v - cam[1]
    depth0 = pu * fx + pv * fy
    side = -pu * fy + pv * fx
    el = np.arctan2(a.height, LENGTH / 2 + a.back)  # look at the box centre
    pw = w - cam[2]
    depth = depth0 * np.cos(el) - pw * np.sin(el)
    up = depth0 * np.sin(el) + pw * np.cos(el)
    ok = depth > 1
    sx, sy, dep, col = -side[ok] / depth[ok], up[ok] / depth[ok], depth[ok], rgb[ok]
    W, H, SS = (
        round(2100 * a.scale),
        round(1200 * a.scale),
        2,
    )  # final size, supersampling (--scale for a sharper still)
    x0, x1 = np.percentile(sx, [0.1, 99.9])
    y0, y1 = np.percentile(sy, [0.05, 99.95])
    m = 0.03
    sc = min((W * SS) * (1 - 2 * m) / (x1 - x0), (H * SS) * (1 - 2 * m) / (y1 - y0))
    px = ((sx - (x0 + x1) / 2) * sc + W * SS / 2).astype(int)
    py = (H * SS / 2 - (sy - (y0 + y1) / 2) * sc).astype(int)
    rad = np.clip(np.round(a.size * 0.9 * sc / dep), 0, round(a.maxrad * a.scale)).astype(
        int
    )  # point footprint about a.size*0.9 m, in pixels
    img = np.empty((H * SS * W * SS, 3), dtype="uint8")
    img[:] = [int(PAGE[i : i + 2], 16) for i in (1, 3, 5)]
    zbuf = np.full(H * SS * W * SS, np.inf)
    offs = [(dx, dy) for dx in range(-rad.max(), rad.max() + 1) for dy in range(-rad.max(), rad.max() + 1)]

    def splat(dx, dy):
        k = np.flatnonzero(rad >= max(abs(dx), abs(dy)))
        qx, qy = px[k] + dx, py[k] + dy
        v = (qx >= 0) & (qx < W * SS) & (qy >= 0) & (qy < H * SS)
        return k[v], qy[v] * (W * SS) + qx[v]

    for dx, dy in offs:  # z-buffer: nearest depth per pixel
        k, q = splat(dx, dy)
        np.minimum.at(zbuf, q, dep[k])
    for dx, dy in offs:
        k, q = splat(dx, dy)
        hit = dep[k] == zbuf[q]
        img[q[hit]] = col[k[hit]]
    out = Path(a.out) if a.out else PNG
    Image.fromarray(img.reshape(H * SS, W * SS, 3)).resize((W, H), Image.LANCZOS).save(out)
    print(f"wrote {out} ({ok.sum():,} points)")


def package(a):
    import arcpy

    arcpy.env.overwriteOutput = True  # rebuilds overwrite our own outputs in scene/
    arcpy.management.CreateLasDataset(
        str(LAZ), str(LASD), compute_stats="COMPUTE_STATS", relative_paths="RELATIVE_PATHS"
    )
    sr = arcpy.Describe(str(LASD)).spatialReference
    print(
        f"LAS dataset CRS: {sr.name} (WKID {sr.factoryCode}); vertical: {getattr(sr.VCS, 'name', None) if sr.VCS else None}"
    )
    out_sr = arcpy.SpatialReference(4326)
    if sr.VCS:
        try:
            out_sr = arcpy.SpatialReference(4326, sr.VCS.factoryCode)
        except Exception as e:
            print(f"vertical kept as input could not be set ({e}); using WGS 1984 horizontal only")
    arcpy.management.CreatePointCloudSceneLayerPackage(
        str(LASD), str(SLPK), out_coor_system=out_sr, attributes="RGB;CLASS_CODE"
    )  # colour = HAG ramp; class to hide ground
    print(arcpy.GetMessages())
    print(f"SLPK {SLPK.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="stage", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--radius", type=float, default=0.0, help="Poisson thinning radius, m (0 = none)")
    pr = sub.add_parser("preview")
    pr.add_argument("--azimuth", type=float, default=14.0, help="camera turn off the pipe axis, degrees")
    pr.add_argument("--height", type=float, default=260.0)
    pr.add_argument("--back", type=float, default=180.0)
    pr.add_argument("--vexag", type=float, default=1.0)
    pr.add_argument("--size", type=float, default=1.2)
    pr.add_argument("--scale", type=float, default=1.0, help="image size x this (cover still: 2.1)")
    pr.add_argument("--maxrad", type=float, default=4.0, help="largest point radius, px at scale 1 (cover still: 7)")
    pr.add_argument("--out", default="", help="output PNG (default preview_407.png)")
    sub.add_parser("package")
    a = ap.parse_args()
    {"fetch": fetch, "preview": preview, "package": package}[a.stage](a)
