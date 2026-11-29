"""Lidar canopy-height profiles across the pipe, checked against SAM 2 and the NAIP NDVI trough (2026-11-18).

Why: the project's headline (1.76% less green) is an average over a 50 m band; the cleared strip inside it was never
measured with an independent instrument (CROSS_EXAM finding C-7). Airborne lidar measures height directly, so a
canopy-height profile across the pipe shows the cut: its width, where it sits relative to the Railroad Commission
(RRC) line, and how tall the vegetation is inside versus beside it.

Sites (rule fixed before any lidar was read): every segment already run through the GeoAI right-of-way finder
(row_finder, 24 segments; row_survey, 60 segments) that lies in the South Central Plains (East Texas forest) or the
Southern Texas Plains (South Texas brush) and has 3DEP lidar, whatever SAM found there. No site is picked by its result.
Plus spill S127 (Chihuahuan Deserts) if 3DEP covers it.

Lidar: USGS 3DEP 2 m DSM minus 2 m DTM (native), from Microsoft Planetary Computer. One 3DEP project per site (the
one covering most of the window; newest on a tie). The PC "dtm" product is misplaced in places (found Nov 15), so only
"dtm-native" is used. Rasters are warped to EPSG:6579 at 2 m, the same frame as row_finder, and offsets use
row_finder.line_frame: + is left of the line's direction, middle 80% of the segment only.

The cut (rule fixed before reading results): median canopy height in 2 m offset bins; "beside" = median of bins
40-150 m from the line on both sides. A cut needs beside >= 2.5 m (otherwise: no canopy to clear against). From the
lowest smoothed bin within 60 m of the line, extend while the smoothed height stays under half of "beside". Width =
extent + 2 m; center = midpoint. A cut that runs to the 150 m edge is flagged "open on one side" (field or pasture).
Agreement with SAM 2 and NDVI uses row_finder's own rule: centers within 20 m.

Run: <geog392-geoai env>/python lidar_profiles.py [--coverage-only | --figures-only ID[,ID...]]
"""

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("GDAL_DATA", str(Path(sys.prefix) / "Library" / "share" / "gdal"))
os.environ.setdefault("PROJ_DATA", str(Path(sys.prefix) / "Library" / "share" / "proj"))

import geopandas as gpd  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import planetary_computer  # noqa: E402
import pystac_client  # noqa: E402
import rasterio  # noqa: E402
import shapely  # noqa: E402
from rasterio.enums import Resampling  # noqa: E402
from rasterio.transform import from_origin  # noqa: E402
from rasterio.vrt import WarpedVRT  # noqa: E402

CODE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(CODE), str(CODE / "geoai")]
from common import config  # noqa: E402
from row_finder import line_frame  # noqa: E402

PROJ = config.P

OUT = PROJ / "outputs" / "publish" / "storymap_2026" / "lidar"
OUT.mkdir(parents=True, exist_ok=True)
GEOAI = PROJ / "outputs" / "geoai"
REGIONS = {"South Central Plains": "East Texas forest", "Southern Texas Plains": "South Texas brush"}
REACH, RES, PAD = 150, 2.0, 20
STAC = "https://planetarycomputer.microsoft.com/api/stac/v1"


def pool() -> gpd.GeoDataFrame:
    parts = []
    for src, f in (
        ("row_finder", GEOAI / "row_finder" / "row_finder_results.csv"),
        ("row_survey", GEOAI / "row_survey" / "results.csv"),
    ):
        t = pd.read_csv(f)
        t["source"] = src
        parts.append(t)
    t = pd.concat(parts, ignore_index=True)
    t = t[t["ecoregion"].isin(REGIONS)].drop_duplicates("segment_id")
    ids = ",".join(f"'{s}'" for s in t["segment_id"])
    seg = gpd.read_file(
        PROJ / "outputs" / "zones" / "sample_v1" / "sample.gpkg", layer="segments", where=f"segment_id IN ({ids})"
    )[["segment_id", "geometry"]]
    return gpd.GeoDataFrame(t.merge(seg, on="segment_id"), geometry="geometry", crs=seg.crs)


def s127() -> gpd.GeoDataFrame | None:
    """Spill S127's own 1 km of its matched RRC line, centered on the spill point."""
    sp = gpd.read_file(PROJ / "outputs" / "zones" / "statewide" / "spills_2010_v2.gpkg", layer="spills_matched")
    sp = sp[sp["spill_id"] == "S127"]
    lines = OUT / "s127_line.gpkg"
    if not lines.exists():
        return gpd.GeoDataFrame(
            {"segment_id": ["S127"], "ecoregion": ["Chihuahuan Deserts"], "source": ["spill"]},
            geometry=[sp.geometry.iloc[0].buffer(500).boundary],
            crs=sp.crs,
        ).iloc[:0]
    ln = gpd.read_file(lines)
    return gpd.GeoDataFrame(
        {"segment_id": ["S127"], "ecoregion": ["Chihuahuan Deserts"], "source": ["spill"]},
        geometry=[ln.geometry.iloc[0]],
        crs=ln.crs,
    )


def project_of(item_id: str) -> str:
    return item_id.split("-dsm-")[0].split("-dtm_native-")[0]


def lidar_items(cat, geom4326):
    out = {}
    for coll, key in (("3dep-lidar-dsm", "dsm"), ("3dep-lidar-dtm-native", "dtm")):
        for it in cat.search(collections=[coll], intersects=geom4326).item_collection():
            out.setdefault(project_of(it.id), {}).setdefault(key, []).append(it)
    return {p: v for p, v in out.items() if "dsm" in v and "dtm" in v}


def mosaic(items, transform, width, height) -> np.ndarray:
    arr = np.full((height, width), np.nan, dtype="float32")
    for it in items:
        with (
            rasterio.open(it.assets["data"].href) as src,
            WarpedVRT(
                src, crs="EPSG:6579", transform=transform, width=width, height=height, resampling=Resampling.bilinear
            ) as vrt,
        ):
            a = vrt.read(1, masked=True).filled(np.nan).astype("float32")
        arr = np.where(np.isnan(arr), a, arr)
    return arr


def cut_from(prof: pd.Series) -> dict:
    smooth = prof.rolling(3, center=True, min_periods=2).mean()
    beside = float(prof[(prof.index.to_series().abs() >= 40)].median())
    res = {
        "canopy_beside_m": beside,
        "canopy_left_m": float(prof[prof.index >= 40].median()),
        "canopy_right_m": float(prof[prof.index <= -40].median()),
    }
    if not beside >= 2.5:
        return res | {"cut_status": "no canopy to clear against"}
    near = smooth[smooth.index.to_series().abs() <= 60]
    low = float(near.idxmin())
    thr = beside / 2
    idx = list(smooth.index)
    i = j = idx.index(low)
    if not smooth.iloc[i] < thr:
        return res | {"cut_status": "no low strip within 60 m"}
    while i > 0 and smooth.iloc[i - 1] < thr:
        i -= 1
    while j < len(idx) - 1 and smooth.iloc[j + 1] < thr:
        j += 1
    lo, hi = idx[i], idx[j]
    status = "open on one side" if (i == 0 or j == len(idx) - 1) else "cut found"
    inside = float(prof[(prof.index >= lo) & (prof.index <= hi)].median())
    return res | {
        "cut_status": status,
        "cut_lo_m": lo,
        "cut_hi_m": hi,
        "cut_width_m": hi - lo + RES,
        "cut_center_m": (lo + hi) / 2,
        "canopy_inside_m": inside,
    }


def cover_cut(cov: pd.Series) -> dict:
    """ADDED AFTER THE FIRST RUN (post hoc, Nov 18): South Texas brush and desert scrub are patchy and low, so the median
    height beside the pipe was under 1 m at every such site and the height rule could not apply. Same rule on woody
    cover instead: share of 2 m cells at least 1 m tall; needs >= 15% cover beside the pipe."""
    smooth = cov.rolling(3, center=True, min_periods=2).mean()
    beside = float(cov[(cov.index.to_series().abs() >= 40)].median())
    res = {"cover_beside": beside}
    if not beside >= 0.15:
        return res | {"cover_status": "too little woody cover"}
    near = smooth[smooth.index.to_series().abs() <= 60]
    idx = list(smooth.index)
    i = j = idx.index(float(near.idxmin()))
    if not smooth.iloc[i] < beside / 2:
        return res | {"cover_status": "no low strip within 60 m"}
    while i > 0 and smooth.iloc[i - 1] < beside / 2:
        i -= 1
    while j < len(idx) - 1 and smooth.iloc[j + 1] < beside / 2:
        j += 1
    lo, hi = idx[i], idx[j]
    return res | {
        "cover_status": "open on one side" if (i == 0 or j == len(idx) - 1) else "cut found",
        "cover_cut_width_m": hi - lo + RES,
        "cover_cut_center_m": (lo + hi) / 2,
        "cover_inside": float(cov[(cov.index >= lo) & (cov.index <= hi)].median()),
        "cover_lo_m": lo,
        "cover_hi_m": hi,
    }


def figure(row, res, prof, cov, chm, tr, line, out: Path):
    """4:3 phone-readable figure (AG-10, 2026-11-21): 8 x 6 in at 200 dpi; photo and height map on top, profile below.
    All text >= 15 pt except the footnote (11 pt). Every number shown comes from res / prof / row."""
    import textwrap
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.patheffects as pe
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    INK, MUTED, PAPER, AMBER, BLUE = "#1C1917", "#4A4542", "#FAF9F6", "#FFD400", "#2166AC"
    plt.rcParams.update(
        {
            "font.family": "Segoe UI",
            "figure.facecolor": PAPER,
            "savefig.facecolor": PAPER,
            "axes.facecolor": PAPER,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.edgecolor": MUTED,
            "font.size": 15,
        }
    )
    W, H, FS = 8.0, 6.0, 15
    fig = plt.figure(figsize=(W, H), dpi=200)

    def axin(x, y, w, h):
        return fig.add_axes([x / W, y / H, w / W, h / H])

    # ---- text built from data
    region = REGIONS.get(row.ecoregion)
    has_cut = "cut_width_m" in res and pd.notna(res.get("cut_width_m"))
    if region == "East Texas forest" and has_cut:
        title = f"{region} ({row.ecoregion}): lidar reads a clearing in the trees"  # no width in the story (LD4)
    elif region == "South Texas brush" and not has_cut:
        if float(prof.max()) < 1.0:
            low = "plants under 1\u00a0m tall"
        else:
            low = "low plants"
            print(
                f"  NOTE {row.segment_id}: median profile max {prof.max():.2f} m is not under 1 m; neutral title wording used",
                flush=True,
            )
        title = f"{region} ({row.ecoregion}): {low}, no tree line to measure a cut against"
    else:
        status = (
            res["cut_status"]
            if not has_cut
            else f"cut {res['cut_width_m']:.0f} m wide, center {res['cut_center_m']:+.0f} m"
        )
        title = f"{row.segment_id} | {row.ecoregion} | lidar: {status}"
    title = textwrap.fill(title, width=-(-len(title) // 2) + 6) if len(title) > 56 else title
    fig.text(0.12 / W, 1 - 0.06 / H, title, ha="left", va="top", fontsize=FS, fontweight="bold", linespacing=1.12)

    sam_ok = pd.notna(getattr(row, "sam_offset_m", np.nan))
    cut_edges = [d for d in (res.get("cut_lo_m"), res.get("cut_hi_m")) if d is not None and pd.notna(d)]
    key = (
        (["amber: lidar cut edges"] if cut_edges else [])
        + (["blue dotted: SAM 2 strip edges"] if sam_ok else [])
        + ["white dashed: mapped line"]
    )
    key_line = "; ".join(key)
    foot = (
        f"Segment {row.segment_id}. USGS 3DEP {res['lidar_project'].replace('USGS_LPC_TX_', '')}, DSM minus DTM, 2 m, Planetary Computer; photo USGS NAIP. "
        + key_line[0].upper()
        + key_line[1:]
        + "."
    )
    rend = fig.canvas.get_renderer()
    lines, cur = [], ""
    for wd in foot.split(" "):
        trial = (cur + " " + wd).strip()
        t_ = fig.text(0, 0, trial, fontsize=11)
        fits = t_.get_window_extent(rend).width <= (W - 0.14) * fig.dpi
        t_.remove()
        if fits or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = wd
    lines.append(cur)
    if len(lines) > 2:
        print(f"  NOTE {row.segment_id}: footnote needs {len(lines)} lines at 11 pt: {lines}", flush=True)
    fig.text(0.1 / W, 0.07 / H, "\n".join(lines), ha="left", va="bottom", fontsize=11, color=MUTED, linespacing=1.2)
    # ---- layout (inches): top row two squares, profile full width below
    S, prof_h = 2.0, 1.22
    foot_top, x_zone, leg_h = 0.50, 0.62, 0.34
    prof_y = foot_top + x_zone
    leg_y = prof_y + prof_h + 0.06
    top_y = leg_y + leg_h + 0.12
    gx = (W - (S + 0.35 + S + 0.12 + 0.17 + 0.78)) / 2
    ax0 = axin(gx, top_y, S, S)
    ax1 = axin(gx + S + 0.35, top_y, S, S)
    cax = axin(gx + 2 * S + 0.35 + 0.12, top_y, 0.17, S)
    p = axin(0.80, prof_y, W - 0.80 - 0.82, prof_h)
    ttl_y = (top_y + S + 0.06) / H

    # ---- maps
    x0, y1 = tr.c, tr.f
    ext = (x0, x0 + chm.shape[1] * RES, y1 - chm.shape[0] * RES, y1)
    mid = line.interpolate(0.5, normalized=True)
    half = 100  # m; the photo chip and lidar window cover at least +/-150 m, so this is a crop, not a new extent
    box = (mid.x - half, mid.x + half, mid.y - half, mid.y + half)
    chip = next(
        (
            q
            for q in (
                GEOAI / "row_finder" / "chips" / f"{row.segment_id}_rgb.tif",
                GEOAI / "row_survey" / "chips" / f"{row.segment_id}_rgb.tif",
                GEOAI / "row_survey" / "chips" / f"{row.segment_id}.tif",
            )
            if q.exists()
        ),
        None,
    )
    if chip:
        with rasterio.open(chip) as src:
            img = np.moveaxis(src.read([1, 2, 3]), 0, -1)
            b = src.bounds
        ax0.imshow(img, extent=(b.left, b.right, b.bottom, b.top))
        t0 = "Aerial photo (NAIP)"
    else:
        t0 = "No NAIP chip on disk"
    im = ax1.imshow(np.clip(chm, 0, 20), extent=ext, cmap="Greens", vmin=0, vmax=12)
    fig.text(ax0.get_position().x0, ttl_y, t0, ha="left", va="bottom", fontsize=FS, fontweight="bold")
    fig.text(
        ax1.get_position().x0,
        ttl_y,
        f"Lidar vegetation\nheight ({res['lidar_date'][:4]})",
        ha="left",
        va="bottom",
        fontsize=FS,
        fontweight="bold",
        linespacing=1.1,
    )
    cb = fig.colorbar(im, cax=cax)
    cb.set_ticks([0, 4, 8, 12])
    cb.ax.tick_params(labelsize=FS, length=3)
    cb.set_label("height, m", fontsize=FS)
    cb.outline.set_edgecolor(MUTED)
    xs, ys = line.xy
    for a in (ax0, ax1):
        for d in cut_edges:
            a.plot(
                *line.offset_curve(float(d)).xy,
                color=AMBER,
                lw=2.8,
                solid_capstyle="butt",
                zorder=3,
                path_effects=[pe.withStroke(linewidth=5.2, foreground=INK)],
            )
        if sam_ok:
            for d in (row.sam_offset_m - row.sam_width_m / 2, row.sam_offset_m + row.sam_width_m / 2):
                a.plot(
                    *line.offset_curve(float(d)).xy,
                    color=BLUE,
                    lw=2.0,
                    ls=(0, (1, 1.9)),
                    dash_capstyle="round",
                    zorder=4,
                    path_effects=[pe.withStroke(linewidth=3.4, foreground="white")],
                )
        a.plot(
            xs,
            ys,
            color="white",
            lw=1.5,
            ls=(0, (4, 2.5)),
            zorder=5,
            path_effects=[pe.withStroke(linewidth=3.6, foreground=INK)],
        )
        a.set_xlim(box[:2])
        a.set_ylim(box[2:])
        a.set_xticks([])
        a.set_yticks([])
        for sp_ in a.spines.values():
            sp_.set_edgecolor(MUTED)
    if region == "South Texas brush" and not has_cut:
        ax1.text(
            0.96,
            0.04,
            "Same 0-12 m scale as\nthe forest site",
            transform=ax1.transAxes,
            ha="right",
            va="bottom",
            fontsize=11,
            color=INK,
            bbox=dict(boxstyle="round,pad=0.25", fc=PAPER, ec=MUTED, lw=0.6, alpha=0.95),
            zorder=10,
        )

    # ---- profile
    handles = []
    p.fill_between(prof.index, prof.values, color="#4d8a4a", alpha=0.35, lw=0)
    handles += p.plot(prof.index, prof.values, color="#2f5e2c", lw=2.2, label="median height")
    if has_cut:
        p.axvspan(res["cut_lo_m"] - 1, res["cut_hi_m"] + 1, color=AMBER, alpha=0.38, lw=0)
    p2 = p.twinx()
    handles += p2.plot(cov.index, cov.values * 100, color=MUTED, lw=1.8, ls=":", label="woody cover")
    p2.set_ylim(0, 100)
    p2.set_yticks([0, 50, 100])
    p2.set_ylabel("woody cover, %", fontsize=FS, labelpad=4)
    p2.tick_params(labelsize=FS)
    p2.spines["top"].set_visible(False)
    p.set_xlim(-REACH, REACH)
    p.set_ylim(bottom=0)
    ytop = p.get_ylim()[1]
    if has_cut:
        handles.append(Patch(fc=AMBER, alpha=0.38, label="lidar cut"))
    if sam_ok:
        p.errorbar(
            [row.sam_offset_m],
            [ytop * 0.92 if ytop > 0 else 1],
            xerr=[[row.sam_width_m / 2], [row.sam_width_m / 2]],
            fmt="o",
            color=BLUE,
            capsize=4,
            lw=2.4,
            ms=6,
        )
        handles.append(Line2D([], [], color=BLUE, marker="o", lw=2.4, ms=6, label="SAM 2 strip"))
    p.axvline(0, color=INK, lw=1.0, ls="--")
    p.set_xticks(range(-150, 151, 50))
    p.set_xticklabels([f"{v:d}".replace("-", "−") for v in range(-150, 151, 50)])
    p.set_xlabel("distance from mapped line, m (+ = left)", fontsize=FS, labelpad=2)
    p.set_ylabel("height, m", fontsize=FS, labelpad=4)
    p.tick_params(labelsize=FS)
    p.spines["top"].set_visible(False)
    fig.legend(
        handles=handles,
        labels=[h.get_label() for h in handles],
        loc="lower center",
        ncol=len(handles),
        fontsize=FS,
        frameon=False,
        bbox_to_anchor=(0.5, leg_y / H),
        handlelength=1.3,
        columnspacing=1.0,
        handletextpad=0.5,
        borderpad=0.1,
    )
    fig.savefig(out, dpi=200)
    plt.close(fig)


def site(cat, row, crs):
    line = shapely.line_merge(row.geometry) if row.geometry.geom_type == "MultiLineString" else row.geometry
    x0, y0, x1, y1 = line.buffer(REACH + PAD).bounds
    w, h = int(np.ceil((x1 - x0) / RES)), int(np.ceil((y1 - y0) / RES))
    tr = from_origin(x0, y1, RES, RES)
    g4326 = gpd.GeoSeries([line.buffer(REACH)], crs=crs).to_crs(4326).iloc[0]
    projs = lidar_items(cat, g4326)
    if not projs:
        return None, None
    best = None
    for p, v in projs.items():
        dsm = mosaic(v["dsm"], tr, w, h)
        cov = float(np.isfinite(dsm).mean())
        when = max(str(i.properties.get("end_datetime") or i.properties.get("datetime") or "") for i in v["dsm"])
        if best is None or (cov, when) > (best[1], best[2]):
            best = (p, cov, when, dsm, v)
    p, cov, when, dsm, v = best
    dtm = mosaic(v["dtm"], tr, w, h)
    chm = dsm - dtm
    off, along, middle = line_frame(line, chm.shape, tr)
    keep = middle & (np.abs(off) <= REACH) & np.isfinite(chm)
    prof = pd.Series(np.clip(chm[keep], 0, None)).groupby(np.round(off[keep] / RES) * RES).median().sort_index()
    meta = {
        "lidar_project": p,
        "lidar_items_dsm": [i.id for i in v["dsm"]],
        "lidar_items_dtm": [i.id for i in v["dtm"]],
        "lidar_date": when[:10],
        "window_lidar_coverage": round(cov, 3),
        "open_ground_p05_m": float(np.nanpercentile(chm, 5)),
        "pixels_used": int(keep.sum()),
    }
    cov = pd.Series((chm[keep] >= 1.0).astype("float32")).groupby(np.round(off[keep] / RES) * RES).mean().sort_index()
    np.savez_compressed(
        OUT / "chm" / f"{row.segment_id}.npz", chm=chm, transform=np.array(tr)[:6], off=off.astype("float32")
    )
    res = meta | cut_from(prof) | cover_cut(cov)
    (OUT / "figures").mkdir(exist_ok=True)
    figure(row, res, prof, cov, chm, tr, line, OUT / "figures" / f"{row.segment_id}.png")
    return res, prof


def figures_only(ids: list[str]):
    """Redraw figures from the cached 2 m rasters (chm\\<id>.npz) and the CSV row; never touches the CSVs or lidar_sources.json,
    never downloads lidar. Checks the recomputed profile against lidar_profile_bins.csv."""
    from affine import Affine

    t = pd.read_csv(OUT / "lidar_profiles.csv", dtype={"lidar_date": str})
    bins = pd.read_csv(OUT / "lidar_profile_bins.csv", index_col="offset_m")
    segs = pool()
    sp = s127()
    if sp is not None and len(sp):
        segs = pd.concat([segs, sp.to_crs(segs.crs)], ignore_index=True)
    for sid in ids:
        r = next(segs[segs["segment_id"] == sid].itertuples(), None)
        c = t[t["segment_id"] == sid]
        if r is None or c.empty:
            print(f"  {sid}: not in segment pool or lidar_profiles.csv", flush=True)
            continue
        z = np.load(OUT / "chm" / f"{sid}.npz")
        chm, tr = z["chm"], Affine(*z["transform"])
        line = shapely.line_merge(r.geometry) if r.geometry.geom_type == "MultiLineString" else r.geometry
        off, along, middle = line_frame(line, chm.shape, tr)
        keep = middle & (np.abs(off) <= REACH) & np.isfinite(chm)
        prof = pd.Series(np.clip(chm[keep], 0, None)).groupby(np.round(off[keep] / RES) * RES).median().sort_index()
        cov = (
            pd.Series((chm[keep] >= 1.0).astype("float32")).groupby(np.round(off[keep] / RES) * RES).mean().sort_index()
        )
        ref = bins[sid].dropna()
        both = prof.index.intersection(ref.index)
        diff = float(np.abs(prof.loc[both].values - ref.loc[both].values).max()) if len(both) else float("nan")
        same_idx = prof.index.equals(ref.index)
        offd = float(np.nanmax(np.abs(off - z["off"])))
        recut = cut_from(prof) | cover_cut(cov)
        row_csv = c.iloc[0].to_dict()
        cmp_keys = [k for k in recut if isinstance(recut[k], (int, float)) and pd.notna(row_csv.get(k, np.nan))]
        dmax = max((abs(recut[k] - float(row_csv[k])) for k in cmp_keys), default=float("nan"))
        print(
            f"  {sid}: PROF CHECK bins {len(both)}/{len(ref)} same index {same_idx}, max abs diff {diff:.2e} "
            f"({'PASS' if diff < 1e-6 and same_idx else 'FAIL'}); pixels_used {int(keep.sum())} vs CSV {int(row_csv['pixels_used'])}; "
            f"cut/cover fields max diff {dmax:.2e}; off vs npz off max diff {offd:.2e}",
            flush=True,
        )
        res = {k: v for k, v in row_csv.items() if pd.notna(v)}
        res["lidar_date"] = str(row_csv["lidar_date"])
        (OUT / "figures").mkdir(exist_ok=True)
        figure(r, res, prof, cov, chm, tr, line, OUT / "figures" / f"{sid}.png")
        print(f"  {sid}: figure written", flush=True)


def main(a):
    if a.figures_only:
        return figures_only([i for i in a.figures_only.split(",") if i])
    (OUT / "chm").mkdir(parents=True, exist_ok=True)
    cat = pystac_client.Client.open(STAC, modifier=planetary_computer.sign_inplace)
    segs = pool()
    sp = s127()
    if sp is not None and len(sp):
        segs = pd.concat([segs, sp.to_crs(segs.crs)], ignore_index=True)
    print(f"{len(segs)} candidate sites: {segs['ecoregion'].value_counts().to_dict()}", flush=True)
    if a.coverage_only:
        for r in segs.itertuples():
            g = gpd.GeoSeries([r.geometry.buffer(REACH)], crs=segs.crs).to_crs(4326).iloc[0]
            print(
                f"  {r.segment_id:22s} {r.ecoregion:22s} {list(lidar_items(cat, g)) or 'NO 3DEP DSM+DTM'}", flush=True
            )
        return
    rows, profs = [], {}
    for r in segs.itertuples():
        try:
            res, prof = site(cat, r, segs.crs)
        except Exception as e:
            print(f"  {r.segment_id}: failed ({type(e).__name__}: {e})", flush=True)
            continue
        if res is None:
            print(f"  {r.segment_id}: no 3DEP lidar", flush=True)
            continue
        out = {
            "segment_id": r.segment_id,
            "source": r.source,
            "ecoregion": r.ecoregion,
            "location_accuracy": getattr(r, "location_accuracy", None),
            "diameter_in": getattr(r, "diameter_in", None),
            "sam_offset_m": getattr(r, "sam_offset_m", np.nan),
            "sam_width_m": getattr(r, "sam_width_m", np.nan),
            "ndvi_offset_m": getattr(r, "ndvi_offset_m", np.nan),
            "ndvi_width_m": getattr(r, "ndvi_width_m", np.nan),
            **res,
        }
        rows.append(out)
        profs[r.segment_id] = prof
        print(
            f"  {r.segment_id} ({r.ecoregion}): {res['cut_status']}, beside {res['canopy_beside_m']:.1f} m"
            + (
                f", cut {res['cut_width_m']:.0f} m wide at {res['cut_center_m']:+.0f} m, inside {res['canopy_inside_m']:.1f} m"
                if "cut_width_m" in res
                else ""
            )
            + f" | cover beside {res['cover_beside']:.0%}: {res['cover_status']}"
            + (
                f", {res['cover_cut_width_m']:.0f} m at {res['cover_cut_center_m']:+.0f} m"
                if "cover_cut_width_m" in res
                else ""
            )
            + f"; SAM {out['sam_offset_m']:+.0f} m",
            flush=True,
        )
    t = pd.DataFrame(rows)
    # one lidar center per site: the height rule where it applies, else the (post hoc) woody-cover rule
    use_cover = t["cut_center_m"].isna() & t.get("cover_cut_center_m", pd.Series(np.nan, index=t.index)).notna()
    t["lidar_rule"] = np.where(
        t["cut_center_m"].notna(), "height", np.where(use_cover, "woody cover (post hoc)", "none")
    )
    t["lidar_center_m"] = t["cut_center_m"].where(t["cut_center_m"].notna(), t.get("cover_cut_center_m"))
    t["lidar_width_m"] = t["cut_width_m"].where(t["cut_center_m"].notna(), t.get("cover_cut_width_m"))
    t["lidar_status"] = t["cut_status"].where(t["lidar_rule"].eq("height"), t["cover_status"])
    for m in ("sam", "ndvi"):
        both = t["lidar_center_m"].notna() & t[f"{m}_offset_m"].notna() & ~t["lidar_status"].eq("open on one side")
        t[f"lidar_vs_{m}_center_m"] = np.where(both, t[f"{m}_offset_m"] - t["lidar_center_m"], np.nan)
        t[f"lidar_agrees_{m}"] = np.where(both, (t[f"lidar_vs_{m}_center_m"].abs() <= 20), pd.NA)
    t.drop(columns=["lidar_items_dsm", "lidar_items_dtm"]).to_csv(OUT / "lidar_profiles.csv", index=False)
    json.dump(
        {
            r["segment_id"]: {k: r[k] for k in ("lidar_project", "lidar_items_dsm", "lidar_items_dtm", "lidar_date")}
            for r in rows
        },
        open(OUT / "lidar_sources.json", "w"),
        indent=1,
    )
    pd.DataFrame(profs).sort_index().to_csv(OUT / "lidar_profile_bins.csv", index_label="offset_m")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--coverage-only", action="store_true")
    ap.add_argument(
        "--figures-only", metavar="ID[,ID...]", help="redraw these figures from the cache only; writes nothing else"
    )
    main(ap.parse_args())
