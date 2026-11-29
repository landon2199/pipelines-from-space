"""Width check: booklets for measuring the cleared pipeline strip by eye, with a ruler on each photo.

Why: the automatic width step is weak. Of the 270 segments in the two right-of-way surveys (row_survey.py, and its
--by diameter run), SAM 2 and the NDVI profile agreed on a strip near the line (centers within 20 m of each other and
under 30 m from the line) for only 61. So three teammates measure every strip by hand. Their edges replace the automatic step in the clearing-width calibration and check SAM 2's
widths and offsets.

What it makes, for each of the 270 segments:
  - a photo turned so the mapped pipeline runs straight up and down the middle: 240 m across the line by 120 m along
    it, centred on the segment's midpoint. The photo is sampled straight from the segment's NAIP chip on the turned
    grid (bilinear interpolation, 0.25 m for the PNGs; 2 x 2 means of those, 0.5 m, for the booklets), not cut from a
    north-up picture. "Up" follows the line's direction over the 120 m shown (the chord of that piece).
  - on it: the mapped line, dashed yellow (it bends where the mapped line bends, and always crosses ruler 0 at
    mid-height), faint gridlines every 10 m, small triangles at mid-height (where to measure), and a ruler along the
    bottom with ticks every 5 m and numbers every 20 m, in meters from the dashed line. No hints: no pipe size, no
    SAM 2 or NDVI result.
  - ruler convention: the photo is turned so the line's digitized direction points DOWN the page. Then the image's
    right is the line's left, so a ruler reading is already an offset in the surveys' sign convention (+ = left of
    the line's digitized direction, as in sam_offset_m and ndvi_offset_m), 1 ruler unit = 1 m, measured from the
    mapped line at the segment's midpoint. A hand measurement converts back as: offset = (left edge + right edge) / 2;
    width = right edge - left edge.
IDs and booklets (one numpy.random.default_rng(--seed), drawn in this order): the 270 segments, sorted by
segment_id, are shuffled and named W001-W270; --shared of them (10) are drawn to go in every booklet, so we can
measure how well people agree; the other 260 are shuffled and split into three (87, 87, 86); each booklet (A1, A2,
A3) is its share plus the shared ones, shuffled. So the booklets hold 97, 97 and 96 photos, every strip is measured
at least once, and the shared ones three times. (90 + 10 per booklet would need 280 strips.)

Reads:
  outputs/geoai/row_survey/results.csv and outputs/geoai/width_survey/results.csv (the 270 segments);
  outputs/geoai/<survey>/chips/<segment_id>_rgb.tif (NAIP RGB, 0.6 m, EPSG:6579);
  outputs/zones/sample_v1/sample.gpkg, layer segments (the lines and pipe sizes; a segment not there is looked up
  in the statewide outputs/zones/statewide/NN_*.gpkg files).
Writes:
  outputs/checks/width_check/: "Width check - Booklet A1.pdf" (and A2, A3; letter, page 1 instructions, then two
  photos a page with the questions under each), "Width check - answers - Booklet A1.xlsx" etc. (one file per booklet, rows in booklet
  order, dropdowns, a width formula) and images/W001.png ... W270.png;
  the key, outputs/checks/width_check/Width check - key.csv (W id, booklet(s), segment, survey, pipe size, accuracy, ecoregion,
  midpoint in EPSG:6579 and lon/lat, the turn, the ruler convention, and the surveys' SAM 2 and NDVI results).
Rerunning with the same seed rebuilds the same IDs and booklets and overwrites these files (it would also overwrite
answers typed into the workbook, so --skip-workbook keeps it).

Usage (the project venv is enough; no GPU; two or three minutes), from the code folder:
    python geoai/width_check.py [--seed 392] [--shared 10] [--width 240] [--height 120] [--skip-workbook] [--key PATH]
    python geoai/width_check.py --short   the short check (Oct 19): 20-24 photos a person, the strips behind the ~9%
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyogrio  # noqa: E402
import rasterio  # noqa: E402
import shapely  # noqa: E402
from matplotlib import patheffects as pe  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Polygon, Rectangle  # noqa: E402
from openpyxl import Workbook  # noqa: E402
from openpyxl.styles import Alignment, Font, PatternFill  # noqa: E402
from openpyxl.worksheet.datavalidation import DataValidation  # noqa: E402
from PIL import Image  # noqa: E402
from pyproj import Transformer  # noqa: E402
from rasterio.windows import Window  # noqa: E402
from scipy.ndimage import map_coordinates  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.config import P, S, SAMPLE  # noqa: E402

GEOAI = P / "outputs" / "geoai"
SURVEYS = ["row_survey", "width_survey"]
OUT = P / "outputs" / "checks" / "width_check"
KEY = OUT / "Width check - key.csv"
BOOKLETS = ["A1", "A2", "A3"]
SEG_COLS = ["segment_id", "diameter_class", "diameter_in", "location_accuracy", "ecoregion"]
RESULT_COLS = [
    "sam_offset_m",
    "sam_width_m",
    "ndvi_offset_m",
    "ndvi_width_m",
    "checkpoint",
    "offset_m",
    "photo_check_first",
]

INK, GRAY, GOLD, MAROON, MARK = (
    "#1a1a1a",
    "#5a5a5a",
    "#FFD700",
    "#500000",
    "#c51b7d",
)  # MARK: magenta, safe for color blindness
MINUS = "−"
LETTER = (8.5, 11.0)
plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "axes.linewidth": 0.8})


# ----------------------------------------------------------------------------------------------- the 270 segments
def load_strips() -> tuple[pd.DataFrame, dict]:
    """The surveyed segments with their pipe sizes, lines and chips, sorted by segment_id."""
    t = pd.concat([pd.read_csv(GEOAI / s / "results.csv").assign(survey=s) for s in SURVEYS], ignore_index=True)
    if t["segment_id"].duplicated().any():
        raise SystemExit(f"segments in both surveys: {sorted(t.loc[t['segment_id'].duplicated(), 'segment_id'])}")
    ids = sorted(t["segment_id"])
    where = "segment_id IN ({})".format(",".join(f"'{i}'" for i in ids))
    seg = pyogrio.read_dataframe(SAMPLE / "sample.gpkg", layer="segments", columns=SEG_COLS, where=where)
    for gpkg in sorted(S.glob("[0-9][0-9]_*.gpkg")):  # any segment not in the sample: the statewide files
        missing = sorted(set(ids) - set(seg["segment_id"]))
        if not missing:
            break
        w = "segment_id IN ({})".format(",".join(f"'{i}'" for i in missing))
        seg = pd.concat([seg, pyogrio.read_dataframe(gpkg, layer="segments", columns=SEG_COLS, where=w)])
    missing = sorted(set(ids) - set(seg["segment_id"]))
    if missing:
        raise SystemExit(f"{len(missing)} segments have no line in the sample or statewide files: {missing}")
    seg = seg.drop_duplicates("segment_id").set_index("segment_id")
    lines = {i: (shapely.line_merge(g) if g.geom_type == "MultiLineString" else g) for i, g in seg.geometry.items()}
    # the accuracy survey's results have no diameter_class: take the attributes from the segments for both surveys
    t = t.drop(columns=[c for c in SEG_COLS[1:] if c in t]).join(seg.drop(columns="geometry"), on="segment_id")
    t["chip"] = [GEOAI / s / "chips" / f"{i}_rgb.tif" for s, i in zip(t["survey"], t["segment_id"])]
    no_chip = t.loc[~t["chip"].map(Path.exists), "segment_id"].tolist()
    if no_chip:
        raise SystemExit(f"{len(no_chip)} segments have no RGB chip: {no_chip}")
    return t.sort_values("segment_id").reset_index(drop=True), lines


def assign(t: pd.DataFrame, seed: int, n_shared: int) -> tuple[pd.DataFrame, dict]:
    """W ids and the three booklets (see the module docstring for the order of the random draws)."""
    rng = np.random.default_rng(seed)
    t = t.iloc[rng.permutation(len(t))].reset_index(drop=True)
    t.insert(0, "W_id", [f"W{i + 1:03d}" for i in range(len(t))])
    shared = np.sort(rng.choice(len(t), size=n_shared, replace=False))
    rest = rng.permutation(np.setdiff1d(np.arange(len(t)), shared))
    booklets = {}
    for name, own in zip(BOOKLETS, np.array_split(rest, len(BOOKLETS))):
        booklets[name] = t.loc[rng.permutation(np.concatenate([own, shared])), "W_id"].tolist()
    t["shared"] = t.index.isin(shared)
    t["booklets"] = [";".join(b for b in BOOKLETS if w in booklets[b]) for w in t["W_id"]]
    return t, booklets


# --------------------------------------------------------------------------------------------- the turned photo
def frame(line, height: float) -> dict:
    """The midpoint, the image's up and right directions (unit vectors in EPSG:6579) and the line in the photo."""
    s = line.length / 2
    half = min(height / 2, s)
    a, b, m = line.interpolate(s - half), line.interpolate(s + half), line.interpolate(s)
    t = np.array([b.x - a.x, b.y - a.y])
    t /= np.linalg.norm(t)  # the line's digitized direction over the piece shown
    up, right = -t, np.array([-t[1], t[0]])  # down the page = digitized direction; right = its left
    # the mapped line in the photo's frame (u across, v up), every meter, a little past the top and bottom
    reach = min(height / 2 + 10, s)
    along = shapely.line_interpolate_point(line, np.linspace(s - reach, s + reach, int(2 * reach) + 1))
    xy = shapely.get_coordinates(along) - [m.x, m.y]
    uv = np.column_stack([xy @ right, xy @ up])
    inside = np.abs(uv[:, 1]) <= height / 2
    bearing = float(np.degrees(np.arctan2(t[0], t[1])) % 360)
    return {
        "mx": m.x,
        "my": m.y,
        "up": up,
        "right": right,
        "uv": uv,
        "line_bearing_deg": bearing,
        "image_up_bearing_deg": (bearing + 180) % 360,
        "line_max_dev_m": float(np.abs(uv[inside, 0]).max()),
    }


def turned_photo(chip: Path, f: dict, width: float, height: float, pixel: float) -> np.ndarray:
    """RGB (0-1) sampled from the chip on the turned grid: rows run top to bottom, columns left to right."""
    u = (np.arange(round(width / pixel)) + 0.5) * pixel - width / 2
    v = height / 2 - (np.arange(round(height / pixel)) + 0.5) * pixel
    U, V = np.meshgrid(u, v)
    X = f["mx"] + U * f["right"][0] + V * f["up"][0]
    Y = f["my"] + U * f["right"][1] + V * f["up"][1]
    with rasterio.open(chip) as src:
        c, r = ~src.transform * (np.array([X.min(), X.max()]), np.array([Y.max(), Y.min()]))
        c0, r0 = int(np.floor(c[0])) - 2, int(np.floor(r[0])) - 2
        win = Window(c0, r0, int(np.ceil(c[1])) + 2 - c0, int(np.ceil(r[1])) + 2 - r0)
        img = src.read([1, 2, 3], window=win, boundless=True, fill_value=0).astype("float32")
        cols, rows = ~src.window_transform(win) * (X, Y)
    # map_coordinates puts pixel centres on whole numbers; the affine puts them on half numbers
    rgb = np.stack([map_coordinates(b, [rows - 0.5, cols - 0.5], order=1, mode="constant", cval=0) for b in img], -1)
    valid = rgb.max(-1) > 0
    lo, hi = np.percentile(rgb[valid], [0.5, 99.5]) if valid.any() else (0, 255)
    return np.clip((rgb - lo) / max(hi - lo, 1), 0, 1)  # one stretch for all three bands keeps the colors


# --------------------------------------------------------------------------------------------------- drawing
def draw_photo(ax, rgb, width, height, uv=None, interpolation="antialiased"):
    """The photo, gridlines, the mapped line (uv; straight down the middle if None) and the mid-height triangles."""
    hw, hh = width / 2, height / 2
    ax.imshow(rgb, extent=(-hw, hw, -hh, hh), interpolation=interpolation)
    ax.set_xlim(-hw, hw)
    ax.set_ylim(-hh, hh)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color(INK)
    halo = [pe.Stroke(linewidth=1.6, foreground="black", alpha=0.18), pe.Normal()]
    for x in range(-int(hw) + 10, int(hw), 10):
        if x:
            ax.axvline(x, color="white", lw=0.6, alpha=0.62 if x % 20 == 0 else 0.42, path_effects=halo)
    u, v = (uv[:, 0], uv[:, 1]) if uv is not None else ([0, 0], [-hh - 5, hh + 5])
    ax.plot(
        u,
        v,
        color=GOLD,
        lw=1.3,
        dashes=(5, 3.5),
        solid_capstyle="butt",
        path_effects=[pe.Stroke(linewidth=2.7, foreground="black", alpha=0.8), pe.Normal()],
    )
    for side in (-1, 1):  # triangles at mid-height, outside the photo
        x0 = side * hw
        ax.add_patch(
            Polygon(
                [(x0 + side * 4.5, 2.6), (x0 + side * 0.4, 0), (x0 + side * 4.5, -2.6)],
                closed=True,
                color=INK,
                clip_on=False,
                lw=0,
            )
        )


def ruler_label(x: int) -> str:
    return "0" if x == 0 else (f"{MINUS}{-x}" if x < 0 else f"+{x}")


def draw_ruler(ax, width, fontsize, caption=True):
    """A ruler under the photo: ticks every 5 m, numbers every 20 m, in meters from the dashed line."""
    hw = width / 2
    ax.set_xlim(-hw, hw)
    ax.set_ylim(-1, 0)
    ax.axis("off")
    ax.plot([-hw, hw], [0, 0], color=INK, lw=1.1, solid_capstyle="butt", clip_on=False)
    for x in range(-int(hw), int(hw) + 1, 5):
        major, mid = x % 20 == 0, x % 10 == 0
        ax.plot(
            [x, x],
            [0, -(0.36 if major else 0.25 if mid else 0.15)],
            color=INK,
            lw=1.0 if major else 0.75,
            solid_capstyle="butt",
            clip_on=False,
        )
        if major:
            ax.text(
                x,
                -0.42,
                ruler_label(x),
                ha="center",
                va="top",
                fontsize=fontsize,
                color=INK,
                fontweight="bold" if x == 0 else "normal",
                clip_on=False,
            )
    if caption:
        ax.text(
            0,
            -1.0,
            f"meters from the dashed line  (left of it {MINUS}, right of it +)",
            ha="center",
            va="bottom",
            fontsize=fontsize * 0.82,
            color=GRAY,
        )


def strip_png(path: Path, w_id: str, rgb, uv, width, height):
    fw, pw, ph, top, rh, pad = 8.0, 7.6, 7.6 * height / width, 0.5, 0.62, 0.06
    fh = top + ph + rh + pad
    fig = plt.figure(figsize=(fw, fh), dpi=150)
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([(fw - pw) / 2 / fw, (rh + pad) / fh, pw / fw, ph / fh])
    draw_photo(ax, rgb, width, height, uv)
    draw_ruler(fig.add_axes([(fw - pw) / 2 / fw, pad / fh, pw / fw, rh / fh]), width, 9.5)
    fig.text((fw - pw) / 2 / fw, 1 - 0.1 / fh, w_id, ha="left", va="top", fontsize=17, fontweight="bold", color=INK)
    fig.canvas.draw()  # saved as RGB without the alpha band: ~15% smaller
    Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]).save(path, optimize=True)
    plt.close(fig)


# ------------------------------------------------------------------------------------------------- booklets
def place(fig, x, y_top, w, h):
    """An axes placed in inches from the page's top-left corner."""
    W, H = fig.get_size_inches()
    return fig.add_axes([x / W, 1 - (y_top + h) / H, w / W, h / H])


def text_at(fig, x, y_top, s, **kw):
    """Text placed in inches from the page's top-left corner; returns its right end in inches."""
    W, H = fig.get_size_inches()
    t = fig.text(x / W, 1 - y_top / H, s, va=kw.pop("va", "top"), **kw)
    return fig.transFigure.inverted().transform(t.get_window_extent(fig.canvas.get_renderer()))[1, 0] * W


def footer(fig, booklet, page, pages):
    text_at(
        fig,
        LETTER[0] / 2,
        10.62,
        f"Width check  ·  Booklet {booklet}  ·  page {page} of {pages}",
        ha="center",
        fontsize=8,
        color=GRAY,
    )


def example_photo(width, height):
    """A made-up photo for the instructions: brush with a cleared band from -35 to -10 m."""
    rng = np.random.default_rng(0)  # its own generator: the ID draws stay untouched
    ny, nx = int(height * 2), int(width * 2)
    yy, xx = np.mgrid[0:ny, 0:nx]
    u = (xx + 0.5) / 2 - width / 2
    canopy = np.zeros((ny, nx))
    for cx, cy, r in zip(rng.uniform(0, nx, 700), rng.uniform(0, ny, 700), rng.uniform(3, 9, 700)):
        canopy = np.maximum(canopy, np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * r**2))))
    clear = 1 / (1 + np.exp(-(u + 35) / 1.2)) * (1 - 1 / (1 + np.exp(-(u + 10) / 1.2)))
    canopy *= 1 - clear
    ground = np.array([0.76, 0.70, 0.55]) + rng.normal(0, 0.025, (ny, nx, 1))
    grass = np.array([0.72, 0.72, 0.55]) + rng.normal(0, 0.02, (ny, nx, 1))
    base = ground * (1 - clear[..., None]) + grass * clear[..., None]
    tree = np.array([0.22, 0.32, 0.18]) + rng.normal(0, 0.02, (ny, nx, 1))
    return np.clip(base * (1 - canopy[..., None]) + tree * canopy[..., None], 0, 1)


def instructions_page(booklet, n, width, height, short=None):
    """Page 1 of a booklet; short (a dict: name, n, shared, due) makes page 1 of the short check instead."""
    fig = plt.figure(figsize=LETTER)
    x0, x1, fs = 0.75, LETTER[0] - 0.75, 9.2
    lh = fs * 1.40 / 72
    y = 0.55
    renderer = fig.canvas.get_renderer()

    def wrap(s, width_in):
        """Greedy word wrap by measured text width."""
        lines, cur = [], ""
        probe = fig.text(0, 0, "", fontsize=fs)
        for word in s.split():
            trial = f"{cur} {word}".strip()
            probe.set_text(trial)
            if cur and probe.get_window_extent(renderer).width / fig.dpi > width_in:
                lines.append(cur)
                cur = word
            else:
                cur = trial
        probe.remove()
        return lines + [cur]

    def heading(s):
        nonlocal y
        y += 0.07
        text_at(fig, x0, y, s, fontsize=11.5, fontweight="bold", color=MAROON)
        y += 0.235

    def para(s, indent=0.0, bullet=None, after=0.035):
        nonlocal y
        for k, line in enumerate(wrap(s, x1 - x0 - indent)):
            if bullet and k == 0:
                text_at(fig, x0 + indent - 0.16, y, bullet, fontsize=fs, color=INK)
            text_at(fig, x0 + indent, y, line, fontsize=fs, color=INK)
            y += lh
        y += after

    title = f"Short width check  ·  {booklet} ({short['name']})" if short else f"Width check  ·  Booklet {booklet}"
    text_at(fig, x0, y, title, fontsize=20, fontweight="bold", color=INK)
    y += 0.42
    sub = (
        f"The cleared strip over buried pipelines  ·  {n} photos  ·  about 30–40 minutes"
        if short
        else f"Measuring the cleared strip over buried pipelines  ·  GEOG 392 Group 10  ·  {n} photos"
    )  # full booklets
    text_at(fig, x0, y, sub, fontsize=10.5, color=GRAY)
    y += 0.24

    heading("What you're looking at")
    if short:
        para(
            f"Aerial photos ({width:.0f} × {height:.0f} m, about 0.6 m detail) over buried pipelines, turned so the "
            "mapped line (dashed yellow) runs up and down the middle; north is usually not up."
        )
    else:
        para(
            f"Each photo is a {width:.0f} m wide × {height:.0f} m tall piece of an aerial photo (NAIP, about 0.6 m "
            "detail) over a buried pipeline. It is turned so the pipeline's mapped line, the dashed yellow line, runs "
            "up and down the middle, so north is usually not up."
        )
    heading("What a cleared strip looks like")
    para(
        "A straight band crossing the photo from top to bottom where trees and shrubs were removed, or where the "
        "ground looks different (lighter, grassier, smoother, or another color), with about the same width all the "
        "way down. It may NOT be on the dashed line: the mapped lines can be off by tens of meters, sometimes "
        "100 m or more, so check the whole photo. In grassland or fields there is often nothing to see. That's fine."
    )
    heading("How to measure")
    para(
        "1.  Find the strip's two edges, where the trees, brush or different-looking ground start again. Use the "
        "edge of the tree and shrub crowns, not their shadows; ignore a lone bush inside the strip.",
        after=0.0,
    )
    para(
        "2.  At mid-height (level with the small black triangles), follow each edge straight down to the ruler. "
        "The faint white lines, every 10 m, help.",
        after=0.0,
    )
    para(
        f"3.  Read the ruler at each edge to the nearest meter, estimating between the 5 m ticks (zoom in on "
        f"screen). Left of the dashed line is negative ({MINUS}40), right of it positive (+40). The spreadsheet "
        "works out the width."
    )
    eh_m = 40  # the worked example
    ew = 5.9
    eh = ew * eh_m / width
    ex = (LETTER[0] - ew) / 2
    y += 0.04
    ax = place(fig, ex, y, ew, eh)
    draw_photo(ax, example_photo(width, eh_m), width, eh_m)
    for xv in (-35, -10):
        ax.plot(
            [xv, xv],
            [-eh_m / 2, eh_m / 2],
            color=MARK,
            lw=1.6,
            ls=(0, (2, 1.5)),
            path_effects=[pe.Stroke(linewidth=3.2, foreground="white", alpha=0.85), pe.Normal()],
        )
    rax = place(fig, ex, y + eh, ew, 0.46)
    draw_ruler(rax, width, 7.5, caption=False)
    for xv, lab, ha in ((-35, f"left edge = {MINUS}35", "right"), (-10, f"right edge = {MINUS}10", "left")):
        rax.annotate(
            lab,
            xy=(xv, 0),
            xytext=(xv + (-11 if ha == "right" else 11), -1.0),
            ha=ha,
            va="bottom",
            fontsize=8,
            color=MARK,
            fontweight="bold",
            arrowprops=dict(arrowstyle="-|>", color=MARK, lw=1.0, shrinkA=0, shrinkB=0),
        )
    text_at(
        fig,
        LETTER[0] / 2,
        y + eh + 0.50,
        f"Example (a made-up photo): left edge {MINUS}35, right edge {MINUS}10, so the strip is 25 m wide.",
        ha="center",
        fontsize=8.5,
        color=GRAY,
        style="italic",
    )
    y += eh + 0.70

    heading("When it's not clear")
    unclear = (
        "No strip? Answer No. Can't tell? Answer Unsure. Both are useful answers; leave the edges blank.",
        "Two or more strips? Measure the one that looks most like a pipeline clearing (straight, even width, "
        "crossing the whole photo); if they look alike, the one nearest the dashed line. Note “two "
        "strips.”",
        "A road or fence along the strip? Measure the whole cleared band and note “road” or “fence.”",
        "Only one edge, like a field edge (crop on one side, brush on the other)? That's not a strip: answer "
        "No or Unsure and note “field edge.”",
        "Runs off the side of the photo? Fill in the edge you can see, leave the other blank, note “off photo.”",
        "Crosses at a clear slant, not up and down? Probably a road or another line: answer Unsure and note "
        "“slanted.” A slight lean, or a bend that follows the dashed line, is fine: measure at "
        "mid-height.",
    )
    for s in unclear[:4] if short else unclear:  # the short check's strips are on the photo, not slanted
        para(s, indent=0.2, bullet="•", after=0.01)
    if short:
        for s in (
            "Sparse shrubs, no solid tree line? Draw the edge as a straight line through the nearest shrubs on "
            "each side; a row of bushes along the strip counts as an edge.",
            "Several parallel tracks inside one lighter band? Measure the whole band and note “tracks.”",
            "The dashed line bends? Still read the ruler numbers straight below each edge.",
            "Can place both edges but not sure? Give the numbers and say “sure 1”. Say “unsure” only "
            "when you can't place the edges.",
        ):
            para(s, indent=0.2, bullet="•", after=0.01)
        y += 0.03
        heading("Answering: one line per photo in the group chat")
        para(
            f"Like this (a made-up photo): “W000: {MINUS}12, +14, sure 2” (left edge, right edge, how sure: "
            "1 = guess, 2 = fairly sure, 3 = very sure). No strip: “W000: no”. Can't tell: “W000: unsure”. "
            "Paste all your lines in one message. Prefer a "
            f"spreadsheet? Type them into “Width check - answers - Booklet {booklet}”: find each W number with "
            "Ctrl+F and ignore its Page column."
        )
        heading("Why these photos, and time")
        para(
            f"These {short['n']} strips are behind the “≈9% less green in the cleared strip” on our slides; "
            "the computer's two width measurements often disagree by 10 m or more. Nothing is graded. About "
            f"30–40 minutes (two sittings is fine); please reply by {short['due']}. Sharper photos: images folder."
        )
        return fig, y
    y += 0.03
    heading("Answering")
    para(
        "For each photo: (1) Do you see a cleared strip crossing top to bottom? Yes / No / Unsure. (2) The left "
        "and right edges, in meters on the ruler. (3) How sure? 1 = guess, 2 = fairly sure, 3 = very sure. "
        "(4) Notes: anything odd (road, fence, two strips, field edge, off photo)."
    )
    para(
        f"Type the answers into your own file, “Width check - answers - Booklet {booklet}.” Its rows "
        "are in this booklet's order and its Page column says where each photo is; dropdowns fill in the choices "
        "and the width fills itself in. Jotting on a printout first is fine too."
    )
    heading("Time")
    para(
        "About 45–60 minutes, roughly 30 seconds a photo: go with your first good look. Do as many as you can "
        "before our next call. Please work on your own and don't compare answers yet: a few photos are in every "
        "booklet on purpose, so we can see how closely we agree. Tip: zoom in on screen; the ruler stays sharp."
    )
    return fig, y


def boxes(fig, x, y, labels, fs, gap=0.13):
    """Tick boxes with labels in a row, the text's top y inches from the page top; returns the x after the last."""
    W, H = fig.get_size_inches()
    s = 0.105
    for k, lab in enumerate(labels):
        fig.add_artist(
            Rectangle(
                (x / W, 1 - (y + s + 0.012) / H), s / W, s / H, fill=False, lw=0.8, ec=INK, transform=fig.transFigure
            )
        )
        x = text_at(fig, x + s + 0.05, y, lab, fontsize=fs, color=INK) + (gap if k < len(labels) - 1 else 0)
    return x


def blank(fig, x0, x1, y):
    """A write-in line under text whose top is y inches from the page top."""
    W, H = fig.get_size_inches()
    fig.add_artist(Line2D([x0 / W, x1 / W], [1 - (y + 0.13) / H] * 2, lw=0.7, color=INK, transform=fig.transFigure))


def strip_block(fig, y0, w_id, k, n, rgb, uv, width, height):
    """One photo, its ruler and the four questions, starting y0 inches from the top of the page."""
    pw = 7.0
    ph = pw * height / width
    x = (LETTER[0] - pw) / 2
    text_at(fig, x, y0, w_id, fontsize=15, fontweight="bold", color=INK)
    text_at(fig, x + pw, y0 + 0.06, f"photo {k} of {n}", ha="right", fontsize=8.5, color=GRAY)
    draw_photo(place(fig, x, y0 + 0.34, pw, ph), rgb, width, height, uv, interpolation="none")
    draw_ruler(place(fig, x, y0 + 0.34 + ph, pw, 0.50), width, 8.5)
    fs, q1, q2 = 9, y0 + 0.34 + ph + 0.64, y0 + 0.34 + ph + 0.97
    kw = dict(fontsize=fs, color=INK)
    end1 = boxes(
        fig, text_at(fig, x, q1, "1  Cleared strip, top to bottom?", **kw) + 0.12, q1, ["Yes", "No", "Unsure"], fs
    )
    end3 = boxes(
        fig, text_at(fig, x, q2, "3  How sure?", **kw) + 0.12, q2, ["1 guess", "2 fairly sure", "3 very sure"], fs
    )
    xr = max(end1, end3) + 0.25
    e = text_at(fig, xr, q1, "2  Left edge", **kw)
    blank(fig, e + 0.05, e + 0.5, q1)
    e = text_at(fig, text_at(fig, e + 0.54, q1, "m", **kw) + 0.2, q1, "Right edge", **kw)
    blank(fig, e + 0.05, e + 0.5, q1)
    text_at(fig, e + 0.54, q1, "m", **kw)
    blank(fig, text_at(fig, xr, q2, "4  Notes", **kw) + 0.06, x + pw, q2)


def booklet_pdf(path, booklet, order, photos, frames, width, height):
    n = len(order)
    pages = 1 + (n + 1) // 2
    meta = {
        "Title": f"Width check - Booklet {booklet}",
        "Author": "GEOG 392 Group 10",
        "Subject": "Measuring the cleared pipeline right-of-way by eye",
    }
    with PdfPages(path, metadata=meta) as pdf:
        fig, y = instructions_page(booklet, n, width, height)
        if y > 10.6:
            print(f"  note: the instructions run to {y:.2f} in, past the footer; check page 1 of booklet {booklet}")
        footer(fig, booklet, 1, pages)
        pdf.savefig(fig)
        plt.close(fig)
        for p in range(0, n, 2):
            fig = plt.figure(figsize=LETTER)
            for j, w_id in enumerate(order[p : p + 2]):
                strip_block(fig, 0.45 + j * 5.12, w_id, p + j + 1, n, photos[w_id], frames[w_id]["uv"], width, height)
            footer(fig, booklet, p // 2 + 2, pages)
            pdf.savefig(fig)
            plt.close(fig)
    return pages


# -------------------------------------------------------------------------------------------------- workbook
def workbook(path, booklets, half):
    """One tab per booklet, rows in booklet order, with dropdowns, number checks and the width formula."""
    wb = Workbook()
    wb.remove(wb.active)
    head = ["ID", "Page", "Cleared strip?", "Left edge (m)", "Right edge (m)", "Width (m)", "How sure?", "Notes"]
    widths = [8, 7, 15, 14, 14, 11, 11, 60]
    for b, order in booklets.items():
        ws = wb.create_sheet(f"Booklet {b}")
        ws.append(head)
        for k, w_id in enumerate(order):
            r = k + 2
            ws.append([w_id, k // 2 + 2, None, None, None, f'=IF(OR(D{r}="",E{r}=""),"",ABS(E{r}-D{r}))', None, None])
        last = len(order) + 1
        for c, wdt in zip("ABCDEFGH", widths):
            ws.column_dimensions[c].width = wdt
        for cell in ws[1]:
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor="500000")
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        ws.row_dimensions[1].height = 22
        for row in ws.iter_rows(min_row=2, max_row=last):
            row[0].font = Font(bold=True)
            row[1].font = Font(color="808080")
            for cell in row[:7]:
                cell.alignment = Alignment(horizontal="center")
            row[5].number_format = "0"
            row[5].fill = PatternFill("solid", fgColor="F2F2F2")
        ws.freeze_panes = "A2"
        edge = dict(
            type="decimal",
            operator="between",
            formula1=f"{-half:g}",
            formula2=f"{half:g}",
            allow_blank=True,
            showErrorMessage=True,
            error=f"The ruler runs from -{half:g} to +{half:g} m. Use a minus sign for the left of the dashed line.",
        )
        dvs = [
            (
                "C",
                DataValidation(
                    type="list",
                    formula1='"Yes,No,Unsure"',
                    allow_blank=True,
                    showErrorMessage=True,
                    errorTitle="Cleared strip?",
                    error="Pick Yes, No or Unsure.",
                    promptTitle="Cleared strip?",
                    prompt="Yes, No or Unsure (Unsure is a useful answer)",
                ),
            ),
            (
                "D",
                DataValidation(
                    **edge,
                    errorTitle="Left edge",
                    promptTitle="Left edge (m)",
                    prompt="Ruler reading at the strip's left edge (left of the dashed line is negative)",
                ),
            ),
            (
                "E",
                DataValidation(
                    **edge,
                    errorTitle="Right edge",
                    promptTitle="Right edge (m)",
                    prompt="Ruler reading at the strip's right edge",
                ),
            ),
            (
                "G",
                DataValidation(
                    type="list",
                    formula1='"1,2,3"',
                    allow_blank=True,
                    showErrorMessage=True,
                    errorTitle="How sure?",
                    error="Pick 1, 2 or 3.",
                    promptTitle="How sure?",
                    prompt="1 = guess, 2 = fairly sure, 3 = very sure",
                ),
            ),
        ]
        for col, dv in dvs:
            dv.showInputMessage = True
            ws.add_data_validation(dv)
            dv.add(f"{col}2:{col}{last}")
    wb.save(path)


# ------------------------------------------------------------------------------------------------------- main
# ------------------------------------------------------------------------------------------- the short check
SHORT_NAMES = {"A1": "Checker 1", "A2": "Checker 2", "A3": "Checker 3"}
SHORT_DUE = "Sunday, Oct 25"
SHORT_N = 10  # photos a person (Oct 20: a simpler check)
STRAIGHT_M = 5.0  # Oct 20: mapped lines often curve, so only strips whose line bends under 5 m


def short_page1(booklet: str, name: str, n: int, width: float, height: float):
    """Page 1 of the simple width check: why it matters, three steps, one worked example, four tips. Large type."""
    fig = plt.figure(figsize=LETTER)
    x0, x1 = 0.7, LETTER[0] - 0.7
    renderer = fig.canvas.get_renderer()

    def wrap(s, fs, width_in):
        lines, cur = [], ""
        probe = fig.text(0, 0, "", fontsize=fs)
        for word in s.split():
            trial = f"{cur} {word}".strip()
            probe.set_text(trial)
            if cur and probe.get_window_extent(renderer).width / fig.dpi > width_in:
                lines.append(cur)
                cur = word
            else:
                cur = trial
        probe.remove()
        return lines + [cur]

    def para(y, s, fs=13, indent=0.0, bold=False, color=INK, lead=1.38):
        for line in wrap(s, fs, x1 - x0 - indent):
            text_at(fig, x0 + indent, y, line, fontsize=fs, color=color, fontweight="bold" if bold else "normal")
            y += fs * lead / 72
        return y

    y = 0.6
    text_at(fig, x0, y, f"Width check: measure {n} cleared strips", fontsize=22, fontweight="bold", color=INK)
    y += 0.45
    text_at(fig, x0, y, f"Booklet {booklet} ({name})  ·  about 15 minutes  ·  due {SHORT_DUE}", fontsize=13, color=GRAY)
    y += 0.45
    box_top = y
    y = para(y + 0.15, "Why it matters", fs=15, indent=0.2, bold=True, color=MAROON)
    y = para(
        y + 0.02,
        "The “about 9% less green” on our slides depends on how wide pipeline clearings are. The computer "
        "measured these strips two ways that disagree by 10 m or more. Your measurements decide which is right, so "
        "the number we show at TxGIS Day is checked by people, not just by a program. (If the strips are narrower "
        "than the computer thinks, the number is about 11%; if wider, about 7%.)",
        fs=13,
        indent=0.2,
    )
    fig.add_artist(
        Rectangle(
            (x0 / LETTER[0], 1 - (y + 0.12) / LETTER[1]),
            (x1 - x0) / LETTER[0],
            (y + 0.12 - box_top) / LETTER[1],
            transform=fig.transFigure,
            fc="#f4eeee",
            ec="none",
            zorder=-1,
        )
    )
    y += 0.4
    y = para(y, "How to measure", fs=15, bold=True, color=MAROON)
    for k, s in enumerate(
        [
            "Find the cleared strip: a straight band with no trees or brush, running from top to bottom. "
            "It may not sit on the yellow dashed line: that line is where the map puts the pipe, "
            "and maps are often off.",
            "At the small black triangles (halfway down), read the ruler number under the strip's left "
            "edge and under its right edge. The dashed line is 0; numbers left of it are minus.",
            "Write the two numbers.",
        ],
        1,
    ):
        text_at(fig, x0, y, f"{k}.", fontsize=13, fontweight="bold", color=INK)
        y = para(y, s, fs=13, indent=0.3) + 0.06
    ew, eh_m = 6.4, 40  # the worked example
    eh = ew * eh_m / width
    ex = (LETTER[0] - ew) / 2
    y += 0.08
    ax = place(fig, ex, y, ew, eh)
    draw_photo(ax, example_photo(width, eh_m), width, eh_m)
    for xv in (-35, -10):
        ax.plot(
            [xv, xv],
            [-eh_m / 2, eh_m / 2],
            color=MARK,
            lw=1.8,
            ls=(0, (2, 1.5)),
            path_effects=[pe.Stroke(linewidth=3.4, foreground="white", alpha=0.85), pe.Normal()],
        )
    rax = place(fig, ex, y + eh, ew, 0.46)
    draw_ruler(rax, width, 8, caption=False)
    for xv, lab, ha in ((-35, f"left edge {MINUS}35", "right"), (-10, f"right edge {MINUS}10", "left")):
        rax.annotate(
            lab,
            xy=(xv, 0),
            xytext=(xv + (-11 if ha == "right" else 11), -1.0),
            ha=ha,
            va="bottom",
            fontsize=9.5,
            color=MARK,
            fontweight="bold",
            arrowprops=dict(arrowstyle="-|>", color=MARK, lw=1.0, shrinkA=0, shrinkB=0),
        )
    y += eh + 0.62
    text_at(
        fig,
        LETTER[0] / 2,
        y,
        f"Example (a made-up photo): you would write  W000: {MINUS}35, {MINUS}10",
        ha="center",
        fontsize=12,
        color=INK,
        fontweight="bold",
    )
    y += 0.38
    y = para(y, "Tips", fs=15, bold=True, color=MAROON)
    for s in (
        "Use the edge of the tree crowns, not their shadows.",
        "A road or fence right beside the strip counts as part of it.",
        "Two strips? Measure the wider, straighter one.",
        "No strip at all? Write “no”. Can't tell? Write “?”. Both are useful answers.",
    ):
        text_at(fig, x0 + 0.05, y, "•", fontsize=13, color=INK)
        y = para(y, s, fs=13, indent=0.3) + 0.03
    y += 0.12
    y = para(y, "Send it", fs=15, bold=True, color=MAROON)
    y = para(y, f"One message in the group chat by {SHORT_DUE}, a line per photo. Nothing is graded.", fs=13)
    return fig, y


def short_booklets(out: Path = OUT):
    """The short check, made simple (Oct 20): 10 strips a person, drawn at random (seed 392) from that person's share of
    the strips the clearing calibration uses (its confirmed strips, 61 of 270), in random order, so a partial answer is
    not tilted toward the easy strips; a strip whose mapped line bends more than STRAIGHT_M in the photo (reading it
    straight across would overstate its width) is swapped for a straight one of the same set. Page 1 says why it matters,
    three steps, one example, four tips; one large photo a
    page; the reply is just the two edge numbers. Same photos (images/W###.png) and rules as the full booklets. Every
    strip goes to one person only (Oct 11: no repeated sites)."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from analysis.clearing_calibration import confirmed_widths

    key = pd.read_csv(KEY)
    t = confirmed_widths()
    keep = set(t.loc[t["confirmed"], "segment_id"])
    k = key[key["segment_id"].isin(keep)]
    if len(k) != len(keep):
        raise SystemExit(f"{len(keep) - len(k)} confirmed strips are not in the key: rebuild the full booklets first")
    own = {b: list(k.loc[k["booklets"] == b, "W_id"]) for b in BOOKLETS}
    for w in k.loc[k["booklets"].str.contains(";"), "W_id"]:  # in more than one full booklet
        b = min((b for b in BOOKLETS if b in k.set_index("W_id").at[w, "booklets"]), key=lambda b: len(own[b]))
        own[b].append(w)
    rng = np.random.default_rng(392)
    for b in BOOKLETS:
        pool = sorted(own[b])
        order = [pool[i] for i in rng.choice(len(pool), min(SHORT_N, len(pool)), replace=False)]
        bend = k.set_index("W_id")["line_max_dev_m"]
        spare = [
            w
            for w in np.random.default_rng(393 + BOOKLETS.index(b)).permutation(pool)
            if bend[w] <= STRAIGHT_M and w not in order
        ]
        order = [w if bend[w] <= STRAIGHT_M else spare.pop(0) for w in order]
        path = out / f"Short width check - {b} ({SHORT_NAMES[b]}).pdf"
        pages = 1 + len(order)
        with PdfPages(path, metadata={"Title": f"Width check - {b}", "Author": "GEOG 392 Group 10"}) as pdf:
            fig, y = short_page1(b, SHORT_NAMES[b], len(order), 240, 120)
            if y > 10.6:
                print(f"  note: page 1 runs to {y:.2f} in, past the footer; check {path.name}")
            footer(fig, f"{b} (short)", 1, pages)
            pdf.savefig(fig)
            plt.close(fig)
            for j, w in enumerate(order):
                fig = plt.figure(figsize=LETTER)
                text_at(fig, 0.6, 0.6, f"Photo {j + 1} of {len(order)}", fontsize=13, color=GRAY)
                img = Image.open(OUT / "images" / f"{w}.png")
                pw = LETTER[0] - 1.0
                ph = pw * img.size[1] / img.size[0]
                ax = place(fig, 0.5, 1.0, pw, ph)
                ax.imshow(np.asarray(img), interpolation="antialiased")
                ax.axis("off")
                q = 1.0 + ph + 0.5
                e = text_at(fig, 0.7, q, f"{w}:", fontsize=20, fontweight="bold", color=INK)
                e = text_at(fig, e + 0.3, q + 0.05, "left", fontsize=14, color=GRAY)
                blank(fig, e + 0.12, e + 1.3, q + 0.12)
                e = text_at(fig, e + 1.55, q + 0.05, "right", fontsize=14, color=GRAY)
                blank(fig, e + 0.12, e + 1.3, q + 0.12)
                text_at(
                    fig,
                    0.7,
                    q + 0.6,
                    "Find the straight band with no trees (it may sit beside the dashed line). At the",
                    fontsize=12,
                    color=GRAY,
                )
                text_at(
                    fig,
                    0.7,
                    q + 0.88,
                    "black triangles, read the ruler numbers under its left and right edges.",
                    fontsize=12,
                    color=GRAY,
                )
                text_at(fig, 0.7, q + 1.16, f"No strip: “{w}: no”.  Can't tell: “{w}: ?”.", fontsize=12, color=GRAY)
                footer(fig, f"{b} (short)", j + 2, pages)
                pdf.savefig(fig)
                plt.close(fig)
        print(f"  {path.name}: {len(order)} photos ({', '.join(order)}), {pages} pages", flush=True)


def main(a):
    if a.short:
        short_booklets()
        return
    t, lines = load_strips()
    print(
        f"{len(t)} segments ({t['survey'].value_counts().to_dict()}); every one has a line and an RGB chip", flush=True
    )
    t, booklets = assign(t, a.seed, a.shared)
    print(
        "booklets: "
        + ", ".join(f"{b} {len(o)} photos" for b, o in booklets.items())
        + f"; in every booklet: {', '.join(t.loc[t['shared'], 'W_id'])}",
        flush=True,
    )
    (OUT / "images").mkdir(parents=True, exist_ok=True)
    frames, photos = {}, {}
    step = max(1, round(a.pdf_pixel / a.pixel))  # the booklets: block means of the PNG's samples
    for k, s in enumerate(t.itertuples()):
        f = frames[s.W_id] = frame(lines[s.segment_id], a.height)
        rgb = turned_photo(s.chip, f, a.width, a.height, a.pixel)
        strip_png(OUT / "images" / f"{s.W_id}.png", s.W_id, rgb, f["uv"], a.width, a.height)
        ny, nx = rgb.shape[0] // step * step, rgb.shape[1] // step * step
        photos[s.W_id] = rgb[:ny, :nx].reshape(ny // step, step, nx // step, step, 3).mean((1, 3))
        if (k + 1) % 30 == 0:
            print(f"  {k + 1} photos", flush=True)
    for b, order in booklets.items():
        pages = booklet_pdf(OUT / f"Width check - Booklet {b}.pdf", b, order, photos, frames, a.width, a.height)
        print(f"  Booklet {b}: {len(order)} photos, {pages} pages", flush=True)
    books = {b: OUT / f"Width check - answers - Booklet {b}.xlsx" for b in booklets}  # one file per person
    if a.skip_workbook and all(p.exists() for p in books.values()):
        print("  kept the existing answer files (--skip-workbook)", flush=True)
    else:
        for b, path in books.items():
            workbook(path, {b: booklets[b]}, a.width / 2)

    # the key, outside the shared folder
    fr = pd.DataFrame.from_dict(frames, orient="index").loc[t["W_id"]]
    lon, lat = Transformer.from_crs(6579, 4326, always_xy=True).transform(fr["mx"].to_numpy(), fr["my"].to_numpy())
    pos = {w: "; ".join(f"{b}:{o.index(w) + 1}" for b, o in booklets.items() if w in o) for w in t["W_id"]}
    key = pd.DataFrame(
        {
            "W_id": t["W_id"],
            "booklets": t["booklets"],
            "shared": t["shared"],
            "booklet_positions": t["W_id"].map(pos),
            "segment_id": t["segment_id"],
            "survey": t["survey"],
            "diameter_class": t["diameter_class"],
            "diameter_in": t["diameter_in"],
            "location_accuracy": t["location_accuracy"],
            "ecoregion": t["ecoregion"],
            "mid_x_6579": fr["mx"].round(2).to_numpy(),
            "mid_y_6579": fr["my"].round(2).to_numpy(),
            "mid_lon": np.round(lon, 6),
            "mid_lat": np.round(lat, 6),
            "line_bearing_deg": fr["line_bearing_deg"].round(2).to_numpy(),
            "image_up_bearing_deg": fr["image_up_bearing_deg"].round(2).to_numpy(),
            "rotation_ccw_deg": fr["image_up_bearing_deg"].round(2).to_numpy(),
            "ruler_plus_unit_x": [round(float(v[0]), 6) for v in fr["right"]],
            "ruler_plus_unit_y": [round(float(v[1]), 6) for v in fr["right"]],
            "meters_per_ruler_unit": 1.0,
            "ruler_convention": (
                "ruler 0 = mapped line at the segment midpoint; ruler + = image right = left of the "
                "line's digitized direction (same sign as sam_offset_m); offset = (left+right)/2; "
                "width = right-left; ground point = mid + reading * ruler_plus_unit"
            ),
            "line_max_dev_m": fr["line_max_dev_m"].round(2).to_numpy(),
            **{c: t[c] for c in RESULT_COLS},
            "auto_offset_outside_photo": (t["sam_offset_m"].abs() > a.width / 2) | (t["offset_m"].abs() > a.width / 2),
            "chip": [str(c.relative_to(P)) for c in t["chip"]],
        }
    )
    a.key.parent.mkdir(parents=True, exist_ok=True)
    key.to_csv(a.key, index=False)
    print(f"wrote {OUT}\n  and the key (keep it private): {a.key}", flush=True)
    print(
        f"  {int(key['auto_offset_outside_photo'].sum())} strips have an automatic offset beyond "
        f"+/-{a.width / 2:.0f} m (outside the photo); the mapped line bends more than 5 m inside the photo on "
        f"{int((key['line_max_dev_m'] > 5).sum())}",
        flush=True,
    )


if __name__ == "__main__":
    from common.config import retired

    retired(
        "geoai/width_check.py",
        "The width check is closed (Nov 8): the cleared-strip figure (about 9%) it calibrated is no longer used, and its files were taken out of the shared folder on Nov 14.",
        "nothing replaces it; the headline is per km of corridor ground (analysis/ecoregion_bootstrap.py --corridor)",
    )
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seed", type=int, default=392, help="random seed for the IDs and booklets (default 392)")
    ap.add_argument("--shared", type=int, default=10, help="strips put in every booklet (default 10)")
    ap.add_argument("--width", type=float, default=240, help="photo width across the line, m (default 240)")
    ap.add_argument("--height", type=float, default=120, help="photo height along the line, m (default 120)")
    ap.add_argument("--pixel", type=float, default=0.25, help="sampling for the PNGs, m (default 0.25)")
    ap.add_argument("--pdf-pixel", type=float, default=0.5, help="sampling for the booklets, m (default 0.5)")
    ap.add_argument(
        "--skip-workbook", action="store_true", help="keep an existing answer workbook (it may hold answers)"
    )
    ap.add_argument(
        "--short",
        action="store_true",
        help="only the short check: the calibration's confirmed strips, from the existing images and key (Oct 19)",
    )
    ap.add_argument("--key", type=Path, default=KEY, help=f"where to write the private key (default {KEY})")
    main(ap.parse_args())
