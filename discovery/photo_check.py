"""Photo check: a blind look at reported spill sites in before/after aerial photos (NAIP), for two teammates to score.

Teammates look at a "Photo A" (before) and a "Photo B" (after) of 40 sites and say whether they see new damage inside a
50 m circle. Half the sites are reported pipeline spills and half are look-alike spots on the same pipeline (the
spill's matched comparison spot nearest along the line), shuffled together, so nobody can tell which is which. Two
people do all 40 on their own, so we can also measure how often they agree.

How the sites are chosen:
  1. Eligible spills have at least one "same line" match (matches_50m_strict.csv) and NAIP photos of the spill point
     from before the spill date (Photo A = the latest one) and from 60 days or more after it (Photo B = the earliest
     one), by each photo's real acquisition date in Earth Engine (USDA/NAIP/DOQQ).
  2. The eligible spills are put in a random order (numpy default_rng(392)); the first 20 with a usable comparison
     spot are kept. A spill's comparison spot is its "same line" match with the smallest distance along the line
     (ties: the lower site_id), and NAIP must cover it in the spill's Photo A and Photo B years; otherwise the next
     nearest same-line match is tried, and a spill with none is skipped. No two picked sites are within 300 m (their
     photos would overlap; some places have two spill reports), so a spill at a place already picked is skipped, and
     a comparison spot must also be 300 m or more from every reported spill.
     Basic GIS rules (Oct 11: many first-draw sites were roads and pads): a spill is eligible only if it passes
     plan D37 (its first-matched line confirmed as its pipe, something reached soil or water or burned, on the pipe
     and not at a station), and no site, spill or comparison spot, may have more than 10% impervious surface (NLCD
     2021) in its 50 m circle, so the photos show plants and soil, not roads, pads or buildings.
  3. The 40 sites are shuffled with the same generator and named P01..P40.
Each photo is a 200 m x 200 m square around the site point (500 x 500 px, 0.4 m pixels, EPSG:6579 grid, north up), a
mosaic of that year's NAIP tiles. The tiles are stacked so the chosen photo is on top at the point (Photo A: tiles
from before the spill date on top, the latest highest; Photo B: tiles from 60+ days after on top, the earliest
highest); the caption's month is that top tile's month. A and B of a site share one light contrast stretch (0.5-99.5
percentiles of both photos). Each photo shows a 50 m radius circle, a center cross and a 50 m scale bar. The run notes
any photo with gaps or with tiles from the wrong side of the date cut.

Inputs (read through common.config):
  outputs/zones/statewide/spills_2010.gpkg, layers spills_matched, spills_unmatched and sites
  outputs/results/spills_landsat_2010/matches_50m_strict.csv
  Earth Engine USDA/NAIP/DOQQ (interactive thumbnails only, no exports)
Outputs:
  outputs/checks/photo_check/Photo check - booklet.pdf   instructions + one page per site (no spill information)
  outputs/checks/photo_check/Photo check - answers - Checker 1.xlsx (and Checker 2): one file per checker, one row per site
  outputs/checks/photo_check/photos/P01_A.png ... P40_B.png
  outputs/checks/photo_check/Photo check - answer key.csv (which site is a spill,
      its report, photo dates and WGS84 position; also the offset along the line, the distance to the mapped line and
      the distance to the nearest other reported spill)
Before it finishes it checks that nothing in the shared folder names a spill, a report, a date of a spill, a barrel
count or the words spill/decoy for a site, and stops with an error if it finds any.

Rerunning: if the private key exists, its site list is reused (and compared with a fresh draw), so the booklet keeps
the same sites and P-ids. Pass --repick to draw again and overwrite the key. Checkers should not run this script.

Usage:
  python discovery/photo_check.py                  build everything (about 80 thumbnail downloads, a few minutes)
  python discovery/photo_check.py --cache <folder> keep the raw downloads in a private folder for quicker reruns
  python discovery/photo_check.py --repick         draw the sites again (changes the booklet; only before sharing)
"""

import argparse
import hashlib
import io
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.config import EE_PROJECT, P, S, SPILL_R  # noqa: E402

GPKG = S / "spills_2010.gpkg"
MATCHES = SPILL_R / "spills_landsat_2010" / "matches_50m_strict.csv"
OUT = P / "outputs" / "checks" / "photo_check"
KEY = OUT / "Photo check - answer key.csv"
BOOKLET = "Photo check - booklet.pdf"
CHECKERS = ("Checker 1", "Checker 2")  # one answer file each, so two people never edit the same file


def sheet_file(checker: str) -> str:
    return f"Photo check - answers - {checker}.xlsx"


NAIP = "USDA/NAIP/DOQQ"
CRS = "EPSG:6579"  # NAD83(2011) Texas Centric Albers, meters (the layers' own system)
HALF = 100.0  # half the chip width, m
PX = 500  # chip size in pixels (0.4 m pixels)
RADIUS = 50.0  # the circle, m
MIN_SEP = 300.0  # no two picked sites this close (their photos would overlap), m
MAX_IMPERVIOUS = 10.0  # % impervious surface (NLCD 2021) allowed in a site's 50 m circle
YELLOW = "#FFD700"

QUESTIONS = [
    ("1. New damage inside the circle in Photo B?", "Yes   /   No   /   Unsure"),
    (
        "2. What do you see?",
        "Bare soil   /   Brown or dead plants   /   Digging or equipment   /   Dark stain   /   Other   /   Nothing",
    ),
    ("3. How sure are you?", "1 = guess   /   2 = fairly sure   /   3 = very sure"),
    ("4. Was the circle already disturbed in Photo A?", "Yes   /   No"),
]
COLUMNS = [  # header, width, dropdown choices (None = free text), the prompt shown in Excel
    ("Site", 8, None, None),
    ("New damage in Photo B?", 17, ["Yes", "No", "Unsure"], "New damage inside the circle in Photo B?"),
    (
        "What do you see?",
        24,
        ["Bare soil", "Brown or dead plants", "Digging or equipment", "Dark stain", "Other", "Nothing"],
        "The main thing you see in the circle. More than one? Put the rest in Notes.",
    ),
    ("How sure?", 12, ["1", "2", "3"], "1 = guess, 2 = fairly sure, 3 = very sure"),
    (
        "Already disturbed in Photo A?",
        19,
        ["Yes", "No"],
        "Was the circle already disturbed (bare soil, digging, recent work) in Photo A?",
    ),
    ("Notes", 60, None, None),
]


# ----------------------------------------------------------------------------------------------- Earth Engine helpers
def retry(fn, what: str, tries: int = 6):
    for k in range(tries):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001 - network and Earth Engine hiccups
            if k == tries - 1:
                raise
            wait = 2**k
            print(f"  {what} failed ({type(e).__name__}: {str(e)[:120]}); retrying in {wait} s")
            time.sleep(wait)


def square(ee, x: float, y: float):
    return ee.Geometry.Polygon(
        [
            [
                [x - HALF, y - HALF],
                [x + HALF, y - HALF],
                [x + HALF, y + HALF],
                [x - HALF, y + HALF],
                [x - HALF, y - HALF],
            ]
        ],
        CRS,
        False,
    )


def point_dates(ee, pts: pd.DataFrame) -> pd.DataFrame:
    """Every NAIP photo whose footprint holds each point: site_id, image id, acquisition date."""
    col = ee.ImageCollection(NAIP)
    rows = []
    for i in range(0, len(pts), 150):
        chunk = pts.iloc[i : i + 150]
        fc = ee.FeatureCollection(
            [
                ee.Feature(ee.Geometry.Point([x, y], CRS), {"site_id": s})
                for s, x, y in zip(chunk.site_id, chunk.x, chunk.y)
            ]
        )

        def one(f):
            c = col.filterBounds(f.geometry())
            return ee.Feature(
                None,
                {
                    "site_id": f.get("site_id"),
                    "ids": c.aggregate_array("system:index"),
                    "t": c.aggregate_array("system:time_start"),
                },
            )

        info = retry(lambda: fc.map(one).getInfo(), "NAIP date lookup")
        for f in info["features"]:
            p = f["properties"]
            rows += [(p["site_id"], i_, t) for i_, t in zip(p["ids"], p["t"])]
    d = pd.DataFrame(rows, columns=["site_id", "image", "t"])
    d["date"] = pd.to_datetime(d.t, unit="ms").dt.normalize()
    return d.drop(columns="t")


def photo_pair(dates: pd.Series, spill_date: pd.Timestamp, min_days: int):
    """(Photo A date, Photo B date) for a spill point, or None: the latest photo before the spill date and the earliest
    photo at least min_days after it, in different years."""
    before = dates[dates < spill_date]
    after = dates[dates >= spill_date + pd.Timedelta(days=min_days)]
    if before.empty or after.empty:
        return None
    a, b = before.max(), after.min()
    return (a, b) if a.year < b.year else None


def chip_tiles(ee, chips: pd.DataFrame) -> list:
    """For each chip (site x photo): that year's NAIP tiles touching the 200 m square, with their dates, whether they
    hold the site point, and their footprint inside the square (EPSG:6579)."""
    col = ee.ImageCollection(NAIP)
    em = ee.ErrorMargin(0.01)

    def describer(reg, pt):
        def per(img):
            img = ee.Image(img)
            g = img.geometry()
            return ee.Dictionary(
                {
                    "id": img.get("system:index"),
                    "t": img.get("system:time_start"),
                    "pt": g.contains(pt, em),
                    "fp": g.intersection(reg, em).transform(CRS, em),
                }
            )

        return per

    out = []
    for i in range(0, len(chips), 20):
        items = []
        for r in chips.iloc[i : i + 20].itertuples():
            reg, pt = square(ee, r.x, r.y), ee.Geometry.Point([r.x, r.y], CRS)
            c = col.filterBounds(reg).filterDate(f"{r.year}-01-01", f"{r.year + 1}-01-01")
            items.append(c.toList(200).map(describer(reg, pt)))
        out += retry(lambda: ee.List(items).getInfo(), "NAIP tile lookup")
    return out


def stack(tiles: list, photo: str, ref: pd.Timestamp, min_days: int) -> tuple[list, list]:
    """Order the tiles bottom to top for the mosaic (the last is on top) and say which are on the right side of the
    spill date (A: before it; B: min_days or more after it)."""
    for t in tiles:
        t["date"] = pd.to_datetime(t["t"], unit="ms").normalize()
        t["doqq"] = t["id"].startswith("m_")  # the standard DOQQ tile wins a same-day tie
    if photo == "A":
        good = [t for t in tiles if t["date"] < ref]
        bad = [t for t in tiles if t["date"] >= ref]
        order = sorted(bad, key=lambda t: (-t["date"].value, t["doqq"])) + sorted(
            good, key=lambda t: (t["date"].value, t["doqq"])
        )
    else:
        cut = ref + pd.Timedelta(days=min_days)
        good = [t for t in tiles if t["date"] >= cut]
        bad = [t for t in tiles if t["date"] < cut]
        order = sorted(bad, key=lambda t: (t["date"].value, t["doqq"])) + sorted(
            good, key=lambda t: (-t["date"].value, t["doqq"])
        )
    return order, good


def coverage(tiles: list) -> float:
    """Share of the 200 m square covered by these tiles' footprints."""
    from shapely.geometry import shape
    from shapely.ops import unary_union

    polys = []
    for t in tiles:
        try:
            g = shape(t["fp"])
        except Exception:  # noqa: BLE001 - an empty intersection
            continue
        if not g.is_empty:
            polys.append(g.buffer(0))
    if not polys:
        return 0.0
    return min(1.0, unary_union(polys).area / (2 * HALF) ** 2)


def thumb(ee, x: float, y: float, order: list) -> np.ndarray:
    """Download the 500 x 500 true-color chip (R, G, B, 0-255) of the stacked tiles; RGBA if anything is masked."""
    from PIL import Image
    import requests

    imgs = [ee.Image(f"{NAIP}/{t['id']}").resample("bicubic") for t in order]
    mosaic = ee.ImageCollection.fromImages(imgs).mosaic().select(["R", "G", "B"])
    params = {"region": square(ee, x, y), "dimensions": f"{PX}x{PX}", "crs": CRS, "format": "png", "min": 0, "max": 255}

    def get():
        url = mosaic.getThumbURL(params)
        r = requests.get(url, timeout=180)
        r.raise_for_status()
        a = np.asarray(Image.open(io.BytesIO(r.content)))
        if a.shape[:2] != (PX, PX):
            raise ValueError(f"chip is {a.shape}, expected {PX}x{PX}")
        return a

    return retry(get, "thumbnail download")


# ----------------------------------------------------------------------------------------------------- choosing sites
def load():
    import geopandas as gpd

    spills = gpd.read_file(GPKG, layer="spills_matched")
    sites = gpd.read_file(GPKG, layer="sites")
    others = gpd.read_file(GPKG, layer="spills_unmatched")
    m = pd.read_csv(MATCHES, dtype=str)
    same = m[m.kind == "same line"].merge(sites[["site_id", "offset_m"]], on="site_id", how="left")
    if same.offset_m.isna().any():
        raise SystemExit(f"{same.offset_m.isna().sum()} same-line matches are missing from the sites layer")
    sites = sites.assign(x=sites.geometry.x, y=sites.geometry.y)
    spills["date"] = pd.to_datetime(spills["date"])
    all_spills = pd.concat([spills[["spill_id", "geometry"]], others[["spill_id", "geometry"]]], ignore_index=True)
    return spills, sites, same, all_spills


def impervious(ee, pts: pd.DataFrame) -> pd.Series:
    """Mean NLCD 2021 impervious surface (%) in each site's 50 m circle, by site_id."""
    img = ee.ImageCollection("USGS/NLCD_RELEASES/2021_REL/NLCD").first().select("impervious")
    out = {}
    for i in range(0, len(pts), 300):
        chunk = pts.iloc[i : i + 300]
        fc = ee.FeatureCollection(
            [
                ee.Feature(ee.Geometry.Point([x, y], CRS).buffer(RADIUS), {"site_id": s})
                for s, x, y in zip(chunk.site_id, chunk.x, chunk.y)
            ]
        )
        info = retry(lambda: img.reduceRegions(fc, ee.Reducer.mean(), scale=30).getInfo(), "NLCD impervious")
        out.update({f["properties"]["site_id"]: f["properties"].get("mean") for f in info["features"]})
    return pd.Series(out, dtype=float).fillna(0.0)


def passes_rules(spills) -> set:
    """Spills that pass plan D37: first-matched line confirmed as the spill's pipe, can show, on the pipe."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
    import data_rules

    r = data_rules.spill_rules(spills.drop(columns="geometry")).query("can_show and on_pipe")
    audit = data_rules.line_audit(GPKG)
    ok = audit[audit.corrected_by.fillna("").str.startswith("first match confirmed")]
    return set(r.spill_id) & set(ok.spill_id)


def draw(ee, spills, sites, same, all_spills, n: int, seed: int, min_days: int):
    """The random draw (steps 1-3 of the docstring). Returns the 2n sites in P-id order and the eligibility counts."""
    spill_pts = sites[(sites.site == "spill") & sites.spill_id.isin(same.spill_id)]
    pts = sites[sites.site_id.isin(set(spill_pts.site_id) | set(same.site_id))]
    imp = impervious(ee, pts[["site_id", "x", "y"]])
    ruled = passes_rules(spills)
    dates = point_dates(ee, pts[["site_id", "x", "y"]])
    by_site = {s: g.date for s, g in dates.groupby("site_id")}
    sdate = spills.set_index("spill_id")["date"]
    xy = sites.set_index("site_id")[["x", "y"]]
    spill_xy = np.c_[all_spills.geometry.x, all_spills.geometry.y]
    taken = []  # the points already picked

    def far(site_id, others) -> bool:
        if not len(others):
            return True
        return bool(np.hypot(*(np.asarray(others) - xy.loc[site_id].values).T).min() >= MIN_SEP)

    eligible, out_rules, out_paved = {}, 0, 0
    for sid in sorted(spill_pts.spill_id):
        if sid not in ruled:
            out_rules += 1
            continue
        if imp.get(f"{sid}_spill", 0.0) > MAX_IMPERVIOUS:
            out_paved += 1
            continue
        pair = photo_pair(by_site.get(f"{sid}_spill", pd.Series(dtype="datetime64[ns]")), sdate[sid], min_days)
        if pair:
            eligible[sid] = pair
    ids = sorted(eligible)
    rng = np.random.default_rng(seed)
    picked, skipped, overlap = [], 0, 0
    for k in rng.permutation(len(ids)):
        sid = ids[k]
        a, b = eligible[sid]
        if not far(f"{sid}_spill", taken):  # e.g. two reports of one place: show the place once
            overlap += 1
            continue
        cands = same[same.spill_id == sid].assign(dist=lambda d: d.offset_m.abs()).sort_values(["dist", "site_id"])
        decoy = None
        for c in cands.site_id:
            if not (far(c, taken) and far(c, spill_xy)) or imp.get(c, 0.0) > MAX_IMPERVIOUS:
                continue
            years = set(by_site.get(c, pd.Series(dtype="datetime64[ns]")).dt.year)
            if a.year in years and b.year in years:
                decoy = c
                break
        if decoy is None:
            skipped += 1
            continue
        picked += [
            (sid, f"{sid}_spill", "spill", a.year, b.year, imp.get(f"{sid}_spill", 0.0)),
            (sid, decoy, "decoy", a.year, b.year, imp.get(decoy, 0.0)),
        ]
        taken += [xy.loc[f"{sid}_spill"].values, xy.loc[decoy].values]
        if len(picked) == 2 * n:
            break
    if len(picked) < 2 * n:
        raise SystemExit(f"only {len(picked) // 2} usable spills; asked for {n}")
    sel = pd.DataFrame(picked, columns=["spill_id", "site_id", "kind", "year_a", "year_b", "impervious_pct"])
    sel = sel.iloc[rng.permutation(len(sel))].reset_index(drop=True)
    sel.insert(0, "p_id", [f"P{i + 1:02d}" for i in range(len(sel))])
    stats = {
        "with_same_line": spill_pts.spill_id.nunique(),
        "eligible": len(eligible),
        "skipped_no_decoy": skipped,
        "skipped_overlap": overlap,
        "out_rules": out_rules,
        "out_paved": out_paved,
    }
    return sel, stats


def from_key(key: Path) -> pd.DataFrame:
    k = pd.read_csv(key, dtype=str)
    return pd.DataFrame(
        {
            "p_id": k.p_id,
            "spill_id": k.spill_id,
            "site_id": k.site_id,
            "kind": k.kind,
            "year_a": pd.to_datetime(k.photo_a_date).dt.year,
            "year_b": pd.to_datetime(k.photo_b_date).dt.year,
        }
    )


# --------------------------------------------------------------------------------------------------------- drawing
def stretch(a: np.ndarray, b: np.ndarray):
    """One light linear stretch for both photos of a site: 0.5-99.5 percentiles of all their valid R, G, B values."""

    def valid(x):
        rgb = x[..., :3].reshape(-1, 3)
        ok = x[..., 3].reshape(-1) > 0 if x.shape[-1] == 4 else np.ones(len(rgb), bool)
        return rgb[ok].ravel()

    vals = np.concatenate([valid(a), valid(b)]).astype(float)
    lo, hi = np.percentile(vals, [0.5, 99.5])
    hi = max(hi, lo + 1.0)

    def apply(x):
        out = np.clip((x[..., :3].astype(float) - lo) / (hi - lo), 0, 1)
        if x.shape[-1] == 4:
            out[x[..., 3] == 0] = 1.0  # anything without a photo shows white
        return out

    return apply(a), apply(b)


def marks(ax):
    """The 50 m circle, a center cross (open in the middle) and a 50 m scale bar, in meters from the site."""
    from matplotlib import patheffects as pe
    from matplotlib.patches import Circle, FancyBboxPatch, Rectangle

    edge = [pe.Stroke(linewidth=3.6, foreground="black", alpha=0.85), pe.Normal()]
    ax.add_patch(Circle((0, 0), RADIUS, fill=False, ec=YELLOW, lw=1.6, path_effects=edge, zorder=3))
    for x0, x1, y0, y1 in [(-7, -2, 0, 0), (2, 7, 0, 0), (0, 0, -7, -2), (0, 0, 2, 7)]:
        ax.plot([x0, x1], [y0, y1], color=YELLOW, lw=1.6, solid_capstyle="butt", path_effects=edge, zorder=3)
    ax.add_patch(
        FancyBboxPatch(
            (-96, -96), 62, 15, boxstyle="round,pad=0,rounding_size=2", fc="white", ec="none", alpha=0.85, zorder=3
        )
    )
    ax.add_patch(Rectangle((-90, -92), 50, 3, fc="black", ec="none", zorder=4))
    for xt in (-90, -40):
        ax.add_patch(Rectangle((xt - 0.4, -92), 0.8, 6, fc="black", ec="none", zorder=4))
    ax.text(-65, -87, "50 m", ha="center", va="bottom", fontsize=9, fontweight="bold", color="black", zorder=4)


def show(ax, rgb):
    ax.imshow(rgb, extent=(-HALF, HALF, -HALF, HALF), interpolation="none")
    marks(ax)
    ax.set_xlim(-HALF, HALF)
    ax.set_ylim(-HALF, HALF)
    ax.set_xticks([])
    ax.set_yticks([])


def save_png(rgb, path: Path):
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(PX / 100, PX / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    show(ax, rgb)
    ax.axis("off")
    fig.savefig(path, dpi=100)
    plt.close(fig)


def wrap(text: str, width: int) -> list[str]:
    """Wrap a paragraph, keeping "Photo A" and "50 m" together (no-break spaces)."""
    import textwrap

    text = re.sub(r"(Photo|\d) (A\b|B\b|m\b)", "\\1\u00a0\\2", text)
    return textwrap.wrap(text, width)


def instructions_page(pdf, n_sites: int):
    import matplotlib.pyplot as plt

    W, H = 11.0, 8.5
    fig = plt.figure(figsize=(W, H))
    maroon, grey = "#500000", "#444444"
    left = 0.8
    y = H - 0.6

    def put(text, size, dy, x=left, **kw):
        nonlocal y
        fig.text(x / W, y / H, text, fontsize=size, va="top", **kw)
        y -= dy

    put("Photo check", 30, 0.58, fontweight="bold")
    put(f"GEOG 392 Group 10   ·   {n_sites} sites   ·   thank you for helping!", 13, 0.42, color=grey)
    sections = [
        (
            "What this is",
            [
                ("•", "We want to know whether damage at reported pipeline spills can be seen in aerial photos."),
                (
                    "•",
                    "Some of these sites had a reported spill and some didn't. Mark what you see first; then open "
                    "“Photo check - answer key” in this folder to see which were spills, and compare.",
                ),
                (
                    "•",
                    "Each site has two aerial photos (USDA NAIP, about 1 m detail) of the same 200 m × 200 m square: "
                    "Photo A is older and Photo B is newer. The month and year are under each photo; north is up.",
                ),
            ],
        ),
        (
            "How to do it",
            [
                (
                    "1.",
                    "Look inside the yellow circle in Photo A, then in Photo B, and mark what changed. The circle is "
                    "100 m (about 330 ft) across; the cross marks its center and the bar shows 50 m.",
                ),
                (
                    "2.",
                    "Answer the four questions under each pair of photos. In question 4, “disturbed” means bare soil, "
                    "digging or other recent work.",
                ),
                ("3.", "“Unsure” is a fine answer, and so is a guess (mark it 1 = guess)."),
                (
                    "4.",
                    "The photos are from different years and often different seasons, so colors, crops and shadows "
                    "change. That alone isn't damage.",
                ),
                (
                    "5.",
                    "Please don't look the places up anywhere else (Google Maps, Google Earth, news or spill records), "
                    "and don't compare answers with the other checker until you're both done.",
                ),
                ("6.", "Zoom in on the PDF as much as you like. The whole check takes about 30-40 minutes."),
            ],
        ),
        (
            "Where to record your answers",
            [
                (
                    "•",
                    "Open your own answers file, “Photo check - answers - Checker 1” or “… Checker 2”: two of us each "
                    f"do all {n_sites} sites on our own, so we can see how often we agree.",
                ),
                (
                    "•",
                    f"One row per site (P01 to P{n_sites:02d}). Pick answers from the dropdowns; anything else goes in "
                    "Notes. Save the sheet when you're done, so it's ready for our next call.",
                ),
            ],
        ),
    ]
    for head, items in sections:
        y -= 0.08
        put(head, 16, 0.37, fontweight="bold", color=maroon)
        for mark, text in items:
            lines = wrap(text, 102)
            fig.text((left + 0.1) / W, y / H, mark, fontsize=11.5, va="top")
            for ln in lines:
                put(ln, 11.5, 0.225, x=left + 0.42)
            y -= 0.06
    if y < 0.45:
        raise RuntimeError("the instructions page overflows; shorten the text")
    pdf.savefig(fig)
    plt.close(fig)


def site_page(pdf, pid: str, rgbs, captions, page: int, pages: int):
    import matplotlib.pyplot as plt

    W, H = 11.0, 8.5
    fig = plt.figure(figsize=(W, H))
    size, gap = 4.5, 0.5
    left = (W - 2 * size - gap) / 2
    bottom = 3.05
    fig.text(left / W, (H - 0.45) / H, f"Site {pid}", fontsize=28, fontweight="bold", va="top")
    fig.text(
        (W - left) / W,
        (H - 0.62) / H,
        "Look inside the yellow circle: Photo A first, then Photo B.",
        fontsize=11,
        color="#444444",
        va="top",
        ha="right",
    )
    for k, (rgb, cap) in enumerate(zip(rgbs, captions)):
        x0 = left + k * (size + gap)
        ax = fig.add_axes([x0 / W, bottom / H, size / W, size / H])
        show(ax, rgb)
        for s in ax.spines.values():
            s.set_color("#777777")
            s.set_linewidth(0.6)
        fig.text((x0 + size / 2) / W, (bottom - 0.1) / H, cap, fontsize=15, fontweight="bold", ha="center", va="top")
    y = 2.42
    fig.add_artist(plt.Line2D([left / W, (W - left) / W], [(y + 0.12) / H] * 2, color="#BBBBBB", lw=0.8))
    for q, choices in QUESTIONS:
        fig.text(left / W, y / H, q, fontsize=12.5, fontweight="bold", va="top")
        fig.text((left + 0.3) / W, (y - 0.235) / H, choices, fontsize=12, va="top", color="#222222")
        y -= 0.455
    fig.text(
        left / W,
        0.28 / H,
        f"Record your answers in your own file (Photo check - answers - Checker 1 or 2), row {pid}.",
        fontsize=10,
        color="#555555",
        va="bottom",
    )
    fig.text((W - left) / W, 0.28 / H, f"page {page} of {pages}", fontsize=10, color="#555555", va="bottom", ha="right")
    pdf.savefig(fig)
    plt.close(fig)


def answer_sheets(out: Path, pids: list[str]):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.datavalidation import DataValidation

    thin = Side(style="thin", color="BBBBBB")
    for name in CHECKERS:
        wb = Workbook()
        wb.remove(wb.active)
        ws = wb.create_sheet(name)
        ws.append([c[0] for c in COLUMNS])
        for pid in pids:
            ws.append([pid] + [None] * (len(COLUMNS) - 1))
        last = len(pids) + 1
        for j, (head, width, choices, prompt) in enumerate(COLUMNS, start=1):
            col = get_column_letter(j)
            ws.column_dimensions[col].width = width
            h = ws.cell(row=1, column=j)
            h.font = Font(bold=True, color="FFFFFF")
            h.fill = PatternFill("solid", fgColor="500000")
            h.alignment = Alignment(wrap_text=True, vertical="center", horizontal="center")
            for i in range(2, last + 1):
                c = ws.cell(row=i, column=j)
                c.alignment = Alignment(
                    wrap_text=True, vertical="top", horizontal="center" if j < len(COLUMNS) else "left"
                )
                c.border = Border(top=thin, bottom=thin, left=thin, right=thin)
                if j == 1:
                    c.font = Font(bold=True)
            if choices:
                dv = DataValidation(
                    type="list",
                    formula1='"' + ",".join(choices) + '"',
                    allow_blank=True,
                    showDropDown=False,
                    showErrorMessage=True,
                    showInputMessage=True,
                    errorTitle="Pick from the list",
                    error="Please pick one of: " + ", ".join(choices),
                    promptTitle=head[:32],
                    prompt=prompt,
                )
                ws.add_data_validation(dv)
                dv.add(f"{col}2:{col}{last}")
        ws.row_dimensions[1].height = 34
        ws.freeze_panes = "A2"
        wb.properties.title = "Photo check - answers"
        wb.properties.creator = "GEOG 392 Group 10"
        wb.save(out / sheet_file(name))


# ------------------------------------------------------------------------------------------------------- the blind check
def audit(out: Path, key: pd.DataFrame, spills: pd.DataFrame) -> list[str]:
    """Look for anything in the shared folder that could tell a spill site from a comparison spot."""
    words = {str(v) for v in pd.concat([spills.spill_id, spills.report_number, key.site_id]).dropna()}
    words |= {d.strftime("%Y-%m-%d") for d in spills["date"]}
    words |= {d.strftime("%m/%d/%Y") for d in spills["date"]}
    bad_re = [
        re.compile(r"\bS\d{3}\b"),
        re.compile(r"decoy", re.I),
        re.compile(r"\b\d{4}-\d{2}-\d{2}\b"),
        re.compile(r"\b\d{3}-\d{6}\b"),
        re.compile(r"-?\b\d{1,3}\.\d{4,}\b"),
    ]
    problems = []

    def scan(where, text, site_page=True):
        for w in words:
            if w and w in text:
                problems.append(f"{where}: contains {w!r}")
        for rx in bad_re:
            if rx.search(text):
                problems.append(f"{where}: matches {rx.pattern!r}")
        if site_page and re.search(r"spill", text, re.I):
            problems.append(f"{where}: says 'spill'")

    for f in out.rglob("*"):
        if f.is_file():
            scan(f"file name {f.relative_to(out)}", f.name)
    from openpyxl import load_workbook

    for checker in CHECKERS:
        wb = load_workbook(out / sheet_file(checker))
        props = " ".join(
            str(getattr(wb.properties, a, "") or "")
            for a in ("title", "subject", "creator", "description", "keywords", "category")
        )
        scan(f"answer sheet properties ({checker})", props)
        for ws in wb.worksheets:
            cells = [str(c.value) for row in ws.iter_rows() for c in row if c.value is not None]
            cells += [f"{dv.formula1} {dv.prompt} {dv.error}" for dv in ws.data_validations.dataValidation]
            scan(f"answer sheet {checker}", " | ".join(cells))
    try:
        from pypdf import PdfReader

        rd = PdfReader(out / BOOKLET)
        scan("booklet metadata", " ".join(str(v) for v in (rd.metadata or {}).values()))
        for i, pg in enumerate(rd.pages, start=1):
            scan(f"booklet page {i}", pg.extract_text() or "", site_page=i > 1)
    except ImportError:
        problems.append("pypdf is not installed, so the booklet text was not checked")
    from PIL import Image

    for f in sorted((out / "photos").glob("*.png")):
        with Image.open(f) as im:
            scan(f"photo {f.name} metadata", " ".join(f"{k} {v}" for k, v in im.info.items() if isinstance(v, str)))
    return problems


# --------------------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(
        description="Build the blind photo check (booklet, answer sheet, photos, private key)."
    )
    ap.add_argument("--n", type=int, default=20, help="number of spills (each comes with one comparison spot)")
    ap.add_argument("--seed", type=int, default=392, help="random seed for the draw and the shuffle")
    ap.add_argument("--min-days", type=int, default=60, help="Photo B is at least this many days after the spill")
    ap.add_argument("--out", type=Path, default=OUT, help="the shared folder")
    ap.add_argument("--key", type=Path, default=KEY, help="the answer key: which site is a spill")
    ap.add_argument("--repick", action="store_true", help="draw the sites again even if the key exists")
    ap.add_argument("--cache", type=Path, help="optional private folder to keep the raw downloads for quicker reruns")
    a = ap.parse_args()

    import ee
    import matplotlib

    matplotlib.use("Agg")
    matplotlib.rcParams["pdf.fonttype"] = 42  # real text in the PDF (searchable, and checkable below)
    from matplotlib.backends.backend_pdf import PdfPages

    ee.Initialize(project=EE_PROJECT)

    spills, sites, same, all_spills = load()
    print(f"{len(spills)} matched spills; {same.spill_id.nunique()} have a same-line comparison spot")
    sel, st = draw(ee, spills, sites, same, all_spills, a.n, a.seed, a.min_days)
    print(
        f"eligible (same-line spot, NAIP before and {a.min_days}+ days after): {st['eligible']} of "
        f"{st['with_same_line']}; skipped in the draw: {st['skipped_overlap']} within {MIN_SEP:.0f} m of a site "
        f"already picked, {st['skipped_no_decoy']} with no usable comparison spot; left out before the draw: "
        f"{st['out_rules']} by the D37 rules, {st['out_paved']} with a paved or built spill site"
    )
    if a.key.exists() and not a.repick:
        kept = from_key(a.key)
        same_draw = (kept.p_id.tolist(), kept.site_id.tolist()) == (sel.p_id.tolist(), sel.site_id.tolist())
        print(
            f"reusing the site list in {a.key.name} (a fresh draw {'matches it' if same_draw else 'DIFFERS; kept the key'})"
        )
        sel = kept

    s_ix = spills.set_index("spill_id")
    xy = sites.set_index("site_id")
    sel = sel.join(xy[["x", "y", "offset_m", "spill_distance_to_line_m"]], on="site_id")
    sel["spill_date"] = sel.spill_id.map(s_ix["date"])
    chips = (
        pd.concat([sel.assign(photo="A", year=sel.year_a), sel.assign(photo="B", year=sel.year_b)], ignore_index=True)
        .sort_values(["p_id", "photo"])
        .reset_index(drop=True)
    )
    tiles = chip_tiles(ee, chips)

    a.out.mkdir(parents=True, exist_ok=True)
    photos = a.out / "photos"
    photos.mkdir(exist_ok=True)
    for old in photos.glob("P[0-9][0-9]_[AB].png"):
        old.unlink()
    if a.cache:
        a.cache.mkdir(parents=True, exist_ok=True)

    raw, shown, notes = {}, {}, []
    for r, t in zip(chips.itertuples(), tiles):
        order, good = stack(t, r.photo, r.spill_date, a.min_days)
        if not order:
            raise SystemExit(f"{r.p_id} photo {r.photo}: no NAIP tiles in {r.year}")
        top = [u for u in order if u["pt"]]
        shown[(r.p_id, r.photo)] = top[-1]["date"] if top else pd.NaT
        cov, cov_good = coverage(order), coverage(good)
        if cov < 0.999:
            notes.append(f"{r.p_id} {r.photo}: NAIP {r.year} covers {cov:.1%} of the square")
        if cov_good < cov - 0.001:
            notes.append(
                f"{r.p_id} {r.photo}: {cov - cov_good:.1%} of the square comes from a tile on the other "
                f"side of the date cut"
            )
        tag = hashlib.sha1(f"{r.site_id}|{r.photo}|{'|'.join(u['id'] for u in order)}".encode()).hexdigest()[:10]
        cached = a.cache / f"{r.p_id}_{r.photo}_{tag}.npy" if a.cache else None
        if cached and cached.exists():
            raw[(r.p_id, r.photo)] = np.load(cached)
        else:
            raw[(r.p_id, r.photo)] = thumb(ee, r.x, r.y, order)
            if cached:
                np.save(cached, raw[(r.p_id, r.photo)])
        arr = raw[(r.p_id, r.photo)]
        if arr.shape[-1] == 4 and (arr[..., 3] == 0).any():
            notes.append(f"{r.p_id} {r.photo}: {(arr[..., 3] == 0).mean():.1%} of the chip has no photo")
        print(f"  {r.p_id} photo {r.photo} ready")

    # the spill sites' shown photo must be the chosen one (counted, not listed, so the console stays blind too)
    wrong = sum(
        not (
            shown[(r.p_id, ph)] < r.spill_date
            if ph == "A"
            else shown[(r.p_id, ph)] >= r.spill_date + pd.Timedelta(days=a.min_days)
        )
        for r in sel.itertuples()
        if r.kind == "spill"
        for ph in "AB"
    )
    if wrong:
        notes.append(f"{wrong} spill photo(s) show a tile from the wrong side of the date cut at the point")

    pids = list(sel.p_id)
    n_pages = 1 + len(pids)
    with PdfPages(a.out / BOOKLET, metadata={"Title": "Photo check - booklet", "Author": "GEOG 392 Group 10"}) as pdf:
        instructions_page(pdf, len(pids))
        for k, pid in enumerate(pids, start=2):
            A, B = stretch(raw[(pid, "A")], raw[(pid, "B")])
            save_png(A, photos / f"{pid}_A.png")
            save_png(B, photos / f"{pid}_B.png")
            caps = [f"Photo {ph} — {shown[(pid, ph)].strftime('%B %Y')}" for ph in "AB"]
            site_page(pdf, pid, (A, B), caps, k, n_pages)
    answer_sheets(a.out, pids)

    # the private key
    from pyproj import Transformer

    lon, lat = Transformer.from_crs(CRS, "EPSG:4326", always_xy=True).transform(sel.x.values, sel.y.values)
    sp_xy = np.c_[all_spills.geometry.x, all_spills.geometry.y]

    def nearest_other(r):
        keep = (all_spills.spill_id != r.spill_id).values
        return float(np.hypot(*(sp_xy[keep] - [r.x, r.y]).T).min())

    key = pd.DataFrame(
        {
            "p_id": sel.p_id,
            "kind": sel.kind,
            "spill_id": sel.spill_id,
            "site_id": sel.site_id,
            "report_number": sel.spill_id.map(s_ix["report_number"]),
            "spill_date": sel.spill_date.dt.strftime("%Y-%m-%d"),
            "barrels": sel.spill_id.map(s_ix["barrels"]),
            "photo_a_date": [shown[(p, "A")].strftime("%Y-%m-%d") for p in sel.p_id],
            "photo_b_date": [shown[(p, "B")].strftime("%Y-%m-%d") for p in sel.p_id],
            "lon": np.round(lon, 6),
            "lat": np.round(lat, 6),
            "offset_m": sel.offset_m,
            "distance_to_line_m": np.where(sel.kind == "spill", sel.spill_distance_to_line_m, 0.0),
            "nearest_other_spill_m": [round(nearest_other(r), 1) for r in sel.itertuples()],
            "impervious_pct": np.round(sel["impervious_pct"].to_numpy(float), 1) if "impervious_pct" in sel else np.nan,
        }
    )
    a.key.parent.mkdir(parents=True, exist_ok=True)
    key.to_csv(a.key, index=False)

    problems = audit(a.out, key, spills)
    pairs = key[key.kind == "spill"].assign(a=lambda d: d.photo_a_date.str[:4], b=lambda d: d.photo_b_date.str[:4])
    yrs = pd.to_datetime(pairs.spill_date).dt.year
    print(
        f"\npicked {len(pairs)} spills from {yrs.min()}-{yrs.max()}; NAIP year pairs (A-B): "
        + ", ".join(f"{ka}-{kb}: {v}" for (ka, kb), v in pairs.groupby(["a", "b"]).size().items())
    )
    print(
        f"wrote {a.out / BOOKLET} ({n_pages} pages), {a.out / sheet_file(CHECKERS[0])} (and {CHECKERS[1]}), {len(list(photos.glob('*.png')))} photos"
    )
    print(f"wrote the answer key {a.key}")
    for n_ in notes:
        print("note:", n_)
    if problems:
        for p_ in problems:
            print("BLIND CHECK:", p_)
        raise SystemExit("The shared folder may give away which sites are spills; fix before sharing.")
    print("blind check passed: nothing in the shared folder names a spill, report, spill date, barrels or 'decoy'.")


if __name__ == "__main__":
    main()
