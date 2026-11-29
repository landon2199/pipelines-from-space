"""Spill check: teammates label known and suspected spills in before/after aerial photos (NAIP) to train the detector.

Oct 12: NAIP is flown May-December only, so it cannot test a spring flag, and photos from different seasons
show the season, not damage. This round: known spills only (--suspected 0), Photo A and Photo B from the same season
(SEASON_DAYS) and Photo B within MAX_LAG_YEARS of the spill; plan D41, amended.

Replaces the blind photo check (photo_check.py). Oct 11: the team trains and verifies the detector; it is not
tested on hidden decoys. Each booklet holds two kinds of site, each labeled as what it is:
  - Known spills: reported to PHMSA, shown with their date, size and product.
  - Suspected spills: spots on pipelines where the satellite detector (plan D38) saw plant cover fall well below what
    the spot's history predicts (score -2 or lower) but no spill was reported within 1 km. They may be unreported
    spills, clean-up, construction, fire or farming; the reviewer says which.
The reviewer marks whether there is new damage or disturbance, what kind, and how sure. These labels train and test
the classifier (plan D40): known spills with visible damage are positives; suspected sites become positives or
labeled false alarms (construction, fire, farming), the negatives the detector most needs.

Rules for every site (spill, suspect or no-spill example): plan D37 rule 5 (data_rules.landcover_rule; NLCD from before
the spill, in the 50 m circle): no more than 10% impervious (photos of plants and soil, not roads, pads or buildings),
less than half crops or pasture/hay and less than 10% open water (Oct 11: suspected spills were bare farm land
or water, as in 2025). Photo A: the last NAIP before the date. Photo B: for a known spill, the first NAIP 60 days or
more after it; for a suspect, NAIP from the summer right after the spring the detector scored (scored_spring: the first
spring starting after the date), so the label tests what the satellites flagged; different years; no two sites within
300 m. Suspects (independent method review, Oct 11): D38 scores with rule 5, -2 or lower, no PHMSA hazardous-liquid release of
any size or product within 1 km, drawn in turn from three score bands (BANDS) with at most 2 per spill date, 4 per
scored spring and 5 per ecoregion (select_suspects). No NAIP filter on suspects: none of four NAIP before/after measures
separated the worked examples from suspects that show nothing (discovery/naip_measure_test.py, Oct 11).
Labels to classes for D40 (fixed before the labels): suspect + bare or stained soil or dead plants = positive; suspect +
digging or clean-up = unknown, left out (remediation and routine pipeline work look alike); suspect + construction,
burned, farming or season only, or nothing = negative; "Unsure" and guesses (sure = 1) left out. Known spills must also pass plan D37 (first-matched line
confirmed as the pipe; something reached soil or water, or it burned; on the pipe, not at a station). Order: random
(numpy default_rng(392)); known spills and suspects are dealt alternately into Booklet B1 and B2 and shuffled within
each booklet.

Worked examples at the front of both booklets, with the answers shown: spills named with --examples (picked after
looking at the --preview pages) and spots on pipelines with no reported spill within 1 km. Not in the labeled sets.

Outputs (outputs/checks/spill_check/): Spill check - Booklet B1.pdf and B2.pdf; Spill check - answers - Booklet B1.xlsx
and B2.xlsx (one row per site); Spill check - sites.csv (every site: booklet, page, kind, report or score, dates,
place); photos/<site>_A.png and _B.png.
Scoring (--score; plan D50 point 5, Oct 21, 2026; no Earth Engine): the answered booklets against each known spill's
satellite flag (D29 score -2 or lower): how often flagged and unflagged spills show new damage, with a one-sided
Fisher exact test, as published (any "Yes"), and also without construction or new pipeline (D50: that is pipeline
work, not spill damage), counted as no spill damage and, as a sensitivity, left out. Sites the detector never scored
are neither. Writes outputs/results/photo_check/SUMMARY.md and photo_check.csv.
Usage:
  python discovery/spill_check.py --preview 12          preview pages: the 12 known spills the satellites score highest
  python discovery/spill_check.py --examples S078 S0xx  build the booklets
  python discovery/spill_check.py --score               score the answered booklets (D50)
"""

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import data_rules  # noqa: E402
import photo_check as pc  # noqa: E402
from common.config import EE_PROJECT, P, R  # noqa: E402

OUT = P / "outputs" / "checks" / "spill_check"
PHMSA = P / "data" / "phmsa" / "accident_hazardous_liquid_jan2010_present.txt"
BOOKLETS = ("B1", "B2")
REVIEWER = {"B1": "Reviewer 1", "B2": "Reviewer 2"}
SUSPECT_SCORE = -2.0
SUSPECTS_PER_DATE = 2  # suspects that share a spill's date (one place, one weather year) per booklet set
SUSPECTS_PER_SPRING = 4  # ... that share a scored spring (one weather year statewide)
SUSPECTS_PER_ECOREGION = 5
BANDS = [(-3.5, -2.0), (-6.0, -3.5), (-np.inf, -6.0)]  # suspect score bands, drawn in turn (near the threshold too)
NO_RELEASE_M = 1000.0  # no PHMSA hazardous-liquid release of any size or product within this, m
SEASON_DAYS = 45  # Photo A and Photo B at most this far apart in the calendar year (same season)
MAX_LAG_YEARS = 3  # Photo B within this many years of the spill (damage grows back)
WHAT = [
    "Bare or stained soil",
    "Brown or dead plants",
    "Digging or clean-up",
    "Construction or new pipeline",
    "Burned",
    "Farming or season only",
    "Nothing",
    "Other",
]
QUESTIONS = [
    ("1. Is there new damage or disturbance inside the circle in Photo B?", "Yes   /   No   /   Unsure"),
    ("2. What is it?", "   /   ".join(WHAT[:4])),
    ("", "   /   ".join(WHAT[4:])),
    ("3. How sure are you?", "1 = guess   /   2 = fairly sure   /   3 = very sure"),
    (
        "4. Was the circle already disturbed in Photo A?   5. Is it mostly road, pad or buildings?",
        "Yes / No        Yes / No",
    ),
]
COLUMNS = [
    ("Site", 11, None, None),
    ("Kind", 13, None, None),
    ("Date", 11, None, None),
    (
        "New damage in Photo B?",
        15,
        ["Yes", "No", "Unsure"],
        "Is there new damage or disturbance inside the circle in Photo B?",
    ),
    ("What is it?", 24, WHAT, "The main thing you see. More than one? Put the rest in Notes."),
    ("How sure?", 10, ["1", "2", "3"], "1 = guess, 2 = fairly sure, 3 = very sure"),
    ("Disturbed in Photo A?", 14, ["Yes", "No"], "Was the circle already disturbed in Photo A?"),
    ("Mostly road, pad or buildings?", 16, ["Yes", "No"], "Is the circle mostly road, pad or buildings?"),
    ("Notes", 50, None, None),
]


def product(commodity: str) -> str:
    c = str(commodity).upper()
    return (
        "crude oil"
        if c.startswith("CRUDE")
        else "refined product"
        if c.startswith("REFINED")
        else "HVL"
        if c.startswith("HVL")
        else str(commodity).lower()
    )


def season_gap(a: pd.Timestamp, b: pd.Timestamp) -> int:
    """Days between two dates' places in the calendar year (0 = same day of year, at most 182)."""
    d = abs(a.dayofyear - b.dayofyear)
    return min(d, 365 - d)


def scored_spring(date: pd.Timestamp) -> int:
    """The spring the detector scores for a spill date: the first spring (March 1 - May 1) starting after it
    (spills.spring_status; a date inside a spring is scored the spring after)."""
    return date.year if pd.Timestamp(f"{date.year}-03-01") > date else date.year + 1


def phmsa_releases(crs: str) -> np.ndarray:
    """Every PHMSA hazardous-liquid release in Texas, 2010 on (any size, any product), as x, y in crs."""
    import geopandas as gpd

    d = pd.read_csv(
        PHMSA,
        sep="\t",
        encoding="latin-1",
        low_memory=False,
        usecols=["LOCATION_LATITUDE", "LOCATION_LONGITUDE", "ONSHORE_STATE_ABBREVIATION"],
    )
    d = d[(d["ONSHORE_STATE_ABBREVIATION"] == "TX") & d["LOCATION_LATITUDE"].notna()]
    g = gpd.GeoSeries(gpd.points_from_xy(d["LOCATION_LONGITUDE"], d["LOCATION_LATITUDE"]), crs=4326).to_crs(crs)
    return np.c_[g.x, g.y]


def candidates(ee, spills, sites, all_spills, min_days):
    """Known spills and suspected sites that pass the rules, with their photo years; and clean no-spill spots."""
    sc = pd.read_csv(R / "spill_detector_synth" / "scores.csv")
    sc = sc[(sc.record == "Landsat") & (sc.comparison == "every spill with 4 springs before")]
    sus = sc[(sc.kind == "fake") & (sc.S <= SUSPECT_SCORE)].sort_values("S")
    spill_score = sc[sc.kind == "spill"].set_index("spill_id")["S"]
    xy = sites.set_index("site_id")[["x", "y"]]
    sp_xy = np.r_[np.c_[all_spills.geometry.x, all_spills.geometry.y], phmsa_releases(pc.CRS)]
    near_spill = lambda s: float(np.hypot(*(sp_xy - xy.loc[s].values).T).min())  # noqa: E731
    sus = sus[sus.site_id.isin(xy.index)]
    sus = sus[[near_spill(s) >= NO_RELEASE_M for s in sus.site_id]]
    spill_pts = sites[sites.site == "spill"]
    clean = sites[(sites.site == "candidate") & ~sites.other_spill_within_1km.astype(bool)]
    ids = set(spill_pts.site_id) | set(clean.site_id) | set(sus.site_id)
    pts = sites[sites.site_id.isin(ids)]
    land = data_rules.landcover_rule("spills_2010").set_index("site_id")  # D37 rule 5
    imp = land["impervious_pct"]
    dates = pc.point_dates(ee, pts[["site_id", "x", "y"]])
    by_site = {s: g.date for s, g in dates.groupby("site_id")}
    sdate = spills.set_index("spill_id")["date"]
    ruled = pc.passes_rules(spills)
    out = {"rules": 0, "paved": 0, "farm or water": 0, "photos": 0}
    rows = []

    eco = spills.set_index("spill_id")["ecoregion"]

    def add(kind, sid, site, date, score):
        why = land["land_left_out_because"].get(site, "no land cover")
        if not land["land_ok"].get(site, False):
            out["paved" if why == "paved or built" else "farm or water"] += kind == "known spill"
            return
        spring = scored_spring(date)
        # Photo B: a known spill's first photo 60+ days after it; a suspect's first photo after the spring the
        # detector scored, from that same year (the season the satellites flagged), so the label tests the flag
        b_from = date + pd.Timedelta(days=min_days)
        if kind == "suspected":
            b_from = max(b_from, pd.Timestamp(f"{spring}-05-01"))
        have = by_site.get(site, pd.Series(dtype="datetime64[ns]"))
        before = have[have < date].sort_values(ascending=False).head(2)  # the last two flights before
        after = have[(have >= b_from) & (have <= date + pd.DateOffset(years=MAX_LAG_YEARS))].sort_values()
        if kind == "suspected":
            after = after[after.dt.year == spring]
        # the latest Photo A and the earliest Photo B from the same season (Oct 12: NAIP is flown May-December
        # only, and a July photo against a December one shows the season, not damage)
        pair = next(
            ((a, b) for a in before for b in after if a.year < b.year and season_gap(a, b) <= SEASON_DAYS), None
        )
        if pair is None:
            out["photos"] += kind == "known spill"
            return
        a, b = pair
        rows.append(
            {
                "kind": kind,
                "spill_id": sid,
                "site_id": site,
                "date": date,
                "year_a": a.year,
                "year_b": b.year,
                "a_date": a,
                "b_from": b,
                "scored_spring": spring,
                "ecoregion": eco.get(sid),
                "photo_b_months_after_scored_spring": round((b - pd.Timestamp(f"{spring}-05-01")).days / 30.44, 1),
                "impervious_pct": imp.get(site, 0.0),
                "score": score,
                "crop_or_hay_pct": 100 * land["crop_or_hay_share"].get(site),
                "water_pct": 100 * land["water_share"].get(site),
            }
        )

    for sid in sorted(spill_pts.spill_id):
        if sid not in ruled:
            out["rules"] += 1
            continue
        add("known spill", sid, f"{sid}_spill", sdate[sid], spill_score.get(sid, np.nan))
    for r in sus.itertuples():
        add("suspected", r.spill_id, r.site_id, sdate[r.spill_id], r.S)
    clean = clean.assign(impervious_pct=clean.site_id.map(imp))
    return pd.DataFrame(rows), clean[clean.site_id.map(land["land_ok"]).fillna(False).astype(bool)], by_site, out


def dedupe(sel: pd.DataFrame, xy: pd.DataFrame, rng) -> pd.DataFrame:
    """Known spills first, then suspects (strongest first); a place within MIN_SEP of one already kept is shown once."""
    order = list(rng.permutation(np.flatnonzero(sel.kind == "known spill"))) + list(
        np.flatnonzero(sel.kind == "suspected")
    )
    kept, taken = [], []
    for k in order:
        r = sel.iloc[k]
        p = xy.loc[r.site_id].values
        if taken and np.hypot(*(np.asarray(taken) - p).T).min() < pc.MIN_SEP:
            continue
        kept.append(r)
        taken.append(p)
    return pd.DataFrame(kept).reset_index(drop=True)


def select_suspects(su: pd.DataFrame, n: int, rng) -> pd.DataFrame:
    """Up to n suspects, drawn in turn from the score bands (random order within each), at most SUSPECTS_PER_DATE per
    spill date, SUSPECTS_PER_SPRING per scored spring and SUSPECTS_PER_ECOREGION per ecoregion, so the labels cover
    the detector's whole flagged range, several years and several regions (independent method review, Oct 11)."""
    pools = [list(rng.permutation(np.flatnonzero((su["score"] > lo) & (su["score"] <= hi)))) for lo, hi in BANDS]
    picked, used = [], {"spill_id": {}, "scored_spring": {}, "ecoregion": {}}
    caps = {"spill_id": SUSPECTS_PER_DATE, "scored_spring": SUSPECTS_PER_SPRING, "ecoregion": SUSPECTS_PER_ECOREGION}
    while len(picked) < n and any(pools):
        for pool in pools:
            while pool and len(picked) < n:
                r = su.iloc[pool.pop(0)]
                if all(used[k].get(r[k], 0) < caps[k] for k in caps):
                    picked.append(r)
                    for k in caps:
                        used[k][r[k]] = used[k].get(r[k], 0) + 1
                    break
    return pd.DataFrame(picked)


def photos_for(ee, sel, min_days):
    """Download and stretch Photo A and Photo B for every row (site_id, x, y, date, b_from, year_a, year_b)."""
    chips = pd.concat(
        [sel.assign(photo="A", year=sel.year_a), sel.assign(photo="B", year=sel.year_b)], ignore_index=True
    )
    chips["p_id"], chips["spill_date"] = chips["site_id"], chips["date"]
    tiles = pc.chip_tiles(ee, chips)
    raw, shown = {}, {}
    cache = OUT / "_photo cache"  # raw downloads, so a layout change needs no new download
    cache.mkdir(parents=True, exist_ok=True)
    for r, t in zip(chips.itertuples(), tiles):
        a_ref = r.a_date + pd.Timedelta(days=1) if pd.notna(getattr(r, "a_date", pd.NaT)) else r.spill_date
        order, _ = pc.stack(t, "A", a_ref, 0) if r.photo == "A" else pc.stack(t, "B", r.b_from, 0)
        if not order:
            raise SystemExit(f"{r.site_id} photo {r.photo}: no NAIP tiles in {r.year}")
        top = [u for u in order if u["pt"]]
        shown[(r.site_id, r.photo)] = top[-1]["date"] if top else pd.NaT
        tag = hashlib.sha1(f"{r.site_id}|{r.photo}|{'|'.join(u['id'] for u in order)}".encode()).hexdigest()[:10]
        f = cache / f"{r.site_id}_{r.photo}_{tag}.npy"
        if f.exists():
            raw[(r.site_id, r.photo)] = np.load(f)
        else:
            raw[(r.site_id, r.photo)] = pc.thumb(ee, r.x, r.y, order)
            np.save(f, raw[(r.site_id, r.photo)])
        print(f"  {r.site_id} photo {r.photo} ready", flush=True)
    return {s: pc.stretch(raw[(s, "A")], raw[(s, "B")]) for s in sel.site_id}, shown


def page(pdf, title, subtitle, rgbs, captions, footer, pageno, pages, answer=None, questions=True):
    import matplotlib.pyplot as plt

    W, H = 11.0, 8.5
    fig = plt.figure(figsize=(W, H))
    size, gap = 4.2, 0.5
    left = (W - 2 * size - gap) / 2
    bottom = 3.05
    fig.text(left / W, (H - 0.35) / H, title, fontsize=24, fontweight="bold", va="top")
    fig.text(left / W, (H - 0.82) / H, subtitle, fontsize=12.5, color="#333333", va="top")
    for k, (rgb, cap) in enumerate(zip(rgbs, captions)):
        x0 = left + k * (size + gap)
        ax = fig.add_axes([x0 / W, bottom / H, size / W, size / H])
        pc.show(ax, rgb)
        fig.text((x0 + size / 2) / W, (bottom - 0.08) / H, cap, fontsize=14, fontweight="bold", ha="center", va="top")
    y = 2.62
    fig.add_artist(plt.Line2D([left / W, (W - left) / W], [(y + 0.1) / H] * 2, color="#BBBBBB", lw=0.8))
    if answer:
        fig.text(left / W, y / H, "The answer", fontsize=14, fontweight="bold", color="#500000", va="top")
        for k, ln in enumerate(pc.wrap(answer, 100)):
            fig.text(left / W, (y - 0.32 - 0.25 * k) / H, ln, fontsize=12.5, va="top")
    elif questions:
        for q, choices in QUESTIONS:
            if q:
                fig.text(left / W, y / H, q, fontsize=12, fontweight="bold", va="top")
                y -= 0.21
            fig.text((left + 0.3) / W, y / H, choices, fontsize=11.5, va="top", color="#222222")
            y -= 0.24
    fig.text(left / W, 0.25 / H, footer, fontsize=10, color="#555555", va="bottom")
    fig.text(
        (W - left) / W, 0.25 / H, f"page {pageno} of {pages}", fontsize=10, color="#555555", va="bottom", ha="right"
    )
    pdf.savefig(fig)
    plt.close(fig)


def instructions(pdf, booklet, n_known, n_sus, n_examples):
    import matplotlib.pyplot as plt

    W, H = 11.0, 8.5
    fig = plt.figure(figsize=(W, H))
    y, left = H - 0.6, 0.8

    def put(text, size, dy, x=left, **kw):
        nonlocal y
        fig.text(x / W, y / H, text, fontsize=size, va="top", **kw)
        y -= dy

    put(f"Spill check · Booklet {booklet}", 28, 0.55, fontweight="bold")
    count = f"{n_known} known spills" + (f" and {n_sus} suspected spills" if n_sus else "")
    put(f"GEOG 392 Group 10   ·   {REVIEWER[booklet]}   ·   {count}", 13, 0.42, color="#444444")
    what = (
        "You're checking whether reported pipeline spills left damage you can see from the air. Each spill here was "
        "reported to the federal pipeline regulator (PHMSA). Your answers tell us how many spills a detector could "
        "ever see, and train our satellite spill detector."
    )
    if n_sus:
        what += (
            " Suspected spills are places on pipelines where the satellites saw plants die back but nobody "
            "reported a spill: they could be unreported spills, clean-up, construction, fire or farming."
        )
    sections = [
        (
            "What this is",
            [
                ("•", what),
                (
                    "•",
                    "Each site has two aerial photos (USDA NAIP, about 1 m detail) of the same 200 m × 200 m square, taken in "
                    "the same season of different years: Photo A before the spill, Photo B after it.",
                ),
            ],
        ),
        (
            "How to do it",
            [
                (
                    "1.",
                    f"Read the one-page guide next (spill scar or something else?), then the {n_examples} worked examples: "
                    "what spill damage looks like and what ordinary change looks like, with the answer on each page.",
                ),
                (
                    "2.",
                    "For each site, look inside the yellow circle (100 m across) in Photo A, then Photo B, and answer the "
                    "questions in your answers file."
                    + (" For a suspected site, the most useful answer is what it looks like." if n_sus else ""),
                ),
                (
                    "3.",
                    "Many known spills may show nothing in the photos (small, cleaned up, or grown back by Photo B), and "
                    "most damage is far smaller than in the examples: a patch a few meters across counts. “No” is a "
                    "normal answer for a known spill.",
                ),
                (
                    "4.",
                    "Different seasons change colors and crops; that alone isn't damage. “Unsure” is a useful answer. "
                    "Zoom in on the PDF as much as you like; about a minute per site.",
                ),
            ],
        ),
        (
            "Where to record your answers",
            [
                (
                    "•",
                    f"“Spill check - answers - Booklet {booklet}”, one row per site, in page order. Pick from the "
                    "dropdowns; anything else goes in Notes. It saves by itself in Google Sheets.",
                ),
            ],
        ),
    ]
    for head, items in sections:
        y -= 0.08
        put(head, 16, 0.37, fontweight="bold", color="#500000")
        for mark, text in items:
            fig.text((left + 0.1) / W, y / H, mark, fontsize=11.5, va="top")
            for ln in pc.wrap(text, 102):
                put(ln, 11.5, 0.225, x=left + 0.42)
            y -= 0.06
    if y < 0.4:
        raise RuntimeError("the instructions page overflows; shorten the text")
    pdf.savefig(fig)
    plt.close(fig)


GUIDE = [  # (heading, answer to pick, what it looks like)
    (
        "Could be the spill",
        [
            (
                "Spill or clean-up scar",
                "Bare or stained soil, or Digging or clean-up",
                "New since Photo A, irregular in shape, on or next to the pipe. Fresh bare or darker subsoil, tire tracks, "
                "spoil piles, a pit or a berm; sometimes a dark stain on the ground.",
            ),
            (
                "Plants killed by the spill",
                "Brown or dead plants",
                "A patch of brown or gray plants with green ones all around it, often running downhill or along a drainage "
                "from one point.",
            ),
        ],
    ),
    (
        "Usually something else",
        [
            (
                "Pipeline work",
                "Construction or new pipeline",
                "Straight edges and an even width along the whole line, often past the edge of the photo. A new strip beside "
                "an old one is a new pipeline.",
            ),
            (
                "Ranch and lease clearings",
                "Other (say what in Notes)",
                "Senderos (straight lanes cut for hunting), food plots (rectangles, often in planted rows), lease roads, well "
                "pads (bright caliche squares). They don't follow the pipe.",
            ),
            (
                "Fire",
                "Burned",
                "Black or dark gray ground with a sharp edge, running across the strip and the land beside it.",
            ),
            (
                "Season, drought or farming",
                "Farming or season only",
                "The whole photo changes color, not one spot; plowed, planted or harvested fields.",
            ),
        ],
    ),
]
HABITS = [
    ("1.", "Judge change, not clearings. If it's already there in Photo A, it isn't new damage."),
    (
        "2.",
        "Read the shape. Irregular and centered on the pipe points to the spill; straight lines and neat "
        "rectangles point to people.",
    ),
    (
        "3.",
        "“No” and “Unsure” are good answers. Knowing it's a reported spill makes any clearing look like one: we want "
        "an honest count, not a confirmation.",
    ),
]


def guide(pdf):
    """Page 2: how to tell a spill scar from the clearings people make on purpose (Oct 12: a clearing alone is not evidence)."""
    import matplotlib.pyplot as plt

    W, H = 11.0, 8.5
    fig = plt.figure(figsize=(W, H))
    fig.text(0.8 / W, (H - 0.6) / H, "Spill scar or something else?", fontsize=26, fontweight="bold", va="top")
    fig.text(
        0.8 / W,
        (H - 1.15) / H,
        "A clearing on its own isn't damage. Ask two things: what's new in Photo B, and what shape is it?",
        fontsize=13,
        color="#444444",
        va="top",
    )
    for col, (head, items) in enumerate(GUIDE):
        x, y = 0.8 + col * 4.95, H - 1.75
        fig.text(x / W, y / H, head, fontsize=15, fontweight="bold", color="#500000", va="top")
        y -= 0.42
        for name, pick, looks in items:
            fig.text(x / W, y / H, name, fontsize=12, fontweight="bold", va="top")
            y -= 0.22
            fig.text(x / W, y / H, f"Pick: {pick}", fontsize=10.5, color="#500000", va="top", style="italic")
            y -= 0.21
            for ln in pc.wrap(looks, 60):
                fig.text(x / W, y / H, ln, fontsize=10.5, va="top")
                y -= 0.19
            y -= 0.12
        if y < 1.95:
            raise RuntimeError("the guide page overflows; shorten the text")
    y = 1.85
    fig.text(0.8 / W, y / H, "Three habits", fontsize=15, fontweight="bold", color="#500000", va="top")
    y -= 0.38
    for mark, text in HABITS:
        fig.text(0.9 / W, y / H, mark, fontsize=11, va="top")
        for ln in pc.wrap(text, 112):
            fig.text(1.25 / W, y / H, ln, fontsize=11, va="top")
            y -= 0.22
        y -= 0.05
    pdf.savefig(fig)
    plt.close(fig)


def sheets(out: Path, rows_by_booklet: dict):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.datavalidation import DataValidation

    thin = Side(style="thin", color="BBBBBB")
    for b, rows in rows_by_booklet.items():
        wb = Workbook()
        ws = wb.active
        ws.title = f"Booklet {b}"
        ws.append([c[0] for c in COLUMNS])
        for row in rows:
            ws.append(list(row) + [None] * (len(COLUMNS) - len(row)))
        last = len(rows) + 1
        for j, (head, width, choices, prompt) in enumerate(COLUMNS, start=1):
            col = get_column_letter(j)
            ws.column_dimensions[col].width = width
            h = ws.cell(row=1, column=j)
            h.font, h.fill = Font(bold=True, color="FFFFFF"), PatternFill("solid", fgColor="500000")
            h.alignment = Alignment(wrap_text=True, vertical="center", horizontal="center")
            for i in range(2, last + 1):
                c = ws.cell(row=i, column=j)
                c.alignment = Alignment(
                    wrap_text=True, vertical="top", horizontal="left" if j == len(COLUMNS) else "center"
                )
                c.border = Border(top=thin, bottom=thin, left=thin, right=thin)
            if choices:
                dv = DataValidation(
                    type="list",
                    formula1='"' + ",".join(choices) + '"',
                    allow_blank=True,
                    showErrorMessage=True,
                    showInputMessage=True,
                    promptTitle=head[:32],
                    prompt=prompt,
                )
                ws.add_data_validation(dv)
                dv.add(f"{col}2:{col}{last}")
        ws.row_dimensions[1].height = 34
        ws.freeze_panes = "D2"
        wb.save(out / f"Spill check - answers - Booklet {b}.xlsx")


FLAG = -2.0  # D29: a known spill is flagged at 2 pooled spreads below its own springs before
CONSTRUCTION = "Construction or new pipeline"
SCORE_OUT = R / "photo_check"


RECORDED = Path(__file__).resolve().parent / "inputs"  # the Nov 8 answers and sites as kept in the repository


def answer_rows() -> pd.DataFrame:
    """The answered rows of the booklets: from the answer workbooks in OUT when they are there, otherwise from the copy
    recorded in this repository (discovery/inputs/photo_check_answers.csv: the same rows and answers, without the
    reviewers' free-text Notes, which nothing reads)."""
    import openpyxl

    rows = []
    for f in sorted(OUT.glob("Spill check - answers - Booklet *.xlsx")):
        vals = list(openpyxl.load_workbook(f, data_only=True).active.iter_rows(values_only=True))
        d = pd.DataFrame(vals[1:], columns=vals[0]).dropna(subset=["New damage in Photo B?"])
        rows.append(d.assign(booklet=f.stem.rsplit(" ", 1)[-1]))
    if rows:
        return pd.concat(rows, ignore_index=True)
    print(f"no answer workbooks in {OUT}: using the recorded answers in {RECORDED}", file=sys.stderr)
    return pd.read_csv(RECORDED / "photo_check_answers.csv")


def answers() -> pd.DataFrame:
    """Every answered row of the booklets' answer files with its site's satellite score (Spill check - sites.csv)."""
    f = OUT / "Spill check - sites.csv"
    sites = pd.read_csv(f if f.exists() else RECORDED / "photo_check_sites.csv")
    d = answer_rows().merge(
        sites[["booklet", "label", "spill_id", "barrels", "satellite_score"]],
        left_on=["booklet", "Site"],
        right_on=["booklet", "label"],
        how="left",
    )
    scored = d["satellite_score"].notna()  # a site the detector never scored is neither flagged nor not
    d["group"] = np.where(~scored, "not scored", np.where(d["satellite_score"] <= FLAG, "flagged", "not flagged"))
    return d


def flag_test(d: pd.DataFrame, damage: pd.Series, keep: pd.Series | None = None) -> dict:
    """Flagged against unflagged known spills: how many show damage, and a one-sided Fisher exact test that flagged
    spills show it more often; keep: only these rows."""
    from scipy.stats import fisher_exact

    keep = pd.Series(True, index=d.index) if keep is None else keep
    fl, un = keep & (d["group"] == "flagged"), keep & (d["group"] == "not flagged")
    table = [
        [int((fl & damage).sum()), int((fl & ~damage).sum())],
        [int((un & damage).sum()), int((un & ~damage).sum())],
    ]
    return {
        "flagged_damage": table[0][0],
        "flagged": int(fl.sum()),
        "unflagged_damage": table[1][0],
        "unflagged": int(un.sum()),
        "fisher_p_one_sided": float(fisher_exact(table, alternative="greater").pvalue),
    }


def score():
    """Plan D50 (d): the photo check as published (any new damage) beside the same comparison without construction or
    new pipeline (counted as no spill damage; and, as a sensitivity, those sites left out)."""
    d = answers()
    yes = d["New damage in Photo B?"] == "Yes"
    constr = d["What is it?"] == CONSTRUCTION
    tests = {
        "as published: any new damage": flag_test(d, yes),
        "without construction or new pipeline (counted as no spill damage)": flag_test(d, yes & ~constr),
        "without construction or new pipeline (those sites left out)": flag_test(d, yes, ~(yes & constr)),
    }
    SCORE_OUT.mkdir(parents=True, exist_ok=True)
    t = pd.DataFrame([{"comparison": k, **v} for k, v in tests.items()])
    t.to_csv(SCORE_OUT / "photo_check.csv", index=False)
    kinds = d.loc[yes, "What is it?"].value_counts()
    L = [
        "# Photo check: do the spills the satellites flag show damage in the photos? (plan D50 point 5)",
        "",
        f"{len(d)} known spills answered by {', '.join(REVIEWER[b] for b in sorted(d['booklet'].unique()))} (one rater "
        f"per photo); {int((d['group'] != 'not scored').sum())} scored by the satellite detector (D29), "
        f"{int((d['group'] == 'not scored').sum())} not scored (left out of the comparison). Flag: score {FLAG:g} or "
        "lower. New damage seen: " + ", ".join(f"{k} {v}" for k, v in kinds.items()) + ".",
        "",
        "| comparison | flagged spills with damage | unflagged spills with damage | one-sided Fisher p |",
        "|---|---|---|---|",
    ]
    for k, v in tests.items():
        L.append(
            f"| {k} | {v['flagged_damage']} of {v['flagged']} | {v['unflagged_damage']} of {v['unflagged']} | "
            f"{v['fisher_p_one_sided']:.3f} |"
        )
    from spills import events_table

    ev = events_table(write=False)
    known = ev.loc[ev.index.isin(d["spill_id"].dropna())]
    multi = known[known["n_reports"] > 1]
    shared = known["event_id"].duplicated().sum()
    p = [v["fisher_p_one_sided"] for v in tests.values()]
    L += [
        "",
        "Construction or new pipeline is pipeline work, not spill damage (D50), so the second row is the fairer "
        "test of the flag; the first is the number published before D50. "
        + (
            "None reaches p < 0.05: a hint the flag helps, not proof."
            if min(p) >= 0.05
            else "Some rows reach p < 0.05; read the second row first."
        )
        + " Spill events (D50): "
        + (
            "; ".join(
                f"{s}'s answer stands for the {r['reports'].replace('; ', ' + ')} event "
                f"({r['event_barrels']:,.0f} barrels)"
                for s, r in multi.iterrows()
            )
            or "no event has two reports"
        )
        + (
            f"; {shared} answered spills share an event with another."
            if shared
            else "; no two answered spills belong to one event."
        ),
        "",
        "First results, not findings.",
    ]
    (SCORE_OUT / "SUMMARY.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--known", type=int, default=20, help="known spills per booklet")
    ap.add_argument(
        "--suspected",
        type=int,
        default=0,
        help="suspected spills per booklet (0 since Oct 12: NAIP has no spring photos to test a spring flag)",
    )
    ap.add_argument("--examples", nargs="*", default=[], help="known spills shown as worked examples of visible damage")
    ap.add_argument("--answers", nargs="*", default=[], help="one answer text per --examples spill (same order)")
    ap.add_argument("--no-spill-examples", type=int, default=2)
    ap.add_argument(
        "--preview", type=int, default=0, help="only write preview pages for the N highest-scored known spills"
    )
    ap.add_argument("--seed", type=int, default=392)
    ap.add_argument("--min-days", type=int, default=60)
    ap.add_argument("--score", action="store_true", help="score the answered booklets (plan D50; no Earth Engine)")
    a = ap.parse_args()
    if a.score:
        return score()
    import ee
    import matplotlib

    matplotlib.use("Agg")
    matplotlib.rcParams["pdf.fonttype"] = 42
    from matplotlib.backends.backend_pdf import PdfPages

    ee.Initialize(project=EE_PROJECT)
    spills, sites, _, all_spills = pc.load()
    sites = sites.copy()
    sel, clean, by_site, counts = candidates(ee, spills, sites, all_spills, a.min_days)
    xy = sites.set_index("site_id")[["x", "y"]]
    s_ix = spills.set_index("spill_id")
    rng = np.random.default_rng(a.seed)
    sel = dedupe(sel, xy, rng).join(xy, on="site_id")
    kn, su = sel[sel.kind == "known spill"], sel[sel.kind == "suspected"]
    n_flag = len(su)
    su = select_suspects(su, len(BOOKLETS) * a.suspected, rng) if a.suspected else su.iloc[0:0]
    print(
        f"suspects: {n_flag} usable; picked {len(su)}: by score band "
        f"{[int(((su['score'] > lo) & (su['score'] <= hi)).sum()) for lo, hi in BANDS]}, "
        f"springs {su['scored_spring'].value_counts().sort_index().to_dict()}, "
        f"ecoregions {su['ecoregion'].value_counts().to_dict()}"
    )
    print(
        f"known spills usable: {len(kn)} (left out: {counts['rules']} by the D37 rules 2-3, {counts['paved']} paved or "
        f"built, {counts['farm or water']} mostly crops, hay or water (rule 5), "
        f"{counts['photos']} without a same-season NAIP pair before and {a.min_days}+ days after, within {MAX_LAG_YEARS} "
        f"years); suspected sites used: {len(su)}"
    )
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "photos").mkdir(exist_ok=True)

    def info(r):
        if r.kind == "known spill":
            s = s_ix.loc[r.spill_id]
            return f"Known spill: {product(s.commodity)}, {s.barrels:,.0f} barrels, reported {r.date:%B %d, %Y}"
        return (
            f"Suspected: in spring {r.scored_spring} plant cover fell well below similar sites (score "
            f"{r.score:.1f}); no release within 1 km"
        )  # one line on the page: keep under 100 characters

    if a.preview:
        top = kn.sort_values("score").head(a.preview)
        rgb, shown = photos_for(ee, top, a.min_days)
        with PdfPages(OUT / "_preview - example candidates.pdf") as pdf:
            for k, r in enumerate(top.itertuples(), start=1):
                caps = [f"Photo {ph} — {shown[(r.site_id, ph)]:%B %Y}" for ph in "AB"]
                page(
                    pdf,
                    f"Candidate {r.spill_id}",
                    info(r) + f"  (satellite score {r.score:+.1f})",
                    rgb[r.site_id],
                    caps,
                    "Preview only, for choosing worked examples.",
                    k,
                    len(top),
                    questions=False,
                )
        print("wrote the preview")
        return

    ex = kn[kn.spill_id.isin(a.examples)]
    kn = kn[~kn.spill_id.isin(a.examples)]
    pool = [s for s in clean.itertuples() if s.spill_id not in set(a.examples) and s.spill_id in set(sel.spill_id)]
    years = sel.drop_duplicates("spill_id").set_index("spill_id")
    nospill = []
    for i in rng.permutation(len(pool)):
        s = pool[i]
        ya, yb = years.loc[s.spill_id, ["year_a", "year_b"]]
        have = set(by_site.get(s.site_id, pd.Series(dtype="datetime64[ns]")).dt.year)
        if ya in have and yb in have:
            date = years.loc[s.spill_id, "date"]
            nospill.append(
                {
                    "kind": "no spill",
                    "spill_id": s.spill_id,
                    "site_id": s.site_id,
                    "date": date,
                    "b_from": date + pd.Timedelta(days=a.min_days),
                    "year_a": ya,
                    "year_b": yb,
                }
            )
        if len(nospill) == a.no_spill_examples:
            break
    nospill = pd.DataFrame(nospill).join(xy, on="site_id")
    deal = {}
    for k, b in enumerate(BOOKLETS):
        d = pd.concat([kn.iloc[k::2].head(a.known), su.iloc[k::2].head(a.suspected)])
        deal[b] = d.iloc[rng.permutation(len(d))].reset_index(drop=True)
    allrows = pd.concat([ex, nospill] + list(deal.values()), ignore_index=True)
    rgb, shown = photos_for(ee, allrows, a.min_days)
    for s in allrows.site_id:
        pc.save_png(rgb[s][0], OUT / "photos" / f"{s}_A.png")
        pc.save_png(rgb[s][1], OUT / "photos" / f"{s}_B.png")

    answers = dict(zip(a.examples, a.answers))
    examples = [
        (
            f"Example: known spill {r.spill_id}",
            info(r),
            r.site_id,
            answers.get(
                r.spill_id, "Yes: new bare or disturbed ground inside the circle in Photo B that wasn't in Photo A."
            ),
        )
        for r in ex.itertuples()
    ]
    examples += [
        (
            "Example: no spill here",
            "A spot on a pipeline with no reported spill within 1 km",
            r.site_id,
            "No: colors and plants differ between the photos because of the season and the year, but nothing new "
            "was dug, stained, burned or killed inside the circle.",
        )
        for r in nospill.itertuples()
    ]
    rows_by_booklet, table = {}, []
    n_sus = {}
    for b, d in deal.items():
        d = d.assign(
            label=[r.spill_id if r.kind == "known spill" else f"{b}-U{k + 1:02d}" for k, r in enumerate(d.itertuples())]
        )
        n_sus[b] = int((d.kind == "suspected").sum())
        n_pages = 2 + len(examples) + len(d)
        with PdfPages(OUT / f"Spill check - Booklet {b}.pdf", metadata={"Title": f"Spill check - Booklet {b}"}) as pdf:
            instructions(pdf, b, len(d) - n_sus[b], n_sus[b], len(examples))
            guide(pdf)
            k = 3
            for title, sub, site, answer in examples:
                caps = [f"Photo {ph} — {shown[(site, ph)]:%B %Y}" for ph in "AB"]
                page(
                    pdf,
                    title,
                    sub,
                    rgb[site],
                    caps,
                    "Worked example: the answer is below; nothing to record.",
                    k,
                    n_pages,
                    answer=answer,
                )
                k += 1
            rows = []
            for r in d.itertuples():
                caps = [f"Photo {ph} — {shown[(r.site_id, ph)]:%B %Y}" for ph in "AB"]
                title = f"Known spill {r.label}" if r.kind == "known spill" else f"Suspected site {r.label}"
                page(
                    pdf,
                    title,
                    info(r),
                    rgb[r.site_id],
                    caps,
                    f"Record your answers in “Spill check - answers - Booklet {b}”, row {r.label}.",
                    k,
                    n_pages,
                )
                rows.append(
                    (
                        r.label,
                        "Known spill" if r.kind == "known spill" else "Suspected",
                        f"{r.date:%b %Y}" if r.kind == "known spill" else f"Spring {r.scored_spring}",
                    )
                )
                table.append(
                    {
                        "booklet": b,
                        "page": k,
                        "label": r.label,
                        "kind": r.kind,
                        "site_id": r.site_id,
                        "spill_id": r.spill_id if r.kind == "known spill" else "",
                        "report_number": s_ix.loc[r.spill_id].report_number if r.kind == "known spill" else "",
                        "date": f"{r.date:%Y-%m-%d}",
                        "barrels": s_ix.loc[r.spill_id].barrels if r.kind == "known spill" else "",
                        "satellite_score": round(r.score, 2) if pd.notna(r.score) else "",
                        "scored_spring": r.scored_spring,
                        "ecoregion": r.ecoregion,
                        "photo_a_date": f"{shown[(r.site_id, 'A')]:%Y-%m-%d}",
                        "photo_b_date": f"{shown[(r.site_id, 'B')]:%Y-%m-%d}",
                        "photo_b_months_after_scored_spring": r.photo_b_months_after_scored_spring,
                        "impervious_pct": round(r.impervious_pct, 1),
                        "crop_or_hay_pct": round(r.crop_or_hay_pct, 1),
                        "water_pct": round(r.water_pct, 1),
                    }
                )
                k += 1
            rows_by_booklet[b] = rows
    sheets(OUT, rows_by_booklet)
    pd.DataFrame(table).to_csv(OUT / "Spill check - sites.csv", index=False)
    print(
        "wrote "
        + ", ".join(f"Booklet {b} ({len(d) - n_sus[b]} known, {n_sus[b]} suspected)" for b, d in deal.items())
        + f", {len(examples)} worked examples"
    )


if __name__ == "__main__":
    main()
