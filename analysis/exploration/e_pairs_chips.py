"""Poor vs well-off pairs in imagery (exploratory, Oct 25, 2026): what does the poverty difference look like on the ground?

REBUILT Nov 27, 2026 from the code in outputs/results/exploration_2026-10-25/run_log_E.txt (steps 1 to 4 and the contact sheet
of step 5); exploratory, does not decide H1-H5. The log is the only record of the October code (it was run inline, no .py
files). The logic and the seeds are the logged ones; nothing was improved.

What it asks
  Within the same T-4 system and ecoregion, segments in the poorest quarter of tracts are about 0.7 to 0.9 points less green
  than in the least poor quarter. Guess to check: well-off corridors are mowed, irrigated or kept as greenbelts, poor-tract
  corridors are bare caliche, brush or scraped. Pick matched pairs and look at them in aerial photos.

Steps (the numbers are the log's)
  1. cuts: poverty quarter edges (EP_POV150) and population density terciles over the unique tracts that hold measured pipe.
  2. candidate pairs: pool = in service, not a new strip, not a twin drawing, piece >= 900 m, a land-cover class row other than
     Crops, that class covering >= 70% of the segment, pct_less between -40 and +60. Matching cell = T4PERMIT x ecoregion x
     land cover x density tercile, comparison NDVI within +/-0.03 (at most 300 segments per side per cell, random_state=1).
     Effect pair = poor side minus well-off side of 8 to 30 points (the median such pair in the cell); control pair =
     difference within +/-1 point (the first such pair in the cell).
  3. final pick: one effect pair per ecoregion (the pair closest to a 12-point difference, each in a different T-4 system),
     plus the one dense (urban) effect pair, plus controls in three named ecoregions -> E_pairs.csv (12 effect pairs E01-E12, 3
     control pairs C13-C15, two segments each).
  4. chips (only with --fetch-chips): one 600 m x 600 m aerial photo per segment, USDA NAIP from Earth Engine
     (USDA/NAIP/DOQQ), latest year covering the segment midpoint, R G B, 1 m pixels in EPSG:6579, pulled with
     ee.data.computePixels (interactive, not a batch task). Needs an Earth Engine sign-in and project; submits no job. The
     fetch and drawing code is written from the log's description; it was NOT run in the rebuild check (Earth Engine needs
     credentials, and the figure layout details of a chip are not in the log, so the chip drawing is a best reading).
  5. contact sheet: the chips side by side, five rows of three pairs, poor side left. The layout numbers (figure size, fonts) are
     not in the log: it is a re-creation of the saved sheet, not a copy.

Not rebuilt: E_observations.csv. It holds what an observer typed in after looking at each chip at full size (seven Y / some /
- fields and a note per segment, plus a pattern per pair). It is not computed from data; the recorded file is kept in
analysis/exploration/inputs/E_observations.csv (one observer, not blind to which side was poor).

Inputs (all through common.config, or the arguments)
  --features: C_features.parquet of the same exploration (per-segment pct_less, comp_ndvi, landcover, landcover_share,
  EP_POV150, popden, new_strip, twin, x, y; default: the saved one in --out's default folder, read only);
  with --fetch-chips also the segment GeoPackages (outputs/zones/statewide) and Earth Engine.

Outputs, in the folder named by --out: E_pairs.csv, run_log_E_rebuild.txt, provenance_E.json; with --fetch-chips E_chips/
(30 PNG and chips_index.csv); E_contact_sheet.png when a chips folder with chips_index.csv exists (--chips-dir, default
--out/E_chips).

Usage: python analysis/exploration/e_pairs_chips.py [--out FOLDER] [--features PARQUET] [--fetch-chips] [--chips-dir FOLDER]
The default folder is results/exploration_2026-10-25, the saved result; the script refuses to write there while the saved
run_log_E.txt is in it (the saved results are never overwritten by accident): name another folder with --out, or pass
--overwrite-saved on purpose.
Seeds: random_state=1 for the per-side samples of step 2; nothing else is random.
Run time: about 1 to 2 minutes without chips.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import config as cfg  # noqa: E402
from common.provenance import logged_run  # noqa: E402

ORIGINAL = "exploration_2026-10-25"
CONTROL_ECOREGIONS = ["Western Gulf Coastal Plain", "High Plains", "Cross Timbers"]
CHIP_PX = 600  # 600 m x 600 m at 1 m pixels
# the log: one chip first came back as the 2023 tile with half the square missing and was pulled again as 2022
NAIP_YEAR_OVERRIDE = {("E09", "poorest"): 2022}


# ------------------------------------------------------------------------------------------------ steps 1 to 3
def make_cuts(d):
    """Step 1: poverty quarter edges and density tercile edges over the unique tracts holding measured pipe."""
    t = d.dropna(subset=["GEOID"]).drop_duplicates("GEOID")
    q1, q3 = np.nanpercentile(t.EP_POV150, [25, 75])
    d1, d2 = np.nanpercentile(t.popden, [100 / 3, 200 / 3])
    print(f"poverty quarter edges {q1:.1f} / {q3:.1f} %; density terciles {d1:,.1f} / {d2:,.1f} people per sq mi")
    return q1, q3, d1, d2


def candidate_pairs(d, q1, q3, d1, d2):
    """Step 2: one effect pair and one control pair per matching cell that has both a poorest and a least poor side."""
    d = d.copy()
    d["povq"] = np.where(d.EP_POV150 <= q1, "least poor", np.where(d.EP_POV150 > q3, "poorest", None))
    d["dens"] = pd.cut(d.popden, [-1, d1, d2, 1e9], labels=["rural", "mid", "dense"]).astype(str)
    f = d[
        d.povq.notna()
        & ~d.new_strip
        & ~d.twin
        & (d.status == "In service")
        & (d.landcover != "No class row")
        & (d.landcover != "Crops")
        & (d.landcover_share >= 0.7)
        & d.pct_less.between(-40, 60)
        & (d.piece_m >= 900)
    ].copy()
    print(f"pool: {len(f):,} segments")
    eff, ctl = [], []
    for k, g in f.groupby(["T4PERMIT", "ecoregion", "landcover", "dens"]):
        a = g[g.povq == "poorest"]
        b = g[g.povq == "least poor"]
        if len(a) == 0 or len(b) == 0:
            continue
        if len(a) > 300:
            a = a.sample(300, random_state=1)
        if len(b) > 300:
            b = b.sample(300, random_state=1)
        m = a.assign(_k=1).merge(b.assign(_k=1), on="_k", suffixes=("_p", "_r"))
        m = m[(m.comp_ndvi_p - m.comp_ndvi_r).abs() <= 0.03]
        if m.empty:
            continue
        m["diff"] = m.pct_less_p - m.pct_less_r
        e = m[m["diff"].between(8, 30)]
        if len(e):
            r = e.sort_values("diff").iloc[len(e) // 2]
            eff.append(r)
        c = m[m["diff"].abs() <= 1.0]
        if len(c):
            ctl.append(c.iloc[0])
    E = pd.DataFrame(eff)
    C = pd.DataFrame(ctl)
    print(f"{len(E)} effect cells, {len(C)} control cells")
    return E, C


def final_pick(E, C):
    """Step 3: the pairs that are kept: one per ecoregion (closest to 12 points), the dense one, three controls."""
    used = set()
    pick = []
    E = E.copy()
    C = C.copy()
    E["score"] = (E["diff"] - 12).abs()
    for eco, g in E[E.dens_p == "rural"].sort_values("score").groupby("ecoregion_p", sort=False):
        g = g[~g.T4PERMIT_p.isin(used)]
        r = g.iloc[0]
        used.add(r.T4PERMIT_p)
        pick.append(("effect", r))
    r = E[E.dens_p == "dense"].iloc[0]
    used.add(r.T4PERMIT_p)
    pick.append(("effect", r))
    C["score"] = C["diff"].abs()
    ce = []
    for eco in CONTROL_ECOREGIONS:
        g = C[(C.ecoregion_p == eco) & ~C.T4PERMIT_p.isin(used)].sort_values("score")
        r = g.iloc[0]
        used.add(r.T4PERMIT_p)
        ce.append(("control", r))
    pick += ce
    return pick


def pairs_table(pick):
    """E_pairs.csv: one row per side. Labels E01.. for effect pairs, C13.. for controls (numbered along the pick order)."""
    import pyproj

    tr = pyproj.Transformer.from_crs(6579, 4326, always_xy=True)
    rows = []
    for i, (kind, r) in enumerate(pick):
        label = f"{'E' if kind == 'effect' else 'C'}{i + 1:02d}"
        for side, s in (("poorest", "p"), ("least poor", "r")):
            lon, lat = tr.transform(r[f"x_{s}"], r[f"y_{s}"])
            rows.append(
                {
                    "pair": label,
                    "kind": kind,
                    "side": side,
                    "segment_id": r[f"segment_id_{s}"],
                    "T4PERMIT": r[f"T4PERMIT_{s}"],
                    "OPER_NM": r[f"OPER_NM_{s}"],
                    "ecoregion": r[f"ecoregion_{s}"],
                    "landcover": r[f"landcover_{s}"],
                    "landcover_share": round(float(r[f"landcover_share_{s}"]), 2),
                    "density": r[f"dens_{s}"],
                    "GEOID": r[f"GEOID_{s}"],
                    "EP_POV150": r[f"EP_POV150_{s}"],
                    "pct_less": round(float(r[f"pct_less_{s}"]), 2),
                    "comp_ndvi": round(float(r[f"comp_ndvi_{s}"]), 4),
                    "pair_diff_points": round(float(r["diff"]), 2),
                    "x_6579": round(float(r[f"x_{s}"]), 1),
                    "y_6579": round(float(r[f"y_{s}"]), 1),
                    "lon": round(float(lon), 6),
                    "lat": round(float(lat), 6),
                }
            )
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------------- step 4
def chip_name(pair, side, segment_id):
    return f"{pair}_{'poor' if side == 'poorest' else 'welloff'}_{segment_id}.png"


def fetch_chips(pairs, chips_dir):
    """Step 4: NAIP chips from Earth Engine (interactive computePixels, no export job). Needs `earthengine authenticate`."""
    import glob

    import ee
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pyogrio

    ee.Initialize(project=cfg.EE_PROJECT)
    chips_dir.mkdir(parents=True, exist_ok=True)
    gp = {Path(f).name[:2]: f for f in glob.glob(str(cfg.S / "[0-9][0-9]_*.gpkg"))}
    index = []
    for _, r in pairs.iterrows():
        code = r.segment_id.split("-")[2]
        geom = pyogrio.read_dataframe(gp[code], layer="segments", where=f"segment_id = '{r.segment_id}'").geometry.iloc[
            0
        ]
        mid = geom.interpolate(0.5, normalized=True)
        x0, y1 = mid.x - CHIP_PX / 2, mid.y + CHIP_PX / 2
        n = CHIP_PX
        col = ee.ImageCollection("USDA/NAIP/DOQQ").filterBounds(ee.Geometry.Point([r.lon, r.lat]))
        years = sorted(set(col.aggregate_array("system:time_start").map(lambda t: ee.Date(t).get("year")).getInfo()))
        yr = NAIP_YEAR_OVERRIDE.get((r.pair, r.side), years[-1])
        img = col.filter(ee.Filter.calendarRange(yr, yr, "year")).mosaic().select(["R", "G", "B"])
        grid = {
            "dimensions": {"width": n, "height": n},
            "crsCode": "EPSG:6579",
            "affineTransform": {
                "scaleX": 1.0,
                "shearX": 0,
                "translateX": float(x0),
                "shearY": 0,
                "scaleY": -1.0,
                "translateY": float(y1),
            },
        }
        a = ee.data.computePixels({"expression": img, "fileFormat": "NUMPY_NDARRAY", "grid": grid})
        rgb = np.dstack([a[k].astype(float) for k in ("R", "G", "B")])
        lo, hi = np.percentile(rgb, [1, 99])
        rgb = np.clip((rgb - lo) / max(hi - lo, 1), 0, 1)  # 1-99% stretch per chip: colours not comparable across chips
        name = chip_name(r.pair, r.side, r.segment_id)
        # best reading of the log: imshow with extent, the mapped line dashed yellow, a 100 m white bar, saved at 150 dpi
        fig = plt.figure(figsize=(3.08, 3.08))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.imshow(rgb, extent=(x0, x0 + n, y1 - n, y1))
        xs, ys = geom.xy
        ax.plot(xs, ys, color="yellow", lw=1.2, ls="--")
        ax.set_xlim(x0, x0 + n)
        ax.set_ylim(y1 - n, y1)
        ax.plot([x0 + 20, x0 + 120], [y1 - n + 20, y1 - n + 20], color="white", lw=3)
        ax.axis("off")
        fig.savefig(chips_dir / name, dpi=150)
        plt.close(fig)
        index.append(
            {
                "segment_id": r.segment_id,
                "chip": name,
                "naip_year": yr,
                "naip_years_available": " ".join(str(y) for y in years),
            }
        )
        print(f"  chip {name}: NAIP {yr}", flush=True)
    pd.DataFrame(index).to_csv(chips_dir / "chips_index.csv", index=False)


# ------------------------------------------------------------------------------------------------------- step 5
def contact_sheet(pairs, chips_dir, out):
    """Step 5: five rows of three pairs, poor side left (dark red label), least-poor side right (blue label), 130 dpi."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    idx = pd.read_csv(chips_dir / "chips_index.csv", dtype={"segment_id": str}).set_index("segment_id")
    labels = list(pairs["pair"].drop_duplicates())
    fig, axs = plt.subplots(5, 6, figsize=(15.6, 15.25))
    for k, lab in enumerate(labels):
        for j, side in enumerate(("poorest", "least poor")):
            r = pairs[(pairs.pair == lab) & (pairs.side == side)].iloc[0]
            ax = axs[k // 3, (k % 3) * 2 + j]
            ax.imshow(plt.imread(chips_dir / idx.at[r.segment_id, "chip"]))
            ax.axis("off")
            who = f"{lab} control" if r.kind == "control" else f"{lab} "
            quarter = "poorest quarter" if side == "poorest" else "least poor quarter"
            ax.set_title(
                f"{who} {quarter}\n{r.pct_less:+.1f}% less green | {r.landcover}\n"
                f"{r.ecoregion[:24]} | NAIP {idx.at[r.segment_id, 'naip_year']}",
                fontsize=8,
                color="#8b0000" if side == "poorest" else "#002b6b",
            )
    fig.suptitle(
        "E: matched pipeline segments, same T-4 system, ecoregion, land cover, density; poorest-quarter tract (left) vs "
        "least-poor (right). 600 m squares, dashed = mapped pipe, bar = 100 m. E = effect pairs, C = controls.",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out / "E_contact_sheet.png", dpi=130)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=cfg.R / ORIGINAL, help=f"output folder (default results/{ORIGINAL})")
    ap.add_argument("--features", type=Path, default=None, help="C_features.parquet (default: the saved one)")
    ap.add_argument(
        "--fetch-chips", action="store_true", help="pull the NAIP chips from Earth Engine (needs a sign-in)"
    )
    ap.add_argument(
        "--chips-dir", type=Path, default=None, help="folder with the chips and chips_index.csv for the sheet"
    )
    ap.add_argument(
        "--overwrite-saved", action="store_true", help="write into a folder that holds the saved run_log_E.txt"
    )
    a = ap.parse_args(argv)
    out = a.out
    if (out / "run_log_E.txt").exists() and not a.overwrite_saved:
        raise SystemExit(
            f"{out} holds the saved results (run_log_E.txt). Name another folder with --out, or pass --overwrite-saved."
        )
    feats = a.features or cfg.R / ORIGINAL / "C_features.parquet"
    chips_dir = a.chips_dir or out / "E_chips"
    out.mkdir(parents=True, exist_ok=True)
    with logged_run(
        out,
        "run_log_E_rebuild.txt",
        inputs={"C_features": feats},
        script=__file__,
        json_name="provenance_E.json",
    ):
        d = pd.read_parquet(feats)
        q1, q3, d1, d2 = make_cuts(d)
        E, C = candidate_pairs(d, q1, q3, d1, d2)
        pairs = pairs_table(final_pick(E, C))
        pairs.to_csv(out / "E_pairs.csv", index=False)
        print(f"E_pairs.csv: {len(pairs)} rows, {pairs['pair'].nunique()} pairs")
        if a.fetch_chips:
            fetch_chips(pairs, chips_dir)
        if (chips_dir / "chips_index.csv").exists():
            contact_sheet(pairs, chips_dir, out)
            print("E_contact_sheet.png written")
        else:
            print(f"no chips folder at {chips_dir}: contact sheet not drawn")


if __name__ == "__main__":
    main()
