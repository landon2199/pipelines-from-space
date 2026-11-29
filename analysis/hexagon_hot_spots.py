"""Hot spots of the greenness gap on the 10 km hexagons (GIS Day talk, Nov 17, 2026, the hot-spot slide).

Question: do hexagons with a bigger (or smaller) gap sit next to each other more than chance allows, and in which
ecoregions are the clusters? The gap is `pct_less` (percent less green beside the pipe than nearby land of the same
cover; positive = less green), the ground-weighted median of the 1 km segments inside each hexagon.

Method (Getis-Ord Gi*, Ord and Getis 1995):
- Points: the centre (centroid) of each of the 6,039 hexagons, taken after the polygons are projected to EPSG:6579
  (metres).
- Weights: binary, not row-standardized. Each hexagon's neighborhood is itself plus its k nearest hexagon centres
  (k = 8, so 9 members). Sums over the neighborhood use weight 1, the formula is the one in analysis/gi_star.py
  (the project's open-source copy of ArcGIS Pro's Hot Spot Analysis), which this script imports: gi_bins(xy, x, k).
- Two-sided normal p-value for each z. Benjamini-Hochberg false discovery rate at 0.05 over all hexagons: the largest p
  that is at or under 0.05 * rank / n is the threshold, and every hexagon at or under it is significant. Significant
  with z > 0 = hot (less green than the average hexagon), z < 0 = cold (greener).
- Ecoregion of a hexagon: the ecoregion polygon that contains the hexagon centre, in the web-map ecoregion outlines
  (ecoregions.geojson, simplified to 100 m). Hexagons whose centre falls outside the outlines (coastal ones) are counted
  as "(outside the ecoregion outlines)"; they are not given the nearest ecoregion.
- Sensitivity: the same test with 6 and 10 neighbours (the talk gives k = 8 as a standard choice, not a tuned one).

Tie caution: on a regular hexagon grid the 7th to 12th nearest centres are equally far (6 of them at the same distance),
so k = 8 picks 2 of 6 tied centres, and which two depends on rounding noise in the coordinates. The talk's counts come
from the published web-map file, whose coordinates are rounded to 5 decimals. (Taking the centroid before projecting,
as the deck build did, moves a centre by up to 0.2 m: k = 8 is the same hexagon for hexagon, k = 6 and k = 10 each
change by 1 to 3 hexagons. The talk's sensitivity counts came from projecting first, as here.) Read that file (or the same file rebuilt
by publish/webmap/build_data.py, which has the same content apart from spacing). Reading the Project
database layer hexagons_10km directly gives different counts at k = 8 (about 457 hot and 150 cold), because its
coordinates carry different rounding noise. The result is a property of the file, not a better or worse answer.

Tie-free check (added Nov 27, 2026): the same test with distance-band neighborhoods, which have no ties to break:
ring 1 (the 6 touching hexagons) gives 319 hot and 77 cold; rings 1-2 (up to 18) gives 686 hot and 292 cold. Both are
the same on the web-map file and on the Project database layer. The talk's conclusion holds under both: 85% and 87% of
the hot hexagons are in the Southern Texas Plains, South Central Plains and Edwards Plateau (86% at k = 8). summary.csv
lists them as table "tie-free"; --check still compares only the talk's k-nearest counts.

Inputs (read only): hexagons_10km.geojson (fields fid, pct_less) and ecoregions.geojson (field ecoregion) from the
repository's release-data/ folder by default (the same files as the published web-map folder), so this runs on a fresh
clone with no project data. To rebuild them from the Project database first: python publish/webmap/build_data.py
--skip-tiles --out FOLDER, then pass --webmap FOLDER.

Outputs, in --out (default <results>/hexagon_hot_spots_2026-11-15):
  hexagons.csv            one row per hexagon: fid, ecoregion, pct_less, z, p, gi_class (hot, cold or none)
  summary.csv             counts: table overall (k = neighbours used, number of hexagons, with the BH p threshold and the typical gap of each
                          group), ecoregion (hot and cold per ecoregion), neighbors (6, 8, 10)
  hexagon_hot_spots_map.png   the map: brown = hot, teal = cold, gray = no cluster, ecoregion outlines cut in white (a Python
                          redraw of the slide, which was drawn in HTML)

Usage (from the repository root, in the geog392-geoai environment; a few seconds, under 1 GB):
    python analysis/hexagon_hot_spots.py [--webmap FOLDER] [--out FOLDER] [--neighbors 8] [--check]
  --check stops with an error unless the counts equal the talk's (444 hot and 141 cold, Southern Texas Plains 166,
  South Central Plains 117, Edwards Plateau 101, k = 6: 366 and 103, k = 10: 539 and 189).

Rebuilt Nov 27, 2026 from the deck build script (make_frames.py, Nov 15 hot-spot block) and the Nov 15 number check;
the original ran inline in the deck build and was never saved as its own script.
"""

import argparse
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib
import numpy as np
import pandas as pd
import shapely
from scipy import stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gi_star import bh_cut, gi_bins, gi_pairs  # noqa: E402

WEBMAP = config.CODE / "release-data"  # byte-identical to <project>/outputs/publish/webmap's GeoJSON files
OUT = config.R / "hexagon_hot_spots_2026-11-15"
CRS_M = 6579  # metres (Texas, NAD83(2011) / Texas Centric Mapping System Albers)
ALPHA = 0.05
SENSITIVITY = (6, 8, 10)
OUTSIDE = "(outside the ecoregion outlines)"
COLORS = {"hot": "#8C510A", "cold": "#2A8279", "none": "#DADDE2"}  # the slide's brown, teal and light gray
OUTLINE = "#FFFFFF"  # the slide cuts the ecoregion outlines in white through the hexagons

# What the talk showed; --check compares against it.
TALK = {
    "k8": (444, 141),
    "k6": (366, 103),
    "k10": (539, 189),
    "hot_by_ecoregion": {"Southern Texas Plains": 166, "South Central Plains": 117, "Edwards Plateau": 101},
}


def centres(hexes: gpd.GeoDataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Hexagon centres: (lon, lat) from the polygons in EPSG:4326, and (x, y) in metres from the polygons in CRS_M."""
    pts = shapely.centroid(hexes.geometry.to_numpy())
    lonlat = np.column_stack([shapely.get_x(pts), shapely.get_y(pts)])
    c = hexes.to_crs(CRS_M).geometry.centroid
    return lonlat, np.column_stack([c.x, c.y])


def gi_star(xy: np.ndarray, x: np.ndarray, k: int) -> pd.DataFrame:
    """z, two-sided p and the class (hot, cold, none) of every hexagon, plus the BH threshold in .attrs."""
    z, _ = gi_bins(xy, x, k=k)
    p = 2 * stats.norm.sf(np.abs(z))
    cut = bh_cut(p, ALPHA)
    sig = p <= cut
    cls = np.where(sig & (z > 0), "hot", np.where(sig & (z < 0), "cold", "none"))
    out = pd.DataFrame({"z": z, "p": p, "gi_class": cls})
    out.attrs["bh_p_threshold"] = float(cut)
    return out


SPACING_M = 10_000  # hexagon centre to the next centre (10 km across the flats)
RINGS = {"ring 1": 1, "rings 1-2": 2}  # tie-free neighborhoods: every centre within 1 or 2 steps of the grid


def gi_star_rings(xy: np.ndarray, x: np.ndarray, rings: int) -> pd.DataFrame:
    """Gi* with every hexagon within `rings` grid steps as a neighbor (ring 1: the 6 touching hexagons; rings 1-2: up
    to 18). A distance band has no ties to break, so coordinate rounding cannot change the result, unlike k nearest
    (8 nearest = 6 touching + 2 of the 6 equally far second-ring centres). Edge hexagons simply have fewer
    neighbors. Same z formula and BH rule as gi_star."""
    from scipy.spatial import cKDTree

    radius = {1: 1.05, 2: 2.05}[rings] * SPACING_M  # ring 2 centres sit at sqrt(3) and 2 steps
    pairs = cKDTree(xy).query_pairs(radius, output_type="ndarray")
    i, j = np.r_[pairs[:, 0], pairs[:, 1]], np.r_[pairs[:, 1], pairs[:, 0]]
    z, _, _ = gi_pairs(x, i, j)
    p = 2 * stats.norm.sf(np.abs(z))
    cut = bh_cut(p, ALPHA)
    sig = p <= cut
    out = pd.DataFrame(
        {"z": z, "p": p, "gi_class": np.where(sig & (z > 0), "hot", np.where(sig & (z < 0), "cold", "none"))}
    )
    out.attrs["bh_p_threshold"] = float(cut)
    return out


def ecoregion_of(lonlat: np.ndarray, ecos: gpd.GeoDataFrame) -> pd.Series:
    """The ecoregion whose polygon contains each hexagon centre, or OUTSIDE."""
    pts = gpd.GeoDataFrame(geometry=gpd.points_from_xy(lonlat[:, 0], lonlat[:, 1]), crs=4326)
    hit = gpd.sjoin(pts, ecos[["ecoregion", "geometry"]], predicate="within", how="left")
    hit = hit[~hit.index.duplicated(keep="first")]
    return hit["ecoregion"].fillna(OUTSIDE).reset_index(drop=True)


def summary_table(
    hexes: pd.DataFrame, runs: dict[int, pd.DataFrame], k: int, ring_runs: dict[str, pd.DataFrame] | None = None
) -> pd.DataFrame:
    rows = []
    main = runs[k]
    med = {g: float(hexes.loc[main["gi_class"] == g, "pct_less"].median()) for g in ("hot", "cold", "none")}
    rows.append(
        {
            "table": "overall",
            "key": f"k={k}",
            "hexagons": len(hexes),
            "hot": int((main["gi_class"] == "hot").sum()),
            "cold": int((main["gi_class"] == "cold").sum()),
            "not_significant": int((main["gi_class"] == "none").sum()),
            "bh_p_threshold": main.attrs["bh_p_threshold"],
            "median_pct_less_hot": med["hot"],
            "median_pct_less_cold": med["cold"],
            "median_pct_less_none": med["none"],
        }
    )
    tab = pd.crosstab(hexes["ecoregion"], main["gi_class"]).reindex(columns=["hot", "cold", "none"], fill_value=0)
    for name, r in tab.sort_values(["hot", "cold"], ascending=False).iterrows():
        rows.append(
            {
                "table": "ecoregion",
                "key": name,
                "hot": int(r["hot"]),
                "cold": int(r["cold"]),
                "not_significant": int(r["none"]),
            }
        )
    for kk in SENSITIVITY:
        r = runs[kk]
        rows.append(
            {
                "table": "neighbors",
                "key": f"k={kk}",
                "hot": int((r["gi_class"] == "hot").sum()),
                "cold": int((r["gi_class"] == "cold").sum()),
                "not_significant": int((r["gi_class"] == "none").sum()),
                "bh_p_threshold": r.attrs["bh_p_threshold"],
            }
        )
    for name, r in (ring_runs or {}).items():
        hot = r["gi_class"] == "hot"
        top3 = hexes.loc[hot, "ecoregion"].isin(list(TALK["hot_by_ecoregion"])).sum()
        rows.append(
            {
                "table": "tie-free",
                "key": name,
                "hot": int(hot.sum()),
                "cold": int((r["gi_class"] == "cold").sum()),
                "not_significant": int((r["gi_class"] == "none").sum()),
                "bh_p_threshold": r.attrs["bh_p_threshold"],
                "hot_in_top3_ecoregions": int(top3),
                "same_class_as_main": int((r["gi_class"].to_numpy() == runs[k]["gi_class"].to_numpy()).sum()),
            }
        )
    return pd.DataFrame(rows)


def draw_map(hexes: gpd.GeoDataFrame, ecos: gpd.GeoDataFrame, cls: pd.Series, summary: pd.Series, path: Path) -> None:
    """Hexagons in longitude and latitude (x stretched by cos of the mid latitude, as the slide's map is)."""
    fig, ax = plt.subplots(figsize=(10.6, 7.9), dpi=200)
    verts = [np.asarray(g.exterior.coords) for g in hexes.geometry]
    ax.add_collection(
        PolyCollection(verts, facecolors=[COLORS[c] for c in cls], edgecolors="none", linewidths=0, antialiaseds=False)
    )
    for g in ecos.geometry:
        for part in getattr(g, "geoms", [g]):
            xy = np.asarray(part.simplify(0.02).exterior.coords)
            ax.plot(xy[:, 0], xy[:, 1], color=OUTLINE, linewidth=0.8, solid_joinstyle="round")
    w, s, e, n = hexes.total_bounds
    ax.set_xlim(w - 0.1, e + 0.1)
    ax.set_ylim(s - 0.1, n + 0.1)
    ax.set_aspect(1 / np.cos(np.radians((s + n) / 2)))
    ax.axis("off")
    labels = [
        (
            "hot",
            f"bigger gap than the average hexagon\ntypically {summary['median_pct_less_hot']:.1f}% less green"
            f" - {summary['hot']} hexagons",
        ),
        (
            "cold",
            f"smaller gap than the average hexagon\ntypically {-summary['median_pct_less_cold']:.1f}% greener"
            f" - {summary['cold']} hexagons",
        ),
        (
            "none",
            f"no cluster\ntypically {summary['median_pct_less_none']:.1f}% less green"
            f" - {summary['not_significant']:,} hexagons",
        ),
    ]
    ax.legend(
        handles=[Patch(facecolor=COLORS[k], label=t) for k, t in labels],
        loc="lower left",
        frameon=False,
        fontsize=9,
        labelspacing=1.0,
    )
    ax.set_title("Hot-spot test (Getis-Ord Gi*), 10 km hexagons", fontsize=11, loc="left")
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def check(summary: pd.DataFrame) -> list[str]:
    """Differences between the counts here and the talk's; an empty list means all match."""
    bad = []
    nb = summary[summary["table"] == "neighbors"].set_index("key")
    for key, want in (("k=8", TALK["k8"]), ("k=6", TALK["k6"]), ("k=10", TALK["k10"])):
        got = (int(nb.loc[key, "hot"]), int(nb.loc[key, "cold"]))
        if got != want:
            bad.append(f"{key}: hot and cold {got}, talk {want}")
    eco = summary[summary["table"] == "ecoregion"].set_index("key")["hot"]
    for name, want in TALK["hot_by_ecoregion"].items():
        if int(eco.get(name, -1)) != want:
            bad.append(f"hot in {name}: {eco.get(name)}, talk {want}")
    return bad


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--webmap", type=Path, default=WEBMAP, help="folder with hexagons_10km.geojson and ecoregions.geojson"
    )
    ap.add_argument("--out", type=Path, default=OUT, help="output folder")
    ap.add_argument("--neighbors", type=int, default=8, help="k nearest hexagon centres in each neighborhood")
    ap.add_argument("--check", action="store_true", help="fail unless the counts equal the talk's")
    ap.add_argument("--no-figure", action="store_true", help="skip the map")
    args = ap.parse_args()

    hexes = gpd.read_file(args.webmap / "hexagons_10km.geojson")
    ecos = gpd.read_file(args.webmap / "ecoregions.geojson")
    if hexes["pct_less"].isna().any():
        sys.exit("pct_less is missing for some hexagons")
    lonlat, xy = centres(hexes)
    x = hexes["pct_less"].to_numpy(float)
    ks = sorted(set(SENSITIVITY) | {args.neighbors})
    runs = {k: gi_star(xy, x, k) for k in ks}
    main_run = runs[args.neighbors]

    table = pd.DataFrame(
        {
            "fid": hexes["fid"].to_numpy(),
            "ecoregion": ecoregion_of(lonlat, ecos).to_numpy(),
            "pct_less": x,
            "z": main_run["z"].to_numpy(),
            "p": main_run["p"].to_numpy(),
            "gi_class": main_run["gi_class"].to_numpy(),
        }
    )
    ring_runs = {name: gi_star_rings(xy, x, r) for name, r in RINGS.items()}
    summary = summary_table(table, runs, args.neighbors, ring_runs)

    args.out.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out / "hexagons.csv", index=False, float_format="%.6g")
    summary.to_csv(args.out / "summary.csv", index=False, float_format="%.6g")
    if not args.no_figure:
        draw_map(hexes, ecos, main_run["gi_class"], summary.iloc[0], args.out / "hexagon_hot_spots_map.png")

    top = summary.iloc[0]
    print(
        f"k={args.neighbors}: {top['hot']} hot, {top['cold']} cold, {top['not_significant']:,} not significant "
        f"of {len(table):,}; BH p threshold {top['bh_p_threshold']:.5f}"
    )
    print(summary[summary["table"] != "overall"].to_string(index=False))
    print(f"Wrote {args.out}")
    if args.check:
        bad = check(summary)
        if bad:
            sys.exit("Differs from the talk:\n  " + "\n  ".join(bad))
        print("Matches the talk's counts.")


if __name__ == "__main__":
    main()
