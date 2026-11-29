"""The three figures on the repository's front page, drawn from the public result files in release-data/.

Needs no project data, no Earth Engine and no ArcGIS: anyone with a fresh clone and `pip install -r requirements.txt`
can run it, so it doubles as a quick check that the install works.

  hero_map.png      % less green within 50 m of the pipe than matched land nearby, in 10 km hexagons (6,039 with 5
                    or more measured segments), springs 2018-2026. Red = less green beside the pipe, blue = greener.
  every_spring.png  the statewide gap in every spring 2008-2026 (Landsat 2008-2017 put on the Sentinel-2 scale), as a
                    share of the nearby land's greenness.
  ecoregions.png    the headline per EPA Level III ecoregion with its 95% interval, and the statewide headline.

Usage: python publish/charts/readme_figures.py [--data release-data] [--out docs/images]
"""

import argparse
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize  # noqa: E402

CODE = Path(__file__).resolve().parents[2]
DATA = CODE / "release-data"
OUT = CODE / "docs" / "images"

# The nearby land's mean NDVI over springs 2018-2026, per km of corridor ground: the fixed baseline that turns each
# spring's NDVI gap into a percent (outputs/results/every_pipeline_record/SUMMARY.md; 0.365).
BASELINE_NDVI = 0.365
CLIP = 8.0  # the color scale stops at 8% either way, as on the web map

SURFACE = "#fcfcfb"
INK, INK_2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
LESS, MORE, MID = "#b2182b", "#2166ac", "#f0efec"  # the web map's diverging poles; neutral gray midpoint
LANDSAT, SENTINEL = "#e3a39b", "#b2182b"  # one hue, two steps: the sensor is named in the legend too

plt.rcParams.update(
    {
        "font.size": 11,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK_2,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
    }
)


def tidy(ax, grid="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis=grid, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def hero_map(data: Path, out: Path):
    hexes = gpd.read_file(data / "hexagons_10km.geojson").to_crs(6579)
    texas = gpd.read_file(data / "ecoregions.geojson").to_crs(6579)
    outline = texas.dissolve()
    cmap = LinearSegmentedColormap.from_list("less_more", [MORE, "#92c5de", MID, "#f4a582", LESS])
    norm = Normalize(-CLIP, CLIP)
    fig, ax = plt.subplots(figsize=(8, 7.4))
    outline.plot(ax=ax, color="#ebeae6", edgecolor="none")
    texas.boundary.plot(ax=ax, color="white", lw=0.6)
    hexes.plot(ax=ax, column=hexes["pct_less"].clip(-CLIP, CLIP), cmap=cmap, norm=norm, edgecolor=SURFACE, lw=0.15)
    outline.boundary.plot(ax=ax, color=MUTED, lw=0.6)
    ax.set_axis_off()
    ax.set_aspect("equal")
    cax = fig.add_axes([0.08, 0.13, 0.34, 0.022])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal")
    cb.outline.set_visible(False)
    cb.set_ticks([-CLIP, 0, CLIP])
    cb.set_ticklabels([f"{CLIP:.0f}% greener", "same", f"{CLIP:.0f}% less green"])
    cb.ax.tick_params(labelsize=9, length=0, colors=INK_2)
    fig.text(
        0.08,
        0.17,
        "Land within 50 m of the pipe vs. matched land nearby\n10 km hexagons, springs 2018-2026",
        fontsize=9.5,
        color=INK_2,
        va="bottom",
    )
    fig.savefig(out / "hero_map.png", dpi=200, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    return len(hexes)


def every_spring(data: Path, out: Path):
    s = pd.read_csv(data / "by_spring_table.csv")
    s["pct_less"] = -100 * s["gap_ndvi_per_km_corridor_ground"] / BASELINE_NDVI
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for sensor, color in (("Landsat", LANDSAT), ("Sentinel-2", SENTINEL)):
        g = s[s["sensor"] == sensor]
        ax.bar(g["year"], g["pct_less"], width=0.72, color=color, label=sensor, zorder=2)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xticks(range(2008, 2027, 2))
    ax.set_ylabel("% less green beside the pipe")
    ax.set_ylim(0, max(3.0, s["pct_less"].max() * 1.15))
    below = int((s["pct_less"] > 0).sum())
    ax.text(
        2007.6, ax.get_ylim()[1] * 0.97, f"Less green in {below} of {len(s)} springs", color=INK, fontsize=11, va="top"
    )
    ax.legend(frameon=False, loc="upper right", fontsize=9.5)
    tidy(ax)
    fig.savefig(out / "every_spring.png", dpi=200, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    return below


def ecoregions(data: Path, out: Path):
    e = pd.read_csv(data / "ecoregions_table.csv").dropna(subset=["pct_less"]).sort_values("pct_less")
    h = pd.read_csv(data / "headline_table.csv").iloc[0]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    y = range(len(e))
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.axvline(h["pct_less"], color=INK_2, lw=1, ls=(0, (4, 3)))
    ax.text(h["pct_less"], len(e) - 0.35, f" Texas {h['pct_less']:.2f}%", color=INK_2, fontsize=9.5, va="bottom")
    ax.hlines(y, e["pct_lo95"], e["pct_hi95"], color=LESS, lw=2, zorder=2)
    ax.scatter(e["pct_less"], y, s=46, color=LESS, edgecolor=SURFACE, lw=1.5, zorder=3)
    ax.set_yticks(list(y))
    ax.set_yticklabels(e["ecoregion"])
    ax.set_xlabel("% less green within 50 m of the pipe (95% interval)")
    ax.set_ylim(-0.6, len(e) - 0.1)
    tidy(ax, grid="x")
    fig.savefig(out / "ecoregions.png", dpi=200, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    return len(e)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, default=DATA, help="folder with the release data files")
    ap.add_argument("--out", type=Path, default=OUT, help="folder to write the PNGs")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    n_hex = hero_map(a.data, a.out)
    n_below = every_spring(a.data, a.out)
    n_eco = ecoregions(a.data, a.out)
    print(f"{n_hex:,} hexagons; less green in {n_below} springs; {n_eco} ecoregions -> {a.out}", file=sys.stderr)
