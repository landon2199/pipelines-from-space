"""The plain map of every measured pipeline segment, spring 2026: the picture behind the GIS Day title slide.

Every 1 km segment measured in spring 2026 (Sentinel-2) drawn in one color over the Texas outline, with no gap shown.
One segment's own gap is mostly noise at this scale, so this map shows where the measured pipe is, not a result.
publish/charts/gisday.py crops it and gives it the slide's page color (title_map.png).

Inputs: outputs/results/wall_to_wall_2026/segments.parquet (wall_map.py) and the EPA Level III ecoregions (for the
outline).
Output: --out FILE (default outputs/maps/Talk and web map pack/figures/map_network_2026.png, 600 dpi).
Usage: python publish/charts/network_map.py [--out FILE] [--dpi 600]

Split out of the team's document script (docs/handout.py texas_map(neutral=True), map pack of Oct 22, 2026; not in
this repository) on Nov 27, 2026, with the same drawing code and settings.
"""

import argparse
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.config import ECOREGIONS, P, R  # noqa: E402

OUT = P / "outputs" / "maps" / "Talk and web map pack" / "figures" / "map_network_2026.png"
INK = "#1b1b1b"
FIGSIZE = (6.0, 5.6)

plt.rcParams.update({"font.family": "Arial", "font.size": 9})


def network_map(out: Path, spring: int = 2026, dpi: int = 600) -> int:
    seg = gpd.read_parquet(R / f"wall_to_wall_{spring}" / "segments.parquet", columns=["NDVI_gap", "geometry"])
    seg = seg.to_crs(6579).dropna(subset=["NDVI_gap"])
    tx = gpd.read_file(ECOREGIONS).to_crs(6579).union_all()
    fig, ax = plt.subplots(figsize=FIGSIZE)
    gpd.GeoSeries([tx]).plot(ax=ax, color="#f4f1ed", edgecolor="#b9b3ac", lw=0.4)
    lines = LineCollection(
        [np.asarray(g.coords)[:, :2] for g in seg.geometry],
        colors="#6b2a2a",
        linewidths=0.22 * FIGSIZE[0] / 4.2,
        alpha=0.55,
    )
    ax.add_collection(lines)
    ax.set_axis_off()
    ax.set_aspect("equal")
    ax.text(
        0.0,
        0.02,
        f"Pipelines measured,\nspring {spring}",
        transform=ax.transAxes,
        fontsize=8.5,
        fontweight="bold",
        color=INK,
        va="bottom",
        linespacing=1.3,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, format="png", dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return len(seg)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=OUT, help=f"PNG to write (default {OUT})")
    ap.add_argument("--dpi", type=int, default=600)
    a = ap.parse_args()
    print(f"{network_map(a.out, dpi=a.dpi):,} segments -> {a.out}")
