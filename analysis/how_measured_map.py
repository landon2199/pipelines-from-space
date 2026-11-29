"""Where each piece of pipe was measured in full, sampled, or not measured: one map (Oct 12).

Every mapped piece falls in one of four groups, from the zones (zones/build_zones.py):
  - measured in full, every spring: 1 km segments with a clean comparison ring (every_pipeline_record.py);
  - sampled, crowded: 1 km segments whose 500-1,000 m ring has no ground left 500 m from every pipeline, so there is no
    clean land to compare with (coverage_estimate: dense-area sample, ring as drawn);
  - sampled, short: pieces of 100 m to 1 km (line ends and short lines; coverage_estimate: pieces sample);
  - not measured: pieces under 100 m.
Panel A is Texas; B zooms on the 25 km square with the most crowded pipe; C and D draw one segment's comparison ring
with the ground within 500 m of a pipeline taken out: an open-country segment (clean) and one from panel B (crowded).
Writes outputs/results/every_pipeline_record/map_how_measured.png.
Usage: python how_measured_map.py
"""

import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import shapely

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.config import ECOREGIONS, R, S  # noqa: E402

OUT = R / "every_pipeline_record" / "map_how_measured.png"
GROUPS = [
    ("full", "Measured in full, every spring 2008-2026", "#500000"),
    ("crowded", "Sampled: crowded, no clean land nearby to compare with", "#e08214"),
    ("short", "Sampled: short pieces, 100 m to 1 km", "#4a90c8"),
    ("tiny", "Not measured: pieces under 100 m", "#c4c4c4"),
]
WINDOW = 25_000


def load() -> gpd.GeoDataFrame:
    parts = [
        pyogrio.read_dataframe(f, layer="segments", columns=["segment_id", "piece_m", "has_zones", "has_comparison"])
        for f in sorted(S.glob("[0-9][0-9]_*.gpkg"))
    ]
    g = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), crs=parts[0].crs)
    z, c = g["has_zones"].astype(bool), g["has_comparison"].astype(bool)
    g["group"] = np.select([c, z & ~c, ~z & (g["piece_m"] >= 100)], ["full", "crowded", "short"], "tiny")
    return g


def draw(ax, g, lw, order=("tiny", "short", "full", "crowded")):
    from matplotlib.collections import LineCollection

    color = {k: c for k, _, c in GROUPS}
    for k in order:
        part = g[g["group"] == k]
        lines = [
            np.asarray(p)[:, :2]
            for geom in part.geometry
            for p in (geom.geoms if geom.geom_type == "MultiLineString" else [geom])
            for p in [p.coords]
        ]
        ax.add_collection(LineCollection(lines, colors=color[k], linewidths=lw, capstyle="round"))


def ring_panel(ax, seg, g, title):
    """One segment's 500-1,000 m ring as build_zones draws it (flat ends: a strip on each side of the piece), with the
    ground within 500 m of any mapped pipe taken out (build_zones step 5)."""
    geom = seg.geometry
    ring = geom.buffer(1000, cap_style="flat").difference(geom.buffer(500, cap_style="flat"))
    near = g.iloc[g.sindex.query(geom.buffer(1600))]
    removed = ring.intersection(shapely.union_all(near.geometry.buffer(500).to_numpy()))
    kept = ring.difference(removed)
    solid = lambda x: shapely.union_all(
        [
            p
            for p in shapely.get_parts(x.buffer(-2).buffer(2))  # noqa: E731
            if p.geom_type == "Polygon" and p.area >= 1000
        ]
    )
    ring, removed, kept = solid(ring), solid(removed), solid(kept)  # no slivers (build_zones drops them too)
    if not removed.is_empty:
        gpd.GeoSeries([removed], crs=g.crs).plot(ax=ax, color="#e6e6e6", edgecolor="#9a9a9a", lw=0.5)
    if not kept.is_empty:
        gpd.GeoSeries([kept], crs=g.crs).plot(ax=ax, color="#9ccc8a", edgecolor="#5f8f50", lw=0.5)
    others = near[near["segment_id"] != seg["segment_id"]]
    if len(others):
        others.plot(ax=ax, color="#333", lw=0.7)
    gpd.GeoSeries([geom], crs=g.crs).plot(ax=ax, color={k: c for k, _, c in GROUPS}[seg["group"]], lw=2.6)
    x0, y0, x1, y1 = geom.buffer(1150).bounds
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal")
    ax.set_axis_off()
    share = kept.area / ring.area
    ax.set_title(f"{title}\n{share:.0%} of its comparison land kept", fontsize=8.5, loc="left")


def main():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch, Rectangle

    g = load()
    km = g.groupby("group")["piece_m"].sum() / 1000
    total = km.sum()
    tx = gpd.read_file(ECOREGIONS).to_crs(g.crs)

    # the 25 km square with the most crowded pipe
    mid = g[g["group"] == "crowded"].geometry.interpolate(0.5, normalized=True)
    cells = pd.Series(
        1.0, index=pd.MultiIndex.from_arrays([(mid.x // WINDOW).astype(int), (mid.y // WINDOW).astype(int)])
    )
    cx, cy = cells.groupby(level=[0, 1]).sum().idxmax()
    box = (cx * WINDOW, cy * WINDOW, (cx + 1) * WINDOW, (cy + 1) * WINDOW)
    inbox = g.iloc[g.sindex.query(shapely.box(*box))]

    fig = plt.figure(figsize=(13, 8.6), dpi=200)
    gs = fig.add_gridspec(
        3, 3, width_ratios=[1.55, 0.72, 0.72], height_ratios=[1.25, 0.95, 0.3], wspace=0.08, hspace=0.34
    )
    ax = fig.add_subplot(gs[:2, 0])
    tx.plot(ax=ax, color="#f6f3ef", edgecolor="#cfc9c2", lw=0.4)
    draw(ax, g, 0.22)
    ax.add_patch(Rectangle(box[:2], WINDOW, WINDOW, fill=False, edgecolor="black", lw=1.1))
    ax.text(
        box[2] + 9000,
        box[3] + 9000,
        "B",
        fontsize=10,
        weight="bold",
        va="bottom",
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.2},
    )
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.set_title("A. Every mapped pipeline on land in Texas, by how it was measured", fontsize=11, loc="left")

    bx = fig.add_subplot(gs[0, 1:])
    draw(bx, inbox, 0.9)
    bx.set_xlim(box[0], box[2])
    bx.set_ylim(box[1], box[3])
    bx.set_aspect("equal")
    bx.set_xticks([])
    bx.set_yticks([])
    for s in bx.spines.values():
        s.set_color("#333")
    bx.set_title(
        "B. The most crowded 25 x 25 km square: pipes so close together that no land nearby\n"
        "is 500 m from every pipe, so there is nothing clean to compare with",
        fontsize=8.5,
        loc="left",
    )

    full = g[(g["group"] == "full")]
    rings = pd.concat(
        [
            pyogrio.read_dataframe(
                f,
                layer="rings",
                read_geometry=False,
                columns=["segment_id", "comparison", "kept_share"],
                where="comparison = 1 AND kept_share > 0.999",
                max_features=50,
            )
            for f in sorted(S.glob("3[1]_*.gpkg"))
        ]
    )
    clean = full[full["segment_id"].isin(rings["segment_id"])].iloc[len(rings) // 2]
    crowded = inbox[inbox["group"] == "crowded"]
    ends = crowded.geometry.apply(
        lambda l: shapely.Point(l.coords[0]).distance(shapely.Point(l.coords[-1])) if l.geom_type == "LineString" else 0
    )
    crowded = crowded[ends > 0.98 * crowded.length]  # a straight piece, so its strips read clearly
    crowded = crowded.iloc[np.argmin(crowded.geometry.distance(shapely.box(*box).centroid))]
    ring_panel(fig.add_subplot(gs[1, 1]), clean, g, "C. Open country (measured in full)")
    ring_panel(fig.add_subplot(gs[1, 2]), crowded, g, "D. Crowded (sampled only)")
    stored = rings.set_index("segment_id")["kept_share"].get(clean["segment_id"])
    print(f"C: {clean['segment_id']}, kept share in the zones: {stored:.3f}; D: {crowded['segment_id']}")

    lg = fig.add_subplot(gs[2, :])
    lg.set_axis_off()
    left = 0.0
    for k, label, c in GROUPS:
        w = km.get(k, 0) / total
        lg.barh(0.62, w, left=left, height=0.32, color=c)
        if w > 0.06:
            lg.text(left + w / 2, 0.62, f"{w:.0%}", ha="center", va="center", color="white", fontsize=9, weight="bold")
        left += w
    lg.set_xlim(0, 1)
    lg.set_ylim(-0.6, 1)
    handles = [Patch(color=c, label=f"{label}: {km.get(k, 0):,.0f} km") for k, label, c in GROUPS]
    handles += [
        Patch(color="#9ccc8a", label="C, D: comparison land kept (500 m from every pipe)"),
        Patch(color="#e6e6e6", label="C, D: within 500 m of a pipe, taken out"),
    ]
    lg.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, -0.75), ncol=3, fontsize=8, frameon=False)
    lg.text(0, 1.0, f"Share of the {total:,.0f} km of mapped pipe on land", fontsize=8.5, va="bottom")
    fig.savefig(OUT, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(OUT)
    print((km / total).round(3).to_string(), "\n", km.round(0).to_string())


if __name__ == "__main__":
    main()
