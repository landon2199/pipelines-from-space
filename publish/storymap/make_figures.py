"""Static figures for the 2026 StoryMaps Competition entry "Pipelines from Space" (Nov 18, 2026).

Every number is read from a results file at run time (paths below); nothing is typed in except the method distances
(50 m, 500-1,000 m, 1 km) and the H5 numbers, which are parsed from RESULTS_H5.md.
Run: <geog392-geoai env>/python "<this file>"
"""

import re
import sys
from pathlib import Path

import geopandas as gpd
import mapclassify
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle

matplotlib.use("Agg")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import config  # noqa: E402

P = config.P
DB = P / "Project database" / "Group10_pipeline_project.gpkg"
WEB = P / "outputs" / "publish" / "webmap"
RES = P / "outputs" / "results"
EHSA = RES / "emerging_hot_spots_2026-11-18"
OUT = P / "outputs" / "publish" / "storymap_2026" / "figures"

# Story theme (2025 winners design spec, Nov 18): page #FAF9F6, text #1C1917, muted #4A4542, band #F0EEEA,
# context gray #8a8580, hexagon outline #c9ced3; RdBu ramp for data only.
INK, MUTED, GRID, LAND = "#1C1917", "#4A4542", "#e4e1db", "#EFEDE8"
PAGE, BAND, CONTEXT, OUTLINE = "#FAF9F6", "#F0EEEA", "#8a8580", "#c9ced3"
RAMP = [(-8, "#2166ac"), (-4, "#67a9cf"), (0, "#f7f7f7"), (4, "#ef8a62"), (8, "#b2182b")]
REDS = ["#fde0d2", "#f8b89c", "#ef8a62", "#d6604d", "#b2182b"]
plt.rcParams.update(
    {
        "font.family": "Segoe UI",
        "font.size": 11,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.edgecolor": GRID,
        "savefig.dpi": 200,
        "figure.facecolor": PAGE,
        "axes.facecolor": PAGE,
        "savefig.facecolor": PAGE,
    }
)
CHECKS = []
COVER_DPI = 290


def ramp_cmap():
    lo, hi = RAMP[0][0], RAMP[-1][0]
    return LinearSegmentedColormap.from_list("gap", [((v - lo) / (hi - lo), c) for v, c in RAMP])


def texas(con_layer="counties"):
    c = gpd.read_file(DB, layer=con_layer, engine="pyogrio")
    return gpd.GeoSeries([c.union_all()], crs=c.crs)


def clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


# Phone sizing (Nov 20 review): chart figures are 8 x 6 in at 200 dpi (4:3, about 1600 x 1200 px). Sizes in points on
# that canvas: titles 22-24, axis/tick/legend/value labels 16, smallest text (subtitles, footnotes) 15.
TITLE, LAB, SMALL, PADX = 23, 16, 15, 0.03


def _fp(size, weight="normal"):
    return FontProperties(family="Segoe UI", size=size, weight=weight)


def tw(fig, s, size, weight="normal"):
    """Rendered width of one line of text, in inches."""
    return fig.canvas.get_renderer().get_text_width_height_descent(s, _fp(size, weight), False)[0] / fig.dpi


def wrap_to(fig, text, size, width_in, weight="normal"):
    """Greedy word wrap to a measured width (inches); explicit newlines are kept. Same words, new line breaks."""
    out = []
    for para in text.split("\n"):
        line = ""
        for word in para.split(" "):  # plain spaces only, so a non-breaking space keeps words together
            t = (line + " " + word).strip()
            if line and tw(fig, t, size, weight) > width_in * 0.97:
                out.append(line)
                line = word
            else:
                line = t
        out.append(line)
    return "\n".join(out)


def _top_y(fig, t):
    return t.get_window_extent(fig.canvas.get_renderer()).y0 / fig.bbox.height


def head(fig, title, sub=None, size=TITLE, sub_size=SMALL):
    """Wrapped bold title and muted subtitle at the top of the figure; returns the figure y just below them."""
    w = fig.get_figwidth() * (1 - 2 * PADX)
    t = fig.text(
        PADX, 0.985, wrap_to(fig, title, size, w, "bold"), fontsize=size, fontweight="bold", va="top", linespacing=1.15
    )
    y = _top_y(fig, t) - 0.012
    if sub:
        s = fig.text(
            PADX, y, wrap_to(fig, sub, sub_size, w), fontsize=sub_size, color=MUTED, va="top", linespacing=1.25
        )
        y = _top_y(fig, s) - 0.012
    return y


def foot(fig, text, size=SMALL, color=MUTED, y=0.012, width_in=None, x=PADX):
    """Wrapped text whose bottom edge sits at figure y; returns the figure y of its top edge."""
    w = width_in or fig.get_figwidth() * (1 - 2 * PADX)
    t = fig.text(x, y, wrap_to(fig, text, size, w), fontsize=size, color=color, va="bottom", linespacing=1.25)
    return t.get_window_extent(fig.canvas.get_renderer()).y1 / fig.bbox.height + 0.01


# 1. Ring diagram, to scale, map view of one 1 km segment
def ring_diagram():
    fig = plt.figure(figsize=(8, 6))
    top = head(
        fig,
        "Each kilometre of pipe is compared with matched land nearby",
        "Drawn to scale. Greenness (NDVI) each spring, March 1 to May 1, 2008–2026.",
    )
    pos = [0.02, 0.015, 0.96, top - 0.025]
    ax = fig.add_axes(pos)
    L = 1000
    y0_, y1_ = -1330, 1120  # metres; x range follows from the axes shape (equal scale)
    xr = (y1_ - y0_) * pos[2] * 8 / (pos[3] * 6)
    bands = [(500, 1000, "#cfe0ee"), (50, 500, "#f3f4f5"), (0, 50, "#ef8a62")]
    for lo, hi, col in bands:
        for sgn in (1, -1):
            ya, yb = sorted((sgn * lo, sgn * hi))
            ax.add_patch(Rectangle((0, ya), L, yb - ya, facecolor=col, edgecolor="none"))
    ax.plot([-80, L + 80], [0, 0], color=INK, lw=2.2, solid_capstyle="round")
    ax.annotate("Pipeline (1 km segment)", (L + 100, -95), va="center", fontsize=LAB, color=INK)
    ax.annotate(
        "0–50 m strip on each side:\nwhat we measure",
        (L + 100, 190),
        va="center",
        fontsize=LAB,
        color="#b2182b",
        fontweight="bold",
    )
    ax.plot([L, L + 80], [30, 150], color="#b2182b", lw=1)
    ax.annotate(
        "Matched land, 500–1,000 m away\nsame land cover, no other\npipeline within 500 m",
        (L + 100, 790),
        va="center",
        fontsize=LAB,
        color="#2166ac",
        fontweight="bold",
    )
    ax.annotate("50–500 m: not used\nin the headline", (L + 100, -340), va="center", fontsize=SMALL, color=MUTED)
    ax.annotate("", xy=(0, -1080), xytext=(L, -1080), arrowprops=dict(arrowstyle="<->", color=MUTED, lw=1.2))
    ax.text(L / 2, -1130, "1 km", ha="center", va="top", color=MUTED, fontsize=LAB)
    ax.set_xlim(-100, -100 + xr)
    ax.set_ylim(y0_, y1_)
    ax.axis("off")
    fig.savefig(OUT / "fig1_ring_diagram.png")
    plt.close(fig)


# 2. The map that could lie: same hexagons, three classifications
def map_that_could_lie():
    hx = gpd.read_file(DB, layer="hexagons_10km", engine="pyogrio")
    tx = texas()
    v = hx["pct_less"].to_numpy(float)
    CHECKS.append(
        f"hexagons {len(hx)}, null pct_less {int(np.isnan(v).sum())}, greener (<0) {int((v < 0).sum())}, "
        f"zero {int((v == 0).sum())}, less green (>0) {int((v > 0).sum())}"
    )
    q = mapclassify.Quantiles(v, k=5)
    nb = mapclassify.FisherJenks(v, k=5)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.9))
    panels = [
        (
            q,
            "Quantiles: one fifth of hexagons in each class",
            "Every place looks like a problem;\nthe greener hexagons sit in the palest classes",
        ),
        (nb, "Natural breaks", "A few extreme hexagons grab the dark colors;\nmost of Texas looks the same"),
        (
            None,
            "Centered on zero (what we use)",
            "Red is less green beside the pipe, blue is greener:\nboth stories show",
        ),
    ]

    def draw(ax, cls, title, sub):
        tx.plot(ax=ax, color=LAND, edgecolor="none")
        if cls is None:
            hx.plot(ax=ax, column="pct_less", cmap=ramp_cmap(), vmin=-8, vmax=8, edgecolor=OUTLINE, linewidth=0.08)
            labels = ["8%+ greener", "4% greener", "no difference", "4% less green", "8%+ less green"]
            cols = [c for _, c in RAMP]
        else:
            hx.assign(k=cls.yb).plot(ax=ax, column="k", cmap=ListedColormap(REDS), vmin=-0.5, vmax=4.5, linewidth=0)
            edges = [v.min()] + list(cls.bins)
            labels = [f"{edges[i]:.1f} to {edges[i + 1]:.1f}%" for i in range(5)]
            cols = REDS
        tx.boundary.plot(ax=ax, color="#b9c0c7", linewidth=0.6)
        ax.set_title(title, loc="left", fontsize=13, fontweight="bold")
        ax.text(0, -0.02, sub, transform=ax.transAxes, fontsize=10, color=MUTED, va="top")
        hs = [Rectangle((0, 0), 1, 1, facecolor=c, edgecolor="#c9ced3", lw=0.5) for c in cols]
        ax.legend(
            hs, labels, loc="lower left", fontsize=11, frameon=False, bbox_to_anchor=(0, 0.02)
        )  # VR-19 (Nov 24): was 8.5, about 11 px on a laptop
        ax.axis("off")

    for ax, (cls, title, sub) in zip(axes, panels):
        draw(ax, cls, title, sub)
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    fig.subplots_adjust(top=0.88)
    fig.suptitle(
        f"The same {len(hx):,} hexagons, three ways to color them",
        x=0.01,
        y=0.995,
        ha="left",
        fontsize=16,
        fontweight="bold",
    )
    fig.savefig(OUT / "fig2_map_that_could_lie.png", bbox_inches="tight")
    plt.close(fig)
    for tag, (cls, title, sub) in zip("abc", panels):  # one image per sidecar slide
        f1, a1 = plt.subplots(figsize=(7.5, 7))
        draw(a1, cls, title, sub)
        f1.tight_layout()
        f1.savefig(OUT / f"fig2{tag}_map_that_could_lie.png", bbox_inches="tight")
        plt.close(f1)
    CHECKS.append(f"quantile bins {np.round(q.bins, 2).tolist()}; natural-break bins {np.round(nb.bins, 2).tolist()}")


# 3. Ecoregions with 95% intervals
def ecoregion_chart():
    e = pd.read_csv(WEB / "ecoregions_table.csv").dropna(subset=["pct_less"]).sort_values("pct_less")
    h = pd.read_csv(WEB / "headline_table.csv").iloc[0]
    fig = plt.figure(figsize=(8, 6))
    top = head(
        fig,
        "The gap is largest in the dry south and west",
        "EPA Level III ecoregions, per km of corridor ground, springs 2018–2026. "
        "Arizona/New Mexico Mountains: too little pipe to measure.",
    )
    xl = foot(
        fig, "% less green within 50 m of the pipe than matched land (dot) and 95% interval (bar)", size=LAB, color=INK
    )
    left = max(tw(fig, n, LAB) for n in e["ecoregion"]) + 0.3
    bot = xl + 0.058
    ax = fig.add_axes([left / 8, bot, (8 - left - 0.12) / 8, top - 0.012 - bot])
    y = np.arange(len(e))
    ax.hlines(y, e["pct_lo95"], e["pct_hi95"], color="#D96B52", lw=4)
    ax.plot(e["pct_less"], y, "o", color="#b2182b", ms=9, mec="white", mew=1.5)
    XMAX = 8
    lab_w = tw(fig, "0.00%", LAB) / ((8 - left - 0.12) / XMAX)  # label width in data units
    for yi, (val, hi) in enumerate(zip(e["pct_less"], e["pct_hi95"])):
        x = hi + 0.12
        if x - 0.05 < h["pct_less"] < x + lab_w + 0.1:  # label would sit on the dashed Texas line
            x = h["pct_less"] + 0.12
        ax.text(x, yi, f"{val:.1f}%", va="center", fontsize=LAB, color=INK)
    ax.axvline(h["pct_less"], color=MUTED, lw=1, ls="--")
    ax.text(h["pct_less"] + 0.08, -0.9, f"Texas {h['pct_less']:.1f}%", color=MUTED, fontsize=LAB, va="center")
    ax.set_yticks(y, e["ecoregion"])
    ax.tick_params(labelsize=LAB)
    ax.set_ylim(-1.45, len(e) - 0.5)
    ax.set_xlim(0, XMAX)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    clean(ax)
    fig.savefig(OUT / "fig3_ecoregions.png")
    plt.close(fig)
    CHECKS.append(
        "ecoregions plotted: "
        + "; ".join(f"{r.ecoregion} {r.pct_less} [{r.pct_lo95}, {r.pct_hi95}]" for r in e.itertuples())
    )


# 4. Nineteen springs
def springs_chart():
    text = (RES / "every_pipeline_record" / "SUMMARY.md").read_text(encoding="utf-8")
    line = next(l for l in text.splitlines() if l.startswith("Per km of corridor ground (D50, rule 1), each spring"))
    pct = {int(y): float(v) for y, v in re.findall(r"(20\d\d) (\d+\.\d+)%", line)}
    t = pd.read_csv(WEB / "by_spring_table.csv")
    t["pct"] = -t["gap_ndvi_per_km_corridor_ground"] / 0.365 * 100
    worst = float(np.max(np.abs(t["pct"].round(2) - t["year"].map(pct))))
    CHECKS.append(f"springs: {len(pct)} from SUMMARY.md; largest difference vs NDVI table / 0.365 = {worst:.3f} points")
    yrs = sorted(pct)
    vals = [pct[y] for y in yrs]
    fig = plt.figure(figsize=(8, 6))
    top = head(
        fig,
        f"Less green beside the pipe in all {len(yrs)} springs",
        "Whole network as it stood each spring, per km of corridor ground; each spring's gap as a % of the "
        "2018–2026 nearby greenness.",
    )
    ax = fig.add_axes([1.15 / 8, 0.5 / 6, (8 - 1.15 - 0.15) / 8, top - 0.012 - 0.5 / 6])
    ax.axvspan(2007.5, 2017.5, color=BAND, lw=0)
    top_y = 3.9
    ax.text(2007.8, top_y - 0.05, "Landsat (on the\nSentinel-2 scale)", color=MUTED, fontsize=SMALL, va="top")
    ax.text(2017.8, top_y - 0.05, "Sentinel-2", color=MUTED, fontsize=SMALL, va="top")
    ax.bar(yrs, vals, width=0.72, color="#b2182b", edgecolor=PAGE, lw=1.5)
    for y, v in zip(yrs, vals):
        ax.text(y, v + 0.05, f"{v + 1e-9:.1f}", ha="center", fontsize=SMALL, color=INK)
    ax.set_ylim(0, top_y)
    ax.set_xlim(2007.4, 2026.6)
    ax.set_xticks(yrs, [str(y) if y % 2 == 0 else "" for y in yrs])
    ax.set_ylabel("% less green\nbeside the pipe", fontsize=LAB)
    ax.tick_params(labelsize=LAB)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    clean(ax)
    fig.savefig(OUT / "fig4_springs.png")
    plt.close(fig)
    CHECKS.append(f"spring values min {min(vals)} max {max(vals)}, all > 0: {all(v > 0 for v in vals)}")


# 5. Machine learning AUC
def ml_chart():
    text = (RES / "h5" / "RESULTS_H5.md").read_text(encoding="utf-8")
    auc, lo, hi = map(float, re.search(r"AUC was (\d\.\d+), 95% interval \[(\d\.\d+), (\d\.\d+)\]", text).groups())
    mda = float(re.search(r"Primary smallest detectable AUC: \*\*(\d\.\d+)\*\*", text).group(1))
    n = int(re.search(r"ranked the (\d+) spill segments from 2023-2026", text).group(1))
    CHECKS.append(f"H5: AUC {auc} [{lo}, {hi}], detectable {mda}, n {n}")
    fig, ax = plt.subplots(figsize=(10, 3.4))
    ax.axvline(0.5, color=MUTED, lw=1.2, ls="--")
    ax.text(0.5, 0.62, "coin flip (0.5)", ha="center", color=MUTED, fontsize=10, bbox=dict(fc="white", ec="none"))
    ax.axvline(mda, color="#8f969c", lw=1, ls=":")
    ax.text(
        mda,
        0.62,
        f"smallest result this test\ncould reliably detect ({mda:.3f})",
        ha="center",
        color=MUTED,
        fontsize=9.5,
        bbox=dict(fc="white", ec="none"),
    )
    ax.hlines(0, lo, hi, color="#7a1f1f", lw=3, alpha=0.5)
    ax.plot([auc], [0], "o", color="#7a1f1f", ms=11, mec="white", mew=1.5)
    ax.text(auc, -0.28, f"AUC {auc:.2f}  (95% interval {lo:.2f} to {hi:.2f})", ha="center", fontsize=11, color=INK)
    ax.set_xlim(0.3, 1.0)
    ax.set_ylim(-0.5, 0.95)
    ax.set_yticks([])
    ax.set_xlabel("AUC: 0.5 = random ranking, 1.0 = perfect ranking")
    clean(ax)
    ax.spines["left"].set_visible(False)
    ax.set_title(
        "Ranking where the next spills would happen: barely better than a coin flip",
        loc="left",
        fontsize=14,
        fontweight="bold",
        pad=24,
    )
    ax.text(
        0,
        1.02,
        f"Model trained on spills before 2023, tested on the {n} spill segments of 2023–2026.",
        transform=ax.transAxes,
        fontsize=9.5,
        color=MUTED,
        va="bottom",
    )
    fig.tight_layout()
    fig.savefig(OUT / "fig6_ml_auc.png", bbox_inches="tight")
    plt.close(fig)


# 6. Emerging hot spots (stacked: map on top, share bars below)
def ehsa_figure():
    hx = gpd.read_file(EHSA / "ehsa.gpkg", layer="hexagons_ehsa", engine="pyogrio")
    seg = pd.read_csv(EHSA / "ehsa_segments.csv", usecols=["pattern"])
    eco = gpd.read_file(DB, layer="ecoregions", engine="pyogrio")
    tx = texas()
    groups = [
        ("No pattern", seg["pattern"].eq("No Pattern Detected")),
        (
            "Hot in some springs",
            seg["pattern"].isin(["Sporadic Hot Spot", "Oscillating Hot Spot", "Historical Hot Spot"]),
        ),
        (
            "Lasting hot spot",
            seg["pattern"].isin(
                ["Persistent Hot Spot", "Intensifying Hot Spot", "Consecutive Hot Spot", "Diminishing Hot Spot"]
            ),
        ),
        ("New hot spot in 2026", seg["pattern"].eq("New Hot Spot")),
        ("Any cold (greener) pattern", seg["pattern"].str.contains("Cold")),
    ]
    shares = [(g, 100 * m.mean(), int(m.sum())) for g, m in groups]
    CHECKS.append(
        "EHSA shares: "
        + "; ".join(f"{g} {s:.2f}% ({n:,})" for g, s, n in shares)
        + f"; total {sum(n for _, _, n in shares):,} of {len(seg):,}"
    )
    FW, FH = 9, 12
    fig = plt.figure(figsize=(FW, FH))
    top = head(
        fig,
        "Nine in ten tested kilometres\nshow no hot or cold cluster",
        "Emerging Hot Spot Analysis, 2008–2026: neighbors are the 2 km before and after on the same "
        "line; false discovery rate controlled. Hot = much less green than that spring's Texas average.",
        size=24,
        sub_size=16,
    )
    # share bars (bottom)
    labels = [g for g, _, _ in shares][::-1]
    vals = [s for _, s, _ in shares][::-1]
    left = max(tw(fig, g, LAB) for g in labels) + 0.35
    b_bot, b_h = 0.03, 2.35 / FH
    ax2 = fig.add_axes([left / FW, b_bot, (FW - left - 0.15) / FW, b_h])
    bar_cols = ["#2166ac", "#d6604d", "#b2182b", "#ef8a62", "#c9ced3"]
    ax2.barh(labels, vals, color=bar_cols, height=0.62, edgecolor="white")
    for i, (v, n) in enumerate(zip(vals, [n for _, _, n in shares][::-1])):
        ax2.text(v + 1.5, i, f"{v:.1f}%  ({n:,} km)", va="center", fontsize=LAB, color=INK)
    ax2.set_xlim(0, 150)
    ax2.set_xticks([])
    ax2.tick_params(labelsize=LAB, length=0)
    clean(ax2)
    ax2.spines["bottom"].set_visible(False)
    hd = fig.text(
        PADX,
        b_bot + b_h + 0.012,
        f"Share of the {len(seg):,} tested kilometres",
        fontsize=LAB,
        color=MUTED,
        va="bottom",
    )
    m_bot = hd.get_window_extent(fig.canvas.get_renderer()).y1 / fig.bbox.height + 0.012
    # map (top)
    ax = fig.add_axes([0.0, m_bot, 1.0, top - 0.005 - m_bot])
    tx.plot(ax=ax, color=LAND, edgecolor="none")
    hx.plot(ax=ax, color="#e1e4e7", linewidth=0)
    hot = hx[hx["hot_most"] > 0].copy()
    brk = [0, 1, 4, 9, 1e9]
    hot["k"] = np.digitize(hot["hot_most"], brk[1:-1], right=True)
    cols = ["#f8b89c", "#ef8a62", "#d6604d", "#b2182b"]
    hot.plot(ax=ax, column="k", cmap=ListedColormap(cols), vmin=-0.5, vmax=3.5, linewidth=0)
    eco.boundary.plot(ax=ax, color="#8f969c", linewidth=0.5, linestyle="--")
    tx.boundary.plot(ax=ax, color="#b9c0c7", linewidth=0.6)
    hs = [Rectangle((0, 0), 1, 1, facecolor=c) for c in ["#e1e4e7"] + cols]
    ax.legend(
        hs,
        ["tested, no lasting hot spot", "1 km lasting hot spot", "2–4 km", "5–9 km", "10 km or more"],
        loc="lower left",
        frameon=False,
        fontsize=LAB,
        title="Per 10 km hexagon",
        title_fontsize=LAB,
        alignment="left",
        borderaxespad=0.1,
    )
    ax.axis("off")
    fig.savefig(OUT / "fig5_emerging_hot_spots.png")
    plt.close(fig)
    CHECKS.append(
        f"EHSA map: {len(hx)} hexagons, {len(hot)} with 1+ lasting-hot km, classes "
        f"{np.bincount(hot['k'], minlength=4).tolist()}"
    )


# 7. Cover map (side-by-side cover, right panel): statewide hexagons centered on zero, no text, <= 2,400 px, with a
# page-colour margin so the map fills about 80% of the width and height and is not cropped beside the title
def cover_map():
    hx = gpd.read_file(DB, layer="hexagons_10km", engine="pyogrio")
    tx = texas()
    x0, y0, x1, y1 = tx.total_bounds  # projected CRS, so one metre is one metre both ways
    xr, yr = x1 - x0, y1 - y0
    # Nov 21 (RR-9): StoryMaps fills the cover box and crops the rest. Phones show a wide band (about 1.6:1, the
    # Panhandle and south tip were cut); desktop shows a tall box (about 0.88:1). A 1.25:1 canvas with Texas at 58%
    # of the height and about 49% of the width, centred, keeps the whole state inside both crops.
    ASPECT, TH = 1.25, 0.58
    H = yr / TH  # canvas height in map metres
    W = ASPECT * H
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    fig = plt.figure(figsize=(8, 8 / ASPECT))
    ax = fig.add_axes([0, 0, 1, 1])
    tx.plot(ax=ax, color=LAND, edgecolor="none")
    hx.plot(ax=ax, column="pct_less", cmap=ramp_cmap(), vmin=-8, vmax=8, edgecolor=OUTLINE, linewidth=0.08)
    tx.boundary.plot(ax=ax, color="#b9b4ad", linewidth=0.6)
    ax.set_xlim(cx - W / 2, cx + W / 2)
    ax.set_ylim(cy - H / 2, cy + H / 2)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")
    fig.savefig(OUT / "cover_hexagon_map.png", dpi=COVER_DPI)
    plt.close(fig)


# 8. Legend image for sidecar text panels and the web map (replaces the stock legend, AG9)
def legend_image():
    # VR-18 (Nov 24): same top-to-bottom order as the fig2c legend on the slide before (greener on top)
    labels = ["8% or more greener", "4% greener", "no difference", "4% less green", "8% or more less green"]
    cols = [c for _, c in RAMP]
    fig, ax = plt.subplots(figsize=(3.4, 1.9))
    for i, (c, l) in enumerate(zip(cols, labels)):
        ax.add_patch(Rectangle((0, -i), 0.55, 0.7, facecolor=c, edgecolor=OUTLINE, lw=0.8))
        ax.text(0.8, -i + 0.35, l, va="center", fontsize=11, color=INK)
    ax.text(0, 1.15, "Land within 50 m of the pipe vs matched land", fontsize=9.5, color=MUTED)
    ax.set_xlim(0, 6)
    ax.set_ylim(-4.3, 1.6)
    ax.axis("off")
    fig.savefig(OUT / "legend_gap_ramp.png", bbox_inches="tight")
    plt.close(fig)


# 9. Section 7 slide 1: only the greener hexagons in color (so the story does not repeat fig2c)
def greener_map():
    hx = gpd.read_file(DB, layer="hexagons_10km", engine="pyogrio")
    tx = texas()
    v = hx["pct_less"].to_numpy(float)
    g = hx[v < 0]
    CHECKS.append(f"greener_map: {len(g)} of {len(hx)} hexagons greener ({100 * len(g) / len(hx):.1f}%)")
    fig, ax = plt.subplots(figsize=(7.5, 7))
    tx.plot(ax=ax, color=LAND, edgecolor="none")
    hx[v >= 0].plot(ax=ax, color="#e4dfd8", edgecolor=OUTLINE, linewidth=0.08)
    g.plot(
        ax=ax,
        column="pct_less",
        cmap=LinearSegmentedColormap.from_list("b", ["#2166ac", "#67a9cf", "#9ecae1"]),
        vmin=-8,
        vmax=0,
        edgecolor=OUTLINE,
        linewidth=0.08,
    )
    tx.boundary.plot(ax=ax, color="#b9b4ad", linewidth=0.6)
    ax.set_title(
        f"Where the strip is greener: {len(g):,} of {len(hx):,} hexagons", loc="left", fontsize=13, fontweight="bold"
    )
    ax.text(
        0,
        -0.02,
        "Blue: greener beside the pipe than matched land. Grey: less green or no difference.",
        transform=ax.transAxes,
        fontsize=10,
        color=MUTED,
        va="top",
    )
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "fig7_greener_hexagons.png", bbox_inches="tight")
    plt.close(fig)


# 8. Band signature (v4, Nov 19): six Sentinel-2 indices, 0-50 m ring vs like-for-like comparison ring, natural land
# (D48), one panel per land cover. Common scale = gap / spread (SD) of that index on nearby land (gap_std in the CSV).
BANDS = [
    ("NDVI", "Greenness (NDVI)", -1),
    ("NDRE", "Chlorophyll (NDRE)", -1),
    ("SAVI", "Plant cover, soil-corrected (SAVI)", -1),
    ("S2REP", "Red-edge position (S2REP)", -1),
    ("NDMI", "Plant and soil moisture (NDMI)", -1),
    ("BSI", "Bare soil (BSI)", +1),
]  # sign that means thinner cover


def band_signature():
    """Three land-cover panels stacked (one row each, shared x axis), 8 x 11 in so 16 pt text stays readable on a phone."""
    g = pd.read_csv(RES / "indices_2026-11-07" / "corridor_gaps_by_index.csv")
    g = g[g.ring == "0-50"]
    covers = [("forest", "Forest"), ("shrub", "Shrub and brush"), ("grassland", "Grassland")]
    FW, FH = 8, 11
    fig = plt.figure(figsize=(FW, FH))
    top = head(fig, "Four bands agree on every kind of land.\nIn forest, all six fit a clearing.", None, size=22)
    s = fig.text(
        PADX,
        top,
        wrap_to(
            fig,
            "Red: the band points to thinner plant cover (lower greenness, chlorophyll or "
            "moisture, or more bare soil). Blue: it points the other way. Dot = typical gap, bar = 95% interval. "
            "Sentinel-2, springs 2018–2026, natural land.",
            LAB,
            FW * (1 - 2 * PADX),
        ),
        fontsize=LAB,
        color=MUTED,
        va="top",
        linespacing=1.25,
    )
    top = _top_y(fig, s) - 0.01
    xl = foot(
        fig,
        "Gap beside the pipe, in units of each band's normal spread on nearby land  (0 = no difference)",
        size=LAB,
        color=INK,
        width_in=FW * (1 - 2 * PADX),
    )
    left = max(tw(fig, b[1], LAB) for b in BANDS) + 0.4
    bottom, top_ax = xl + 0.4 / FH, top - 0.72 / FH  # room for x tick labels and for the first panel title
    gap_in = 0.85  # between rows: second and third panel titles
    h_in = ((top_ax - bottom) * FH - 2 * gap_in) / 3
    axes = fig.subplots(
        3, 1, sharex=True, gridspec_kw=dict(left=left / FW, right=0.97, bottom=bottom, top=top_ax, hspace=gap_in / h_in)
    )
    y = np.arange(len(BANDS))[::-1]
    for ax, (lc, name) in zip(axes, covers):
        d = g[g.landcover == lc].set_index("index")
        for yi, (idx, label, thin) in zip(y, BANDS):
            r = d.loc[idx]
            col = "#b2182b" if np.sign(r.gap_std) == thin and np.sign(r.lo95_std) == np.sign(r.hi95_std) else "#2166ac"
            ax.hlines(yi, r.lo95_std, r.hi95_std, color=col, lw=4, alpha=0.7)
            ax.plot(r.gap_std, yi, "o", color=col, ms=9, mec="white", mew=1.5)
            CHECKS.append(
                f"band_signature {lc} {idx}: n {r.segments}, gap {r.gap:.5f}, std {r.gap_std:.3f} "
                f"[{r.lo95_std:.3f}, {r.hi95_std:.3f}], {'thinner' if col == '#b2182b' else 'other way'}"
            )
        ax.axvline(0, color=MUTED, lw=1)
        ax.set_title(f"{name}\n{int(d.loc['NDVI'].segments):,} sample kilometres", fontsize=LAB, loc="left", pad=8)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=LAB)
        ax.set_ylim(-1.15, len(BANDS) - 0.5)
        ax.set_yticks(y, [b[1] for b in BANDS])
        # BSI is the one band where higher means thinner cover (the +1 flag above), so red can sit on the right in that row
        ax.annotate(
            "(higher = more bare ground)",
            xy=(0, y[-1]),
            xycoords=("axes fraction", "data"),
            xytext=(-8, -13),
            textcoords="offset points",
            ha="right",
            va="top",
            fontsize=LAB,
            color=MUTED,
        )
        clean(ax)
    fig.savefig(OUT / "fig8_band_signature.png")
    plt.close(fig)


# 9. Opening example (v4, Nov 19): one kilometre's gap in each of the 19 springs (census segment_spring.parquet:
# the L/S column already holds ring minus comparison, so gap % = column / its _comp * 100).
OPENER = "339-000641-35-1-2"


def opener_chart():
    sp = pd.read_parquet(
        RES / "every_pipeline_record" / "segment_spring.parquet", filters=[("segment_id", "==", OPENER)]
    ).iloc[0]
    yrs = list(range(2008, 2027))
    cols = [f"L{y}" if y < 2018 else f"S{y}" for y in yrs]
    vals = [-sp[c] / sp[c + "_comp"] * 100 for c in cols]  # positive = % less green
    seg = gpd.read_parquet(RES / "wall_to_wall_2026" / "segments.parquet", filters=[("segment_id", "==", OPENER)])
    m = seg.to_crs(seg.estimate_utm_crs()).geometry.iloc[0].interpolate(0.5, normalized=True)
    ll = gpd.GeoSeries([m], crs=seg.estimate_utm_crs()).to_crs(4326).iloc[0]
    CHECKS.append(
        f"opener {OPENER}: midpoint {ll.y:.4f} N {ll.x:.4f} W; less green in "
        f"{sum(v > 0 for v in vals)} of 19; median {np.median(vals):.1f}%, smallest {min(vals):.1f}%, "
        f"largest {max(vals):.1f}%; per spring " + ", ".join(f"{y} {v:.1f}" for y, v in zip(yrs, vals))
    )
    fig = plt.figure(figsize=(8, 6))
    top = head(
        fig,
        "This kilometre: less green in all 19 springs",
        f"Pipeline strip (0–50 m) against matched land 500–1,000 m away, each spring 2008–2026. "
        f"Typical spring {np.median(vals):.0f}% less green; never less than {min(vals):.0f}%.",
    )
    ax = fig.add_axes([1.15 / 8, 0.5 / 6, (8 - 1.15 - 0.15) / 8, top - 0.012 - 0.5 / 6])
    ax.axvspan(2007.5, 2017.5, color=BAND, lw=0)
    ytop = max(vals) * 1.4
    ax.text(2007.8, ytop * 0.985, "Landsat (on the\nSentinel-2 scale)", color=MUTED, fontsize=SMALL, va="top")
    ax.text(2017.8, ytop * 0.985, "Sentinel-2", color=MUTED, fontsize=SMALL, va="top")
    ax.bar(yrs, vals, width=0.72, color="#b2182b", edgecolor=PAGE, lw=1.5)
    for y, v in zip(yrs, vals):
        ax.text(y, v + ytop * 0.012, f"{v:.0f}", ha="center", fontsize=SMALL, color=INK)
    ax.set_ylim(0, ytop)
    ax.set_xlim(2007.4, 2026.6)
    ax.set_xticks(yrs, [str(y) if y % 2 == 0 else "" for y in yrs])
    ax.set_ylabel("% less green than\nmatched land nearby", fontsize=LAB)
    ax.tick_params(labelsize=LAB)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    clean(ax)
    fig.savefig(OUT / "fig9_opener_springs.png")
    plt.close(fig)


def people_near():
    """fig12: people, homes and schools within 250 m of measured pipe, and lasting hot spots near homes (v5 §9)."""
    pr = RES / "people_2026-11-20"
    h = pd.read_csv(pr / "homes_statewide.csv").iloc[0]  # area-weighted, union of 250 m bands
    s = pd.read_csv(pr / "sites_summary.csv").set_index("item")
    sch = s.loc["Texas public schools within 250 m of measured pipe"]
    t = pd.read_csv(pr / "sites_tests.csv")
    t = t[(t.group == "lasting hot spots") & (t.measure == "any home within 250 m")].iloc[0]
    ppl, homes = h.people / 1e6, h.homes / 1e6
    CHECKS.append(
        f"people_near: people {h.people:,.0f} ({100 * h.people / h.texas_people_in_file:.1f}% of "
        f"{h.texas_people_in_file:,}), homes {h.homes:,.0f}; schools {sch['count']} of {sch.out_of} "
        f"({100 * sch.share:.1f}%); lasting hot spots with a home {t.share_hot:.1f}% vs {t.share_other:.1f}%, "
        f"+{t.difference_points:.1f} [{t.lo95:.1f}, {t.hi95:.1f}]"
    )
    FW, FH = 8, 6
    fig = plt.figure(figsize=(FW, FH))
    top = head(
        fig,
        "Who lives along the pipe",
        "Within 250 m of the pipelines we measured (2020 Census blocks, shared "
        "out by area; NCES public schools 2023-24).",
    )
    bot = foot(
        fig,
        f"Difference {t.difference_points:.0f} points (95% interval {t.lo95:.1f} to {t.hi95:.1f}). "
        "Where things are, not what caused them.",
    )
    tiles = [
        (f"{ppl:.1f} million", f"Texans, about {100 * h.people / h.texas_people_in_file:.0f}% of the state"),
        (f"{homes:.2f} million", "homes"),
        (f"{sch['count']:,}", f"public schools, 1 in {round(1 / sch.share)}"),
    ]
    tw_f, gap = 0.3, 0.02  # tile width and gap, as figure fractions
    t_h = 1.3 / FH
    t_top = top - 0.01
    for i, (big, small) in enumerate(tiles):
        x = PADX + i * (tw_f + gap)
        fig.add_artist(
            Rectangle((x, t_top - t_h), tw_f, t_h, transform=fig.transFigure, facecolor=BAND, edgecolor="none")
        )
        fig.text(x + 0.015, t_top - 0.012, big, fontsize=24, fontweight="bold", color="#b2182b", va="top")
        fig.text(
            x + 0.015,
            t_top - 0.085,
            wrap_to(fig, small, LAB, tw_f * FW - 0.25),
            fontsize=LAB,
            color=INK,
            va="top",
            linespacing=1.2,
        )
    sec = fig.text(
        PADX,
        t_top - t_h - 0.025,
        wrap_to(fig, "Share of 1 km segments with homes within 250 m", LAB, FW * (1 - 2 * PADX), "bold"),
        fontsize=LAB,
        fontweight="bold",
        va="top",
    )
    sec_bot = _top_y(fig, sec) - 0.01
    left = max(tw(fig, n, LAB) for n in ("Lasting hot spots", "Other tested")) + 0.3
    ax = fig.add_axes([left / FW, bot + 0.01, (FW - left - 0.2) / FW, sec_bot - bot - 0.01])
    ax.barh([1, 0], [t.share_hot, t.share_other], color=["#b2182b", CONTEXT], height=0.6)
    for y, v in zip([1, 0], [t.share_hot, t.share_other]):
        ax.text(v + 1.5, y, f"{v:.0f}%", va="center", fontsize=LAB, color=INK)
    ax.set_yticks([1, 0], ["Lasting hot spots", "Other tested\nsegments"], fontsize=LAB)
    ax.tick_params(axis="y", colors=INK, length=0)
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.55, 1.55)
    ax.set_xticks([])
    for sp in ("top", "right", "bottom"):
        ax.spines[sp].set_visible(False)
    fig.savefig(OUT / "fig12_people_near.png")
    plt.close(fig)


if __name__ == "__main__":
    import sys

    OUT.mkdir(parents=True, exist_ok=True)
    ALL = (
        ring_diagram,
        map_that_could_lie,
        ecoregion_chart,
        springs_chart,
        ml_chart,
        ehsa_figure,
        cover_map,
        legend_image,
        greener_map,
        band_signature,
        opener_chart,
        people_near,
    )
    pick = [f for f in ALL if f.__name__ in sys.argv[1:]] or ALL  # e.g. `python make_figures.py greener_map`
    for f in pick:
        f()
    if pick is ALL:
        (OUT / "figure_checks.txt").write_text("\n".join(CHECKS), encoding="utf-8")
    print("\n".join(CHECKS))
