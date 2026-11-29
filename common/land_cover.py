"""Reading the Earth Engine exports made with Annual NLCD (D46): each row is one zone (and image or spring) and one pair of
land cover classes, landcover (the previous year's map) and lc_before (the map from before the pipeline was cut or the
spill). The like-with-like match uses one of the two; collapse() adds up over the other, so every later step sees one
landcover column, as in the NLCD 2021 exports.
"""

import pandas as pd

MATCH = "lc_before"  # D46: each pixel is compared with nearby land that was the same class before the cut


def collapse(d: pd.DataFrame, match: str = MATCH) -> pd.DataFrame:
    """One row per zone (and image or spring) and class of `match`, in a column named landcover: each index's mean
    weighted by its pixel count, the counts summed. Tables without lc_before (NLCD 2021 exports) come back unchanged.
    Only mean and count columns can be combined this way; any other statistic raises."""
    if "lc_before" not in d.columns:
        return d
    if match not in ("landcover", "lc_before"):
        raise ValueError(f"match must be landcover or lc_before, not {match}")
    means = [c for c in d.columns if c.endswith("_mean")]
    counts = [c[: -len("_mean")] + "_count" for c in means]
    other_stats = [c for c in d.columns if c.rsplit("_", 1)[-1] in ("median", "stdDev", "p10", "p90")]
    if other_stats or any(c not in d.columns for c in counts):
        raise ValueError(f"only {{index}}_mean and _count columns can be combined: {other_stats or counts}")
    keys = [c for c in d.columns if c not in set(means) | set(counts) | {"landcover", "lc_before"}] + [match]
    w = d[keys].copy()
    for m, n in zip(means, counts):
        w[m] = d[m].where(d[n] > 0).fillna(0) * d[n]
        w[n] = d[n]
    out = w.groupby(keys, dropna=False, sort=False).sum().reset_index()
    for m, n in zip(means, counts):
        out[m] = out[m] / out[n].where(out[n] > 0)
    return out.rename(columns={match: "landcover"})[[c for c in d.columns if c != "lc_before"]]


def read_export(path, columns=None, match: str = MATCH, **kw) -> pd.DataFrame:
    """One Earth Engine export with only the columns asked for (a list, or a function of the column name, as pandas'
    usecols; None for all), plus lc_before when the file has it, collapsed to one landcover column by `match`:
    lc_before for like-with-like gaps, landcover for what the land is now (crop shares, reference covers)."""
    if columns is not None:
        wanted = columns if callable(columns) else set(columns).__contains__
        kw["usecols"] = lambda c: wanted(c) or c == "lc_before"
    return collapse(pd.read_csv(path, **kw), match)


# ---- D48 (Oct 18, 2026): natural land only -------------------------------------------------------------------------
# Rule: no crops, water or anything human-modified, with care around swamps. A pixel is natural
# when it was forest, shrub or grassland on the map from before its pipeline (BEFORE_MAP: 1985, the first Annual NLCD
# map, for the spill sites; strips are dated only for the sample segments) and, on the map from the year before the
# spill, is not water, built up (22-24), barren (31: gravel pits, caliche pads), cropland or hay, or wetland. A later
# "developed, open space" (21) is allowed only on the pipe's own strip (spill sites and spots sit on the line), where
# it is the clearing being measured. Wetlands (90, 95) are reported on their own, never pooled with dry land.
NATURAL = (41, 42, 43, 52, 71)
NOT_LATER = (11, 22, 23, 24, 31, 81, 82, 90, 95)
WETLAND = (90, 95)
BEFORE_MAP = 1985
MIN_NATURAL = 0.5  # a site, spot or ring counts when at least half its area is natural


def natural_pixel(before, later, on_strip: bool = True):
    """D48's rule for one pixel (or arrays of class codes): natural before the pipeline, not lost to water, building,
    bare ground, crops or wetland by the year before the spill; 21 allowed later only on the pipe's own strip."""
    import numpy as np

    before, later = np.asarray(before), np.asarray(later)
    ok = np.isin(before, NATURAL) & ~np.isin(later, NOT_LATER)
    return ok if on_strip else ok & (later != 21)
