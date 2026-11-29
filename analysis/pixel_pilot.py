"""Plan D31: finer than 1 km. How short a piece of pipeline can be watched, and how many false alarms would a spill
detector raise per 100 km of pipeline per spring?

Reads the pixel pilot (extract/run_pixel_pilot.py): every 10 m pixel (NDVI) and 20 m pixel (NDRE, NDMI) of the 0-50 m
band of the 3,499 sample segments, as spring median composites 2018-2026, and each segment's comparison ring
(500-1,000 m) composite by land cover. Then, for each index and piece size (20, 50, 100, 200 and 1,000 m along the line):
  1. each pixel is placed along its segment (its measure on the segment line, EPSG:6579) and given to a piece;
  2. a pixel's gap = its value minus its segment's comparison-ring mean for the same NLCD class and spring. As in the
     corridor measure (corridor.paired), each class counts by the smaller of its band and comparison pixel counts:
     a pixel weighs min(1, comparison pixels / band pixels of its class in the segment), so the 1,000 m pieces repeat
     the corridor's like-for-like weighting. A piece's gap in a spring = the weighted mean, kept when at least half
     its pixels are clear, half of those have a same-class comparison, and the piece has at least half the pixels a
     full piece would have (10 m pixels: 1 per meter of piece; 20 m: 1 per 4 m). Beside it, 'all cover': each pixel
     minus the comparison ring's mean over all classes (the corridor's diff_all), because cleared strips are often
     mapped as developed or grass classes the comparison ring barely has;
  3. spread = 1.4826 x the median absolute deviation of each piece's springs around its own median, pooled over all
     pieces with 3 or more springs. The smallest one-spring drop the detector can flag = 2 spreads, given in index
     units and as a share of the comparison ring's mean value;
  4. the detector, as D29 (score <= -2): a piece-spring is flagged when its gap is 2 or more spreads below the median
     of its own earlier springs (at least 2, so springs 2020-2026 are scored). Sample segments with a reported spill
     within 1 km are left out, so every flag is a false alarm. Reported per piece-spring and per 100 km of pipeline per
     spring, weighted by the sample's design weights to stand for all Texas pipelines, and as flags per spring over all
     Texas pipelines; and the other way round, the smallest drop that could be flagged if only 1 false alarm per 100 km
     per spring is allowed (the score threshold that gives that rate, times the spread). Beside it, a 'local' detector: the piece's gap minus the median of the other pieces of its
     segment in the same spring, so a spring-wide shift of the whole segment is not flagged (a spill is local);
  5. the Earth Engine cost: the pilot's EECU-hours (jobs_log.csv) scaled from the sample's length to all pipelines.
Detection at real spills comes from D29 and D30 (circle level). A piece-level detection test needs spill pixels; that
is the next export if the pilot says a piece size is worth it.
Writes outputs/results/pixel_pilot/: pixels_<res>.parquet (parsed pixels, reused), pieces_<index>_<size>m.parquet
(piece-spring gaps and scores), sizes.csv, SUMMARY.md.
Usage: python pixel_pilot.py [--sizes 20 50 100 200 1000] [--out <folder>]
"""

import argparse
import re
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import shapely
from pyproj import Transformer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.config import P  # noqa: E402

STATS = P / "outputs" / "geog392_zone_stats"
SAMPLE = P / "outputs" / "zones" / "sample_v1" / "sample.gpkg"
SEG = P / "outputs" / "zones" / "statewide"
JOBS = P / "code (do not edit)" / "extract" / "jobs_log.csv"
SPRINGS = list(range(2018, 2027))
FILES = {
    "10m": ("sample_v1_pixels_ndvi_10m.csv", ["NDVI"], 10),
    "20m": ("sample_v1_pixels_ndre_ndmi_20m.csv", ["NDRE", "NDMI"], 20),
}
BAND_WIDTH_M = 100.0  # 0-50 m on both sides
THRESHOLD = -2.0
NUM = re.compile(r"\[\s*(-?[\d.eE+-]+)\s*,\s*(-?[\d.eE+-]+)\s*\]")


def segments() -> gpd.GeoDataFrame:
    s = gpd.read_file(
        SAMPLE, layer="segments", columns=["segment_id", "piece_m", "weight", "ecoregion", "diameter_class"]
    )
    return s.reset_index(drop=True)


def source_files(res: str) -> list:
    """The export, or its parts (the 10 m export runs in 8 parts: extract/run_pixel_pilot.py)."""
    whole = STATS / FILES[res][0]
    return [whole] if whole.exists() else sorted(STATS.glob(whole.stem + "_part*.csv"))


def parse_pixels(res: str, seg: gpd.GeoDataFrame, out: Path, src: Path | None = None) -> pd.DataFrame:
    """The pixel export with each pixel's segment, measure along it and distance from the line (cached as parquet)."""
    cache = out / f"pixels_{res}.parquet"
    if cache.exists() and src is None:
        return pd.read_parquet(cache)
    name, indices, _ = FILES[res]
    srcs = [src] if src else source_files(res)
    cols = [f"{i}_{y}" for i in indices for y in SPRINGS]
    parts = []
    chunks = (c for s_ in srcs for c in pd.read_csv(s_, chunksize=500_000, dtype={c: "float32" for c in cols}))
    for chunk in chunks:
        xy = chunk[".geo"].str.extract(NUM).astype(float)
        part = pd.DataFrame(
            {
                "segment_id": chunk["zone_id"].str.rsplit("_r", n=1).str[0],
                "landcover": chunk["landcover"].astype("int16"),
                "lon": xy[0],
                "lat": xy[1],
            }
        )
        part[cols] = chunk[cols].to_numpy(np.float32)
        parts.append(part)
    d = pd.concat(parts, ignore_index=True)
    idx = pd.Series(np.arange(len(seg)), index=seg["segment_id"])
    d["seg"] = d["segment_id"].map(idx)
    lost = int(d["seg"].isna().sum())
    d = d.dropna(subset=["seg"]).astype({"seg": "int32"})
    x, y = Transformer.from_crs(4326, 6579, always_xy=True).transform(d["lon"].to_numpy(), d["lat"].to_numpy())
    pts = shapely.points(x, y)
    lines = seg.geometry.values[d["seg"].to_numpy()]
    d["along_m"] = shapely.line_locate_point(lines, pts).astype("float32")
    d["from_line_m"] = shapely.distance(lines, pts).astype("float32")
    d = d.drop(columns=["segment_id", "lon", "lat"])
    print(
        f"  {res}: {len(d):,} pixels on {d['seg'].nunique():,} segments ({lost:,} with no sample segment)", flush=True
    )
    d.to_parquet(cache, index=False)
    return d


def comparison(seg: gpd.GeoDataFrame, index: str, files=None):
    """comp[spring, segment, landcover] = the comparison ring's spring-composite mean, and its pixel count."""
    comp = np.full((len(SPRINGS), len(seg), 100), np.nan, dtype=np.float32)
    count = np.zeros((len(SPRINGS), len(seg), 100), dtype=np.float32)
    idx = pd.Series(np.arange(len(seg)), index=seg["segment_id"])
    for k, y in enumerate(SPRINGS):
        f = (files or {}).get(y, STATS / f"sample_v1_comparison_composite_{y}.csv")
        c = pd.read_csv(f, usecols=["zone_id", "landcover", f"{index}_mean", f"{index}_count"])
        c = c[c[f"{index}_count"] > 0]
        s = c["zone_id"].str.rsplit("_r", n=1).str[0].map(idx)
        ok = s.notna() & c["landcover"].between(0, 99)
        si, li = s[ok].astype(int).to_numpy(), c.loc[ok, "landcover"].astype(int).to_numpy()
        comp[k, si, li] = c.loc[ok, f"{index}_mean"].to_numpy()
        count[k, si, li] = c.loc[ok, f"{index}_count"].to_numpy()
    return comp, count


def piece_gaps(
    px: pd.DataFrame,
    comp: np.ndarray,
    count: np.ndarray,
    index: str,
    size: int,
    res_m: int,
    seg_len: np.ndarray,
    mode: str = "same class",
):
    """Gap matrix G[piece, spring] for one piece size, the piece table, and pixel bookkeeping."""
    k_max = int(np.ceil(seg_len.max() / size)) + 1
    piece = np.minimum((px["along_m"].to_numpy() // size).astype(np.int64), k_max - 1)
    key = px["seg"].to_numpy().astype(np.int64) * k_max + piece
    keys, inv = np.unique(key, return_inverse=True)
    n_all = np.bincount(inv, minlength=len(keys))
    seg_of, k_of = keys // k_max, keys % k_max
    length = np.clip(seg_len[seg_of] - k_of * size, 0, size)
    expected = length * BAND_WIDTH_M / res_m**2
    full = n_all >= 0.5 * expected
    G = np.full((len(keys), len(SPRINGS)), np.nan, dtype=np.float64)
    C = np.full((len(keys), len(SPRINGS)), np.nan, dtype=np.float64)
    no_comp = 0
    lc = px["landcover"].to_numpy().astype(int)
    sg = px["seg"].to_numpy()
    for t, y in enumerate(SPRINGS):
        v = px[f"{index}_{y}"].to_numpy(np.float64)
        clear = v > -9
        n_clear = np.bincount(inv[clear], minlength=len(keys))
        if mode == "same class":
            cv = comp[t, sg, lc].astype(np.float64)
            ok = clear & np.isfinite(cv)
            band_n = np.bincount((sg * 100 + lc)[ok], minlength=len(comp[t]) * 100).reshape(-1, 100)
            wt = np.minimum(1.0, count[t, sg, lc] / np.maximum(band_n[sg, lc], 1))
        else:
            n, m = count[t], np.nan_to_num(comp[t]) * count[t]
            seg_mean = m.sum(1) / np.where(n.sum(1) > 0, n.sum(1), np.nan)
            cv = seg_mean[sg]
            ok = clear & np.isfinite(cv)
            wt = np.ones(len(v))
        no_comp += int((clear & ~ok).sum())
        n_ok = np.bincount(inv[ok], minlength=len(keys))
        wsum = np.bincount(inv[ok], weights=wt[ok], minlength=len(keys))
        gsum = np.bincount(inv[ok], weights=(wt * (v - cv))[ok], minlength=len(keys))
        csum = np.bincount(inv[ok], weights=(wt * cv)[ok], minlength=len(keys))
        keep = full & (n_clear >= 0.5 * n_all) & (n_ok >= 0.5 * n_clear) & (wsum > 0)
        G[keep, t] = gsum[keep] / wsum[keep]
        C[keep, t] = csum[keep] / wsum[keep]
    table = pd.DataFrame({"seg": seg_of, "piece": k_of, "length_m": length, "pixels": n_all, "full": full})
    return G, C, table, no_comp


def detector(G: np.ndarray):
    """Pooled spread, and for springs 2020-2026 the score against each piece's earlier-spring median."""
    valid = np.isfinite(G).sum(1) >= 3
    med = np.nanmedian(G[valid], axis=1)
    spread = 1.4826 * np.nanmedian(np.abs(G[valid] - med[:, None]))
    S = np.full_like(G, np.nan)
    for t in range(2, G.shape[1]):
        earlier = G[:, :t]
        enough = np.isfinite(earlier).sum(1) >= 2
        base = np.full(len(G), np.nan)
        base[enough] = np.nanmedian(earlier[enough], axis=1)
        S[:, t] = (G[:, t] - base) / spread
    return spread, S


def detector_inputs(G: np.ndarray, table: pd.DataFrame) -> dict:
    """'segment': each piece's gap as it is. 'local': the piece's gap minus the median gap of the other pieces of its
    segment in the same spring (at least 3 pieces), which removes spring-to-spring shifts of the whole segment, since a
    spill is local. Only for pieces shorter than the segment."""
    out = {"segment": G}
    if (table.groupby("seg").size() >= 3).any():
        g = pd.DataFrame(G).groupby(table["seg"].to_numpy())
        L = G - g.transform("median").to_numpy()
        L[g.transform("count").to_numpy() < 3] = np.nan
        out["local"] = L
    return out


def budget_threshold(S: np.ndarray, scored: np.ndarray, w: np.ndarray, km: np.ndarray, per_100km: float = 1.0) -> float:
    """The score threshold that gives per_100km false alarms per 100 km of pipeline per spring (design-weighted)."""
    if not scored.any():
        return np.nan
    sc = S[scored]
    wv = np.broadcast_to(w[:, None], S.shape)[scored]
    target = per_100km * (scored * (w * km)[:, None]).sum() / 100
    order = np.argsort(sc)
    k = np.searchsorted(np.cumsum(wv[order]), target)
    return float(sc[order][min(k, len(sc) - 1)])


def spill_free(seg: gpd.GeoDataFrame) -> np.ndarray:
    """Sample segments with no reported spill (2010+ list or the Sentinel-2 list) within 1 km."""
    pts = [
        gpd.read_file(SEG / "spills_2010.gpkg", layer=lyr).to_crs(seg.crs).geometry
        for lyr in ("spills_matched", "spills_unmatched")
    ]
    s2 = pd.read_parquet(P / "outputs" / "agent" / "spills.parquet", columns=["lon", "lat"]).dropna()
    pts.append(gpd.GeoSeries(gpd.points_from_xy(s2["lon"], s2["lat"]), crs=4326).to_crs(seg.crs))
    allp = gpd.GeoSeries(pd.concat(pts, ignore_index=True), crs=seg.crs)
    allp = allp[~allp.is_empty & allp.notna()]
    i, _ = allp.sindex.query(seg.geometry.values, predicate="dwithin", distance=1000)
    free = np.ones(len(seg), bool)
    free[np.unique(i)] = False
    return free


def statewide_km() -> float:
    km = 0.0
    for f in sorted(SEG.glob("[0-9][0-9]_*.gpkg")):
        d = pyogrio.read_dataframe(f, layer="segments", columns=["piece_m", "dup_geometry"], read_geometry=False)
        km += d.loc[d["dup_geometry"].astype(float) != 1, "piece_m"].sum() / 1000
    return km


def pilot_eecu() -> float:
    if not JOBS.exists():
        return np.nan
    j = pd.read_csv(JOBS)
    pilot = j["name"].str.startswith(("sample_v1_pixels_", "sample_v1_comparison_composite_")) & (
        j["state"] == "SUCCEEDED"
    )
    return pd.to_numeric(j.loc[pilot, "eecu_hours"], errors="coerce").sum(min_count=1)


def main(a):
    a.out.mkdir(parents=True, exist_ok=True)
    seg = segments()
    seg_len = seg["piece_m"].to_numpy(float)
    free = spill_free(seg)
    w = seg["weight"].to_numpy(float)
    print(f"{len(seg):,} sample segments, {free.sum():,} with no reported spill within 1 km", flush=True)
    rows = []
    for res, (_, indices, res_m) in FILES.items():
        src = a.test_pixels.get(res) if a.test_pixels else None
        if src is None and not source_files(res) and not (a.out / f"pixels_{res}.parquet").exists():
            print(f"  {res}: export not synced yet, skipped")
            continue
        px = parse_pixels(res, seg, a.out, src)
        for index in indices:
            comp, count = comparison(seg, index, a.test_comparison)
            for mode, size in [(m_, s_) for m_ in ("same class", "all cover") for s_ in a.sizes]:
                if size < res_m:
                    continue
                G, C, table, no_comp = piece_gaps(px, comp, count, index, size, res_m, seg_len, mode)
                f = free[table["seg"].to_numpy()]
                ww = w[table["seg"].to_numpy()]
                km = table["length_m"].to_numpy() / 1000
                comp_mean = np.nanmean(C)
                out = table.assign(**{f"gap_{y}": G[:, t] for t, y in enumerate(SPRINGS)})
                for det_name, GG in detector_inputs(G, table).items():
                    spread, S = detector(GG)
                    scored = np.isfinite(S[:, 2:]) & f[:, None]
                    flags = (S[:, 2:] <= THRESHOLD) & scored
                    n_scored = scored.sum()
                    per_100km = (
                        100 * (flags * ww[:, None]).sum() / (scored * (ww * km)[:, None]).sum() if n_scored else np.nan
                    )
                    tau = budget_threshold(S[:, 2:], scored, ww, km)
                    rows.append(
                        {
                            "index": index,
                            "land_cover": mode,
                            "detector": det_name,
                            "pixel_m": res_m,
                            "piece_m": size,
                            "pieces": int(table["full"].sum()),
                            "pieces_scored": int(scored.any(1).sum()),
                            "median_pixels_per_piece": float(np.median(table.loc[table["full"], "pixels"])),
                            "piece_springs": int(np.isfinite(GG).sum()),
                            "spread": spread,
                            "smallest_flaggable_drop": 2 * spread,
                            "comparison_mean": comp_mean,
                            "drop_share_of_comparison": 2 * spread / comp_mean if comp_mean > 0.1 else np.nan,
                            "scored_piece_springs": int(n_scored),
                            "false_alarm_rate": flags.sum() / n_scored if n_scored else np.nan,
                            "false_alarms_per_100km_per_spring": per_100km,
                            "false_alarms_per_100km_unweighted": 100 * flags.sum() / (scored * km[:, None]).sum()
                            if n_scored
                            else np.nan,
                            "threshold_at_1_per_100km": tau,
                            "drop_at_1_per_100km": -tau * spread,
                            "pixels_without_comparison_class": no_comp,
                        }
                    )
                    out = out.assign(**{f"score_{det_name}_{y}": S[:, t] for t, y in enumerate(SPRINGS) if t >= 2})
                    print(
                        f"  {index} {mode} {det_name} {size:>5} m: spread {spread:.4f}, false alarms "
                        f"{rows[-1]['false_alarm_rate']:.1%} of piece-springs, {per_100km:.1f} per 100 km per spring",
                        flush=True,
                    )
                out["segment_id"] = seg["segment_id"].to_numpy()[out["seg"]]
                out["spill_within_1km"] = ~f
                out.drop(columns="seg").to_parquet(
                    a.out / f"pieces_{index}_{size}m_{mode.replace(' ', '_')}.parquet", index=False
                )
    t = pd.DataFrame(rows)
    t.to_csv(a.out / "sizes.csv", index=False)
    write_summary(a, t, seg, free)


def write_summary(a, t, seg, free):
    km_state = statewide_km() if not a.test_pixels else np.nan
    km_sample = seg["piece_m"].sum() / 1000
    eecu = pilot_eecu()
    L = [
        f"# Finer than 1 km: the pixel pilot (plan D31; {pd.Timestamp.today():%Y-%m-%d})",
        "",
        f"The 0-50 m band of {len(seg):,} sample segments ({km_sample:,.0f} km), every pixel, spring composites 2018-2026. "
        f"Gap = band pixel minus its segment's comparison ring (500-1,000 m), same land cover class and spring. "
        f"Detector: flag a piece-spring {abs(THRESHOLD):g} pooled spreads below its own earlier springs (2020-2026 scored). "
        f"False alarms are counted on the {free.sum():,} segments with no reported spill within 1 km, weighted to stand for "
        "all Texas pipelines. First results, not findings.",
        "",
        "",
    ]
    statewide_col = np.isfinite(km_state)
    for index, ti in t.groupby("index", sort=False):
        L += [
            f"## {index} ({ti['pixel_m'].iloc[0]} m pixels)",
            "",
            "| Detector | Land cover | Piece | Pieces scored | Pixels per piece | Spread | Smallest flaggable drop | Share of comparison | "
            "False alarms per piece-spring | Per 100 km per spring |"
            + (" All Texas pipelines, per spring |" if statewide_col else "")
            + " Drop flaggable at 1 false alarm per 100 km |",
            "|---|---|---|---|---|---|---|---|---|---|---|" + ("---|" if statewide_col else ""),
        ]
        for r in ti.sort_values(["detector", "land_cover", "piece_m"], ascending=[False, False, True]).itertuples():
            share = f"{r.drop_share_of_comparison:.0%}" if np.isfinite(r.drop_share_of_comparison) else "-"
            L.append(
                f"| {r.detector} | {r.land_cover} | {r.piece_m:,} m | {r.pieces_scored:,} | {r.median_pixels_per_piece:.0f} | "
                f"{r.spread:.4f} | {r.smallest_flaggable_drop:.3f} | {share} | {r.false_alarm_rate:.1%} | "
                f"{r.false_alarms_per_100km_per_spring:.1f} |"
                + (f" {r.false_alarms_per_100km_per_spring * km_state / 100:,.0f} |" if statewide_col else "")
                + f" {r.drop_at_1_per_100km:.3f} |"
            )
        L.append("")
    L += [
        "How to read it: a shorter piece sees a smaller spill but is noisier, so the smallest drop it can flag is larger "
        "and it raises more false alarms per 100 km. A piece size is useful where a typical spill's drop (from the spill "
        "test) is above its smallest flaggable drop and the false alarms are few enough to "
        "check by hand.",
        "",
    ]
    if np.isfinite(km_state):
        L.append(f"Texas pipelines: {km_state:,.0f} km (statewide segments, duplicates removed).")
    if np.isfinite(eecu) and np.isfinite(km_state):
        L.append(
            f"Earth Engine: the pilot used {eecu:,.1f} EECU-hours for {km_sample:,.0f} km; scaled by length, all pipelines "
            f"would take about {eecu * km_state / km_sample:,.0f} EECU-hours for nine springs (a straight scale-up of "
            "the same sampling; a raster export of the corridor may cost less per km)."
        )
    L.append(
        "Detection at real spills: D29 (Sentinel-2) and D30 (Landsat), circle level. A piece-level detection test needs "
        "the spill sites' pixels, the next export if a piece size here looks worth it."
    )
    (a.out / "SUMMARY.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sizes", nargs="+", type=int, default=[20, 50, 100, 200, 1000])
    ap.add_argument("--out", type=Path, default=P / "outputs" / "results" / "pixel_pilot")
    ap.add_argument(
        "--test-pixels",
        type=lambda s: dict(x.split("=", 1) for x in s.split(",")),
        default=None,
        help="test only: 10m=<csv>,20m=<csv>",
    )
    ap.add_argument(
        "--test-comparison",
        type=lambda s: {int(k): Path(v) for k, v in (x.split("=", 1) for x in s.split(","))},
        default=None,
        help="test only: 2018=<csv>,2019=<csv>,...",
    )
    main(ap.parse_args())
