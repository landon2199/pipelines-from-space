"""Plan D37 rule 2: find the pipe each spill came from, record every error, and lay comparison spots on that pipe.

The first matching (spill_zones.py) took the nearest mapped line within 100 m whatever it carried, so 44 of the 170
Landsat-era spills sat on a line of another product (26 on natural gas lines). PHMSA's report names the pipe and its
diameter, which the Railroad Commission map can confirm, so each spill is matched again:
  1. by name: the nearest mapped line within 500 m whose operator, system, subsystem or line ID holds every word of
     PHMSA's pipe name (C-18 = C18), with a diameter within 1 inch where both are known, whatever its product code;
  2. otherwise by product: the nearest line within 100 m carrying the spill's product, lines in service first.
Nothing published is overwritten: every original column (the first-matched line and the Railroad Commission's own
product code) stays as it was, and audit columns are added beside it: PHMSA's product, pipe name, diameter and
installation year; the lines and products within 100 m (the overlap); the issue found (match_issue); the corrected line
with its own Railroad Commission product code, status, name and distance; how it was found (corrected_by); and
product_code_conflict (the corrected line's Railroad Commission code differs from PHMSA's product). Every original site
is kept, with line_role saying which line it stands on. For each spill whose corrected line differs from the first
match, new candidate spots on the corrected line (every 0.5 km out to 3 km each way) and a new regional pool are laid
as in spill_zones.py, tagged "m" when the product rule finds the same line (uploaded first) and "n" when only the
name finds it (S043_n_up_0500), so IDs never collide. Spills never matched before (no mapped line of any product
within 100 m, so never measured) are added with tag "u": their own site, spots on the line PHMSA names if one is
within 500 m, and a regional pool chosen by PHMSA's product and diameter. The regional pool is seeded per spill, so the
Landsat and Sentinel-2 files get the same spots.
Writes, beside the old file (which is not changed): <name>_v2.gpkg (spills_matched with the audit columns,
spills_unmatched, sites with line_role and rrc_line_corrected, zones), <name>_line_audit.csv, and
ee_upload/<name>_rematch_zones.csv (m) and _rematch_n_zones.csv (n): the new sites' rings for Earth Engine.
Analyses read the corrected line from rrc_line_corrected and its spots from sites whose line_role is "corrected line"
or "first match = corrected line".
Usage: python spill_rematch.py --old <spills .gpkg> --lines <statewide .gpkg> --ecoregions <.gpkg> [--pool 50]
"""

import argparse
import re
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from shapely.ops import linemerge

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from build_zones import EQUAL_AREA, load_lines  # noqa: E402
from common.codes import diameter_class, product_of  # noqa: E402
from common.config import P  # noqa: E402
from spill_zones import MATCH_M, REACH_M, SEED, SPILL_FREE_M, STEP_M, zones_at  # noqa: E402

TAG = "m"
PHMSA = P / "data" / "phmsa" / "accident_hazardous_liquid_jan2010_present.txt"


def best_line(point, want, lines):
    """The nearest line within MATCH_M carrying the product, lines in service first; None if there is none."""
    if want is None:
        return None
    cand = lines[lines["commodity_group"] == want]
    c = cand.iloc[cand.sindex.query(point.buffer(MATCH_M), predicate="intersects")]
    if c.empty:
        return None
    c = c.assign(d=c.distance(point), active=c["status"] == "In service")
    c = c[c["d"] <= MATCH_M].sort_values(["active", "d"], ascending=[False, True])
    return None if c.empty else c.iloc[0]


NAME_M = 500  # PHMSA names the pipe: look this far for a mapped line of that name
STOP = {
    "PIPELINE",
    "PIPELINES",
    "PIPE",
    "LINE",
    "LINES",
    "SYSTEM",
    "SYSTEMS",
    "INC",
    "LLC",
    "LP",
    "L",
    "P",
    "CO",
    "COMPANY",
    "THE",
    "TO",
    "AND",
    "OF",
    "INCH",
    "IN",
    "OPERATING",
    "PARTNERS",
}


def tokens(text) -> set:
    """Words and IDs of a pipe name, without diameters (10", 8 IN) or filler words; C-18 -> C18."""
    t = re.sub(r"\d+(\.\d+)?\s*(\"|''|IN\b|INCH)", " ", str(text).upper())
    t = re.sub(r"(?<=[A-Z])-(?=\d)", "", t)
    return {w for w in re.findall(r"[A-Z0-9]+", t) if w not in STOP}


def name_line(point, fac_name, diameter, lines):
    """The nearest mapped line within NAME_M whose operator, system, subsystem or line ID holds every word of the
    PHMSA pipe name (with at least one word of 3+ letters or an ID such as C18) and, where both are known, a diameter
    within 1 inch; None if there is none."""
    want = tokens(fac_name)
    if not want or not any(len(w) >= 3 or re.match(r"[A-Z]+\d+", w) for w in want):
        return None
    c = lines.iloc[lines.sindex.query(point.buffer(NAME_M), predicate="intersects")]
    if c.empty:
        return None
    have = (
        c["OPER_NM"].fillna("")
        + " "
        + c["SYS_NM"].fillna("")
        + " "
        + c["SUBSYS_NM"].fillna("")
        + " "
        + c["PLINE_ID"].fillna("")
    ).map(tokens)
    ok = have.map(lambda h: want <= h)
    if pd.notna(diameter):
        ok &= c["diameter_in"].isna() | ((c["diameter_in"] - float(diameter)).abs() <= 1.0)
    c = c[ok.to_numpy()]
    if c.empty:
        return None
    c = c.assign(d=c.distance(point))
    c = c[c["d"] <= NAME_M].sort_values("d")
    return None if c.empty else c.iloc[0]


def new_sites(s, spill_pt, line_row, lines, eco, pool_n, tag=TAG, pool_group=None, pool_diameter=None):
    """Candidate spots on the line and a regional pool, as in spill_zones.py, with the tag in the IDs. With no line
    (line_row None) there are no candidate spots, and the regional pool takes pool_group and pool_diameter (PHMSA's
    product and diameter class)."""
    has_line = line_row is not None
    base = {
        "spill_id": s.spill_id,
        "spill_date": s.date,
        "barrels": s.barrels,
        "ecoregion": s.ecoregion,
        "ecoregion_code": s.ecoregion_code,
        "line_uid": line_row["line_uid"] if has_line else None,
        "spill_distance_to_line_m": round(float(line_row["d"]), 1) if has_line else np.nan,
        "line_location_accuracy": line_row["location_accuracy"] if has_line else None,
    }
    out = []
    if has_line:
        line = line_row.geometry
        line = linemerge(line) if line.geom_type == "MultiLineString" else line
        if line.geom_type == "MultiLineString":
            line = min(line.geoms, key=lambda g: g.distance(spill_pt))
        at = line.project(spill_pt)
        for step in range(STEP_M, REACH_M + 1, STEP_M):
            for side, d in (("up", at - step), ("down", at + step)):
                if 0 <= d <= line.length:
                    out.append(
                        {
                            **base,
                            "site_id": f"{s.spill_id}_{tag}_{side}_{step:04d}",
                            "site": "candidate",
                            "offset_m": step if side == "down" else -step,
                            "geometry": line.interpolate(d),
                        }
                    )
    region = eco.loc[eco["us_l3name"] == s.ecoregion, "geometry"]
    if region.empty:
        return base, out
    rng = np.random.default_rng([SEED, int("".join(ch for ch in s.spill_id if ch.isdigit()) or 0)])
    group = line_row["commodity_group"] if has_line else pool_group
    diam = line_row["diameter_class"] if has_line else pool_diameter
    same_diam = (lines["diameter_class"] == diam) if diam is not None else True  # unknown diameter: any
    pool = lines[
        (lines["commodity_group"] == group)
        & same_diam
        & (lines["line_uid"] != (line_row["line_uid"] if has_line else ""))
    ]
    pool = pool.iloc[pool.sindex.query(region.iloc[0], predicate="intersects")]
    if len(pool):
        picks = pool.sample(n=min(pool_n, len(pool)), random_state=int(rng.integers(1e9)))
        for i, p in enumerate(picks.itertuples()):
            part = shapely.intersection(p.geometry, region.iloc[0])
            if part.is_empty or part.length < 1:
                continue
            out.append(
                {
                    **base,
                    "site_id": f"{s.spill_id}_{tag}_regional_{i:03d}",
                    "site": "regional",
                    "offset_m": np.nan,
                    "regional_line_uid": p.line_uid,
                    "geometry": shapely.line_interpolate_point(part, rng.uniform(0, part.length)),
                }
            )
    return base, out


def read_phmsa() -> dict:
    """PHMSA's own record of each spill's pipe: its name and diameter, by report number."""
    d = pd.read_csv(
        PHMSA,
        sep="\t",
        encoding="latin1",
        low_memory=False,
        usecols=["REPORT_NUMBER", "PIPE_FAC_NAME", "PIPE_DIAMETER", "INSTALLATION_YEAR"],
    )
    return {
        str(r.REPORT_NUMBER): {
            "PIPE_FAC_NAME": r.PIPE_FAC_NAME,
            "PIPE_DIAMETER": r.PIPE_DIAMETER,
            "INSTALLATION_YEAR": r.INSTALLATION_YEAR,
        }
        for r in d.itertuples()
    }


def main(a):
    lines = load_lines(a.lines)
    lines = lines[~lines["dup_geometry"]].to_crs(EQUAL_AREA).reset_index(drop=True)
    eco = gpd.read_file(a.ecoregions).to_crs(EQUAL_AREA)[["us_l3code", "us_l3name", "geometry"]]
    matched = gpd.read_file(a.old, layer="spills_matched").to_crs(EQUAL_AREA)
    unmatched = gpd.read_file(a.old, layer="spills_unmatched")
    sites = gpd.read_file(a.old, layer="sites").to_crs(EQUAL_AREA)
    zones = gpd.read_file(a.old, layer="zones").to_crs(EQUAL_AREA)
    spill_pts = sites[sites["site"] == "spill"].set_index("spill_id").geometry
    phmsa = read_phmsa()
    rrc = lines.set_index("line_uid")

    audit, changed, add = [], {}, []
    for s in matched.itertuples():
        pt = spill_pts[s.spill_id]
        want = product_of(s.commodity)
        ph = phmsa.get(str(s.report_number), {})
        by_product = best_line(pt, want, lines)
        by_name = name_line(pt, ph.get("PIPE_FAC_NAME"), ph.get("PIPE_DIAMETER"), lines)
        near = lines.iloc[lines.sindex.query(pt.buffer(MATCH_M), predicate="intersects")]
        near = near[near.distance(pt) <= MATCH_M]
        first = rrc.loc[s.line_uid]
        best, how = (
            (by_name, "PHMSA pipe name")
            if by_name is not None
            else (by_product, "nearest line of its product")
            if by_product is not None
            else (None, "none found")
        )
        if best is not None and best["line_uid"] == s.line_uid:
            how = f"first match confirmed ({how})"
        issues = []
        if first["commodity_group"] != want:
            issues.append(
                f"first-matched line carries another product (RRC: {first['commodity_group']}; PHMSA: {want})"
            )
        if best is not None and best["commodity_group"] != want:
            issues.append(
                f"RRC product code differs from PHMSA on the corrected line (RRC: {best['commodity_group']}; "
                f"PHMSA: {want})"
            )
        if best is None:
            issues.append("no mapped line of its name within 500 m or of its product within 100 m")
        audit.append(
            {
                "spill_id": s.spill_id,
                "report_number": s.report_number,
                "phmsa_product": want,
                "phmsa_pipe_name": ph.get("PIPE_FAC_NAME"),
                "phmsa_diameter_in": ph.get("PIPE_DIAMETER"),
                "phmsa_installation_year": ph.get("INSTALLATION_YEAR"),
                "rrc_line_first_match": s.line_uid,
                "rrc_product_first_match": first["commodity_group"],
                "rrc_status_first_match": first["status"],
                "distance_first_match_m": round(float(s.distance_to_line_m), 1),
                "lines_within_100m": len(near),
                "products_within_100m": "; ".join(
                    f"{g} {n}" for g, n in near["commodity_group"].value_counts().items()
                ),
                "match_issue": " | ".join(issues),
                "corrected_by": how,
                "rrc_line_corrected": None if best is None else best["line_uid"],
                "rrc_product_corrected_line": None if best is None else best["commodity_group"],
                "rrc_status_corrected_line": None if best is None else best["status"],
                "rrc_name_corrected_line": None
                if best is None
                else " / ".join(
                    str(best[c]) for c in ("OPER_NM", "SYS_NM", "SUBSYS_NM", "PLINE_ID") if pd.notna(best[c])
                ),
                "distance_corrected_m": None if best is None else round(float(best["d"]), 1),
                "product_code_conflict": best is not None and best["commodity_group"] != want,
            }
        )
        if best is not None and best["line_uid"] != s.line_uid:
            # spots on a line the product rule also picks were already laid with tag m; a line found only by name gets n
            tag = TAG if by_product is not None and best["line_uid"] == by_product["line_uid"] else "n"
            base, out = new_sites(s, pt, best, lines, eco, a.pool, tag)
            changed[s.spill_id] = tag
            add += out
    # Spills never matched (no mapped line of any product within 100 m), so never measured: find their pipe by name,
    # and lay their own site, spots on that pipe if found, and a regional pool by PHMSA's product and diameter (tag u).
    added = []
    for s in unmatched.to_crs(EQUAL_AREA).itertuples():
        pt, want = s.geometry, product_of(s.commodity)
        ph = phmsa.get(str(s.report_number), {})
        by_name = name_line(pt, ph.get("PIPE_FAC_NAME"), ph.get("PIPE_DIAMETER"), lines)
        by_product = best_line(pt, want, lines)
        best, how = (
            (by_name, "PHMSA pipe name")
            if by_name is not None
            else (by_product, "nearest line of its product")
            if by_product is not None
            else (None, "none found")
        )
        issues = ["never matched: no mapped line of any product within 100 m"]
        if best is not None and best["commodity_group"] != want:
            issues.append(
                f"RRC product code differs from PHMSA on the corrected line (RRC: {best['commodity_group']}; "
                f"PHMSA: {want})"
            )
        audit.append(
            {
                "spill_id": s.spill_id,
                "report_number": s.report_number,
                "phmsa_product": want,
                "phmsa_pipe_name": ph.get("PIPE_FAC_NAME"),
                "phmsa_diameter_in": ph.get("PIPE_DIAMETER"),
                "phmsa_installation_year": ph.get("INSTALLATION_YEAR"),
                "lines_within_100m": 0,
                "products_within_100m": "",
                "match_issue": " | ".join(issues),
                "corrected_by": how,
                "rrc_line_corrected": None if best is None else best["line_uid"],
                "rrc_product_corrected_line": None if best is None else best["commodity_group"],
                "rrc_status_corrected_line": None if best is None else best["status"],
                "rrc_name_corrected_line": None
                if best is None
                else " / ".join(
                    str(best[c]) for c in ("OPER_NM", "SYS_NM", "SUBSYS_NM", "PLINE_ID") if pd.notna(best[c])
                ),
                "distance_corrected_m": None if best is None else round(float(best["d"]), 1),
                "product_code_conflict": best is not None and best["commodity_group"] != want,
            }
        )
        diam = (
            None
            if pd.isna(ph.get("PIPE_DIAMETER"))
            else diameter_class(pd.Series([ph.get("PIPE_DIAMETER")], dtype=float)).iloc[0]
        )
        base, out = new_sites(s, pt, best, lines, eco, a.pool, "u", pool_group=want, pool_diameter=diam)
        add += [{**base, "site_id": f"{s.spill_id}_spill", "site": "spill", "offset_m": 0, "geometry": pt}] + out
        added.append(s.spill_id)
    audit = pd.DataFrame(audit)

    # spills_matched: every original column as it was, plus the audit columns
    m2 = pd.concat([matched, unmatched.to_crs(EQUAL_AREA)], ignore_index=True).merge(
        audit.drop(columns=["report_number"]), on="spill_id", how="left"
    )
    # sites: every original site kept; line_role says which line each site's spots stand on
    s2 = sites.copy()
    corrected = audit.set_index("spill_id")["rrc_line_corrected"]
    s2["line_role"] = np.where(
        s2["site"] == "spill",
        "spill",
        np.where(
            s2["spill_id"].isin(list(changed)),
            "first match (another line)",
            np.where(
                s2["spill_id"].map(corrected).isna(), "first match (no corrected line)", "first match = corrected line"
            ),
        ),
    )
    s2["rrc_line_corrected"] = s2["spill_id"].map(corrected)
    new = gpd.GeoDataFrame(add, geometry="geometry", crs=EQUAL_AREA)
    if len(new):
        new = gpd.sjoin(
            new,
            eco.rename(columns={"us_l3name": "site_ecoregion"})[["site_ecoregion", "geometry"]],
            how="left",
            predicate="within",
        ).drop(columns="index_right")
        new["same_ecoregion"] = new["site_ecoregion"] == new["ecoregion"]
        others = spill_pts.reset_index().rename(columns={"spill_id": "other_spill"})
        others = gpd.GeoDataFrame(others, geometry=others.geometry.buffer(SPILL_FREE_M), crs=EQUAL_AREA)
        close = gpd.sjoin(new[["site_id", "spill_id", "geometry"]], others, how="inner", predicate="within")
        new["other_spill_within_1km"] = new["site_id"].isin(
            close.loc[close["other_spill"] != close["spill_id"], "site_id"]
        )
        new["line_role"] = np.where(
            new["site"] == "spill",
            "spill",
            np.where(new["spill_id"].isin(added), "added spill (never matched)", "corrected line"),
        )
        new["rrc_line_corrected"] = new["line_uid"]
    sites2 = pd.concat([s2, new], ignore_index=True)
    new_zones = zones_at(new) if len(new) else zones.iloc[:0]
    zones2 = pd.concat([zones, new_zones], ignore_index=True)

    out = a.old.with_name(a.old.stem + "_v2.gpkg")
    out.unlink(missing_ok=True)
    m2.to_file(out, layer="spills_matched", driver="GPKG")
    if len(unmatched):
        unmatched.to_file(out, layer="spills_unmatched", driver="GPKG")
    gpd.GeoDataFrame(sites2, geometry="geometry", crs=EQUAL_AREA).to_file(out, layer="sites", driver="GPKG")
    gpd.GeoDataFrame(zones2, geometry="geometry", crs=EQUAL_AREA).to_file(out, layer="zones", driver="GPKG")
    audit.to_csv(a.old.with_name(a.old.stem + "_line_audit.csv"), index=False)
    for tag in ("m", "n", "u"):  # m uploaded first; n found by name; u the never-matched spills (with their own site)
        pick = new_zones["spill_id"].isin(added) if tag == "u" else new_zones["site_id"].str.contains(f"_{tag}_")
        ring = new_zones[(new_zones["zone_type"] == "ring") & pick]
        ring = ring.sort_values(["site_id", "inner_m"], kind="stable")
        csv = a.old.parent / "ee_upload" / f"{a.old.stem}_rematch{'' if tag == 'm' else '_' + tag}_zones.csv"
        if len(ring) and not (tag == "m" and csv.exists()):
            pd.DataFrame(
                {
                    "zone_id": ring["zone_id"].values,
                    "WKT": shapely.to_wkt(np.asarray(ring.to_crs(4326).geometry.array), rounding_precision=6),
                }
            ).to_csv(csv, index=False)
            print(f"  {len(ring):,} zones for Earth Engine -> {csv.name}")
    print(
        f"{len(matched)} spills: "
        + "; ".join(f"{k}: {v}" for k, v in audit["corrected_by"].value_counts().items())
        + f"; product-code conflicts on the corrected line: {int(audit['product_code_conflict'].sum())}; "
        f"new sites {new['site'].value_counts().to_dict() if len(new) else {}} -> {out.name}"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--old", type=Path, required=True)
    ap.add_argument("--lines", type=Path, required=True)
    ap.add_argument("--ecoregions", type=Path, required=True)
    ap.add_argument("--pool", type=int, default=50, help="regional baseline candidates per spill")
    main(ap.parse_args())
