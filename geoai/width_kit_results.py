"""Width check, ArcGIS Pro version: turn each returned geodatabase into the same readings as the answer sheets.

For every transect, the edge points within SNAP_M of it are read as signed distances along it from the mapped line
(the booklet's scale: + = left of the line's digitized direction, from the key's ruler_plus_unit), so
left edge = smallest, right edge = largest, width = right - left, offset = their mean. Flags: one point only, more
than two, or a point placed far from every transect (it is reported, not used). Strip, Sure and Notes come from the
transect's own fields.
Reads every "Width check A?.gdb" under the given folders (default: outputs/checks/width_check/returned, where the
teammates' zips are unzipped; the blank kits themselves are not read); writes outputs/checks/width_check/ArcGIS Pro kit/results - <booklet>.csv, one row per strip.
Usage: python geoai/width_kit_results.py [folder ...]
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyogrio
import shapely

sys.path.insert(0, str(Path(__file__).resolve().parent))
import width_check as wc  # noqa: E402

KIT = wc.OUT / "ArcGIS Pro kit"
SNAP_M = 3.0


def read(gdb: Path) -> pd.DataFrame:
    key = pd.read_csv(wc.KEY).set_index("W_id")
    tr = pyogrio.read_dataframe(gdb, layer="transects")
    ed = pyogrio.read_dataframe(gdb, layer="edges")
    pts = shapely.get_coordinates(ed.geometry.values) if len(ed) else np.empty((0, 2))
    rows, used = [], np.zeros(len(pts), bool)
    for t in tr.itertuples():
        k = key.loc[t.W_id]
        m, u = np.array([k.mid_x_6579, k.mid_y_6579]), np.array([k.ruler_plus_unit_x, k.ruler_plus_unit_y])
        near = shapely.distance(shapely.points(pts), t.geometry) <= SNAP_M if len(pts) else np.zeros(0, bool)
        used |= near
        s = np.sort((pts[near] - m) @ u)
        left, right = (round(float(s[0]), 1), round(float(s[-1]), 1)) if len(s) >= 2 else (np.nan, np.nan)
        flag = {0: "", 1: "one edge only", 2: ""}.get(len(s), f"{len(s)} points: outer two used")
        if len(s) == 1:
            left = round(float(s[0]), 1)
        rows.append(
            {
                "ID": t.W_id,
                "Photo": t.photo_no,
                "Cleared strip?": t.Strip,
                "Left edge (m)": left,
                "Right edge (m)": right,
                "Width (m)": round(right - left, 1) if np.isfinite(right) else np.nan,
                "How sure?": t.Sure,
                "Notes": t.Notes,
                "Edge points": len(s),
                "Flag": flag,
            }
        )
    out = pd.DataFrame(rows).sort_values("Photo")
    stray = int((~used).sum())
    if stray:
        print(f"  {gdb.name}: {stray} point(s) not on any transect (more than {SNAP_M:g} m away), not used")
    return out


def main(folders):
    gdbs = sorted({g.resolve() for f in folders for g in Path(f).rglob("Width check A?.gdb")})
    if not gdbs:
        print("no returned geodatabases yet: unzip each teammate's zip into outputs/checks/width_check/returned")
    for gdb in gdbs:
        booklet = gdb.stem.split()[-1]
        r = read(gdb)
        out = KIT / f"results - {booklet}.csv"
        r.to_csv(out, index=False)
        done = r["Cleared strip?"].notna().sum()
        print(
            f"  {booklet}: {done} of {len(r)} strips answered, {int(r['Width (m)'].notna().sum())} widths -> {out.name}"
        )


if __name__ == "__main__":
    from common.config import retired

    retired(
        "geoai/width_kit_results.py",
        "The width check is closed (Nov 8): the cleared-strip figure (about 9%) it calibrated is no longer used, and its files were taken out of the shared folder on Nov 14.",
        "nothing replaces it; the headline is per km of corridor ground (analysis/ecoregion_bootstrap.py --corridor)",
    )
    main(sys.argv[1:] or [wc.OUT / "returned"])
