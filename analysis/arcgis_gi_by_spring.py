"""Getis-Ord Gi* hot spot analysis of one corridor variable in each spring, with ArcGIS Pro. Writes each segment's
z-score and bin per spring to gi_by_spring.csv and prints a JSON summary as the last line.

Runs only with ArcGIS Pro's Python (arcgispro-py3); analysis/hot_spots_by_spring.py prepares the input and reads the
result. (Emerging Hot Spot Analysis would be the usual tool, but its space-time cube needs at least 10 time steps,
and the sample has nine springs.)

The census mode does use it: the census has 19 springs. It builds a space-time cube of the 10 km hexagons (one value
per hexagon and spring, from hot_spots_by_spring.py --census) and runs Emerging Hot Spot Analysis, Change Point
Detection and, on the 2018-2026 hexagons, Cluster and Outlier Analysis (Local Moran's I), with the settings fixed in
the plan on Oct 21. Writes CSVs and space_time.gdb to the out folder.

Usage: python arcgis_gi_by_spring.py <in.gpkg> <layer> <field> <out folder> [neighbors]
       python arcgis_gi_by_spring.py census <in.gpkg> <out folder>
"""

import csv
import json
import os
import sys

import arcpy

NEIGHBORS = 6  # census mode: about one ring of 10 km hexagons
# Local Moran's p-values come from permutations, so 499 cannot go below 0.002, and the false discovery rate correction
# across 6,040 hexagons then passes none (Oct 21 run); 9,999 permutations reach 0.0001
PERMUTATIONS = "9999"
RUNS = [
    ("main", "INDIVIDUAL_TIME_STEP", None),  # each spring against that spring's own statewide values
    ("entire_cube", "ENTIRE_CUBE", None),  # check: against all springs at once
    ("landsat_only", "INDIVIDUAL_TIME_STEP", 2017),
]  # check: 2008-2017, one satellite family (10 time steps)


def write_csv(path, header, rows):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def cube_bins(cube, var, years):
    """Per hexagon and spring, the values of the cube variables whose names end in var (bins, change point flags)."""
    import netCDF4
    import numpy as np

    ds = netCDF4.Dataset(cube)
    t = ds.variables["time"]
    stamps = [d.year for d in netCDF4.num2date(t[:], t.units)]
    # each step is stamped with the start of its year-long interval (2007-04-01 to 2008-04-01 holds spring 2008)
    assert stamps in (list(years), [y - 1 for y in years]), (
        f"cube time steps {stamps} are not the springs {list(years)}"
    )
    ids = np.asarray(ds.variables["HEX_ID"][:])
    out = {
        k: np.ma.filled(np.ma.asarray(ds.variables[k][:], dtype=float), np.nan) for k in ds.variables if k.endswith(var)
    }
    ds.close()
    return [
        (int(ids[t, i]), years[t]) + tuple(None if np.isnan(v[t, i]) else float(v[t, i]) for v in out.values())
        for t in range(len(years))
        for i in range(ids.shape[1])
    ], list(out)


def census(src, out_dir):
    arcpy.env.overwriteOutput = True
    arcpy.env.randomGenerator = "1 MERSENNE_TWISTER"  # the same permutations every run
    gdb = os.path.join(out_dir, "space_time.gdb")
    if not arcpy.Exists(gdb):
        arcpy.management.CreateFileGDB(out_dir, "space_time.gdb")
    feats = os.path.join(src, "main.hex_springs")
    all_years = sorted({int(y) for (y,) in arcpy.da.SearchCursor(feats, ["year"])})
    var = "PCT_LESS_NONE_SPATIAL_NEIGHBORS"
    info = {"neighbors": NEIGHBORS, "runs": {}}
    for name, window, last in RUNS:
        years = [y for y in all_years if last is None or y <= last]
        cube = os.path.join(out_dir, f"cube_{'all' if last is None else 'landsat'}.nc")
        if name != "entire_cube":  # entire_cube reuses the main cube
            lyr = arcpy.management.MakeFeatureLayer(feats, f"hex_{name}", None if last is None else f"year <= {last}")
            arcpy.stpm.CreateSpaceTimeCubeDefinedLocations(
                in_features=lyr,
                output_cube=cube,
                location_id="hex_id",
                temporal_aggregation="NO_TEMPORAL_AGGREGATION",
                time_field="spring",
                time_step_interval="1 Years",
                time_step_alignment="END_TIME",
                variables=[["pct_less", "SPATIAL_NEIGHBORS"]],
            )  # no bin is empty: every hexagon has all its springs
        out = os.path.join(gdb, f"emerging_{name}")
        arcpy.stpm.EmergingHotSpotAnalysis(
            in_cube=cube,
            analysis_variable=var,
            output_features=out,
            neighborhood_time_step=1,
            conceptualization_of_spatial_relationships="K_NEAREST_NEIGHBORS",
            number_of_neighbors=NEIGHBORS,
            define_global_window=window,
        )
        fields = ["HEX_ID", "PATTERN", "CATEGORY", "PERC_HOT", "PERC_COLD", "TREND_Z", "TREND_P"]
        rows = list(arcpy.da.SearchCursor(out, fields))
        write_csv(os.path.join(out_dir, f"emerging_{name}.csv"), [f.lower() for f in fields], rows)
        bins, names = cube_bins(cube, "EMERGING_" + var + "_HS_BIN", years)
        write_csv(os.path.join(out_dir, f"emerging_{name}_bins.csv"), ["hex_id", "year", "hs_bin"], bins)
        patterns = {}
        for r in rows:
            patterns[r[1]] = patterns.get(r[1], 0) + 1
        info["runs"][name] = {"window": window, "years": [years[0], years[-1]], "patterns": patterns}
        if name == "main":
            cp = os.path.join(gdb, "change_points")
            arcpy.stpm.ChangePointDetection(
                in_cube=cube, analysis_variable=var, output_features=cp, change_type="MEAN", method="AUTO_DETECT"
            )
            rows = list(arcpy.da.SearchCursor(cp, ["HEX_ID", "NUM_CHPT", "FIRST_CHPT", "LAST_CHPT"]))
            write_csv(
                os.path.join(out_dir, "change_points.csv"), ["hex_id", "num_chpt", "first_chpt", "last_chpt"], rows
            )
            flags, _ = cube_bins(cube, "CPD_" + var + "_ISCP", years)
            write_csv(os.path.join(out_dir, "change_points_bins.csv"), ["hex_id", "year", "is_change_point"], flags)
            per_year = {}
            for _, y, f in flags:
                per_year[y] = per_year.get(y, 0) + int(bool(f))
            info["change_points_per_year"] = per_year

    co = os.path.join(gdb, "clusters_outliers")
    arcpy.stats.ClustersOutliers(
        os.path.join(src, "main.hexagons"),
        "pct_less",
        co,
        "K_NEAREST_NEIGHBORS",
        "EUCLIDEAN_DISTANCE",
        "ROW",
        None,
        None,
        "APPLY_FDR",
        PERMUTATIONS,
        NEIGHBORS,
    )
    ids = {oid: h for oid, h in arcpy.da.SearchCursor(os.path.join(src, "main.hexagons"), ["OID@", "hex_id"])}
    rows = [
        (ids[s], i, z, p, t or "")
        for s, i, z, p, t in arcpy.da.SearchCursor(co, ["SOURCE_ID", "LMiIndex", "LMiZScore", "LMiPValue", "COType"])
    ]
    write_csv(os.path.join(out_dir, "clusters_outliers.csv"), ["hex_id", "local_moran_i", "z", "p", "type"], rows)
    types = {}
    for r in rows:
        types[r[4] or "not significant"] = types.get(r[4] or "not significant", 0) + 1
    info["clusters_outliers"] = types
    print(json.dumps(info))


if len(sys.argv) > 1 and sys.argv[1] == "census":
    census(*sys.argv[2:4])
    sys.exit()

src, layer, field, out_dir = sys.argv[1:5]
neighbors = int(sys.argv[5]) if len(sys.argv) > 5 else 8
arcpy.env.overwriteOutput = True
gdb = os.path.join(out_dir, "gi_by_spring.gdb")
if not arcpy.Exists(gdb):
    arcpy.management.CreateFileGDB(out_dir, "gi_by_spring.gdb")
points = os.path.join(gdb, "segment_springs")
arcpy.conversion.ExportFeatures(os.path.join(src, f"main.{layer}"), points)
years = sorted({int(y) for (y,) in arcpy.da.SearchCursor(points, ["year"])})

rows, bins = [], {}
for year in years:
    one = os.path.join(gdb, f"springs_{year}")
    arcpy.analysis.Select(points, one, f"year = {year}")
    out = os.path.join(gdb, f"gi_{year}")
    # each segment against its nearest neighbors, with the false discovery rate correction
    arcpy.stats.HotSpots(
        one, field, out, "K_NEAREST_NEIGHBORS", "EUCLIDEAN_DISTANCE", "NONE", None, None, None, "APPLY_FDR", neighbors
    )
    count = {}
    ids = {oid: sid for oid, sid in arcpy.da.SearchCursor(one, ["OID@", "segment_id"])}
    with arcpy.da.SearchCursor(
        out, ["SOURCE_ID", "GiZScore", "Gi_Bin"]
    ) as cursor:  # the output keeps only the input's ID
        for source, z, b in cursor:
            rows.append((ids[source], year, z, int(b)))
            count[int(b)] = count.get(int(b), 0) + 1
    bins[year] = count

with open(os.path.join(out_dir, "gi_by_spring.csv"), "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["segment_id", "year", "gi_z", "gi_bin"])
    w.writerows(rows)
print(json.dumps({"years": years, "neighbors": neighbors, "bins": bins}))
