"""Part 2 in one command: submit every Earth Engine job for the statewide sample and the spill zones, spring by spring,
inside a compute budget, and keep a log of every job (analysis plan v1.5, Section 5.6).

For each spring it submits, as table exports to the Drive folder --drive-folder (Earth Engine finds a Drive folder by
name anywhere in Drive, so keep exactly one folder with this name, in projects/outputs):
  - the sample's image-by-image values on the 20 m grid (corridor zones),
  - the spill zones' image-by-image values on the 10 m grid,
  - Landsat surface temperature for both (30 m),
  - the spring drought index for both;
and once, the fixed values (terrain, drainage, soil, water share) for both.
Jobs already in the log as submitted or done are not submitted again, so the command can be rerun after a stop.
Land cover (D46): by default every image uses the previous year's Annual NLCD map (landcover) and every zone the map
from before its pipeline was cut or its spill (lc_before, before_years.py); those jobs are named annual_lc_<name>.
--land-cover nlcd2021 measures as before D46 (NLCD 2021 for every spring) under the old names.

The budget guard: before each spring, it adds up this calendar month's batch compute (from Earth Engine's own task
records) plus the estimated cost of the spring's jobs, and stops if that would pass --budget. The quota resets on the
first of the month (Pacific time), so rerun it then to continue. Online use (the Code Editor, interactive checks) also
counts against the quota but is not listed, so keep a margin.

Usage:
  python run_springs.py --sample <asset folder> --spills <asset folder> --springs 2025 2024 ... [--budget 140]
  python run_springs.py --spills <asset folder> --spills-only --springs 2018 ... 2026   (spill zones only, e.g. D37)
  python run_springs.py --status        (refresh the log: state and EECU-hours of every job)
"""

import argparse
import csv
import datetime as dt
import sys
from pathlib import Path

import ee

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import before_years  # noqa: E402
import part2  # noqa: E402
from common.config import DRIVE_FOLDER, EE_ASSETS, EE_PROJECT, JOBS_LOG  # noqa: E402
from run_part2 import columns, region_geometry  # noqa: E402

LOG = JOBS_LOG
FIELDS = ["name", "task_id", "spring", "measure", "zones", "submitted", "state", "eecu_hours"]
# EECU-hours per spring, measured on spring 2025 (Oct 7): sample_v1 15.8, spills_v1 at 10 m 13.0, temperature 3.8
EST = {"sample_per_image": 16.0, "spills_per_image": 13.0, "lst": 3.8, "drought": 0.1, "fixed": 0.9}


def read_log():
    if not LOG.exists():
        return {}
    with LOG.open(newline="", encoding="utf-8") as fh:
        return {r["name"]: r for r in csv.DictReader(fh)}


def write_log(rows):
    with LOG.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(sorted(rows.values(), key=lambda r: r["submitted"]))


def month_used_hours() -> float:
    start = dt.date.today().replace(day=1).isoformat()
    return sum(
        float(op.get("metadata", {}).get("batchEecuUsageSeconds", 0)) / 3600
        for op in ee.data.listOperations()
        if op.get("metadata", {}).get("createTime", "") >= start
    )


def zones_of(folder):
    return part2.zones_from(folder)[0]


def export(rows, name, fc, selectors, spring, measure, zones_name, folder):
    """Start one table export to the Drive folder and log it in jobs_log.csv. A job already logged under the same name
    is skipped unless it failed or was cancelled, so every run script can be rerun safely."""
    if name in rows and rows[name]["state"] not in ("FAILED", "CANCELLED"):
        print(f"  {name}: already {rows[name]['state'].lower()}, skipped")
        return
    task = ee.batch.Export.table.toDrive(
        collection=fc, description=name, folder=folder, fileNamePrefix=name, fileFormat="CSV", selectors=selectors
    )
    task.start()
    rows[name] = {
        "name": name,
        "task_id": task.id,
        "spring": spring,
        "measure": measure,
        "zones": zones_name,
        "submitted": dt.datetime.now().isoformat(timespec="seconds"),
        "state": "SUBMITTED",
        "eecu_hours": "",
    }
    write_log(rows)
    print(f"  submitted {name}", flush=True)


def submit(rows, name, fc, mode, spring, measure, zones_name, folder):
    export(rows, name, fc, columns(mode, before=True), spring, measure, zones_name, folder)


def before_of(zones_name: str):
    """The zones' map years from before (D46), or None when measuring with NLCD 2021."""
    return before_years.load(zones_name) if part2.LAND_COVER == "annual" else None


def refresh(rows):
    """Bring every logged job's state and compute up to date from Earth Engine's task records."""
    ops = {op["name"].rsplit("/", 1)[-1]: op for op in ee.data.listOperations()}
    for r in rows.values():
        op = ops.get(r["task_id"])
        if op:
            m = op.get("metadata", {})
            r["state"] = m.get("state", r["state"])
            r["eecu_hours"] = f"{float(m.get('batchEecuUsageSeconds', 0)) / 3600:.2f}"
    write_log(rows)
    return rows


def status():
    rows = refresh(read_log())
    done = [r for r in rows.values() if r["eecu_hours"]]
    for r in sorted(rows.values(), key=lambda r: r["submitted"]):
        print(f"{r['name']:58} {r['state']:10} {r['eecu_hours'] or '-':>7} EECU-h")
    print(
        f"total so far: {sum(float(r['eecu_hours']) for r in done):,.1f} EECU-hours; this month (all tasks): "
        f"{month_used_hours():,.1f} (quota: Community tier 150, Contributor tier 1,000)"
    )


def main(a):
    rows = refresh(read_log()) if LOG.exists() else {}
    part2.LAND_COVER = a.land_cover
    lc = part2.job_prefix()
    texas = region_geometry("Texas")
    box = texas.bounds(100)
    if a.spills_only:  # e.g. re-matched spills (plan D37): their fixed values and image-by-image values only
        spills, p_name = zones_of(a.spills), Path(a.spills).name
        submit(
            rows,
            f"{p_name}_fixed",
            part2.fixed_values(spills, None, None, None),
            "fixed",
            "",
            "fixed",
            p_name,
            a.drive_folder,
        )
        for spring in a.springs:
            used = month_used_hours()
            if used + EST["spills_per_image"] > a.budget:
                print(f"spring {spring}: stopping at {used:,.1f} EECU-hours (budget {a.budget:,.0f})")
                break
            part2.SCALE = 10
            submit(
                rows,
                f"{lc}{p_name}_per_image_{spring}_10m",
                part2.per_image_values(spills, box, spring, None, before=before_of(p_name)),
                "per_image",
                spring,
                "per_image",
                p_name,
                a.drive_folder,
            )
        print(f"log: {LOG}")
        return
    sample = zones_of(a.sample)
    s_name = Path(a.sample).name
    if a.sample_only:
        spills, p_name, both, fixed_name = None, "", sample, f"{s_name}_fixed"
    else:
        spills, p_name = zones_of(a.spills), Path(a.spills).name
        both, fixed_name = sample.merge(spills), f"{s_name}_and_{p_name}_fixed"

    if fixed_name not in rows or rows[fixed_name]["state"] in ("FAILED", "CANCELLED"):
        submit(
            rows,
            fixed_name,
            part2.fixed_values(both, None, None, None),
            "fixed",
            "",
            "fixed",
            fixed_name.removesuffix("_fixed"),
            a.drive_folder,
        )

    def pending_hours():
        """Estimated cost of jobs in the log that have not finished yet (their compute isn't counted by Earth Engine yet)."""
        est = {"per_image": None, "lst": EST["lst"], "drought": EST["drought"], "fixed": EST["fixed"]}
        total = 0.0
        for r in rows.values():
            if r["state"] in ("SUBMITTED", "PENDING", "READY", "RUNNING"):
                total += (
                    (EST["sample_per_image"] if r["zones"] == s_name else EST["spills_per_image"])
                    if r["measure"] == "per_image"
                    else est.get(r["measure"], 1.0)
                )
        return total

    if a.sample_only:  # e.g. the coverage supplement: image-by-image values only, no spills, temperature or drought
        for spring in a.springs:
            used = month_used_hours() + pending_hours()
            if used + EST["sample_per_image"] > a.budget:
                print(f"spring {spring}: stopping at {used:,.1f} EECU-hours (budget {a.budget:,.0f})")
                break
            part2.SCALE, part2.TILE_SCALE = 20, 1
            submit(
                rows,
                f"{lc}{s_name}_per_image_{spring}",
                part2.per_image_values(sample, box, spring, None, before=before_of(s_name)),
                "per_image",
                spring,
                "per_image",
                s_name,
                a.drive_folder,
            )
        print(f"log: {LOG}")
        return
    for spring in a.springs:
        need = EST["sample_per_image"] + EST["spills_per_image"] + EST["lst"] + EST["drought"]
        used = month_used_hours() + pending_hours()
        if used + need > a.budget:
            print(
                f"spring {spring}: stopping. This month's batch use is {used:,.1f} EECU-hours; this spring needs about "
                f"{need:,.0f}, which would pass the budget of {a.budget:,.0f}. Rerun after the quota resets on the 1st."
            )
            break
        print(f"spring {spring} (this month, spent plus queued: {used:,.1f} EECU-hours):")
        part2.SCALE, part2.TILE_SCALE = 20, 1
        submit(
            rows,
            f"{lc}{s_name}_per_image_{spring}",
            part2.per_image_values(sample, box, spring, None, before=before_of(s_name)),
            "per_image",
            spring,
            "per_image",
            s_name,
            a.drive_folder,
        )
        part2.SCALE = 10
        submit(
            rows,
            f"{lc}{p_name}_per_image_{spring}_10m",
            part2.per_image_values(spills, box, spring, None, before=before_of(p_name)),
            "per_image",
            spring,
            "per_image",
            p_name,
            a.drive_folder,
        )
        part2.SCALE = 20
        both_before = None if lc == "" else {**before_of(s_name), **before_of(p_name)}
        submit(
            rows,
            f"{lc}{s_name}_and_{p_name}_lst_{spring}",
            part2.lst_values(both, box, spring, None, before=both_before),
            "lst",
            spring,
            "lst",
            f"{s_name}_and_{p_name}",
            a.drive_folder,
        )
        submit(
            rows,
            f"{s_name}_and_{p_name}_drought_{spring}",
            part2.drought_values(both, box, spring),
            "drought",
            spring,
            "drought",
            f"{s_name}_and_{p_name}",
            a.drive_folder,
        )
    print(f"log: {LOG}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sample", help=f"asset folder of the sample's rings, e.g. {EE_ASSETS}/sample_v1")
    ap.add_argument("--spills", help="asset folder of the spill zones")
    ap.add_argument("--springs", nargs="+", type=int, default=[2025, 2024, 2023, 2022, 2021, 2020, 2019, 2018, 2026])
    ap.add_argument("--budget", type=float, default=140, help="EECU-hours this month not to pass (Community tier: 150)")
    ap.add_argument("--drive-folder", default=DRIVE_FOLDER)
    ap.add_argument("--project", default=EE_PROJECT)
    ap.add_argument("--status", action="store_true", help="refresh the job log and stop")
    ap.add_argument(
        "--land-cover",
        choices=["annual", "nlcd2021"],
        default="annual",
        help="Annual NLCD by year and from before (D46), or NLCD 2021 for every spring",
    )
    ap.add_argument(
        "--sample-only",
        action="store_true",
        help="only the sample's image-by-image values and fixed values (e.g. the coverage supplement)",
    )
    ap.add_argument(
        "--spills-only",
        action="store_true",
        help="only the spill zones' fixed values and image-by-image values at 10 m (e.g. re-matched spills)",
    )
    a = ap.parse_args()
    ee.Initialize(project=a.project)
    if a.status:
        status()
    elif not ((a.spills and a.spills_only) or (a.sample and (a.spills or a.sample_only))):
        ap.error("--sample and --spills (or --sample-only, or --spills with --spills-only) are needed to submit jobs")
    else:
        main(a)
