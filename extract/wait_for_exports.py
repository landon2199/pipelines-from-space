"""Wait for Earth Engine exports to finish and sync from Drive, then (optionally) run the analysis that needs them.

Watches every job in jobs_log.csv whose name starts with one of the given prefixes. It is done when each job has
finished in Earth Engine and each finished job's CSV is in the stats folder with a size that has stopped changing
(Drive for desktop syncs large files in pieces). If any job failed or was cancelled, it says which and does not run
the command, so an analysis never starts on missing springs. Jobs cancelled on purpose (cancel_jobs.py) can be
left out with --skip-cancelled.

Usage:
  python wait_for_exports.py spills_2010_landsat
  python wait_for_exports.py sample_v1_pixels sample_v1_comparison_composite --then python ../analysis/pixel_pilot.py
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

import ee

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.config import EE_PROJECT, STATS  # noqa: E402
from run_springs import read_log, refresh  # noqa: E402

FINISHED, BROKEN = ("SUCCEEDED", "COMPLETED"), ("FAILED", "CANCELLED")


def main(a):
    ee.Initialize(project=EE_PROJECT)
    deadline, last = time.time() + a.hours * 3600, None
    while time.time() < deadline:
        rows = {
            n: r
            for n, r in refresh(read_log()).items()
            if n.startswith(tuple(a.prefixes)) and not (a.skip_cancelled and r["state"] == "CANCELLED")
        }
        if not rows:
            raise SystemExit(f"no jobs in the log start with {a.prefixes}")
        states = {n: r["state"] for n, r in rows.items()}
        done = sorted(n for n, s in states.items() if s in FINISHED)
        sizes = tuple((STATS / f"{n}.csv").stat().st_size if (STATS / f"{n}.csv").exists() else -1 for n in done)
        synced = sum(s >= 0 for s in sizes)
        counts = {s: list(states.values()).count(s) for s in sorted(set(states.values()))}
        print(time.strftime("%H:%M"), counts, f"synced {synced}/{len(done)}", flush=True)
        if all(s in FINISHED + BROKEN for s in states.values()) and -1 not in sizes and sizes == last:
            failed = sorted(n for n, s in states.items() if s in BROKEN)
            eecu = sum(float(rows[n]["eecu_hours"] or 0) for n in done)
            print(f"all finished and synced: {len(done)} jobs, {eecu:,.1f} EECU-hours", flush=True)
            if failed:
                raise SystemExit(f"{len(failed)} job(s) failed or were cancelled, so nothing was run: {failed}")
            if a.then:
                print("running:", " ".join(a.then), flush=True)
                sys.exit(subprocess.call(a.then))
            return
        last = sizes if all(s in FINISHED + BROKEN for s in states.values()) else None
        time.sleep(a.every * 60)
    raise SystemExit(f"gave up after {a.hours} hours")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("prefixes", nargs="+", help="job name prefixes to wait for")
    ap.add_argument("--then", nargs=argparse.REMAINDER, help="command to run when everything has finished and synced")
    ap.add_argument("--skip-cancelled", action="store_true", help="leave out jobs cancelled on purpose")
    ap.add_argument("--every", type=float, default=5, help="minutes between checks")
    ap.add_argument("--hours", type=float, default=14, help="give up after this many hours")
    main(ap.parse_args())
