"""Cancel queued Earth Engine exports by name, from jobs_log.csv.

Only jobs still waiting (PENDING / READY) are cancelled; running and finished jobs are left alone unless --running
is given. Without --yes it only lists what it would cancel. A cancelled job can be submitted again later: the run
scripts resubmit any job whose last state is CANCELLED.

Usage:
  python cancel_jobs.py "landsat_wall_20(1[89]|2[0-6])$"          # list the pending Landsat maps for 2018-2026
  python cancel_jobs.py "landsat_wall_20(1[89]|2[0-6])$" --yes    # cancel them
"""

import argparse
import re
import sys
from pathlib import Path

import ee

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.config import EE_PROJECT  # noqa: E402
from run_springs import read_log, refresh  # noqa: E402

WAITING = ("PENDING", "READY")


def main(a):
    ee.Initialize(project=EE_PROJECT)
    rows = refresh(read_log())
    states = WAITING + (("RUNNING",) if a.running else ())
    pick = sorted(
        (n for n, r in rows.items() if re.search(a.pattern, n) and r["state"] in states),
        key=lambda n: rows[n]["submitted"],
    )
    for n in pick:
        print(f"{n:58s} {rows[n]['state']}")
    print(f"{len(pick)} job(s) match {a.pattern!r} in states {states}")
    if not a.yes or not pick:
        print("nothing cancelled" + ("" if a.yes else " (add --yes to cancel)"))
        return
    for n in pick:
        ee.data.cancelOperation(f"projects/{EE_PROJECT}/operations/{rows[n]['task_id']}")
    refresh(rows)
    print(f"cancelled {len(pick)} job(s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("pattern", help="regular expression matched against the job name")
    ap.add_argument("--running", action="store_true", help="also cancel jobs that are already running")
    ap.add_argument("--yes", action="store_true", help="cancel; without it the jobs are only listed")
    main(ap.parse_args())
