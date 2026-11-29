"""Where the project's files are, and the settings every script shares.

Every script finds the project folder (the `projects` folder with data/ and outputs/ in it) here, in this order:
  1. the environment variable GEOG392_PROJECT, if it is set (handy in Colab or for one session);
  2. your saved setting, made once with:   python -m common.config --set "D:\\my copy\\projects"
     (saved in your user folder, ~/.geog392/project_folder.txt, so it never syncs to anyone else);
  3. otherwise the folder that holds this repository (in the team's Drive the repository sits inside `projects`).
To see which folder is in use and whether it looks right:   python -m common.config
In Colab, before importing any project code:
    import os; os.environ["GEOG392_PROJECT"] = "/content/drive/MyDrive/projects"
"""

import os
import sys
from pathlib import Path

DEFAULT = Path(__file__).resolve().parents[2]  # the folder that holds this repository
SAVED = Path.home() / ".geog392" / "project_folder.txt"


def project_folder() -> tuple[Path, str]:
    """The project folder, and where the setting came from."""
    env = os.environ.get("GEOG392_PROJECT", "").strip().strip('"')
    if env:
        return Path(env).expanduser(), "the GEOG392_PROJECT environment variable"
    try:
        saved = SAVED.read_text(encoding="utf-8").strip().strip('"')
    except OSError:
        saved = ""
    if saved:
        return Path(saved).expanduser(), f"your saved setting ({SAVED})"
    return DEFAULT, "the default (the folder that holds this repository)"


P, SOURCE = project_folder()
R = P / "outputs" / "results"  # analysis results, one folder per step
Z = P / "outputs" / "zones"  # zones, samples and their upload tables
S = Z / "statewide"  # the statewide zones (one GeoPackage per ecoregion), stations, spills
STATS = P / "outputs" / "geog392_zone_stats"  # the Earth Engine exports, as collected from Drive
AGENT = P / "outputs" / "agent"  # the tables the agents and the dashboard read
PUBLISH = P / "outputs" / "publish"  # publishable layers, metadata and the STAC catalog (publish/)
ECOREGIONS = P / "data" / "statewide" / "ecoregions_epa_l3_texas.gpkg"

# While the team's blind photo check runs, the spill results live outside the shared project folder, in the lead's
# sealed folder (python -m common.seal --seal / --unseal). The spill scripts read and write wherever they are now.
SEALED = Path(os.environ.get("GEOG392_SEALED", str(P.parent / "sealed until photo check")))
SPILL_R = SEALED / "results" if SEALED.is_dir() else R
SPILL_AGENT = SEALED / "agent" if SEALED.is_dir() else AGENT
if SEALED.is_dir():  # say so: a leftover folder would otherwise send every spill script there without a word
    print(f"note: spill results are read and written in the sealed folder {SEALED}", file=sys.stderr)

SAMPLE = Z / "sample_v1"  # the main sample (draw_sample.py)
SUPPLEMENT = Z / "sample_v2_supplement"  # the coverage supplement (draw_supplement.py)
CORRIDOR = R / "corridor_sample_v1_9springs_pooled"  # corridor.py on the main sample, nine springs
CORRIDOR_SUPPLEMENT = R / "corridor_supplement_9springs"  # corridor.py on the supplement, nine springs

CODE = Path(__file__).resolve().parents[1]  # this repository
JOBS_LOG = CODE / "extract" / "jobs_log.csv"  # every Earth Engine job submitted (kept out of git)

EE_PROJECT = os.environ.get("GEOG392_EE_PROJECT", "research-476723")  # the Google Cloud project for Earth Engine
EE_ASSETS = f"projects/{EE_PROJECT}/assets/geog392"
DRIVE_FOLDER = "geog392_zone_stats"  # Drive folder for table exports (keep exactly one with this name)
ARCPY_PYTHON = Path(
    os.environ.get("ARCPY_PYTHON", "C:/Program Files/ArcGIS/Pro/bin/Python/envs/arcgispro-py3/python.exe")
)

HOW_TO_SET = (
    '  Set it once with:  python -m common.config --set "<your projects folder>"\n'
    "  (run from the code folder), or set the GEOG392_PROJECT environment variable."
)

if not P.is_dir() and "pytest" not in sys.modules and __name__ != "__main__":
    print(
        f"Note: the project folder {P} (from {SOURCE}) was not found on this computer, so data and outputs can't be "
        f"read or written.\n{HOW_TO_SET}",
        file=sys.stderr,
    )


def retired(script: str, why: str, instead: str) -> None:
    """Stop an October program before it writes old material back into the shared folder (FIX_PLAN DA14, Nov 14,
    2026). Call it first under `if __name__ == "__main__":`. To run the program anyway, on purpose, set the
    environment variable GEOG392_RUN_RETIRED=1; it then prints a note and carries on."""
    if os.environ.get("GEOG392_RUN_RETIRED") == "1":
        print(f"Note: {script} is retired ({why}) Running because GEOG392_RUN_RETIRED=1.", file=sys.stderr)
        return
    raise SystemExit(
        f"RETIRED: {script} is not run any more. {why}\n  Use instead: {instead}\n"
        f"  To run it anyway, on purpose, set GEOG392_RUN_RETIRED=1 first."
    )


def describe() -> str:
    looks = [(name, (P / name).is_dir()) for name in ("data", "outputs")]
    lines = [
        f"Project folder: {P}",
        f"  from {SOURCE}",
        f"  exists: {'yes' if P.is_dir() else 'NO'}; "
        + ", ".join(f"{n}/ {'found' if ok else 'missing'}" for n, ok in looks),
    ]
    if not (P.is_dir() and all(ok for _, ok in looks)):
        lines.append("This doesn't look like the project folder (it should hold data/ and outputs/).\n" + HOW_TO_SET)
    return "\n".join(lines)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Show or set the project folder the scripts use.")
    ap.add_argument("--set", metavar="FOLDER", help="save this folder as your project folder")
    ap.add_argument("--clear", action="store_true", help="forget your saved folder (back to the default)")
    a = ap.parse_args()
    if a.set:
        folder = Path(a.set.strip().strip('"')).expanduser().resolve()
        SAVED.parent.mkdir(parents=True, exist_ok=True)
        SAVED.write_text(str(folder), encoding="utf-8")
        print(f"Saved {folder} in {SAVED}.")
        P, SOURCE = project_folder()
    elif a.clear:
        SAVED.unlink(missing_ok=True)
        print(f"Removed {SAVED}.")
        P, SOURCE = project_folder()
    print(describe())
    if os.environ.get("GEOG392_PROJECT") and (a.set or a.clear):
        print("Note: GEOG392_PROJECT is set in this session, and it wins over the saved setting.")
