"""Seal or unseal the spill results, so the team's photo check stays blind.

Group B looks at aerial photos of reported spills and look-alike spots without knowing which is which, and before
seeing what the satellites found. Google Drive can't hide a subfolder of a shared folder, so while the check runs the
spill results are moved out of the shared project folder into the lead's sealed folder next to it
(`<projects>/../sealed until photo check`, set GEOG392_SEALED to put it elsewhere). common/config.py then points every
spill script there (SPILL_R, SPILL_AGENT), so nothing else changes. A note in outputs/results says what is sealed.

  python -m common.seal            show what is sealed and where
  python -m common.seal --seal     move the spill results out of the shared folder
  python -m common.seal --unseal   move them back after the photo check
"""

import argparse
import shutil
import sys

from common.config import AGENT, R, SEALED

RESULT_FOLDERS = [
    "spills_9springs",
    "spills_9springs_relaxed",
    "spills_landsat_2010",
    "spill_detection",
    "spill_series",
    "spill_timing",
    "spill_synth",
    "spill_model",
    "spill_robustness",
    "spill_svi",
    "emit_spectra",
    "strip_diagram/_raw_do_not_open",
]
AGENT_FILES = ["spill_effects.parquet", "spill_baci.parquet", "spill_springs.parquet", "spill_summary.parquet"]
NOTE = R / "SPILL RESULTS ARE SEALED.txt"
NOTE_TEXT = (
    "The spill results (each spill's before-and-after numbers and the satellite flags) are kept out of the shared "
    "folder until Group B's blind photo check is done, so the check isn't influenced by what the satellites "
    "found. They come back here afterwards.\n"
)


def pairs():
    for name in RESULT_FOLDERS:
        yield R / name, SEALED / "results" / name
    for name in AGENT_FILES:
        yield AGENT / name, SEALED / "agent" / name


def move(src, dst):
    if not src.exists():
        return False
    if dst.exists():
        raise SystemExit(f"both {src} and {dst} exist; sort that out by hand before sealing or unsealing")
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(src), str(dst))
    print(f"  {src}  ->  {dst}")
    return True


def main(a):
    if a.seal:
        moved = sum(move(src, dst) for src, dst in pairs())
        NOTE.write_text(NOTE_TEXT, encoding="utf-8")
        print(f"sealed {moved} item(s) in {SEALED}")
    elif a.unseal:
        moved = sum(move(dst, src) for src, dst in pairs())
        NOTE.unlink(missing_ok=True)
        for d in sorted((p for p in SEALED.rglob("*") if p.is_dir()), key=lambda p: -len(p.parts)):
            if not any(d.iterdir()):
                d.rmdir()
        if SEALED.is_dir() and not any(SEALED.iterdir()):
            SEALED.rmdir()
        print(f"unsealed {moved} item(s); spill scripts use {R} again")
    else:
        inside = [str(dst) for _, dst in pairs() if dst.exists()]
        shared = [str(src) for src, _ in pairs() if src.exists()]
        print(f"sealed folder: {SEALED} ({'exists' if SEALED.is_dir() else 'not made yet'})")
        print(f"  sealed: {len(inside)} item(s)" + "".join(f"\n    {x}" for x in inside))
        print(f"  still in the shared folder: {len(shared)} item(s)" + "".join(f"\n    {x}" for x in shared))
        sys.exit(1 if shared and SEALED.is_dir() else 0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--seal", action="store_true")
    g.add_argument("--unseal", action="store_true")
    main(ap.parse_args())
