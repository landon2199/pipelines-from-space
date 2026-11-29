"""The GIS Day talk's hot spot counts (444 hot, 141 cold of 6,039 hexagons; 6 and 10 neighbour checks; the three
largest hot regions) come out of analysis/hexagon_hot_spots.py run on the public release data alone."""

import subprocess
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]


def test_talk_hot_spot_counts(tmp_path):
    r = subprocess.run(
        [
            sys.executable,
            str(CODE / "analysis" / "hexagon_hot_spots.py"),
            "--check",
            "--no-figure",
            "--out",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stdout + r.stderr
    import pandas as pd

    s = pd.read_csv(tmp_path / "summary.csv")
    tie_free = s[s["table"] == "tie-free"].set_index("key")
    # distance-band neighborhoods have no ties, so these do not depend on coordinate rounding
    assert (tie_free.loc["ring 1", "hot"], tie_free.loc["ring 1", "cold"]) == (319, 77)
    assert (tie_free.loc["rings 1-2", "hot"], tie_free.loc["rings 1-2", "cold"]) == (686, 292)
