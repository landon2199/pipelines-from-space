"""The public files in release-data/ are the ones documented (SHA-256 in release-data/README.md), they hold the
headline numbers the README quotes, and the front-page figures can be drawn from them alone."""

import hashlib
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd

CODE = Path(__file__).resolve().parents[1]
DATA = CODE / "release-data"


def test_checksums_match_readme():
    listed = dict(
        (name, digest)
        for digest, name in re.findall(r"^([0-9a-f]{64})  (\S+)$", (DATA / "README.md").read_text("utf-8"), re.M)
    )
    files = sorted(p.name for p in DATA.iterdir() if p.suffix in (".csv", ".geojson"))
    assert sorted(listed) == files
    for name in files:
        assert hashlib.sha256((DATA / name).read_bytes()).hexdigest() == listed[name], name


def test_headline_numbers():
    h = pd.read_csv(DATA / "headline_table.csv").iloc[0]
    assert (round(h["pct_less"], 2), round(h["pct_lo95"], 2), round(h["pct_hi95"], 2)) == (1.76, 1.61, 1.94)
    assert int(h["segments"]) == 292_989
    s = pd.read_csv(DATA / "by_spring_table.csv")
    assert len(s) == 19 and (s["gap_ndvi_per_km_corridor_ground"] < 0).all()  # less green in every spring


def test_readme_figures_draw(tmp_path):
    subprocess.run(
        [sys.executable, str(CODE / "publish" / "charts" / "readme_figures.py"), "--out", str(tmp_path)], check=True
    )
    assert {p.name for p in tmp_path.glob("*.png")} == {"hero_map.png", "every_spring.png", "ecoregions.png"}
