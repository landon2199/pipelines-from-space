"""The one export-and-log helper every Earth Engine run script uses (extract/run_springs.export), checked with a stand-in
for Earth Engine: nothing is sent anywhere, and the job log goes to a temporary file."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "extract"))
run_springs = pytest.importorskip("run_springs")


class FakeTask:
    started = []

    def __init__(self, **kw):
        self.kw, self.id = kw, f"task-{len(FakeTask.started) + 1}"

    def start(self):
        FakeTask.started.append(self.kw)


class FakeEE:
    class batch:
        class Export:
            class table:
                toDrive = FakeTask


def test_export_logs_skips_and_retries(monkeypatch, tmp_path):
    monkeypatch.setattr(run_springs, "ee", FakeEE)
    monkeypatch.setattr(run_springs, "LOG", tmp_path / "jobs_log.csv")
    FakeTask.started = []
    rows = {}
    run_springs.export(rows, "x_2020", "fc", ["zone_id", "NDVI_mean"], 2020, "per_image", "zones_x", "folder_x")
    assert FakeTask.started == [
        {
            "collection": "fc",
            "description": "x_2020",
            "folder": "folder_x",
            "fileNamePrefix": "x_2020",
            "fileFormat": "CSV",
            "selectors": ["zone_id", "NDVI_mean"],
        }
    ]
    logged = run_springs.read_log()["x_2020"]
    assert (logged["task_id"], logged["spring"], logged["measure"], logged["zones"], logged["state"]) == (
        "task-1",
        "2020",
        "per_image",
        "zones_x",
        "SUBMITTED",
    )
    run_springs.export(rows, "x_2020", "fc", ["zone_id"], 2020, "per_image", "zones_x", "folder_x")  # already logged
    assert len(FakeTask.started) == 1
    rows["x_2020"]["state"] = "FAILED"  # failed: retried
    run_springs.export(rows, "x_2020", "fc", ["zone_id"], 2020, "per_image", "zones_x", "folder_x")
    assert len(FakeTask.started) == 2 and run_springs.read_log()["x_2020"]["task_id"] == "task-2"


def test_annual_land_cover_names_and_columns(monkeypatch):
    """D46: Annual NLCD exports carry lc_before beside landcover and are named annual_lc_<name>; NLCD 2021 exports keep
    the old columns and names."""
    part2 = pytest.importorskip("part2")
    run_part2 = pytest.importorskip("run_part2")
    monkeypatch.setattr(part2, "LAND_COVER", "annual")
    cols = run_part2.columns("per_image", before=True)
    assert cols[:4] == ["zone_id", "landcover", "lc_before", "date"]
    assert run_part2.columns("per_image")[:3] == ["zone_id", "landcover", "date"]
    assert part2.job_prefix() == "annual_lc_"
    monkeypatch.setattr(part2, "LAND_COVER", "nlcd2021")
    assert run_part2.columns("per_image", before=True)[:3] == ["zone_id", "landcover", "date"]
    assert part2.job_prefix() == ""
