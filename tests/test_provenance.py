"""common/provenance.py on a tiny throwaway git repository and a tiny file (no project data needed)."""

import hashlib
import json
import shutil
import subprocess

import pytest

from common import provenance as pv

needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")


def _git(repo, *args):
    subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
        check=True,
        capture_output=True,
    )


@pytest.fixture
def tiny_repo(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    (repo / "a.py").write_text("x = 1\n")
    _git(repo, "add", "a.py")
    _git(repo, "commit", "-q", "-m", "first")
    return repo


def test_file_sha256_matches_hashlib(tmp_path):
    f = tmp_path / "in.csv"
    f.write_bytes(b"a,b\n1,2\n")
    assert pv.file_sha256(f) == hashlib.sha256(b"a,b\n1,2\n").hexdigest()
    assert pv.file_sha256(f, chunk=3) == pv.file_sha256(f)  # chunked reading gives the same hash


def test_input_hashes_marks_a_missing_file(tmp_path):
    f = tmp_path / "in.csv"
    f.write_bytes(b"abc")
    out = pv.input_hashes({"real": f, "gone": tmp_path / "nope.csv"})
    assert out["real"]["sha256"] == hashlib.sha256(b"abc").hexdigest() and out["real"]["bytes"] == 3
    assert out["gone"]["sha256"] == "MISSING" and out["gone"]["bytes"] is None


def test_package_versions():
    v = pv.package_versions(["numpy", "no-such-package-xyz"])
    assert v["numpy"][0].isdigit() and v["no-such-package-xyz"] == "not installed"


@needs_git
def test_git_info_clean_then_dirty_then_untracked(tiny_repo):
    sha = subprocess.run(
        ["git", "-C", str(tiny_repo), "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    g = pv.git_info(tiny_repo)
    assert g["commit"] == sha and len(sha) == 40 and g["dirty"] is False and g["untracked_py"] == []
    (tiny_repo / "a.py").write_text("x = 2\n")  # edit a tracked file
    (tiny_repo / "new.py").write_text("y = 1\n")  # a script that was never committed
    (tiny_repo / "desktop.ini").write_text("[x]\n")  # other untracked files are ignored
    g = pv.git_info(tiny_repo)
    assert g["commit"] == sha and g["dirty"] is True and g["dirty_files"] == ["a.py"]
    assert g["untracked_py"] == ["new.py"]


def test_git_info_outside_a_repository_does_not_raise(tmp_path):
    g = pv.git_info(tmp_path)
    assert g["commit"] == "unknown" and g["dirty"] is None


@needs_git
def test_collect_text_and_json(tiny_repo, tmp_path):
    f = tmp_path / "in.csv"
    f.write_bytes(b"a,b\n1,2\n")
    info = pv.collect(inputs={"table": f}, packages=["numpy"], script="run_x.py", repo=tiny_repo)
    text = pv.as_text(info)
    assert info["git"]["commit"] in text and hashlib.sha256(b"a,b\n1,2\n").hexdigest() in text
    assert "run_x.py" in text and "clean" in text and "numpy" in text
    out = tmp_path / "provenance.json"
    pv.write_json(out, info)
    assert json.loads(out.read_text())["inputs"]["table"]["sha256"] == info["inputs"]["table"]["sha256"]
    log = tmp_path / "SUMMARY.md"
    log.write_text("# Summary\n")
    pv.append_text(log, info)
    assert log.read_text().startswith("# Summary\n") and "## Provenance" in log.read_text()


def test_logged_run_writes_log_and_provenance_even_when_the_run_fails(tmp_path):
    f = tmp_path / "in.csv"
    f.write_bytes(b"abc")
    out = tmp_path / "out"
    with pytest.raises(ValueError):
        with pv.logged_run(
            out, "run_log.txt", inputs={"table": f}, script="x.py", json_name="prov.json", repo=tmp_path
        ):
            print("hello from the analysis")
            raise ValueError("boom")
    log = (out / "run_log.txt").read_text()
    assert "hello from the analysis" in log and "## Provenance" in log and hashlib.sha256(b"abc").hexdigest() in log
    assert json.loads((out / "prov.json").read_text())["script"] == "x.py"
