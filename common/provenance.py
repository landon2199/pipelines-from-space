"""Provenance: what code, software and input files produced a result, in a form a SUMMARY or run log can append.

    from common.provenance import collect, as_text, write_json
    info = collect(inputs={"headline": path_a, "strips": path_b}, script=__file__)
    summary_lines.append(as_text(info))          # a short markdown block
    write_json(OUT / "provenance.json", info)     # the same facts, machine-readable

What it records:
  - the git commit (full SHA), the branch, and a dirty flag. dirty is True when any TRACKED file differs from that
    commit (edited or staged), so the SHA alone would not rebuild the code that ran. Untracked .py files are listed
    separately (untracked_py), because a script that was never committed is also not in the SHA. Other untracked files
    (Drive's desktop.ini and so on) are ignored.
  - the Python version and the versions of the key packages (KEY_PACKAGES, or the names you pass);
  - the SHA-256 and size of each named input file (a missing file is recorded as missing, never skipped);
  - the time (UTC) and the script name.
It never raises for a missing git or package: the field says "unknown" or "not installed", so a result is never
lost because provenance could not be read.

Run `python -m common.provenance [file ...]` to print the block for this repository and any files you name.
"""

from __future__ import annotations

import hashlib
import io
import json
import platform
import subprocess
import sys
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]  # this repository

KEY_PACKAGES = [
    "numpy",
    "pandas",
    "scipy",
    "scikit-learn",
    "statsmodels",
    "geopandas",
    "pyogrio",
    "shapely",
    "pyarrow",
    "joblib",
]


def _git(args: list[str], repo: Path) -> str | None:
    """Output of `git <args>` run in repo, or None if git is missing or the command fails."""
    try:
        out = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.rstrip() if out.returncode == 0 else None  # rstrip only: a status line starts with a space


def git_info(repo: Path | str = CODE) -> dict:
    """Commit SHA, branch, dirty flag and untracked .py files of the repository."""
    repo = Path(repo)
    sha = (_git(["rev-parse", "HEAD"], repo) or "").strip() or None
    if sha is None:
        return {"commit": "unknown", "branch": "unknown", "dirty": None, "dirty_files": [], "untracked_py": []}
    branch = (_git(["rev-parse", "--abbrev-ref", "HEAD"], repo) or "unknown").strip()
    changed = _git(["status", "--porcelain", "--untracked-files=no"], repo) or ""
    dirty_files = sorted(line[3:].strip() for line in changed.splitlines() if line.strip())
    untracked = _git(["ls-files", "--others", "--exclude-standard", "--", "*.py"], repo) or ""
    return {
        "commit": sha,
        "branch": branch,
        "dirty": bool(dirty_files),
        "dirty_files": dirty_files,
        "untracked_py": sorted(x for x in untracked.splitlines() if x),
    }


def package_versions(names: list[str] | None = None) -> dict:
    """Installed version of each named package ('not installed' if absent)."""
    out = {}
    for n in names or KEY_PACKAGES:
        try:
            out[n] = metadata.version(n)
        except metadata.PackageNotFoundError:
            out[n] = "not installed"
    return out


def file_sha256(path: Path | str, chunk: int = 1 << 20) -> str:
    """SHA-256 of a file, read in chunks (the inputs can be hundreds of MB)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def input_hashes(inputs: dict | None) -> dict:
    """{label: {path, sha256, bytes}} for each named input; a missing file gets sha256 'MISSING'."""
    out = {}
    for label, p in (inputs or {}).items():
        p = Path(p)
        if p.is_file():
            out[label] = {"path": str(p), "sha256": file_sha256(p), "bytes": p.stat().st_size}
        else:
            out[label] = {"path": str(p), "sha256": "MISSING", "bytes": None}
    return out


def collect(
    inputs: dict | None = None,
    packages: list[str] | None = None,
    script: Path | str | None = None,
    repo: Path | str = CODE,
) -> dict:
    """All the provenance facts as one plain dict (JSON-safe)."""
    return {
        "script": Path(script).name if script else None,
        "time_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "git": git_info(repo),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": package_versions(packages),
        "inputs": input_hashes(inputs),
    }


def as_text(info: dict) -> str:
    """The facts as a short markdown block to append to a SUMMARY or run log."""
    g = info["git"]
    state = {True: "DIRTY (tracked files differ from the commit)", False: "clean", None: "unknown"}[g["dirty"]]
    lines = [
        "## Provenance",
        "",
        f"- Script: {info['script'] or '(not given)'}; run at {info['time_utc']} UTC",
        f"- Code: commit {g['commit']} on {g['branch']}, working tree {state}",
    ]
    if g["dirty_files"]:
        lines.append(f"  - changed tracked files: {', '.join(g['dirty_files'])}")
    if g["untracked_py"]:
        lines.append(f"  - untracked .py files (not in the commit): {', '.join(g['untracked_py'])}")
    lines.append(f"- Python {info['python']} on {info['platform']}")
    lines.append("- Packages: " + ", ".join(f"{k} {v}" for k, v in info["packages"].items()))
    if info["inputs"]:
        lines += ["- Input files (SHA-256):"]
        lines += [
            f"  - {k}: `{v['sha256']}` ({v['path']}"
            + (f", {v['bytes']:,} bytes)" if v["bytes"] is not None else ", not found)")
            for k, v in info["inputs"].items()
        ]
    return "\n".join(lines) + "\n"


def write_json(path: Path | str, info: dict) -> None:
    """Save the facts next to a result."""
    Path(path).write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")


def append_text(path: Path | str, info: dict) -> None:
    """Append the markdown block to a SUMMARY or run log (a blank line first)."""
    with open(path, "a", encoding="utf-8") as f:
        f.write("\n" + as_text(info))


class Tee(io.TextIOBase):
    """A text stream that writes to every stream it is given (the screen and a log buffer, for example)."""

    def __init__(self, *outs):
        self.outs = outs

    def write(self, s):
        for o in self.outs:
            o.write(s)
        return len(s)

    def flush(self):
        for o in self.outs:
            o.flush()


@contextmanager
def logged_run(
    out_dir: Path | str,
    log_name: str,
    inputs: dict | None = None,
    script: Path | str | None = None,
    json_name: str = "provenance.json",
    repo: Path | str = CODE,
):
    """Everything printed inside the `with` goes to the screen AND to out_dir/log_name, followed by the provenance block.

        with logged_run(out, "run_log_H4_rebuild.txt", inputs=INPUTS, script=__file__, json_name="provenance_H4.json"):
            ...the analysis...
    The log and the JSON are written even if the analysis raises, so a failed run still says which code and inputs it had.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    try:
        with redirect_stdout(Tee(sys.stdout, buf)), redirect_stderr(Tee(sys.stderr, buf)):
            yield
    finally:
        info = collect(inputs=inputs, script=script, repo=repo)
        (out_dir / log_name).write_text(buf.getvalue() + "\n" + as_text(info), encoding="utf-8")
        write_json(out_dir / json_name, info)


if __name__ == "__main__":
    print(as_text(collect(inputs={Path(a).name: a for a in sys.argv[1:]}, script=__file__)))
