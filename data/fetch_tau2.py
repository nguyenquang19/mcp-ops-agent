"""Fetch tau2-bench (MIT) at the pinned commit into data/raw/tau2-bench.

Usage:
    uv run python -m data.fetch_tau2

Idempotent: re-running reuses an existing clone, fetches only if the pinned commit is
missing locally, and re-verifies the retail files. Any git / network / verification
problem exits with a non-zero code and a readable message (no silent fallback).
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

from src import config

RETAIL_FILES: tuple[str, ...] = ("db.json", "policy.md", "tasks.json", "split_tasks.json")


class FetchError(RuntimeError):
    """Raised for any git / network / verification failure."""


def repo_dir() -> Path:
    """Clone location: parent of config.TAU2_DATA_DIR (default data/raw/tau2-bench)."""
    return config.TAU2_DATA_DIR.parent


def retail_dir(data_dir: Path | None = None) -> Path:
    return (data_dir or config.TAU2_DATA_DIR) / "tau2" / "domains" / config.TAU_DOMAIN


def _git(args: list[str], cwd: Path | None = None) -> str:
    if shutil.which("git") is None:
        raise FetchError("`git` not found on PATH -- install Git and re-run.")
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=cwd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
    except OSError as exc:
        raise FetchError(f"failed to execute git {' '.join(args)}: {exc}") from exc
    if proc.returncode != 0:
        raise FetchError(
            f"`git {' '.join(args)}` failed (exit {proc.returncode}): "
            f"{(proc.stderr or proc.stdout).strip()}"
        )
    return proc.stdout.strip()


def _has_commit(dest: Path, commit: str) -> bool:
    try:
        _git(["cat-file", "-e", f"{commit}^{{commit}}"], cwd=dest)
    except FetchError:
        return False
    return True


def ensure_checkout(
    dest: Path, repo: str = config.TAU2_BENCH_REPO, commit: str = config.TAU2_BENCH_COMMIT
) -> str:
    """Clone `repo` into `dest` (if needed), checkout `commit`; return the HEAD SHA."""
    if not (dest / ".git").exists():
        if dest.exists() and any(dest.iterdir()):
            raise FetchError(f"{dest} exists, is non-empty and is not a git clone -- remove it.")
        dest.parent.mkdir(parents=True, exist_ok=True)
        _git(["clone", repo, str(dest)])
    if not _has_commit(dest, commit):
        _git(["fetch", "origin", commit], cwd=dest)
    _git(["checkout", "--detach", commit], cwd=dest)
    head = _git(["rev-parse", "HEAD"], cwd=dest)
    if head != commit:
        raise FetchError(f"HEAD is {head}, expected pinned commit {commit}")
    return head


def verify(dest: Path, data_dir: Path | None = None) -> dict[str, int]:
    """Check LICENSE + retail files; return task counts."""
    if not (dest / "LICENSE").is_file():
        raise FetchError(f"LICENSE missing in {dest}")
    rdir = retail_dir(data_dir or dest / "data")
    missing = [f for f in RETAIL_FILES if not (rdir / f).is_file()]
    if missing:
        raise FetchError(f"retail files missing under {rdir}: {', '.join(missing)}")
    try:
        tasks = json.loads((rdir / "tasks.json").read_text(encoding="utf-8"))
        splits = json.loads((rdir / "split_tasks.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise FetchError(f"cannot parse retail task files in {rdir}: {exc}") from exc
    counts = {"tasks": len(tasks)}
    if isinstance(splits, dict):
        counts.update({f"split:{k}": len(v) for k, v in splits.items()})
    return counts


def main() -> int:
    dest = repo_dir()
    try:
        sha = ensure_checkout(dest)
        counts = verify(dest, config.TAU2_DATA_DIR)
    except FetchError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(f"tau2-bench: {dest}")
    print(f"commit    : {sha}")
    for name, n in counts.items():
        print(f"retail {name}: {n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
