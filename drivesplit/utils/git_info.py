"""Git provenance helpers for Integration Rules 2 & 3."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Optional


def _run_git(args: list[str], cwd: Optional[Path] = None) -> Optional[str]:
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=str(cwd) if cwd is not None else None,
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        return proc.stdout.strip()
    except (subprocess.SubprocessError, FileNotFoundError):
        return None


def get_git_commit(repo_dir: Optional[Path] = None, short: bool = True) -> str:
    """Return current git commit hash, or 'unknown' if not in a git repo."""
    args = ["rev-parse", "--short", "HEAD"] if short else ["rev-parse", "HEAD"]
    out = _run_git(args, cwd=repo_dir)
    return out if out else "unknown"


def is_git_dirty(repo_dir: Optional[Path] = None) -> bool:
    """Return True if working tree has uncommitted modifications."""
    out = _run_git(["status", "--porcelain"], cwd=repo_dir)
    if out is None:
        return False
    return len(out) > 0
