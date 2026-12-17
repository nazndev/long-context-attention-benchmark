"""Git revision checks. A missing git command is a failed check, not a guessed commit."""

from __future__ import annotations

import subprocess


def head_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def running_commit_contains(required: str) -> bool:
    if not required or head_commit() is None:
        return False
    completed = subprocess.run(
        ["git", "merge-base", "--is-ancestor", required, "HEAD"],
        check=False,
        capture_output=True,
        text=True,
    )
    return completed.returncode == 0
