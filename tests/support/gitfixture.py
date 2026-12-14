"""A throwaway git repository, so the swarm tests run against real git.

Mocking git would test the mock. Worktrees, merges and conflicts are exactly
the behaviour that a fake would get wrong, so the fixtures here are real
repositories in tmp_path.
"""

from __future__ import annotations

import subprocess
from pathlib import Path


def run_git(repo: Path, *args: str) -> str:
    """git in repo, for assertions and fixtures; raises on failure."""
    result = subprocess.run(
        ["git", "-c", "commit.gpgsign=false", *args],
        cwd=str(repo), capture_output=True, text=True, check=False,
    )
    if result.returncode != 0:
        raise AssertionError(f"git {' '.join(args)} failed: {result.stderr}")
    return result.stdout


def init_repo(root: Path, files: dict[str, str] | None = None) -> Path:
    """A repository with one commit on main."""
    repo = root / "repo"
    repo.mkdir(parents=True, exist_ok=True)
    run_git(repo, "init", "-b", "main")
    run_git(repo, "config", "user.email", "test@example.com")
    run_git(repo, "config", "user.name", "test")
    for name, content in (files or {"a.py": "VALUE = 1\n"}).items():
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    run_git(repo, "add", "-A")
    run_git(repo, "commit", "-m", "init")
    return repo
