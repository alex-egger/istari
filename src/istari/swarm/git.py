"""Thin async wrapper over the git CLI.

git is the only thing that touches history, and it is always the harness that
runs it - never the model. Every call goes through here so a failure is one
exception type carrying the command and stderr, rather than a return code
somebody forgets to check.

Two global options are set on every call. core.quotePath is off, because an
agent's file names are compared against git's output and a quoted path would
never match. commit.gpgsign is off, because a harness commit in a worktree
should not depend on a signing key being present.
"""

from __future__ import annotations

import asyncio
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path

HARNESS_NAME = "istari"
HARNESS_EMAIL = "istari@localhost"

_GLOBAL = ("-c", "core.quotePath=false", "-c", "commit.gpgsign=false")


class GitError(RuntimeError):
    """A git command that exited non-zero.

    Both streams are kept: git reports a merge conflict on stdout and leaves
    stderr empty, so an error that only carried stderr would lose the one line
    that explains what happened.
    """

    def __init__(self, argv: Sequence[str], returncode: int, stderr: str,
                 stdout: str = "") -> None:
        self.argv = tuple(argv)
        self.returncode = returncode
        self.stderr = stderr
        self.stdout = stdout
        detail = (stderr.strip() or stdout.strip() or "no output")[-400:]
        super().__init__(f"git {' '.join(argv)} failed ({returncode}): {detail}")


def _run(argv: Sequence[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *_GLOBAL, *argv],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        check=False,
    )


async def git(*args: str, cwd: Path, check: bool = True) -> str:
    """Run git in cwd and return stdout. Raises GitError unless check is False."""
    result = await asyncio.to_thread(_run, args, Path(cwd))
    if check and result.returncode != 0:
        raise GitError(args, result.returncode, result.stderr, result.stdout)
    return result.stdout


async def ref_exists(repo: Path, ref: str) -> bool:
    """True when the fully qualified ref exists, e.g. refs/heads/main."""
    result = await asyncio.to_thread(_run, ("show-ref", "--verify", "--quiet", ref), Path(repo))
    return result.returncode == 0


async def changed_paths(worktree: Path) -> list[str]:
    """Every path that differs from HEAD, tracked or not: repo-relative, sorted.

    Deliberately not 'git status --porcelain': its rename and quoting rules are
    a parser waiting to be wrong, and the validator compares this list against
    what the model claimed it changed.
    """
    tracked = await git("diff", "--name-only", "HEAD", cwd=worktree)
    untracked = await git("ls-files", "--others", "--exclude-standard", cwd=worktree)
    return sorted({*filter(None, tracked.splitlines()), *filter(None, untracked.splitlines())})


async def head_paths(worktree: Path) -> set[str]:
    """Every path the commit at HEAD knows, as the repository spells it.

    The difference between this and the untracked half of changed_paths is what
    a change had to be read for: a path HEAD never had has nothing to have read.
    """
    listing = await git("ls-tree", "-r", "--name-only", "HEAD", cwd=worktree)
    return set(filter(None, listing.splitlines()))


async def index_snapshot(worktree: Path, paths: Sequence[str]) -> dict[str, str]:
    """Stage these paths and return git's index entry for each, keyed by path.

    The index is what a commit takes, so a snapshot of it is what the commit
    will carry - mode, blob and stage, rather than a timestamp two writes of the
    same seconds could hide. A path the index no longer holds is absent from the
    second snapshot, which is how a deleted path becomes a difference.

    A path that was snapshotted and is now gone cannot be staged at all: git
    refuses a pathspec that matches nothing, and a requested deletion of a file
    HEAD never knew has nothing to delete. Leaving it out is the honest answer -
    the caller compares snapshots, and its absence is the difference.
    """
    if not paths:
        return {}
    tracked = set((await git("ls-files", "--", *paths, cwd=worktree)).splitlines())
    stageable = [path for path in paths if path in tracked or (worktree / path).exists()]
    if not stageable:
        return {}
    await git("add", "-A", "--", *stageable, cwd=worktree)
    entries = await git("ls-files", "--stage", "--", *stageable, cwd=worktree)
    snapshot: dict[str, str] = {}
    for line in entries.splitlines():
        meta, _, name = line.partition("\t")
        if name:
            snapshot[name] = meta
    return snapshot


def index_drift(before: Mapping[str, str], after: Mapping[str, str]) -> list[str]:
    """Paths whose index entry differs between two snapshots, sorted."""
    return sorted(path for path in {*before, *after} if before.get(path) != after.get(path))


async def commit_paths(worktree: Path, paths: Sequence[str], message: str) -> str:
    """Commit exactly these paths as the harness, and return the sha.

    Not 'git add -A', and the live run is why: a change that passed its tests
    was committed together with the __pycache__ the test run had just left in
    the worktree, and those .pyc files were merged with it. The caller passes
    the paths the verdict accounted for, snapshotted before the tests ran.

    The identity is passed per command rather than written into the repository's
    config, so an agent commit is visibly an agent commit in the log and the
    user's own git configuration is left alone.
    """
    if not paths:
        raise ValueError("nothing to commit")
    await git("add", "-A", "--", *paths, cwd=worktree)
    await git("-c", f"user.name={HARNESS_NAME}", "-c", f"user.email={HARNESS_EMAIL}",
              "commit", "-m", message, cwd=worktree)
    return (await git("rev-parse", "HEAD", cwd=worktree)).strip()
