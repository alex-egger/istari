"""Thin async wrapper over the git CLI.

git is the only thing that touches history, and it is always the harness that
runs it - never the model. Every call goes through here so a failure is one
exception type carrying the command and stderr, rather than a return code
somebody forgets to check.

Two global options are set on every call. core.quotePath is off, because an
agent's file names are compared against git's output and a quoted path would
never match. commit.gpgsign is off, because a harness commit in a worktree
should not depend on a signing key being present.

The environment is the inherited list from istari.childenv with
GIT_TERMINAL_PROMPT off, stdin is /dev/null, and every command has a timeout.
Git here is local and unattended: a command that stops to ask for a credential,
or waits on a lock somebody else holds, is a swarm that neither finishes nor
fails.
"""

from __future__ import annotations

import asyncio
import fcntl
import os
import subprocess
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final

from istari.childenv import child_env

HARNESS_NAME = "istari"
HARNESS_EMAIL = "istari@localhost"

HARNESS_IDENTITY: Final[tuple[str, ...]] = (
    "-c", f"user.name={HARNESS_NAME}", "-c", f"user.email={HARNESS_EMAIL}",
)
"""Per-command identity, so a host with no gitconfig identity can still commit and merge."""

MAX_DETAIL_CHARS: Final[int] = 200
"""How much of a failure's text one line of a record keeps."""

GIT_TIMEOUT_S: Final[float] = 120.0
"""How long one git command may take.

Long enough for a merge in a large repository, short enough that a lock held
by somebody else does not hold a slot until the operator notices.
"""

_GLOBAL = ("-c", "core.quotePath=false", "-c", "commit.gpgsign=false")


class GitError(RuntimeError):
    """A git command that exited non-zero.

    Both streams are kept: git reports a merge conflict on stdout and leaves
    stderr empty, so an error that only carried stderr would lose the one line
    that explains what happened.
    """

    def __init__(self, argv: Sequence[str], returncode: int | None, stderr: str,
                 stdout: str = "") -> None:
        self.argv = tuple(argv)
        self.returncode = returncode
        self.stderr = stderr
        self.stdout = stdout
        status = f"failed ({returncode})" if returncode is not None else "did not finish"
        detail = (stderr.strip() or stdout.strip() or "no output")[-400:]
        super().__init__(f"git {' '.join(argv)} {status}: {detail}")


class GitTimeout(GitError):
    """A git command that was still running when its time ran out.

    A GitError with no return code: nothing came back, so a caller that reads
    stderr or stdout to tell a merge conflict from a failure would read an
    empty string and decide on nothing.
    """

    def __init__(self, argv: Sequence[str], timeout: float) -> None:
        super().__init__(argv, None, f"timed out after {timeout:.0f}s")
        self.timeout = timeout


def one_line(exc: BaseException) -> str:
    """An exception as one line of record-sized text: git's output is multi-line.

    The tail, because git puts the explanation last.
    """
    return " ".join(str(exc).split())[-MAX_DETAIL_CHARS:]


class RepoLock:
    """A non-blocking flock on a lock file, retried until it is free.

    One repository, one of these at a time. An flock belongs to an open file
    description, so two waits inside one process exclude each other as surely
    as two processes do.
    """

    def __init__(self, path: Path, timeout: float) -> None:
        self.path = path
        self.timeout = timeout
        self._fd: int | None = None

    async def __aenter__(self) -> RepoLock:
        fd = os.open(self.path, os.O_CREAT | os.O_RDWR, 0o644)
        deadline = time.monotonic() + self.timeout
        try:
            while True:
                try:
                    await asyncio.to_thread(fcntl.flock, fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    self._fd = fd
                    return self
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        raise GitError(
                            ("lock",), 1,
                            f"another run is holding the lock at {self.path}; "
                            f"waited {self.timeout:.1f}s") from None
                    await asyncio.sleep(0.05)
        except BaseException:
            os.close(fd)
            raise

    async def __aexit__(self, *_: object) -> None:
        fd, self._fd = self._fd, None
        if fd is None:
            return
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def _run(argv: Sequence[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            ["git", *_GLOBAL, *argv],
            cwd=str(cwd),
            env=child_env(extra={"GIT_TERMINAL_PROMPT": "0"}),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
            timeout=GIT_TIMEOUT_S,
        )
    except subprocess.TimeoutExpired as exc:
        raise GitTimeout(argv, GIT_TIMEOUT_S) from exc


async def git(*args: str, cwd: Path, check: bool = True) -> str:
    """Run git in cwd and return stdout. Raises GitError unless check is False."""
    result = await asyncio.to_thread(_run, args, Path(cwd))
    if check and result.returncode != 0:
        raise GitError(args, result.returncode, result.stderr, result.stdout)
    return result.stdout


async def git_common_dir(repo: Path) -> Path:
    """The repository's common git directory, from anywhere in it."""
    out = (await git("rev-parse", "--git-common-dir", cwd=repo)).strip()
    path = Path(out)
    return path if path.is_absolute() else (repo / path).resolve()


WORKTREE_LOCK_TIMEOUT_S: Final[float] = 120.0
"""How long one worktree command waits for another run's worktree lock."""


async def worktree_admin(*args: str, cwd: Path, check: bool = True,
                         timeout: float = WORKTREE_LOCK_TIMEOUT_S) -> str:
    """Run one `git worktree` command that adds or removes a checkout, alone in the repository.

    git's worktree add and remove scan and rewrite .git/worktrees, and two at
    once in one repository make each other fail: a remove that finds a
    half-created entry, an add that cannot read a neighbour's commondir.
    Measured here: 7 spurious failures in 150 rounds of eight concurrent
    add/remove pairs. A swarm finishes one task while another starts, which is
    exactly that pattern, so every worktree command the harness runs goes
    through here. The lock is held for the command and nothing else - a merge
    or a suite in an integration worktree does not keep a task waiting for its
    worktree.
    """
    lock = await git_common_dir(cwd) / "istari-worktrees.lock"
    async with RepoLock(lock, timeout):
        return await git(*args, cwd=cwd, check=check)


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
    await git(*HARNESS_IDENTITY, "commit", "-m", message, cwd=worktree)
    return (await git("rev-parse", "HEAD", cwd=worktree)).strip()
