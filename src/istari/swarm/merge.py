"""The merge queue: one writer at a time, and the verdict decides.

A branch is merged only when the task that produced it passed deterministic
validation. A failed verdict is an outcome rather than an exception, so a run
keeps going with the agents that did pass.

The states are distinct on purpose. "rejected" means the verdict or the branch
said no before any git work happened; "conflict" means the branch could not be
integrated cleanly and the merge was aborted; "failed" means the integration
itself broke - a git command raised and there is nothing useful to report about
the branch. A caller that cannot tell "the branch conflicts" from "the queue
could not run at all" cannot tell a code problem from a machine problem.

The queue never moves a branch you have checked out. It integrates into a fresh
scratch branch, created from the target in its own worktree and removed
afterwards, and reports that branch's name: reviewing it, and merging it into
the target, stays a decision you make. Merging into a checked-out branch would
rewrite a working tree nobody asked it to touch.

Two swarm processes can point at the same repository, so the whole integration
runs under a repository lock and every run gets its own integration branch.
Without the lock their worktrees and branch updates interleave; without the
unique name a second run in the same second collides with the first.
"""

from __future__ import annotations

import asyncio
import fcntl
import os
import time
import uuid
from pathlib import Path
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field

from istari.agent.validate import Verdict

from .git import GitError, git, ref_exists

type MergeState = Literal["queued", "merged", "rejected", "conflict", "failed"]

MERGE_LOCK_TIMEOUT_S: Final[float] = 120.0
"""How long a drain waits for another process's merge lock before failing."""


class MergeOutcome(BaseModel):
    """What happened to one branch."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    branch: str
    state: MergeState
    detail: str = Field(description="Why, in one line.")


class _MergeLock:
    """A non-blocking flock retried until the merge lock is free."""

    def __init__(self, path: Path, timeout: float) -> None:
        self.path = path
        self.timeout = timeout
        self._fd: int | None = None

    async def __aenter__(self) -> _MergeLock:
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
                            ("merge", "lock"), 1,
                            f"another merge is holding the lock at {self.path}; "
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


async def _git_dir(repo: Path) -> Path:
    out = (await git("rev-parse", "--git-common-dir", cwd=repo)).strip()
    path = Path(out)
    return path if path.is_absolute() else (repo / path).resolve()


async def _merge_in_progress(worktree: Path) -> bool:
    """Whether git is actually mid-merge here, as opposed to a command failing early.

    A failed merge command is not always a conflict: a branch that vanished, or
    unrelated histories, exits non-zero without creating MERGE_HEAD. Asking
    git separately keeps "nothing to abort" from being read as "could not
    abort".
    """
    out = await git("rev-parse", "-q", "--verify", "MERGE_HEAD", cwd=worktree, check=False)
    return bool(out.strip())


class MergeQueue:
    """Serialises merges into the target branch."""

    def __init__(self, repo: Path, target: str = "main", *,
                 base: Path | None = None, integration: str | None = None,
                 lock_timeout: float = MERGE_LOCK_TIMEOUT_S) -> None:
        self.repo = Path(repo).resolve()
        self.target = target
        self.base = Path(base).resolve() if base is not None else self.repo / ".worktrees"
        self.integration = integration
        self.lock_timeout = lock_timeout
        self.last_integration: str | None = None
        self._queued: list[str] = []
        self._lock = asyncio.Lock()

    async def submit(self, branch: str, verdict: Verdict) -> MergeOutcome:
        """Queue a branch.

        A verdict that did not pass is rejected on arrival, before any git
        work happens.
        """
        if not verdict.passed:
            failed = ", ".join(verdict.failed_names) or "no findings"
            return MergeOutcome(branch=branch, state="rejected",
                                detail=f"verdict did not pass: {failed}")
        if not await ref_exists(self.repo, f"refs/heads/{branch}"):
            return MergeOutcome(branch=branch, state="rejected",
                                detail="branch does not exist; nothing to merge")
        self._queued.append(branch)
        return MergeOutcome(branch=branch, state="queued",
                            detail=f"queued behind {len(self._queued) - 1}")

    async def drain(self) -> list[MergeOutcome]:
        """Merge everything queued, one at a time, and report each outcome.

        A conflict is an outcome, not an exception: the branch that conflicted
        is reported and the queue carries on with the next one.
        """
        async with self._lock:
            if not self._queued:
                return []
            lock_path = await _git_dir(self.repo) / "istari-merge.lock"
            async with _MergeLock(lock_path, self.lock_timeout):
                queued, self._queued = self._queued, []
                return await self._drain(queued)

    def _restore(self, branches: list[str]) -> None:
        """Put unprocessed branches back, ahead of anything submitted meanwhile."""
        if branches:
            self._queued[0:0] = branches

    async def _drain(self, queued: list[str]) -> list[MergeOutcome]:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        run_id = uuid.uuid4().hex[:8]
        branch_name = self.integration or f"istari/integrate-{self.target}-{stamp}-{run_id}"
        path = self.base / f"integration-{stamp}-{run_id}"
        remaining = list(queued)
        outcomes: list[MergeOutcome] = []
        try:
            if await ref_exists(self.repo, f"refs/heads/{branch_name}"):
                raise GitError(("worktree", "add"), 1,
                               f"branch {branch_name!r} already exists; pass a new integration branch")
            self.base.mkdir(parents=True, exist_ok=True)
            await git("worktree", "add", "-b", branch_name, str(path), self.target, cwd=self.repo)
            self.last_integration = branch_name

            try:
                while remaining:
                    branch = remaining[0]
                    try:
                        out = await git("merge", "--no-ff", "--no-edit", branch, cwd=path)
                    except GitError as exc:
                        if await _merge_in_progress(path):
                            detail = self._conflict_detail(exc)
                            if await self._abort(path):
                                outcomes.append(MergeOutcome(branch=branch, state="conflict",
                                                             detail=detail))
                                remaining.pop(0)
                                continue
                            detail += f"; could not abort the merge, {branch_name} needs attention"
                            outcomes.append(MergeOutcome(branch=branch, state="failed",
                                                         detail=detail))
                            remaining.pop(0)
                            break
                        outcomes.append(MergeOutcome(
                            branch=branch, state="failed",
                            detail=f"{self._conflict_detail(exc)}; no merge was in progress"))
                        remaining.pop(0)
                        continue
                    note = "already contained" if "Already up to date" in out else "merged"
                    outcomes.append(MergeOutcome(
                        branch=branch, state="merged", detail=f"{note} into {branch_name}"))
                    remaining.pop(0)
            finally:
                await git("worktree", "remove", "--force", str(path), cwd=self.repo, check=False)
        except BaseException:
            self._restore(remaining)
            raise
        self._restore(remaining)
        return outcomes

    async def _abort(self, path: Path) -> bool:
        try:
            await git("merge", "--abort", cwd=path)
        except GitError:
            return False
        return True

    @staticmethod
    def _conflict_detail(exc: GitError) -> str:
        """The tail of what git said, where the explanatory lines live."""
        text = f"{exc.stdout}\n{exc.stderr}"
        lines = [line.strip() for line in text.splitlines()
                 if line.strip() and not line.strip().startswith("hint:")]
        if not lines:
            return "merge failed"
        return "; ".join(lines[-4:])[-300:] or "merge failed"
