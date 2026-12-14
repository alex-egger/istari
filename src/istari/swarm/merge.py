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
"""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from istari.agent.validate import Verdict

from .git import GitError, git, ref_exists

type MergeState = Literal["queued", "merged", "rejected", "conflict", "failed"]


class MergeOutcome(BaseModel):
    """What happened to one branch."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    branch: str
    state: MergeState
    detail: str = Field(description="Why, in one line.")


class MergeQueue:
    """Serialises merges into the target branch."""

    def __init__(self, repo: Path, target: str = "main", *,
                 base: Path | None = None, integration: str | None = None) -> None:
        self.repo = Path(repo).resolve()
        self.target = target
        self.base = Path(base).resolve() if base is not None else self.repo / ".worktrees"
        self.integration = integration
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
            queued, self._queued = self._queued, []
            return await self._drain(queued)

    async def _drain(self, queued: list[str]) -> list[MergeOutcome]:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        branch_name = self.integration or f"istari/integrate-{self.target}-{stamp}"
        if await ref_exists(self.repo, f"refs/heads/{branch_name}"):
            raise GitError(("worktree", "add"), 1,
                           f"branch {branch_name!r} already exists; pass a new integration branch")
        path = self.base / f"integration-{stamp}"
        self.base.mkdir(parents=True, exist_ok=True)
        await git("worktree", "add", "-b", branch_name, str(path), self.target, cwd=self.repo)
        self.last_integration = branch_name

        outcomes: list[MergeOutcome] = []
        try:
            for branch in queued:
                try:
                    out = await git("merge", "--no-ff", "--no-edit", branch, cwd=path)
                except GitError as exc:
                    detail = self._conflict_detail(exc)
                    aborted = await self._abort(path)
                    if not aborted:
                        detail += f"; could not abort the merge, {branch_name} needs attention"
                    outcomes.append(MergeOutcome(branch=branch, state="conflict", detail=detail))
                    if not aborted:
                        break
                    continue
                note = "already contained" if "Already up to date" in out else "merged"
                outcomes.append(MergeOutcome(
                    branch=branch, state="merged", detail=f"{note} into {branch_name}"))
        finally:
            await git("worktree", "remove", "--force", str(path), cwd=self.repo, check=False)
        return outcomes

    async def _abort(self, path: Path) -> bool:
        try:
            await git("merge", "--abort", cwd=path)
        except GitError:
            return False
        return True

    @staticmethod
    def _conflict_detail(exc: GitError) -> str:
        """The lines that say what conflicted, from whichever stream git used."""
        text = f"{exc.stdout}\n{exc.stderr}"
        lines = [line.strip() for line in text.splitlines() if "CONFLICT" in line]
        if not lines:
            lines = [line.strip() for line in text.splitlines() if line.strip()]
        return "; ".join(lines[:3])[:300] or "merge failed"
