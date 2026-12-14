"""The merge queue: one writer at a time, and the verdict decides.

A branch is merged only when the task that produced it passed deterministic
validation. A failed verdict is an outcome rather than an exception, so a run
keeps going with the agents that did pass.

The states are distinct on purpose. "rejected" means the verdict or the branch
said no before any git work happened; "conflict" means the branch could not be
integrated cleanly and the merge was aborted; "tests_failed" means it merged
cleanly and the suite run after the merge failed, so the integration branch was
put back to the commit before it; "failed" means the integration itself broke -
a git command raised, or a merge went in and could not be judged, and there is
nothing useful to report about the branch. A caller that cannot tell "the branch
conflicts" from "the queue could not run at all" cannot tell a code problem
from a machine problem.

The queue never moves a branch you have checked out. It integrates into a
scratch branch, created from the target in its own worktree, and reports that
branch's name: reviewing it, and merging it into the target, stays a decision
you make. Merging into a checked-out branch would rewrite a working tree nobody
asked it to touch. A single build cuts that branch for one drain and removes
its worktree afterwards. A persistent queue keeps both until finish(), so every
drain of a swarm builds on what the one before it integrated, and the suite can
run in the integration worktree after each merge.

What integrate() answers is final. A branch it reports as still queued, or one
whose drain broke before it got there, is taken out of the queue rather than
left for a later caller's drain: the caller has been told the change is not on
the integration branch, and a record that says so while the change lands later
is worse than a branch left unmerged. The branch is still there to submit again.

A merge that cannot be judged stops the queue for good. The integration branch
then holds a change nobody ran the suite on, and nothing later can put it back -
a reset only knows the commit before the merge it has just made - so every
further merge into that branch is refused, with the reason.

Two swarm processes can point at the same repository, so the whole integration
runs under a repository lock and every run gets its own integration branch.
Without the lock their worktrees and branch updates interleave; without the
unique name a second run in the same second collides with the first.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field

from istari.agent.validate import Verdict

from .git import (
    HARNESS_IDENTITY,
    GitError,
    RepoLock,
    git,
    git_common_dir,
    one_line,
    ref_exists,
    worktree_admin,
)

type MergeState = Literal["queued", "merged", "rejected", "conflict", "tests_failed", "failed"]

MERGE_LOCK_TIMEOUT_S: Final[float] = 120.0
"""How long a drain waits for another process's merge lock before failing."""

TestRunner = Callable[[Path], Awaitable[tuple[bool, str]]]
"""The suite in a directory: whether it passed, and the tail of its output."""


class MergeOutcome(BaseModel):
    """What happened to one branch."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    branch: str
    state: MergeState
    detail: str = Field(description="Why, in one line.")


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
                 persistent: bool = False, run_tests: TestRunner | None = None,
                 lock_timeout: float = MERGE_LOCK_TIMEOUT_S) -> None:
        self.repo = Path(repo).resolve()
        self.target = target
        self.base = Path(base).resolve() if base is not None else self.repo / ".worktrees"
        self.integration = integration
        self.persistent = persistent
        self.run_tests = run_tests
        self.lock_timeout = lock_timeout
        self.last_integration: str | None = None
        self._queued: list[str] = []
        self._outcomes: dict[str, MergeOutcome] = {}
        self._lock = asyncio.Lock()
        self._worktree: Path | None = None
        self._branch: str | None = None
        self._attention: str | None = None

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
        if branch in self._queued:
            # A caller that retries an integration the queue stopped short of
            # must not make the queue merge the branch a second time.
            return MergeOutcome(branch=branch, state="queued",
                                detail=f"queued behind {self._queued.index(branch)}")
        self._queued.append(branch)
        return MergeOutcome(branch=branch, state="queued",
                            detail=f"queued behind {len(self._queued) - 1}")

    async def integrate(self, branch: str, verdict: Verdict) -> MergeOutcome:
        """Queue one branch, drain, and report what happened to that branch - finally.

        A swarm calls this as each task finishes, so a branch is integrated as
        soon as it is ready rather than at the end of the run. The drain takes
        every branch queued by then, so the drain that answers this call may be
        one another caller started: what each branch earned is remembered, and
        this returns it whoever did the work.

        The answer is final. A branch the drain stopped short of, and one whose
        drain broke before it got there, is taken out of the queue rather than
        merged later by somebody else's drain, and a drain that broke after this
        branch was dealt with still returns what it earned. Nothing awaits
        between the drain returning and that decision, so no other drain can
        have taken the branch in between.
        """
        submitted = await self.submit(branch, verdict)
        if submitted.state != "queued":
            return submitted
        try:
            outcomes = await self.drain()
        except Exception:
            remembered = self._outcomes.get(branch)
            self._unqueue(branch)
            if remembered is not None:
                return remembered
            raise
        except BaseException:
            # Cancelled: no answer will be given, so nobody may be told later
            # that this change was still queued when it had been merged.
            self._unqueue(branch)
            raise
        mine = next((outcome for outcome in outcomes if outcome.branch == branch), None)
        outcome = mine if mine is not None else self._outcomes.get(branch, submitted)
        if outcome.state == "queued":
            self._unqueue(branch)
        return outcome

    def _unqueue(self, branch: str) -> None:
        """Take a branch out of the queue: its caller has been answered, or never will be."""
        if branch in self._queued:
            self._queued.remove(branch)

    async def drain(self) -> list[MergeOutcome]:
        """Merge everything queued, one at a time, and report each outcome.

        A conflict is an outcome, not an exception: the branch that conflicted
        is reported and the queue carries on with the next one.
        """
        async with self._lock:
            if not self._queued:
                return []
            lock_path = await git_common_dir(self.repo) / "istari-merge.lock"
            async with RepoLock(lock_path, self.lock_timeout):
                queued, self._queued = self._queued, []
                return await self._drain(queued)

    async def finish(self) -> None:
        """Remove the integration worktree a persistent queue kept. The branch stays.

        A queue that is not persistent has nothing to release: its worktree went
        when its one drain ended.

        Best effort, like a drain's own cleanup: a swarm's outcomes are recorded
        by the time this runs, and a lock that will not come must not replace
        them with a traceback. A worktree that would not go is still remembered,
        so a later finish() tries again.
        """
        async with self._lock:
            if self._worktree is None:
                return
            try:
                lock_path = await git_common_dir(self.repo) / "istari-merge.lock"
                async with RepoLock(lock_path, self.lock_timeout):
                    await worktree_admin("worktree", "remove", "--force", str(self._worktree),
                                         cwd=self.repo, check=False)
            except GitError:
                return
            self._worktree = None

    async def _close(self, path: Path) -> None:
        """Remove a drain's integration worktree, and never lose the outcomes to failing to.

        The merges are done and recorded. A worktree that will not go is a stale
        directory to remove by hand, not a reason to throw away what the drain
        earned.
        """
        try:
            await worktree_admin("worktree", "remove", "--force", str(path),
                                 cwd=self.repo, check=False)
        except GitError:
            pass

    def _restore(self, branches: list[str]) -> None:
        """Put unprocessed branches back, ahead of anything submitted meanwhile."""
        if branches:
            self._queued[0:0] = branches

    def _record(self, outcomes: list[MergeOutcome], outcome: MergeOutcome) -> None:
        """Add one outcome to this drain's answer, and remember it for the branch's own caller.

        A drain takes every branch queued by then, so the caller that queued a
        branch is not always the one whose drain merged it. Without this it
        would be told its branch was still queued when it had in fact been
        merged, and a change that landed would be recorded as one that did not.
        """
        self._outcomes[outcome.branch] = outcome
        outcomes.append(outcome)

    async def _open(self) -> tuple[Path, str]:
        """The worktree and branch this drain merges into.

        A queue that is not persistent cuts a new branch from the target for
        every drain and removes its worktree when the drain ends. A persistent
        one creates both once and keeps them until finish(), so the second
        drain builds on what the first integrated.
        """
        if self._attention is not None:
            raise GitError(("merge",), 1, self._attention)
        if self._worktree is not None and self._branch is not None:
            return self._worktree, self._branch
        stamp = time.strftime("%Y%m%d-%H%M%S")
        run_id = uuid.uuid4().hex[:8]
        name = self.integration or f"istari/integrate-{self.target}-{stamp}-{run_id}"
        path = self.base / f"integration-{stamp}-{run_id}"
        if await ref_exists(self.repo, f"refs/heads/{name}"):
            raise GitError(("worktree", "add"), 1,
                           f"branch {name!r} already exists; pass a new integration branch")
        self.base.mkdir(parents=True, exist_ok=True)
        await worktree_admin("worktree", "add", "-b", name, str(path), self.target,
                             cwd=self.repo)
        self.last_integration = name
        if self.persistent:
            self._worktree, self._branch = path, name
        return path, name

    async def _drain(self, queued: list[str]) -> list[MergeOutcome]:
        remaining = list(queued)
        outcomes: list[MergeOutcome] = []
        try:
            path, branch_name = await self._open()
            try:
                while remaining:
                    branch = remaining[0]
                    before = (await git("rev-parse", "HEAD", cwd=path)).strip()
                    try:
                        out = await git(*HARNESS_IDENTITY, "merge", "--no-ff", "--no-edit",
                                        branch, cwd=path)
                    except GitError as exc:
                        if await _merge_in_progress(path):
                            detail = self._conflict_detail(exc)
                            if await self._abort(path):
                                self._record(outcomes, MergeOutcome(branch=branch, state="conflict",
                                                                    detail=detail))
                                remaining.pop(0)
                                continue
                            detail += f"; could not abort the merge, {branch_name} needs attention"
                            self._record(outcomes, MergeOutcome(branch=branch, state="failed",
                                                                detail=detail))
                            remaining.pop(0)
                            # A persistent queue keeps this worktree, still mid-merge.
                            # Every later branch would fail on a state the queue cannot
                            # repair, or be called a conflict it never had.
                            if self.persistent:
                                self._attention = (f"{branch_name} is left mid-merge with {branch}; "
                                                   "look at it before merging")
                            break
                        detail = f"{self._conflict_detail(exc)}; no merge was in progress"
                        if not await ref_exists(self.repo, f"refs/heads/{branch}"):
                            self._record(outcomes, MergeOutcome(
                                branch=branch, state="failed",
                                detail=f"{detail}; branch {branch!r} no longer exists"))
                            remaining.pop(0)
                            continue
                        self._record(outcomes, MergeOutcome(
                            branch=branch, state="failed",
                            detail=f"{detail}; drain stopped at {branch}"))
                        remaining.pop(0)
                        for skipped in remaining:
                            outcomes.append(MergeOutcome(
                                branch=skipped, state="queued",
                                detail=f"not attempted: the integration stopped at {branch}"))
                        break
                    note = "already contained" if "Already up to date" in out else "merged"
                    # Merged, so it leaves this drain before it is judged: a judge that
                    # breaks must not put it back to be merged a second time, where the
                    # retry would find it already contained and a later reset could not
                    # take it out.
                    remaining.pop(0)
                    try:
                        outcome = await self._judge(branch, note, before, path, branch_name)
                    except BaseException as exc:
                        # Nothing here can undo the merge. Record it as needing attention
                        # and stop: the next branch would be integrated onto a tree nobody
                        # judged, and a suite failure after that could not put it back.
                        self._attention = (f"{branch_name} holds {branch}, merged but not judged; "
                                           "look at it before merging")
                        self._record(outcomes, MergeOutcome(
                            branch=branch, state="failed",
                            detail=f"{note} into {branch_name}, but could not be judged: "
                                   f"{one_line(exc)}; {branch_name} needs attention"))
                        if not isinstance(exc, Exception):
                            raise
                        for skipped in remaining:
                            outcomes.append(MergeOutcome(
                                branch=skipped, state="queued",
                                detail=f"not attempted: {branch_name} needs attention"))
                        break
                    self._record(outcomes, outcome)
            finally:
                if not self.persistent:
                    await self._close(path)
        except BaseException:
            self._restore(remaining)
            raise
        self._restore(remaining)
        return outcomes

    async def _judge(self, branch: str, note: str, before: str, path: Path,
                     branch_name: str) -> MergeOutcome:
        """What a merge that went in cleanly earned: merged, or failed by the suite after it.

        Without a suite the merged tree is the tree each branch's own verdict
        tested, and testing it again would only cost a second run. With one, the
        suite runs in the integration worktree, and a failure puts the
        integration branch back to the commit before this merge so the next
        branch is integrated onto a tree that passed. Either way the worktree
        is left holding the integration branch and nothing the suite left
        behind; ignored scratch (.venv, __pycache__) is kept, because a suite
        that has to rebuild it for every merge pays for that in every merge.
        """
        if self.run_tests is None:
            return MergeOutcome(branch=branch, state="merged", detail=f"{note} into {branch_name}")
        passed, tail = await self.run_tests(path)
        await git("reset", "--hard", "HEAD" if passed else before, cwd=path)
        await git("clean", "-fd", cwd=path)
        if passed:
            return MergeOutcome(branch=branch, state="merged", detail=f"{note} into {branch_name}")
        return MergeOutcome(branch=branch, state="tests_failed",
                            detail=f"tests failed after {note} into {branch_name}: {tail}")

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
