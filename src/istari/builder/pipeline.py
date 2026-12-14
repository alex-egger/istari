"""One builder task, from its worktree to its record.

The builder CLI does this once and a swarm does it for every task, and until now
only the CLI knew how: acquire a worktree, run the agent in it, let the validator
judge the change against git, commit what passed, offer the branch to the merge
queue, keep or release the worktree, and write the record. This module is that
sequence, with the parts a caller may differ on passed in - which model to talk
to, what to call the agent, where the worktrees live, and what is printed - so
the two front ends cannot drift apart.

Two things are shared across tasks rather than owned by one. The suite runs
behind a semaphore: a swarm's agents are still generating while a test command
runs, and four suites at once would starve the model that is meant to be
working. And the merge queue is created once, because a swarm integrates every
branch into one integration branch whose worktree has to outlive the task that
opened it.

The code one task earns is the builder's, unchanged: 0 when the verdict passed
and the branch is on the integration branch, 1 when the verdict failed or the
branch did not integrate, and 2 when the run itself broke.

Nothing is printed unless a caller gives the pipeline somewhere to print: the
single build hands it stdout and stderr, and a swarm hands it one line at a
time labelled by task.
"""

from __future__ import annotations

import asyncio
import inspect
import os
import sys
import time
from collections.abc import Awaitable, Callable, Sequence
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from langchain_core.language_models import BaseChatModel

from istari.agent.react import DEFAULT_MAX_STEPS
from istari.agent.schema import StepRecord
from istari.agent.server import default_threads
from istari.agent.stream import TokenSink
from istari.agent.trace import summarise_step
from istari.agent.trajectory import TrajectoryWriter, serving_info
from istari.agent.validate import Finding, Verdict
from istari.cli import exit_code, verdict_lines
from istari.results import append_record, results_path
from istari.swarm import (
    GitError,
    Journal,
    JournalEntry,
    MergeOutcome,
    MergeQueue,
    Outcome,
    Task,
    Worktree,
    WorktreePool,
    changed_paths,
    commit_paths,
)
from istari.swarm.git import index_snapshot, one_line
from istari.tokens import DEFAULT_MAX_TOKENS

from .react import run_build
from .record import BuildRecord
from .schema import BuildRun
from .validate import (
    DEFAULT_TEST_TIMEOUT_S,
    TestRunner,
    run_command,
    snapshot_finding,
    validate_change,
)

MAX_TASK_CHARS: Final[int] = 200
MAX_SUBJECT_CHARS: Final[int] = 72


@dataclass(frozen=True, slots=True)
class Session:
    """Where one task's model calls go, and what is shown of them while they happen.

    base_url is where the endpoint was reached, which is what a trajectory
    records; it is not used to build the model, because a caller that starts a
    server has already built one against it.
    """

    model: BaseChatModel
    base_url: str | None = None
    on_token: TokenSink | None = None


@dataclass(frozen=True, slots=True)
class BuildSpec:
    """What is the same for every task of one build: the model, the budget, the suite.

    The flags of `istari build` map onto this one to one, and a swarm builds one
    from the same flags, so a task of a swarm is the task a single build runs.
    deny names repo-relative paths no run may read or write, as it does for an
    investigation.
    """

    provider: str
    model: str
    steps: int = DEFAULT_MAX_STEPS
    ctx_per_slot: int = 8192
    max_tokens: int = DEFAULT_MAX_TOKENS
    checkpoint: bool = False
    slots: int = 4
    threads: int = default_threads()
    test_cmd: Sequence[str] | None = None
    test_timeout: float = DEFAULT_TEST_TIMEOUT_S
    merge: bool = True
    trajectories: Path | None = None
    deny: Sequence[str] = ()


@dataclass(frozen=True, slots=True)
class TaskBuild:
    """One finished task: what it recorded, and the code it earned."""

    task: Task
    record: BuildRecord
    code: int
    trajectory: Path | None = None


class WorktreeUnavailable(RuntimeError):
    """A worktree for this task could not be created, and nothing else was touched.

    Its own type because a single build answers it with a message and exit 2,
    while a swarm records it as that task's outcome and carries on with the rest.
    """


TaskStepSink = Callable[[str, StepRecord], Awaitable[None] | None]
"""What one task did, labelled by task: the shape the harness's sinks already take."""

TaskLine = Callable[[str, str], None]
"""One line of output, labelled by task."""

type ModelOpener = Callable[[Task], AbstractAsyncContextManager[Session]]
"""How one task reaches a model: opened around the run, closed before the tests."""

BuildRunner = Callable[..., Awaitable[BuildRun]]
Committer = Callable[[Path, Sequence[str], str], Awaitable[str]]
Integrator = Callable[[MergeQueue, str, Verdict], Awaitable[MergeOutcome]]


def _say(text: str) -> None:
    print(text, flush=True)


def _err(text: str) -> None:
    print(text, file=sys.stderr, flush=True)


def _silent(_task_id: str, _text: str) -> None:
    """Where a pipeline's lines go when nobody asked to see them."""


async def integrate(queue: MergeQueue, branch: str, verdict: Verdict, *,
                    say: Callable[[str], None] = _say,
                    err: Callable[[str], None] = _err) -> MergeOutcome:
    """Queue one branch, integrate it, and report what happened to it.

    A git failure during integration is an outcome rather than an exception: the
    run already has a verdict, a commit and a worktree to account for, and an
    integration that broke is one more thing the record has to say. Losing the
    record to a traceback would leave nothing to say the branch exists at all.
    """
    try:
        outcome = await queue.integrate(branch, verdict)
    except (GitError, ValueError) as exc:
        err(f"integration failed: {exc}")
        return MergeOutcome(branch=branch, state="failed", detail=one_line(exc))
    say(f"  {outcome.state:<9} {outcome.branch}  {outcome.detail}")
    return outcome


def outcome_of(build: TaskBuild) -> Outcome:
    """What the scheduler records for one finished build: one line on why it ended that way.

    The scheduler records and does not judge, so this is the build's own account
    of itself - the code it earned, and the one thing that kept it from zero.
    """
    record = build.record
    if build.code == 0:
        return Outcome(state="answered",
                       detail="verdict PASS, merged" if record.merge is not None
                       else "verdict PASS")
    if build.code == 2 and record.detail is not None:
        return Outcome(state="failed", detail=record.detail)
    if record.merge is not None and record.merge.state not in {"merged", "rejected"}:
        return Outcome(state="failed", detail=f"{record.merge.state}: {record.merge.detail}")
    if record.stopped != "answered":
        return Outcome(state="failed", detail=f"stopped: {record.stopped}")
    return Outcome(state="failed",
                   detail=f"verdict FAIL: {', '.join(record.verdict.failed_names)}")


def _agent_name(task: Task) -> str:
    return f"builder-{task.id}"


class BuildPipeline:
    """One task from worktree to record, and what several tasks share.

    model opens the endpoint for one task and closes it again, so a single build
    can start a server around its run and stop it before the tests. pool is
    passed in rather than built here, so a front end that patches its own pool
    still sees the pipeline use it. name is what one task's agent is called -
    its branch, its worktree and its trajectory all follow from it - and it is
    the caller's job to make it unique, because two tasks that share a name
    would share a branch. The journal is keyed by task id rather than by agent
    name, so a swarm's scheduler entries and its builds' entries line up.

    say and err are where the lines go, each labelled by task id; without them
    nothing is printed. announce is what a single build prints that a swarm does
    not: the header naming the endpoint and the worktree, and the integration
    branch, which a swarm says once at the end rather than once per task.
    """

    def __init__(self, root: Path, spec: BuildSpec, *, model: ModelOpener,
                 target: str = "main", pool: WorktreePool | None = None,
                 integration: str | None = None, persistent: bool = False,
                 journal: Journal | None = None,
                 run: BuildRunner = run_build, commit: Committer = commit_paths,
                 integrate: Integrator | None = None,
                 say: TaskLine | None = None, err: TaskLine | None = None,
                 on_step: TaskStepSink | None = None,
                 name: Callable[[Task], str] | None = None,
                 announce: bool = True) -> None:
        self.root = Path(root).resolve()
        self.spec = spec
        self.target = target
        self.pool = pool if pool is not None else WorktreePool(self.root)
        self.integration = integration
        self.persistent = persistent
        self.journal = journal
        self.announce = announce
        self._model = model
        self._run = run
        self._commit = commit
        self._integrate = integrate
        self._on_step = on_step
        self._name = name or _agent_name
        self._say = say or _silent
        self._err = err or _silent
        # One suite at a time, across every task and the merge queue alike.
        self._suite = asyncio.Semaphore(1)
        self._command: Sequence[str] = tuple(spec.test_cmd or ())
        self._tests: TestRunner | None = self._run_tests if self._command else None
        self._queue: MergeQueue | None = None

    async def run_task(self, task: Task) -> TaskBuild:
        """One task: its worktree, its run, its verdict, its commit, its record."""
        agent = self._name(task)
        branch = f"istari/{agent}"
        try:
            # Based on the target, not on HEAD: the integration branch is cut from
            # the target, and a change validated against a feature branch must not
            # be merged onto something else.
            worktree = await self.pool.acquire(agent, branch, base_ref=self.target)
        except (GitError, ValueError) as exc:
            raise WorktreeUnavailable(
                f"cannot create a worktree in {self.root}: {one_line(exc)}") from exc

        steps_seen: list[StepRecord] = []
        run: BuildRun | None = None
        outcome: MergeOutcome | None = None
        detail: str | None = None
        released = False
        try:
            await self._journal(JournalEntry(kind="task", agent=task.id,
                                             detail=task.prompt[:MAX_TASK_CHARS], at=time.time()))
            if self.announce:
                self._say(task.id, f"provider={self.spec.provider} model={self.spec.model} "
                                   f"agent={agent} branch={branch}")
                self._say(task.id, f"worktree={worktree.path}")

            async def sink(step: StepRecord) -> None:
                steps_seen.append(step)
                await self._emit(task.id, step)
                await self._journal(JournalEntry(kind="step", agent=task.id,
                                                 detail=summarise_step(step), at=time.time()))

            # The endpoint is reached inside this block and released before the tests
            # run: a test command in the worktree should not be competing with a 6 GB
            # model for RAM.
            writer: TrajectoryWriter | None = None
            async with self._model(task) as session:
                writer = self._writer(agent, task.prompt, worktree.path, session)
                run = await self._run(session.model, task.prompt, worktree.path,
                                      max_steps=self.spec.steps, on_step=sink,
                                      on_token=session.on_token, trajectory=writer,
                                      ctx_per_slot=self.spec.ctx_per_slot,
                                      max_tokens=self.spec.max_tokens,
                                      checkpoint=self.spec.checkpoint, deny=self.spec.deny)

            # Snapshotted before the tests run: a test command leaves scratch behind,
            # and the commit must carry the agent's work and nothing else.
            changed = await changed_paths(worktree.path)
            # What the commit will take, before anything else runs in the worktree.
            before = await index_snapshot(worktree.path, changed)
            verdict = await validate_change(run.artifact, worktree.path, steps=run.steps,
                                            changed=changed, tests=self._tests)
            # And again afterwards: a test command that rewrote a path would put
            # content into the commit that no finding ever saw. The verdict fails
            # rather than the commit carrying it.
            verdict = verdict.with_finding(
                snapshot_finding(before, await index_snapshot(worktree.path, changed)))
            for line in verdict_lines(run, verdict):
                self._say(task.id, line)
            if writer is not None:
                await writer.verdict(verdict)
                self._say(task.id, f"trajectory: {writer.path}")
            await self._journal(JournalEntry(
                kind="verdict", agent=task.id, at=time.time(),
                detail="verdict PASS" if verdict.passed
                else f"verdict FAIL: {', '.join(verdict.failed_names)}"))

            # A change that failed validation never becomes a commit, so a failed
            # branch cannot be merged by accident later.
            commit_failed = False
            if verdict.passed:
                subject = task.prompt.strip().splitlines()[0][:MAX_SUBJECT_CHARS]
                try:
                    sha = await self._commit(worktree.path, changed, f"istari: {subject}")
                except (GitError, ValueError) as exc:
                    commit_failed = True
                    detail = f"commit failed: {one_line(exc)}"
                    self._err(task.id, detail)
                    await self._journal(JournalEntry(kind="verdict", agent=task.id, at=time.time(),
                                                     detail=detail))
                else:
                    self._say(task.id, f"committed {sha[:12]} on {branch}")

            # An uncommitted branch has nothing to integrate, so it is not offered: a
            # queue that merged an empty branch would report success for a change that
            # was never made.
            if self.spec.merge and not commit_failed:
                queue = self._merge_queue()
                outcome = await self._integrate_into(task.id, queue, branch, verdict)
                if self.announce and queue.last_integration:
                    self._say(task.id, f"integration branch: {queue.last_integration} "
                                       "(read it, then merge it yourself)")
                await self._journal(JournalEntry(kind="merge", agent=task.id, at=time.time(),
                                                 detail=f"{outcome.state}: {outcome.detail}"))

            code = exit_code(run, verdict)
            if commit_failed or (outcome is not None and outcome.state == "failed"):
                code = 2
            elif code == 0 and outcome is not None and outcome.state != "merged":
                code = 1

            released = await self._release(task.id, worktree, verdict, outcome)
            record = BuildRecord(
                task=task.prompt, provider=self.spec.provider, model=self.spec.model,
                agent=agent, branch=branch, steps=run.steps, artifact=run.artifact,
                stopped=run.stopped, error=run.error, verdict=verdict, merge=outcome,
                at=time.time(),
                kept_at=None if released else os.path.relpath(worktree.path, self.root),
                detail=detail)
            append_record(results_path(f"build-{self.spec.provider}-{self.spec.model}.jsonl"),
                          record)
            return TaskBuild(task=task, record=record, code=code,
                             trajectory=writer.path if writer is not None else None)
        except (KeyboardInterrupt, asyncio.CancelledError) as exc:
            # The worktree is the only thing that survives an interruption, and a
            # record that says so is what lets a reader find it.
            reason = f"interrupted: {type(exc).__name__}"
            if isinstance(exc, KeyboardInterrupt) and exc.args:
                reason = f"{reason}: {exc}"
            self._err(task.id, f"build interrupted; worktree kept at {worktree.path}")
            append_record(
                results_path(f"build-{self.spec.provider}-{self.spec.model}.jsonl"),
                BuildRecord(task=task.prompt, provider=self.spec.provider,
                            model=self.spec.model, agent=agent, branch=branch,
                            steps=run.steps if run is not None else steps_seen,
                            artifact=run.artifact if run is not None else None,
                            stopped="error", error=reason,
                            verdict=Verdict.of([Finding(name="interrupted", passed=False,
                                                        detail=reason)]),
                            merge=outcome, at=time.time(),
                            kept_at=None if released else os.path.relpath(worktree.path, self.root),
                            detail=detail or reason))
            raise

    async def finish(self) -> str | None:
        """Release what the pipeline kept between tasks, and name the integration branch.

        A single build has nothing to release - its integration worktree goes when
        its one drain ends - so this only ever returns the branch it integrated
        into, or None when nothing was integrated.
        """
        if self._queue is None:
            return None
        await self._queue.finish()
        return self._queue.last_integration

    # ---------- what one task shares with the others ----------

    async def _run_tests(self, path: Path) -> tuple[bool, str]:
        """The suite in path, one at a time while the agents are still generating."""
        async with self._suite:
            return await run_command(self._command, path, timeout=self.spec.test_timeout)

    def _merge_queue(self) -> MergeQueue:
        if self._queue is None:
            self._queue = MergeQueue(
                self.root, self.target, base=self.pool.base, integration=self.integration,
                persistent=self.persistent,
                # A single build merges one branch onto a fresh cut of the target,
                # so the merged tree is the tree its verdict tested and testing it
                # again would only cost a second run of the suite. A swarm merges
                # several, and the suite after each merge is what says they fit.
                run_tests=self._tests if self.persistent else None)
        return self._queue

    # ---------- one task ----------

    def _writer(self, agent: str, task: str, root: Path,
                session: Session) -> TrajectoryWriter | None:
        """A trajectory for one run, or None when capture is off.

        Named for the agent rather than the task: a build's trajectory is read
        next to its worktree, its journal and its branch.
        """
        if self.spec.trajectories is None:
            return None
        return TrajectoryWriter.create(
            self.spec.trajectories, name=f"build-{agent}", task=task,
            provider=self.spec.provider, model=self.spec.model, root=root,
            serving=serving_info(base_url=session.base_url, slots=self.spec.slots,
                                 threads=self.spec.threads,
                                 ctx_per_slot=self.spec.ctx_per_slot))

    async def _integrate_into(self, task_id: str, queue: MergeQueue, branch: str,
                              verdict: Verdict) -> MergeOutcome:
        """Offer one branch to the queue, and say what happened on this task's lines."""
        if self._integrate is not None:
            return await self._integrate(queue, branch, verdict)

        def say(text: str) -> None:
            self._say(task_id, text)

        def err(text: str) -> None:
            self._err(task_id, text)

        return await integrate(queue, branch, verdict, say=say, err=err)

    async def _release(self, task_id: str, worktree: Worktree, verdict: Verdict,
                       outcome: MergeOutcome | None) -> bool:
        """Remove the worktree of a change that is on the integration branch; keep the rest."""
        if verdict.passed and outcome is not None and outcome.state == "merged":
            # Force, because the test command may have left ignored scratch behind
            # (__pycache__, a virtualenv) and that must not block the cleanup. Every
            # tracked change is already committed.
            try:
                await self.pool.release(worktree, force=True)
            except GitError as exc:
                self._err(task_id, f"could not remove the worktree: {one_line(exc)}")
            else:
                return True
        self._say(task_id, f"worktree kept at {worktree.path}")
        return False

    async def _emit(self, task_id: str, step: StepRecord) -> None:
        if self._on_step is None:
            return
        result = self._on_step(task_id, step)
        if inspect.isawaitable(result):
            await result

    async def _journal(self, entry: JournalEntry) -> None:
        if self.journal is None:
            return
        await self.journal.append(entry)
