"""The scheduler: what runs next, and on which slot.

Sized by measurement rather than ambition. On this machine a swarm is one
server, four slots and twelve threads, and prefill dominates every step - so
the scheduler's job is to keep four slots busy and to refuse work that will not
fit in a slot's context.

It does not know what an agent is. A task is a prompt and a root; a runner
turns one into an outcome, and the runner is where the loop, the validator and
the verdict live. That is what lets the same scheduler run investigators today,
and builders in their own worktrees when that slice lands.
"""

from __future__ import annotations

import asyncio
import inspect
import time
from collections import deque
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field

from istari.agent.charter import CHARTER
from istari.tokens import DEFAULT_MAX_TOKENS, estimate_tokens

from .journal import Journal, JournalEntry

type TaskState = Literal["pending", "running", "answered", "failed"]

DEFAULT_SCRATCHPAD_TOKENS: Final[int] = 4_096
"""What a run's transcript is expected to grow by.

The tool caps were sized for this: one result may take a sixth of a slot, and a
run is expected to spend well under eight of them. It is a budget rather than a
guarantee - a run that reads wide can still exhaust a slot, and then the context
budget refuses the next read so the run can report instead of overflowing.
"""

DEFAULT_SCHEMA_TOKENS: Final[int] = 574
"""What the tool schemas and the report schema cost a prompt.

Measured from the real schemas - three read tools and Artifact, as the model's
chat template renders them - rather than guessed, and kept honest by a test that
recomputes it and allows a tenth either way, because the number is an estimate
of a prompt no tokenizer here can count.
"""

DEFAULT_OVERHEAD_TOKENS: Final[int] = DEFAULT_SCHEMA_TOKENS + DEFAULT_MAX_TOKENS
"""What a slot holds before the transcript starts: the schemas, and one call's output."""


class Task(BaseModel):
    """One unit of work handed to one agent."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    prompt: str = Field(description="What the agent is asked to do.")
    root: str = Field(description="Repository root the agent may read.")
    state: TaskState = "pending"


class Outcome(BaseModel):
    """What a runner reports back. The runner judges; the scheduler records."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    state: Literal["answered", "failed"]
    detail: str = Field(default="", description="Why, in one line.")


class TaskResult(BaseModel):
    """A finished task, and why it ended that way."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    task: Task
    detail: str = Field(default="", description="Why, in one line.")


TaskRunner = Callable[[Task], Awaitable[Outcome]]
StartSink = Callable[[Task], Awaitable[None] | None]
FinishSink = Callable[[TaskResult], Awaitable[None] | None]


async def _emit(sink: Callable[..., Awaitable[None] | None] | None, value: object) -> None:
    if sink is None:
        return
    result = sink(value)
    if inspect.isawaitable(result):
        await result


class Scheduler:
    """Hands tasks to slots and records what came back."""

    def __init__(self, *, slots: int = 4, ctx_per_slot: int = 8192,
                 charter: str = CHARTER,
                 scratchpad_tokens: int = DEFAULT_SCRATCHPAD_TOKENS,
                 overhead_tokens: int = DEFAULT_OVERHEAD_TOKENS,
                 journal: Journal | None = None) -> None:
        self.slots = slots
        self.ctx_per_slot = ctx_per_slot
        self.charter = charter
        self.scratchpad_tokens = scratchpad_tokens
        self.overhead_tokens = overhead_tokens
        self.journal = journal
        self._queue: deque[Task] = deque()
        self._running: dict[str, Task] = {}
        self._results: dict[str, TaskResult] = {}
        self._seen: set[str] = set()

    # ---------- admission ----------

    def required_tokens(self, prompt: str) -> int:
        """What one run of this prompt needs in a slot, in tokens.

        The charter, the prompt, the schemas the model is shown, the output one
        call may produce, and the transcript the run is expected to grow by. The
        first version left out the schemas and the output: it admitted every
        run of a measured slice at about 4,300 of 8,192 tokens, and three of the
        eight then exhausted the slot this check exists to protect.
        """
        return (estimate_tokens(self.charter) + estimate_tokens(prompt)
                + self.overhead_tokens + self.scratchpad_tokens)

    def _check_admissible(self, task: Task, seen: set[str]) -> None:
        if task.state != "pending":
            raise ValueError(f"task {task.id!r} is {task.state}, not pending")
        if task.id in seen:
            raise ValueError(f"task {task.id!r} was already submitted")
        if not Path(task.root).is_dir():
            raise ValueError(f"task {task.id!r} has no directory at {task.root!r}")
        needed = self.required_tokens(task.prompt)
        if needed > self.ctx_per_slot:
            raise ValueError(
                f"task {task.id!r} needs about {needed} tokens of a "
                f"{self.ctx_per_slot}-token slot "
                f"({estimate_tokens(self.charter)} charter + "
                f"{estimate_tokens(task.prompt)} prompt + {self.overhead_tokens} schemas and output + "
                f"{self.scratchpad_tokens} scratchpad); "
                "shorten the prompt or raise the context per slot")

    async def submit(self, task: Task) -> None:
        """Queue a task.

        Refuses one whose prompt plus scratchpad cannot fit a slot, rather than
        discovering it as a context overflow mid-run. Also refuses a duplicate
        id, a task that is not pending, and a root that is not a directory:
        all three are cheap to refuse and expensive to discover later.
        """
        await self.submit_many([task])

    async def submit_many(self, tasks: Sequence[Task]) -> None:
        """Admit a whole batch before queueing or journaling any of it.

        Validating as we append leaves the earlier tasks queued or journalled
        when a later one is refused, so a caller learns about the bad task only
        after a partial batch exists. Every task is checked against the same
        snapshot first, then the whole batch is committed to the queue.
        """
        batch = list(tasks)
        if not batch:
            return
        admitted = set(self._seen)
        for task in batch:
            self._check_admissible(task, admitted)
            admitted.add(task.id)
        for task in batch:
            self._seen.add(task.id)
        self._queue.extend(batch)
        for task in batch:
            await self._journal(task.id, f"queued: {task.prompt[:120]}")

    # ---------- dispatch ----------

    async def next(self) -> Task | None:
        """The next pending task, or None when the queue is empty.

        Handing a task out marks it running, so it cannot be dispatched twice;
        finish() is what gives the slot back. run() is the bounded entry point -
        it starts exactly `slots` workers - so a caller using next() directly
        is responsible for its own bound.
        """
        if not self._queue:
            return None
        task = self._queue.popleft().model_copy(update={"state": "running"})
        self._running[task.id] = task
        await self._journal(task.id, "started")
        return task

    def _complete(self, task: Task, outcome: Outcome) -> TaskResult:
        """Record the result and give the slot back, before any await can fail."""
        if self._running.pop(task.id, None) is None:
            raise ValueError(f"task {task.id!r} is not running")
        result = TaskResult(task=task.model_copy(update={"state": outcome.state}),
                            detail=outcome.detail)
        self._results[task.id] = result
        return result

    async def _journal_outcome(self, task_id: str, outcome: Outcome) -> None:
        await self._journal(task_id, f"{outcome.state}: {outcome.detail}"
                            if outcome.detail else outcome.state)

    async def finish(self, task_id: str, outcome: Outcome) -> TaskResult:
        """Record what came back for a running task."""
        task = self._running.get(task_id)
        if task is None:
            raise ValueError(f"task {task_id!r} is not running")
        result = self._complete(task, outcome)
        await self._journal_outcome(task_id, outcome)
        return result

    async def run(self, runner: TaskRunner, *, on_start: StartSink | None = None,
                  on_finish: FinishSink | None = None) -> list[TaskResult]:
        """Run every queued task, at most `slots` at a time.

        `slots` workers pull from one queue, so a slow task cannot hold up the
        others and a fast one cannot take a second slot. Results come back in
        submission order, which is the order a caller can reason about. One
        agent failing does not stop the rest: the failure is recorded as that
        task's outcome.
        """
        order = [task.id for task in self._queue]

        async def worker() -> None:
            while (task := await self.next()) is not None:
                await self._run_one(task, runner, on_start, on_finish)

        workers = [asyncio.create_task(worker())
                   for _ in range(min(self.slots, len(self._queue)))]
        if workers:
            try:
                await asyncio.gather(*workers)
            except BaseException:
                # Cancel the rest and let each in-flight task record its
                # cancellation before the error leaves run().
                for running_worker in workers:
                    running_worker.cancel()
                await asyncio.gather(*workers, return_exceptions=True)
                raise
        return [self._results[task_id] for task_id in order if task_id in self._results]

    async def _outcome(self, task: Task, runner: TaskRunner,
                       on_start: StartSink | None) -> Outcome:
        try:
            await _emit(on_start, task)
        except Exception as exc:  # noqa: BLE001 - a failed sink is this task failing
            return Outcome(state="failed",
                           detail=f"on_start failed: {type(exc).__name__}: {exc}")
        try:
            return await runner(task)
        except Exception as exc:  # noqa: BLE001 - one agent failing must not stop the swarm
            return Outcome(state="failed", detail=f"{type(exc).__name__}: {exc}")

    async def _finish_cancelled(self, task: Task, on_finish: FinishSink | None) -> None:
        running = self._running.get(task.id)
        if running is None:
            return
        outcome = Outcome(state="failed", detail="cancelled")
        result = self._complete(running, outcome)
        try:
            await self._journal_outcome(task.id, outcome)
            await _emit(on_finish, result)
        except Exception:  # noqa: BLE001 - cancellation is the error that matters here
            pass

    async def _run_one(self, task: Task, runner: TaskRunner, on_start: StartSink | None,
                       on_finish: FinishSink | None) -> None:
        try:
            outcome = await self._outcome(task, runner, on_start)
        except asyncio.CancelledError:
            await self._finish_cancelled(task, on_finish)
            raise
        result = self._complete(task, outcome)
        await self._journal_outcome(task.id, outcome)
        try:
            await _emit(on_finish, result)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - a late sink failure still must not wedge a slot
            failure = Outcome(state="failed",
                              detail=f"on_finish failed: {type(exc).__name__}: {exc}")
            failed = TaskResult(task=result.task.model_copy(update={"state": failure.state}),
                                detail=failure.detail)
            self._results[task.id] = failed
            await self._journal_outcome(task.id, failure)

    @property
    def results(self) -> list[TaskResult]:
        """Every finished task, in the order they finished."""
        return list(self._results.values())

    async def _journal(self, task_id: str, detail: str) -> None:
        if self.journal is None:
            return
        await self.journal.append(JournalEntry(kind="task", agent=task_id,
                                              detail=detail, at=time.time()))
