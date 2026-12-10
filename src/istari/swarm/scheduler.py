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
import math
import time
from collections import deque
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field

from istari.agent.charter import CHARTER

from .journal import Journal, JournalEntry

type TaskState = Literal["pending", "running", "answered", "failed"]

CHARS_PER_TOKEN: Final[float] = 3.5

DEFAULT_SCRATCHPAD_TOKENS: Final[int] = 4_096
"""What a run's transcript is expected to grow by.

The tool caps were sized for this: a read defaults to 2 KB and a search to 20
matches of 160 characters, because six 8 KB reads asked for 8480 tokens of an
8192-token slot. It is a budget rather than a guarantee - eight wide searches
can still exhaust a slot, and then the run stops as context_exhausted, which is
a named outcome rather than a crash.
"""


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


def estimate_tokens(text: str) -> int:
    """Tokens for text, without a tokenizer.

    A character ratio is the honest answer: the scheduler has no model's
    tokenizer, and a crude estimate is only dangerous when it is optimistic.
    3.5 characters per token is conservative for English and code, so the
    estimate errs towards refusing work that would have fitted.
    """
    return math.ceil(len(text) / CHARS_PER_TOKEN)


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
                 journal: Journal | None = None) -> None:
        self.slots = slots
        self.ctx_per_slot = ctx_per_slot
        self.charter = charter
        self.scratchpad_tokens = scratchpad_tokens
        self.journal = journal
        self._queue: deque[Task] = deque()
        self._running: dict[str, Task] = {}
        self._results: dict[str, TaskResult] = {}
        self._seen: set[str] = set()

    # ---------- admission ----------

    def required_tokens(self, prompt: str) -> int:
        """What one run of this prompt needs in a slot, in tokens."""
        return (estimate_tokens(self.charter) + estimate_tokens(prompt)
                + self.scratchpad_tokens)

    async def submit(self, task: Task) -> None:
        """Queue a task.

        Refuses one whose prompt plus scratchpad cannot fit a slot, rather than
        discovering it as a context overflow mid-run. Also refuses a duplicate
        id, a task that is not pending, and a root that is not a directory:
        all three are cheap to refuse and expensive to discover later.
        """
        if task.state != "pending":
            raise ValueError(f"task {task.id!r} is {task.state}, not pending")
        if task.id in self._seen:
            raise ValueError(f"task {task.id!r} was already submitted")
        if not Path(task.root).is_dir():
            raise ValueError(f"task {task.id!r} has no directory at {task.root!r}")
        needed = self.required_tokens(task.prompt)
        if needed > self.ctx_per_slot:
            raise ValueError(
                f"task {task.id!r} needs about {needed} tokens of a "
                f"{self.ctx_per_slot}-token slot "
                f"({estimate_tokens(self.charter)} charter + "
                f"{estimate_tokens(task.prompt)} prompt + {self.scratchpad_tokens} scratchpad); "
                "shorten the prompt or raise the context per slot")
        self._seen.add(task.id)
        self._queue.append(task)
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

    async def finish(self, task_id: str, outcome: Outcome) -> TaskResult:
        """Record what came back for a running task."""
        task = self._running.pop(task_id, None)
        if task is None:
            raise ValueError(f"task {task_id!r} is not running")
        result = TaskResult(task=task.model_copy(update={"state": outcome.state}),
                            detail=outcome.detail)
        self._results[task_id] = result
        await self._journal(task_id, f"{outcome.state}: {outcome.detail}"
                            if outcome.detail else outcome.state)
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
            await asyncio.gather(*workers)
        return [self._results[task_id] for task_id in order if task_id in self._results]

    async def _run_one(self, task: Task, runner: TaskRunner, on_start: StartSink | None,
                       on_finish: FinishSink | None) -> None:
        await _emit(on_start, task)
        try:
            outcome = await runner(task)
        except Exception as exc:  # noqa: BLE001 - one agent failing must not stop the swarm
            outcome = Outcome(state="failed", detail=f"{type(exc).__name__}: {exc}")
        result = await self.finish(task.id, outcome)
        await _emit(on_finish, result)

    @property
    def results(self) -> list[TaskResult]:
        """Every finished task, in the order they finished."""
        return list(self._results.values())

    async def _journal(self, task_id: str, detail: str) -> None:
        if self.journal is None:
            return
        await self.journal.append(JournalEntry(kind="task", agent=task_id,
                                              detail=detail, at=time.time()))
