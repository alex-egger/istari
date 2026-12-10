"""The scheduler: what runs next, and on which slot.

Sized by measurement rather than ambition. On this machine a swarm is one
server, four slots and twelve threads, and prefill dominates every step - so
the scheduler's job is to keep four slots busy and to refuse work that will not
fit in a slot's context.

Contracts only: nothing here is implemented yet.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

type TaskState = Literal["pending", "running", "answered", "failed"]


class Task(BaseModel):
    """One unit of work handed to one agent."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    prompt: str = Field(description="What the agent is asked to do.")
    root: str = Field(description="Repository root the agent may read.")
    state: TaskState = "pending"


class Scheduler:
    """Hands tasks to slots and records what came back."""

    def __init__(self, *, slots: int = 4) -> None:
        self.slots = slots

    async def submit(self, task: Task) -> None:
        """Queue a task.

        Refuses one whose prompt plus scratchpad cannot fit a slot, rather
        than discovering it as a context overflow mid-run.
        """
        raise NotImplementedError("task submission is not implemented yet")

    async def next(self) -> Task | None:
        """The next pending task, or None when the queue is empty."""
        raise NotImplementedError("task dispatch is not implemented yet")
