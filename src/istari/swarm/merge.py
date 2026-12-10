"""The merge queue: one writer at a time, and the verdict decides.

A branch is merged only when the task that produced it passed deterministic
validation. A failed verdict is an outcome rather than an exception, so a run
keeps going with the agents that did pass.

Contracts only: nothing here is implemented yet.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from istari.agent.validate import Verdict

type MergeState = Literal["queued", "merged", "rejected", "conflict"]


class MergeOutcome(BaseModel):
    """What happened to one branch."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    branch: str
    state: MergeState
    detail: str = Field(description="Why, in one line.")


class MergeQueue:
    """Serialises merges into the target branch."""

    def __init__(self, repo: Path, target: str = "main") -> None:
        self.repo = Path(repo)
        self.target = target

    async def submit(self, branch: str, verdict: Verdict) -> MergeOutcome:
        """Queue a branch.

        A verdict that did not pass is rejected on arrival, before any git
        work happens.
        """
        raise NotImplementedError("merge submission is not implemented yet")

    async def drain(self) -> list[MergeOutcome]:
        """Merge everything queued, one at a time, and report each outcome."""
        raise NotImplementedError("merge drain is not implemented yet")
