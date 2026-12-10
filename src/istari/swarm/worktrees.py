"""One git worktree per agent, so N agents can work in one repository.

The measurements say a swarm on this machine is one llama-server with four
slots and twelve threads: the concurrency that matters is four agents sharing
a model, not four models. Worktrees are what let those four agents touch one
checkout without stepping on each other.

Contracts only: nothing here is implemented yet.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field


class Worktree(BaseModel):
    """One agent's private checkout of the repository."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    agent: str = Field(description="Which agent owns this checkout.")
    branch: str = Field(description="Branch the agent commits to.")
    path: Path = Field(description="Where the worktree lives on disk.")


class WorktreePool:
    """Creates and removes the worktrees one run needs."""

    def __init__(self, repo: Path) -> None:
        self.repo = Path(repo)

    async def acquire(self, agent: str, branch: str) -> Worktree:
        """Add a worktree for one agent.

        Refuses a branch that already exists, rather than sharing it.
        """
        raise NotImplementedError("worktree acquisition is not implemented yet")

    async def release(self, worktree: Worktree) -> None:
        """Remove a worktree once its branch is merged or abandoned."""
        raise NotImplementedError("worktree release is not implemented yet")
