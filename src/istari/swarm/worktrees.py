"""One git worktree per agent, so N agents can work in one repository.

The measurements say a swarm on this machine is one llama-server with four
slots and twelve threads: the concurrency that matters is four agents sharing
a model, not four models. Worktrees are what let those four agents touch one
checkout without stepping on each other.

Worktrees live in <repo>/.worktrees by default, which is gitignored. An agent's
root is its own worktree, so the tools it is given cannot see the others.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from .git import GitError, ref_exists, worktree_admin


class Worktree(BaseModel):
    """One agent's private checkout of the repository."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    agent: str = Field(description="Which agent owns this checkout.")
    branch: str = Field(description="Branch the agent commits to.")
    path: Path = Field(description="Where the worktree lives on disk.")


class WorktreePool:
    """Creates and removes the worktrees one run needs."""

    def __init__(self, repo: Path, base: Path | None = None) -> None:
        self.repo = Path(repo).resolve()
        self.base = Path(base).resolve() if base is not None else self.repo / ".worktrees"

    async def acquire(self, agent: str, branch: str, *, base_ref: str = "HEAD") -> Worktree:
        """Add a worktree for one agent, on a new branch cut from base_ref.

        HEAD is the default because an agent in a swarm works on the checkout it
        was started from. A caller that will integrate the branch somewhere
        specific passes that commit instead: a branch cut from HEAD and merged
        into another branch is judged against one tree and integrated onto
        another, and the difference is exactly where a wrong merge hides.

        Refuses a branch that already exists rather than sharing it, and refuses
        a path that is already there rather than adopting somebody else's
        checkout. Both refusals are cheap; both mistakes are expensive.
        """
        if not agent or Path(agent).name != agent or agent in {".", ".."}:
            raise ValueError(f"agent name {agent!r} is not a single directory name")
        if await ref_exists(self.repo, f"refs/heads/{branch}"):
            raise ValueError(f"branch {branch!r} already exists; refusing to share it")
        path = self.base / agent
        if path.exists():
            raise ValueError(f"{path} already exists; refusing to reuse a worktree")
        self.base.mkdir(parents=True, exist_ok=True)
        await worktree_admin("worktree", "add", "-b", branch, str(path), base_ref,
                             cwd=self.repo)
        return Worktree(agent=agent, branch=branch, path=path)

    async def release(self, worktree: Worktree, *, force: bool = False) -> None:
        """Remove a worktree once its branch is merged or abandoned.

        The branch survives: the worktree is scratch space, the branch is the
        record. A worktree with uncommitted changes is refused unless force is
        set, so abandoning an agent's work is a decision rather than a default.
        """
        args = ["worktree", "remove", str(worktree.path)]
        if force:
            args.append("--force")
        try:
            await worktree_admin(*args, cwd=self.repo)
        except GitError as exc:
            raise GitError(args, exc.returncode,
                           f"{exc.stderr.strip()} (pass force=True to discard the changes)"
                           ) from exc
