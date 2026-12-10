"""The swarm: scheduler, worktrees, merge queue, journal, shared server.

The scheduler keeps four slots busy on one server and refuses work that will not
fit in a slot. Worktrees, the merge queue and the journal are implemented and
tested against real git repositories. What is still missing is the piece that
ties them together for builders: a swarm task that acquires a worktree, runs the
builder in it, and submits the branch to the merge queue.
"""

from .git import GitError, changed_paths, commit_paths, git, ref_exists
from .journal import EntryKind, Journal, JournalEntry
from .merge import MergeOutcome, MergeQueue, MergeState
from .scheduler import (
    DEFAULT_SCRATCHPAD_TOKENS,
    Outcome,
    Scheduler,
    Task,
    TaskResult,
    TaskRunner,
    TaskState,
    estimate_tokens,
)
from .server import shared_server
from .worktrees import Worktree, WorktreePool

__all__ = [
    "DEFAULT_SCRATCHPAD_TOKENS",
    "EntryKind", "GitError", "Journal", "JournalEntry",
    "MergeOutcome", "MergeQueue", "MergeState",
    "Outcome", "Scheduler", "Task", "TaskResult", "TaskRunner", "TaskState",
    "Worktree", "WorktreePool",
    "changed_paths", "commit_paths", "estimate_tokens", "git", "ref_exists",
    "shared_server",
]
