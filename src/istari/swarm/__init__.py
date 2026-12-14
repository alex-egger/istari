"""The swarm: scheduler, worktrees, merge queue, journal.

The scheduler keeps four slots busy on one server and refuses work that will not
fit in a slot. Worktrees, the merge queue and the journal are implemented and
tested against real git repositories. The piece that ties them together for
builders is istari.builder.pipeline: one task acquires a worktree, runs the
builder in it, and offers its branch to the merge queue, and `istari swarm
--build` runs that once per task.
"""

from .git import GitError, GitTimeout, changed_paths, commit_paths, git, ref_exists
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
from .worktrees import Worktree, WorktreePool

__all__ = [
    "DEFAULT_SCRATCHPAD_TOKENS",
    "EntryKind", "GitError", "GitTimeout", "Journal", "JournalEntry",
    "MergeOutcome", "MergeQueue", "MergeState",
    "Outcome", "Scheduler", "Task", "TaskResult", "TaskRunner", "TaskState",
    "Worktree", "WorktreePool",
    "changed_paths", "commit_paths", "estimate_tokens", "git", "ref_exists",
]
