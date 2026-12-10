"""The swarm: scheduler, worktrees, merge queue, journal.

Worktrees, the merge queue and the journal are implemented and tested against
real git repositories. The scheduler is still a contract: it needs the shared
server that the next slice adds, and until then one agent per process is the
honest limit.

The measurements that size all of this are done - one 4-slot instance beats any
split of this machine by 2-3x, and prefill dominates every step - so the shape
is known even where the code is not there yet.
"""

from .git import GitError, changed_paths, commit_paths, git, ref_exists
from .journal import EntryKind, Journal, JournalEntry
from .merge import MergeOutcome, MergeQueue, MergeState
from .scheduler import Scheduler, Task, TaskState
from .worktrees import Worktree, WorktreePool

__all__ = [
    "EntryKind", "GitError", "Journal", "JournalEntry",
    "MergeOutcome", "MergeQueue", "MergeState",
    "Scheduler", "Task", "TaskState",
    "Worktree", "WorktreePool",
    "changed_paths", "commit_paths", "git", "ref_exists",
]
