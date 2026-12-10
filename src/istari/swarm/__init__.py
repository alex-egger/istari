"""The swarm: scheduler, worktrees, merge queue, journal.

Not built yet. The measurements that will size it are done - one 4-slot
instance beats any split of this machine by 2-3x, and prefill dominates every
step - so the shape is known.

What exists here is the contract the next slice fills in. Every method raises
NotImplementedError, and nothing in the agent or the benchmark imports this
package today, so these classes cost nothing at runtime and cannot be mistaken
for working code.
"""

from .journal import EntryKind, Journal, JournalEntry
from .merge import MergeOutcome, MergeQueue, MergeState
from .scheduler import Scheduler, Task, TaskState
from .worktrees import Worktree, WorktreePool

__all__ = [
    "EntryKind", "Journal", "JournalEntry",
    "MergeOutcome", "MergeQueue", "MergeState",
    "Scheduler", "Task", "TaskState",
    "Worktree", "WorktreePool",
]
