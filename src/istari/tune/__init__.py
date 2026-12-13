"""What a fine-tune is measured against: a question set, and the key that judges it.

Nothing here trains anything. The set is the yardstick - questions about this
repository whose answers are checkable facts - so that a later step can say what
a model got right and wrong without asking another model for an opinion.
"""

from .tasks import (
    DEFAULT_TASKS,
    AnswerKey,
    Task,
    check_answer,
    cites,
    lint_key,
    lint_tasks,
    load_tasks,
    mentions,
    normalise,
    normalise_path,
)

__all__ = [
    "DEFAULT_TASKS",
    "AnswerKey",
    "Task",
    "check_answer",
    "cites",
    "lint_key",
    "lint_tasks",
    "load_tasks",
    "mentions",
    "normalise",
    "normalise_path",
]
