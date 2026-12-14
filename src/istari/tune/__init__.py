"""What a fine-tune is measured against: a question set, and the evaluation that scores it.

Nothing here trains anything. The set is the yardstick - questions about this
repository whose answers are checkable facts - and the evaluation runs a model
against it: the answer key, the artifact validator and the trajectory checks
decide what they can, and a rubric judge is asked for the rest.
"""

from .judge import (
    DEFAULT_JUDGE_MODEL,
    RUBRIC_ITEMS,
    Judgement,
    Rubric,
    RubricItem,
    RubricJudge,
    rubric_digest,
)
from .score import (
    EvalRecord,
    Summary,
    append_eval,
    by_question,
    eligible,
    score_run,
    summarise,
)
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
from .trace import (
    TRACE_CHECKS,
    TraceCounts,
    check_trace,
    compact_transcript,
    trace_counts,
)

__all__ = [
    "DEFAULT_JUDGE_MODEL",
    "DEFAULT_TASKS",
    "RUBRIC_ITEMS",
    "TRACE_CHECKS",
    "AnswerKey",
    "EvalRecord",
    "Judgement",
    "Rubric",
    "RubricItem",
    "RubricJudge",
    "Summary",
    "Task",
    "TraceCounts",
    "append_eval",
    "by_question",
    "check_answer",
    "check_trace",
    "cites",
    "compact_transcript",
    "eligible",
    "lint_key",
    "lint_tasks",
    "load_tasks",
    "mentions",
    "normalise",
    "normalise_path",
    "rubric_digest",
    "score_run",
    "summarise",
    "trace_counts",
]
