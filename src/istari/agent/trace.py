"""Turning a step into one line of output.

Three front ends need this - the investigator, the builder and the swarm - and
the swarm needs it labelled, because its agents interleave. One implementation
with a label argument beats three copies of the same match statement, and
print_step is here so that none of them re-implements the flush either.
"""

from __future__ import annotations

from typing import Final

from .schema import AnswerStep, LimitStep, StepRecord, ToolCallStep, ToolResultStep

MAX_ANSWER_CHARS: Final[int] = 200
MAX_RESULT_CHARS: Final[int] = 120
MAX_DETAIL_CHARS: Final[int] = 200


def format_step(step: StepRecord, *, label: str = "") -> str:
    """One line for a terminal, indented the way the agent CLIs have always indented it."""
    match step:
        case ToolCallStep(tools=calls):
            return f"{label}  tool_call: " + ", ".join(f"{c.name}({c.args})" for c in calls)
        case ToolResultStep(name=name, content=content):
            return f"{label}    -> {name}: {content[:MAX_RESULT_CHARS]}"
        case AnswerStep(content=content):
            return f"{label}  answer: {content[:MAX_ANSWER_CHARS]}"
        case LimitStep(detail=detail):
            return f"{label}  limit: {detail[:MAX_DETAIL_CHARS]}"
    return f"{label}  step"


def print_step(step: StepRecord, *, label: str = "") -> None:
    """One line, written as it happens: a long run is watched, not read afterwards."""
    print(format_step(step, label=label), flush=True)


def summarise_step(step: StepRecord) -> str:
    """One line for a journal: what happened, without the payload."""
    match step:
        case ToolCallStep(tools=calls):
            return "tool_call: " + ", ".join(c.name for c in calls)
        case ToolResultStep(name=name):
            return f"result: {name}"
        case AnswerStep(content=content):
            return f"answer: {content[:MAX_DETAIL_CHARS]}"
        case LimitStep(detail=detail):
            return f"limit: {detail[:MAX_DETAIL_CHARS]}"
    return "step"
