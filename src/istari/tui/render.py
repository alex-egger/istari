"""How a pane draws what the harness reports: one styled line per step.

The command-line front ends print a step as a line of text for a pipe. A pane
has room for colour, for a mark that says whether a thing worked, and for a
line that is cut at the pane's edge rather than wrapped - a wrapped line of
JSON is what a log looks like when nobody drew it. That is this module: the
same steps, drawn for a screen.

Nothing here decides anything. A step is what the harness said it was, and the
paths a step says were withheld are shown because the step says so.
"""

from __future__ import annotations

import json
from typing import Any, Final

from rich.text import Text

from istari.agent.schema import (
    AnswerStep,
    Artifact,
    LimitStep,
    StepRecord,
    ToolCallRecord,
    ToolCallStep,
    ToolResultStep,
)
from istari.agent.validate import Finding

MAX_VALUE_CHARS: Final[int] = 48
"""How much of one argument a call line shows; the pane's edge cuts the line anyway."""

WAITING: Final[str] = "the agent is working; its report appears here as it is written"
"""What the answer pane says until the model writes the first words of its report."""

TOOL: Final[str] = "bold cyan"
NOTE: Final[str] = "dim"
GOOD: Final[str] = "green"
BAD: Final[str] = "red"
WARN: Final[str] = "yellow"


def _line(text: Text) -> Text:
    """One line: cut at the pane's edge with an ellipsis, never wrapped."""
    text.no_wrap = True
    text.overflow = "ellipsis"
    return text


def _start(label: str) -> Text:
    return Text(label, style=NOTE) if label else Text()


def _value(value: Any) -> str:
    """An argument as a reader would write it: bare when it is one word, quoted when it is not."""
    if isinstance(value, str):
        text = value if value and not any(char.isspace() for char in value) else json.dumps(value)
    else:
        text = json.dumps(value, ensure_ascii=False, default=str)
    return text if len(text) <= MAX_VALUE_CHARS else text[:MAX_VALUE_CHARS - 1] + "…"


def _calls(count: int) -> str:
    return f"{count} model call{'s' if count != 1 else ''}"


# ---------- a run, step by step ----------


def question(task: str) -> Text:
    return _line(Text.assemble(("? ", "bold"), (task, "bold")))


def call(record: ToolCallRecord, *, label: str = "") -> Text:
    """One tool the model asked for, and the arguments it gave."""
    line = _start(label)
    line.append("● ", style=TOOL)
    line.append(record.name, style=TOOL)
    for key, value in record.args.items():
        line.append(f"  {key}=", style=NOTE)
        line.append(_value(value))
    if record.redacted:
        line.append(f"  withheld: {', '.join(record.redacted)}", style=WARN)
    return _line(line)


def result(step: ToolResultStep, *, label: str = "") -> Text:
    """What one tool call came back with, in the line the step made for it."""
    failed = step.outcome.startswith("error")
    line = _start(label)
    line.append("  ✗ " if failed else "  ↳ ", style=BAD if failed else NOTE)
    line.append(step.outcome or " ".join(step.content.split()), style=BAD if failed else NOTE)
    if step.redacted:
        line.append(f"  withheld: {', '.join(step.redacted)}", style=WARN)
    return _line(line)


def limit(step: LimitStep, *, label: str = "") -> Text:
    """A note the harness wrote: a budget warning, a refusal. Never the agent's own words."""
    return _line(Text.assemble((f"{label}! ", WARN), (step.detail, WARN)))


def answer(step: AnswerStep, *, label: str = "") -> Text:
    """Prose the model wrote without calling a tool, which is not its report."""
    return _line(Text.assemble((f"{label}… ", NOTE), (" ".join(step.content.split()), "italic")))


def step_lines(step: StepRecord, *, label: str = "") -> list[Text]:
    """Every line one step is drawn as: a message that asked for three tools is three lines."""
    match step:
        case ToolCallStep(tools=tools):
            return [call(record, label=label) for record in tools]
        case ToolResultStep():
            return [result(step, label=label)]
        case LimitStep():
            return [limit(step, label=label)]
        case AnswerStep():
            return [answer(step, label=label)]
    return [_line(Text(f"{label}step"))]


def finding(item: Finding) -> Text:
    """One check the validator made, and what it saw."""
    style = GOOD if item.passed else BAD
    return _line(Text.assemble((("✓ " if item.passed else "✗ "), style), (item.name, style),
                               ("  ", ""), (item.detail, NOTE if item.passed else BAD)))


def stopped(reason: str, error: str | None) -> Text:
    line = Text.assemble(("stopped: ", "bold"), (reason, "bold"))
    if error:
        line.append(f"  {error}", style=BAD)
    return _line(line)


# ---------- the lines above and below the log ----------


def status(model: str, *, calls: int, seconds: float) -> Text:
    """What the status line says about a run in flight."""
    return _line(Text(f"{model}  ·  running  ·  {_calls(calls)}  ·  {seconds:.0f}s", style=NOTE))


def finished(model: str, reason: str, passed: bool, *, calls: int, seconds: float) -> Text:
    """What the status line says about a run that has ended."""
    line = Text(f"{model}  ·  stopped: {reason}  ·  verdict: ", style=NOTE)
    line.append("PASS" if passed else "FAIL", style=GOOD if passed else BAD)
    line.append(f"  ·  {_calls(calls)}  ·  {seconds:.0f}s", style=NOTE)
    return _line(line)


def draft(summary: str | None) -> Text:
    """The answer pane while a run is in flight: the report as far as it has been written."""
    return Text(summary) if summary else Text(WAITING, style=NOTE)


def artifact(artifact: Artifact) -> Text:
    """The answer a run reported: what it said, what it read, what could be wrong, how sure it is."""
    text = Text(artifact.summary)
    text.append("\n")
    text.append(f"read  {', '.join(artifact.files_touched) or 'nothing'}", style=NOTE)
    text.append(f"  ·  confidence {artifact.confidence}", style=NOTE)
    for risk in artifact.risks:
        text.append("\n")
        text.append("risk  ", style=WARN)
        text.append(risk, style=NOTE)
    return text


# ---------- a swarm's table ----------


def state(value: str) -> Text:
    """A task's state, coloured by what it means."""
    return Text(value, style={"running": WARN, "answered": GOOD, "failed": BAD}.get(value, NOTE))


def mark(passed: bool) -> Text:
    return Text("PASS" if passed else "FAIL", style=GOOD if passed else BAD)
