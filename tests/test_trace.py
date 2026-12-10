"""One line per step, for a terminal and for a journal."""

from __future__ import annotations

from istari.agent.schema import (
    AnswerStep,
    LimitStep,
    ToolCallRecord,
    ToolCallStep,
    ToolResultStep,
)
from istari.agent.trace import format_step, summarise_step


def test_a_tool_call_is_one_line_and_takes_a_label() -> None:
    step = ToolCallStep(tools=[ToolCallRecord(name="read_file", args={"path": "a.py"})])

    assert format_step(step) == "  tool_call: read_file({'path': 'a.py'})"
    assert format_step(step, label="[task-1] ").startswith("[task-1]   tool_call: read_file")
    assert summarise_step(step) == "tool_call: read_file"


def test_a_result_is_indented_and_truncated() -> None:
    step = ToolResultStep(name="read_file", content="x" * 500)

    line = format_step(step)

    assert line.startswith("    -> read_file: ")
    assert len(line) < 200, "a tool result is a scratchpad, not a transcript"
    assert summarise_step(step) == "result: read_file"


def test_an_answer_is_truncated_both_ways() -> None:
    step = AnswerStep(content="y" * 500)

    assert format_step(step).startswith("  answer: ")
    assert len(format_step(step)) < 220
    assert summarise_step(step).startswith("answer: ")


def test_a_limit_note_never_reads_as_an_answer() -> None:
    step = LimitStep(detail="Tool call limit reached: run limit exceeded (7/6 calls).")

    line = format_step(step)

    assert line.startswith("  limit: ")
    assert "answer" not in line
    assert summarise_step(step).startswith("limit: ")
