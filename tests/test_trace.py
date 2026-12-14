"""One line per step, for a terminal and for a journal; a model call as it arrives."""

from __future__ import annotations

import asyncio
import io

import pytest

from istari.agent.schema import (
    AnswerStep,
    LimitStep,
    ToolCallRecord,
    ToolCallStep,
    ToolResultStep,
)
from istari.agent.stream import CallFinished, CallStarted, Token
from istari.agent.trace import (
    StreamPrinter,
    format_step,
    result_outcome,
    summarise_step,
)


class _Terminal(io.StringIO):
    """A stream that says it is a terminal, which is what lets a line be rewritten."""

    def isatty(self) -> bool:
        return True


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


# ---------- what a result says, in a line ----------

def test_a_result_outcome_is_a_size_a_count_or_an_error() -> None:
    assert result_outcome("read_file", {"ok": True, "content": "x" * 1820,
                                        "truncated": False}) == "1,820 characters · whole file"
    assert result_outcome("read_file", {"ok": True, "content": "x" * 2000, "truncated": True,
                                        "next_offset": 2000}) == "2,000 characters · more at 2000"
    assert result_outcome("read_file", {"ok": True, "already_read": True,
                                        "next_offset": 4000}) == "already read · continue at 4000"
    assert result_outcome("list_dir", {"ok": True, "entries": [], "total_entries": 34,
                                       "truncated": False}) == "34 entries"
    assert result_outcome("search", {"ok": True, "truncated": True, "matches": [
        {"path": "a.py"}, {"path": "a.py"}, {"path": "b.py"}]}) == "3 matches in 2 files · more"
    assert result_outcome("write_file", {"ok": True, "created": True,
                                         "bytes_written": 1204}) == "created · 1,204 bytes"
    assert result_outcome("edit_file", {"ok": True, "replacements": 1,
                                        "bytes_written": 40}) == "edited · 40 bytes"
    assert result_outcome("read_file", {"ok": False, "error": "not a file: 'x'"}) == (
        "error: not a file: 'x'")


def test_a_result_outcome_carries_no_content() -> None:
    secret = "sk-must-not-be-shown"
    outcome = result_outcome("read_file", {"ok": True, "content": secret, "truncated": False})

    assert secret not in outcome, "a line about a result is not the result"
    assert result_outcome("read_file", {"ok": True, "content": secret},
                          withheld=True) == "content withheld"
    assert result_outcome("read_file", None) == "", "a result that is not JSON has no line"


# ---------- a model call, while it happens ----------


def test_a_call_is_announced_and_written_as_it_arrives() -> None:
    out = io.StringIO()

    with StreamPrinter(out=out) as printer:
        printer(CallStarted())
        printer(Token(text='{"path"', tool="read_file"))
        printer(Token(text=': "notes.md"}'))
        printer(CallFinished())

    assert out.getvalue() == 'calling the model\n  read_file {"path": "notes.md"}\n'


def test_prose_is_written_without_a_tool_name() -> None:
    out = io.StringIO()

    with StreamPrinter(out=out) as printer:
        printer(CallStarted())
        printer(Token(text="It says "))
        printer(Token(text="the answer is 42."))
        printer(CallFinished())

    assert out.getvalue() == "calling the model\nIt says the answer is 42.\n"


def test_a_width_turns_pieces_into_labelled_lines() -> None:
    """A swarm's agents interleave: one agent's report must not be cut by another's."""
    out = io.StringIO()

    with StreamPrinter(label="[task-1] ", width=10, out=out) as printer:
        printer(CallStarted())
        printer(Token(text="0123456789abcdef", tool="Artifact"))
        printer(CallFinished())

    assert out.getvalue() == ("[task-1] calling the model\n"
                              "[task-1] Artifact 0\n"
                              "[task-1] 123456789a\n"
                              "[task-1] bcdef\n")


def test_leaving_the_printer_ends_the_line_it_was_writing() -> None:
    out = io.StringIO()

    with pytest.raises(RuntimeError), StreamPrinter(out=out) as printer:
        printer(CallStarted())
        printer(Token(text="half a sentence"))
        raise RuntimeError("the run failed")

    assert out.getvalue().endswith("\n")


async def test_on_a_terminal_the_notice_is_a_clock_until_the_first_piece() -> None:
    out = _Terminal()

    with StreamPrinter(out=out, interval=0.01) as printer:
        printer(CallStarted())
        await asyncio.sleep(0.1)
        printer(Token(text="the answer", tool="Artifact"))
        printer(CallFinished())

    written = out.getvalue()
    assert written.count("calling the model") >= 2, "the notice is rewritten as the call runs"
    assert "\r\x1b[2K" in written, "the clock's line is taken back before the first piece"
    assert written.endswith("  Artifact the answer\n")
