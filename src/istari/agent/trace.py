"""What a run shows while it happens: a step as one line, a model call as it arrives.

Three front ends need the step line - the investigator, the builder and the
swarm - and the swarm needs it labelled, because its agents interleave. One
implementation with a label argument beats three copies of the same match
statement, and print_step is here so that none of them re-implements the flush
either.

StreamPrinter is the other half: what a model call looks like while it is
happening rather than after it has finished.

result_outcome is made here too, and stored on the step: a screen has room for
one line about a tool result, and the line is only right when it is made from
the whole payload rather than from the 500 characters a step keeps.
"""

from __future__ import annotations

import asyncio
import sys
import time
from collections.abc import Mapping
from typing import Any, Final, TextIO

from .schema import AnswerStep, LimitStep, StepRecord, ToolCallStep, ToolResultStep
from .stream import CallFinished, CallStarted, StreamEvent, Token

MAX_ANSWER_CHARS: Final[int] = 200
MAX_RESULT_CHARS: Final[int] = 120
MAX_DETAIL_CHARS: Final[int] = 200

CLOCK_INTERVAL_S: Final[float] = 0.1
"""How often the notice is rewritten while a model call is still thinking."""

ERASE_LINE: Final[str] = "\r\x1b[2K"
"""Carriage return, then erase to the end of the line: what a terminal understands."""


def result_outcome(name: str, result: Mapping[str, Any] | None, *,
                    withheld: bool = False) -> str:
    """What one tool result says, in a line, without the payload.

    A step keeps 500 characters of a result and a screen has room for one line.
    The line is made here, where the whole payload is, rather than by each
    screen parsing a truncated prefix: the sizes and counts come out right, and
    nothing of a file's content comes out at all. A result that is not JSON has
    no line, and a screen shows what it has.
    """
    if result is None:
        return ""
    if result.get("ok") is not True:
        return f"error: {result.get('error', 'the call failed')}"
    more = " · more" if result.get("truncated") else ""
    match name:
        case "read_file":
            if withheld:
                return "content withheld"
            if result.get("already_read"):
                return f"already read · continue at {result.get('next_offset', 0)}"
            content = result.get("content")
            size = len(content) if isinstance(content, str) else 0
            tail = (f" · more at {result.get('next_offset', 0)}" if result.get("truncated")
                    else " · whole file")
            return f"{size:,} characters{tail}"
        case "list_dir":
            entries = result.get("entries")
            total = result.get("total_entries", len(entries) if isinstance(entries, list) else 0)
            return f"{total:,} entries{more}"
        case "search":
            matches = result.get("matches")
            hits = matches if isinstance(matches, list) else []
            files = {match.get("path") for match in hits if isinstance(match, dict)}
            return f"{len(hits)} matches in {len(files)} files{more}"
        case "write_file":
            verb = "created" if result.get("created") else "replaced"
            return f"{verb} · {result.get('bytes_written', 0):,} bytes"
        case "edit_file":
            return f"edited · {result.get('bytes_written', 0):,} bytes"
    return "ok"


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


class StreamPrinter:
    """A model call as it happens: a clock while the model thinks, pieces once it speaks.

    The clock is the point. No piece exists during a prefill, so a stream alone
    leaves a slow call looking like a hung one; a line that says how long the
    call has been running does not. On a terminal the line is rewritten in
    place. Redirected to a file it is written once, because a file has no
    cursor to rewrite with.

    width turns the pieces into labelled lines of at most that many characters
    and keeps no clock, which is what a swarm needs: its agents interleave, and
    one agent's report cut by another's is unreadable.
    """

    def __init__(self, *, label: str = "", width: int | None = None,
                 out: TextIO | None = None, interval: float = CLOCK_INTERVAL_S) -> None:
        self._label = label
        self._width = width
        self._out = out if out is not None else sys.stdout
        self._interval = interval
        self._clock: asyncio.Task[None] | None = None
        self._started = 0.0
        self._buffer = ""
        self._open = False  # something has been written that no newline ends yet

    def __enter__(self) -> StreamPrinter:
        return self

    def __exit__(self, *exc: object) -> None:
        self._finish()

    def __call__(self, event: StreamEvent) -> None:
        match event:
            case CallStarted():
                self._begin()
            case Token():
                self._piece(event)
            case CallFinished():
                self._finish()

    # ---------- one model call ----------

    def _begin(self) -> None:
        self._finish()
        if self._width is not None or not self._out.isatty():
            self._write(f"{self._label}calling the model\n")
            return
        self._started = time.monotonic()
        self._write(f"{self._label}calling the model   0.0s")
        self._open = True
        try:
            self._clock = asyncio.create_task(self._tick())
        except RuntimeError:
            # No loop to run a clock on: the notice itself is the whole of it.
            self._clock = None

    async def _tick(self) -> None:
        """Rewrite the notice with how long the call has been running."""
        while True:
            await asyncio.sleep(self._interval)
            self._write(f"\r{self._label}calling the model  "
                        f"{time.monotonic() - self._started:4.1f}s")

    def _piece(self, token: Token) -> None:
        self._halt()
        if self._width is not None:
            self._lines(token)
            return
        if token.tool is not None:
            self._end_line()
            self._write(f"{self._label}  {token.tool} ")
            self._open = True
        if token.text:
            self._write(token.text)
            self._open = True

    def _lines(self, token: Token) -> None:
        if token.tool is not None:
            self._flush()
            self._buffer = f"{token.tool} "
        self._buffer += token.text
        while self._width is not None and len(self._buffer) >= self._width:
            self._write(f"{self._label}{self._buffer[:self._width]}\n")
            self._buffer = self._buffer[self._width:]

    def _finish(self) -> None:
        self._halt()
        self._flush()
        self._end_line()

    # ---------- the line under the pieces ----------

    def _halt(self) -> None:
        """Stop the clock, and take its line back."""
        task, self._clock = self._clock, None
        if task is None:
            return
        task.cancel()
        self._write(ERASE_LINE)
        self._open = False

    def _flush(self) -> None:
        if self._buffer:
            self._write(f"{self._label}{self._buffer}\n")
            self._buffer = ""

    def _end_line(self) -> None:
        if self._open:
            self._write("\n")
            self._open = False

    def _write(self, text: str) -> None:
        self._out.write(text)
        self._out.flush()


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
