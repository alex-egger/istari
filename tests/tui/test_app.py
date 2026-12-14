"""The TUI against a fake harness: no model, no server, no terminal."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pytest
from textual.widgets import DataTable, Input, RichLog, Static, TabbedContent, TextArea

from istari.agent.schema import ToolCallRecord, ToolCallStep, ToolResultStep
from istari.agent.stream import CallFinished, CallStarted, Token, TokenSink
from istari.harness import RunResult, StepSink, SwarmResult
from istari.tui import render
from istari.tui.app import LIVE_CHARS, IstariApp, ModelLine, ReportDraft
from tests.support.fake_harness import PASSING, FakeHarness, passing_run


class BrokenHarness(FakeHarness):
    """What a server that died mid-run looks like from the pane's side."""

    async def ask(self, task: str, *, on_step: StepSink | None = None,
                  on_token: TokenSink | None = None) -> RunResult:
        self.asked.append(task)
        raise RuntimeError("server went away")


class HangingHarness(FakeHarness):
    """A run that never finishes, so quitting has something to abandon."""

    def __init__(self, root: Path, seen: list[str]) -> None:
        super().__init__(root)
        self.seen = seen

    async def ask(self, task: str, *, on_step: StepSink | None = None,
                  on_token: TokenSink | None = None) -> RunResult:
        self.asked.append(task)
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            self.seen.append("run unwound")
            raise
        raise AssertionError("the event is never set")


class PausingHarness(FakeHarness):
    """A model call that has started, and does not finish until it is released."""

    def __init__(self, root: Path) -> None:
        super().__init__(root)
        self.released = asyncio.Event()

    async def ask(self, task: str, *, on_step: StepSink | None = None,
                  on_token: TokenSink | None = None) -> RunResult:
        self.asked.append(task)
        assert on_token is not None
        on_token(CallStarted())
        await self.released.wait()
        on_token(Token(text='{"summary": "the answer"}', tool="Artifact"))
        on_token(CallFinished())
        return RunResult(run=passing_run(task), verdict=PASSING)


class DraftingHarness(FakeHarness):
    """A model that has begun its report and stops halfway through a sentence."""

    def __init__(self, root: Path) -> None:
        super().__init__(root)
        self.released = asyncio.Event()

    async def ask(self, task: str, *, on_step: StepSink | None = None,
                  on_token: TokenSink | None = None) -> RunResult:
        self.asked.append(task)
        assert on_token is not None
        on_token(CallStarted())
        on_token(Token(text='{"summary": "the answer is ', tool="Artifact"))
        await self.released.wait()
        on_token(Token(text='here", "files_touched": [], "risks": [], "confidence": 1.0}'))
        on_token(CallFinished())
        return RunResult(run=passing_run(task), verdict=PASSING)


class BracketsHarness(FakeHarness):
    """A model whose output contains square brackets, which are not styles."""

    def __init__(self, root: Path) -> None:
        super().__init__(root)
        self.released = asyncio.Event()

    async def ask(self, task: str, *, on_step: StepSink | None = None,
                  on_token: TokenSink | None = None) -> RunResult:
        self.asked.append(task)
        assert on_token is not None
        on_token(CallStarted())
        on_token(Token(text="see [1] and [bold]this", tool="read_file"))
        await self.released.wait()
        return RunResult(run=passing_run(task), verdict=PASSING)


class SwarmLiveHarness(FakeHarness):
    """A swarm with one task whose model call is still in flight."""

    def __init__(self, root: Path) -> None:
        super().__init__(root)
        self.released = asyncio.Event()

    async def swarm(self, tasks, *, ids=None, on_step=None, on_token=None,
                    on_start=None, on_finish=None) -> SwarmResult:
        self.swarmed = list(tasks)
        assert on_token is not None
        on_token("task-1", CallStarted())
        on_token("task-1", Token(text='{"path": "notes.md"}', tool="read_file"))
        await self.released.wait()
        raise AssertionError("the event is never set")


class WideHarness(FakeHarness):
    """A run whose one tool call is far wider than any pane."""

    async def ask(self, task: str, *, on_step: StepSink | None = None,
                  on_token: TokenSink | None = None) -> RunResult:
        self.asked.append(task)
        assert on_step is not None
        on_step(ToolCallStep(tools=[ToolCallRecord(name="search",
                                                   args={"pattern": "x" * 500})]))
        return RunResult(run=passing_run(task), verdict=PASSING)


def opener_for(harness: FakeHarness):
    @asynccontextmanager
    async def opener():
        yield harness

    return opener


def log_text(widget: RichLog) -> str:
    return "\n".join(strip.text for strip in widget.lines)


async def test_the_agent_pane_runs_a_question_and_shows_the_verdict(tmp_path: Path) -> None:
    harness = FakeHarness(tmp_path)
    app = IstariApp(opener_for(harness))

    async with app.run_test() as pilot:
        app.query_one("#agent-input", Input).value = "what is this?"
        await pilot.press("enter")
        await app.workers.wait_for_complete()
        await pilot.pause()

        assert harness.asked == ["what is this?"]
        text = log_text(app.query_one("#agent-log", RichLog))
        assert "? what is this?" in text
        assert "search  pattern=Artifact" in text, "every step is shown as it happens"
        assert "stopped: answered" in text
        assert "✓ produced" in text


async def test_the_swarm_pane_runs_every_task_and_fills_the_table(tmp_path: Path) -> None:
    harness = FakeHarness(tmp_path)
    app = IstariApp(opener_for(harness))

    async with app.run_test() as pilot:
        app.query_one(TabbedContent).active = "swarm"
        await pilot.pause()
        app.query_one("#swarm-tasks", TextArea).text = "first question\nsecond question"
        await pilot.click("#swarm-run")
        await app.workers.wait_for_complete()
        await pilot.pause()

        assert harness.swarmed == ["first question", "second question"]
        assert app.query_one("#swarm-table", DataTable).row_count == 2
        text = log_text(app.query_one("#swarm-log", RichLog))
        assert "[task-1]" in text and "[task-2]" in text, "interleaved steps stay labelled"


def test_a_model_line_is_a_clock_until_the_first_piece() -> None:
    line = ModelLine()

    line(CallStarted())
    assert str(line).startswith("calling the model")

    line(Token(text='{"summary": "the ', tool="Artifact"))
    line(Token(text='answer"}'))
    assert str(line) == 'Artifact {"summary": "the answer"}'

    line(CallStarted())
    assert str(line).startswith("calling the model"), "the next call starts the clock again"


def test_a_model_line_holds_the_end_of_a_long_call() -> None:
    line = ModelLine()

    line(Token(text="x" * (LIVE_CHARS * 3)))

    assert len(str(line)) == LIVE_CHARS, "what is arriving is what a reader wants, not what came first"


def test_a_model_line_costs_the_same_per_piece_however_long_the_call_gets() -> None:
    line = ModelLine()
    line(CallStarted())

    for _ in range(500):
        line(Token(text="0123456789"))

    assert len(line.text) == LIVE_CHARS, "a report of five thousand characters is kept by its end"


def test_a_draft_is_the_report_as_far_as_it_has_been_written() -> None:
    draft = ReportDraft()

    draft(CallStarted())
    draft(Token(text='{"summary": "the answer is '))
    assert draft.summary() == "the answer is "
    assert draft.writing()

    draft(Token(text='here", "confidence": 1.0}'))
    assert draft.summary() == "the answer is here"

    draft(CallFinished())
    assert not draft.writing(), "a report that is finished is not being written"

    draft(CallStarted())
    assert draft.summary() is None, "the next call starts a new draft"


def test_a_draft_that_is_not_a_report_says_nothing() -> None:
    draft = ReportDraft()

    draft(CallStarted())
    draft(Token(text="thinking out loud"))
    draft(Token(text='{"path": "notes.md"}', tool="read_file"))

    assert draft.summary() is None


def test_a_draft_reads_the_escapes_a_finished_summary_carries() -> None:
    draft = ReportDraft()

    draft(Token(text='{"summary": "a \\"quoted\\" word", ', tool="Artifact"))
    draft(Token(text='"confidence": 1.0}'))

    assert draft.summary() == 'a "quoted" word'


async def test_the_agent_pane_shows_a_model_call_while_it_is_happening(tmp_path: Path) -> None:
    harness = PausingHarness(tmp_path)
    app = IstariApp(opener_for(harness))

    async with app.run_test() as pilot:
        app.query_one("#agent-input", Input).value = "what is this?"
        await pilot.press("enter")
        await pilot.pause(0.3)

        live = app.query_one("#agent-live", Static)
        assert "calling the model" in str(live.content), \
            "a prefill that shows nothing looks like a hang"

        harness.released.set()
        await app.workers.wait_for_complete()
        await pilot.pause()

        assert str(live.content) == "", "the line is the call, and the call is over"


async def test_what_a_model_writes_is_shown_as_it_was_written(tmp_path: Path) -> None:
    harness = BracketsHarness(tmp_path)
    app = IstariApp(opener_for(harness))

    async with app.run_test() as pilot:
        app.query_one("#agent-input", Input).value = "what is this?"
        await pilot.press("enter")
        await pilot.pause(0.3)

        live = str(app.query_one("#agent-live", Static).content)
        assert live == "read_file see [1] and [bold]this", "a bracket is not a style"

        harness.released.set()
        await app.workers.wait_for_complete()


async def test_the_answer_pane_shows_the_report_as_it_is_written(tmp_path: Path) -> None:
    harness = DraftingHarness(tmp_path)
    app = IstariApp(opener_for(harness))

    async with app.run_test() as pilot:
        answer = app.query_one("#agent-answer", Static)
        assert render.WAITING in str(answer.content), "an empty pane says nothing"

        app.query_one("#agent-input", Input).value = "what is this?"
        await pilot.press("enter")
        await pilot.pause(0.3)

        assert str(answer.content) == "the answer is ", "the report is shown while it is written"

        harness.released.set()
        await app.workers.wait_for_complete()
        await pilot.pause()

        text = str(answer.content)
        assert text.startswith("the answer"), "the validated artifact replaces the draft"
        assert "read  nothing" in text and "confidence 1.0" in text


async def test_the_status_line_says_what_ran_and_how_long(tmp_path: Path) -> None:
    harness = FakeHarness(tmp_path)
    app = IstariApp(opener_for(harness))

    async with app.run_test() as pilot:
        app.query_one("#agent-input", Input).value = "what is this?"
        await pilot.press("enter")
        await app.workers.wait_for_complete()
        await pilot.pause()

        status = str(app.query_one("#agent-status", Static).content)
        assert "fake" in status and "stopped: answered" in status
        assert "verdict: PASS" in status and "1 model call" in status


async def test_a_step_wider_than_the_pane_is_cut_rather_than_wrapped(tmp_path: Path) -> None:
    harness = WideHarness(tmp_path)
    app = IstariApp(opener_for(harness))

    async with app.run_test(size=(100, 30)) as pilot:
        app.query_one("#agent-input", Input).value = "what is this?"
        await pilot.press("enter")
        await app.workers.wait_for_complete()
        await pilot.pause()

        log = app.query_one("#agent-log", RichLog)
        call_lines = [strip.text for strip in log.lines if "search" in strip.text]
        assert len(call_lines) == 1, "one step is one line, however wide it is"
        assert call_lines[0].endswith("…")
        assert len(call_lines[0]) <= log.scrollable_content_region.width


def test_a_result_line_is_what_came_back() -> None:
    step = ToolResultStep(name="search", content='{"ok":true}',
                          outcome="20 matches in 7 files · more",
                          paths=["a.py"], redacted=[".env.toml"])

    assert render.result(step).plain == "  ↳ 20 matches in 7 files · more  withheld: .env.toml"


def test_a_failed_result_is_marked_as_one() -> None:
    step = ToolResultStep(name="read_file", content="{}", outcome="error: not a file: 'x'")

    assert render.result(step).plain == "  ✗ error: not a file: 'x'"


async def test_the_swarm_pane_is_shown_what_each_task_is_doing(tmp_path: Path) -> None:
    harness = FakeHarness(tmp_path)
    app = IstariApp(opener_for(harness))

    async with app.run_test() as pilot:
        app.query_one(TabbedContent).active = "swarm"
        await pilot.pause()
        app.query_one("#swarm-tasks", TextArea).text = "first question\nsecond question"
        await pilot.click("#swarm-run")
        await app.workers.wait_for_complete()
        await pilot.pause()

        assert harness.streamed == ["task-1", "task-2"]


async def test_the_swarm_live_line_keeps_its_task_label(tmp_path: Path) -> None:
    harness = SwarmLiveHarness(tmp_path)
    app = IstariApp(opener_for(harness))

    async with app.run_test() as pilot:
        app.query_one(TabbedContent).active = "swarm"
        await pilot.pause()
        app.query_one("#swarm-tasks", TextArea).text = "first question"
        await pilot.click("#swarm-run")
        await pilot.pause(0.3)

        live = str(app.query_one("#swarm-live", Static).content)
        assert live == '[task-1] read_file {"path": "notes.md"}'

        harness.released.set()
        await app.workers.wait_for_complete()


async def test_the_swarm_table_adds_each_row_once(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A task that starts and finishes updates its row; it does not rebuild the table."""
    harness = FakeHarness(tmp_path)
    app = IstariApp(opener_for(harness))
    added = 0
    original = DataTable.add_row

    def counted(self: DataTable, *args: Any, **kwargs: Any) -> Any:
        nonlocal added
        added += 1
        return original(self, *args, **kwargs)

    monkeypatch.setattr(DataTable, "add_row", counted)

    async with app.run_test() as pilot:
        app.query_one(TabbedContent).active = "swarm"
        await pilot.pause()
        app.query_one("#swarm-tasks", TextArea).text = "first question\nsecond question"
        await pilot.click("#swarm-run")
        await app.workers.wait_for_complete()
        await pilot.pause()

        table = app.query_one("#swarm-table", DataTable)
        assert table.row_count == 2
        assert added == 2, "four events for two tasks, and two rows"

        cells = {str(key.value): [getattr(cell, "plain", cell) for cell in table.get_row(key)]
                 for key in table.rows}
        assert cells["task-1"][1:3] == ["answered", "PASS"]


async def test_both_panes_share_one_harness(tmp_path: Path) -> None:
    harness = FakeHarness(tmp_path)
    opened: list[FakeHarness] = []

    @asynccontextmanager
    async def opener():
        opened.append(harness)
        yield harness

    app = IstariApp(opener)

    async with app.run_test():
        first = await app.harness()
        second = await app.harness()

        assert first is second
        assert len(opened) == 1, "a second server would only split the same cores"


async def test_leaving_stops_the_server(tmp_path: Path) -> None:
    closed: list[bool] = []

    @asynccontextmanager
    async def opener():
        try:
            yield FakeHarness(tmp_path)
        finally:
            closed.append(True)

    app = IstariApp(opener)

    async with app.run_test() as pilot:
        await app.harness()
        await pilot.press("ctrl+q")
        await pilot.pause()

    assert closed == [True], "a leaked llama-server holds the model in memory"


async def test_quitting_mid_run_stops_the_server_once_the_run_has_unwound(
        tmp_path: Path) -> None:
    seen: list[str] = []
    harness = HangingHarness(tmp_path, seen)

    @asynccontextmanager
    async def opener():
        try:
            yield harness
        finally:
            seen.append("server stopped")

    app = IstariApp(opener)

    async with app.run_test() as pilot:
        app.query_one("#agent-input", Input).value = "a question that never ends"
        await pilot.press("enter")
        await pilot.pause()
        await pilot.press("ctrl+q")
        await pilot.pause()

    assert seen == ["run unwound", "server stopped"], (
        "a request still in flight against a server that is going away looks like a model fault")


async def test_a_missing_manifest_is_a_message_not_a_crash(tmp_path: Path) -> None:
    @asynccontextmanager
    async def opener():
        raise SystemExit("occ-4b is not in the manifest")
        yield FakeHarness(tmp_path)  # pragma: no cover - never reached

    app = IstariApp(opener)

    async with app.run_test() as pilot:
        app.query_one("#agent-input", Input).value = "anything"
        await pilot.press("enter")
        await app.workers.wait_for_complete()
        await pilot.pause()

        assert "cannot start: occ-4b is not in the manifest" in log_text(
            app.query_one("#agent-log", RichLog))


async def test_a_failing_run_is_a_message_not_a_crash(tmp_path: Path) -> None:
    harness = BrokenHarness(tmp_path)
    app = IstariApp(opener_for(harness))

    async with app.run_test() as pilot:
        app.query_one("#agent-input", Input).value = "anything"
        await pilot.press("enter")
        await app.workers.wait_for_complete()
        await pilot.pause()

        assert "failed: server went away" in log_text(app.query_one("#agent-log", RichLog))
        assert "server went away" in str(app.query_one("#agent-answer", Static).content)


async def test_switching_tabs_moves_focus_into_the_visible_pane(tmp_path: Path) -> None:
    app = IstariApp(opener_for(FakeHarness(tmp_path)))

    async with app.run_test() as pilot:
        tabs = app.query_one(TabbedContent)
        assert app.focused is app.query_one("#agent-input", Input)

        tabs.active = "swarm"
        await pilot.pause()
        assert tabs.active == "swarm", "the pane's own focus must not flip the tab back"
        assert isinstance(app.focused, TextArea), "keys must not reach an input nobody can see"

        tabs.active = "agent"
        await pilot.pause()
        assert app.focused is app.query_one("#agent-input", Input)
