"""The TUI against a fake harness: no model, no server, no terminal."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path

from fake_harness import FakeHarness
from textual.widgets import DataTable, Input, RichLog, TabbedContent, TextArea

from istari.harness import RunResult, StepSink
from istari.tui.app import IstariApp


class BrokenHarness(FakeHarness):
    """What a server that died mid-run looks like from the pane's side."""

    async def ask(self, task: str, *, on_step: StepSink | None = None) -> RunResult:
        self.asked.append(task)
        raise RuntimeError("server went away")


class HangingHarness(FakeHarness):
    """A run that never finishes, so quitting has something to abandon."""

    def __init__(self, root: Path, seen: list[str]) -> None:
        super().__init__(root)
        self.seen = seen

    async def ask(self, task: str, *, on_step: StepSink | None = None) -> RunResult:
        self.asked.append(task)
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            self.seen.append("run unwound")
            raise
        raise AssertionError("the event is never set")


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
        assert "> what is this?" in text
        assert "tool_call: search" in text, "every step is shown as it happens"
        assert "stopped: answered" in text
        assert "PASS  produced" in text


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
