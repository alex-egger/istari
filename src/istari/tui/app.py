"""The Textual front end: one server, an agent pane and a swarm pane.

Both panes drive the same harness, so the server starts once and is shared -
which is what the measurement that sized it says to do. The harness is opened
on first use and closed on the way out - by the quit action, or by unmount for
any other exit - so leaving cannot strand a llama-server holding the model in
memory.

Nothing here runs an agent: the panes render what the harness reports. That is
what lets the whole app be tested against a fake harness, with no model, no
server and no terminal.

Two rules keep a pane cheap. A step is one line, cut at the pane's edge rather
than wrapped, so a long result cannot turn the log into a column of JSON. And a
widget is touched only when what it shows has changed, on a timer that reads as
fast as a person does: a model that writes faster than a reader follows costs
nothing, and neither does a clock that is not running.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from collections.abc import Callable
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass, field

from rich.text import Text
from textual import events
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Vertical
from textual.widgets import (
    Button,
    DataTable,
    Footer,
    Header,
    Input,
    RichLog,
    Static,
    TabbedContent,
    TabPane,
    TextArea,
)

from istari.agent.schema import StepRecord
from istari.agent.stream import CallFinished, CallStarted, StreamEvent, Token
from istari.harness import HarnessLike
from istari.swarm.scheduler import Task, TaskResult

from . import render

HarnessOpener = Callable[[], AbstractAsyncContextManager[HarnessLike]]

TASK_GROUP = "tasks"

LIVE_INTERVAL_S = 0.1
"""How often a live line is repainted: as fast as a reader follows, not as fast as a model writes."""

LIVE_CHARS = 160
"""How much of a model call's output a live line holds: its end, which is what is arriving."""

LOG_LINES = 2_000
"""How many lines a log keeps.

A swarm of seventy-eight tasks writes thousands, and a log that only grows
pays for every line it holds, every time it is repainted.
"""


@dataclass(slots=True)
class ModelLine:
    """What one agent's model call has shown so far, as one line of text.

    Only the end of the output is kept, because the end is what is arriving and
    what a reader follows. A report of two thousand characters then costs the
    same per piece as one of twenty.
    """

    started: float | None = None
    tool: str = ""
    text: str = ""

    def __call__(self, event: StreamEvent) -> None:
        match event:
            case CallStarted():
                self.started, self.tool, self.text = time.monotonic(), "", ""
            case Token():
                self.started = None
                if event.tool is not None:
                    self.tool, self.text = event.tool, ""
                self.text = (self.text + event.text)[-LIVE_CHARS:]
            case CallFinished():
                self.started = None

    def __str__(self) -> str:
        if self.started is not None:
            return f"calling the model  {time.monotonic() - self.started:.1f}s"
        return " ".join(f"{self.tool} {self.text}".split())


_SUMMARY = re.compile(r'"summary"\s*:\s*"((?:[^"\\]|\\.)*)(")')
_SUMMARY_OPEN = re.compile(r'"summary"\s*:\s*"')


class ReportDraft:
    """The report a model is writing, as far as it has got.

    The answer pane is where a reader looks, and a pane that stays empty until
    the run ends says nothing while the model is writing the very thing it is
    for. The pieces of a report call are fragments of its arguments, so the
    summary is pulled out of them as they arrive and shown while it is still
    being written; the validated artifact replaces it when the run ends.
    """

    def __init__(self) -> None:
        self._text = ""
        self._open = False

    def __call__(self, event: StreamEvent) -> None:
        match event:
            case CallStarted():
                self._text, self._open = "", True
            case CallFinished():
                self._open = False
            case Token() if event.tool is not None:
                # A call opens, and whatever came before it was not the report.
                self._text = event.text
            case Token():
                self._text += event.text

    def writing(self) -> bool:
        """Whether a report is being written right now."""
        return self._open and self.summary() is not None

    def summary(self) -> str | None:
        """The summary as far as it has been written, or None when this is not a report."""
        whole = _SUMMARY.search(self._text)
        if whole:
            return json.loads(f'"{whole.group(1)}"')
        opening = _SUMMARY_OPEN.search(self._text)
        if opening is None:
            return None
        partial = self._text[opening.end():]
        try:
            return json.loads(f'"{partial}"')
        except ValueError:  # a piece that ended inside an escape
            return partial


@dataclass(slots=True)
class RunClock:
    """What the status line says about a run in flight: its model, its calls, its clock."""

    model: str = ""
    calls: int = 0
    started: float = field(default_factory=time.monotonic)

    def elapsed(self) -> float:
        return time.monotonic() - self.started

    def __call__(self) -> Text:
        return render.status(self.model, calls=self.calls, seconds=self.elapsed())


class Repaint:
    """A timer callback that touches a widget only when what it would show has changed."""

    def __init__(self, widget: Static, render_line: Callable[[], str | Text]) -> None:
        self._widget = widget
        self._render = render_line
        self._shown: str | Text = ""

    def __call__(self) -> None:
        text = self._render()
        if text != self._shown:
            self._shown = text
            self._widget.update(text)


def _write(log: RichLog, text: Text) -> None:
    """One line into a log, cut at the pane's edge rather than wrapped."""
    log.write(text, width=max(1, log.scrollable_content_region.width))


class AgentPane(Vertical):
    """One question at a time: the transcript, the answer, and a prompt."""

    def compose(self) -> ComposeResult:
        # markup=False everywhere a pane shows text: a model's "[1]" is a citation
        # and "[task-1]" is a label, and neither is a style.
        yield Static("ask a question about this repository", id="agent-status", markup=False)
        yield Static("", id="agent-live", markup=False)
        log = RichLog(id="agent-log", wrap=True, markup=False, highlight=False,
                      max_lines=LOG_LINES)
        log.border_title = "steps"
        yield log
        answer = Static(render.draft(None), id="agent-answer", markup=False)
        answer.border_title = "answer"
        yield answer
        yield Input(placeholder="Ask about this repository, then press enter",
                    id="agent-input")

    @property
    def istari(self) -> IstariApp:
        app = self.app
        assert isinstance(app, IstariApp)
        return app

    def on_input_submitted(self, event: Input.Submitted) -> None:
        task = event.value.strip()
        if not task:
            return
        event.input.value = ""
        self.run_worker(self._ask(task), group=TASK_GROUP, exclusive=True)

    async def _ask(self, task: str) -> None:
        log = self.query_one("#agent-log", RichLog)
        status = self.query_one("#agent-status", Static)
        answer = self.query_one("#agent-answer", Static)
        live = self.query_one("#agent-live", Static)
        answer.update(render.draft(None))
        _write(log, render.question(task))
        status.update("starting the model...")

        try:
            harness = await self.istari.harness()
        except SystemExit as exc:  # a missing manifest is a message, not a crash
            status.update(f"cannot start: {exc}")
            _write(log, Text(f"cannot start: {exc}", style=render.BAD))
            return

        line, draft = ModelLine(), ReportDraft()
        clock = RunClock(model=harness.config.model)

        # One timer for everything a run in flight shows: the model's own line,
        # the clock above it, and the report as it is written. The live line is
        # what a prefill looks like when it is not a hang - a clock until the
        # first piece arrives, then the pieces themselves. The report is the one
        # call whose pieces are not shown here: the answer pane is showing them.
        paints = (Repaint(live, lambda: "writing the report" if draft.writing() else str(line)),
                  Repaint(status, clock),
                  Repaint(answer, lambda: render.draft(draft.summary())))

        def tick() -> None:
            for paint in paints:
                paint()

        def on_token(event: StreamEvent) -> None:
            if isinstance(event, CallStarted):
                clock.calls += 1
            line(event)
            draft(event)

        def emit(step: StepRecord) -> None:
            for text in render.step_lines(step):
                _write(log, text)

        timer = self.set_interval(LIVE_INTERVAL_S, tick)
        try:
            result = await harness.ask(task, on_step=emit, on_token=on_token)
        except Exception as exc:  # a server that died is a message, not a crash
            status.update(f"failed: {exc}")
            answer.update(Text(str(exc), style=render.BAD))
            _write(log, Text(f"failed: {exc}", style=render.BAD))
            return
        finally:
            timer.stop()
            live.update("")

        _write(log, render.stopped(result.run.stopped, result.run.error))
        for finding in result.verdict.findings:
            _write(log, render.finding(finding))
        status.update(render.finished(clock.model, result.run.stopped, result.verdict.passed,
                                      calls=clock.calls, seconds=clock.elapsed()))
        if result.run.artifact is not None:
            answer.update(render.artifact(result.run.artifact))
        else:
            answer.update(Text(result.run.error or "no artifact was returned", style=render.BAD))


class SwarmPane(Vertical):
    """Several questions at once: what the scheduler did with each of them."""

    def compose(self) -> ComposeResult:
        yield Static("one task per line", id="swarm-status", markup=False)
        yield TextArea(id="swarm-tasks")
        yield Button("Run", id="swarm-run", variant="primary")
        yield DataTable(id="swarm-table")
        yield Static("", id="swarm-live", markup=False)
        log = RichLog(id="swarm-log", wrap=True, markup=False, highlight=False,
                      max_lines=LOG_LINES)
        log.border_title = "steps"
        yield log

    def on_mount(self) -> None:
        table = self.query_one("#swarm-table", DataTable)
        _, self._state, self._verdict, _ = table.add_columns("task", "state", "verdict",
                                                             "question")

    @property
    def istari(self) -> IstariApp:
        app = self.app
        assert isinstance(app, IstariApp)
        return app

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "swarm-run":
            self.start()

    def start(self) -> None:
        self.run_worker(self._run(), group=TASK_GROUP, exclusive=True)

    async def _run(self) -> None:
        status = self.query_one("#swarm-status", Static)
        text = self.query_one("#swarm-tasks", TextArea).text
        tasks = [line.strip() for line in text.splitlines() if line.strip()]
        if not tasks:
            status.update("nothing to run")
            return

        log = self.query_one("#swarm-log", RichLog)
        table = self.query_one("#swarm-table", DataTable)
        # A row is added once and then updated in place. Clearing the table and
        # adding every row again on each event was quadratic: seventy-eight
        # tasks cost 12,324 rows to show 78.
        table.clear()
        ids = [f"task-{index}" for index in range(1, len(tasks) + 1)]
        states = dict.fromkeys(ids, "pending")
        for task_id, prompt in zip(ids, tasks, strict=True):
            table.add_row(task_id, render.state("pending"), "", prompt[:60], key=task_id)
        status.update(f"starting {len(tasks)} tasks...")

        try:
            harness = await self.istari.harness()
        except SystemExit as exc:
            status.update(f"cannot start: {exc}")
            _write(log, Text(f"cannot start: {exc}", style=render.BAD))
            return
        status.update(f"running {len(tasks)} tasks...")

        def on_step(task_id: str, step: StepRecord) -> None:
            for line in render.step_lines(step, label=f"[{task_id}] "):
                _write(log, line)

        def on_start(task: Task) -> None:
            states[task.id] = "running"
            table.update_cell(task.id, self._state, render.state("running"))

        # One line per task, each repainted with what that task's model is
        # doing: a swarm's agents interleave, and one report cut by another is
        # unreadable. A task that has finished is not doing anything.
        lines: dict[str, ModelLine] = {}

        def on_token(task_id: str, event: StreamEvent) -> None:
            line = lines.get(task_id)
            if line is None:
                line = lines[task_id] = ModelLine()
            line(event)

        def show() -> str:
            return "\n".join(f"[{task_id}] {line}" for task_id, line in lines.items())

        finished = 0

        def on_finish(result: TaskResult) -> None:
            nonlocal finished
            finished += 1
            states[result.task.id] = result.task.state
            table.update_cell(result.task.id, self._state, render.state(result.task.state))
            lines.pop(result.task.id, None)
            status.update(f"running {len(tasks)} tasks  ·  {finished} finished")

        live = self.query_one("#swarm-live", Static)
        timer = self.set_interval(LIVE_INTERVAL_S, Repaint(live, show))
        try:
            outcome = await harness.swarm(tasks, on_step=on_step, on_token=on_token,
                                          on_start=on_start, on_finish=on_finish)
        except Exception as exc:  # a server that died is a message, not a crash
            for task_id, value in states.items():
                if value == "running":
                    table.update_cell(task_id, self._state, render.state("failed"))
            status.update(f"failed: {exc}")
            _write(log, Text(f"failed: {exc}", style=render.BAD))
            return
        finally:
            timer.stop()
            live.update("")

        for result in outcome.results:
            verdict = outcome.verdicts.get(result.task.id)
            table.update_cell(result.task.id, self._verdict,
                              render.mark(verdict is not None and verdict.passed))
        answered = sum(1 for result in outcome.results if result.task.state == "answered")
        status.update(f"{answered}/{len(outcome.results)} answered")


class IstariApp(App[None]):
    """Two panes over one harness, which this app owns for its whole life."""

    TITLE = "istari"
    BINDINGS = [
        Binding("ctrl+q", "quit", "Quit", priority=True),
        Binding("ctrl+r", "run_swarm", "Run swarm"),
    ]
    CSS = """
    #agent-status, #swarm-status { height: 1; padding: 0 1; color: $text-muted; }
    #agent-live, #swarm-live { padding: 0 1; color: $text-muted; text-wrap: nowrap;
                              text-overflow: ellipsis; }
    #agent-live { height: 1; }
    #swarm-live { height: auto; max-height: 6; }
    #agent-log, #swarm-log { height: 1fr; border: round $panel; padding: 0 1; overflow-x: hidden;
                             overflow-y: auto; scrollbar-gutter: stable; }
    #agent-answer { height: auto; max-height: 50%; border: round $panel; padding: 0 1; }
    #agent-input { dock: bottom; }
    #swarm-tasks { height: 6; border: round $panel; }
    #swarm-run { width: auto; }
    #swarm-table { height: auto; max-height: 9; }
    """

    def __init__(self, opener: HarnessOpener, **kwargs: object) -> None:
        super().__init__(**kwargs)  # ty: ignore[invalid-argument-type]
        self._opener = opener
        self._cm: AbstractAsyncContextManager[HarnessLike] | None = None
        self._harness: HarnessLike | None = None
        self._lock = asyncio.Lock()

    def compose(self) -> ComposeResult:
        yield Header()
        with TabbedContent():
            with TabPane("Agent", id="agent"):
                yield AgentPane()
            with TabPane("Swarm", id="swarm"):
                yield SwarmPane()
        yield Footer()

    def on_mount(self) -> None:
        self._focus_pane("agent")

    def on_tabbed_content_tab_activated(self, event: TabbedContent.TabActivated) -> None:
        """Focus follows the tab, so keys never reach an input the user cannot see."""
        self._focus_pane(event.pane.id)

    def _focus_pane(self, pane_id: str | None) -> None:
        """Put the caret where the user is looking.

        Focusing a widget inside a pane is also how TabbedContent decides which
        tab to show, so the message that reports it is prevented here: the tab
        has already been chosen, and letting the focus feed back into it flips
        the tab back on the first switch.
        """
        target = {"agent": "#agent-input", "swarm": "#swarm-tasks"}.get(pane_id or "")
        if target is None:
            return
        with self.prevent(TabPane.Focused):
            self.query_one(target).focus()

    # ---------- the shared harness ----------

    async def harness(self) -> HarnessLike:
        """The one harness both panes use, started on first use.

        The lock matters: two panes submitting at once must not start two
        servers, and a second server would only split the same cores.
        """
        async with self._lock:
            if self._harness is None:
                cm = self._opener()
                try:
                    opened = await cm.__aenter__()
                except BaseException:
                    self._cm = None
                    raise
                self._cm = cm
                self._harness = opened
                self.sub_title = f"{opened.config.provider}/{opened.config.model}  {opened.root}"
            return self._harness

    async def close_harness(self) -> None:
        """Stop the server, if one was started."""
        cm, self._cm, self._harness = self._cm, None, None
        if cm is not None:
            await cm.__aexit__(None, None, None)

    # ---------- actions ----------

    async def stop(self) -> None:
        """Abandon what is running, then stop the server. Safe to call twice.

        Waiting for the workers matters: closing the harness stops the server,
        and a request still in flight against a server that is going away looks
        like a model fault rather than a quit.
        """
        workers = list(self.workers)
        self.workers.cancel_all()
        if workers:
            await asyncio.gather(*(worker.wait() for worker in workers),
                                 return_exceptions=True)
        await self.close_harness()

    async def action_quit(self) -> None:
        """Leave, taking the server with us."""
        await self.stop()
        self.exit()

    async def on_unmount(self, event: events.Unmount) -> None:
        """Any other way out - a crash, a closed terminal - stops the server too."""
        await self.stop()

    def action_run_swarm(self) -> None:
        self.query_one(SwarmPane).start()
