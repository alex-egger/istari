"""The Textual front end: one server, an agent pane and a swarm pane.

Both panes drive the same harness, so the server starts once and is shared -
which is what the measurement that sized it says to do. The harness is opened
on first use and closed on the way out - by the quit action, or by unmount for
any other exit - so leaving cannot strand a llama-server holding the model in
memory.

Nothing here runs an agent: the panes render what the harness reports. That is
what lets the whole app be tested against a fake harness, with no model, no
server and no terminal.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass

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
from istari.agent.trace import format_step
from istari.harness import HarnessLike
from istari.swarm.scheduler import Task, TaskResult

HarnessOpener = Callable[[], AbstractAsyncContextManager[HarnessLike]]

TASK_GROUP = "tasks"

LIVE_INTERVAL_S = 0.1
"""How often a live line is repainted: as fast as a reader follows, not as fast as a model writes."""

LIVE_CHARS = 160
"""How much of a model call's output a live line holds: its end, which is what is arriving."""


@dataclass(slots=True)
class ModelLine:
    """What one agent's model call has shown so far, as one line of text.

    A piece of output is appended here and the pane asks for the line a few
    times a second. A model that writes faster than a reader follows then costs
    nothing extra, and a widget that is not touched is a widget that costs
    nothing.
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
                self.text += event.text
            case CallFinished():
                self.started = None

    def __str__(self) -> str:
        if self.started is not None:
            return f"calling the model  {time.monotonic() - self.started:.1f}s"
        return " ".join(f"{self.tool} {self.text}".split())[-LIVE_CHARS:]


def _repaint(widget: Static, render: Callable[[], str]) -> Callable[[], None]:
    """A timer callback that repaints a widget from its lines, and only when they have changed."""
    shown = ""

    def tick() -> None:
        nonlocal shown
        text = render()
        if text != shown:
            shown = text
            widget.update(text)

    return tick


class AgentPane(Vertical):
    """One question at a time: the transcript, the answer, and a prompt."""

    def compose(self) -> ComposeResult:
        yield Static("ask a question about this repository", id="agent-status")
        yield Static("", id="agent-live")
        yield RichLog(id="agent-log", wrap=True, markup=False, highlight=False)
        yield Static("", id="agent-answer")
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
        answer.update("")
        log.write(f"> {task}")
        status.update("starting...")

        try:
            harness = await self.istari.harness()
        except SystemExit as exc:  # a missing manifest is a message, not a crash
            status.update(f"cannot start: {exc}")
            log.write(f"cannot start: {exc}")
            return
        status.update("running...")

        def emit(step: StepRecord) -> None:
            log.write(format_step(step))

        # The live line is what a prefill looks like when it is not a hang: a
        # clock until the first piece arrives, then the pieces themselves.
        live = self.query_one("#agent-live", Static)
        line = ModelLine()
        timer = self.set_interval(LIVE_INTERVAL_S, _repaint(live, lambda: str(line)))
        try:
            result = await harness.ask(task, on_step=emit, on_token=line)
        except Exception as exc:  # a server that died is a message, not a crash
            status.update(f"failed: {exc}")
            log.write(f"failed: {exc}")
            return
        finally:
            timer.stop()
            live.update("")

        log.write(f"stopped: {result.run.stopped}")
        for finding in result.verdict.findings:
            log.write(f"  {'PASS' if finding.passed else 'FAIL'}  {finding.name}: {finding.detail}")
        status.update(f"stopped: {result.run.stopped}   "
                      f"verdict: {'PASS' if result.verdict.passed else 'FAIL'}")
        if result.run.artifact is not None:
            answer.update(result.run.artifact.summary)
        else:
            answer.update(result.run.error or "no artifact was returned")


class SwarmPane(Vertical):
    """Several questions at once: what the scheduler did with each of them."""

    def compose(self) -> ComposeResult:
        yield Static("one task per line", id="swarm-status")
        yield TextArea(id="swarm-tasks")
        yield Button("Run", id="swarm-run", variant="primary")
        yield DataTable(id="swarm-table")
        yield Static("", id="swarm-live")
        yield RichLog(id="swarm-log", wrap=True, markup=False, highlight=False)

    def on_mount(self) -> None:
        self.query_one("#swarm-table", DataTable).add_columns("task", "state", "verdict",
                                                               "question")
        self._rows: dict[str, tuple[str, str, str]] = {}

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

    def _refresh(self) -> None:
        table = self.query_one("#swarm-table", DataTable)
        table.clear()
        for task_id, (state, verdict, question) in self._rows.items():
            table.add_row(task_id, state, verdict, question[:60])

    async def _run(self) -> None:
        status = self.query_one("#swarm-status", Static)
        text = self.query_one("#swarm-tasks", TextArea).text
        tasks = [line.strip() for line in text.splitlines() if line.strip()]
        if not tasks:
            status.update("nothing to run")
            return

        log = self.query_one("#swarm-log", RichLog)
        self._rows = {f"task-{index}": ("pending", "", task)
                      for index, task in enumerate(tasks, start=1)}
        self._refresh()
        status.update("starting...")

        try:
            harness = await self.istari.harness()
        except SystemExit as exc:
            status.update(f"cannot start: {exc}")
            log.write(f"cannot start: {exc}")
            return
        status.update(f"running {len(tasks)} tasks...")

        def on_step(task_id: str, step: StepRecord) -> None:
            log.write(format_step(step, label=f"[{task_id}] "))

        def on_start(task: Task) -> None:
            _, verdict, question = self._rows[task.id]
            self._rows[task.id] = ("running", verdict, question)
            self._refresh()

        def on_finish(result: TaskResult) -> None:
            self._rows[result.task.id] = (result.task.state, "", result.task.prompt)
            self._refresh()

        # One line per task, each repainted with what that task's model is
        # doing: a swarm's agents interleave, and one report cut by another is
        # unreadable.
        live = self.query_one("#swarm-live", Static)
        lines: dict[str, ModelLine] = {}

        def on_token(task_id: str, event: StreamEvent) -> None:
            line = lines.get(task_id)
            if line is None:
                line = lines[task_id] = ModelLine()
            line(event)

        def render() -> str:
            return "\n".join(f"[{task_id}] {line}" for task_id, line in lines.items())

        timer = self.set_interval(LIVE_INTERVAL_S, _repaint(live, render))
        try:
            outcome = await harness.swarm(tasks, on_step=on_step, on_token=on_token,
                                          on_start=on_start, on_finish=on_finish)
        except Exception as exc:  # a server that died is a message, not a crash
            for task_id, (state, verdict, question) in list(self._rows.items()):
                if state == "running":
                    self._rows[task_id] = ("failed", verdict, question)
            self._refresh()
            status.update(f"failed: {exc}")
            log.write(f"failed: {exc}")
            return
        finally:
            timer.stop()
            live.update("")

        for result in outcome.results:
            verdict = outcome.verdicts.get(result.task.id)
            mark = "PASS" if verdict is not None and verdict.passed else "FAIL"
            self._rows[result.task.id] = (result.task.state, mark, result.task.prompt)
        self._refresh()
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
    #agent-status, #swarm-status { height: auto; padding: 0 1; color: $text-muted; }
    #agent-live { height: 1; padding: 0 1; color: $text-muted; }
    #swarm-live { height: auto; max-height: 5; padding: 0 1; color: $text-muted; }
    #agent-log, #swarm-log { height: 1fr; border: round $panel; }
    #agent-answer { height: auto; max-height: 10; padding: 0 1; }
    #agent-input { dock: bottom; }
    #swarm-tasks { height: 6; border: round $panel; }
    #swarm-run { width: auto; }
    #swarm-table { height: 9; }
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
