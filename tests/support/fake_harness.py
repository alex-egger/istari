"""A harness that answers without a model, a server or a terminal.

The front ends depend on HarnessLike rather than on Harness, which is what lets
the TUI and the agent CLI be tested against this: no weights, no sockets, and
no dependence on what a model would have said.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from istari.agent.provider import ProviderConfig
from istari.agent.schema import AgentRun, Artifact, ToolCallRecord, ToolCallStep
from istari.agent.stream import CallFinished, CallStarted, StreamEvent, Token, TokenSink
from istari.agent.validate import Finding, Verdict
from istari.harness import (
    FinishSink,
    RunResult,
    StartSink,
    StepSink,
    SwarmResult,
    TaskStepSink,
    TaskTokenSink,
)
from istari.swarm.scheduler import Outcome, Task, TaskResult

PASSING = Verdict.of([Finding(name="produced", passed=True,
                              detail="structured artifact returned")])


def scripted_step() -> ToolCallStep:
    """One tool call, as the loop reports it."""
    return ToolCallStep(tools=[ToolCallRecord(name="search", args={"pattern": "Artifact"})])


def scripted_events() -> list[StreamEvent]:
    """One model call as a sink is shown it: it starts, it writes, it finishes."""
    return [CallStarted(), Token(text='{"summary": "the answer"}', tool="Artifact"), CallFinished()]


def passing_run(task: str) -> AgentRun:
    """A run that read something and reported it."""
    return AgentRun(task=task, steps=[scripted_step()], stopped="answered",
                    artifact=Artifact(summary="the answer", files_touched=[], risks=[],
                                      confidence=1.0))


class FakeHarness:
    """Records what the front end asked for, and answers like a passing run."""

    def __init__(self, root: Path) -> None:
        self.config = ProviderConfig(provider="local", model="fake")
        self.root = root
        self.asked: list[str] = []
        self.swarmed: list[str] = []
        self.streamed: list[str] = []

    async def ask(self, task: str, *, on_step: StepSink | None = None,
                  on_token: TokenSink | None = None) -> RunResult:
        self.asked.append(task)
        if on_step is not None:
            on_step(scripted_step())
        if on_token is not None:
            self.streamed.append(task)
            for event in scripted_events():
                on_token(event)
        return RunResult(run=passing_run(task), verdict=PASSING)

    async def swarm(self, tasks: Sequence[str], *, ids: Sequence[str] | None = None,
                    on_step: TaskStepSink | None = None,
                    on_token: TaskTokenSink | None = None,
                    on_start: StartSink | None = None,
                    on_finish: FinishSink | None = None) -> SwarmResult:
        self.swarmed = list(tasks)
        names = (list(ids) if ids is not None
                 else [f"task-{index}" for index in range(1, len(tasks) + 1)])
        results: list[TaskResult] = []
        runs: dict[str, AgentRun] = {}
        verdicts: dict[str, Verdict] = {}
        for name, prompt in zip(names, tasks, strict=True):
            task = Task(id=name, prompt=prompt, root=str(self.root))
            if on_start is not None:
                on_start(task)
            if on_step is not None:
                on_step(task.id, scripted_step())
            if on_token is not None:
                self.streamed.append(task.id)
                for event in scripted_events():
                    on_token(task.id, event)
            outcome = Outcome(state="answered", detail="verdict PASS")
            result = TaskResult(task=task.model_copy(update={"state": outcome.state}),
                                detail=outcome.detail)
            if on_finish is not None:
                on_finish(result)
            results.append(result)
            runs[task.id] = passing_run(prompt)
            verdicts[task.id] = PASSING
        return SwarmResult(results=results, runs=runs, verdicts=verdicts)
