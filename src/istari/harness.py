"""One endpoint, one model, one root: what every front end drives.

A front end should not know how a server is started, how a model is built, or
how a verdict is reached - only how to ask. open_harness owns the first two and
Harness owns the third, so the CLI, the REPL and the TUI run identical agent
work and differ only in what they show.

One server serves everything a harness does. The measurement that sized the
swarm says one 4-slot instance beats several narrow ones at equal load, so
there is nothing to gain from a second process here either.
"""

from __future__ import annotations

import inspect
from collections.abc import AsyncGenerator, Awaitable, Callable, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from langchain_core.language_models import BaseChatModel

from istari.agent.provider import (
    DEFAULT_MAX_RETRIES,
    DEFAULT_TIMEOUT_S,
    ProviderConfig,
    build_model,
    resolve_config,
)
from istari.agent.react import DEFAULT_MAX_STEPS, run_agent
from istari.agent.schema import AgentRun, StepRecord
from istari.agent.server import serve
from istari.agent.trajectory import TrajectoryWriter, serving_info
from istari.agent.validate import Verdict, validate_artifact
from istari.bench import fetch as fetch_mod
from istari.swarm.journal import Journal
from istari.swarm.scheduler import Outcome, Scheduler, Task, TaskResult

StepSink = Callable[[StepRecord], Awaitable[None] | None]
TaskStepSink = Callable[[str, StepRecord], Awaitable[None] | None]
StartSink = Callable[[Task], Awaitable[None] | None]
FinishSink = Callable[[TaskResult], Awaitable[None] | None]


@dataclass(frozen=True, slots=True)
class RunResult:
    """One investigation, and what the validator made of it.

    trajectory is where the run was recorded, and is None when capture was off -
    which is the default, so a front end that never asks for one is unaffected.
    """

    run: AgentRun
    verdict: Verdict
    trajectory: Path | None = None


@dataclass(frozen=True, slots=True)
class SwarmResult:
    """Every finished task, with the run and the verdict behind it."""

    results: list[TaskResult]
    runs: dict[str, AgentRun]
    verdicts: dict[str, Verdict]
    trajectories: dict[str, Path] = field(default_factory=dict)


class HarnessLike(Protocol):
    """What a front end needs from a harness.

    The TUI depends on this rather than on Harness, which is what lets the whole
    app be driven by a fake in tests - no model, no server, no terminal.
    """

    config: ProviderConfig
    root: Path

    async def ask(self, task: str, *, on_step: StepSink | None = None) -> RunResult: ...

    async def swarm(self, tasks: Sequence[str], *, on_step: TaskStepSink | None = None,
                    on_start: StartSink | None = None,
                    on_finish: FinishSink | None = None) -> SwarmResult: ...


class Harness:
    """A reachable model, a root to read, and the two things a front end asks of it."""

    def __init__(self, config: ProviderConfig, model: BaseChatModel, root: Path, *,
                 steps: int = DEFAULT_MAX_STEPS, slots: int = 4, threads: int = 12,
                 ctx_per_slot: int = 8192, journal: Journal | None = None,
                 trajectories: Path | None = None) -> None:
        self.config = config
        self.model = model
        self.root = Path(root).resolve()
        self.steps = steps
        self.slots = slots
        self.threads = threads
        self.ctx_per_slot = ctx_per_slot
        self.journal = journal
        self.trajectories = trajectories

    def _writer(self, name: str, task: str, root: Path) -> TrajectoryWriter | None:
        """A trajectory for one run, or None when capture is off."""
        if self.trajectories is None:
            return None
        return TrajectoryWriter.create(
            self.trajectories, name=name, task=task, provider=self.config.provider,
            model=self.config.model, root=root,
            serving=serving_info(base_url=self.config.base_url, slots=self.slots,
                                 threads=self.threads, ctx_per_slot=self.ctx_per_slot))

    async def ask(self, task: str, *, on_step: StepSink | None = None) -> RunResult:
        """Investigate one question, then validate the answer against the filesystem."""
        writer = self._writer("agent", task, self.root)
        run = await run_agent(self.model, task, self.root, max_steps=self.steps,
                              on_step=on_step, trajectory=writer)
        verdict = validate_artifact(run.artifact, self.root)
        if writer is not None:
            # The verdict is the harness's rather than the loop's, so it is
            # written here: a trajectory that ended before the judge spoke would
            # be missing the half that decides whether the run was any good.
            await writer.verdict(verdict)
        return RunResult(run=run, verdict=verdict,
                         trajectory=writer.path if writer is not None else None)

    async def swarm(self, tasks: Sequence[str], *, on_step: TaskStepSink | None = None,
                    on_start: StartSink | None = None,
                    on_finish: FinishSink | None = None) -> SwarmResult:
        """Run several questions at once, `slots` at a time, and validate each.

        A task the scheduler refuses - one whose prompt, charter and scratchpad
        cannot fit a slot - raises before anything runs, because discovering it
        as a context overflow halfway through is the expensive way to learn it.
        """
        scheduler = Scheduler(slots=self.slots, ctx_per_slot=self.ctx_per_slot,
                              journal=self.journal)
        for index, prompt in enumerate(tasks):
            await scheduler.submit(Task(id=f"task-{index + 1}", prompt=prompt,
                                        root=str(self.root)))

        runs: dict[str, AgentRun] = {}
        verdicts: dict[str, Verdict] = {}
        trajectories: dict[str, Path] = {}

        async def sink(task_id: str, step: StepRecord) -> None:
            if on_step is None:
                return
            result = on_step(task_id, step)
            if inspect.isawaitable(result):
                await result

        async def runner(task: Task) -> Outcome:
            """One agent: investigate, then let the validator decide."""
            writer = self._writer(f"swarm-{task.id}", task.prompt, Path(task.root))
            run = await run_agent(self.model, task.prompt, Path(task.root),
                                  max_steps=self.steps,
                                  on_step=lambda step: sink(task.id, step),
                                  trajectory=writer)
            verdict = validate_artifact(run.artifact, Path(task.root))
            if writer is not None:
                await writer.verdict(verdict)
                trajectories[task.id] = writer.path
            runs[task.id] = run
            verdicts[task.id] = verdict
            if run.stopped != "answered":
                return Outcome(state="failed", detail=f"stopped: {run.stopped}")
            if not verdict.passed:
                return Outcome(state="failed",
                               detail=f"verdict FAIL: {', '.join(verdict.failed_names)}")
            return Outcome(state="answered", detail="verdict PASS")

        results = await scheduler.run(runner, on_start=on_start, on_finish=on_finish)
        return SwarmResult(results=results, runs=runs, verdicts=verdicts,
                          trajectories=trajectories)


@asynccontextmanager
async def open_harness(config: ProviderConfig, *, base_url: str | None = None,
                       root: str | Path = ".", steps: int = DEFAULT_MAX_STEPS,
                       slots: int = 4, threads: int = 12, ctx_per_slot: int = 8192,
                       timeout_s: float = DEFAULT_TIMEOUT_S,
                       max_retries: int = DEFAULT_MAX_RETRIES,
                       journal: Journal | None = None,
                       trajectories: Path | None = None,
                       model_factory: Callable[[ProviderConfig], BaseChatModel] | None = None,
                       ) -> AsyncGenerator[Harness]:
    """A harness for the length of the block; any server it starts stops on the way out.

    base_url is the caller's own --base-url rather than the resolved one: a
    local provider with no base URL gets a server started here, and a caller
    that already has one keeps it. Weights are resolved before anything starts,
    so a missing manifest costs a message rather than a half-started run.
    """
    build = model_factory or (lambda cfg: build_model(cfg, timeout_s=timeout_s,
                                                      max_retries=max_retries))
    resolved = Path(root).resolve()
    if config.provider == "local" and not base_url:
        weights = fetch_mod.resolve(config.model)
        async with serve(weights, slots=slots, threads=threads,
                         ctx_per_slot=ctx_per_slot) as url:
            local = resolve_config("local", config.model, url)
            yield Harness(local, build(local), resolved, steps=steps, slots=slots,
                          threads=threads, ctx_per_slot=ctx_per_slot, journal=journal,
                          trajectories=trajectories)
    else:
        yield Harness(config, build(config), resolved, steps=steps, slots=slots,
                      threads=threads, ctx_per_slot=ctx_per_slot, journal=journal,
                      trajectories=trajectories)
