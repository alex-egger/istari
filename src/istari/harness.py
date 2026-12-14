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
from istari.agent.stream import StreamEvent, TokenSink
from istari.agent.trajectory import TrajectoryWriter, serving_info
from istari.agent.validate import Verdict, validate_artifact
from istari.bench import fetch as fetch_mod
from istari.bench.server import default_threads
from istari.swarm.journal import Journal
from istari.swarm.scheduler import (
    DEFAULT_SCHEMA_TOKENS,
    Outcome,
    Scheduler,
    Task,
    TaskResult,
)
from istari.tokens import DEFAULT_MAX_TOKENS

StepSink = Callable[[StepRecord], Awaitable[None] | None]
TaskStepSink = Callable[[str, StepRecord], Awaitable[None] | None]
TaskTokenSink = Callable[[str, StreamEvent], Awaitable[None] | None]
StartSink = Callable[[Task], Awaitable[None] | None]
FinishSink = Callable[[TaskResult], Awaitable[None] | None]


def _tagged[T](sink: Callable[[str, T], Awaitable[None] | None] | None,
               task_id: str) -> Callable[[T], Awaitable[None] | None] | None:
    """A per-task sink as the one-argument sink a run takes. No sink stays no sink.

    Whatever the caller's sink returns is handed back, so a coroutine function
    and a plain one are both passed through as they are.
    """
    if sink is None:
        return None

    def tagged(value: T) -> Awaitable[None] | None:
        return sink(task_id, value)

    return tagged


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

    async def ask(self, task: str, *, on_step: StepSink | None = None,
                on_token: TokenSink | None = None) -> RunResult: ...

    async def swarm(self, tasks: Sequence[str], *, ids: Sequence[str] | None = None,
                    on_step: TaskStepSink | None = None,
                    on_token: TaskTokenSink | None = None,
                    on_start: StartSink | None = None,
                    on_finish: FinishSink | None = None) -> SwarmResult: ...


class Harness:
    """A reachable model, a root to read, and the two things a front end asks of it."""

    def __init__(self, config: ProviderConfig, model: BaseChatModel, root: Path, *,
                 steps: int = DEFAULT_MAX_STEPS, slots: int = 4,
                 threads: int = default_threads(),
                 ctx_per_slot: int = 8192, max_tokens: int = DEFAULT_MAX_TOKENS,
                 checkpoint: bool = False,
                 journal: Journal | None = None,
                 trajectories: Path | None = None,
                 deny: Sequence[str] = ()) -> None:
        self.config = config
        self.model = model
        self.root = Path(root).resolve()
        self.steps = steps
        self.slots = slots
        self.threads = threads
        self.ctx_per_slot = ctx_per_slot
        self.max_tokens = max_tokens
        self.checkpoint = checkpoint
        self.journal = journal
        self.trajectories = trajectories
        self.deny = tuple(deny)

    def _writer(self, name: str, task: str, root: Path) -> TrajectoryWriter | None:
        """A trajectory for one run, or None when capture is off."""
        if self.trajectories is None:
            return None
        return TrajectoryWriter.create(
            self.trajectories, name=name, task=task, provider=self.config.provider,
            model=self.config.model, root=root,
            serving=serving_info(base_url=self.config.base_url, slots=self.slots,
                                 threads=self.threads, ctx_per_slot=self.ctx_per_slot))

    async def ask(self, task: str, *, on_step: StepSink | None = None,
                on_token: TokenSink | None = None) -> RunResult:
        """Investigate one question, then validate the answer against the filesystem.

        on_step is given what the run did; on_token is given what the model is
        doing, as it does it.
        """
        writer = self._writer("agent", task, self.root)
        run = await run_agent(self.model, task, self.root, max_steps=self.steps,
                              on_step=on_step, on_token=on_token, trajectory=writer,
                              ctx_per_slot=self.ctx_per_slot, max_tokens=self.max_tokens,
                              deny=self.deny, checkpoint=self.checkpoint)
        verdict = validate_artifact(run.artifact, self.root, steps=run.steps)
        if writer is not None:
            # The verdict is the harness's rather than the loop's, so it is
            # written here: a trajectory that ended before the judge spoke would
            # be missing the half that decides whether the run was any good.
            await writer.verdict(verdict)
        return RunResult(run=run, verdict=verdict,
                         trajectory=writer.path if writer is not None else None)

    async def swarm(self, tasks: Sequence[str], *, ids: Sequence[str] | None = None,
                    on_step: TaskStepSink | None = None,
                    on_token: TaskTokenSink | None = None,
                    on_start: StartSink | None = None,
                    on_finish: FinishSink | None = None) -> SwarmResult:
        """Run several questions at once, `slots` at a time, and validate each.

        ids names the tasks; without them they are task-1, task-2 and so on. A
        caller that already has names for its work - an evaluation that knows
        which question is which - passes them, so the journal, the trajectories
        and the results are keyed by something it can look up.

        A task the scheduler refuses - one whose prompt, charter and scratchpad
        cannot fit a slot - raises before anything runs, because discovering it
        as a context overflow halfway through is the expensive way to learn it.
        The batch is admitted as a whole, so a refusal leaves none of it queued
        or journalled.
        """
        names = (list(ids) if ids is not None
                 else [f"task-{index + 1}" for index in range(len(tasks))])
        if len(names) != len(tasks):
            raise ValueError(f"{len(names)} ids for {len(tasks)} tasks")
        # What a slot holds before the transcript starts: the schemas, and the
        # output this run's calls may produce.
        scheduler = Scheduler(slots=self.slots, ctx_per_slot=self.ctx_per_slot,
                              overhead_tokens=DEFAULT_SCHEMA_TOKENS + self.max_tokens,
                              journal=self.journal)
        await scheduler.submit_many([Task(id=name, prompt=prompt, root=str(self.root))
                                     for name, prompt in zip(names, tasks, strict=True)])

        runs: dict[str, AgentRun] = {}
        verdicts: dict[str, Verdict] = {}
        trajectories: dict[str, Path] = {}

        async def runner(task: Task) -> Outcome:
            """One agent: investigate, then let the validator decide."""
            writer = self._writer(f"swarm-{task.id}", task.prompt, Path(task.root))
            run = await run_agent(self.model, task.prompt, Path(task.root),
                                  max_steps=self.steps,
                                  on_step=_tagged(on_step, task.id),
                                  on_token=_tagged(on_token, task.id),
                                  trajectory=writer, ctx_per_slot=self.ctx_per_slot,
                                  max_tokens=self.max_tokens, deny=self.deny,
                                  checkpoint=self.checkpoint)
            verdict = validate_artifact(run.artifact, Path(task.root), steps=run.steps)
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
                       slots: int = 4, threads: int = default_threads(),
                       ctx_per_slot: int = 8192,
                       timeout_s: float = DEFAULT_TIMEOUT_S,
                       max_retries: int = DEFAULT_MAX_RETRIES,
                       max_tokens: int = DEFAULT_MAX_TOKENS, temperature: float = 0.0,
                       checkpoint: bool = False,
                       journal: Journal | None = None,
                       trajectories: Path | None = None,
                       deny: Sequence[str] = (),
                       model_factory: Callable[[ProviderConfig], BaseChatModel] | None = None,
                       ) -> AsyncGenerator[Harness]:
    """A harness for the length of the block; any server it starts stops on the way out.

    base_url is the caller's own --base-url rather than the resolved one: a
    local provider with no base URL gets a server started here, and a caller
    that already has one keeps it. Weights are resolved before anything starts,
    so a missing manifest costs a message rather than a half-started run.

    max_tokens and temperature are what the model is built with, and max_tokens
    is also what the context budget holds back for a run's report: a caller
    that raises it gets a run whose reads stop earlier, not one that overflows
    its slot on the way to the answer.

    deny names repo-relative paths no run in this harness may read: an
    evaluation passes the answer key it is measuring against.
    """
    build = model_factory or (lambda cfg: build_model(cfg, timeout_s=timeout_s,
                                                      max_retries=max_retries,
                                                      max_tokens=max_tokens,
                                                      temperature=temperature))
    resolved = Path(root).resolve()
    if config.provider == "local" and not base_url:
        weights = fetch_mod.resolve(config.model)
        async with serve(weights, slots=slots, threads=threads,
                         ctx_per_slot=ctx_per_slot) as url:
            local = resolve_config("local", config.model, url)
            yield Harness(local, build(local), resolved, steps=steps, slots=slots,
                          threads=threads, ctx_per_slot=ctx_per_slot, max_tokens=max_tokens,
                          checkpoint=checkpoint, journal=journal, trajectories=trajectories,
                          deny=deny)
    else:
        yield Harness(config, build(config), resolved, steps=steps, slots=slots,
                      threads=threads, ctx_per_slot=ctx_per_slot, max_tokens=max_tokens,
                      checkpoint=checkpoint, journal=journal, trajectories=trajectories,
                      deny=deny)
