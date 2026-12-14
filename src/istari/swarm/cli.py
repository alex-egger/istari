"""istari swarm "question one" "question two" --root .

Several tasks, one server: the scheduler keeps the slots busy and refuses work
that will not fit in a slot's context. Each task is an investigation with its
own verdict and its own record, so a swarm that answers two of four questions
still leaves four records to read.

With --build each task is a change rather than a question. Every task then runs
the builder pipeline in a worktree of its own - the same sequence `istari build`
runs once - and a change that passes is committed and merged into one integration
branch, which the suite runs against after each merge. The branch is reported and
never merged into the target: reading it, and merging it, stays a decision the
operator makes.
"""

from __future__ import annotations

import argparse
import asyncio
import shlex
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Final

from istari.agent.record import RunRecord
from istari.agent.schema import StepRecord
from istari.agent.stream import StreamEvent
from istari.agent.trace import StreamPrinter, print_step, summarise_step
from istari.builder.pipeline import TaskBuild
from istari.cli import (
    add_capture_args,
    add_checkpoint_args,
    add_model_args,
    add_serving_args,
    add_stream_args,
    exit_code,
    model_config,
)
from istari.envfile import load as load_env_file
from istari.harness import Harness, open_harness
from istari.results import append_record, results_path, trajectories_dir
from istari.swarm import ref_exists

from .journal import Journal, JournalEntry
from .scheduler import Task, TaskResult


def _parse(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="istari swarm")
    parser.add_argument("task", nargs="+",
                        help="one question per task, or with --build one change per task")
    parser.add_argument("--root", default=".",
                        help="directory the agents may read; with --build, the git repository "
                             "the agents change")
    add_model_args(parser, steps_help="tool-call budget per task")
    add_serving_args(parser,
                     slots_help="agents in flight at once; the server is started with the same count")
    add_capture_args(parser)
    add_stream_args(parser)
    add_checkpoint_args(parser)
    parser.add_argument("--build", action="store_true",
                        help="each task is a change to make in its own worktree rather than a "
                             "question to answer; a change that passes is committed and merged "
                             "into one integration branch")
    parser.add_argument("--target", default="main",
                        help="with --build: branch every worktree and the integration branch "
                             "start from; never merged into")
    parser.add_argument("--worktrees", default=None,
                        help="with --build: where worktrees live; default <root>/.worktrees")
    parser.add_argument("--test-cmd", default=None,
                        help="with --build: fixed command run in each worktree after the agent "
                             "finishes, and in the integration worktree after each merge")
    parser.add_argument("--no-merge", action="store_true",
                        help="with --build: commit each passing change on its own branch and "
                             "stop; do not integrate")
    return parser.parse_args(argv)


STREAM_WIDTH: Final[int] = 100
"""How much of one task's output goes on a line when a swarm is watched."""


def _token_sink() -> Callable[[str, StreamEvent], None]:
    """One printer per task: a swarm's agents interleave, and one report cut by another is unreadable."""
    printers: dict[str, StreamPrinter] = {}

    def tokens(task_id: str, event: StreamEvent) -> None:
        printer = printers.get(task_id)
        if printer is None:
            printer = printers[task_id] = StreamPrinter(label=f"[{task_id}] ", width=STREAM_WIDTH)
        printer(event)

    return tokens


def _announce() -> tuple[Callable[[Task], None], Callable[[TaskResult], None]]:
    """The two lines every swarm prints whatever its tasks are: one starting, one finished."""

    def on_start(task: Task) -> None:
        print(f"[{task.id}] start: {task.prompt[:80]}", flush=True)

    def on_finish(result: TaskResult) -> None:
        print(f"[{result.task.id}] {result.task.state}: {result.detail}", flush=True)

    return on_start, on_finish


async def _run(args: argparse.Namespace, journal: Journal, harness: Harness) -> int:
    on_start, on_finish = _announce()

    async def sink(task_id: str, step: StepRecord) -> None:
        print_step(step, label=f"[{task_id}] ")
        await journal.append(JournalEntry(kind="step", agent=task_id,
                                          detail=summarise_step(step), at=time.time()))

    outcome = await harness.swarm(args.task, on_step=sink,
                                  on_token=_token_sink() if args.stream else None,
                                  on_start=on_start, on_finish=on_finish)

    print()
    for result in outcome.results:
        run = outcome.runs.get(result.task.id)
        verdict = outcome.verdicts.get(result.task.id)
        missing = [name for name, value in (("run", run), ("verdict", verdict))
                   if value is None]
        if missing:
            print(f"missing {', '.join(missing)} for task {result.task.id!r}", file=sys.stderr)
        mark = "MISSING" if missing else ("PASS" if verdict is not None and verdict.passed
                                          else "FAIL")
        print(f"{result.task.id:<10} {result.task.state:<9} {mark}  {result.task.prompt[:60]}")
        path = outcome.trajectories.get(result.task.id)
        if path is not None:
            print(f"trajectory: {result.task.id} {path}")

    config = harness.config
    out = results_path(f"swarm-{config.provider}-{config.model}.jsonl")
    for result in outcome.results:
        run = outcome.runs.get(result.task.id)
        verdict = outcome.verdicts.get(result.task.id)
        if run is None or verdict is None:
            continue
        append_record(out, RunRecord(task=run.task, provider=config.provider, model=config.model,
                                     root=args.root, steps=run.steps, artifact=run.artifact,
                                     stopped=run.stopped, error=run.error,
                                     verdict=verdict, at=time.time()))

    # The worst code any task earned: 2 when a run broke or went missing, 1 when a
    # verdict failed.
    codes: list[int] = []
    for result in outcome.results:
        run = outcome.runs.get(result.task.id)
        verdict = outcome.verdicts.get(result.task.id)
        codes.append(2 if run is None or verdict is None else exit_code(run, verdict))
    return max(codes, default=0)


def _mark(build: TaskBuild) -> str:
    """One word for what happened to a task's change, for the table at the end.

    What the queue said when it said anything - merged, conflict, tests_failed -
    and otherwise whether the verdict passed. A run that broke is an error
    whichever branch it reached.
    """
    state = build.record.merge.state if build.record.merge is not None else None
    if build.code == 2:
        return "ERROR"
    if state not in {None, "rejected"}:
        return state.upper()
    return "PASS" if build.record.verdict.passed else "FAIL"


async def _run_build(args: argparse.Namespace, harness: Harness) -> int:
    """One change per task, each in its own worktree, the passing ones on one branch."""
    on_start, on_finish = _announce()

    def sink(task_id: str, step: StepRecord) -> None:
        print_step(step, label=f"[{task_id}] ")

    def on_line(task_id: str, text: str) -> None:
        # A verdict is set apart from the steps above it by a blank line, which a
        # labelled swarm has no use for.
        if text:
            print(f"[{task_id}] {text}", flush=True)

    outcome = await harness.build_swarm(
        args.task, target=args.target,
        worktrees=Path(args.worktrees) if args.worktrees else None,
        test_cmd=shlex.split(args.test_cmd) if args.test_cmd else None,
        merge=not args.no_merge, on_step=sink,
        on_token=_token_sink() if args.stream else None, on_line=on_line,
        on_start=on_start, on_finish=on_finish)

    print()
    codes: list[int] = []
    for result in outcome.results:
        build = outcome.builds.get(result.task.id)
        if build is None:
            print(f"missing build for task {result.task.id!r}", file=sys.stderr)
        codes.append(2 if build is None else build.code)
        mark = "MISSING" if build is None else _mark(build)
        print(f"{result.task.id:<10} {result.task.state:<9} {mark}  {result.task.prompt[:60]}")
        if build is not None and build.trajectory is not None:
            print(f"trajectory: {result.task.id} {build.trajectory}")
    if outcome.integration:
        print(f"integration branch: {outcome.integration} (read it, then merge it yourself)")

    # The worst code any task earned: 2 when a build broke or went missing, 1 when a
    # verdict failed or a change did not integrate.
    return max(codes, default=0)


async def _amain(argv: list[str] | None = None) -> int:
    args = _parse(argv)
    root = Path(args.root).resolve()
    config = model_config(args)
    if config is None:
        return 2
    if args.build and not await ref_exists(root, f"refs/heads/{args.target}"):
        # Checked before a server starts: a target that is not there is a typo, and
        # every worktree cut from it would be a branch nobody asked for.
        print(f"target branch {args.target!r} does not exist in {root}", file=sys.stderr)
        return 2
    stamp = time.strftime("%Y%m%d-%H%M%S")
    journal = Journal(results_path(f"swarm-journal-{stamp}.jsonl"))

    async with open_harness(config, base_url=args.base_url, root=root, steps=args.steps,
                            slots=args.slots, threads=args.threads,
                            ctx_per_slot=args.ctx_per_slot, timeout_s=args.timeout,
                            max_retries=args.retries, max_tokens=args.max_tokens,
                            temperature=args.temperature, checkpoint=args.checkpoint,
                            journal=journal,
                            trajectories=trajectories_dir(args.trajectory)) as harness:
        if config.provider == "local" and not args.base_url:
            # One server for every task: the measurement that sizes the whole swarm.
            print(f"provider=local model={config.model} slots={args.slots} "
                  f"tasks={len(args.task)} root={root}", flush=True)
        try:
            if args.build:
                return await _run_build(args, harness)
            return await _run(args, journal, harness)
        except ValueError as exc:
            print(f"the scheduler refused a task: {exc}", file=sys.stderr)
            return 2


def main(argv: list[str] | None = None) -> int:
    load_env_file()
    return asyncio.run(_amain(argv))
