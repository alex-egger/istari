"""istari swarm "question one" "question two" --root .

Several tasks, one server: the scheduler keeps the slots busy and refuses work
that will not fit in a slot's context. Each task is an investigation with its
own verdict and its own record, so a swarm that answers two of four questions
still leaves four records to read.
"""

from __future__ import annotations

import argparse
import asyncio
import time
from pathlib import Path

from istari.agent.provider import resolve_config
from istari.agent.record import RunRecord
from istari.agent.schema import StepRecord
from istari.agent.trace import print_step, summarise_step
from istari.cli import add_capture_args, add_model_args, add_serving_args
from istari.envfile import load as load_env_file
from istari.harness import Harness, open_harness
from istari.results import append_record, results_path, trajectories_dir

from .journal import Journal, JournalEntry
from .scheduler import Task, TaskResult


def _parse(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="istari swarm")
    parser.add_argument("task", nargs="+", help="one question per task")
    parser.add_argument("--root", default=".", help="directory the agents may read")
    add_model_args(parser, steps_help="tool-call budget per task")
    add_serving_args(parser,
                     slots_help="agents in flight at once; the server is started with the same count")
    add_capture_args(parser)
    return parser.parse_args(argv)


async def _run(args: argparse.Namespace, journal: Journal, harness: Harness) -> int:
    async def sink(task_id: str, step: StepRecord) -> None:
        print_step(step, label=f"[{task_id}] ")
        await journal.append(JournalEntry(kind="step", agent=task_id,
                                          detail=summarise_step(step), at=time.time()))

    def on_start(task: Task) -> None:
        print(f"[{task.id}] start: {task.prompt[:80]}", flush=True)

    def on_finish(result: TaskResult) -> None:
        print(f"[{result.task.id}] {result.task.state}: {result.detail}", flush=True)

    outcome = await harness.swarm(args.task, on_step=sink, on_start=on_start, on_finish=on_finish)

    print()
    for result in outcome.results:
        verdict = outcome.verdicts.get(result.task.id)
        mark = "PASS" if verdict is not None and verdict.passed else "FAIL"
        print(f"{result.task.id:<10} {result.task.state:<9} {mark}  {result.task.prompt[:60]}")
        path = outcome.trajectories.get(result.task.id)
        if path is not None:
            print(f"trajectory: {result.task.id} {path}")

    config = harness.config
    out = results_path(f"swarm-{config.provider}-{config.model}.jsonl")
    for result in outcome.results:
        run = outcome.runs.get(result.task.id)
        if run is None:
            continue
        append_record(out, RunRecord(task=run.task, provider=config.provider, model=config.model,
                                     root=args.root, steps=run.steps, artifact=run.artifact,
                                     stopped=run.stopped, error=run.error,
                                     verdict=outcome.verdicts[result.task.id], at=time.time()))

    return 0 if all(r.task.state == "answered" for r in outcome.results) else 1


async def _amain(argv: list[str] | None = None) -> int:
    args = _parse(argv)
    root = Path(args.root).resolve()
    config = resolve_config(args.provider, args.model, args.base_url)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    journal = Journal(results_path(f"swarm-journal-{stamp}.jsonl"))

    async with open_harness(config, base_url=args.base_url, root=root, steps=args.steps,
                            slots=args.slots, threads=args.threads,
                            ctx_per_slot=args.ctx_per_slot, timeout_s=args.timeout,
                            max_retries=args.retries, journal=journal,
                            trajectories=trajectories_dir(args.trajectory)) as harness:
        if config.provider == "local" and not args.base_url:
            # One server for every task: the measurement that sizes the whole swarm.
            print(f"provider=local model={config.model} slots={args.slots} "
                  f"tasks={len(args.task)} root={root}", flush=True)
        return await _run(args, journal, harness)


def main(argv: list[str] | None = None) -> int:
    load_env_file()
    return asyncio.run(_amain(argv))
