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

from istari.agent.provider import ProviderConfig, build_model, resolve_config
from istari.agent.react import run_agent
from istari.agent.record import RunRecord
from istari.agent.schema import AgentRun, StepRecord
from istari.agent.server import serve
from istari.agent.trace import print_step, summarise_step
from istari.agent.validate import Verdict, validate_artifact
from istari.bench import fetch as fetch_mod
from istari.cli import add_model_args, add_serving_args
from istari.envfile import load as load_env_file
from istari.results import append_record, results_path

from .journal import Journal, JournalEntry
from .scheduler import Outcome, Scheduler, Task, TaskResult


def _parse(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="istari swarm")
    parser.add_argument("task", nargs="+", help="one question per task")
    parser.add_argument("--root", default=".", help="directory the agents may read")
    add_model_args(parser, steps_help="tool-call budget per task")
    add_serving_args(parser,
                     slots_help="agents in flight at once; the server is started with the same count")
    return parser.parse_args(argv)


async def _run(args: argparse.Namespace, root: Path, config: ProviderConfig) -> int:
    stamp = time.strftime("%Y%m%d-%H%M%S")
    journal = Journal(results_path(f"swarm-journal-{stamp}.jsonl"))
    model = build_model(config)
    scheduler = Scheduler(slots=args.slots, ctx_per_slot=args.ctx_per_slot, journal=journal)

    tasks = [Task(id=f"task-{index + 1}", prompt=prompt, root=str(root))
             for index, prompt in enumerate(args.task)]
    for task in tasks:
        await scheduler.submit(task)

    runs: dict[str, AgentRun] = {}
    verdicts: dict[str, Verdict] = {}

    async def sink(task_id: str, step: StepRecord) -> None:
        print_step(step, label=f"[{task_id}] ")
        await journal.append(JournalEntry(kind="step", agent=task_id,
                                          detail=summarise_step(step), at=time.time()))

    async def runner(task: Task) -> Outcome:
        """One agent: investigate, then let the validator decide."""
        run = await run_agent(model, task.prompt, Path(task.root), max_steps=args.steps,
                              on_step=lambda step: sink(task.id, step))
        verdict = validate_artifact(run.artifact, Path(task.root))
        runs[task.id] = run
        verdicts[task.id] = verdict
        if run.stopped != "answered":
            return Outcome(state="failed", detail=f"stopped: {run.stopped}")
        if not verdict.passed:
            failed = ", ".join(verdict.failed_names)
            return Outcome(state="failed", detail=f"verdict FAIL: {failed}")
        return Outcome(state="answered", detail="verdict PASS")

    def on_start(task: Task) -> None:
        print(f"[{task.id}] start: {task.prompt[:80]}", flush=True)

    def on_finish(result: TaskResult) -> None:
        print(f"[{result.task.id}] {result.task.state}: {result.detail}", flush=True)

    results = await scheduler.run(runner, on_start=on_start, on_finish=on_finish)

    print()
    for result in results:
        verdict = verdicts.get(result.task.id)
        mark = "PASS" if verdict is not None and verdict.passed else "FAIL"
        print(f"{result.task.id:<10} {result.task.state:<9} {mark}  {result.task.prompt[:60]}")

    out = results_path(f"swarm-{config.provider}-{config.model}.jsonl")
    for result in results:
        run = runs.get(result.task.id)
        if run is None:
            continue
        append_record(out, RunRecord(task=run.task, provider=config.provider, model=config.model,
                                     root=args.root, steps=run.steps, artifact=run.artifact,
                                     stopped=run.stopped, error=run.error,
                                     verdict=verdicts[result.task.id], at=time.time()))

    return 0 if all(r.task.state == "answered" for r in results) else 1


async def _amain(argv: list[str] | None = None) -> int:
    args = _parse(argv)
    root = Path(args.root).resolve()
    config = resolve_config(args.provider, args.model, args.base_url)
    if config.provider != "local" or args.base_url:
        return await _run(args, root, config)

    # One server for every task: the measurement that sizes the whole swarm.
    weights = fetch_mod.resolve(config.model)
    async with serve(weights, slots=args.slots, threads=args.threads,
                     ctx_per_slot=args.ctx_per_slot) as base_url:
        print(f"provider=local model={config.model} slots={args.slots} "
              f"tasks={len(args.task)} root={root}", flush=True)
        return await _run(args, root, resolve_config("local", config.model, base_url))


def main(argv: list[str] | None = None) -> int:
    load_env_file()
    return asyncio.run(_amain(argv))
