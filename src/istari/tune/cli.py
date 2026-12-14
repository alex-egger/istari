"""istari tune - the question set, and the evaluation that scores a model on it.

  tasks  the set, and whether its keys still hold for a checkout
  eval   run the questions through an agent, and score every run
  score  score trajectories already on disk, without an agent or a server

The set is shipped with the package, so it is checked against the checkout it is
run in rather than against a copy: a key that names a file this repository no
longer has is wrong now, and the linter says so before anything is measured with
it.

eval and score share the scoring. eval runs the agent first, with trajectory
capture on, and then reads what the trajectories say - which is what makes a
score re-runnable with a different judge, or after the keys changed, without
paying for the agent again.
"""

from __future__ import annotations

import argparse
import asyncio
import inspect
import sys
from collections.abc import AsyncGenerator, Callable, Sequence
from contextlib import (
    AbstractAsyncContextManager,
    AsyncExitStack,
    asynccontextmanager,
    nullcontext,
)
from pathlib import Path
from typing import Any

from istari.agent.provider import PROVIDERS
from istari.agent.validate import Verdict
from istari.cli import (
    add_checkpoint_args,
    add_model_args,
    add_serving_args,
    model_config,
)
from istari.envfile import load as load_env_file

from .judge import DEFAULT_JUDGE_MODEL, RubricJudge, rubric_digest
from .score import EvalRecord, append_eval, by_question, score_run, summarise
from .tasks import DEFAULT_TASKS, Task, lint_tasks, load_tasks
from .trace import trajectory_start

Opener = Callable[..., AbstractAsyncContextManager[Any]]
"""How a harness is opened. A command takes it as an argument so a test can run
the real loop against a scripted model without starting a server."""

_TASKS_HELP = "question set to read; default the istari set shipped with the package"


def _add_judge_args(parser: argparse.ArgumentParser, *, on: bool) -> None:
    """Who judges, and whether to ask at all.

    The rubric is on for eval and off for score: score is the command that reads
    trajectories without starting anything, and asking a judge means starting
    something.
    """
    if on:
        parser.add_argument("--no-judge", action="store_true",
                            help="skip the rubric; score the key, the validator and the "
                                 "trajectory checks only")
    else:
        parser.add_argument("--judge", action="store_true",
                            help="also ask the rubric judge; starts a local judge server "
                                 "unless --judge-base-url is given")
    parser.add_argument("--judge-provider", choices=PROVIDERS, default="local",
                        help="local keeps the transcript on this machine; a hosted judge "
                             "sends file contents out")
    parser.add_argument("--judge-model", default=DEFAULT_JUDGE_MODEL,
                        help=f"the model that judges; default {DEFAULT_JUDGE_MODEL}")
    parser.add_argument("--judge-base-url", default=None,
                        help="reuse a running OpenAI-compatible judge instead of starting one")


def _parse(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="istari tune")
    sub = parser.add_subparsers(dest="cmd", required=True, metavar="command")

    p = sub.add_parser("tasks", help="list the question set, and check its answer keys")
    p.add_argument("--tasks", default=None, help=_TASKS_HELP)
    p.add_argument("--root", default=".", help="repository the keys are checked against")
    p.add_argument("--check", action="store_true",
                   help="lint every key against --root; exit 1 when a key is wrong")
    p.add_argument("--json", action="store_true", help="print JSON instead of a table")
    p.set_defaults(func=cmd_tasks)

    p = sub.add_parser("eval", help="run the question set through an agent, and score every run")
    p.add_argument("--tasks", default=None, help=_TASKS_HELP)
    p.add_argument("--root", default=".", help="repository the agent reads")
    p.add_argument("--ids", default=None,
                   help="comma-separated question ids to run; default every question")
    p.add_argument("--limit", type=int, default=None,
                   help="run only the first N questions of the selection")
    p.add_argument("--no-lint", action="store_true",
                   help="run the questions even when a key does not hold for --root")
    add_model_args(p, steps_help="tool-call budget per question")
    add_serving_args(p,
                     slots_help="agents in flight at once; the server is started with the same count")
    add_checkpoint_args(p)
    _add_judge_args(p, on=True)
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("score", help="score trajectories already on disk")
    p.add_argument("--trajectories", default=None,
                   help="directory of trajectories; default bench-results/trajectories")
    p.add_argument("--tasks", default=None, help=_TASKS_HELP)
    p.add_argument("--record", action="store_true",
                   help="append one record per trajectory to "
                        "bench-results/eval-<provider>-<model>.jsonl; default print only")
    _add_judge_args(p, on=False)
    p.set_defaults(func=cmd_score)
    return parser.parse_args(argv)


def _tasks_path(args: argparse.Namespace) -> Path:
    return Path(args.tasks) if args.tasks else DEFAULT_TASKS


def _select(tasks: Sequence[Task], *, ids: str | None, limit: int | None) -> list[Task]:
    """The questions to run: those --ids names, then the first --limit of them.

    File order is kept either way, so a slice is the same slice on every run and
    a measurement can be compared with the next one.
    """
    chosen = list(tasks)
    if ids is not None:
        wanted = {name.strip() for name in ids.split(",") if name.strip()}
        unknown = sorted(wanted - {task.id for task in tasks})
        if unknown:
            raise ValueError(f"no question with id {', '.join(unknown)}")
        chosen = [task for task in tasks if task.id in wanted]
    if limit is not None:
        chosen = chosen[:max(0, limit)]
    return chosen


def cmd_tasks(args: argparse.Namespace) -> int:
    path = _tasks_path(args)
    try:
        tasks = load_tasks(path)
    except (OSError, ValueError) as exc:
        print(f"cannot read {path}: {exc}", file=sys.stderr)
        return 2

    if args.check:
        verdict = lint_tasks(tasks, Path(args.root).resolve())
        if args.json:
            print(verdict.model_dump_json())
        else:
            for finding in verdict.findings:
                if not finding.passed:
                    print(f"  FAIL  {finding.name:<44} {finding.detail}")
            print(f"keys: {len(tasks)} tasks, {len(verdict.failed_names)} problem(s)")
        return 0 if verdict.passed else 1

    if args.json:
        for task in tasks:
            print(task.model_dump_json())
        return 0

    print(f"{path}: {len(tasks)} task(s)")
    for task in tasks:
        tags = "  [" + ", ".join(task.tags) + "]" if task.tags else ""
        print(f"  {task.id:<22} {task.question}{tags}")
    return 0


@asynccontextmanager
async def _judge_for(args: argparse.Namespace, opener: Opener) -> AsyncGenerator[RubricJudge | None]:
    """The rubric judge for the length of the block, or None when it cannot be started.

    A judge that cannot be reached costs the rubric, not the run: by the time
    this is opened the agent work is done and on disk.
    """
    from istari.agent.provider import resolve_config
    from istari.bench import fetch as fetch_mod

    async with AsyncExitStack() as stack:
        try:
            config = resolve_config(args.judge_provider, args.judge_model, args.judge_base_url)
            if config.provider == "local" and not args.judge_base_url:
                fetch_mod.resolve(config.model)
            # One sequence at a time, so every thread serves the one prefill.
            harness = await stack.enter_async_context(
                opener(config, base_url=args.judge_base_url, slots=1))
            judge = RubricJudge(harness.model, provider=config.provider,
                                model_name=config.model)
        except (Exception, SystemExit) as exc:
            print(f"no rubric: the judge could not be started: {exc}", file=sys.stderr)
            yield None
            return
        yield judge


def _rate(count: int, runs: int) -> str:
    return f"{count}/{runs}  {count / runs:.0%}" if runs else "0/0"


def _mark(verdict: Verdict | None) -> str:
    if verdict is None:
        return "-"
    return "PASS" if verdict.passed else "FAIL"


def _table_header() -> str:
    return (f"  {'id':<24} {'stopped':<17} {'key':<5} {'valid':<5} {'trace':<5} "
            f"{'rubric':<6} {'calls':>5} {'err':>3} {'read':>4}  fallback")


def _table_row(record: EvalRecord) -> str:
    rubric = record.judge.rubric if record.judge is not None else None
    return (f"  {record.task_id:<24} {record.stopped or 'no end':<17} "
            f"{_mark(record.key):<5} {_mark(record.validator):<5} {_mark(record.trace):<5} "
            f"{f'{rubric.total}/8' if rubric is not None else '-':<6} "
            f"{record.counts.tool_calls:>5} {record.counts.tool_errors:>3} "
            f"{record.counts.files_read:>4}  {'yes' if record.counts.fallback_report else 'no'}")


def _report(records: Sequence[EvalRecord]) -> None:
    """Why each run failed, what the judge faulted, and what it all adds up to."""
    failures: list[str] = []
    faults: list[str] = []
    for record in records:
        if record.error:
            failures.append(f"  {record.task_id:<24} {'run':<9} {record.error}")
        for label, verdict in (("validator", record.validator), ("key", record.key),
                               ("trace", record.trace)):
            for finding in (verdict.findings if verdict is not None else []):
                if not finding.passed:
                    failures.append(f"  {record.task_id:<24} {label:<9} "
                                    f"{finding.name}: {finding.detail}")
        judge = record.judge
        if judge is None:
            continue
        if judge.rubric is None:
            faults.append(f"  {record.task_id:<24} no rubric: {judge.detail}")
        else:
            faults.extend(f"  {record.task_id:<24} {name} {item.score}/2: {item.reason}"
                          for name, item in judge.rubric.items() if item.score < 2)
    if failures:
        print("\nwhat failed")
        print("\n".join(failures))
    if faults:
        print("\nwhat the judge faulted")
        print("\n".join(faults))

    print("\nsummary")
    judges = sorted({(record.judge.provider, record.judge.model, record.judge.rubric_sha256[:12])
                     for record in records if record.judge is not None})
    for provider, model, digest in judges:
        print(f"  judged by {provider}/{model}, rubric {digest}")
    for summary in summarise(records):
        print(f"  {summary.provider}/{summary.model}: {summary.runs} run(s)")
        print(f"    {'answer key':<28}{_rate(summary.key_passed, summary.runs)}")
        print(f"    {'artifact validator':<28}{_rate(summary.validator_passed, summary.runs)}")
        for name, passed in summary.trace_passed:
            print(f"    {name:<28}{_rate(passed, summary.runs)}")
        if summary.judged:
            print(f"    {'rubric':<28}{summary.rubric_total:.1f} / 8"
                  f"  over {summary.judged} judged run(s)")
            for name, mean in summary.rubric_means:
                print(f"      {name:<26}{mean:.1f} / 2")
        else:
            print(f"    {'rubric':<28}not judged")
        print(f"    {'mean tool calls':<28}{summary.mean_tool_calls:.1f}")
        print(f"    {'tool errors':<28}{summary.tool_errors}")
        print(f"    {'budget exhausted':<28}{_rate(summary.budget_exhausted, summary.runs)}")
        print(f"    {'context budget refused':<28}{_rate(summary.context_refused, summary.runs)}")
        print(f"    {'checkpoints taken':<28}{summary.checkpoints}")
        print(f"    {'context exhausted':<28}{_rate(summary.context_exhausted, summary.runs)}")
        print(f"    {'fallback report':<28}{_rate(summary.fallback_reports, summary.runs)}")
        print(f"    {'excluded from training':<28}{_rate(summary.excluded, summary.runs)}"
              "  (validator, key or trajectory check failed, or the answer came "
              "from the fallback reporter)")


async def _score_jobs(jobs: Sequence[tuple[Task, Path]], args: argparse.Namespace,
                      opener: Opener, *, judging: bool = True, record: bool = True,
                      ) -> tuple[list[EvalRecord], int, list[Path], int]:
    """Score every trajectory, printing each row as it lands.

    Returns the records, the number of trajectories that could not be read, the
    record files that were written, and the number of scorings that were already
    in those files and so were not written again.
    """
    from istari.agent.trajectory import read_trajectory

    records: list[EvalRecord] = []
    paths: dict[Path, int] = {}
    unreadable = 0
    repeated = 0
    async with (_judge_for(args, opener) if judging else nullcontext(None)) as judge:
        if judge is not None:
            print(f"\njudge: {judge.provider}/{judge.model_name}, rubric {rubric_digest()[:12]}",
                  flush=True)
        print(_table_header(), flush=True)
        for task, trajectory in jobs:
            try:
                scored = await score_run(task, read_trajectory(trajectory),
                                         trajectory=trajectory, judge=judge)
            except (OSError, ValueError) as exc:
                print(f"cannot score {trajectory}: {exc}", file=sys.stderr)
                unreadable += 1
                continue
            records.append(scored)
            if record:
                path = append_eval(scored)
                if path is None:
                    repeated += 1
                else:
                    paths[path] = paths.get(path, 0) + 1
            print(_table_row(scored), flush=True)
    if repeated:
        print(f"{repeated} scoring(s) were already in the record file; not written again",
              flush=True)
    return records, unreadable, list(paths), repeated


def _keys_hold(tasks: Sequence[Task], root: Path) -> bool:
    """Whether every key holds for the repository the agent is about to read.

    A key that names a file this root does not have, or a string no cited file
    contains, is a question nobody can answer from here: the run would pay for
    the agent and score an answer that was never possible. Finding that out
    costs a second, and is done before the first question runs.
    """
    verdict = lint_tasks(tasks, root)
    if verdict.passed:
        return True
    print(f"the answer keys do not hold for {root}:", file=sys.stderr)
    for finding in verdict.findings:
        if not finding.passed:
            print(f"  FAIL  {finding.name}: {finding.detail}", file=sys.stderr)
    print("fix the keys, or pass --no-lint to measure with them as they are",
          file=sys.stderr)
    return False


def _withheld_key(path: Path, root: Path) -> str | None:
    """The question set as the agent's tools know it, when the root holds it.

    The key is the ground truth of the run, and a model that can open the file
    it is measured against has not been measured. A set that lives outside the
    root needs nothing withheld: the tools refuse a path outside it anyway.
    """
    try:
        return path.resolve().relative_to(root).as_posix()
    except ValueError:
        return None


async def cmd_eval(args: argparse.Namespace, *, opener: Opener | None = None) -> int:
    """Run the selected questions, score every run, and leave a record of each."""
    from istari.harness import open_harness
    from istari.results import trajectories_dir
    from istari.swarm.scheduler import Task as SwarmTask
    from istari.swarm.scheduler import TaskResult

    path = _tasks_path(args)
    try:
        tasks = load_tasks(path)
    except (OSError, ValueError) as exc:
        print(f"cannot read {path}: {exc}", file=sys.stderr)
        return 2
    try:
        tasks = _select(tasks, ids=args.ids, limit=args.limit)
    except ValueError as exc:
        print(f"cannot select questions: {exc}", file=sys.stderr)
        return 2
    if not tasks:
        print("no questions selected", file=sys.stderr)
        return 2

    root = Path(args.root).resolve()
    if not args.no_lint and not _keys_hold(tasks, root):
        return 2

    config = model_config(args)
    if config is None:
        return 2

    directory = trajectories_dir(True)
    opener = opener or open_harness
    withheld = _withheld_key(path, root)
    print(f"eval: {config.provider}/{config.model}  {len(tasks)} question(s)  root={root}")
    if withheld is not None:
        print(f"answer key withheld from the agent: {withheld}")
    print(f"trajectories: {directory}", flush=True)

    def on_start(task: SwarmTask) -> None:
        print(f"[{task.id}] start", flush=True)

    def on_finish(result: TaskResult) -> None:
        print(f"[{result.task.id}] {result.task.state}: {result.detail}", flush=True)

    async with opener(config, base_url=args.base_url, root=root, steps=args.steps,
                      slots=args.slots, threads=args.threads, ctx_per_slot=args.ctx_per_slot,
                      timeout_s=args.timeout, max_retries=args.retries,
                      max_tokens=args.max_tokens, temperature=args.temperature,
                      checkpoint=args.checkpoint, trajectories=directory,
                      deny=[withheld] if withheld is not None else []) as harness:
        try:
            outcome = await harness.swarm([task.question for task in tasks],
                                          ids=[task.id for task in tasks],
                                          on_start=on_start, on_finish=on_finish)
        except ValueError as exc:
            print(f"the scheduler refused a question: {exc}", file=sys.stderr)
            return 2

    jobs: list[tuple[Task, Path]] = []
    missing = 0
    for task in tasks:
        trajectory = outcome.trajectories.get(task.id)
        if trajectory is None:
            print(f"[{task.id}] no trajectory was written; not scored", file=sys.stderr)
            missing += 1
        else:
            jobs.append((task, trajectory))

    records, unreadable, paths, _ = await _score_jobs(jobs, args, opener,
                                                      judging=not args.no_judge)
    _report(records)
    for record_path in paths:
        print(f"records: {record_path}")
    return 2 if missing or unreadable else 0


async def cmd_score(args: argparse.Namespace, *, opener: Opener | None = None) -> int:
    """Score trajectories already on disk. No agent, and no server unless asked to judge.

    Nothing is written unless --record asks for it: a re-score that appended by
    default would leave a later record without a rubric behind one that has one.
    """
    from istari.agent.trajectory import read_trajectory
    from istari.harness import open_harness
    from istari.results import trajectory_root

    path = _tasks_path(args)
    try:
        wanted = by_question(load_tasks(path))
    except (OSError, ValueError) as exc:
        print(f"cannot read {path}: {exc}", file=sys.stderr)
        return 2

    directory = Path(args.trajectories).expanduser() if args.trajectories else trajectory_root()
    if not directory.is_dir():
        print(f"no trajectories at {directory}", file=sys.stderr)
        return 2

    jobs: list[tuple[Task, Path]] = []
    unreadable = skipped = unmatched = 0
    for trajectory in sorted(directory.glob("*.jsonl")):
        try:
            entries = read_trajectory(trajectory)
        except (OSError, ValueError) as exc:
            print(f"cannot read {trajectory}: {exc}", file=sys.stderr)
            unreadable += 1
            continue
        start = trajectory_start(entries)
        if start is None:
            skipped += 1
            continue
        task = wanted.get(start.task.strip())
        if task is None:
            unmatched += 1
            continue
        jobs.append((task, trajectory))

    print(f"score: {len(jobs)} trajectory(ies) of {len(wanted)} question(s) in {directory}",
          flush=True)
    if not jobs:
        if unreadable or skipped or unmatched:
            print(f"not scored: {unreadable} unreadable, {skipped} without a header, "
                  f"{unmatched} not in this question set")
        # An empty table that exits 0 reads as a clean score of nothing. A
        # pipeline must be able to tell a score from the absence of one.
        print(f"nothing was scored: no trajectory in {directory} is a run of this question set",
              file=sys.stderr)
        return 2
    records, unscorable, paths, _ = await _score_jobs(jobs, args, opener or open_harness,
                                                      judging=args.judge, record=args.record)
    _report(records)
    for record_path in paths:
        print(f"records: {record_path}")
    if unreadable or skipped or unmatched:
        print(f"not scored: {unreadable} unreadable, {skipped} without a header, "
              f"{unmatched} not in this question set")
    return 2 if unreadable or unscorable else 0


def main(argv: list[str] | None = None) -> int:
    load_env_file()
    args = _parse(argv)
    result = args.func(args)
    if inspect.isawaitable(result):
        return int(asyncio.run(result))
    return int(result)
