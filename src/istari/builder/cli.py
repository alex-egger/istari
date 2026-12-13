"""istari build "<task>" --root .

One agent, one worktree, one verdict. The agent changes the repository inside a
worktree of its own; the validator decides against git rather than against the
model's account; and only a passing verdict becomes a commit, so a failed branch
cannot be merged by accident later.
"""

from __future__ import annotations

import argparse
import asyncio
import shlex
import sys
import time
from pathlib import Path
from typing import Final

from istari.agent.provider import ProviderConfig, build_model, resolve_config
from istari.agent.schema import StepRecord
from istari.agent.server import serve
from istari.agent.trace import print_step, summarise_step
from istari.agent.trajectory import TrajectoryWriter, serving_info
from istari.bench import fetch as fetch_mod
from istari.cli import (
    add_capture_args,
    add_model_args,
    add_serving_args,
    exit_code,
    print_verdict,
)
from istari.envfile import load as load_env_file
from istari.results import append_record, results_path, trajectories_dir
from istari.swarm import (
    GitError,
    Journal,
    JournalEntry,
    MergeOutcome,
    MergeQueue,
    WorktreePool,
    changed_paths,
    commit_paths,
)

from .react import run_build
from .record import BuildRecord
from .schema import BuildRun
from .validate import validate_change

MAX_TASK_CHARS: Final[int] = 200
MAX_DETAIL_CHARS: Final[int] = 200
MAX_SUBJECT_CHARS: Final[int] = 72


def _parse(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="istari build")
    parser.add_argument("task", help="what the agent should change")
    parser.add_argument("--root", default=".", help="git repository the agent works in")
    add_model_args(parser)
    add_serving_args(parser)
    add_capture_args(parser)
    parser.add_argument("--agent", default=None, help="agent name; also its worktree directory")
    parser.add_argument("--worktrees", default=None,
                        help="where worktrees live; default <root>/.worktrees")
    parser.add_argument("--target", default="main",
                        help="branch the integration branch starts from; never merged into")
    parser.add_argument("--test-cmd", default=None,
                        help="fixed command the harness runs in the worktree after the agent finishes")
    parser.add_argument("--no-merge", action="store_true",
                        help="commit on the agent branch and stop; do not integrate")
    return parser.parse_args(argv)


async def _amain(argv: list[str] | None = None) -> int:
    args = _parse(argv)
    root = Path(args.root).resolve()
    config: ProviderConfig = resolve_config(args.provider, args.model, args.base_url)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    agent = args.agent or f"builder-{stamp}"
    branch = f"istari/{agent}"

    # Weights are resolved before anything is created: a missing manifest should
    # cost a message, not a stray worktree and branch.
    weights: Path | None = None
    if config.provider == "local" and not args.base_url:
        weights = fetch_mod.resolve(config.model)

    pool = WorktreePool(root, base=Path(args.worktrees) if args.worktrees else None)
    try:
        worktree = await pool.acquire(agent, branch)
    except GitError as exc:
        print(f"cannot create a worktree in {root}: {exc}", file=sys.stderr)
        return 2
    journal = Journal(results_path(f"build-journal-{agent}.jsonl"))
    await journal.append(JournalEntry(kind="task", agent=agent,
                                      detail=args.task[:MAX_TASK_CHARS], at=time.time()))
    print(f"provider={config.provider} model={config.model} agent={agent} branch={branch}", flush=True)
    print(f"worktree={worktree.path}", flush=True)

    async def sink(step: StepRecord) -> None:
        print_step(step)
        await journal.append(JournalEntry(kind="step", agent=agent,
                                          detail=summarise_step(step), at=time.time()))

    directory = trajectories_dir(args.trajectory)
    writer: TrajectoryWriter | None = None

    async def build(endpoint: ProviderConfig) -> BuildRun:
        nonlocal writer
        model = build_model(endpoint, timeout_s=args.timeout, max_retries=args.retries)
        if directory is not None:
            # Named for the agent rather than the task: a build's trajectory is
            # read next to its worktree, its journal and its branch.
            writer = TrajectoryWriter.create(
                directory, name=f"build-{agent}", task=args.task,
                provider=endpoint.provider, model=endpoint.model, root=worktree.path,
                serving=serving_info(base_url=endpoint.base_url, slots=args.slots,
                                     threads=args.threads, ctx_per_slot=args.ctx_per_slot))
        return await run_build(model, args.task, worktree.path,
                               max_steps=args.steps, on_step=sink, trajectory=writer)

    # The server is stopped before the tests run: a test command in the worktree
    # should not be competing with a 6 GB model for RAM.
    if weights is not None:
        async with serve(weights, slots=args.slots, threads=args.threads,
                         ctx_per_slot=args.ctx_per_slot) as base_url:
            run = await build(resolve_config("local", config.model, base_url))
    else:
        run = await build(config)

    test_cmd = shlex.split(args.test_cmd) if args.test_cmd else None
    # Snapshotted before the tests run: a test command leaves scratch behind, and
    # the commit must carry the agent's work and nothing else.
    changed = await changed_paths(worktree.path)
    verdict = await validate_change(run.artifact, worktree.path, test_cmd=test_cmd,
                                    changed=changed)
    print_verdict(run, verdict)
    if writer is not None:
        await writer.verdict(verdict)
        print(f"trajectory: {writer.path}")
    failed = ", ".join(verdict.failed_names)
    await journal.append(JournalEntry(
        kind="verdict", agent=agent, at=time.time(),
        detail="verdict PASS" if verdict.passed else f"verdict FAIL: {failed}"))

    # A change that failed validation never becomes a commit, so a failed branch
    # cannot be merged by accident later.
    if verdict.passed:
        subject = args.task.strip().splitlines()[0][:MAX_SUBJECT_CHARS]
        try:
            sha = await commit_paths(worktree.path, changed, f"istari: {subject}")
        except GitError as exc:
            print(f"commit failed: {exc}", file=sys.stderr)
            await journal.append(JournalEntry(kind="verdict", agent=agent, at=time.time(),
                                              detail=f"commit failed: {exc}"[:MAX_DETAIL_CHARS]))
            return 2
        print(f"committed {sha[:12]} on {branch}")

    outcome: MergeOutcome | None = None
    if not args.no_merge:
        queue = MergeQueue(root, args.target)
        submitted = await queue.submit(branch, verdict)
        outcomes = [submitted] if submitted.state != "queued" else await queue.drain()
        outcome = outcomes[0] if outcomes else None
        for item in outcomes:
            print(f"  {item.state:<9} {item.branch}  {item.detail}")
        if queue.last_integration:
            print(f"integration branch: {queue.last_integration} "
                  "(read it, then merge it yourself)")
        if outcome is not None:
            await journal.append(JournalEntry(kind="merge", agent=agent, at=time.time(),
                                              detail=f"{outcome.state}: {outcome.detail}"))

    if verdict.passed and not args.no_merge:
        # Force, because the test command may have left ignored scratch behind
        # (__pycache__, a virtualenv) and that must not block the cleanup. Every
        # tracked change is already committed.
        await pool.release(worktree, force=True)
    else:
        print(f"worktree kept at {worktree.path}")

    append_record(
        results_path(f"build-{config.provider}-{config.model}.jsonl"),
        BuildRecord(task=args.task, provider=config.provider, model=config.model,
                    agent=agent, branch=branch, steps=run.steps, artifact=run.artifact,
                    stopped=run.stopped, error=run.error, verdict=verdict, merge=outcome,
                    at=time.time()))

    return exit_code(run, verdict)


def main(argv: list[str] | None = None) -> int:
    load_env_file()
    return asyncio.run(_amain(argv))
