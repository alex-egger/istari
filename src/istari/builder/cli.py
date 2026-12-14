"""istari build "<task>" --root .

One agent, one worktree, one verdict. The agent changes the repository inside a
worktree of its own; the validator decides against git rather than against the
model's account; and only a passing verdict becomes a commit, so a failed branch
cannot be merged by accident later.

The worktree is cut from --target, which is also the branch the integration
branch is created from, so the tree the verdict judged is the tree the merge
integrates. The exit code says which of three things happened, and a pipeline
can act on it:

0  the verdict passed and the branch is on the integration branch, or --no-merge
   was given and the commit is on the agent's own branch;
1  the verdict failed, or the branch did not integrate ("conflict", "rejected");
2  the run itself broke: a transport error, an exhausted context, a commit that
   could not be made, or a git failure while integrating.

Every run that got as far as a worktree writes a BuildRecord and says where that
worktree is. It is removed only when the change was both committed and
integrated; anything else keeps it, because the next step is a human reading it.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import shlex
import sys
import time
from pathlib import Path
from typing import Final

from istari.agent.provider import ProviderConfig, build_model, resolve_config
from istari.agent.schema import StepRecord
from istari.agent.server import serve
from istari.agent.stream import TokenSink
from istari.agent.trace import print_step, summarise_step
from istari.agent.trajectory import TrajectoryWriter, serving_info
from istari.agent.validate import Finding, Verdict
from istari.bench import fetch as fetch_mod
from istari.cli import (
    add_capture_args,
    add_model_args,
    add_serving_args,
    add_stream_args,
    exit_code,
    model_config,
    print_verdict,
    token_printer,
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
    ref_exists,
)
from istari.swarm.git import index_snapshot

from .react import run_build
from .record import BuildRecord
from .schema import BuildRun
from .validate import snapshot_finding, validate_change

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
    add_stream_args(parser)
    parser.add_argument("--agent", default=None, help="agent name; also its worktree directory")
    parser.add_argument("--worktrees", default=None,
                        help="where worktrees live; default <root>/.worktrees")
    parser.add_argument("--target", default="main",
                        help="branch the worktree and the integration branch start from; "
                             "never merged into")
    parser.add_argument("--test-cmd", default=None,
                        help="fixed command the harness runs in the worktree after the agent finishes")
    parser.add_argument("--no-merge", action="store_true",
                        help="commit on the agent branch and stop; do not integrate")
    return parser.parse_args(argv)


def _one_line(exc: GitError | ValueError) -> str:
    """The tail of an exception as one line: git puts the explanation last."""
    return " ".join(str(exc).split())[-MAX_DETAIL_CHARS:]


async def _integrate(queue: MergeQueue, branch: str, verdict: Verdict) -> MergeOutcome | None:
    """Queue one branch, integrate it, and report what happened to it.

    A git failure during integration is an outcome rather than an exception: the
    run already has a verdict, a commit and a worktree to account for, and an
    integration that broke is one more thing the record has to say. Losing the
    record to a traceback would leave nothing to say the branch exists at all.
    """
    try:
        submitted = await queue.submit(branch, verdict)
        outcomes = [submitted] if submitted.state != "queued" else await queue.drain()
    except (GitError, ValueError) as exc:
        print(f"integration failed: {exc}", file=sys.stderr)
        return MergeOutcome(branch=branch, state="failed", detail=_one_line(exc))
    for item in outcomes:
        print(f"  {item.state:<9} {item.branch}  {item.detail}")
    return outcomes[0] if outcomes else None


async def _amain(argv: list[str] | None = None) -> int:
    args = _parse(argv)
    root = Path(args.root).resolve()
    config = model_config(args)
    if config is None:
        return 2
    stamp = time.strftime("%Y%m%d-%H%M%S")
    agent = args.agent or f"builder-{stamp}"
    branch = f"istari/{agent}"

    # Weights are resolved before anything is created: a missing manifest should
    # cost a message, not a stray worktree and branch.
    weights: Path | None = None
    if config.provider == "local" and not args.base_url:
        weights = fetch_mod.resolve(config.model)

    # Checked before the worktree exists, because a target that is not there is
    # a typo; a worktree cut from it is a repository git cannot add to, and a
    # scratch branch nobody asked for. Nothing is created on the way to this
    # message.
    if not await ref_exists(root, f"refs/heads/{args.target}"):
        print(f"target branch {args.target!r} does not exist in {root}", file=sys.stderr)
        return 2

    pool = WorktreePool(root, base=Path(args.worktrees) if args.worktrees else None)
    try:
        # Based on the target, not on HEAD: the integration branch is cut from
        # the target, and a change validated against a feature branch must not be
        # merged onto something else.
        worktree = await pool.acquire(agent, branch, base_ref=args.target)
    except (GitError, ValueError) as exc:
        print(f"cannot create a worktree in {root}: {_one_line(exc)}", file=sys.stderr)
        return 2
    steps_seen: list[StepRecord] = []
    run: BuildRun | None = None
    outcome: MergeOutcome | None = None
    detail: str | None = None
    released = False

    try:
        journal = Journal(results_path(f"build-journal-{agent}.jsonl"))
        await journal.append(JournalEntry(kind="task", agent=agent,
                                          detail=args.task[:MAX_TASK_CHARS], at=time.time()))
        print(f"provider={config.provider} model={config.model} agent={agent} branch={branch}",
              flush=True)
        print(f"worktree={worktree.path}", flush=True)

        async def sink(step: StepRecord) -> None:
            steps_seen.append(step)
            print_step(step)
            await journal.append(JournalEntry(kind="step", agent=agent,
                                              detail=summarise_step(step), at=time.time()))

        directory = trajectories_dir(args.trajectory)
        writer: TrajectoryWriter | None = None

        async def build(endpoint: ProviderConfig, on_token: TokenSink | None) -> BuildRun:
            nonlocal writer
            model = build_model(endpoint, timeout_s=args.timeout, max_retries=args.retries,
                                 max_tokens=args.max_tokens, temperature=args.temperature)
            if directory is not None:
                # Named for the agent rather than the task: a build's trajectory is
                # read next to its worktree, its journal and its branch.
                writer = TrajectoryWriter.create(
                    directory, name=f"build-{agent}", task=args.task,
                    provider=endpoint.provider, model=endpoint.model, root=worktree.path,
                    serving=serving_info(base_url=endpoint.base_url, slots=args.slots,
                                         threads=args.threads, ctx_per_slot=args.ctx_per_slot))
            return await run_build(model, args.task, worktree.path,
                                   max_steps=args.steps, on_step=sink, on_token=on_token,
                                   trajectory=writer, ctx_per_slot=args.ctx_per_slot,
                                   max_tokens=args.max_tokens)

        # The server is stopped before the tests run: a test command in the worktree
        # should not be competing with a 6 GB model for RAM.
        with token_printer(args) as on_token:
            if weights is not None:
                async with serve(weights, slots=args.slots, threads=args.threads,
                                 ctx_per_slot=args.ctx_per_slot) as base_url:
                    run = await build(resolve_config("local", config.model, base_url), on_token)
            else:
                run = await build(config, on_token)
        assert run is not None

        test_cmd = shlex.split(args.test_cmd) if args.test_cmd else None
        # Snapshotted before the tests run: a test command leaves scratch behind, and
        # the commit must carry the agent's work and nothing else.
        changed = await changed_paths(worktree.path)
        # What the commit will take, before anything else runs in the worktree.
        before = await index_snapshot(worktree.path, changed)
        verdict = await validate_change(run.artifact, worktree.path, steps=run.steps,
                                        test_cmd=test_cmd, changed=changed)
        # And again afterwards: a test command that rewrote a path would put content
        # into the commit that no finding ever saw. The verdict fails rather than the
        # commit carrying it.
        verdict = verdict.with_finding(
            snapshot_finding(before, await index_snapshot(worktree.path, changed)))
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
        commit_failed = False
        if verdict.passed:
            subject = args.task.strip().splitlines()[0][:MAX_SUBJECT_CHARS]
            try:
                sha = await commit_paths(worktree.path, changed, f"istari: {subject}")
            except (GitError, ValueError) as exc:
                commit_failed = True
                detail = f"commit failed: {_one_line(exc)}"
                print(detail, file=sys.stderr)
                await journal.append(JournalEntry(kind="verdict", agent=agent, at=time.time(),
                                                  detail=detail))
            else:
                print(f"committed {sha[:12]} on {branch}")

        # An uncommitted branch has nothing to integrate, so it is not offered: a
        # queue that merged an empty branch would report success for a change that
        # was never made.
        if not args.no_merge and not commit_failed:
            queue = MergeQueue(root, args.target)
            outcome = await _integrate(queue, branch, verdict)
            if queue.last_integration:
                print(f"integration branch: {queue.last_integration} "
                      "(read it, then merge it yourself)")
            if outcome is not None:
                await journal.append(JournalEntry(kind="merge", agent=agent, at=time.time(),
                                                  detail=f"{outcome.state}: {outcome.detail}"))

        code = exit_code(run, verdict)
        if commit_failed or (outcome is not None and outcome.state == "failed"):
            code = 2
        elif code == 0 and outcome is not None and outcome.state != "merged":
            code = 1

        if verdict.passed and outcome is not None and outcome.state == "merged":
            # Force, because the test command may have left ignored scratch behind
            # (__pycache__, a virtualenv) and that must not block the cleanup. Every
            # tracked change is already committed.
            try:
                await pool.release(worktree, force=True)
                released = True
            except GitError as exc:
                print(f"could not remove the worktree: {_one_line(exc)}", file=sys.stderr)
        if not released:
            print(f"worktree kept at {worktree.path}")

        append_record(
            results_path(f"build-{config.provider}-{config.model}.jsonl"),
            BuildRecord(task=args.task, provider=config.provider, model=config.model,
                        agent=agent, branch=branch, steps=run.steps, artifact=run.artifact,
                        stopped=run.stopped, error=run.error, verdict=verdict, merge=outcome,
                        at=time.time(),
                        kept_at=None if released else os.path.relpath(worktree.path, root),
                        detail=detail))

        return code
    except (KeyboardInterrupt, asyncio.CancelledError) as exc:
        reason = f"interrupted: {type(exc).__name__}"
        if isinstance(exc, KeyboardInterrupt) and exc.args:
            reason = f"{reason}: {exc}"
        print(f"build interrupted; worktree kept at {worktree.path}", file=sys.stderr)
        append_record(
            results_path(f"build-{config.provider}-{config.model}.jsonl"),
            BuildRecord(task=args.task, provider=config.provider, model=config.model,
                        agent=agent, branch=branch,
                        steps=run.steps if run is not None else steps_seen,
                        artifact=run.artifact if run is not None else None,
                        stopped="error", error=reason,
                        verdict=Verdict.of([Finding(name="interrupted", passed=False,
                                                    detail=reason)]),
                        merge=outcome, at=time.time(),
                        kept_at=None if released else os.path.relpath(worktree.path, root),
                        detail=detail or reason))
        raise


def main(argv: list[str] | None = None) -> int:
    load_env_file()
    return asyncio.run(_amain(argv))
