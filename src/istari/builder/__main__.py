"""istari build "<task>" --root ."""

from __future__ import annotations

import argparse
import asyncio
import shlex
import sys
import time
from pathlib import Path
from typing import Final

from pydantic import BaseModel, ConfigDict

from istari.agent.provider import PROVIDERS, ProviderConfig, build_model, resolve_config
from istari.agent.react import DEFAULT_MAX_STEPS
from istari.agent.schema import (
    AnswerStep,
    StepRecord,
    StopReason,
    ToolCallStep,
    ToolResultStep,
)
from istari.agent.validate import Verdict
from istari.bench import bench as bench_mod
from istari.bench import fetch as fetch_mod
from istari.bench.models import REPO_ROOT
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
from .schema import ChangeArtifact
from .validate import validate_change

RESULTS: Final[Path] = REPO_ROOT / "bench-results"
MAX_TASK_CHARS: Final[int] = 200
MAX_DETAIL_CHARS: Final[int] = 200
MAX_SUBJECT_CHARS: Final[int] = 72


class BuildRecord(BaseModel):
    """One line of bench-results/build-<provider>-<model>.jsonl.

    The worktree path is deliberately absent: it is absolute, and a record that
    gets committed should not carry this machine's home directory.
    """

    model_config = ConfigDict(extra="forbid")

    task: str
    provider: str
    model: str
    agent: str
    branch: str
    steps: list[StepRecord]
    artifact: ChangeArtifact | None
    stopped: StopReason
    error: str | None
    verdict: Verdict
    merge: MergeOutcome | None
    at: float


def _print_step(step: StepRecord) -> None:
    match step:
        case ToolCallStep(tools=calls):
            print("  tool_call: " + ", ".join(f"{c.name}({c.args})" for c in calls), flush=True)
        case ToolResultStep(name=name, content=content):
            print(f"    -> {name}: {content[:120]}", flush=True)
        case AnswerStep(content=content):
            print(f"  answer: {content[:200]}", flush=True)


def _detail(step: StepRecord) -> str:
    """One journal line for a step: what happened, without the payload."""
    match step:
        case ToolCallStep(tools=calls):
            return "tool_call: " + ", ".join(c.name for c in calls)
        case ToolResultStep(name=name):
            return f"result: {name}"
        case AnswerStep(content=content):
            return f"answer: {content[:MAX_DETAIL_CHARS]}"
    return "step"


def _parse(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="istari build")
    parser.add_argument("task", help="what the agent should change")
    parser.add_argument("--root", default=".", help="git repository the agent works in")
    parser.add_argument("--provider", choices=PROVIDERS, default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--base-url", default=None,
                        help="reuse a running OpenAI-compatible server instead of starting one")
    parser.add_argument("--steps", type=int, default=DEFAULT_MAX_STEPS, help="tool-call budget")
    parser.add_argument("--slots", type=int, default=4)
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--ctx-per-slot", type=int, default=8192)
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
    journal = Journal(RESULTS / f"build-journal-{agent}.jsonl")
    await journal.append(JournalEntry(kind="task", agent=agent,
                                      detail=args.task[:MAX_TASK_CHARS], at=time.time()))
    print(f"provider={config.provider} model={config.model} agent={agent} branch={branch}", flush=True)
    print(f"worktree={worktree.path}", flush=True)

    async def sink(step: StepRecord) -> None:
        _print_step(step)
        await journal.append(JournalEntry(kind="step", agent=agent,
                                          detail=_detail(step), at=time.time()))

    server = None
    if weights is not None:
        server = bench_mod.server_for(weights, slots=args.slots, threads=args.threads,
                                      ctx_per_slot=args.ctx_per_slot)
        await asyncio.to_thread(server.start)
        config = resolve_config("local", config.model, server.cfg.base_url + "/v1")

    try:
        model = build_model(config)
        run = await run_build(model, args.task, worktree.path, max_steps=args.steps, on_step=sink)
    finally:
        if server is not None:
            await asyncio.to_thread(server.stop)

    test_cmd = shlex.split(args.test_cmd) if args.test_cmd else None
    # Snapshotted before the tests run: a test command leaves scratch behind, and
    # the commit must carry the agent's work and nothing else.
    changed = await changed_paths(worktree.path)
    verdict = await validate_change(run.artifact, worktree.path, test_cmd=test_cmd,
                                    changed=changed)
    print(f"\nstopped: {run.stopped}")
    if run.error:
        print(f"  {run.error}")
    for finding in verdict.findings:
        print(f"  {'PASS' if finding.passed else 'FAIL'}  {finding.name:<20} {finding.detail}")
    print(f"verdict: {'PASS' if verdict.passed else 'FAIL'}")
    failed = [f.name for f in verdict.findings if not f.passed]
    await journal.append(JournalEntry(
        kind="verdict", agent=agent, at=time.time(),
        detail="verdict PASS" if verdict.passed else f"verdict FAIL: {', '.join(failed)}"))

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

    RESULTS.mkdir(parents=True, exist_ok=True)
    record = BuildRecord(task=args.task, provider=config.provider, model=config.model,
                         agent=agent, branch=branch, steps=run.steps, artifact=run.artifact,
                         stopped=run.stopped, error=run.error, verdict=verdict, merge=outcome,
                         at=time.time())
    with (RESULTS / f"build-{config.provider}-{config.model}.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(record.model_dump_json() + "\n")

    if run.stopped in {"error", "context_exhausted"}:
        return 2
    return 0 if verdict.passed else 1


def main(argv: list[str] | None = None) -> int:
    return asyncio.run(_amain(argv))


if __name__ == "__main__":
    raise SystemExit(main())
