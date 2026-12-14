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

The sequence itself - worktree, run, verdict, commit, integration, record - is
BuildPipeline's, which `istari swarm --build` runs once per task. What is left
here is what only this command has: the flags, the server it starts around its
one run and stops before the tests, and the lines it prints.
"""

from __future__ import annotations

import argparse
import asyncio
import shlex
import sys
import time
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path

from istari.agent.provider import ProviderConfig, build_model, resolve_config
from istari.agent.server import serve
from istari.agent.trace import print_step
from istari.bench import fetch as fetch_mod
from istari.cli import (
    add_capture_args,
    add_checkpoint_args,
    add_model_args,
    add_serving_args,
    add_stream_args,
    model_config,
    token_printer,
)
from istari.envfile import load as load_env_file
from istari.results import results_path, trajectories_dir
from istari.swarm import Journal, Task, WorktreePool, commit_paths, ref_exists

from .pipeline import BuildPipeline, BuildSpec, Session, WorktreeUnavailable, one_line
from .pipeline import integrate as _integrate
from .react import run_build

_one_line = one_line
"""The pipeline's one-liner, under the name this command has always exposed."""


def _parse(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="istari build")
    parser.add_argument("task", help="what the agent should change")
    parser.add_argument("--root", default=".", help="git repository the agent works in")
    add_model_args(parser)
    add_serving_args(parser)
    add_capture_args(parser)
    add_stream_args(parser)
    add_checkpoint_args(parser)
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


async def _amain(argv: list[str] | None = None) -> int:
    args = _parse(argv)
    root = Path(args.root).resolve()
    config = model_config(args)
    if config is None:
        return 2
    stamp = time.strftime("%Y%m%d-%H%M%S")
    agent = args.agent or f"builder-{stamp}"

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

    with token_printer(args) as on_token:

        def session(endpoint: ProviderConfig) -> Session:
            """The model these flags ask for, reached at endpoint."""
            return Session(
                model=build_model(endpoint, timeout_s=args.timeout, max_retries=args.retries,
                                  max_tokens=args.max_tokens, temperature=args.temperature),
                base_url=endpoint.base_url, on_token=on_token)

        @asynccontextmanager
        async def model(_task: Task) -> AsyncGenerator[Session]:
            """The endpoint for the length of the run, and a server around it when one is needed.

            The server is stopped before the tests run: a test command in the
            worktree should not be competing with a 6 GB model for RAM.
            """
            if weights is not None:
                async with serve(weights, slots=args.slots, threads=args.threads,
                                 ctx_per_slot=args.ctx_per_slot) as base_url:
                    yield session(resolve_config("local", config.model, base_url))
            else:
                yield session(config)

        spec = BuildSpec(
            provider=config.provider, model=config.model, steps=args.steps,
            ctx_per_slot=args.ctx_per_slot, max_tokens=args.max_tokens,
            checkpoint=args.checkpoint, slots=args.slots, threads=args.threads,
            test_cmd=shlex.split(args.test_cmd) if args.test_cmd else None,
            merge=not args.no_merge, trajectories=trajectories_dir(args.trajectory))
        # The run, the commit and the integration are looked up here rather than
        # left to the pipeline's defaults, so a caller that replaces one of them
        # on this module replaces the one the pipeline uses.
        pipeline = BuildPipeline(
            root, spec, model=model, target=args.target,
            pool=WorktreePool(root, base=Path(args.worktrees) if args.worktrees else None),
            journal=Journal(results_path(f"build-journal-{agent}.jsonl")),
            run=run_build, commit=commit_paths, integrate=_integrate,
            say=lambda _task_id, text: print(text, flush=True),
            err=lambda _task_id, text: print(text, file=sys.stderr, flush=True),
            on_step=lambda _task_id, step: print_step(step),
            name=lambda _task: agent)
        try:
            build = await pipeline.run_task(Task(id=agent, prompt=args.task, root=str(root)))
        except WorktreeUnavailable as exc:
            print(exc, file=sys.stderr)
            return 2
    return build.code


def main(argv: list[str] | None = None) -> int:
    load_env_file()
    return asyncio.run(_amain(argv))
