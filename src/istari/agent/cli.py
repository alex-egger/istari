"""istari agent "<question>" --root .

One investigation: start a server if the provider is local, let the agent read
the repository, then let the validator decide. The record is appended whether or
not the verdict passed - a failed run is evidence too.
"""

from __future__ import annotations

import argparse
import asyncio
import time
from pathlib import Path

from istari.bench import fetch as fetch_mod
from istari.cli import add_model_args, add_serving_args, exit_code, print_verdict
from istari.envfile import load as load_env_file
from istari.results import append_record, results_path

from .provider import ProviderConfig, build_model, resolve_config
from .react import run_agent
from .record import RunRecord
from .schema import AgentRun
from .server import serve
from .trace import print_step
from .validate import validate_artifact


def _parse(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m istari.agent")
    parser.add_argument("task", help="a question about the repository")
    parser.add_argument("--root", default=".", help="directory the agent may read")
    add_model_args(parser)
    add_serving_args(parser,
                     ctx_help="a ~3k prompt plus a ReAct scratchpad does not fit in 4096")
    return parser.parse_args(argv)


async def _investigate(args: argparse.Namespace, root: Path, config: ProviderConfig) -> AgentRun:
    """One run against an endpoint that is already reachable."""
    model = build_model(config)
    return await run_agent(model, args.task, root, max_steps=args.steps, on_step=print_step)


async def _amain(argv: list[str] | None = None) -> int:
    args = _parse(argv)
    root = Path(args.root).resolve()
    config = resolve_config(args.provider, args.model, args.base_url)
    print(f"provider={config.provider} model={config.model} root={root}", flush=True)

    if config.provider == "local" and not args.base_url:
        weights = fetch_mod.resolve(config.model)
        async with serve(weights, slots=args.slots, threads=args.threads,
                         ctx_per_slot=args.ctx_per_slot) as base_url:
            run = await _investigate(args, root, resolve_config("local", config.model, base_url))
    else:
        run = await _investigate(args, root, config)

    verdict = validate_artifact(run.artifact, root)
    print_verdict(run, verdict)
    if run.artifact is not None:
        print(f"\n{run.artifact.model_dump_json(indent=2)}")

    append_record(
        results_path(f"agent-{config.provider}-{config.model}.jsonl"),
        RunRecord(task=args.task, provider=config.provider, model=config.model,
                  root=str(root), steps=run.steps, artifact=run.artifact,
                  stopped=run.stopped, error=run.error, verdict=verdict, at=time.time()))
    return exit_code(run, verdict)


def main(argv: list[str] | None = None) -> int:
    load_env_file()
    return asyncio.run(_amain(argv))
