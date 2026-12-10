"""python -m istari.agent "<question>" --root ."""

from __future__ import annotations

import argparse
import asyncio
import time
from pathlib import Path
from typing import Final

from pydantic import BaseModel, ConfigDict

from istari.bench import bench as bench_mod
from istari.bench import fetch as fetch_mod
from istari.bench.models import REPO_ROOT

from .provider import PROVIDERS, ProviderConfig, build_model, resolve_config
from .react import DEFAULT_MAX_STEPS, run_agent
from .schema import (
    AgentRun,
    AnswerStep,
    Artifact,
    StepRecord,
    StopReason,
    ToolCallStep,
    ToolResultStep,
)
from .validate import Verdict, validate_artifact

RESULTS: Final[Path] = REPO_ROOT / "bench-results"


class AgentRecord(BaseModel):
    """One line of bench-results/agent-<provider>-<model>.jsonl."""

    model_config = ConfigDict(extra="forbid")

    task: str
    provider: str
    model: str
    root: str
    steps: list[StepRecord]
    artifact: Artifact | None
    stopped: StopReason
    error: str | None
    verdict: Verdict
    at: float


def _print_step(step: StepRecord) -> None:
    match step:
        case ToolCallStep(tools=calls):
            print("  tool_call: " + ", ".join(f"{c.name}({c.args})" for c in calls), flush=True)
        case ToolResultStep(name=name, content=content):
            print(f"    -> {name}: {content[:120]}", flush=True)
        case AnswerStep(content=content):
            print(f"  answer: {content[:200]}", flush=True)


def _parse(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m istari.agent")
    parser.add_argument("task", help="a question about the repository")
    parser.add_argument("--root", default=".", help="directory the agent may read")
    parser.add_argument("--provider", choices=PROVIDERS, default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--base-url", default=None,
                        help="reuse a running OpenAI-compatible server instead of starting one")
    parser.add_argument("--steps", type=int, default=DEFAULT_MAX_STEPS, help="tool-call budget")
    parser.add_argument("--slots", type=int, default=4)
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--ctx-per-slot", type=int, default=8192,
                        help="a ~3k prompt plus a ReAct scratchpad does not fit in 4096")
    return parser.parse_args(argv)


async def _amain(argv: list[str] | None = None) -> int:
    args = _parse(argv)
    root = Path(args.root).resolve()
    config: ProviderConfig = resolve_config(args.provider, args.model, args.base_url)
    print(f"provider={config.provider} model={config.model} root={root}", flush=True)

    server = None
    if config.provider == "local" and not args.base_url:
        path = fetch_mod.resolve(config.model)
        server = bench_mod.server_for(path, slots=args.slots, threads=args.threads,
                                      ctx_per_slot=args.ctx_per_slot)
        await asyncio.to_thread(server.start)
        config = resolve_config("local", config.model, server.cfg.base_url + "/v1")

    try:
        model = build_model(config)
        run: AgentRun = await run_agent(model, args.task, root, max_steps=args.steps,
                                        on_step=_print_step)
    finally:
        if server is not None:
            await asyncio.to_thread(server.stop)

    verdict = validate_artifact(run.artifact, root)
    print(f"\nstopped: {run.stopped}")
    if run.error:
        print(f"  {run.error}")
    for finding in verdict.findings:
        print(f"  {'PASS' if finding.passed else 'FAIL'}  {finding.name:<20} {finding.detail}")
    print(f"verdict: {'PASS' if verdict.passed else 'FAIL'}")
    if run.artifact is not None:
        print(f"\n{run.artifact.model_dump_json(indent=2)}")

    RESULTS.mkdir(parents=True, exist_ok=True)
    record = AgentRecord(task=args.task, provider=config.provider, model=config.model,
                         root=str(root), steps=run.steps, artifact=run.artifact,
                         stopped=run.stopped, error=run.error, verdict=verdict, at=time.time())
    with (RESULTS / f"agent-{config.provider}-{config.model}.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(record.model_dump_json() + "\n")
    if run.stopped in {"error", "context_exhausted"}:
        return 2
    return 0 if verdict.passed else 1


def main(argv: list[str] | None = None) -> int:
    return asyncio.run(_amain(argv))


if __name__ == "__main__":
    raise SystemExit(main())
