"""istari agent <command> - ask, chat, tools, show.

A bare question still works: `istari agent "which module ...?"` is
`istari agent ask "which module ...?"`. The explicit form exists because a
question that happens to begin with a command word would otherwise be read as
that command.

  ask    one question, one verdict, one record
  chat   the same, repeatedly, against one running server
  tools  what an agent is given for a root, and what the builder adds
  show   read back the records earlier runs left behind
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
from pathlib import Path

from istari.bench.models import results_dir
from istari.cli import (
    add_capture_args,
    add_checkpoint_args,
    add_model_args,
    add_serving_args,
    add_stream_args,
    exit_code,
    model_config,
    print_verdict,
    token_printer,
)
from istari.envfile import load as load_env_file
from istari.harness import RunResult, open_harness
from istari.results import (
    append_record,
    read_records,
    results_path,
    safe_name,
    trajectories_dir,
)
from istari.tools import edit_tools, repo_tools

from .provider import ProviderConfig
from .record import RunRecord
from .trace import print_step

COMMANDS = ("ask", "chat", "tools", "show")


def _with_default_command(argv: list[str]) -> list[str]:
    """A bare question is the ask command; anything else is taken as written."""
    if not argv:
        return ["ask"]
    if argv[0] in COMMANDS or argv[0] in {"-h", "--help"}:
        return argv
    return ["ask", *argv]


def _parse(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m istari.agent")
    sub = parser.add_subparsers(dest="cmd", required=True, metavar="command")

    p = sub.add_parser("ask", help="one question, one verdict (the default)")
    p.add_argument("task", help="a question about the repository")
    p.add_argument("--root", default=".", help="directory the agent may read")
    add_model_args(p)
    add_serving_args(p,
                     ctx_help="a ~3k prompt plus a ReAct scratchpad does not fit in 4096")
    add_capture_args(p)
    add_stream_args(p)
    add_checkpoint_args(p)
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("chat", help="ask repeatedly against one running server")
    p.add_argument("--root", default=".", help="directory the agent may read")
    add_model_args(p)
    add_serving_args(p,
                     ctx_help="a ~3k prompt plus a ReAct scratchpad does not fit in 4096")
    add_capture_args(p)
    add_stream_args(p)
    add_checkpoint_args(p)
    p.set_defaults(func=cmd_chat)

    p = sub.add_parser("tools", help="list the tools an agent is given for a root")
    p.add_argument("--root", default=".", help="directory the agent may read")
    p.set_defaults(func=cmd_tools)

    p = sub.add_parser("show", help="read back run records from bench-results")
    p.add_argument("--provider", default=None, help="which record file; default the newest")
    p.add_argument("--model", default=None, help="which record file; default the newest")
    p.add_argument("--last", type=int, default=1, help="how many records to print")
    p.add_argument("--json", action="store_true", help="print the records as JSON lines")
    p.set_defaults(func=cmd_show)
    return parser.parse_args(argv)


def _report(task: str, config: ProviderConfig, root: Path, result: RunResult, *,
            answer: bool = True) -> None:
    """The verdict line, the artifact, and the record every run leaves behind.

    answer is left out by a caller that was shown the artifact as the model
    wrote it: printing it whole a second time would only be noise.
    """
    print_verdict(result.run, result.verdict)
    if result.trajectory is not None:
        print(f"trajectory: {result.trajectory}")
    if answer and result.run.artifact is not None:
        print(f"\n{result.run.artifact.model_dump_json(indent=2)}")
    append_record(
        results_path(f"agent-{config.provider}-{config.model}.jsonl"),
        RunRecord(task=task, provider=config.provider, model=config.model, root=str(root),
                  steps=result.run.steps, artifact=result.run.artifact,
                  stopped=result.run.stopped, error=result.run.error,
                  verdict=result.verdict, at=time.time()))


def _harness_kwargs(args: argparse.Namespace, root: Path) -> dict:
    """What open_harness needs, shared by ask and chat."""
    return {"base_url": args.base_url, "root": root, "steps": args.steps,
            "slots": args.slots, "threads": args.threads,
            "ctx_per_slot": args.ctx_per_slot, "timeout_s": args.timeout,
            "max_retries": args.retries, "max_tokens": args.max_tokens,
            "temperature": args.temperature, "checkpoint": args.checkpoint,
            "trajectories": trajectories_dir(args.trajectory)}


async def cmd_ask(args: argparse.Namespace) -> int:
    root = Path(args.root).resolve()
    config = model_config(args)
    if config is None:
        return 2
    print(f"provider={config.provider} model={config.model} root={root}", flush=True)

    async with open_harness(config, **_harness_kwargs(args, root)) as harness:
        with token_printer(args) as on_token:
            result = await harness.ask(args.task, on_step=print_step, on_token=on_token)

    _report(args.task, config, root, result, answer=not args.stream)
    return exit_code(result.run, result.verdict)


async def cmd_chat(args: argparse.Namespace) -> int:
    """One server, many questions: the server start is the expensive part."""
    root = Path(args.root).resolve()
    config = model_config(args)
    if config is None:
        return 2
    print(f"provider={config.provider} model={config.model} root={root}", flush=True)
    print("one question per line; /quit or ctrl-d to leave", flush=True)

    codes: list[int] = []
    async with open_harness(config, **_harness_kwargs(args, root)) as harness:
        while True:
            try:
                line = await asyncio.to_thread(input, "\n> ")
            except (EOFError, KeyboardInterrupt):
                print()
                break
            task = line.strip()
            if not task:
                continue
            if task in {"/quit", "/exit"}:
                break
            with token_printer(args) as on_token:
                result = await harness.ask(task, on_step=print_step, on_token=on_token)
            _report(task, config, root, result, answer=not args.stream)
            codes.append(exit_code(result.run, result.verdict))
    return max(codes, default=0)  # a session ends on the worst answer it gave


async def cmd_tools(args: argparse.Namespace) -> int:
    """What the model is given, so the harness can be inspected without running it."""
    root = Path(args.root).resolve()
    for label, tools in (("agent: read-only", repo_tools(root)),
                         ("builder adds: write", edit_tools(root))):
        print(f"{label}")
        for tool in tools:
            print(f"  {tool.name:<12} {tool.description.splitlines()[0]}")
            for name, spec in (tool.args or {}).items():
                print(f"      {name}: {spec.get('type', 'any')} - {spec.get('description', '')}")
        print()
    return 0


def _record_file(provider: str | None, model: str | None) -> Path | None:
    """The record file to read: the one named, or the most recently written."""
    directory = results_dir()
    if not directory.is_dir():
        return None
    if provider and model:
        path = directory / safe_name(f"agent-{provider}-{model}.jsonl")
        return path if path.is_file() else None
    # A model id is sanitised and a wildcard is not: safe_name would replace the '*'.
    wanted = f"agent-{provider or '*'}-{safe_name(model) if model else '*'}.jsonl"
    candidates = [p for p in directory.glob(wanted) if p.is_file()]
    return max(candidates, key=lambda p: p.stat().st_mtime) if candidates else None


async def cmd_show(args: argparse.Namespace) -> int:
    path = _record_file(args.provider, args.model)
    if path is None:
        print(f"no agent records in {results_dir()}", file=sys.stderr)
        return 2
    try:
        records = read_records(path, RunRecord)
    except (OSError, ValueError) as exc:
        print(f"cannot read {path}: {exc}", file=sys.stderr)
        return 2
    print(f"{path.name}: {len(records)} record(s)")
    for record in records[-max(1, args.last):]:
        if args.json:
            print(record.model_dump_json())
            continue
        stamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(record.at))
        print(f"\n{stamp}  {record.provider}/{record.model}  stopped: {record.stopped}")
        print(f"  task: {record.task}")
        for finding in record.verdict.findings:
            print(f"  {'PASS' if finding.passed else 'FAIL'}  {finding.name:<20} {finding.detail}")
        if record.artifact is not None:
            print(f"  answer: {record.artifact.summary}")
    return 0


def main(argv: list[str] | None = None) -> int:
    load_env_file()
    raw = _with_default_command(list(sys.argv[1:] if argv is None else argv))
    args = _parse(raw)
    return int(asyncio.run(args.func(args)))
