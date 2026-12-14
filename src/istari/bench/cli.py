"""CLI: python -m istari.bench {fetch,verify,bench,raw,fit,scale,report}

The parser and the dispatch, and nothing else. Each subcommand is one module in
`commands`, so a command's defaults and the reasoning behind them sit next to
each other instead of in a file that also has to hold six other commands.
"""

from __future__ import annotations

import argparse

from istari.envfile import load as load_env_file

from .commands.bench import cmd_bench
from .commands.fetch import cmd_fetch
from .commands.fit import cmd_fit
from .commands.raw import cmd_raw
from .commands.report import cmd_report
from .commands.scale import cmd_scale
from .commands.verify import cmd_verify
from .models import MODELS, SETS
from .server import default_threads


def _add_model(parser: argparse.ArgumentParser) -> None:
    """The four commands that measure one model the registry knows."""
    parser.add_argument("--model", required=True, choices=sorted(MODELS))


def _add_kv_flags(parser: argparse.ArgumentParser, *, kv_help: str | None = None) -> None:
    """The llama.cpp cache flags every serving command shares."""
    parser.add_argument("--kv-quant", default="f16", help=kv_help)
    parser.add_argument("--flash-attn", default=None, choices=["on", "off", "auto"])


def main(argv: list[str] | None = None) -> int:
    load_env_file()
    parser = argparse.ArgumentParser(prog="python -m istari.bench")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("fetch", help="download weights from the Hub")
    p.add_argument("--set", default="broad", choices=sorted(SETS))
    p.add_argument("--model", action="append", default=[], help="repeatable; overrides --set")
    p.set_defaults(func=cmd_fetch)

    p = sub.add_parser("verify", help="run the tool-calling gate against a downloaded model")
    _add_model(p)
    p.add_argument("--ctx", type=int, default=8192)
    p.add_argument("--threads", type=int, default=default_threads(),
                   help="threads the server gets; default the physical cores")
    _add_kv_flags(p)
    p.add_argument("--slots", type=int, default=1,
                   help="llama-server slots; verdicts may be config-sensitive")
    p.add_argument("--repeats", type=int, default=3,
                   help="attempts per live check; one sample is a coin flip")
    p.add_argument("--threshold", type=float, default=0.8,
                   help="per-check success rate required to pass")
    p.set_defaults(func=cmd_verify)

    p = sub.add_parser("bench", help="serving throughput/latency sweep")
    _add_model(p)
    p.add_argument("--slots", default="1,2,4")
    p.add_argument("--concurrency", default="1,2,4,8")
    p.add_argument("--threads", type=int, default=default_threads(),
                   help="threads the server gets; default the physical cores")
    _add_kv_flags(p)
    p.add_argument("--ctx-per-slot", type=int, default=4096)
    p.add_argument("--requests", type=int, default=20)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--no-shared-prefix", action="store_true")
    p.set_defaults(func=cmd_bench)

    p = sub.add_parser("raw", help="stage A: llama-bench compute ceiling")
    _add_model(p)
    p.add_argument("--prompt", type=int, default=2048)
    p.add_argument("--gen", type=int, default=512)
    p.add_argument("--threads", default=str(default_threads()),
                   help="comma-separated thread counts to sweep; default the physical cores")
    p.add_argument("--reps", type=int, default=3)
    _add_kv_flags(p, kv_help="f16 | q8_0 | q4_0")
    p.set_defaults(func=cmd_raw)

    p = sub.add_parser("fit", help="probe this machine and plan a serving config")
    p.add_argument("--model", action="append", default=[], help="repeatable; default all")
    p.add_argument("--ctx", type=int, default=4096, help="context per slot")
    p.add_argument("--json", action="store_true", help="also write bench-results/fit.json")
    p.set_defaults(func=cmd_fit)

    p = sub.add_parser("scale", help="one wide server vs several narrow ones")
    _add_model(p)
    p.add_argument("--topology", default="1x4,2x2,4x1",
                   help="comma-separated NxS specs; '2x2@12' pins threads per instance")
    p.add_argument("--concurrency", type=int, default=4,
                   help="TOTAL in-flight requests, split evenly across instances")
    p.add_argument("--ctx-per-slot", type=int, default=4096)
    _add_kv_flags(p)
    p.add_argument("--requests", type=int, default=4)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--warmup", type=int, default=None,
                   help="defaults to slots per instance, so every slot is warm")
    p.add_argument("--no-shared-prefix", action="store_true")
    p.set_defaults(func=cmd_scale)

    p = sub.add_parser("report", help="rank models for this machine from bench-results")
    p.set_defaults(func=cmd_report)

    args = parser.parse_args(argv)
    return int(args.func(args))
