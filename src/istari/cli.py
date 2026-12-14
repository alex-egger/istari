"""What the three agent front ends share.

The investigator, the builder and the swarm take the same flags, print the same
verdict and return the same exit codes; only the work in between differs. This
module holds the part that is identical, so how a run is announced or judged
changes once rather than three times.

The flags are added through helpers rather than copied: a flag that exists on
one front end and not another is how a CLI drifts.
"""

from __future__ import annotations

import argparse
import sys
from contextlib import AbstractContextManager, nullcontext
from typing import Protocol

from istari.agent.provider import (
    DEFAULT_MAX_RETRIES,
    DEFAULT_TIMEOUT_S,
    PROVIDERS,
    ProviderConfig,
    resolve_config,
)
from istari.agent.react import DEFAULT_MAX_STEPS
from istari.agent.schema import StopReason
from istari.agent.trace import StreamPrinter
from istari.agent.validate import Verdict
from istari.bench.server import default_threads
from istari.tokens import DEFAULT_MAX_TOKENS


class Run(Protocol):
    """The part of a finished run every front end reports on."""

    stopped: StopReason
    error: str | None


def add_model_args(parser: argparse.ArgumentParser, *,
                   steps_help: str = "tool-call budget") -> None:
    """Which endpoint to talk to, how much budget one run gets, and how patient to be."""
    parser.add_argument("--provider", choices=PROVIDERS, default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--base-url", default=None,
                        help="reuse a running OpenAI-compatible server instead of starting one")
    parser.add_argument("--steps", type=int, default=DEFAULT_MAX_STEPS, help=steps_help)
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S,
                        help="seconds one model call may take before it is retried")
    parser.add_argument("--retries", type=int, default=DEFAULT_MAX_RETRIES,
                        help="retries inside one model call; worst case is (retries + 1) x timeout")
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS,
                        help="what one model call may produce; a file written whole needs more "
                             "than the default, and a run holds this much of its slot back "
                             "for its report")
    parser.add_argument("--temperature", type=float, default=0.0,
                        help="sampling temperature; 0 is what an evaluation wants")


def model_config(args: argparse.Namespace) -> ProviderConfig | None:
    """The endpoint these flags name, or None after saying why there is none.

    A missing key or an unknown provider is a configuration error rather than a
    crash: it is printed, and every front end returns 2 for it.
    """
    try:
        return resolve_config(args.provider, args.model, args.base_url)
    except ValueError as exc:
        print(f"cannot reach a model: {exc}", file=sys.stderr)
        return None


def add_serving_args(parser: argparse.ArgumentParser, *, slots_help: str | None = None,
                     ctx_help: str | None = None) -> None:
    """How to start the local server, when one is started at all."""
    parser.add_argument("--slots", type=int, default=4, help=slots_help)
    parser.add_argument("--threads", type=int, default=default_threads(),
                        help="threads the local server gets; default the physical cores")
    parser.add_argument("--ctx-per-slot", type=int, default=8192, help=ctx_help)


def add_capture_args(parser: argparse.ArgumentParser) -> None:
    """Whether to keep what a run did, for a reader that was not there."""
    parser.add_argument("--trajectory", action="store_true",
                        help="write each run's full trajectory under bench-results/trajectories "
                             "(or $ISTARI_TRAJECTORY_DIR); keeps untruncated tool results")


def add_checkpoint_args(parser: argparse.ArgumentParser) -> None:
    """Whether a run may move to a new context when its slot is nearly full."""
    parser.add_argument("--checkpoint", action="store_true",
                        help="when the slot is nearly full, summarise what the run has found "
                             "and continue in a fresh context (up to three) instead of "
                             "refusing further reads; each boundary costs one model call")


def add_stream_args(parser: argparse.ArgumentParser) -> None:
    """Whether to watch a run as it happens."""
    parser.add_argument("--stream", action="store_true",
                        help="show each model call while it happens: a clock while the model "
                             "thinks, then what it produces as it arrives")


def token_printer(args: argparse.Namespace, *,
                  label: str = "") -> AbstractContextManager[StreamPrinter | None]:
    """The token sink these flags ask for: a printer with --stream, nothing without it."""
    return StreamPrinter(label=label) if args.stream else nullcontext(None)


def verdict_lines(run: Run, verdict: Verdict) -> list[str]:
    """Why the run stopped and what the validator decided, as the lines a terminal shows.

    The first line is blank: a verdict is set apart from the steps above it. A
    caller that labels its lines drops that one.
    """
    lines = ["", f"stopped: {run.stopped}"]
    if run.error:
        lines.append(f"  {run.error}")
    lines += [f"  {'PASS' if finding.passed else 'FAIL'}  {finding.name:<20} {finding.detail}"
              for finding in verdict.findings]
    lines.append(f"verdict: {'PASS' if verdict.passed else 'FAIL'}")
    return lines


def print_verdict(run: Run, verdict: Verdict) -> None:
    """Why the run stopped, and what the validator decided."""
    for line in verdict_lines(run, verdict):
        print(line)


def exit_code(run: Run, verdict: Verdict) -> int:
    """0 passed, 1 failed, 2 the run itself broke.

    A transport failure or an exhausted context is not a verdict on the model,
    and a pipeline that retries on 2 instead of deleting weights has to be able
    to tell the two apart.
    """
    if run.stopped in {"error", "context_exhausted"}:
        return 2
    return 0 if verdict.passed else 1
