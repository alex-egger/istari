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
from typing import Protocol

from istari.agent.provider import DEFAULT_MAX_RETRIES, DEFAULT_TIMEOUT_S, PROVIDERS
from istari.agent.react import DEFAULT_MAX_STEPS
from istari.agent.schema import StopReason
from istari.agent.validate import Verdict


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


def add_serving_args(parser: argparse.ArgumentParser, *, slots_help: str | None = None,
                     ctx_help: str | None = None) -> None:
    """How to start the local server, when one is started at all."""
    parser.add_argument("--slots", type=int, default=4, help=slots_help)
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--ctx-per-slot", type=int, default=8192, help=ctx_help)


def add_capture_args(parser: argparse.ArgumentParser) -> None:
    """Whether to keep what a run did, for a reader that was not there."""
    parser.add_argument("--trajectory", action="store_true",
                        help="write each run's full trajectory under bench-results/trajectories "
                             "(or $ISTARI_TRAJECTORY_DIR); keeps untruncated tool results")


def print_verdict(run: Run, verdict: Verdict) -> None:
    """Why the run stopped, and what the validator decided."""
    print(f"\nstopped: {run.stopped}")
    if run.error:
        print(f"  {run.error}")
    for finding in verdict.findings:
        print(f"  {'PASS' if finding.passed else 'FAIL'}  {finding.name:<20} {finding.detail}")
    print(f"verdict: {'PASS' if verdict.passed else 'FAIL'}")


def exit_code(run: Run, verdict: Verdict) -> int:
    """0 passed, 1 failed, 2 the run itself broke.

    A transport failure or an exhausted context is not a verdict on the model,
    and a pipeline that retries on 2 instead of deleting weights has to be able
    to tell the two apart.
    """
    if run.stopped in {"error", "context_exhausted"}:
        return 2
    return 0 if verdict.passed else 1
