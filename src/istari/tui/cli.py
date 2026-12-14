"""istari tui: the Textual front end over the same harness the CLIs drive."""

from __future__ import annotations

import argparse
from pathlib import Path

from istari.cli import add_capture_args, add_model_args, add_serving_args, model_config
from istari.envfile import load as load_env_file
from istari.harness import open_harness
from istari.results import trajectories_dir

from .app import IstariApp


def _parse(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="istari tui")
    parser.add_argument("--root", default=".", help="directory the agents may read")
    add_model_args(parser, steps_help="tool-call budget per task")
    add_serving_args(parser,
                     slots_help="agents in flight at once; the server is started with the same count")
    add_capture_args(parser)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    load_env_file()
    args = _parse(argv)
    config = model_config(args)
    if config is None:
        return 2
    root = Path(args.root).resolve()

    def opener():
        return open_harness(config, base_url=args.base_url, root=root, steps=args.steps,
                            slots=args.slots, threads=args.threads,
                            ctx_per_slot=args.ctx_per_slot, timeout_s=args.timeout,
                            max_retries=args.retries, max_tokens=args.max_tokens,
                            temperature=args.temperature,
                            trajectories=trajectories_dir(args.trajectory))

    IstariApp(opener).run()
    return 0
