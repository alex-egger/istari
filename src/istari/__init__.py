"""istari: a local-first agent swarm, measured on the machine it runs on.

The console entry point dispatches to the front ends that exist today: the
inference benchmark, the investigator, the builder, the swarm, the terminal UI
and the tuning question set. Each one owns its own parser and loads the optional
.env.toml itself, so this module only has to choose between them.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence

USAGE = """usage: istari <command> [options]

commands:
  bench    measure this machine: fetch weights, verify tool calling, sweep throughput
  agent    ask a ReAct agent a question about a local repository
  build    let an agent change a repository in its own worktree, and merge on a verdict
  swarm    run several agent tasks at once on one shared llama.cpp server
  tui      drive one agent or a whole swarm from a terminal UI
  tune     the question set a fine-tune is measured against, and the evaluation that scores a model on it

Run 'istari <command> --help' for the options of one command."""


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in {"-h", "--help"}:
        print(USAGE)
        return 0

    command, rest = args[0], args[1:]
    if command == "bench":
        from istari.bench.cli import main as bench_main

        return bench_main(rest)
    if command == "agent":
        from istari.agent.cli import main as agent_main

        return agent_main(rest)
    if command == "build":
        from istari.builder.cli import main as build_main

        return build_main(rest)
    if command == "swarm":
        from istari.swarm.cli import main as swarm_main

        return swarm_main(rest)
    if command == "tui":
        from istari.tui.cli import main as tui_main

        return tui_main(rest)
    if command == "tune":
        from istari.tune.cli import main as tune_main

        return tune_main(rest)

    print(f"unknown command {command!r}\n\n{USAGE}", file=sys.stderr)
    return 2
