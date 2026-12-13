"""istari tune tasks - the question set, and whether its keys still hold.

The set is shipped with the package, so it is checked against the checkout it is
run in rather than against a copy: a key that names a file this repository no
longer has is wrong now, and the linter says so before anything is measured with
it.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .tasks import DEFAULT_TASKS, lint_tasks, load_tasks


def _parse(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="istari tune")
    sub = parser.add_subparsers(dest="cmd", required=True, metavar="command")

    p = sub.add_parser("tasks", help="list the question set, and check its answer keys")
    p.add_argument("--tasks", default=None,
                   help="question set to read; default the istari set shipped with the package")
    p.add_argument("--root", default=".", help="repository the keys are checked against")
    p.add_argument("--check", action="store_true",
                   help="lint every key against --root; exit 1 when a key is wrong")
    p.add_argument("--json", action="store_true", help="print JSON instead of a table")
    p.set_defaults(func=cmd_tasks)
    return parser.parse_args(argv)


def cmd_tasks(args: argparse.Namespace) -> int:
    path = Path(args.tasks) if args.tasks else DEFAULT_TASKS
    try:
        tasks = load_tasks(path)
    except (OSError, ValueError) as exc:
        print(f"cannot read {path}: {exc}", file=sys.stderr)
        return 2

    if args.check:
        verdict = lint_tasks(tasks, Path(args.root).resolve())
        if args.json:
            print(verdict.model_dump_json())
        else:
            for finding in verdict.findings:
                if not finding.passed:
                    print(f"  FAIL  {finding.name:<44} {finding.detail}")
            print(f"keys: {len(tasks)} tasks, {len(verdict.failed_names)} problem(s)")
        return 0 if verdict.passed else 1

    if args.json:
        for task in tasks:
            print(task.model_dump_json())
        return 0

    print(f"{path}: {len(tasks)} task(s)")
    for task in tasks:
        tags = "  [" + ", ".join(task.tags) + "]" if task.tags else ""
        print(f"  {task.id:<22} {task.question}{tags}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parse(argv)
    return int(args.func(args))
