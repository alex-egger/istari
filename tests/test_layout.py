"""The layout of the suite: a test's path says what it covers.

The tests mirror the packages, so the test for a module sits where the module
does. Two things keep that true: every test module has a module of its own, and
every test module imports from the package it sits in - which is what catches a
test_cli.py or a test_server.py filed under the wrong package.
"""

from __future__ import annotations

import ast
from pathlib import Path

TESTS = Path(__file__).resolve().parent
SRC = TESTS.parent / "src" / "istari"

# A test with no module of its own: the hosted path end to end, and the
# repository's own .gitignore.
WITHOUT_A_MODULE = {"agent/test_hosted.py", "test_gitignore.py"}


def test_the_suite_mirrors_the_packages():
    problems: list[str] = []
    for path in sorted(TESTS.rglob("test_*.py")):
        if path == Path(__file__).resolve():
            continue  # this file tests the suite, not a module
        relative = path.relative_to(TESTS)
        name = relative.with_suffix("")
        package = ".".join(("istari", *name.parts[:-1]))
        if relative.as_posix() not in WITHOUT_A_MODULE:
            module = SRC.joinpath(*name.parts[:-1], f"{name.name.removeprefix('test_')}.py")
            if not module.is_file():
                problems.append(f"{name}.py has no module {module.relative_to(TESTS.parent)}")
        tree = ast.parse(path.read_text(encoding="utf-8"))
        imported = {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
        imported |= {alias.name for node in ast.walk(tree)
                     if isinstance(node, ast.Import) for alias in node.names}
        if not any(m == package or m.startswith(f"{package}.") for m in imported if m):
            problems.append(f"{name}.py imports nothing from {package}")
    assert not problems, "\n".join(problems)
