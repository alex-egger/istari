"""The write tools: they change files inside the root, and refuse everything else."""

from __future__ import annotations

import json
from pathlib import Path

from istari.tools import edit_tools


def _tools(root: Path) -> dict:
    return {tool.name: tool for tool in edit_tools(root)}


async def test_write_file_creates_a_file_and_its_parents(tmp_path: Path) -> None:
    tools = _tools(tmp_path)

    out = json.loads(await tools["write_file"].ainvoke(
        {"path": "pkg/mod.py", "content": "VALUE = 1\n"}))

    assert out["ok"] is True
    assert out["created"] is True
    assert out["path"] == "pkg/mod.py"
    assert (tmp_path / "pkg" / "mod.py").read_text(encoding="utf-8") == "VALUE = 1\n"


async def test_write_file_replaces_a_whole_file(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("VALUE = 1\n", encoding="utf-8")

    out = json.loads(await _tools(tmp_path)["write_file"].ainvoke(
        {"path": "a.py", "content": "VALUE = 2\n"}))

    assert out["created"] is False
    assert (tmp_path / "a.py").read_text(encoding="utf-8") == "VALUE = 2\n"


async def test_edit_file_replaces_one_exact_occurrence(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("VALUE = 1\nOTHER = 1\n", encoding="utf-8")

    out = json.loads(await _tools(tmp_path)["edit_file"].ainvoke(
        {"path": "a.py", "old": "VALUE = 1", "new": "VALUE = 2"}))

    assert out["ok"] is True
    assert out["replacements"] == 1
    assert (tmp_path / "a.py").read_text(encoding="utf-8") == "VALUE = 2\nOTHER = 1\n"


async def test_edit_file_refuses_text_that_is_missing_or_ambiguous(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("VALUE = 1\nVALUE = 1\n", encoding="utf-8")
    tools = _tools(tmp_path)

    missing = json.loads(await tools["edit_file"].ainvoke(
        {"path": "a.py", "old": "NOPE", "new": "x"}))
    ambiguous = json.loads(await tools["edit_file"].ainvoke(
        {"path": "a.py", "old": "VALUE = 1", "new": "VALUE = 2"}))

    assert missing["ok"] is False and "not found" in missing["error"]
    assert ambiguous["ok"] is False and "appears 2 times" in ambiguous["error"]
    assert (tmp_path / "a.py").read_text(encoding="utf-8") == "VALUE = 1\nVALUE = 1\n"


async def test_the_tools_refuse_to_leave_the_root(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    tools = _tools(root)

    for name, args in (("write_file", {"path": "../outside.py", "content": "x"}),
                       ("write_file", {"path": "/etc/passwd", "content": "x"}),
                       ("edit_file", {"path": "../outside.py", "old": "a", "new": "b"})):
        out = json.loads(await tools[name].ainvoke(args))
        assert out["ok"] is False
        assert "escapes" in out["error"]
    assert not (tmp_path / "outside.py").exists()


async def test_the_tools_refuse_the_directories_nobody_should_write(tmp_path: Path) -> None:
    (tmp_path / ".git").mkdir()
    (tmp_path / ".worktrees").mkdir()
    tools = _tools(tmp_path)

    for path in (".git/config", ".worktrees/agent-1/a.py"):
        out = json.loads(await tools["write_file"].ainvoke({"path": path, "content": "x"}))
        assert out["ok"] is False
        assert "refusing to write inside" in out["error"]


async def test_write_file_refuses_to_clobber_a_file_that_is_not_text(tmp_path: Path) -> None:
    (tmp_path / "model.bin").write_bytes(b"\x00\x01\x02\xff")

    out = json.loads(await _tools(tmp_path)["write_file"].ainvoke(
        {"path": "model.bin", "content": "text"}))

    assert out["ok"] is False
    assert "not a text file" in out["error"]
    assert (tmp_path / "model.bin").read_bytes() == b"\x00\x01\x02\xff"


async def test_write_file_enforces_a_size_limit(tmp_path: Path) -> None:
    out = json.loads(await _tools(tmp_path)["write_file"].ainvoke(
        {"path": "big.txt", "content": "x" * 20_001}))

    assert out["ok"] is False
    assert "exceeds" in out["error"]
    assert not (tmp_path / "big.txt").exists()


async def test_errors_come_back_as_data(tmp_path: Path) -> None:
    (tmp_path / "dir").mkdir()
    tools = _tools(tmp_path)

    missing = json.loads(await tools["edit_file"].ainvoke(
        {"path": "nope.py", "old": "a", "new": "b"}))
    empty = json.loads(await tools["edit_file"].ainvoke(
        {"path": "nope.py", "old": "", "new": "b"}))
    a_dir = json.loads(await tools["write_file"].ainvoke({"path": "dir", "content": "x"}))

    assert missing["ok"] is False and "not a file" in missing["error"]
    assert empty["ok"] is False and "must not be empty" in empty["error"]
    assert a_dir["ok"] is False and "not a file" in a_dir["error"]


async def test_results_are_repo_relative_whatever_was_asked_for(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("VALUE = 1\n", encoding="utf-8")
    tools = _tools(tmp_path)

    written = json.loads(await tools["write_file"].ainvoke(
        {"path": str(tmp_path / "b.py"), "content": "x"}))
    edited = json.loads(await tools["edit_file"].ainvoke(
        {"path": str(tmp_path / "a.py"), "old": "VALUE = 1", "new": "VALUE = 2"}))

    assert written["path"] == "b.py"
    assert edited["path"] == "a.py"
