"""The write tools: they change files inside the root, and refuse everything else."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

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
        assert "refusing to write" in out["error"]
        assert "not part of the repository" in out["error"]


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


async def test_writing_a_secrets_file_is_refused(tmp_path: Path) -> None:
    tools = _tools(tmp_path)

    written = json.loads(await tools["write_file"].ainvoke(
        {"path": ".env.toml", "content": "KEY=dummy"}))
    assert written["ok"] is False and "secrets file" in written["error"]
    assert written["withheld"] == ".env.toml"
    assert not (tmp_path / ".env.toml").exists()

    (tmp_path / "server.pem").write_text("PLACEHOLDER\n", encoding="utf-8")
    edited = json.loads(await tools["edit_file"].ainvoke(
        {"path": "server.pem", "old": "PLACEHOLDER", "new": "dummy"}))
    assert edited["ok"] is False and "secrets file" in edited["error"]
    assert edited["withheld"] == "server.pem"
    assert (tmp_path / "server.pem").read_text(encoding="utf-8") == "PLACEHOLDER\n"


async def test_a_write_through_an_alias_to_a_secrets_file_is_refused(tmp_path: Path) -> None:
    target = tmp_path / ".env.toml"
    target.write_text("KEY=old\n", encoding="utf-8")
    (tmp_path / "notes.md").symlink_to(target)
    tools = _tools(tmp_path)

    written = json.loads(await tools["write_file"].ainvoke(
        {"path": "notes.md", "content": "KEY=dummy\n"}))
    edited = json.loads(await tools["edit_file"].ainvoke(
        {"path": "notes.md", "old": "old", "new": "dummy"}))

    assert written["ok"] is False and "secrets file" in written["error"]
    assert written["withheld"] == ".env.toml"
    assert edited["ok"] is False and "secrets file" in edited["error"]
    assert edited["withheld"] == ".env.toml"
    assert target.read_text(encoding="utf-8") == "KEY=old\n"


async def test_a_write_through_a_secret_named_symlink_is_refused(tmp_path: Path) -> None:
    (tmp_path / "config.toml").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / ".env").symlink_to(tmp_path / "config.toml")

    out = json.loads(await _tools(tmp_path)["write_file"].ainvoke(
        {"path": ".env", "content": "dummy"}))

    assert out["ok"] is False and "secrets file" in out["error"]
    assert out["withheld"] == ".env"
    assert (tmp_path / "config.toml").read_text(encoding="utf-8") == "x = 1\n"


@pytest.mark.parametrize("spelling", ["dot-slash", "absolute", "trailing-slash"])
async def test_a_deny_entry_withholds_the_same_path_however_it_is_spelled(
        tmp_path: Path, spelling: str) -> None:
    (tmp_path / "eval").mkdir()
    (tmp_path / "eval" / "key.json").write_text("answer\n", encoding="utf-8")
    entries = {
        "dot-slash": "./eval/key.json",
        "absolute": str(tmp_path / "eval" / "key.json"),
        "trailing-slash": "eval/key.json/",
    }
    tools = {tool.name: tool for tool in edit_tools(tmp_path, deny=(entries[spelling],))}

    out = json.loads(await tools["write_file"].ainvoke(
        {"path": "eval/key.json", "content": "dummy"}))

    assert out["ok"] is False and "withheld from this run" in out["error"]
    assert out["withheld"] == "eval/key.json"
    assert (tmp_path / "eval" / "key.json").read_text(encoding="utf-8") == "answer\n"


@pytest.mark.parametrize("entry", ["", "   ", "../outside"])
def test_a_deny_entry_that_is_empty_or_escapes_fails_closed(
        tmp_path: Path, entry: str) -> None:
    with pytest.raises(ValueError) as exc:
        edit_tools(tmp_path, deny=(entry,))

    assert repr(entry) in str(exc.value)


async def test_results_are_repo_relative_whatever_was_asked_for(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("VALUE = 1\n", encoding="utf-8")
    tools = _tools(tmp_path)

    written = json.loads(await tools["write_file"].ainvoke(
        {"path": str(tmp_path / "b.py"), "content": "x"}))
    edited = json.loads(await tools["edit_file"].ainvoke(
        {"path": str(tmp_path / "a.py"), "old": "VALUE = 1", "new": "VALUE = 2"}))

    assert written["path"] == "b.py"
    assert edited["path"] == "a.py"
