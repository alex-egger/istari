"""The repository tools: they read, they refuse, and they never raise."""

from __future__ import annotations

import json
from pathlib import Path

from istari.tools.repo import repo_tools


def _tools(root: Path) -> dict:
    return {tool.name: tool for tool in repo_tools(root)}


async def test_tools_read_inside_the_root(tmp_path: Path) -> None:
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "mod.py").write_text("VALUE = 1\n", encoding="utf-8")
    tools = _tools(tmp_path)

    listing = json.loads(await tools["list_dir"].ainvoke({"path": "."}))
    assert listing["ok"] is True
    assert [entry["name"] for entry in listing["entries"]] == ["pkg"]

    read = json.loads(await tools["read_file"].ainvoke({"path": "pkg/mod.py"}))
    assert read["ok"] is True
    assert read["content"] == "VALUE = 1\n"
    assert read["truncated"] is False

    found = json.loads(await tools["search"].ainvoke({"pattern": "VALUE"}))
    assert [match["path"] for match in found["matches"]] == ["pkg/mod.py"]


async def test_tools_refuse_to_leave_the_root(tmp_path: Path) -> None:
    tools = _tools(tmp_path)

    for name, args in (("read_file", {"path": "../../etc/passwd"}),
                       ("list_dir", {"path": "/etc"}),
                       ("search", {"pattern": "root", "path": "../.."})):
        out = json.loads(await tools[name].ainvoke(args))
        assert out["ok"] is False
        assert "escapes" in out["error"]


async def test_tools_return_errors_as_data(tmp_path: Path) -> None:
    tools = _tools(tmp_path)

    missing = json.loads(await tools["read_file"].ainvoke({"path": "nope.py"}))
    assert missing["ok"] is False and "not a file" in missing["error"]

    bad = json.loads(await tools["search"].ainvoke({"pattern": "("}))
    assert bad["ok"] is False and "invalid regular expression" in bad["error"]

    not_a_dir = json.loads(await tools["list_dir"].ainvoke({"path": "nope"}))
    assert not_a_dir["ok"] is False


async def test_search_skips_ignored_directories(tmp_path: Path) -> None:
    (tmp_path / "weights").mkdir()
    (tmp_path / "weights" / "model.gguf").write_text("VALUE", encoding="utf-8")
    (tmp_path / "keep.py").write_text("VALUE", encoding="utf-8")

    found = json.loads(await _tools(tmp_path)["search"].ainvoke({"pattern": "VALUE"}))

    assert [match["path"] for match in found["matches"]] == ["keep.py"]


async def test_read_file_reports_truncation(tmp_path: Path) -> None:
    (tmp_path / "big.txt").write_text("x" * 100, encoding="utf-8")

    out = json.loads(await _tools(tmp_path)["read_file"].ainvoke(
        {"path": "big.txt", "max_bytes": 10}))

    assert out["truncated"] is True
    assert out["size_bytes"] == 10
