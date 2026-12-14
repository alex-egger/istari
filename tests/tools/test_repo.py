"""The repository tools: they read, they refuse, and they never raise."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from istari.tools import repo
from istari.tools.repo import repo_tools, result_budget_bytes


def _tools(root: Path, *, budget: int | None = None, deny: tuple[str, ...] = ()) -> dict:
    tools = (repo_tools(root, deny=deny) if budget is None
             else repo_tools(root, result_budget=budget, deny=deny))
    return {tool.name: tool for tool in tools}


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


# ---------- a read is a page of a file, not the file ----------


async def test_read_file_reports_truncation(tmp_path: Path) -> None:
    (tmp_path / "big.txt").write_text("x" * 100, encoding="utf-8")

    out = json.loads(await _tools(tmp_path)["read_file"].ainvoke(
        {"path": "big.txt", "max_bytes": 10}))

    assert out["truncated"] is True
    assert out["size_bytes"] == 100, "the size is the file's, so a reader knows how much is left"
    assert (out["offset"], out["next_offset"]) == (0, 10)
    assert len(out["content"]) == 10


async def test_a_read_continues_from_where_the_last_one_stopped(tmp_path: Path) -> None:
    (tmp_path / "big.txt").write_text("abcdefghij" * 10, encoding="utf-8")
    read = _tools(tmp_path)["read_file"]

    first = json.loads(await read.ainvoke({"path": "big.txt", "max_bytes": 40}))
    second = json.loads(await read.ainvoke(
        {"path": "big.txt", "max_bytes": 40, "offset": first["next_offset"]}))
    last = json.loads(await read.ainvoke(
        {"path": "big.txt", "max_bytes": 40, "offset": second["next_offset"]}))

    assert first["content"] + second["content"] + last["content"] == "abcdefghij" * 10
    assert last["truncated"] is False and last["next_offset"] == 100


async def test_a_chunk_never_splits_a_character(tmp_path: Path) -> None:
    text = "héllo wörld — ünïcode ✓ 😀\n" * 12
    (tmp_path / "u.txt").write_text(text, encoding="utf-8")
    read = _tools(tmp_path)["read_file"]

    chunks: list[str] = []
    offset = 0
    for _ in range(500):
        out = json.loads(await read.ainvoke({"path": "u.txt", "max_bytes": 7, "offset": offset}))
        chunks.append(out["content"])
        if not out["truncated"]:
            break
        offset = out["next_offset"]

    assert "".join(chunks) == text, "seven bytes at a time, and not one character was broken"


async def test_bytes_this_run_already_has_are_not_sent_again(tmp_path: Path) -> None:
    (tmp_path / "small.txt").write_text("x" * 100, encoding="utf-8")
    read = _tools(tmp_path)["read_file"]
    first = json.loads(await read.ainvoke({"path": "small.txt"}))

    again = json.loads(await read.ainvoke({"path": "small.txt"}))

    assert first["content"] == "x" * 100
    assert again["ok"] is True and again["already_read"] is True
    assert again["next_offset"] == 100, "there is nothing left to read"
    assert "content" not in again


async def test_a_read_from_an_offset_returns_what_was_not_read_before(tmp_path: Path) -> None:
    (tmp_path / "big.txt").write_text("x" * 100, encoding="utf-8")
    read = _tools(tmp_path)["read_file"]
    await read.ainvoke({"path": "big.txt", "max_bytes": 10})

    rest = json.loads(await read.ainvoke({"path": "big.txt", "max_bytes": 10, "offset": 10}))

    assert (rest["offset"], rest["next_offset"]) == (10, 20)
    assert rest["content"] == "x" * 10


# ---------- one result may take a sixth of a slot, and no more ----------


def test_a_result_may_take_a_sixth_of_a_slot() -> None:
    assert result_budget_bytes(8192) == int(8192 * (1 / 6) * 3.5) == 4778


async def test_no_result_is_larger_than_the_budget_it_was_given(tmp_path: Path) -> None:
    (tmp_path / "big.txt").write_text("x" * 5000, encoding="utf-8")
    for index in range(40):
        (tmp_path / f"f{index:02}.py").write_text("VALUE\n", encoding="utf-8")

    tools = _tools(tmp_path, budget=640)
    read = json.loads(await tools["read_file"].ainvoke({"path": "big.txt", "max_bytes": 5000}))
    listing = json.loads(await tools["list_dir"].ainvoke({"path": "."}))
    found = json.loads(await tools["search"].ainvoke({"pattern": "VALUE"}))

    assert len(read["content"]) == 640, "the slot's budget wins over what the model asked for"
    assert read["truncated"] is True
    assert (listing["total_entries"], listing["truncated"]) == (41, True)
    assert len(listing["entries"]) == 10
    assert len(found["matches"]) == 5 and found["truncated"] is True


# ---------- a symlink out of the repository is not this repository ----------


async def test_search_does_not_read_through_a_symlink_out_of_the_root(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.py").write_text("TOKEN = 1\n", encoding="utf-8")
    root = tmp_path / "repo"
    root.mkdir()
    (root / "keep.py").write_text("TOKEN = 1\n", encoding="utf-8")
    (root / "alias.py").symlink_to(outside / "secret.py")
    (root / "linked").symlink_to(outside)

    found = json.loads(await _tools(root)["search"].ainvoke({"pattern": "TOKEN"}))

    assert [match["path"] for match in found["matches"]] == ["keep.py"]


async def test_search_reports_a_file_under_its_real_path_once(tmp_path: Path) -> None:
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "mod.py").write_text("VALUE = 1\n", encoding="utf-8")
    (tmp_path / "alias.py").symlink_to(tmp_path / "pkg" / "mod.py")

    found = json.loads(await _tools(tmp_path)["search"].ainvoke({"pattern": "VALUE"}))

    assert [match["path"] for match in found["matches"]] == ["pkg/mod.py"], \
        "one file is one set of matches, however many names it has here"


# ---------- what a run is never shown ----------


async def test_a_secrets_file_is_refused_before_it_is_opened(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("KEY=sk-not-for-you\n", encoding="utf-8")
    tools = _tools(tmp_path)

    read = json.loads(await tools["read_file"].ainvoke({"path": ".env"}))

    assert read["ok"] is False and "secrets file" in read["error"]
    assert read["withheld"] == ".env", "the refusal names what it kept from the run"
    assert "sk-not-for-you" not in json.dumps(read)


async def test_a_symlink_to_a_secrets_file_is_judged_as_what_it_is(tmp_path: Path) -> None:
    (tmp_path / ".env.toml").write_text("KEY=sk-not-for-you\n", encoding="utf-8")
    (tmp_path / "notes.md").symlink_to(tmp_path / ".env.toml")

    read = json.loads(await _tools(tmp_path)["read_file"].ainvoke({"path": "notes.md"}))

    assert read["ok"] is False and "secrets file" in read["error"]
    assert read["withheld"] == ".env.toml", "the path is the one the repository knows"


async def test_a_secret_named_symlink_to_an_ordinary_file_is_refused(
        tmp_path: Path) -> None:
    (tmp_path / "config.toml").write_text("VALUE = ordinary\n", encoding="utf-8")
    (tmp_path / ".env").symlink_to(tmp_path / "config.toml")
    tools = _tools(tmp_path)

    read = json.loads(await tools["read_file"].ainvoke({"path": ".env"}))
    found = json.loads(await tools["search"].ainvoke({"pattern": "VALUE"}))

    assert read["ok"] is False and "secrets file" in read["error"]
    assert read["withheld"] == ".env"
    assert "ordinary" not in json.dumps(read)
    assert [match["path"] for match in found["matches"]] == ["config.toml"]
    assert all(match["path"] != ".env" for match in found["matches"])


@pytest.mark.parametrize("spelling", ["dot-slash", "absolute", "trailing-slash"])
async def test_every_spelling_of_a_deny_entry_withholds_the_same_path(
        tmp_path: Path, spelling: str) -> None:
    (tmp_path / "eval").mkdir()
    (tmp_path / "eval" / "key.json").write_text('{"q1": "42"}', encoding="utf-8")
    (tmp_path / "notes.md").write_text("42\n", encoding="utf-8")
    entries = {
        "dot-slash": "./eval/key.json",
        "absolute": str(tmp_path / "eval" / "key.json"),
        "trailing-slash": "eval/key.json/",
    }
    tools = _tools(tmp_path, deny=(entries[spelling],))

    read = json.loads(await tools["read_file"].ainvoke({"path": "eval/key.json"}))
    by_path = json.loads(await tools["search"].ainvoke(
        {"pattern": "42", "path": "eval/key.json"}))
    found = json.loads(await tools["search"].ainvoke({"pattern": "42"}))

    assert read["ok"] is False and "withheld from this run" in read["error"]
    assert read["withheld"] == "eval/key.json"
    assert by_path["ok"] is False and by_path["withheld"] == "eval/key.json"
    assert [match["path"] for match in found["matches"]] == ["notes.md"]


@pytest.mark.parametrize("entry", ["", "   ", "../outside"])
def test_a_deny_entry_that_is_empty_or_escapes_fails_closed(
        tmp_path: Path, entry: str) -> None:
    with pytest.raises(ValueError) as exc:
        repo_tools(tmp_path, deny=(entry,))

    assert repr(entry) in str(exc.value)


async def test_a_caller_can_withhold_a_path_of_its_own(tmp_path: Path) -> None:
    (tmp_path / "eval").mkdir()
    (tmp_path / "eval" / "answers.json").write_text('{"q1": "42"}', encoding="utf-8")
    (tmp_path / "notes.md").write_text("42\n", encoding="utf-8")
    tools = _tools(tmp_path, deny=("eval",))

    for name, args in (("read_file", {"path": "eval/answers.json"}),
                       ("list_dir", {"path": "eval"}),
                       ("search", {"pattern": "42", "path": "eval"})):
        out = json.loads(await tools[name].ainvoke(args))
        assert out["ok"] is False and "withheld from this run" in out["error"]

    found = json.loads(await tools["search"].ainvoke({"pattern": "42"}))
    assert [match["path"] for match in found["matches"]] == ["notes.md"], \
        "a withheld path is not searched either"
    assert json.loads(await tools["read_file"].ainvoke({"path": "notes.md"}))["ok"] is True


async def test_search_does_not_report_what_is_inside_a_secrets_file(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("TOKEN=abc123\n", encoding="utf-8")
    (tmp_path / "keep.py").write_text("TOKEN = 1\n", encoding="utf-8")

    found = json.loads(await _tools(tmp_path)["search"].ainvoke({"pattern": "TOKEN"}))

    assert [match["path"] for match in found["matches"]] == ["keep.py"]


async def test_a_read_names_the_file_the_repository_knows(tmp_path: Path) -> None:
    (tmp_path / "real.md").write_text("hello\n", encoding="utf-8")
    (tmp_path / "alias.md").symlink_to(tmp_path / "real.md")

    out = json.loads(await _tools(tmp_path)["read_file"].ainvoke({"path": "./alias.md"}))

    assert out["path"] == "real.md", "a result is evidence, and evidence names the real file"


# ---------- a search is bounded: it reads files, and the pattern is the model's ----------


async def test_search_skips_a_file_too_large_to_be_a_search(tmp_path: Path) -> None:
    (tmp_path / "huge.py").write_text("VALUE\n" * 200_000, encoding="utf-8")
    (tmp_path / "keep.py").write_text("VALUE = 1\n", encoding="utf-8")

    found = json.loads(await _tools(tmp_path)["search"].ainvoke({"pattern": "VALUE"}))

    assert [match["path"] for match in found["matches"]] == ["keep.py"]
    assert found["stopped_early"] is False


async def test_a_search_that_runs_out_of_time_says_so(tmp_path: Path,
                                                      monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "keep.py").write_text("VALUE = 1\n", encoding="utf-8")
    # A deadline already past: the walk stops before it opens its first file.
    monkeypatch.setattr(repo, "SEARCH_DEADLINE_S", -1.0)

    found = json.loads(await _tools(tmp_path)["search"].ainvoke({"pattern": "VALUE"}))

    assert found["stopped_early"] is True and found["truncated"] is True
    assert found["matches"] == []


async def test_a_walk_that_will_not_stop_is_cut_off(tmp_path: Path,
                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    """The deadline cannot interrupt one regular expression; the wait around it can."""
    (tmp_path / "keep.py").write_text("VALUE = 1\n", encoding="utf-8")
    monkeypatch.setattr(repo, "SEARCH_WAIT_S", 0.05)
    monkeypatch.setattr(repo, "_search", lambda *args: time.sleep(0.5))

    out = json.loads(await _tools(tmp_path)["search"].ainvoke({"pattern": "VALUE"}))

    assert out["ok"] is False and "took too long" in out["error"]
