"""Writing into bench-results: the path, the append semantics, the two encodings."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import BaseModel

from istari.results import (
    append_cell,
    append_record,
    read_records,
    results_path,
    safe_name,
    write_json,
)


class _Record(BaseModel):
    task: str
    at: float


def test_results_path_creates_the_directory(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("ISTARI_RESULTS_DIR", str(tmp_path / "nested" / "out"))

    path = results_path("x.jsonl")

    assert path == tmp_path / "nested" / "out" / "x.jsonl"
    assert path.parent.is_dir()


def test_a_gateway_model_id_stays_one_file(monkeypatch: pytest.MonkeyPatch,
                                              tmp_path: Path) -> None:
    """openai/gpt-4o-mini is a model, not a directory: its record has to be writable."""
    monkeypatch.setenv("ISTARI_RESULTS_DIR", str(tmp_path))

    path = results_path("agent-openai-openai/gpt-4o-mini.jsonl")
    append_record(path, _Record(task="first", at=1.0))

    assert path == tmp_path / "agent-openai-openai-gpt-4o-mini.jsonl"
    assert [record.task for record in read_records(path, _Record)] == ["first"]


def test_a_local_model_name_is_unchanged() -> None:
    for name in ("occ-4b", "qwen3.5-4b", "lfm2.5-8b-a1b"):
        assert safe_name(name) == name


def test_append_record_writes_one_line_per_record(monkeypatch: pytest.MonkeyPatch,
                                                  tmp_path: Path) -> None:
    monkeypatch.setenv("ISTARI_RESULTS_DIR", str(tmp_path))
    path = results_path("runs.jsonl")

    append_record(path, _Record(task="first", at=1.0))
    append_record(path, _Record(task="second", at=2.0))

    lines = path.read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["task"] for line in lines] == ["first", "second"]


def test_append_cell_keeps_the_line_shape_of_the_existing_files(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("ISTARI_RESULTS_DIR", str(tmp_path))
    path = results_path("cells.jsonl")

    append_cell(path, {"model": "occ-4b", "note": "naïve"})

    raw = path.read_bytes()
    assert raw.endswith(b"\n")
    # Compact separators, and non-ASCII left as UTF-8 rather than escaped: an
    # appended line has to stay comparable with the ones already on disk.
    assert b", " not in raw and b": " not in raw
    assert "naïve".encode() in raw
    assert json.loads(raw.decode()) == {"model": "occ-4b", "note": "naïve"}


def test_write_json_is_indented_for_a_human(monkeypatch: pytest.MonkeyPatch,
                                            tmp_path: Path) -> None:
    monkeypatch.setenv("ISTARI_RESULTS_DIR", str(tmp_path))
    path = results_path("doc.json")

    write_json(path, {"a": [1, 2]})

    text = path.read_text()
    assert text.startswith("{\n")
    assert json.loads(text) == {"a": [1, 2]}


# ---------- reading ----------

def test_read_records_returns_them_in_write_order(tmp_path: Path) -> None:
    path = tmp_path / "runs.jsonl"
    append_record(path, _Record(task="first", at=1.0))
    append_record(path, _Record(task="second", at=2.0))

    assert [record.task for record in read_records(path, _Record)] == ["first", "second"]


def test_a_missing_file_is_empty(tmp_path: Path) -> None:
    assert read_records(tmp_path / "nothing.jsonl", _Record) == []


def test_a_torn_final_line_is_skipped(tmp_path: Path) -> None:
    """A crash mid-write leaves a partial line; it must not lose the records before it."""
    path = tmp_path / "runs.jsonl"
    append_record(path, _Record(task="first", at=1.0))
    with path.open("a", encoding="utf-8") as fh:
        fh.write('{"task": "sec')

    assert [record.task for record in read_records(path, _Record)] == ["first"]


def test_a_complete_final_line_without_a_newline_is_still_read(tmp_path: Path) -> None:
    path = tmp_path / "runs.jsonl"
    path.write_text('{"task": "first", "at": 1.0}', encoding="utf-8")

    assert [record.task for record in read_records(path, _Record)] == ["first"]


def test_a_corrupt_line_is_an_error_that_names_the_file_and_line(tmp_path: Path) -> None:
    path = tmp_path / "runs.jsonl"
    append_record(path, _Record(task="first", at=1.0))
    with path.open("a", encoding="utf-8") as fh:
        fh.write("this is not json\n")

    with pytest.raises(ValueError, match=r"runs\.jsonl:2 is not a record"):
        read_records(path, _Record)


def test_the_label_names_what_the_file_holds(tmp_path: Path) -> None:
    path = tmp_path / "journal.jsonl"
    path.write_text("this is not json\n", encoding="utf-8")

    with pytest.raises(ValueError, match="is not a journal entry"):
        read_records(path, _Record, label="journal entry")
