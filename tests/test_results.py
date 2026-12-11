"""Writing into bench-results: the path, the append semantics, the two encodings."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import BaseModel

from istari.results import append_cell, append_record, results_path, write_json


class _Record(BaseModel):
    task: str
    at: float


def test_results_path_creates_the_directory(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("ISTARI_RESULTS_DIR", str(tmp_path / "nested" / "out"))

    path = results_path("x.jsonl")

    assert path == tmp_path / "nested" / "out" / "x.jsonl"
    assert path.parent.is_dir()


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
