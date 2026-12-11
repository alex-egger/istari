"""Writing into bench-results: the one place that knows the directory.

Every front end - the benchmark and the three agent CLIs - leaves its evidence
in the same directory, so the path, the encodings and the append semantics live
here rather than in four copies.

Two encodings, deliberately. A measurement cell is a plain dict assembled by the
measurement code and is encoded by the standard library; a run record is a
pydantic model and is serialised by pydantic. Both produce one JSON object per
line, in the shape the files already in bench-results use.

The standard library is the only JSON this project depends on: orjson has
unpatched critical vulnerabilities and its patched fork is temporary.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from istari.bench.models import results_dir


def results_path(name: str) -> Path:
    """A file inside the results directory, creating the directory if needed."""
    directory = results_dir()
    directory.mkdir(parents=True, exist_ok=True)
    return directory / name


def append_record(path: Path, record: BaseModel) -> None:
    """Append one pydantic record as a JSON line."""
    with path.open("a", encoding="utf-8") as fh:
        fh.write(record.model_dump_json() + "\n")


def append_cell(path: Path, cell: Mapping[str, Any]) -> None:
    """Append one measurement cell as a JSON line.

    The separators and ensure_ascii keep appended lines comparable with the ones
    already in bench-results, and the write is binary so the bytes on disk are
    exactly the bytes that were encoded.
    """
    line = json.dumps(cell, ensure_ascii=False, separators=(",", ":")).encode() + b"\n"
    with path.open("ab") as fh:
        fh.write(line)


def write_json(path: Path, document: Any) -> None:
    """Write one JSON document, indented for a human to read."""
    path.write_text(json.dumps(document, indent=2))
