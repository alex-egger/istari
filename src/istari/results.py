"""Reading and writing bench-results: the one place that knows the directory.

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
import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final

from pydantic import BaseModel, ValidationError

from istari.bench.models import results_dir

_UNSAFE_IN_A_NAME: Final[re.Pattern[str]] = re.compile(r"[^A-Za-z0-9._-]+")


def safe_name(name: str) -> str:
    """A results file name as one path component.

    A gateway names its models with a slash - openai/gpt-4o-mini - and a name
    with a slash in it is a directory the results directory does not have, so
    the record a run leaves behind could not be written at all. Local names
    (occ-4b, qwen3.5-4b) pass through unchanged.
    """
    return _UNSAFE_IN_A_NAME.sub("-", name)


def results_path(name: str) -> Path:
    """A file inside the results directory, creating the directory if needed."""
    directory = results_dir()
    directory.mkdir(parents=True, exist_ok=True)
    return directory / safe_name(name)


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


def read_records[ModelT: BaseModel](path: Path, model: type[ModelT], *,
                                    label: str = "record") -> list[ModelT]:
    """Every record in a JSONL file, in write order.

    A final line without a newline is a write that a crash interrupted, and is
    skipped. Anything else that does not parse is an error: a file that silently
    drops records is not a record of anything.
    """
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8")
    lines = [line for line in text.splitlines() if line.strip()]
    torn_tail = bool(text) and not text.endswith("\n")
    out: list[ModelT] = []
    for number, line in enumerate(lines, start=1):
        try:
            out.append(model.model_validate_json(line))
        except ValidationError as exc:
            if number == len(lines) and torn_tail:
                break
            raise ValueError(f"{path}:{number} is not a {label}: {exc}") from exc
    return out


def trajectory_root() -> Path:
    """Where trajectories live, whether or not the directory exists yet.

    bench-results/trajectories unless ISTARI_TRAJECTORY_DIR says otherwise, so
    a training set can be written somewhere it will not be mistaken for
    benchmark evidence.
    """
    override = os.environ.get("ISTARI_TRAJECTORY_DIR")
    return Path(override).expanduser() if override else results_dir() / "trajectories"


def trajectories_dir(enabled: bool) -> Path | None:
    """Where trajectories go, or None when capture is off.

    Off unless a front end asks, because a trajectory keeps untruncated tool
    results and is therefore a copy of whatever the agent read.
    """
    if not enabled:
        return None
    directory = trajectory_root()
    directory.mkdir(parents=True, exist_ok=True)
    return directory
