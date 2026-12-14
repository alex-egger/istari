"""What a scripted agent run is assembled from.

A repository with one file to read, the tool call that reads it, the report the
model is scripted to make, and what the model says it spent: the pieces every
agent test builds a run out of.
"""

from __future__ import annotations

from pathlib import Path

from tests.support.fake_chat import tool_call

TASK = "what does notes.md say?"


def repo(tmp_path: Path) -> Path:
    (tmp_path / "notes.md").write_text("the answer is 42\n", encoding="utf-8")
    return tmp_path


def artifact_args(path: str = "notes.md") -> dict:
    return {"summary": "The file says the answer is 42.",
            "files_touched": [path], "risks": ["none"], "confidence": 0.9}


def read(path: str = "notes.md", call_id: str = "call_read") -> dict:
    return tool_call("read_file", {"path": path}, call_id)


def used(input_tokens: int) -> dict:
    """What the model reports it spent on one call."""
    return {"input_tokens": input_tokens, "output_tokens": 9, "total_tokens": input_tokens + 9}
