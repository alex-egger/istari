"""The append-only record of what every agent did.

An entry is written when a step is attempted and again when it resolves, so a
crashed run still leaves a trail. The artifact is a conclusion; the journal is
the evidence behind it, and it is what makes a long task auditable afterwards.

One JSON object per line, flushed and fsynced per entry: a crash can lose the
step in flight, never the ones before it.
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

type EntryKind = Literal["task", "step", "verdict", "merge"]


class JournalEntry(BaseModel):
    """One line of the journal. Append-only, never edited."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: EntryKind
    agent: str = Field(description="Which agent wrote the entry.")
    detail: str = Field(description="What happened, in one line.")
    at: float = Field(description="Unix time the entry was written.")


class Journal:
    """A JSONL journal, one file per run. The file is the source of truth."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._lock = asyncio.Lock()

    async def append(self, entry: JournalEntry) -> None:
        """Write one entry and flush it, so a crash loses at most one step."""
        line = entry.model_dump_json() + "\n"
        async with self._lock:
            await asyncio.to_thread(self._write, line)

    def _write(self, line: str) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(line)
            fh.flush()
            os.fsync(fh.fileno())

    async def entries(self) -> list[JournalEntry]:
        """Every entry, in write order.

        A final line without a newline is a write that a crash interrupted, and
        is skipped. Anything else that does not parse is an error: a journal
        that silently drops entries is not a record of anything.
        """
        if not self.path.exists():
            return []
        text = await asyncio.to_thread(self.path.read_text, encoding="utf-8")
        lines = [line for line in text.splitlines() if line.strip()]
        torn_tail = bool(text) and not text.endswith("\n")
        out: list[JournalEntry] = []
        for number, line in enumerate(lines, start=1):
            try:
                out.append(JournalEntry.model_validate_json(line))
            except ValidationError as exc:
                if number == len(lines) and torn_tail:
                    break
                raise ValueError(f"{self.path}:{number} is not a journal entry: {exc}") from exc
        return out
