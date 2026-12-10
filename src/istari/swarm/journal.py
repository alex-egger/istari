"""The append-only record of what every agent did.

An entry is written when a step is attempted and again when it resolves, so a
crashed run still leaves a trail. The artifact is a conclusion; the journal is
the evidence behind it, and it is what makes a long task auditable afterwards.

Contracts only: nothing here is implemented yet.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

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

    async def append(self, entry: JournalEntry) -> None:
        """Write one entry and flush it, so a crash loses at most one step."""
        raise NotImplementedError("journal append is not implemented yet")

    async def entries(self) -> list[JournalEntry]:
        """Every entry, in write order."""
        raise NotImplementedError("journal read is not implemented yet")
