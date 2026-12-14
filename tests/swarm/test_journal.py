"""The journal: append-only, crash-tolerant, and honest about corruption."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from istari.swarm import EntryKind, Journal, JournalEntry


def _entry(detail: str, kind: EntryKind = "step") -> JournalEntry:
    return JournalEntry(kind=kind, agent="agent-1", detail=detail, at=1.0)


async def test_entries_round_trip_in_write_order(tmp_path: Path) -> None:
    journal = Journal(tmp_path / "run" / "journal.jsonl")

    await journal.append(_entry("first", kind="task"))
    await journal.append(_entry("second"))
    await journal.append(_entry("third", kind="verdict"))

    entries = await journal.entries()
    assert [e.detail for e in entries] == ["first", "second", "third"]
    assert [e.kind for e in entries] == ["task", "step", "verdict"]


async def test_a_missing_journal_is_empty(tmp_path: Path) -> None:
    assert await Journal(tmp_path / "nothing.jsonl").entries() == []


async def test_concurrent_appends_do_not_interleave(tmp_path: Path) -> None:
    journal = Journal(tmp_path / "journal.jsonl")

    await asyncio.gather(*(journal.append(_entry(f"step-{i}")) for i in range(25)))

    entries = await journal.entries()
    assert len(entries) == 25
    assert {e.detail for e in entries} == {f"step-{i}" for i in range(25)}


async def test_a_torn_final_line_is_skipped(tmp_path: Path) -> None:
    """A crash mid-write leaves a partial line; it must not poison the journal."""
    path = tmp_path / "journal.jsonl"
    journal = Journal(path)
    await journal.append(_entry("first"))
    await journal.append(_entry("second"))
    with path.open("a", encoding="utf-8") as fh:
        fh.write('{"kind": "step", "agent": "agent-1", "det')

    entries = await journal.entries()

    assert [e.detail for e in entries] == ["first", "second"]


async def test_a_corrupt_line_is_an_error(tmp_path: Path) -> None:
    path = tmp_path / "journal.jsonl"
    journal = Journal(path)
    await journal.append(_entry("first"))
    with path.open("a", encoding="utf-8") as fh:
        fh.write("this is not json\n")

    with pytest.raises(ValueError, match="is not a journal entry"):
        await journal.entries()


async def test_an_entry_refuses_an_unknown_kind(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        # Deliberately invalid: the point of the test is that the model refuses it.
        JournalEntry(kind="gossip", agent="agent-1", detail="x", at=1.0)  # ty: ignore[invalid-argument-type]
