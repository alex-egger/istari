"""Read-only repository tools, built per root.

Each tool is created inside a factory that closes over the root, so the root is
never a tool argument the model can influence. Every path is resolved and
checked against that root before it is opened - a symlink or a '../' both
defeat a naive prefix test, so the check runs on the resolved path.

Errors come back as data rather than exceptions. A raised exception ends the
run over one bad argument; an error the model can read lets it correct itself
on the next step, which is the whole point of a loop.

Every tool is a coroutine and every filesystem call is offloaded with
asyncio.to_thread, so agents sharing one event loop never block each other on
a slow read or a wide search.
"""

from __future__ import annotations

import asyncio
import re
from pathlib import Path
from typing import Annotated, Final, Literal

from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, ConfigDict, Field

SKIP_DIRS: Final[frozenset[str]] = frozenset(
    {".git", ".venv", "weights", ".worktrees", "__pycache__", "node_modules", ".pytest_cache"}
)
# Sized against an 8192-token slot, measured: six 8 KB reads plus the
# transcript asked for 8480 tokens and llama-server refused the request. Tool
# output is the scratchpad, so it is budgeted like one.
MAX_SEARCH_MATCHES: Final[int] = 20
MAX_LIST_ENTRIES: Final[int] = 200
MAX_READ_BYTES: Final[int] = 20_000
DEFAULT_READ_BYTES: Final[int] = 2_000
MAX_MATCH_TEXT: Final[int] = 160


class ToolFailure(BaseModel):
    """What a tool returns when the model asked for something impossible."""

    model_config = ConfigDict(extra="forbid")

    ok: Literal[False] = False
    error: str


class DirEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    kind: Literal["dir", "file"]


class ListDirResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ok: Literal[True] = True
    path: str
    entries: list[DirEntry]


class ReadFileResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ok: Literal[True] = True
    path: str
    size_bytes: int
    truncated: bool
    content: str


class SearchMatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str
    line: int
    text: str


class SearchResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ok: Literal[True] = True
    pattern: str
    matches: list[SearchMatch]


def resolve_in_root(root: Path, raw: str) -> Path:
    """Absolute path inside root, or ValueError. Never returns a path outside."""
    root = Path(root).resolve()
    candidate = Path(raw)
    candidate = (root / candidate).resolve() if not candidate.is_absolute() else candidate.resolve()
    if candidate != root and root not in candidate.parents:
        raise ValueError(f"path escapes the repository root: {raw!r}")
    return candidate


def dump_payload(payload: BaseModel) -> str:
    """Every tool returns JSON text: a string is what every provider accepts.

    Typed as BaseModel rather than as the union of read-tool payloads: the write
    tools' payloads live in another module, and importing them here to widen the
    union would be circular.
    """
    return payload.model_dump_json()


def fail_payload(message: str) -> str:
    return dump_payload(ToolFailure(error=message))


def _entries(target: Path) -> list[DirEntry]:
    return [
        DirEntry(name=child.name, kind="dir" if child.is_dir() else "file")
        for child in sorted(target.iterdir())[:MAX_LIST_ENTRIES]
    ]


def _read(target: Path, limit: int) -> tuple[bytes, bool]:
    with target.open("rb") as fh:
        raw = fh.read(limit)
    return raw, target.stat().st_size > len(raw)


def _search(base: Path, root: Path, compiled: re.Pattern[str], limit: int) -> list[SearchMatch]:
    candidates = [base] if base.is_file() else sorted(base.rglob("*"))
    matches: list[SearchMatch] = []
    for candidate in candidates:
        if len(matches) >= limit:
            break
        if not candidate.is_file():
            continue
        relative = candidate.relative_to(root)
        if any(part in SKIP_DIRS for part in relative.parts):
            continue
        try:
            text = candidate.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for number, line in enumerate(text.splitlines(), start=1):
            if compiled.search(line):
                matches.append(SearchMatch(path=relative.as_posix(), line=number,
                                           text=line.strip()[:MAX_MATCH_TEXT]))
                if len(matches) >= limit:
                    break
    return matches


def repo_tools(root: Path) -> list[BaseTool]:
    """The tool set an agent gets for one repository root."""
    root = Path(root).resolve()

    @tool
    async def list_dir(
        path: Annotated[str, Field(description="Repo-relative directory path; '.' is the root.")],
    ) -> str:
        """List the entries of a directory inside the repository."""
        try:
            target = resolve_in_root(root, path)
            if not target.is_dir():
                return fail_payload(f"not a directory: {path!r}")
            entries = await asyncio.to_thread(_entries, target)
            return dump_payload(ListDirResult(path=path, entries=entries))
        except (ValueError, OSError) as exc:
            return fail_payload(str(exc))

    @tool
    async def read_file(
        path: Annotated[str, Field(description="Repo-relative file path, e.g. 'src/istari/agent/react.py'.")],
        max_bytes: Annotated[int, Field(ge=1, le=MAX_READ_BYTES,
                                        description="How much of the file to return.")] = DEFAULT_READ_BYTES,
    ) -> str:
        """Read a file inside the repository."""
        try:
            target = resolve_in_root(root, path)
            if not target.is_file():
                return fail_payload(f"not a file: {path!r}")
            raw, truncated = await asyncio.to_thread(_read, target, max_bytes)
            return dump_payload(ReadFileResult(path=path, size_bytes=len(raw), truncated=truncated,
                                        content=raw.decode("utf-8", "replace")))
        except (ValueError, OSError) as exc:
            return fail_payload(str(exc))

    @tool
    async def search(
        pattern: Annotated[str, Field(description="Python regular expression to search for.")],
        path: Annotated[str, Field(description="Directory or file to search; '.' is the whole repository.")] = ".",
    ) -> str:
        """Search the repository for a regular expression. Returns path, line and matching text."""
        try:
            compiled = re.compile(pattern)
        except re.error as exc:
            return fail_payload(f"invalid regular expression: {exc}")
        try:
            base = resolve_in_root(root, path)
        except ValueError as exc:
            return fail_payload(str(exc))
        matches = await asyncio.to_thread(_search, base, root, compiled, MAX_SEARCH_MATCHES)
        return dump_payload(SearchResult(pattern=pattern, matches=matches))

    return [list_dir, read_file, search]
