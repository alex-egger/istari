"""Read-only repository tools, built per root.

Each tool is created inside a factory that closes over the root, so the root is
never a tool argument the model can influence. Every path is resolved and
checked against that root before it is opened - a symlink or a '../' both
defeat a naive prefix test, so the check runs on the resolved path. A search
walks the tree itself, so it resolves every file it reaches for the same
reason: a symlink out of the repository is not this repository, whatever it is
called here.

Errors come back as data rather than exceptions. A raised exception ends the
run over one bad argument; an error the model can read lets it correct itself
on the next step, which is the whole point of a loop.

Every tool is a coroutine and every filesystem call is offloaded with
asyncio.to_thread, so agents sharing one event loop never block each other on
a slow read or a wide search.

Tool output is the scratchpad, so it is budgeted like one. No single result may
take more than a sixth of a slot, and every result that was cut says so and
says where to continue. A read that could only return a prefix was the measured
failure: a 20 KB read is about 5,700 tokens, most of an 8192-token slot, and one
such call ended the run.
"""

from __future__ import annotations

import asyncio
import codecs
import os
import re
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Annotated, Final, Literal

from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, ConfigDict, Field

from istari.secrets import is_secret_path
from istari.tokens import CHARS_PER_TOKEN

SKIP_DIRS: Final[frozenset[str]] = frozenset(
    {".git", ".venv", "weights", ".worktrees", "__pycache__", "node_modules", ".pytest_cache"}
)
# The caps a tool may never exceed, whatever slot it is given. The per-slot
# budget below is usually the smaller of the two.
MAX_SEARCH_MATCHES: Final[int] = 20
MAX_LIST_ENTRIES: Final[int] = 200
MAX_READ_BYTES: Final[int] = 20_000
DEFAULT_READ_BYTES: Final[int] = 2_000
MAX_MATCH_TEXT: Final[int] = 160
MIN_LIST_ENTRIES: Final[int] = 10
MIN_SEARCH_MATCHES: Final[int] = 5
MAX_SEARCH_FILE_BYTES: Final[int] = 1_000_000
"""A file larger than this is not searched.

A search reads whole files, and the pattern is the model's: a regular expression
over a multi-megabyte file is not a search, it is a way to spend a slot waiting.
"""
SEARCH_DEADLINE_S: Final[float] = 20.0
"""How long one search may walk the tree before it stops and says so."""
SEARCH_WAIT_S: Final[float] = SEARCH_DEADLINE_S * 2
"""The backstop around the walk: the walk stops itself, this bounds the one
regular expression that does not."""

RESULT_SHARE: Final[float] = 1 / 6
"""The share of a slot one tool result may take.

Eight results at a sixth each would fill more than a slot on their own, so this
is a cap per result and not a promise that eight fit; the transcript, the
charter and the report need room too. What it buys is that no single call can
end a run, which is what a 20 KB read did.
"""
ENTRY_CHARS: Final[int] = 64
"""What one directory entry costs a result, estimated: a name and a kind."""
MATCH_CHARS: Final[int] = 200
"""What one search match costs a result, estimated: 160 characters of line and its path."""


def result_budget_bytes(ctx_per_slot: int) -> int:
    """Bytes one tool result may put into a slot that holds ctx_per_slot tokens."""
    return int(ctx_per_slot * RESULT_SHARE * CHARS_PER_TOKEN)


class ToolFailure(BaseModel):
    """What a tool returns when the model asked for something impossible."""

    model_config = ConfigDict(extra="forbid")

    ok: Literal[False] = False
    error: str
    withheld: str | None = Field(
        default=None,
        description="The repo-relative path this refusal kept from the run, when it refused one.")


class DirEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    kind: Literal["dir", "file"]


class ListDirResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ok: Literal[True] = True
    path: str
    entries: list[DirEntry]
    total_entries: int = Field(description="How many entries the directory holds, cut or not.")
    truncated: bool = Field(description="True when entries holds fewer than total_entries.")


class ReadFileResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ok: Literal[True] = True
    path: str
    size_bytes: int = Field(description="The size of the whole file.")
    truncated: bool = Field(description="True when the file continues past next_offset.")
    content: str
    offset: int = Field(description="Where this chunk starts, in bytes from the top of the file.")
    next_offset: int = Field(description="Where the next chunk starts; equal to size_bytes at the end.")


class AlreadyRead(BaseModel):
    """A read that asked for bytes this run already has.

    Not an error: nothing is wrong with the call, there is simply nothing new
    to return. Re-reading a range was what a small model did when it was unsure,
    and the second copy cost a slot's worth of context to learn nothing.
    """

    model_config = ConfigDict(extra="forbid")

    ok: Literal[True] = True
    path: str
    offset: int
    next_offset: int = Field(description="Where the bytes this run has not seen start.")
    already_read: Literal[True] = True
    note: str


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
    truncated: bool = Field(description="True when a further match was found and left out.")
    stopped_early: bool = Field(
        default=False,
        description="True when the search hit its time budget before it finished.")


def resolve_in_root(root: Path, raw: str) -> Path:
    """Absolute path inside root, or ValueError. Never returns a path outside."""
    root = Path(root).resolve()
    candidate = Path(raw)
    candidate = (root / candidate).resolve() if not candidate.is_absolute() else candidate.resolve()
    if candidate != root and root not in candidate.parents:
        raise ValueError(f"path escapes the repository root: {raw!r}")
    return candidate


def withheld_reason(relative: Path, deny: frozenset[str] = frozenset()) -> str | None:
    """Why a repo-relative path is kept from a run, or None when it is not.

    Three rules, one place. A directory the repository does not treat as source
    (.git, weights, a virtualenv) is not something an agent reads; a file whose
    name says it holds credentials is not something an agent is shown, because a
    value that reached the model's context has left the machine and cannot be
    withheld afterwards; and a caller may withhold a path of its own - an
    evaluation withholds the answer key it is measuring against.

    Callers judge both the lexical name and the resolved path: a symlink named
    notes.md that points at .env.toml must be refused, and so must a symlink
    named .env that points at config.toml.
    """
    for part in relative.parts:
        if part in SKIP_DIRS:
            return f"{part!r} is not part of the repository"
    posix = relative.as_posix()
    if is_secret_path(posix):
        return "it is a secrets file"
    for prefix in deny:
        if posix == prefix or posix.startswith(f"{prefix}/"):
            return f"{prefix!r} is withheld from this run"
    return None


def normalise_deny(root: Path, deny: Iterable[str]) -> frozenset[str]:
    """Repo-relative POSIX deny entries, resolved against root once, failing closed.

    Every spelling of the same withheld path - ./eval/key.json, an absolute path
    inside root, a trailing slash - becomes one prefix, so a caller's spelling
    cannot change what is withheld. An entry that escapes root or names root
    itself raises ValueError naming the entry rather than matching nothing.
    """
    root = Path(root).resolve()
    entries: set[str] = set()
    for entry in deny:
        if not isinstance(entry, str) or not entry.strip():
            raise ValueError(f"deny entry is empty: {entry!r}")
        target = resolve_in_root(root, entry)
        posix = target.relative_to(root).as_posix()
        if posix in {"", "."}:
            raise ValueError(f"deny entry names the repository root: {entry!r}")
        entries.add(posix)
    return frozenset(entries)


def lexical_relative(root: Path, raw: str) -> Path | None:
    """The repo-relative path raw names lexically, normalised but not symlink-resolved.

    None when raw is not lexically inside root; the resolved check still runs,
    and a path that only reaches inside through a symlinked parent has no
    lexical repo-relative name to judge.
    """
    root = Path(root).resolve()
    candidate = Path(raw)
    candidate = candidate if candidate.is_absolute() else root / candidate
    normalized = Path(os.path.normpath(str(candidate)))
    if normalized == root:
        return Path(".")
    if root not in normalized.parents:
        return None
    return normalized.relative_to(root)


def withheld_target(root: Path, raw: str, target: Path,
                    deny: frozenset[str] = frozenset()) -> tuple[str, str] | None:
    """Why raw is withheld, plus the repo-relative path the refusal names.

    The lexical name and the resolved path are judged by the same rule. The
    lexical name is checked first, so a refusal names what the model asked for
    when that is the reason; otherwise it names the resolved path.
    """
    lexical = lexical_relative(root, raw)
    if lexical is not None and (reason := withheld_reason(lexical, deny)) is not None:
        return reason, lexical.as_posix()
    resolved = target.relative_to(Path(root).resolve())
    if (reason := withheld_reason(resolved, deny)) is not None:
        return reason, resolved.as_posix()
    return None


def dump_payload(payload: BaseModel) -> str:
    """Every tool returns JSON text: a string is what every provider accepts.

    Typed as BaseModel rather than as the union of read-tool payloads: the write
    tools' payloads live in another module, and importing them here to widen the
    union would be circular.
    """
    return payload.model_dump_json()


def fail_payload(message: str, *, withheld: str | None = None) -> str:
    return dump_payload(ToolFailure(error=message, withheld=withheld))


def _entries(target: Path, limit: int) -> tuple[list[DirEntry], int]:
    children = sorted(target.iterdir())
    return [
        DirEntry(name=child.name, kind="dir" if child.is_dir() else "file")
        for child in children[:limit]
    ], len(children)


def _incomplete(text: bytes) -> int:
    """How many bytes at the end of text belong to a character that is not complete.

    An incremental decoder is the authority on where a character ends: what it
    keeps back, waiting for input that has not arrived, is exactly the part of
    the last character still missing. Three bytes is the most it can hold - a
    four-byte character without its last byte.
    """
    decoder = codecs.getincrementaldecoder("utf-8")("replace")
    decoder.decode(text, final=False)
    return len(decoder.getstate()[0])


def _read(target: Path, offset: int, limit: int) -> tuple[bytes, int, int, int]:
    """One chunk of a file: its bytes, where it starts, where it ends, and the file's size.

    A chunk that continues from an offset must not split a character, or the
    text the model reads has a replacement character where a letter was. So the
    chunk starts at the first byte of the character the offset falls in - up to
    three bytes earlier - and ends at the last complete character it read. The
    offsets it reports are the real ones, so the next read continues from where
    this one stopped rather than from where it was asked to start.
    """
    size = target.stat().st_size
    start = min(offset, size)
    back = min(4, start)
    with target.open("rb") as fh:
        fh.seek(start - back)
        raw = fh.read(back + limit)
    if back:
        held = _incomplete(raw[:back])
        raw, start = raw[back - held:], start - held
    raw = raw[:len(raw) - _incomplete(raw)] or raw
    return raw, start, start + len(raw), size


def _covered(served: list[tuple[int, int, bool]], start: int, end: int) -> tuple[int, int] | None:
    """The range already returned that holds every byte from start to end, or None.

    A range that ran to the end of the file holds everything after it as well:
    the file has no bytes past it, whatever the call asked for.
    """
    return next(((lo, hi) for lo, hi, at_eof in served
                 if lo <= start and (end <= hi or (at_eof and start <= hi))), None)


def _candidates(base: Path) -> list[Path]:
    """Every file under base a search may read, in path order.

    The skip list prunes the walk rather than filtering its result. A
    repository with a virtualenv in it holds tens of thousands of paths under
    .venv, and resolving each one only to discard it was most of the cost of a
    whole-repository search: 830ms of one here, against 7ms once the walk is pruned.
    """
    if base.is_file():
        return [base]
    found: list[Path] = []
    for directory, subdirs, files in os.walk(base):
        # In place, which is how os.walk is told which directories to leave alone.
        subdirs[:] = [name for name in subdirs if name not in SKIP_DIRS]
        found.extend(Path(directory) / name for name in files)
    found.sort(key=str)
    return found


def _search(base: Path, root: Path, compiled: re.Pattern[str], limit: int,
            deny: frozenset[str] = frozenset()) -> tuple[list[SearchMatch], bool, bool]:
    """Matches, whether more were left out, and whether the walk ran out of time.

    Bounded on purpose. The pattern is the model's, the files are whatever the
    repository holds, and a search that reads a 200 MB file line by line - or
    backtracks catastrophically on one line - holds a slot for as long as it
    likes. A file over the size cap is skipped, and the walk stops at its
    deadline and says so rather than finishing late.
    """
    candidates = _candidates(base)
    matches: list[SearchMatch] = []
    seen: set[Path] = set()
    deadline = time.monotonic() + SEARCH_DEADLINE_S
    for candidate in candidates:
        if time.monotonic() > deadline:
            return matches, True, True
        try:
            # Resolved per file, not per directory: a whole-repository search
            # walks into a symlink that points outside the root unless every
            # file it reaches is checked. Both names are judged: a secret-named
            # symlink to an ordinary file is as withheld as its target would be.
            target = resolve_in_root(root, str(candidate))
        except (ValueError, OSError):
            continue
        if not target.is_file():
            continue
        try:
            lexical = candidate.relative_to(root)
        except ValueError:
            lexical = None
        if lexical is not None and withheld_reason(lexical, deny) is not None:
            continue
        relative = target.relative_to(root)
        if withheld_reason(relative, deny) is not None:
            continue
        # One file is one set of matches, however many names it is reachable
        # under inside the root.
        if target in seen:
            continue
        seen.add(target)
        try:
            if target.stat().st_size > MAX_SEARCH_FILE_BYTES:
                continue
            text = target.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for number, line in enumerate(text.splitlines(), start=1):
            if compiled.search(line):
                if len(matches) >= limit:
                    return matches, True, False
                matches.append(SearchMatch(path=relative.as_posix(), line=number,
                                           text=line.strip()[:MAX_MATCH_TEXT]))
            if number % 512 == 0 and time.monotonic() > deadline:
                return matches, True, True
    return matches, False, False


def repo_tools(root: Path, *, result_budget: int = MAX_READ_BYTES,
                deny: Iterable[str] = ()) -> list[BaseTool]:
    """The tool set an agent gets for one repository root.

    result_budget is how many bytes one result may put into a slot; the harness
    passes what its slot allows, and the default is the largest a result may
    ever be, for a caller that has no slot to size against.

    deny names repo-relative paths this run may not read at all, on top of the
    ones every run is denied: an evaluation withholds the answer key it measures
    against, because a key the agent can open is not a key.
    """
    root = Path(root).resolve()
    withheld = normalise_deny(root, deny)
    read_default = min(DEFAULT_READ_BYTES, result_budget)
    list_limit = min(MAX_LIST_ENTRIES, max(MIN_LIST_ENTRIES, result_budget // ENTRY_CHARS))
    match_limit = min(MAX_SEARCH_MATCHES, max(MIN_SEARCH_MATCHES, result_budget // MATCH_CHARS))
    served: dict[str, list[tuple[int, int, bool]]] = {}

    @tool
    async def list_dir(
        path: Annotated[str, Field(description="Repo-relative directory path; '.' is the root.")],
    ) -> str:
        """List the entries of a directory inside the repository."""
        try:
            target = resolve_in_root(root, path)
            if (refusal := withheld_target(root, path, target, withheld)) is not None:
                reason, kept = refusal
                return fail_payload(f"refusing to list {path!r}: {reason}", withheld=kept)
            if not target.is_dir():
                return fail_payload(f"not a directory: {path!r}")
            entries, total = await asyncio.to_thread(_entries, target, list_limit)
            return dump_payload(ListDirResult(path=path, entries=entries, total_entries=total,
                                              truncated=total > len(entries)))
        except (ValueError, OSError) as exc:
            return fail_payload(str(exc))

    @tool
    async def read_file(
        path: Annotated[str, Field(description="Repo-relative file path, e.g. 'src/istari/agent/react.py'.")],
        max_bytes: Annotated[int, Field(ge=1, le=MAX_READ_BYTES,
                                        description="How much of the file to return; a slot-sized cap applies.")] = read_default,
        offset: Annotated[int, Field(ge=0, description="Byte offset to start at; "
                                        "use next_offset to continue a file that was truncated.")] = 0,
    ) -> str:
        """Read part of a file inside the repository. When truncated is true, read again with offset=next_offset."""
        try:
            target = resolve_in_root(root, path)
            if (refusal := withheld_target(root, path, target, withheld)) is not None:
                reason, kept = refusal
                return fail_payload(f"refusing to read {path!r}: {reason}", withheld=kept)
            relative_path = target.relative_to(root)
            if not target.is_file():
                return fail_payload(f"not a file: {path!r}")
            relative = relative_path.as_posix()
            limit = min(max_bytes, result_budget)
            seen = served.setdefault(relative, [])
            if (held := _covered(seen, offset, offset + limit)) is not None:
                return dump_payload(AlreadyRead(
                    path=relative, offset=offset, next_offset=held[1],
                    note="these bytes were already returned by an earlier read; "
                         "read from next_offset for the rest of the file"))
            raw, start, next_offset, size = await asyncio.to_thread(_read, target, offset, limit)
            seen.append((start, next_offset, next_offset >= size))
            # The path the repository knows the file by, not the one the model
            # wrote: a result is evidence, and evidence names the real file.
            return dump_payload(ReadFileResult(path=relative, size_bytes=size,
                                               truncated=next_offset < size,
                                               content=raw.decode("utf-8", "replace"),
                                               offset=start, next_offset=next_offset))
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
            if (refusal := withheld_target(root, path, base, withheld)) is not None:
                reason, kept = refusal
                return fail_payload(f"refusing to search {path!r}: {reason}", withheld=kept)
        except ValueError as exc:
            return fail_payload(str(exc))
        try:
            matches, truncated, stopped = await asyncio.wait_for(
                asyncio.to_thread(_search, base, root, compiled, match_limit, withheld),
                timeout=SEARCH_WAIT_S)
        except TimeoutError:
            return fail_payload("the search took too long; narrow the path or the pattern")
        return dump_payload(SearchResult(pattern=pattern, matches=matches, truncated=truncated,
                                          stopped_early=stopped))

    return [list_dir, read_file, search]
