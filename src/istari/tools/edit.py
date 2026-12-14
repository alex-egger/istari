"""Write tools, built per root, for an agent that is allowed to change files.

These share the read tools' rule: the root is closed over by the factory and is
never an argument, and every path is resolved and checked before anything is
opened. A symlink or a '../' defeats a prefix test, so the check runs on the
resolved path.

Two tools, deliberately. edit_file replaces one exact occurrence and refuses
when the text is missing or ambiguous, because a model that has not read the
whole file should not be able to guess at a patch. write_file creates a file or
replaces one whole. Neither runs a command and neither touches git: the
harness commits, and the harness runs the tests.
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterable
from pathlib import Path
from typing import Annotated, Final, Literal

from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, ConfigDict, Field

from .repo import (
    dump_payload,
    fail_payload,
    normalise_deny,
    resolve_in_root,
    withheld_target,
)

# Same order as a read: a write that would not fit in a read is not a useful
# write, and an 8192-token slot has to hold the file plus the transcript.
MAX_WRITE_BYTES: Final[int] = 20_000

CONTENT_TOOLS: Final[frozenset[str]] = frozenset({"write_file", "edit_file"})
"""The tools whose arguments carry file content.

A token sink is given the name of one of these and nothing else: a step
withholds the content of a secrets file from the screen, and a piece that has
already been printed cannot be withheld. The step shows the call, redacted,
once it is complete. A new write tool belongs here for the same reason.
"""


class WriteFileResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ok: Literal[True] = True
    path: str
    created: bool
    bytes_written: int


class EditFileResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ok: Literal[True] = True
    path: str
    replacements: int
    bytes_written: int


class _Withheld(ValueError):
    """A refusal that names the path kept from the run, as the read tools do."""

    def __init__(self, message: str, withheld: str) -> None:
        super().__init__(message)
        self.withheld = withheld


def _target(root: Path, raw: str,
            deny: frozenset[str] = frozenset()) -> tuple[Path, str]:
    """Absolute path inside root plus its repo-relative form, or ValueError."""
    root = Path(root).resolve()
    target = resolve_in_root(root, raw)
    relative = target.relative_to(root)
    if (refusal := withheld_target(root, raw, target, deny)) is not None:
        reason, withheld = refusal
        raise _Withheld(f"refusing to write {raw!r}: {reason}", withheld)
    if target.is_dir():
        raise ValueError(f"not a file: {raw!r}")
    return target, relative.as_posix()


def _write(target: Path, data: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("wb") as fh:
        fh.write(data)


def _read_text(target: Path) -> str:
    """The file as text, or ValueError when it is not text."""
    try:
        return target.read_bytes().decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{target.name} is not a text file") from exc


def edit_tools(root: Path, *, deny: Iterable[str] = ()) -> list[BaseTool]:
    """Tools that change files inside root. Nothing here can leave it.

    deny names repo-relative paths this run may not write, on the same terms as
    the read tools: root, SKIP_DIRS, secrets names and the caller's deny list.
    """
    withheld = normalise_deny(root, deny)

    @tool
    async def write_file(
        path: Annotated[str, Field(description="Repo-relative file path, e.g. 'src/pkg/mod.py'.")],
        content: Annotated[str, Field(description="The whole file content, as UTF-8 text.")],
    ) -> str:
        """Create a file, or replace the whole content of an existing one."""
        try:
            target, relative = _target(root, path, withheld)
            data = content.encode("utf-8")
            if len(data) > MAX_WRITE_BYTES:
                return fail_payload(f"{len(data)} bytes exceeds the {MAX_WRITE_BYTES} byte limit")
            created = not target.exists()
            if not created:
                _read_text(target)  # refuse to clobber a file that is not text
            await asyncio.to_thread(_write, target, data)
            return dump_payload(WriteFileResult(path=relative, created=created,
                                               bytes_written=len(data)))
        except _Withheld as exc:
            return fail_payload(str(exc), withheld=exc.withheld)
        except (ValueError, OSError) as exc:
            return fail_payload(str(exc))

    @tool
    async def edit_file(
        path: Annotated[str, Field(description="Repo-relative file path.")],
        old: Annotated[str, Field(description="Exact text to replace, including indentation.")],
        new: Annotated[str, Field(description="What to put in its place.")],
    ) -> str:
        """Replace one exact occurrence of old with new. Read the file first."""
        try:
            if not old:
                return fail_payload("old text must not be empty")
            target, relative = _target(root, path, withheld)
            if not target.is_file():
                return fail_payload(f"not a file: {path!r}")
            text = await asyncio.to_thread(_read_text, target)
            occurrences = text.count(old)
            if occurrences == 0:
                return fail_payload("old text not found; read the file and copy it exactly")
            if occurrences > 1:
                return fail_payload(f"old text appears {occurrences} times; include more context")
            data = text.replace(old, new, 1).encode("utf-8")
            if len(data) > MAX_WRITE_BYTES:
                return fail_payload(f"{len(data)} bytes exceeds the {MAX_WRITE_BYTES} byte limit")
            await asyncio.to_thread(_write, target, data)
            return dump_payload(EditFileResult(path=relative, replacements=1,
                                              bytes_written=len(data)))
        except _Withheld as exc:
            return fail_payload(str(exc), withheld=exc.withheld)
        except (ValueError, OSError) as exc:
            return fail_payload(str(exc))

    return [write_file, edit_file]
