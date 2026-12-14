"""What a run actually opened, listed or matched.

The charter tells an agent to cite only paths it read. That rule is checkable,
and this is the check: every path a report cites has to be one the run's tool
results prove it saw. A read that failed saw nothing, a listing proves a
directory and not the files inside it, and a search proves the files whose lines
it returned.

Evidence comes from a tool result by name and payload, never from a model's
account, so the same result is evidence on every machine. The validator (from a
run's steps) and the evaluation (from a trajectory) both read it through here
rather than each deciding what counts, because a grounding check that meant two
things would make a verdict and a score disagree for no reason.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from typing import Any

__all__ = ["ReadEvidence", "fold_path", "payload", "proved_paths", "relative_path"]


def payload(text: str) -> dict[str, Any] | None:
    """A tool result as the object it is, or None when it is not one."""
    try:
        data = json.loads(text)
    except (TypeError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def fold_path(path: str) -> str:
    """A path's segments, folded: lower case, no separators, no empty or dot segments."""
    parts: list[str] = []
    for part in path.replace("\\", "/").split("/"):
        if part in {"", "."}:
            continue
        if part == "..":
            if parts:
                parts.pop()
        else:
            parts.append(part.lower())
    return "/".join(parts)


def relative_path(path: str, root: str) -> str:
    """The path as the repository sees it: an absolute path loses the root it was under.

    A tool result echoes the path the model wrote and an answer may cite the
    absolute path the model resolved, so the two are compared after both are
    brought to the same form. Dot segments are collapsed, so src/../src/x and
    src/x are one file, and the fold is case-insensitive so a path written one
    way matches a file named the other.
    """
    cleaned, base = fold_path(path), fold_path(root)
    if base and cleaned.startswith(f"{base}/"):
        return cleaned[len(base) + 1:]
    return cleaned


def proved_paths(name: str | None, result: Mapping[str, Any]) -> list[str]:
    """The paths one tool result proves were opened, listed or matched, as written.

    Only a successful result proves anything, and only for the tool that
    produced it: a read names the file it returned, a listing names the
    directory it showed, and a search names every file whose line it returned.
    A search whose matches were withheld proves only what is left of them.
    """
    if result.get("ok") is not True:
        return []
    path = result.get("path")
    if name in {"read_file", "list_dir"} and isinstance(path, str):
        return [path]
    if name == "search":
        matches = result.get("matches")
        return [match["path"] for match in matches if isinstance(match, dict)
                and isinstance(match.get("path"), str)] if isinstance(matches, list) else []
    return []


class ReadEvidence:
    """The paths a run opened, listed and matched, as its tool results prove."""

    def __init__(self, root: str = "") -> None:
        self.root = root
        self.opened: set[str] = set()
        self.listed: set[str] = set()
        self.matched: set[str] = set()

    def add(self, name: str | None, paths: Iterable[str]) -> None:
        """Record what one tool result proved."""
        folded = [relative_path(path, self.root) for path in paths]
        if name == "read_file":
            self.opened.update(folded)
        elif name == "list_dir":
            self.listed.update(folded)
        elif name == "search":
            self.matched.update(folded)

    def was_read(self, cited: str) -> bool:
        """Whether a cited path is one the run opened, listed, or saw a search match in."""
        folded = relative_path(cited, self.root)
        if folded in self.opened or folded in self.matched or folded in self.listed:
            return True
        # A listing shows what a directory contains, not what the files inside it say.
        return folded.rpartition("/")[0] in self.listed

    def unread(self, cited: Iterable[str]) -> list[str]:
        """The cited paths the run never opened, listed or matched, in the order cited."""
        return [path for path in cited if not self.was_read(path)]

    def saw_content(self, path: str) -> bool:
        """Whether a path is one whose content the run was shown.

        Stricter than was_read and wider than was_opened: a read returned the
        file and a search returned a line of it, and either is evidence of what
        the file says. A listing returned neither, for the directory it named or
        for the files inside it, so it is not evidence that anyone looked.
        """
        folded = relative_path(path, self.root)
        return folded in self.opened or folded in self.matched

    def content_unseen(self, cited: Iterable[str]) -> list[str]:
        """The cited paths whose content the run was never shown, in the order cited."""
        return [path for path in cited if not self.saw_content(path)]

    def was_opened(self, path: str) -> bool:
        """Whether a path is one the run actually opened.

        Stricter than was_read, on purpose: a listing shows what a directory
        contains and a search shows the lines it matched, and neither is the
        file's content. The builder's rule is read before you write, and only a
        read is that.
        """
        return relative_path(path, self.root) in self.opened

    def unopened(self, paths: Iterable[str]) -> list[str]:
        """The paths the run never opened, in the order given."""
        return [path for path in paths if not self.was_opened(path)]
