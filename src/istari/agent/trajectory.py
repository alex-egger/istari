"""What a run did, step by step, for a reader that was not there.

A run record is a verdict with the evidence trimmed to fit a line: tool results
are cut to 500 characters and the transcript is dropped. That is the right
shape for a results file and the wrong shape for anything that wants to learn
from a run - a trainer, a reviewer, or an evaluation that asks why a step
happened. The trajectory is a second file beside the record, written only when
a front end asks for one: every message the loop saw, untruncated, with the
charter and the tool schemas that produced it.

Three properties are deliberate. It is append-only and fsynced per entry, like
the swarm journal, so a run that dies still leaves the steps before it died. It
is additive, so a front end that never asks for one writes exactly the bytes it
wrote before. And it redacts: the tools may read a dotenv or a key file, and a
file that keeps untruncated results must not become the place those values are
archived. Redaction is recorded rather than silent - an entry says which paths
were withheld, and the end of the run lists them - so a run that touched
secrets can be recognised and kept out of a training set.

What redaction cannot see is worth saying plainly: a value the model copies out
of a redacted file into its own summary, or writes into a file that is not
secret by name, is still in the trajectory. The rule is about where content
came from, not about what it looks like.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import time
import uuid
from collections.abc import Sequence
from pathlib import Path, PurePosixPath
from typing import Annotated, Any, Final, Literal
from urllib.parse import urlsplit, urlunsplit

from langchain_core.messages import BaseMessage
from langchain_core.tools import BaseTool
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from istari.tokens import DEFAULT_MAX_TOKENS

from .schema import StopReason
from .validate import Verdict

SCHEMA_VERSION: Final[int] = 1

SECRET_NAMES: Final[frozenset[str]] = frozenset({
    ".env", ".envrc", "id_rsa", "id_dsa", "id_ecdsa", "id_ed25519",
})
SECRET_SUFFIXES: Final[tuple[str, ...]] = (".pem", ".key", ".p12", ".pfx")
SAFE_DOTENV_SUFFIXES: Final[tuple[str, ...]] = (".example", ".sample", ".template", ".dist")

_ROLES: Final[dict[str, str]] = {
    "human": "user", "ai": "assistant", "tool": "tool", "system": "system",
}


class ToolSpec(BaseModel):
    """One tool as the model was shown it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    description: str
    parameters: dict[str, Any] = Field(
        default_factory=dict,
        description="JSON schema of the tool's arguments, as the model was shown it.")


class RunStart(BaseModel):
    """The header: everything a reader needs to rebuild the prompt the model saw."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["run"] = "run"
    schema_version: int = SCHEMA_VERSION
    id: str
    task: str
    provider: str
    model: str
    root: str
    charter: str
    charter_sha256: str
    tools: list[ToolSpec]
    tools_sha256: str
    max_tool_calls: int
    serving: dict[str, Any] = Field(default_factory=dict,
                                    description="How the endpoint was served: slots, threads, context.")
    at: float
    max_tokens: int = Field(default=DEFAULT_MAX_TOKENS,
                            description="What one model call was allowed to produce.")


class ToolCall(BaseModel):
    """One tool call the model asked for."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str | None = None
    name: str
    args: dict[str, Any] = Field(default_factory=dict)


class Message(BaseModel):
    """One message as the loop saw it. Nothing here is truncated."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["message"] = "message"
    index: int
    role: str
    content: str
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None
    status: str | None = None
    meta: dict[str, Any] = Field(default_factory=dict,
                                 description="Token usage and the scalar response metadata.")
    redacted: list[str] = Field(default_factory=list,
                                description="Paths whose content was withheld from this entry.")
    at: float


class RunEnd(BaseModel):
    """How the run ended, and what it produced."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["end"] = "end"
    stopped: StopReason
    error: str | None = None
    artifact: dict[str, Any] | None = None
    touched_secrets: list[str] = Field(default_factory=list,
                                       description="Every path this run had content withheld from.")
    at: float


class VerdictEntry(BaseModel):
    """The caller's verdict. Written after the loop, because the harness judges after it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["verdict"] = "verdict"
    passed: bool
    findings: list[dict[str, Any]] = Field(default_factory=list)
    at: float


type TrajectoryEntry = Annotated[RunStart | Message | RunEnd | VerdictEntry,
                                 Field(discriminator="kind")]

_ENTRY_ADAPTER: Final[TypeAdapter[TrajectoryEntry]] = TypeAdapter(TrajectoryEntry)


def is_secret_path(path: str | Path) -> bool:
    """Whether a path names a file whose contents must not be archived.

    A name rule, not a content rule: it is cheap, it is explainable, and it
    gives the same answer for the same path on every run. The dotenv rule
    exempts templates - .env.example is meant to be read - and catches the
    variants that are not: .env.toml, .env.local, .env.production.
    """
    name = PurePosixPath(str(path).replace("\\", "/")).name.lower()
    if name in SECRET_NAMES or name.endswith(SECRET_SUFFIXES):
        return True
    return name.startswith(".env.") and not name.endswith(SAFE_DOTENV_SUFFIXES)


def redact_url(url: str | None) -> str | None:
    """The URL without its userinfo: a base URL is configuration, not a credential."""
    if url is None:
        return None
    parts = urlsplit(url)
    if "@" not in parts.netloc:
        return url
    return urlunsplit((parts.scheme, parts.netloc.rsplit("@", 1)[1], parts.path,
                       parts.query, parts.fragment))


def serving_info(*, base_url: str | None, slots: int, threads: int,
                 ctx_per_slot: int) -> dict[str, Any]:
    """How the endpoint was served, for a reader who wants to reproduce the run.

    A local run's speed is a property of its slots and threads, so they belong in
    the header rather than in a note somewhere. The base URL is recorded with its
    userinfo stripped: a URL is configuration, not a credential.
    """
    return {"base_url": redact_url(base_url), "slots": slots, "threads": threads,
            "ctx_per_slot": ctx_per_slot}


def read_trajectory(path: Path) -> list[TrajectoryEntry]:
    """Every entry of a trajectory file, in write order.

    The same rule as the results files: a final line that does not parse and has
    no newline after it is a write a crash interrupted, and is skipped; anything
    else that does not parse is an error naming the file and the line. A reader
    that quietly dropped the steps before a crash would defeat the reason the file
    is written one entry at a time.
    """
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8")
    lines = [line for line in text.splitlines() if line.strip()]
    torn_tail = bool(text) and not text.endswith("\n")
    out: list[TrajectoryEntry] = []
    for number, line in enumerate(lines, start=1):
        try:
            out.append(_ENTRY_ADAPTER.validate_json(line))
        except ValidationError as exc:
            if number == len(lines) and torn_tail:
                break
            raise ValueError(f"{path}:{number} is not a trajectory entry: {exc}") from exc
    return out


def _placeholder(value: str) -> str:
    return f"[redacted: {len(value)} characters from a secrets file]"


def _json_object(text: str) -> dict[str, Any] | None:
    try:
        payload = json.loads(text)
    except (TypeError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def redact_tool_result(payload: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """A tool's JSON payload with everything that came from a secrets file withheld.

    Two shapes matter. A read result names one path and carries its content; a
    search result carries a list of matches, each with its own path, and a
    match inside a secrets file is that file's content by another route.
    """
    withheld: set[str] = set()
    path = payload.get("path")
    if isinstance(path, str) and is_secret_path(path):
        for key, value in payload.items():
            if key not in {"ok", "path"} and isinstance(value, str):
                payload[key] = _placeholder(value)
                withheld.add(path)

    matches = payload.get("matches")
    if isinstance(matches, list):
        secret = [m["path"] for m in matches
                  if isinstance(m, dict) and isinstance(m.get("path"), str)
                  and is_secret_path(m["path"])]
        if secret:
            payload["matches"] = [m for m in matches
                                  if not (isinstance(m, dict) and m.get("path") in set(secret))]
            withheld.update(secret)
    return payload, sorted(withheld)


def redact_tool_args(args: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """A tool call's arguments with the content of a secrets file withheld.

    A write carries its content in the call rather than in the result, so the
    call is where a value written into .env would otherwise be archived.
    """
    path = args.get("path")
    if not isinstance(path, str) or not is_secret_path(path):
        return args, []
    replaced = [key for key, value in args.items() if key != "path" and isinstance(value, str)]
    if not replaced:
        return args, []
    scrubbed = {key: (_placeholder(value) if key in replaced else value)
                for key, value in args.items()}
    return scrubbed, [path]


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _tool_schema(tool: BaseTool) -> dict[str, Any]:
    """The tool's arguments as the JSON schema the model was shown.

    args_schema is the whole schema, including `required`, which is what makes a
    call well-formed; tool.args is only its properties. A tool whose schema is not
    a pydantic v2 model - one built from a plain dict, or a langchain v1 tool -
    falls back to the properties, which is all that is available for it.
    """
    schema = tool.args_schema
    if isinstance(schema, type) and issubclass(schema, BaseModel):
        return schema.model_json_schema()
    return dict(tool.args or {})


def _meta(message: BaseMessage) -> dict[str, Any]:
    """Token usage and the scalar response metadata; nested blobs are left out."""
    meta: dict[str, Any] = {}
    usage = getattr(message, "usage_metadata", None)
    if isinstance(usage, dict):
        meta["usage"] = {k: v for k, v in usage.items()
                         if v is None or isinstance(v, (int, float, str, bool))}
    response = getattr(message, "response_metadata", None)
    if isinstance(response, dict):
        meta["response"] = {k: v for k, v in response.items()
                            if v is None or isinstance(v, (int, float, str, bool))}
    return meta


class TrajectoryWriter:
    """One run's trajectory: an append-only JSONL file, one entry per line."""

    def __init__(self, path: Path, *, run_id: str, task: str, provider: str, model: str,
                 root: str | Path, serving: dict[str, Any] | None = None) -> None:
        self.path = Path(path)
        self.run_id = run_id
        self._task = task
        self._provider = provider
        self._model = model
        self._root = str(root)
        self._serving = dict(serving or {})
        self._touched: set[str] = set()

    @classmethod
    def create(cls, directory: Path, *, name: str, task: str, provider: str, model: str,
               root: str | Path, serving: dict[str, Any] | None = None) -> TrajectoryWriter:
        """A writer for a new file in directory, named for the run it will hold."""
        stamp = time.strftime("%Y%m%d-%H%M%S")
        run_id = f"{name}-{stamp}-{uuid.uuid4().hex[:6]}"
        return cls(Path(directory) / f"{run_id}.jsonl", run_id=run_id, task=task,
                   provider=provider, model=model, root=root, serving=serving)

    async def start(self, *, charter: str, tools: Sequence[BaseTool], max_tool_calls: int,
                    max_tokens: int = DEFAULT_MAX_TOKENS) -> None:
        """The header, before the first model call: what the model was given."""
        specs = [ToolSpec(name=tool.name, description=tool.description or "",
                          parameters=_tool_schema(tool)) for tool in tools]
        digest = _digest(json.dumps([spec.model_dump() for spec in specs],
                                    sort_keys=True, ensure_ascii=False))
        await self._append(RunStart(
            id=self.run_id, task=self._task, provider=self._provider, model=self._model,
            root=self._root, charter=charter, charter_sha256=_digest(charter), tools=specs,
            tools_sha256=digest, max_tool_calls=max_tool_calls, serving=self._serving,
            at=time.time(), max_tokens=max_tokens))

    async def message(self, index: int, message: BaseMessage) -> None:
        """One message as the loop saw it, with anything from a secrets file withheld."""
        kind = getattr(message, "type", "")
        content = message.content
        text = (content if isinstance(content, str)
                else json.dumps(content, ensure_ascii=False, default=str))
        withheld: set[str] = set()

        calls: list[ToolCall] = []
        for call in getattr(message, "tool_calls", None) or []:
            args, paths = redact_tool_args(dict(call.get("args") or {}))
            withheld.update(paths)
            calls.append(ToolCall(id=call.get("id"), name=str(call.get("name", "")), args=args))

        if kind == "tool" and isinstance(content, str):
            payload = _json_object(content)
            if payload is not None:
                scrubbed, paths = redact_tool_result(payload)
                if paths:
                    withheld.update(paths)
                    text = json.dumps(scrubbed, ensure_ascii=False, separators=(",", ":"))

        self._touched.update(withheld)
        await self._append(Message(
            index=index, role=_ROLES.get(kind, kind or "unknown"), content=text,
            tool_calls=calls, tool_call_id=getattr(message, "tool_call_id", None),
            name=getattr(message, "name", None), status=getattr(message, "status", None),
            meta=_meta(message), redacted=sorted(withheld), at=time.time()))

    async def finish(self, *, stopped: StopReason, error: str | None,
                     artifact: BaseModel | dict[str, Any] | None) -> None:
        """The end entry, on every ordinary exit from the loop."""
        await self._append(self._end(stopped=stopped, error=error, artifact=artifact))

    def finish_now(self, *, stopped: StopReason, error: str | None,
                   artifact: BaseModel | dict[str, Any] | None) -> None:
        """The end entry without awaiting, for an exit that is already unwinding.

        A cancelled or interrupted run cannot await a thread, so this one write
        happens on the loop: losing the last entry is the failure this file
        exists to prevent.
        """
        entry = self._end(stopped=stopped, error=error, artifact=artifact)
        self._write(entry.model_dump_json() + "\n")

    async def verdict(self, verdict: Verdict) -> None:
        """The caller's verdict, once it has one."""
        await self._append(VerdictEntry(passed=verdict.passed,
                                        findings=[f.model_dump() for f in verdict.findings],
                                        at=time.time()))

    def _end(self, *, stopped: StopReason, error: str | None,
             artifact: BaseModel | dict[str, Any] | None) -> RunEnd:
        data = artifact.model_dump() if isinstance(artifact, BaseModel) else artifact
        return RunEnd(stopped=stopped, error=error, artifact=data,
                      touched_secrets=sorted(self._touched), at=time.time())

    async def _append(self, entry: TrajectoryEntry) -> None:
        await asyncio.to_thread(self._write, entry.model_dump_json() + "\n")

    def _write(self, line: str) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(line)
            fh.flush()
            os.fsync(fh.fileno())
