"""A question set with an answer key, and the two things that keep it honest.

A fine-tune is measured against something. This is the something: questions about
this repository whose answers are facts a reader can check, and a key that says
what a correct answer has to contain, cite and avoid. The key is deliberately
mechanical. A judge model can be talked into agreeing with a fluent wrong answer;
"the summary must mention DEFAULT_MAX_STEPS and cite src/istari/agent/react.py"
cannot be talked into anything.

Two halves, both deterministic:

  check_answer  judges one artifact against one key. It reads no file and calls no
                model, so the same answer scores the same on every machine; the
                run's evidence, when there is one, is handed to it.
  lint_key      judges a key against the repository. A key that requires a string
                no cited file contains is a question nobody can answer from the
                repository, and a key that requires nothing passes every answer.
                Both are mistakes worth catching before a run is measured with
                them.

Matching folds form and keeps content: case, underscores and whitespace are
folded away, so an identifier may be written the way a sentence writes it, while
a number still has to be the right number - "8" is not satisfied by "8192",
because a match is made on whole words.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, Final

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from istari.agent.grounding import ReadEvidence
from istari.agent.schema import Artifact
from istari.agent.validate import Finding, Verdict

DEFAULT_TASKS: Final[Path] = Path(__file__).resolve().parent / "data" / "istari.jsonl"

ID_PATTERN: Final[re.Pattern[str]] = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")

NEGATIONS: Final[tuple[str, ...]] = (
    "no", "none", "never", "without", "nothing", "absent", "cannot", "no such",
    "there is no", "there are no", "does not exist", "do not exist",
    "doesn't exist", "doesn't use", "does not use", "isn't used", "is not used",
    "not used",
)
"""What counts as saying there is none.

An abstention is only worth anything when it claims non-existence, so the key
requires one of these rather than the absence of a claim. "I could not find the
constant" is deliberately not one of them: a failed search is not the same
finding as a thing that is not there, and a key that accepted the first would
reward a model for not having looked hard enough. An abstention also has to
cite at least one path - where it looked - which is checked in check_answer
rather than in the key, because a key names files that hold the answer and
there is no such file for a thing that is not there. When the caller passes the
run's evidence, that path also has to be a file whose content came back: a read,
or a line a search matched. A listing is not looking.
"""

_SEPARATORS: Final[re.Pattern[str]] = re.compile(r"[\s_]+")
_WORD: Final[str] = "0-9a-z"


class AnswerKey(BaseModel):
    """What a correct answer has to cite, contain and avoid."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    files: list[str] = Field(
        default_factory=list,
        description="Repo-relative paths the answer must cite as read.")
    contains: list[str] = Field(
        default_factory=list,
        description="Strings the summary must contain; every one of them.")
    any_of: list[str] = Field(
        default_factory=list,
        description="Alternative phrasings; the summary must contain at least one.")
    forbid: list[str] = Field(
        default_factory=list,
        description="Strings the summary must not contain.")
    abstain: bool = Field(
        default=False,
        description="The repository has no such thing; the summary must say so, and cite "
                    "at least one path as where it looked.")
    notes: str = Field(default="", description="Why this is the key, for a human reader.")


class Task(BaseModel):
    """One question, and the key that judges an answer to it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(description="Stable name; also what a results file is keyed by.")
    question: str = Field(min_length=1)
    key: AnswerKey
    tags: list[str] = Field(default_factory=list)


def normalise(text: str) -> str:
    """Case, underscores and whitespace folded away; everything else kept.

    Underscores fold because an identifier written in a sentence is the same
    fact: DEFAULT_MAX_STEPS and "the default max steps" are one answer. Hyphens
    do not fold, because a path is not a sentence and bench-results must stay the
    name it is.
    """
    return _SEPARATORS.sub(" ", text.strip().lower())


def mentions(text: str, needle: str) -> bool:
    """Whether needle occurs in text as whole words, after normalising both.

    Whole words are what make a short needle safe. A key that asks for "8" must
    not be satisfied by "8192", and one that asks for "no" must not be satisfied
    by "note".
    """
    wanted = normalise(needle)
    if not wanted:
        return False
    return re.search(f"(?<![{_WORD}]){re.escape(wanted)}(?![{_WORD}])", normalise(text)) is not None


def grounded(texts: Iterable[str], wanted: Sequence[str]) -> bool:
    """Whether any of these strings appears in any of these texts.

    The rule for an alternative list is one of, not all of: the source writes a
    fact one way - 2_000, DEFAULT_MAX_STEPS - and the alternatives are the other
    ways an answer may write the same fact. What has to hold is that at least one
    of them is really in the repository.
    """
    return any(mentions(text, alternative) for text in texts for alternative in wanted)


def normalise_path(path: str) -> str:
    """A path as a key writes it: relative, posix, no empty or dot segments."""
    parts = [part for part in path.replace("\\", "/").split("/") if part not in {"", "."}]
    return "/".join(parts).lower()


def cites(cited: str, required: str) -> bool:
    """Whether a path an answer cited is the file the key requires.

    A suffix match on path segments, because an agent may cite the absolute path
    it resolved or write ./src/... for it, and both are the same file. A bare
    filename is not enough: the artifact validator already rejects a path that
    does not exist at the root, so a citation that only names the file has failed
    there.
    """
    left, right = normalise_path(cited), normalise_path(required)
    return bool(right) and (left == right or left.endswith(f"/{right}"))


def load_tasks(path: Path) -> list[Task]:
    """Every task in a JSONL file, in file order.

    A line that is not a task is an error naming the file and the line. A set
    that quietly dropped a malformed question would measure a smaller thing than
    it claims to.
    """
    tasks: list[Task] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            tasks.append(Task.model_validate_json(line))
        except ValidationError as exc:
            raise ValueError(f"{path}:{number} is not a task: {exc}") from exc
    return tasks


def _evidence_finding(paths: Sequence[str], evidence: ReadEvidence | None) -> Finding:
    """Whether an abstention says where it looked, and whether it looked there.

    Without the run's evidence - a caller scoring a bare artifact - a citation
    is all there is to go on. With it, at least one cited path has to be a file
    whose content came back: a read, or a line a search matched. A directory
    that was listed, or a file whose parent was, is not where anyone looked.
    """
    if not paths:
        return Finding(name="evidence", passed=False,
                       detail="cites nothing: an abstention has to say where it looked")
    if evidence is None:
        return Finding(name="evidence", passed=True,
                       detail=f"{len(paths)} path(s) cited as where it looked")
    unseen = evidence.content_unseen(paths)
    if len(unseen) == len(paths):
        return Finding(name="evidence", passed=False,
                       detail=f"none of the cited paths was opened or matched: {list(paths)}")
    return Finding(name="evidence", passed=True,
                   detail=f"{len(paths) - len(unseen)} of {len(paths)} cited path(s) "
                          "were opened or matched")


def check_answer(task: Task, artifact: Artifact | Mapping[str, Any] | None, *,
                 evidence: ReadEvidence | None = None) -> Verdict:
    """Judge one answer against one key.

    Pure by design: no filesystem, no clock, no model. The artifact validator
    decides whether the cited paths exist; this decides whether the answer said
    the thing the key is about. Keeping them apart is what lets a run be scored
    again later, from a record, on another machine.
    """
    if artifact is None:
        return Verdict(passed=False, findings=[Finding(
            name="produced", passed=False, detail="no structured artifact was returned")])

    data: Mapping[str, Any] = artifact.model_dump() if isinstance(artifact, Artifact) else artifact
    summary = data.get("summary")
    text = summary if isinstance(summary, str) else ""
    raw_paths = data.get("files_touched")
    paths = [p for p in raw_paths if isinstance(p, str)] if isinstance(raw_paths, list) else []
    key = task.key

    findings: list[Finding] = [Finding(name="produced", passed=True,
                                       detail="structured artifact returned")]

    uncited = [name for name in key.files
               if not any(cites(cited, name) for cited in paths)]
    findings.append(Finding(
        name="cited", passed=not uncited,
        detail=f"not cited: {uncited}" if uncited else f"{len(key.files)} required paths cited"))

    absent = [wanted for wanted in key.contains if not mentions(text, wanted)]
    findings.append(Finding(
        name="contains", passed=not absent,
        detail=f"missing: {absent}" if absent else f"{len(key.contains)} required strings present"))

    if key.any_of:
        found = any(mentions(text, alternative) for alternative in key.any_of)
        findings.append(Finding(
            name="any_of", passed=found,
            detail="one alternative present" if found else f"none of: {key.any_of}"))

    if key.forbid:
        hits = [wanted for wanted in key.forbid if mentions(text, wanted)]
        findings.append(Finding(
            name="forbid", passed=not hits,
            detail=f"the answer contains: {hits}" if hits else "nothing forbidden"))

    if key.abstain:
        said = any(mentions(text, negation) for negation in NEGATIONS)
        findings.append(Finding(
            name="abstains", passed=said,
            detail="says there is none" if said
            else "no explicit negation: the answer does not say there is none"))
        # A key can name the files a positive answer has to cite, and an
        # abstention has no such file to name. So the evidence is required here:
        # "there is none" with nothing cited is a guess, and with the run's own
        # evidence the citation has to be a file the run was shown.
        findings.append(_evidence_finding(paths, evidence))

    return Verdict.of(findings)


def _sources(root: Path, files: Sequence[str]) -> dict[str, str]:
    """The text of every cited file that exists, keyed by the path the key wrote."""
    texts: dict[str, str] = {}
    for name in files:
        path = root / name
        if path.is_file():
            texts[name] = path.read_text(encoding="utf-8", errors="replace")
    return texts


def lint_key(task: Task, root: Path) -> list[Finding]:
    """Every way this key is wrong for the repository at root.

    The key is the ground truth, so it gets the treatment an artifact gets: a
    deterministic check against the filesystem rather than the confidence of a
    reviewer. The two failures that matter most are the ones that make a
    measurement meaningless - a required string that appears in no cited file,
    which nothing can satisfy, and a key that requires nothing, which everything
    satisfies.
    """
    key = task.key
    findings: list[Finding] = []

    named = ID_PATTERN.fullmatch(task.id) is not None
    findings.append(Finding(
        name="id", passed=named,
        detail="lowercase words joined by dashes" if named
        else f"{task.id!r} must be lowercase words joined by dashes"))

    outside = [name for name in key.files
               if Path(name).is_absolute() or ".." in Path(name).parts]
    findings.append(Finding(
        name="paths_relative", passed=not outside,
        detail=f"not repo-relative: {outside}" if outside
        else f"{len(key.files)} paths are repo-relative"))

    missing = [name for name in key.files if not (root / name).is_file()]
    findings.append(Finding(
        name="files_exist", passed=not missing,
        detail=f"not found under {root}: {missing}" if missing
        else f"{len(key.files)} paths exist"))

    blank = [wanted for wanted in (*key.contains, *key.any_of, *key.forbid)
             if not normalise(wanted)]
    findings.append(Finding(
        name="strings_nonempty", passed=not blank,
        detail=f"{len(blank)} blank strings" if blank else "no blank strings"))

    checks = bool(key.files or key.contains or key.any_of or key.forbid or key.abstain)
    findings.append(Finding(
        name="checks_something", passed=checks,
        detail="the key can fail an answer" if checks
        else "nothing is required, so every answer passes"))

    clash = [wanted for wanted in key.forbid
             if any(mentions(wanted, required) for required in (*key.contains, *key.any_of))]
    findings.append(Finding(
        name="consistent", passed=not clash,
        detail=f"both required and forbidden: {clash}" if clash
        else "nothing is both required and forbidden"))

    sources = _sources(root, key.files)
    ungrounded = [wanted for wanted in key.contains
                  if not grounded(sources.values(), [wanted])]
    if key.any_of and not grounded(sources.values(), key.any_of):
        ungrounded.append(f"none of {key.any_of}")
    findings.append(Finding(
        name="grounded", passed=not ungrounded,
        detail=f"in no cited file: {ungrounded}" if ungrounded
        else "every required string appears in a cited file"))
    return findings


def lint_tasks(tasks: Sequence[Task], root: Path) -> Verdict:
    """Every key against the repository, and the rules that hold across keys."""
    findings: list[Finding] = []
    for task in tasks:
        for finding in lint_key(task, root):
            findings.append(finding.model_copy(update={"name": f"{task.id}: {finding.name}"}))

    ids = Counter(task.id for task in tasks)
    repeated = sorted(name for name, count in ids.items() if count > 1)
    findings.append(Finding(
        name="ids_unique", passed=not repeated,
        detail=f"repeated: {repeated}" if repeated else f"{len(ids)} ids are unique"))

    asked = Counter(task.question.strip().lower() for task in tasks)
    twice = sorted(question for question, count in asked.items() if count > 1)
    findings.append(Finding(
        name="questions_unique", passed=not twice,
        detail=f"asked twice: {twice}" if twice else f"{len(asked)} questions are distinct"))

    findings.append(Finding(
        name="not_empty", passed=bool(tasks),
        detail=f"{len(tasks)} tasks" if tasks else "the set has no tasks"))
    return Verdict.of(findings)
