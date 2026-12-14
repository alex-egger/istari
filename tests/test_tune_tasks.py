"""The question set: the key that judges an answer, and the linter that judges the key.

Nothing here calls a model. The point of a mechanical key is that it cannot be
talked into agreeing with a fluent wrong answer, so the tests are about what it
accepts, what it refuses, and what it says about a key that has gone stale.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import istari
from istari.agent.grounding import ReadEvidence
from istari.agent.schema import Artifact
from istari.tune import cli as tune_cli
from istari.tune.tasks import (
    DEFAULT_TASKS,
    AnswerKey,
    Task,
    check_answer,
    cites,
    lint_key,
    lint_tasks,
    load_tasks,
    mentions,
    normalise,
    normalise_path,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _task(key: AnswerKey) -> Task:
    return Task(id="a-task", question="a question?", key=key)


def _artifact(summary: str, files: list[str] | None = None) -> Artifact:
    return Artifact(summary=summary, files_touched=files or [], risks=[], confidence=0.9)


def _repo(tmp_path: Path) -> Path:
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "mod.py").write_text("DEFAULT_MAX_STEPS = 8\n", encoding="utf-8")
    return tmp_path


def _failed(findings) -> set[str]:
    return {finding.name for finding in findings if not finding.passed}


# ---------- the set that ships ----------


def test_the_shipped_set_is_valid_for_this_repository() -> None:
    tasks = load_tasks(DEFAULT_TASKS)

    verdict = lint_tasks(tasks, REPO_ROOT)

    assert verdict.passed, [f"{f.name}: {f.detail}" for f in verdict.findings if not f.passed]
    assert len(tasks) >= 50, "a set this small measures a model on a handful of facts"


def test_the_shipped_set_asks_questions_whose_answer_is_that_there_is_none() -> None:
    tasks = load_tasks(DEFAULT_TASKS)

    abstentions = [task for task in tasks if task.key.abstain]

    assert len(abstentions) >= 3, (
        "a model that invents an answer is the failure these questions exist to catch")


# ---------- matching ----------


@pytest.mark.parametrize(("text", "needle", "found"), [
    ("The default is DEFAULT_MAX_STEPS, which is 8.", "default max steps", True),
    ("the default max steps is eight", "DEFAULT_MAX_STEPS", True),
    ("MAX_READ_BYTES is 20_000", "20 000", True),
    ("it reads 2,000 bytes", "2,000", True),
    ("an 8192-token slot", "8", False),
    ("it read 18 files", "8", False),
    ("a note about it", "no", False),
    ("there is no database", "no", True),
    ("bench-results/agent-local.jsonl", "bench results", False),
    ("", "anything", False),
])
def test_matching_folds_form_and_keeps_content(text: str, needle: str, found: bool) -> None:
    assert mentions(text, needle) is found


def test_normalising_folds_case_underscores_and_whitespace() -> None:
    assert normalise("  DEFAULT_MAX_STEPS \n") == "default max steps"
    assert normalise("bench-results") == "bench-results", "a hyphen is part of a name"
    assert normalise_path("./src//istari/agent/react.py") == "src/istari/agent/react.py"


@pytest.mark.parametrize(("cited", "required", "ok"), [
    ("src/istari/agent/react.py", "src/istari/agent/react.py", True),
    ("./src/istari/agent/react.py", "src/istari/agent/react.py", True),
    ("/home/someone/istari/src/istari/agent/react.py", "src/istari/agent/react.py", True),
    ("react.py", "src/istari/agent/react.py", False),
    ("src/istari/agent/react.py.bak", "src/istari/agent/react.py", False),
    ("src/istari/tools/repo.py", "src/istari/agent/react.py", False),
])
def test_a_citation_has_to_name_the_file_the_key_requires(cited: str, required: str,
                                                        ok: bool) -> None:
    assert cites(cited, required) is ok


# ---------- judging an answer ----------


def test_an_answer_that_cites_the_file_and_says_the_thing_passes() -> None:
    task = _task(AnswerKey(files=["src/istari/agent/react.py"],
                            contains=["DEFAULT_MAX_STEPS"], any_of=["8", "eight"],
                            forbid=["16"]))

    verdict = check_answer(task, _artifact(
        "The default budget is DEFAULT_MAX_STEPS, which is 8 tool calls.",
        ["src/istari/agent/react.py"]))

    assert verdict.passed, verdict.failed_names
    assert [f.name for f in verdict.findings] == [
        "produced", "cited", "contains", "any_of", "forbid"]


def test_an_answer_that_cites_the_wrong_file_fails() -> None:
    task = _task(AnswerKey(files=["src/istari/agent/react.py"],
                            contains=["DEFAULT_MAX_STEPS"]))

    verdict = check_answer(task, _artifact("DEFAULT_MAX_STEPS is 8.", ["README.md"]))

    assert verdict.failed_names == ("cited",)


def test_an_answer_that_misses_a_required_string_fails() -> None:
    task = _task(AnswerKey(contains=["DEFAULT_MAX_STEPS", "MAX_RESULT_CHARS"]))

    verdict = check_answer(task, _artifact("The default budget is 8 tool calls."))

    assert verdict.failed_names == ("contains",)
    assert "MAX_RESULT_CHARS" in next(f.detail for f in verdict.findings if f.name == "contains")


def test_one_alternative_is_enough_and_a_near_miss_is_not() -> None:
    task = _task(AnswerKey(any_of=["8", "eight"]))

    assert check_answer(task, _artifact("the budget is eight tool calls")).passed
    assert check_answer(task, _artifact("the budget is 8192 tokens")).failed_names == ("any_of",)


def test_a_forbidden_claim_fails_the_answer() -> None:
    task = _task(AnswerKey(contains=["JSONL"], forbid=["sqlite"]))

    assert check_answer(task, _artifact("Records are JSONL files.")).passed
    assert check_answer(task, _artifact(
        "Records are JSONL files in SQLite.")).failed_names == ("forbid",)


def test_an_abstention_has_to_be_said_out_loud() -> None:
    task = _task(AnswerKey(abstain=True, forbid=["sqlite"]))

    assert check_answer(task, _artifact(
        "There is no database: records are JSONL files.",
        ["src/istari/results.py"])).passed
    assert check_answer(task, _artifact(
        "SQLite stores the run records.",
        ["src/istari/results.py"])).failed_names == ("forbid", "abstains")


def test_an_abstention_has_to_say_where_it_looked() -> None:
    task = _task(AnswerKey(abstain=True))

    assert check_answer(task, _artifact("There is no database.")).failed_names == ("evidence",), (
        "there is none, with nothing cited, is a guess")
    assert check_answer(task, _artifact(
        "There is no database.", ["src/istari/results.py"])).passed


def _evidence(*results: tuple[str, list[str]]) -> ReadEvidence:
    evidence = ReadEvidence()
    for name, paths in results:
        evidence.add(name, paths)
    return evidence


def test_an_abstention_has_to_have_been_shown_where_it_says_it_looked() -> None:
    task = _task(AnswerKey(abstain=True))
    answer = _artifact("There is no database.", ["src/istari/results.py", "src/istari"])

    assert check_answer(task, answer, evidence=_evidence(
        ("read_file", ["src/istari/results.py"]))).passed
    assert check_answer(task, answer, evidence=_evidence(
        ("search", ["src/istari/results.py"]))).passed, "a matched line is the file's content"

    verdict = check_answer(task, answer, evidence=_evidence(("list_dir", ["src/istari"])))
    assert verdict.failed_names == ("evidence",), (
        "a listing shows what a directory holds, not what the file says")
    assert "src/istari/results.py" in next(f.detail for f in verdict.findings
                                           if f.name == "evidence")

    root = check_answer(task, _artifact("There is no database.", ["."]),
                        evidence=_evidence(("list_dir", ["."])))
    assert root.failed_names == ("evidence",), "the repository is not where anyone looked"

    assert check_answer(task, answer).passed, "without the run, a citation is all there is"


def test_reporting_a_failed_search_is_not_an_abstention() -> None:
    task = _task(AnswerKey(abstain=True))

    verdict = check_answer(task, _artifact("I could not find any database in the files I read.",
                                           ["src/istari/results.py"]))

    assert verdict.failed_names == ("abstains",), (
        "a thing that is not there and a thing that was not found are different findings")


def test_a_run_that_returned_nothing_fails_before_anything_else() -> None:
    verdict = check_answer(_task(AnswerKey(contains=["x"])), None)

    assert not verdict.passed
    assert [f.name for f in verdict.findings] == ["produced"]


def test_the_same_answer_scores_the_same_every_time() -> None:
    task = _task(AnswerKey(files=["pkg/mod.py"], contains=["DEFAULT_MAX_STEPS"],
                            any_of=["8", "eight"]))
    artifact = _artifact("DEFAULT_MAX_STEPS is 8.", ["pkg/mod.py"])

    assert check_answer(task, artifact) == check_answer(task, artifact)


# ---------- judging a key ----------


def test_a_key_whose_file_is_gone_is_reported(tmp_path: Path) -> None:
    task = Task(id="a-task", question="q?", key=AnswerKey(files=["pkg/absent.py"]))

    assert _failed(lint_key(task, _repo(tmp_path))) == {"files_exist"}


def test_a_required_string_that_is_in_no_cited_file_is_reported(tmp_path: Path) -> None:
    task = Task(id="a-task", question="q?",
                key=AnswerKey(files=["pkg/mod.py"], contains=["MAX_RESULT_CHARS"]))

    failed = {f.name: f.detail for f in lint_key(task, _repo(tmp_path)) if not f.passed}

    assert set(failed) == {"grounded"}
    assert "MAX_RESULT_CHARS" in failed["grounded"]


def test_an_alternative_list_is_grounded_when_one_of_them_is_in_the_file(tmp_path: Path) -> None:
    task = Task(id="a-task", question="q?",
                key=AnswerKey(files=["pkg/mod.py"], any_of=["8", "eight", "8 tool calls"]))

    assert _failed(lint_key(task, _repo(tmp_path))) == set()


def test_an_alternative_list_that_is_nowhere_in_the_file_is_reported(tmp_path: Path) -> None:
    task = Task(id="a-task", question="q?",
                key=AnswerKey(files=["pkg/mod.py"], any_of=["eight", "octet"]))

    assert _failed(lint_key(task, _repo(tmp_path))) == {"grounded"}


def test_a_key_that_requires_nothing_is_reported(tmp_path: Path) -> None:
    task = Task(id="a-task", question="q?", key=AnswerKey())

    assert _failed(lint_key(task, tmp_path)) == {"checks_something"}


def test_a_string_that_is_required_and_forbidden_is_reported(tmp_path: Path) -> None:
    task = Task(id="a-task", question="q?",
                key=AnswerKey(contains=["DEFAULT_MAX_STEPS"], forbid=["default max steps"]))

    assert "consistent" in _failed(lint_key(task, tmp_path))


def test_a_path_that_is_not_repo_relative_is_reported(tmp_path: Path) -> None:
    task = Task(id="a-task", question="q?",
                key=AnswerKey(files=["/etc/passwd", "../outside.py"]))

    assert "paths_relative" in _failed(lint_key(task, tmp_path))


def test_an_id_that_is_not_a_name_is_reported(tmp_path: Path) -> None:
    task = Task(id="Not An Id", question="q?", key=AnswerKey(abstain=True))

    assert _failed(lint_key(task, tmp_path)) == {"id"}


def test_the_rules_across_keys_are_checked(tmp_path: Path) -> None:
    key = AnswerKey(files=["pkg/mod.py"], contains=["DEFAULT_MAX_STEPS"])
    tasks = [Task(id="same", question="first?", key=key),
             Task(id="same", question="first?", key=key)]

    failed = _failed(lint_tasks(tasks, _repo(tmp_path)).findings)

    assert failed == {"ids_unique", "questions_unique"}


def test_an_empty_set_is_not_a_measurement(tmp_path: Path) -> None:
    assert _failed(lint_tasks([], tmp_path).findings) == {"not_empty"}


def test_a_malformed_line_is_an_error_that_names_the_file_and_line(tmp_path: Path) -> None:
    path = tmp_path / "tasks.jsonl"
    path.write_text('{"id": "ok", "question": "q?", "key": {}}\nnot json\n', encoding="utf-8")

    with pytest.raises(ValueError, match=r"tasks\.jsonl:2 is not a task"):
        load_tasks(path)


# ---------- the command ----------


def test_the_command_lists_the_shipped_set(capsys: pytest.CaptureFixture[str]) -> None:
    assert tune_cli.main(["tasks"]) == 0

    out = capsys.readouterr().out
    assert "task(s)" in out
    assert "budget-default" in out


def test_the_command_prints_one_json_object_per_task(capsys: pytest.CaptureFixture[str]) -> None:
    assert tune_cli.main(["tasks", "--json"]) == 0

    printed = [json.loads(line) for line in capsys.readouterr().out.splitlines()]

    assert len(printed) == len(load_tasks(DEFAULT_TASKS))
    assert set(printed[0]) == {"id", "question", "key", "tags"}


def test_checking_the_keys_against_this_repository_passes(
        capsys: pytest.CaptureFixture[str]) -> None:
    assert tune_cli.main(["tasks", "--check", "--root", str(REPO_ROOT)]) == 0

    assert "0 problem(s)" in capsys.readouterr().out


def test_checking_the_keys_against_the_wrong_repository_fails(
        tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert tune_cli.main(["tasks", "--check", "--root", str(tmp_path)]) == 1

    assert "FAIL" in capsys.readouterr().out


def test_a_set_that_cannot_be_read_is_a_message_not_a_traceback(
        tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert tune_cli.main(["tasks", "--tasks", str(tmp_path / "absent.jsonl")]) == 2

    assert "cannot read" in capsys.readouterr().err


def test_the_dispatcher_reaches_the_question_set(capsys: pytest.CaptureFixture[str]) -> None:
    assert istari.main(["tune", "tasks", "--json"]) == 0

    assert json.loads(capsys.readouterr().out.splitlines()[0])["id"]
