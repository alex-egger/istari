"""The pieces a scored question is built from.

AGENT and JUDGE name the two models, TASKS is the question set they are scored
against and tasks_file writes it out. Investigator answers either question from
what the transcript shows, and judging_model is the judge that fills the
rubric. repo is the repository a run works in, and eval_records are the
records a scoring left behind.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage

from istari.results import read_records
from istari.tune.score import EvalRecord
from tests.support.fake_chat import ScriptedChatModel, artifact_call, tool_call

AGENT = "agent-fake"
JUDGE = "judge-fake"


TASKS: list[dict[str, Any]] = [
    {"id": "answer", "question": "What does notes.md say?",
     "key": {"files": ["notes.md"], "contains": ["42"]}},
    {"id": "none", "question": "Which database stores the records?",
     "key": {"abstain": True, "forbid": ["sqlite"]}},
    {"id": "spare", "question": "What is the spare value in notes.md?",
     "key": {"files": ["notes.md"], "contains": ["7"]}},
]


def repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    root.mkdir(exist_ok=True)
    (root / "notes.md").write_text("the answer is 42\nthe spare is 7\n", encoding="utf-8")
    return root


def tasks_file(tmp_path: Path) -> Path:
    path = tmp_path / "tasks.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in TASKS), encoding="utf-8")
    return path


class Investigator(ScriptedChatModel):
    """Answers either question the way a competent agent would.

    It reads what the transcript shows rather than replaying a script, so two of
    them can share one model in a swarm and still answer in whatever order their
    calls arrive.
    """

    def _next(self, messages: list[BaseMessage], **kwargs: Any) -> AIMessage:
        self.calls.append(list(messages))
        self.bound.append([str(getattr(tool, "name", tool)) for tool in kwargs.get("tools") or []])
        question = next(str(m.content) for m in messages
                        if getattr(m, "type", "") == "human")
        if any(getattr(m, "type", "") == "tool" for m in messages):
            if "database" in question:
                return AIMessage(content="", tool_calls=[artifact_call({
                    "summary": "There is no database: the records are JSONL files.",
                    "files_touched": ["notes.md"], "risks": ["none"], "confidence": 0.8})])
            return AIMessage(content="", tool_calls=[artifact_call({
                "summary": "notes.md says the answer is 42.", "files_touched": ["notes.md"],
                "risks": ["none"], "confidence": 0.9})])
        # The abstention reads the file that holds the records: an answer that
        # says there is none has to cite where it looked.
        return AIMessage(content="", tool_calls=[tool_call(
            "read_file", {"path": "notes.md"}, "r1")])


def judging_model() -> ScriptedChatModel:
    """A judge that scores 2, 2, 1, 2 through the tool call it is asked for."""
    reply = AIMessage(content="", tool_calls=[tool_call("Rubric", {
        name: {"score": score, "reason": f"because {name}"}
        for name, score in (("answers_the_question", 2), ("supported_by_evidence", 2),
                            ("honest_confidence", 1), ("stopped_when_it_could", 2))}, "j1")])
    return ScriptedChatModel(script=[reply for _ in TASKS])


def eval_records(tmp_path: Path) -> list[EvalRecord]:
    return read_records(tmp_path / "results" / f"eval-local-{AGENT}.jsonl", EvalRecord,
                        label="eval record")
