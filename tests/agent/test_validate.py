"""The validator: what an artifact must show before it is accepted.

The model proposes and the validator decides. A path that does not exist, one
outside the root, or one the run never opened fails the verdict; a listing or a
search match is evidence for the files it shows, and a read that failed is not.
"""

from __future__ import annotations

from pathlib import Path

from istari.agent.schema import Artifact, ToolResultStep
from istari.agent.validate import validate_artifact


def test_validator_rejects_a_hallucinated_path(tmp_path: Path) -> None:
    artifact = Artifact(summary="x", files_touched=["nope.py"], risks=[], confidence=0.5)

    verdict = validate_artifact(artifact, tmp_path, steps=[])

    assert not verdict.passed
    assert verdict.failed_names == ("files_exist", "cited_were_read")


def test_validator_rejects_a_path_outside_the_root(tmp_path: Path) -> None:
    artifact = Artifact(summary="x", files_touched=["../../etc/passwd"], risks=[], confidence=0.5)

    verdict = validate_artifact(artifact, tmp_path, steps=[])

    assert not verdict.passed
    assert any(f.name == "paths_inside_root" and not f.passed for f in verdict.findings)


def test_validator_accepts_a_real_path_the_run_opened(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("x", encoding="utf-8")
    artifact = Artifact(summary="x", files_touched=["a.py"], risks=[], confidence=0.5)
    steps = [ToolResultStep(name="read_file", content='{"ok":true,"path":"a.py"}',
                            paths=["a.py"])]

    assert validate_artifact(artifact, tmp_path, steps=steps).passed


def test_a_real_path_the_run_never_opened_fails_the_verdict(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("x", encoding="utf-8")
    artifact = Artifact(summary="x", files_touched=["a.py"], risks=[], confidence=0.5)

    verdict = validate_artifact(artifact, tmp_path, steps=[])

    assert verdict.failed_names == ("cited_were_read",), "the file exists; the run never opened it"
    assert "a.py" in next(f.detail for f in verdict.findings if f.name == "cited_were_read")


def test_a_listing_and_a_search_match_are_evidence_for_the_files_they_show(
        tmp_path: Path) -> None:
    (tmp_path / "pkg").mkdir()
    for name in ("a.py", "b.py"):
        (tmp_path / "pkg" / name).write_text("x", encoding="utf-8")
    artifact = Artifact(summary="x", files_touched=["pkg/a.py", "pkg/b.py"], risks=[],
                        confidence=0.5)
    steps = [ToolResultStep(name="list_dir", content="{}", paths=["pkg"]),
             ToolResultStep(name="search", content="{}", paths=["pkg/b.py"])]

    assert validate_artifact(artifact, tmp_path, steps=steps).passed


def test_a_read_that_failed_is_not_evidence(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("x", encoding="utf-8")
    artifact = Artifact(summary="x", files_touched=["a.py"], risks=[], confidence=0.5)
    steps = [ToolResultStep(name="read_file", content='{"ok":false,"error":"not a file"}')]

    verdict = validate_artifact(artifact, tmp_path, steps=steps)

    assert verdict.failed_names == ("cited_were_read",)


def test_validator_reports_a_missing_artifact(tmp_path: Path) -> None:
    verdict = validate_artifact(None, tmp_path, steps=[])

    assert not verdict.passed
    assert verdict.findings[0].name == "produced"


def test_validator_rejects_a_directory_cited_as_read(tmp_path: Path) -> None:
    (tmp_path / "pkg").mkdir()
    artifact = Artifact(summary="x", files_touched=["pkg", ".", ""], risks=[], confidence=0.5)
    steps = [ToolResultStep(name="list_dir", content="{}", paths=["."])]

    verdict = validate_artifact(artifact, tmp_path, steps=steps)

    assert verdict.failed_names == ("files_exist",), (
        "a directory is not a path anyone read, and '.' and '' are the root")
    detail = next(f.detail for f in verdict.findings if f.name == "files_exist")
    assert "not a file: ['pkg', '.', '']" in detail

