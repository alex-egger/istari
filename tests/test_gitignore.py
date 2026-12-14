"""The .gitignore is part of the contract, not a convenience.

A run record carries the contents of the files an agent read, and .env.toml
carries a key, so both must be ignored. The weights manifest and the bench cells
are the opposite: they are the evidence behind the published numbers and have to
stay committable.

Checked with git itself, against the real .gitignore, in a throwaway repository -
so the rules are read the way git reads them rather than the way a glob would.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from istari.bench.models import REPO_ROOT

GITIGNORE = REPO_ROOT / ".gitignore"

MUST_BE_IGNORED = (
    ".env.toml",
    ".env",
    "weights/occ-4b/OCC-4B-Q4_K_M.gguf",
    ".worktrees/builder-20261210-132439",
    "bench-results/agent-local-occ-4b.jsonl",
    "bench-results/build-local-occ-4b.jsonl",
    "bench-results/build-journal-builder-20261210-132439.jsonl",
    "bench-results/swarm-local-occ-4b.jsonl",
    "bench-results/swarm-journal-20261210-135759.jsonl",
    "bench-results/eval-local-occ-4b.jsonl",
    "bench-results/occ-4b-np4.server.log",
    "bench-results/trajectories/agent-20261211-120000-a1b2c3.jsonl",
)

MUST_BE_TRACKABLE = (
    "weights/manifest.json",
    "bench-results/occ-4b.jsonl",
    "bench-results/verify-occ-4b-np4.json",
    ".env.example",
)


@pytest.fixture(scope="module")
def repo(tmp_path_factory: pytest.TempPathFactory) -> Path:
    if not GITIGNORE.is_file():
        pytest.skip("no .gitignore in this checkout")
    root = tmp_path_factory.mktemp("ignore")
    (root / ".gitignore").write_text(GITIGNORE.read_text(encoding="utf-8"), encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=str(root), check=True)
    return root


def _ignored(repo: Path, path: str) -> bool:
    result = subprocess.run(["git", "check-ignore", "-q", path], cwd=str(repo), check=False)
    return result.returncode == 0


@pytest.mark.parametrize("path", MUST_BE_IGNORED)
def test_secrets_and_run_records_are_ignored(repo: Path, path: str) -> None:
    assert _ignored(repo, path), f"{path} carries a key or file contents and must be ignored"


@pytest.mark.parametrize("path", MUST_BE_TRACKABLE)
def test_evidence_stays_committable(repo: Path, path: str) -> None:
    assert not _ignored(repo, path), f"{path} is provenance and must stay trackable"
