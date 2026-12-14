"""Registry of candidate GGUF weights.

Every entry is a repo/file pair confirmed to exist on the Hub. Tool-calling
support is only *claimed* here; it is verified empirically by
`istari.bench.toolcall`, because model cards overstate support and GGUF
chat templates break in ways that are invisible until you send a request.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _anchor_root(module_file: Path) -> Path:
    """The checkout this package belongs to, or the working directory.

    A wheel's files live under site-packages, where walking up from this file
    lands in the interpreter's install tree rather than in a user project. With
    no checkout to anchor to, the working directory is the only meaningful base
    for default paths.
    """
    resolved = module_file.resolve()
    candidate = resolved.parents[3]
    if resolved.parents[2].name == "src" and (candidate / "pyproject.toml").is_file():
        return candidate
    return Path.cwd()


REPO_ROOT = _anchor_root(Path(__file__))
DEFAULT_WEIGHTS_DIR = REPO_ROOT / "weights"
DEFAULT_RESULTS_DIR = REPO_ROOT / "bench-results"


def weights_dir() -> Path:
    """Weights live in $ISTARI_WEIGHTS_DIR, defaulting to <repo>/weights."""
    return Path(os.environ.get("ISTARI_WEIGHTS_DIR", DEFAULT_WEIGHTS_DIR)).expanduser()


def results_dir() -> Path:
    """Bench cells and run records live in $ISTARI_RESULTS_DIR, defaulting to
    <repo>/bench-results.

    A run against another repository still writes its record here unless this is
    set, so an agent reading a private checkout would otherwise leave that
    checkout's file contents in istari's own results directory.
    """
    return Path(os.environ.get("ISTARI_RESULTS_DIR", DEFAULT_RESULTS_DIR)).expanduser()


@dataclass(frozen=True, slots=True)
class ModelSpec:
    key: str
    repo: str
    filename: str
    role: str
    notes: str = ""


MODELS: dict[str, ModelSpec] = {
    "qwen3.5-4b": ModelSpec(
        key="qwen3.5-4b",
        repo="unsloth/Qwen3.5-4B-GGUF",
        filename="Qwen3.5-4B-Q4_K_M.gguf",
        role="worker",
        notes="top independent tool-calling eval score at ~2.6 GB",
    ),
    "occ-4b": ModelSpec(
        key="occ-4b",
        repo="occ-ai/OCC-4B-GGUF",
        filename="OCC-4B-Q4_K_M.gguf",
        role="worker",
        notes="agentic fine-tune on the Qwen3.5-4B arch; multi-turn tool use",
    ),
    "lfm2.5-8b-a1b": ModelSpec(
        key="lfm2.5-8b-a1b",
        repo="LiquidAI/LFM2.5-8B-A1B-GGUF",
        filename="LFM2.5-8B-A1B-Q4_K_M.gguf",
        role="worker",
        notes="MoE with 1.5B active params; 128K context",
    ),
    "qwen3.5-9b": ModelSpec(
        key="qwen3.5-9b",
        repo="unsloth/Qwen3.5-9B-GGUF",
        filename="Qwen3.5-9B-Q4_K_M.gguf",
        role="planner",
        notes="strongest dense model that fits comfortably; BFCL-V4 66.1",
    ),
    "qwen3.6-35b-a3b": ModelSpec(
        key="qwen3.6-35b-a3b",
        repo="unsloth/Qwen3.6-35B-A3B-GGUF",
        filename="Qwen3.6-35B-A3B-UD-Q4_K_M.gguf",
        role="planner",
        notes="MoE with 3B active params at 20.6 GB - the bandwidth bet",
    ),
    "granite-4.2-8b": ModelSpec(
        key="granite-4.2-8b",
        repo="ibm-granite/granite-4.2-8b-GGUF",
        filename="granite-4.2-8b-Q4_K_M.gguf",
        role="worker",
        notes="Apache-2.0, documented native function calling",
    ),
}

LEAN = ("qwen3.5-4b", "occ-4b")
BALANCED = LEAN + ("lfm2.5-8b-a1b", "qwen3.5-9b")
BROAD = BALANCED + ("qwen3.6-35b-a3b", "granite-4.2-8b")
SETS: dict[str, tuple[str, ...]] = {
    "lean": LEAN,
    "balanced": BALANCED,
    "broad": BROAD,
    "all": tuple(MODELS),
}
