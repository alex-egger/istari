"""The workload: agent-shaped requests, not hello-world prompts.

A long shared charter prefix, a few thousand tokens of prior-step history, and a
schema-constrained JSON artifact as the output. Short prompts measure a workload
we will never run, and would make every model look better than it is.

Two variants isolate the effect of prefix caching: shared_prefix=False gives
every request its own system prompt, so the server's prefix cache can never hit.
The delta between them is the measured argument for keeping the charter anchor
byte-identical in the real context assembler.
"""

from __future__ import annotations

CHARTER = """\
You are an implementation agent working inside an isolated git worktree.

Charter (immutable):
  Build a deterministic validation harness for a small Python library. The
  harness loads a task contract, runs each declared check inside the worktree,
  and emits a verdict record containing the contract hash, the artifact hash,
  the list of check results, and an overall pass or fail.

Non-goals:
  No network access during validation. No new third-party dependencies.
  No changes outside src/ and tests/.

Rules:
  1. Read before you write. Prefer extending an existing helper to adding one.
  2. Every file you touch must still import cleanly and pass the existing suite.
  3. Never weaken a test to make it pass. If a test is wrong, say so explicitly.
  4. Keep diffs small and reviewable. No speculative refactors.
  5. When you are unsure whether a change satisfies the contract, stop and
     report the uncertainty instead of guessing.

Output contract:
  Respond with a single JSON object matching the provided schema, and nothing
  else. files_touched lists repository-relative paths. confidence is your
  honest estimate that the change satisfies the contract.
"""

ARTIFACT_SCHEMA: dict = {
    "type": "json_schema",
    "json_schema": {
        "name": "task_artifact",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "summary": {"type": "string"},
                "files_touched": {"type": "array", "items": {"type": "string"}},
                "risks": {"type": "array", "items": {"type": "string"}},
                "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
            },
            "required": ["summary", "files_touched", "risks", "confidence"],
        },
    },
}

TASKS: list[str] = [
    "Add a --json flag to the CLI that emits machine-readable output.",
    "Fix the off-by-one in the pagination helper and cover it with a test.",
    "Extract the retry logic into a context manager without changing behaviour.",
    "Add type hints to the storage layer and make mypy pass.",
    "Make the config loader tolerate a missing optional section.",
    "Replace the hand-rolled arg parser with argparse, preserving all flags.",
    "Add a timeout to every outbound HTTP call in the client module.",
    "Write a regression test for the worktree cleanup path.",
    "Normalise path handling so the code runs on Windows and Linux.",
    "Remove the dead code in the scheduler and update the callers.",
    "Add structured logging to the merge queue.",
    "Make the cache evict on size as well as age.",
    "Fix the flaky timestamp comparison in the event journal.",
    "Split the monolithic handler into one function per route.",
    "Add a --dry-run flag that prints planned writes without performing them.",
    "Handle the empty-result case in the search tool.",
    "Deduplicate the fixture setup across the test modules.",
    "Make the exporter deterministic by sorting keys before writing.",
    "Add a bounds check to the ring buffer.",
    "Document the environment variables in the README.",
]


def _history(steps: int, seed: int) -> str:
    """Deterministic filler that looks like a real agent transcript."""
    lines = []
    for i in range(steps):
        lines.append(
            f"[step {i}] read src/module_{(i + seed) % 7}.py ({120 + (i * 37) % 400} lines)\n"
            f"[step {i}] observation: no existing helper covers case {seed}-{i}; "
            f"call sites at lines {10 + i * 3} and {44 + i * 5}\n"
            f"[step {i}] decision: extend the existing parser rather than adding a new one"
        )
    return "\n".join(lines)


def build_corpus(n: int = 20, shared_prefix: bool = True, max_tokens: int = 600) -> list[dict]:
    """Agent-shaped requests. shared_prefix=False defeats prefix caching."""
    corpus = []
    for i, task in enumerate(TASKS[:n]):
        system = CHARTER if shared_prefix else CHARTER + f"\n\nCharter variant {i}:\n" + _history(8, i)
        corpus.append(
            {
                "messages": [
                    {"role": "system", "content": system},
                    {
                        "role": "user",
                        "content": f"Task: {task}\n\nPrior steps:\n{_history(40, i)}"
                        "\n\nReturn the artifact JSON.",
                    },
                ],
                "response_format": ARTIFACT_SCHEMA,
                "max_tokens": max_tokens,
            }
        )
    return corpus
