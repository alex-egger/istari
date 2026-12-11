"""Rank models for this machine: gate verdict, measured throughput, memory.

The three inputs are independent and none is sufficient alone. A model that
fails the gate is unusable however fast it is. A model that is fast but needs
23 GB cannot run beside anything else. A model that is fast and small but
measured on a throttled cell was measured on a machine that was not itself.

Cells are deduplicated to the newest row per (model, slots, concurrency), so a
results directory holding several generations of the same sweep still ranks
from the latest measurement rather than from whichever file sorts first.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from . import fit as fit_mod


@dataclass(frozen=True, slots=True)
class Row:
    model: str
    verdict: str
    out_tok_s: float
    concurrency: int
    slots: int
    ttft_p50_s: float
    req_per_min: float
    rss_measured_gb: float
    rss_predicted_gb: float | None
    weights_gb: float | None
    kv_gb: float | None
    overhead_measured_gb: float | None
    tok_s_per_gb: float
    produces_content: bool = True
    notes: tuple[str, ...] = ()


CELL_MARKERS: Final[frozenset[str]] = frozenset(
    {"output_tok_s", "completed_per_min", "ttft_p50_s", "wall_s", "requests"}
)


def _parse(line: str) -> dict | None:
    """The line as a JSON object, or None when it is not one."""
    try:
        obj = json.loads(line)
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def _is_cell(obj: object) -> bool:
    """True for a throughput cell, as run_cell and run_topology write them.

    Both shapes carry a model and the rates that were measured. A run record
    carries a model and no measurement; a journal entry carries neither.
    """
    return (isinstance(obj, dict) and "model" in obj
            and any(key in obj for key in CELL_MARKERS))


def load_cells(results: Path) -> list[dict]:
    """Every throughput cell in the results directory, tagged with its file.

    The directory is shared: agent, build and swarm runs write their records and
    their journals next to the benchmark cells. A journal entry has no model and
    no measurement, and reading one as a cell raised KeyError in rank(); a run
    record has a model and no measurement, and quietly inflated a model's cell
    count. So a file counts as benchmark output only when it holds at least one
    line that looks like a cell - anything else is skipped whole, and a file that
    does hold cells must parse completely, so a damaged measurement stays loud
    instead of vanishing from the ranking.
    """
    cells: list[dict] = []
    for path in sorted(results.glob("*.jsonl")):
        lines = [line.strip() for line in path.read_text().splitlines() if line.strip()]
        parsed = [_parse(line) for line in lines]
        if not any(_is_cell(obj) for obj in parsed):
            continue
        for number, obj in enumerate(parsed, start=1):
            if obj is None:
                raise ValueError(f"{path.name}:{number} is not a JSON object, "
                                 f"in a file that holds cells")
            if _is_cell(obj):
                obj["source"] = path.name
                cells.append(obj)
    return cells


def dedupe_newest(cells: list[dict]) -> list[dict]:
    """One row per (model, slots, concurrency): the most recent."""
    newest: dict[tuple, dict] = {}
    for cell in cells:
        key = (cell.get("model"), cell.get("slots"), cell.get("concurrency"))
        current = newest.get(key)
        if current is None or cell.get("at", 0) >= current.get("at", 0):
            newest[key] = cell
    return list(newest.values())


def load_verdicts(results: Path) -> dict[str, dict]:
    """Newest gate result per model.

    Only the -np tagged files are read. The untagged verify-<model>.json files
    predate config-scoped verdicts and would otherwise be indistinguishable
    from current ones.
    """
    out: dict[str, dict] = {}
    for path in results.glob("verify-*-np*.json"):
        data = json.loads(path.read_text())
        key = data["model"]
        if key not in out or data.get("at", 0) > out[key].get("at", 0):
            out[key] = data
    return out


def best_cell(cells: list[dict]) -> dict | None:
    return max(cells, key=lambda c: c.get("output_tok_s", 0.0), default=None)


def rank(results: Path, hw: fit_mod.Hardware | None = None,
         paths: dict[str, Path] | None = None, ctx_per_slot: int = 4096) -> list[Row]:
    cells = dedupe_newest(load_cells(results))
    verdicts = load_verdicts(results)
    by_model: dict[str, list[dict]] = {}
    for cell in cells:
        by_model.setdefault(cell["model"], []).append(cell)

    rows: list[Row] = []
    for model in sorted(set(by_model) | set(verdicts)):
        model_cells = by_model.get(model, [])
        best = best_cell(model_cells)
        notes: list[str] = []
        throttled = [c for c in model_cells if c.get("telemetry", {}).get("throttled")]
        if throttled:
            notes.append(f"{len(throttled)}/{len(model_cells)} cells flagged throttled")
        if best is None:
            notes.append("no throughput cells")

        plan = None
        path = (paths or {}).get(model)
        if hw is not None and path is not None:
            try:
                plan = fit_mod.plan_for(model, path, hw, ctx_per_slot=ctx_per_slot)
            except (ValueError, OSError) as exc:
                notes.append(f"no memory estimate: {exc}")

        rss = float(best.get("server_rss_gb", 0.0)) if best else 0.0
        out_tok_s = float(best.get("output_tok_s", 0.0)) if best else 0.0
        # Older cells predate these fields; assume content rather than
        # silently disqualifying a model on the strength of a missing key.
        produces_content = bool(best.get("content_requests", 1)) if best else False
        if best and not produces_content:
            notes.append("no content deltas: this cell measured reasoning, not the artifact")
        if best is not None:
            truncated = best.get("truncated_requests")
            if truncated:
                notes.append(f"{truncated}/{best['requests']} requests hit max_tokens")

        overhead = None
        if plan is not None and rss:
            overhead = round(rss - plan.weights_gb - plan.kv_gb, 2)
        rows.append(Row(
            model=model,
            verdict=verdicts.get(model, {}).get("verdict", "unknown"),
            out_tok_s=out_tok_s,
            concurrency=int(best.get("concurrency", 0)) if best else 0,
            slots=int(best.get("slots", 0)) if best else 0,
            ttft_p50_s=float(best.get("ttft_p50_s", 0.0)) if best else 0.0,
            req_per_min=float(best.get("completed_per_min", 0.0)) if best else 0.0,
            rss_measured_gb=rss,
            rss_predicted_gb=plan.rss_estimate_gb if plan else None,
            weights_gb=plan.weights_gb if plan else None,
            kv_gb=plan.kv_gb if plan else None,
            overhead_measured_gb=overhead,
            tok_s_per_gb=round(out_tok_s / rss, 2) if rss else 0.0,
            produces_content=produces_content,
            notes=tuple(notes),
        ))

    # Gate-passing models first, then by throughput. A fast model that cannot
    # call a tool is not a candidate for anything.
    rows.sort(key=lambda r: (r.verdict != "pass", -r.out_tok_s))
    return rows


def recommend(rows: list[Row]) -> list[str]:
    # A model that passed the gate but emitted no content in the throughput
    # workload has not been measured at all, and must not be recommended.
    usable = [r for r in rows
              if r.verdict == "pass" and r.produces_content and r.out_tok_s > 0]
    lines: list[str] = []
    if usable:
        fastest = max(usable, key=lambda r: r.out_tok_s)
        densest = max(usable, key=lambda r: r.tok_s_per_gb)
        lines.append(f"fastest usable: {fastest.model} at {fastest.out_tok_s:.1f} out tok/s")
        if densest.model != fastest.model:
            lines.append(f"most throughput per GB: {densest.model} "
                         f"({densest.tok_s_per_gb:.1f} tok/s per GB)")
    else:
        lines.append("no model has both a passing gate and a throughput measurement")
    for row in rows:
        if row.verdict == "fail":
            lines.append(f"reject: {row.model} fails the tool-calling gate")
        elif row.verdict == "unknown":
            lines.append(f"unverified: {row.model} has no current gate result")
        elif row.verdict == "inconclusive":
            lines.append(f"inconclusive: {row.model} needs a re-run, not a decision")
    return lines


def format_table(rows: list[Row]) -> str:
    header = (f"{'model':<18} {'gate':<12} {'out tok/s':>9} {'conc':>4} {'ttft p50':>8} "
              f"{'req/min':>7} {'rss GB':>7} {'pred GB':>7} {'ovh GB':>7} {'tok/s/GB':>8}")
    lines = [header, "-" * len(header)]
    for r in rows:
        pred = f"{r.rss_predicted_gb:.1f}" if r.rss_predicted_gb else "-"
        ovh = f"{r.overhead_measured_gb:.1f}" if r.overhead_measured_gb is not None else "-"
        lines.append(
            f"{r.model:<18} {r.verdict:<12} {r.out_tok_s:>9.1f} {r.concurrency:>4} "
            f"{r.ttft_p50_s:>8.2f} {r.req_per_min:>7.1f} {r.rss_measured_gb:>7.1f} "
            f"{pred:>7} {ovh:>7} {r.tok_s_per_gb:>8.2f}"
        )
        for note in r.notes:
            lines.append(f"    ! {note}")
    return "\n".join(lines)
