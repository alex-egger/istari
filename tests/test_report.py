"""The ranking: results ingestion, generation handling, and ordering."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from istari.bench import report


def cell(model="m", slots=4, concurrency=4, out=50.0, at=1.0, throttled=False,
         rss=9.0, **extra):
    base = {
        "model": model, "slots": slots, "concurrency": concurrency,
        "output_tok_s": out, "ttft_p50_s": 20.0, "completed_per_min": 3.0,
        "server_rss_gb": rss, "at": at, "requests": 4,
        "telemetry": {"throttled": throttled},
    }
    base.update(extra)
    return base


def write_jsonl(path: Path, cells: list[dict]) -> None:
    path.write_text("".join(json.dumps(c) + "\n" for c in cells))


def write_verdict(results: Path, model: str, verdict: str, at: float, slots: int = 1) -> None:
    (results / f"verify-{model}-np{slots}.json").write_text(
        json.dumps({"model": model, "verdict": verdict, "at": at}))


# ---------- ingestion ----------

def test_load_cells_reads_every_file_and_tags_the_source(tmp_path):
    write_jsonl(tmp_path / "a.jsonl", [cell(model="a")])
    write_jsonl(tmp_path / "b.jsonl", [cell(model="b"), cell(model="b", concurrency=1)])
    cells = report.load_cells(tmp_path)
    assert len(cells) == 3
    assert {c["source"] for c in cells} == {"a.jsonl", "b.jsonl"}


def test_load_cells_tolerates_blank_lines(tmp_path):
    (tmp_path / "a.jsonl").write_text(json.dumps(cell()) + "\n\n\n")
    assert len(report.load_cells(tmp_path)) == 1


def test_dedupe_keeps_the_newest_row_for_a_repeated_config(tmp_path):
    older = cell(out=61.6, at=100.0)
    newer = cell(out=81.7, at=200.0)
    kept = report.dedupe_newest([older, newer, cell(concurrency=1, at=150.0)])
    by_conc = {c["concurrency"]: c for c in kept}
    assert by_conc[4]["output_tok_s"] == 81.7, "the newer sweep must win"
    assert by_conc[1]["output_tok_s"] == 50.0


def test_verdicts_ignore_untagged_files_and_keep_the_newest(tmp_path):
    write_verdict(tmp_path, "m", "pass", at=100.0, slots=1)
    write_verdict(tmp_path, "m", "fail", at=200.0, slots=4)
    # The pre-np generation, which must not be read at all.
    (tmp_path / "verify-m.json").write_text(json.dumps({"model": "m", "verdict": "pass", "at": 999.0}))
    assert report.load_verdicts(tmp_path)["m"]["verdict"] == "fail"


def test_best_cell_picks_the_highest_throughput():
    best = report.best_cell([cell(out=10.0), cell(out=90.0), cell(out=30.0)])
    assert best is not None
    assert best["output_tok_s"] == 90.0
    assert report.best_cell([]) is None


# ---------- ranking ----------

def test_rank_puts_gate_passing_models_first(tmp_path):
    write_jsonl(tmp_path / "all.jsonl", [
        cell(model="fast-but-broken", out=200.0),
        cell(model="good", out=50.0),
    ])
    write_verdict(tmp_path, "fast-but-broken", "fail", at=1.0)
    write_verdict(tmp_path, "good", "pass", at=1.0)

    rows = report.rank(tmp_path)
    assert [r.model for r in rows] == ["good", "fast-but-broken"]
    assert rows[0].verdict == "pass"


def test_rank_orders_passing_models_by_throughput(tmp_path):
    write_jsonl(tmp_path / "all.jsonl", [cell(model="slow", out=10.0), cell(model="fast", out=90.0)])
    write_verdict(tmp_path, "slow", "pass", at=1.0)
    write_verdict(tmp_path, "fast", "pass", at=1.0)
    assert [r.model for r in report.rank(tmp_path)] == ["fast", "slow"]


def test_rank_marks_a_model_with_no_verdict_as_unknown(tmp_path):
    write_jsonl(tmp_path / "all.jsonl", [cell(model="m")])
    assert report.rank(tmp_path)[0].verdict == "unknown"


def test_rank_notes_throttled_cells(tmp_path):
    write_jsonl(tmp_path / "all.jsonl", [cell(throttled=True), cell(concurrency=1)])
    notes = report.rank(tmp_path)[0].notes
    assert any("1/2 cells flagged throttled" in n for n in notes)


def test_rank_computes_throughput_per_gb(tmp_path):
    write_jsonl(tmp_path / "all.jsonl", [cell(out=90.0, rss=9.0)])
    assert report.rank(tmp_path)[0].tok_s_per_gb == 10.0


def test_rank_handles_a_model_with_a_verdict_but_no_cells(tmp_path):
    write_verdict(tmp_path, "m", "pass", at=1.0)
    row = report.rank(tmp_path)[0]
    assert row.out_tok_s == 0.0
    assert any("no throughput cells" in n for n in row.notes)


# ---------- recommendation ----------

def test_recommend_names_the_fastest_and_the_densest(tmp_path):
    write_jsonl(tmp_path / "all.jsonl", [
        cell(model="big", out=90.0, rss=23.0),
        cell(model="small", out=40.0, rss=6.0),
        cell(model="broken", out=200.0, rss=5.0),
    ])
    for model, verdict in [("big", "pass"), ("small", "pass"), ("broken", "fail")]:
        write_verdict(tmp_path, model, verdict, at=1.0)

    lines = report.recommend(report.rank(tmp_path))
    assert any("fastest usable: big" in line for line in lines)
    assert any("most throughput per GB: small" in line for line in lines)
    assert any("reject: broken" in line for line in lines)


def test_recommend_says_so_when_nothing_is_usable(tmp_path):
    write_jsonl(tmp_path / "all.jsonl", [cell(model="m")])
    lines = report.recommend(report.rank(tmp_path))
    assert any("no model has both" in line for line in lines)


def test_rank_flags_a_cell_that_produced_no_content(tmp_path):
    write_jsonl(tmp_path / "all.jsonl", [cell(content_requests=0, reasoning_only_requests=4)])
    row = report.rank(tmp_path)[0]
    assert row.produces_content is False
    assert any("reasoning" in n for n in row.notes)


def test_rank_notes_truncated_requests(tmp_path):
    write_jsonl(tmp_path / "all.jsonl", [cell(truncated_requests=4)])
    assert any("hit max_tokens" in n for n in report.rank(tmp_path)[0].notes)


def test_recommend_excludes_a_model_that_produced_no_content(tmp_path):
    write_jsonl(tmp_path / "all.jsonl", [
        cell(model="thinker", out=200.0, content_requests=0),
        cell(model="worker", out=20.0),
    ])
    write_verdict(tmp_path, "thinker", "pass", at=1.0)
    write_verdict(tmp_path, "worker", "pass", at=1.0)
    lines = report.recommend(report.rank(tmp_path))
    assert any("fastest usable: worker" in line for line in lines)
    assert not any("thinker" in line for line in lines)


def test_format_table_lists_every_model(tmp_path):
    write_jsonl(tmp_path / "all.jsonl", [cell(model="alpha"), cell(model="beta", concurrency=1)])
    table = report.format_table(report.rank(tmp_path))
    assert "out tok/s" in table
    assert "alpha" in table and "beta" in table


# ---------- a results directory shared with agent, build and swarm runs ----------

JOURNAL_ENTRY = {"kind": "step", "agent": "task-1", "detail": "tool_call: read_file", "at": 1.0}


def write_journal(path: Path, entries: list[dict]) -> None:
    path.write_text("".join(json.dumps(e) + "\n" for e in entries))


def run_record(model: str = "m") -> dict:
    """An agent, build or swarm record: a model, and no measurement at all."""
    return {"task": "what does this do?", "provider": "local", "model": model, "root": ".",
            "steps": [], "artifact": None, "stopped": "answered", "error": None,
            "verdict": {"passed": True, "findings": []}, "at": 2.0}


def test_load_cells_skips_a_journal(tmp_path):
    write_jsonl(tmp_path / "m.jsonl", [cell(model="m")])
    write_journal(tmp_path / "swarm-journal-20261210-135759.jsonl", [JOURNAL_ENTRY] * 3)
    assert len(report.load_cells(tmp_path)) == 1


def test_load_cells_skips_a_run_record_that_has_a_model(tmp_path):
    write_jsonl(tmp_path / "m.jsonl", [cell(model="m"), cell(model="m", concurrency=1)])
    write_jsonl(tmp_path / "agent-local-m.jsonl", [run_record("m"), run_record("m")])
    assert len(report.load_cells(tmp_path)) == 2, "a record is not a cell, even with a model"


def test_rank_ranks_a_directory_holding_build_and_swarm_runs(tmp_path):
    """Regression: rank() raised KeyError('model') on the first journal line."""
    write_jsonl(tmp_path / "m.jsonl", [cell(model="m", throttled=True), cell(model="m", concurrency=1)])
    write_verdict(tmp_path, "m", "pass", at=1.0)
    write_journal(tmp_path / "swarm-journal-1.jsonl", [JOURNAL_ENTRY])
    write_journal(tmp_path / "build-journal-builder-1.jsonl", [JOURNAL_ENTRY])
    write_jsonl(tmp_path / "swarm-local-m.jsonl", [run_record("m")])
    write_jsonl(tmp_path / "build-local-m.jsonl", [run_record("m")])

    rows = report.rank(tmp_path)

    assert [r.model for r in rows] == ["m"]
    # One of two cells, not one of four: the records must not inflate the count.
    assert any("1/2 cells flagged throttled" in n for n in rows[0].notes)


def test_load_cells_tolerates_a_torn_journal_line(tmp_path):
    """A crashed run can leave a half-written last line; it must not break report."""
    write_jsonl(tmp_path / "m.jsonl", [cell(model="m")])
    (tmp_path / "swarm-journal-1.jsonl").write_text(
        json.dumps(JOURNAL_ENTRY) + '\n{"kind": "step", "agent": "task-2", "det')
    assert len(report.load_cells(tmp_path)) == 1


def test_a_damaged_cell_file_is_still_loud(tmp_path):
    """A file that does hold cells must not lose one silently."""
    (tmp_path / "m.jsonl").write_text(json.dumps(cell(model="m")) + '\n{"model": "m", "out')
    with pytest.raises(ValueError, match="m.jsonl:2"):
        report.load_cells(tmp_path)


def test_load_cells_keeps_a_topology_row(tmp_path):
    """scale rows carry no slots or concurrency key; they are still cells."""
    row = {"model": "m", "instances": 2, "slots_per_instance": 2, "total_concurrency": 4,
           "output_tok_s": 31.0, "completed_per_min": 8.0, "ttft_p50_s": 0.4,
           "wall_s": 12.0, "output_tokens": 400, "rss_total_gb": 8.0, "at": 1.0}
    write_jsonl(tmp_path / "m-scale.jsonl", [row])
    assert [c["output_tok_s"] for c in report.load_cells(tmp_path)] == [31.0]
