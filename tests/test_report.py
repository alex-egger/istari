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


def write_verdict(results: Path, model: str, verdict: str, at: float, slots: int = 4,
                  **extra) -> None:
    """A gate result at the slot count the cell() fixture measures at."""
    doc = {"model": model, "slots": slots, "verdict": verdict, "at": at}
    doc.update(extra)
    (results / f"verify-{model}-np{slots}.json").write_text(json.dumps(doc))


def topology_row(model="m", instances=2, per=2, concurrency=4, out=15.7, rss=11.0,
                 at=1.0, topology=None, **extra):
    """A row as run_topology writes it: no slots, no concurrency, no server_rss_gb."""
    row = {
        "model": model, "instances": instances, "slots_per_instance": per,
        "total_concurrency": concurrency, "output_tok_s": out, "completed_per_min": 3.35,
        "ttft_p50_s": 17.2, "ttft_p95_s": 36.5, "wall_s": 143.45, "output_tokens": 2248,
        "rss_total_gb": rss, "content_requests": 8, "requests": 8, "at": at,
    }
    if topology is not None:
        row["topology"] = topology
    row.update(extra)
    return row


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


def test_verdicts_ignore_untagged_files_and_keep_the_newest_per_config(tmp_path):
    write_verdict(tmp_path, "m", "pass", at=100.0, slots=1)
    write_verdict(tmp_path, "m", "fail", at=200.0, slots=4)
    # A re-run of np4: the newer verdict for that slot count wins.
    write_verdict(tmp_path, "m", "pass", at=300.0, slots=4)
    # The pre-np generation, which must not be read at all.
    (tmp_path / "verify-m.json").write_text(json.dumps({"model": "m", "verdict": "pass", "at": 999.0}))
    by_config = report.load_verdicts(tmp_path)["m"]
    by_slots = {cfg.slots: verdict for cfg, verdict in by_config.items()}
    assert sorted(by_slots) == [1, 4]
    assert by_slots[1]["verdict"] == "pass"
    assert by_slots[4]["verdict"] == "pass", "the newest np4 verdict must win"


def test_a_verdict_without_its_slots_in_the_document_still_finds_its_slot_count(tmp_path):
    """The files written before cmd_verify recorded slots must still be read."""
    (tmp_path / "verify-m-np2.json").write_text(
        json.dumps({"model": "m", "verdict": "pass", "at": 1.0}))
    by_config = report.load_verdicts(tmp_path)["m"]
    assert [cfg.slots for cfg in by_config] == [2]
    assert next(iter(by_config.values()))["verdict"] == "pass"


def test_best_cell_picks_the_highest_throughput():
    best = report.best_cell([cell(out=10.0), cell(out=90.0), cell(out=30.0)])
    assert best is not None
    assert best["output_tok_s"] == 90.0
    assert report.best_cell([]) is None


def test_best_cell_prefers_a_usable_cell_and_reports_what_it_skipped():
    peak = cell(out=900.0, throttled=True)
    slowly = cell(out=90.0, concurrency=1)
    best, skipped = report.pick_cell([peak, slowly])
    assert best is slowly, "a throttled cell is wrong rather than fast"
    assert skipped is peak


def test_best_cell_falls_back_to_the_peak_when_nothing_is_usable():
    only = cell(out=900.0, throttled=True)
    best, skipped = report.pick_cell([only])
    assert best is only, "the row must still appear, with its flag"
    assert skipped is None

# ---------- topology rows ----------

def test_dedupe_keeps_each_topology_apart():
    # Regression: keyed on (model, slots, concurrency), all four scale rows
    # collapsed into one and three measurements disappeared from the ranking.
    rows = [topology_row(topology=spec, at=float(index))
            for index, spec in enumerate(["1x4", "2x2", "4x1", "2x2@12"])]
    kept = report.dedupe_newest(rows)
    assert sorted(c["topology"] for c in kept) == ["1x4", "2x2", "2x2@12", "4x1"]


def test_dedupe_still_keeps_the_newest_run_of_one_topology():
    older = topology_row(topology="1x4", out=33.8, at=1.0)
    newer = topology_row(topology="1x4", out=30.0, at=2.0)
    assert [c["output_tok_s"] for c in report.dedupe_newest([older, newer])] == [30.0]


def test_cells_that_differ_in_how_they_were_served_are_not_duplicates():
    served = {"threads": 12, "ctx_total": 8192, "kv_quant": "f16", "hardware": "this box"}
    kept = report.dedupe_newest([
        cell(**served),
        cell(**{**served, "kv_quant": "q8_0"}),
        cell(**{**served, "threads": 8}),
        cell(**{**served, "ctx_total": 4096}),
        cell(**{**served, "hardware": "another box"}),
    ])

    assert len(kept) == 5, "a different KV cache, thread count, context or machine is not a re-run"


def test_cells_that_differ_only_in_flash_attn_weight_or_ctx_per_slot_are_not_duplicates():
    served = {"flash_attn": "on", "weight_sha256": "a" * 64, "ctx_per_slot": 4096}
    kept = report.dedupe_newest([
        cell(**served),
        cell(**{**served, "flash_attn": "off"}),
        cell(**{**served, "weight_sha256": "b" * 64}),
        cell(**{**served, "ctx_per_slot": 8192}),
    ])
    assert len(kept) == 4, "each defining field is part of the measured configuration"


def test_topology_rows_at_different_context_sizes_are_not_duplicates():
    kept = report.dedupe_newest([
        topology_row(topology="2x2", ctx_per_slot=4096, at=1.0),
        topology_row(topology="2x2", ctx_per_slot=8192, at=2.0),
    ])
    assert len(kept) == 2


def test_a_repeated_configuration_reports_its_spread(tmp_path):
    write_jsonl(tmp_path / "m.jsonl", [cell(out=11.97, at=1.0), cell(out=6.54, at=2.0)])

    row = report.rank(tmp_path)[0]

    assert row.out_tok_s == 6.54, "the newest run still ranks"
    assert any("measured 2 times, 6.5 to 12.0 out tok/s" in note for note in row.notes)


def test_a_topology_row_ranks_with_its_own_slots_concurrency_and_memory(tmp_path):
    write_jsonl(tmp_path / "m-scale.jsonl",
                [topology_row(topology="2x2", out=15.67, rss=11.43, concurrency=4)])
    row = report.rank(tmp_path)[0]
    assert (row.slots, row.concurrency) == (4, 4), "slots and load sum over the instances"
    assert row.rss_measured_gb == 11.43, "memory sums, it does not vanish"
    assert row.tok_s_per_gb == pytest.approx(15.67 / 11.43, rel=0.01)
    assert any("2 instances x 2 slots" in note for note in row.notes)


def test_a_topology_row_is_throttled_when_an_instance_was(tmp_path):
    hot = topology_row(topology="2x2", out=90.0)
    hot["cells"] = [{"telemetry": {"throttled": True}}, {"telemetry": {"throttled": False}}]
    write_jsonl(tmp_path / "m-scale.jsonl", [hot, topology_row(topology="4x1", out=11.9)])
    assert report.rank(tmp_path)[0].out_tok_s == 11.9


# ---------- a verdict belongs to a configuration ----------

def test_the_verdict_belongs_to_the_best_cells_slot_count(tmp_path):
    write_jsonl(tmp_path / "m.jsonl", [cell(model="m", slots=4, concurrency=4)])
    write_verdict(tmp_path, "m", "pass", at=100.0, slots=1)
    write_verdict(tmp_path, "m", "fail", at=200.0, slots=4)
    assert report.rank(tmp_path)[0].verdict == "fail", "np1's pass is not np4's verdict"


def test_a_verdict_for_another_slot_count_leaves_the_row_unknown(tmp_path):
    write_jsonl(tmp_path / "m.jsonl", [cell(model="m", slots=4, concurrency=4)])
    write_verdict(tmp_path, "m", "pass", at=100.0, slots=1)
    row = report.rank(tmp_path)[0]
    assert row.verdict == "unknown"
    assert any("np1, not np4" in note for note in row.notes)


def test_recommend_calls_an_unmatched_configuration_unverified(tmp_path):
    write_jsonl(tmp_path / "m.jsonl", [cell(model="m", slots=4, concurrency=4)])
    write_verdict(tmp_path, "m", "pass", at=100.0, slots=1)
    lines = report.recommend(report.rank(tmp_path))
    assert any("unverified: m" in line for line in lines)


FULL_CONFIG = {
    "ctx_per_slot": 4096,
    "threads": 12,
    "kv_quant": "f16",
    "flash_attn": None,
    "weight_sha256": "a" * 64,
}


def test_a_verdict_at_another_server_config_leaves_the_cell_unknown(tmp_path):
    write_verdict(tmp_path, "m", "pass", at=100.0, slots=4, **FULL_CONFIG)
    write_jsonl(tmp_path / "m.jsonl", [
        cell(model="m", slots=4, **{**FULL_CONFIG, "kv_quant": "q8_0"}),
    ])
    row = report.rank(tmp_path)[0]
    assert row.verdict == "unknown"
    assert any("kv_quant f16" in note and "kv_quant q8_0" in note
               for note in row.notes), "the note must name the configuration that has a verdict"


def test_a_topology_row_is_unknown_against_a_single_server_verdict(tmp_path):
    config = {"ctx_per_slot": 4096, "threads": 6, "kv_quant": "f16",
              "flash_attn": None, "weight_sha256": "a" * 64}
    write_verdict(tmp_path, "m", "pass", at=100.0, slots=4, **config)
    write_jsonl(tmp_path / "m-scale.jsonl", [
        topology_row(model="m", instances=2, per=2, topology="2x2",
                     threads_per_instance=6, ctx_per_slot=4096,
                     kv_quant="f16", flash_attn=None, weight_sha256="a" * 64, at=1.0),
    ])
    row = report.rank(tmp_path)[0]
    assert row.slots == 4
    assert row.verdict == "unknown"
    assert any("not topology 2x2" in note for note in row.notes)


def test_a_topology_row_matches_a_verdict_recorded_for_that_topology(tmp_path):
    doc = {"model": "m", "slots": 4, "topology": "2x2", "instances": 2,
           "slots_per_instance": 2, "ctx_per_slot": 4096, "threads": 6,
           "kv_quant": "f16", "flash_attn": None, "weight_sha256": "a" * 64,
           "verdict": "pass", "at": 100.0}
    (tmp_path / "verify-m-np4.json").write_text(json.dumps(doc))
    write_jsonl(tmp_path / "m-scale.jsonl", [
        topology_row(model="m", instances=2, per=2, topology="2x2",
                     threads_per_instance=6, ctx_per_slot=4096,
                     kv_quant="f16", flash_attn=None, weight_sha256="a" * 64, at=1.0),
    ])
    assert report.rank(tmp_path)[0].verdict == "pass"


def test_verdicts_at_different_configurations_both_survive_load(tmp_path):
    for name, kv, verdict, at in [
        ("verify-m-np4-f16.json", "f16", "pass", 100.0),
        ("verify-m-np4-q8.json", "q8_0", "fail", 200.0),
    ]:
        doc = {"model": "m", "slots": 4, "ctx_per_slot": 4096, "threads": 12,
               "kv_quant": kv, "flash_attn": None, "weight_sha256": "a" * 64,
               "verdict": verdict, "at": at}
        (tmp_path / name).write_text(json.dumps(doc))
    by_config = report.load_verdicts(tmp_path)["m"]
    assert len(by_config) == 2
    assert {cfg.kv_quant: data["verdict"] for cfg, data in by_config.items()} == {
        "f16": "pass", "q8_0": "fail"}


def test_an_old_verdict_missing_flash_attn_does_not_cover_a_cell_that_records_it(tmp_path):
    old = {"ctx_per_slot": 4096, "threads": 12, "kv_quant": "f16",
           "weight_sha256": "a" * 64}
    write_verdict(tmp_path, "m", "pass", at=100.0, slots=4, **old)
    write_jsonl(tmp_path / "m.jsonl", [
        cell(model="m", slots=4, **old, flash_attn="on"),
    ])
    row = report.rank(tmp_path)[0]
    assert row.verdict == "unknown"
    assert any("flash_attn on" in note for note in row.notes)


def test_an_old_verdict_missing_flash_attn_still_covers_a_cell_with_none(tmp_path):
    old = {"ctx_per_slot": 4096, "threads": 12, "kv_quant": "f16",
           "weight_sha256": "a" * 64}
    write_verdict(tmp_path, "m", "pass", at=100.0, slots=4, **old)
    write_jsonl(tmp_path / "m.jsonl", [
        cell(model="m", slots=4, **old, flash_attn=None),
    ])
    assert report.rank(tmp_path)[0].verdict == "pass"


# ---------- a usable cell is the one that ranks ----------

def test_a_throttled_faster_cell_is_not_the_headline_rate(tmp_path):
    write_jsonl(tmp_path / "m.jsonl", [
        cell(model="m", out=90.0, throttled=True),
        cell(model="m", concurrency=1, out=30.0),
    ])
    row = report.rank(tmp_path)[0]
    assert row.out_tok_s == 30.0
    assert row.produces_content is True
    assert any("90.0" in note and "was skipped" in note for note in row.notes)


def test_a_content_free_faster_cell_is_not_the_headline_rate(tmp_path):
    write_jsonl(tmp_path / "m.jsonl", [
        cell(model="m", out=200.0, content_requests=0),
        cell(model="m", concurrency=1, out=20.0),
    ])
    row = report.rank(tmp_path)[0]
    assert row.out_tok_s == 20.0
    assert any("200.0" in note and "no content" in note for note in row.notes)


def test_a_cell_with_no_server_usage_is_noted_not_trusted(tmp_path):
    write_jsonl(tmp_path / "m.jsonl", [cell(model="m", out=0.0, usage_missing=4)])
    row = report.rank(tmp_path)[0]
    assert row.out_tok_s == 0.0
    assert any("usage block" in note for note in row.notes), "a zero rate needs its reason"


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
