"""Rank models for this machine: gate verdict, measured throughput, memory.

The three inputs are independent and none is sufficient alone. A model that
fails the gate is unusable however fast it is. A model that is fast but needs
23 GB cannot run beside anything else. A model that is fast and small but
measured on a throttled cell was measured on a machine that was not itself.

Cells are deduplicated to the newest row per measured configuration - model,
topology, slots, concurrency, and how the server was run and on what - so a
results directory holding several generations of the same sweep still ranks
from the latest measurement rather than from whichever file sorts first, while
the four topologies of one `scale` run stay four measurements. A configuration
measured more than once keeps every run and the row says what they spanned: two
runs of one shape a factor of two apart are the reason a single number should
not be trusted, and dropping the older one hid that. A topology row ranks with
its slots and concurrency summed over its instances and its memory summed the
same way; reading the plain cell keys off it gave a rate per GB of zero.

A row is ranked by a *usable* cell: one that produced content on a machine the
telemetry did not flag as throttled. The faster cell that was passed over is
noted, not ranked - recommending a model on a throttled or reasoning-only cell
is how a slow measurement becomes a fast claim.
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


@dataclass(frozen=True, slots=True)
class Shape:
    """What a cell ranks with: the configuration it measured, in one shape.

    A bench cell records the server's own slots and concurrency; a topology row
    records instances and slots per instance and has neither key. Normalising
    both here is what lets one ranking read a rate per GB from a `scale` row.
    """

    slots: int
    concurrency: int
    rss_gb: float
    note: str | None = None


@dataclass(frozen=True, slots=True)
class GateConfig:
    """The server configuration a gate verdict or a cell records.

    Missing fields normalise to None: an older file that never recorded a field
    cannot be shown to match a cell that recorded a value for it, while a cell
    recording the default (a null flash-attn, for one) still matches a file
    that recorded none either.
    """

    slots: int
    ctx_per_slot: int | None = None
    threads: int | None = None
    kv_quant: str | None = None
    flash_attn: str | None = None
    weight_sha256: str | None = None
    topology: tuple[str | None, int | None, int | None] | None = None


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


def _identity(cell: dict) -> tuple:
    """What makes two cells the same measurement.

    A topology row carries no `slots` and no `concurrency` - it has instances
    and slots per instance - so keying on those two alone collapsed 1x4, 2x2,
    4x1 and 2x2@12 into one row and silently dropped three measurements. The
    same is true of how the server was run and on what: a cell at 8 threads and
    one at 12, or one with a q8_0 KV cache and one with f16, are different
    measurements, and neither is a re-run of the other.
    """
    return (
        cell.get("model"),
        cell.get("topology"),
        cell.get("instances"),
        cell.get("slots"),
        cell.get("concurrency"),
        cell.get("total_concurrency"),
        cell.get("threads"),
        cell.get("threads_per_instance"),
        cell.get("ctx_total"),
        cell.get("ctx_per_slot"),
        cell.get("kv_quant"),
        cell.get("flash_attn"),
        cell.get("weight_sha256"),
        cell.get("hardware"),
    )


def by_identity(cells: list[dict]) -> dict[tuple, list[dict]]:
    """Every cell grouped by the configuration it measured, oldest first.

    Nothing is dropped: a configuration measured more than once keeps all of
    its runs, because the spread between them is what says how far a single
    number can be trusted.
    """
    groups: dict[tuple, list[dict]] = {}
    for cell in sorted(cells, key=lambda c: c.get("at", 0)):
        groups.setdefault(_identity(cell), []).append(cell)
    return groups


def dedupe_newest(cells: list[dict]) -> list[dict]:
    """One row per measured configuration: the most recent.

    The configuration is the model, the shape it ran at and how it was served
    (see _identity), not the model plus two keys only bench cells happen to
    carry.
    """
    return [group[-1] for group in by_identity(cells).values()]


def _verdict_slots(path: Path, data: dict) -> int:
    """The slot count a verdict was recorded at: the document, else the name.

    cmd_verify writes `slots` into the result; the filename fallback keeps the
    files written before it did readable.
    """
    recorded = data.get("slots")
    if isinstance(recorded, int):
        return recorded
    _, _, tail = path.stem.rpartition("-np")
    try:
        return int(tail)
    except ValueError:
        return 0


def _optional_int(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _optional_str(value: object) -> str | None:
    return value if isinstance(value, str) else None


def _ctx_per_slot(source: dict, slots: int) -> int | None:
    """Context per slot, explicitly recorded or derived from total context."""
    recorded = _optional_int(source.get("ctx_per_slot"))
    if recorded is not None:
        return recorded
    total = _optional_int(source.get("ctx_total"))
    if total is not None and slots > 0 and total % slots == 0:
        return total // slots
    return None


def _threads(source: dict) -> int | None:
    for key in ("threads", "threads_per_instance"):
        value = _optional_int(source.get(key))
        if value is not None:
            return value
    return None


def _topology_config(source: dict) -> tuple[str | None, int | None, int | None] | None:
    if not any(key in source for key in
               ("topology", "instances", "slots_per_instance", "total_concurrency")):
        return None
    return (_optional_str(source.get("topology")),
            _optional_int(source.get("instances")),
            _optional_int(source.get("slots_per_instance")))


def _cell_config(cell: dict) -> GateConfig:
    topology = _topology_config(cell)
    if topology is not None:
        instances, per = topology[1], topology[2]
        slots = instances * per if instances is not None and per is not None else 0
    else:
        slots = _optional_int(cell.get("slots")) or 0
    return GateConfig(
        slots=slots,
        ctx_per_slot=_ctx_per_slot(cell, slots),
        threads=_threads(cell),
        kv_quant=_optional_str(cell.get("kv_quant")),
        flash_attn=_optional_str(cell.get("flash_attn")),
        weight_sha256=_optional_str(cell.get("weight_sha256")),
        topology=topology,
    )


def _verdict_config(path: Path, data: dict) -> GateConfig:
    slots = _verdict_slots(path, data)
    return GateConfig(
        slots=slots,
        ctx_per_slot=_ctx_per_slot(data, slots),
        threads=_threads(data),
        kv_quant=_optional_str(data.get("kv_quant")),
        flash_attn=_optional_str(data.get("flash_attn")),
        weight_sha256=_optional_str(data.get("weight_sha256")),
        topology=_topology_config(data),
    )


def _config_sort_key(cfg: GateConfig) -> tuple:
    return (cfg.slots, cfg.ctx_per_slot or 0, cfg.threads or 0,
            cfg.kv_quant or "", cfg.flash_attn or "", cfg.weight_sha256 or "",
            str(cfg.topology))


def _describe_config(cfg: GateConfig) -> str:
    if cfg.topology is not None:
        spec, instances, per = cfg.topology
        shape = spec or (f"{instances}x{per}"
                         if instances is not None and per is not None else "topology")
        parts = [f"topology {shape}"]
    else:
        parts = [f"np{cfg.slots}"]
    if cfg.ctx_per_slot is not None:
        parts.append(f"ctx_per_slot {cfg.ctx_per_slot}")
    if cfg.threads is not None:
        parts.append(f"threads {cfg.threads}")
    if cfg.kv_quant is not None:
        parts.append(f"kv_quant {cfg.kv_quant}")
    if cfg.flash_attn is not None:
        parts.append(f"flash_attn {cfg.flash_attn}")
    if cfg.weight_sha256 is not None:
        parts.append(f"weight_sha256 {cfg.weight_sha256[:12]}")
    return ", ".join(parts)


def load_verdicts(results: Path) -> dict[str, dict[GateConfig, dict]]:
    """Newest gate result per model *and recorded configuration*.

    Only the -np tagged files are read. The untagged verify-<model>.json files
    predate config-scoped verdicts and would otherwise be indistinguishable
    from current ones. A verdict belongs to the configuration that produced it:
    the 21 GB MoE passed under one server config and scored 0/3 under another,
    so keying by model or slot count alone hides exactly the case the gate
    exists for.
    """
    out: dict[str, dict[GateConfig, dict]] = {}
    for path in sorted(results.glob("verify-*-np*.json")):
        data = json.loads(path.read_text())
        model = data["model"]
        config = _verdict_config(path, data)
        by_config = out.setdefault(model, {})
        current = by_config.get(config)
        if current is None or data.get("at", 0) > current.get("at", 0):
            by_config[config] = data
    return out


def verdict_for(verdicts: dict[str, dict[GateConfig, dict]], model: str,
                cell: dict | None) -> tuple[str, str | None]:
    """The gate verdict for this cell's recorded configuration, else unknown.

    A verdict covers a cell only when every configuration field both record is
    equal: model, slots, context, threads, KV cache quantisation, flash-attn
    and the weight file. A topology row is never covered by a single-server
    verdict. Saying so is the point: the row is `unknown` and the note names
    the configurations that do have a result.
    """
    by_config = verdicts.get(model)
    if not by_config:
        return "unknown", None
    cell_config = _cell_config(cell) if cell is not None else None
    if cell_config is None or (cell_config.topology is None and cell_config.slots == 0):
        # No throughput cells at all, so there is no configuration to match;
        # the newest verdict is the best the ranking can say about the model.
        newest = max(by_config.values(), key=lambda v: v.get("at", 0))
        return newest.get("verdict", "unknown"), None
    matched = by_config.get(cell_config)
    if matched is not None:
        return matched.get("verdict", "unknown"), None
    existing = "; ".join(_describe_config(cfg)
                         for cfg in sorted(by_config, key=_config_sort_key))
    return "unknown", (f"gate result exists for {existing}, "
                      f"not {_describe_config(cell_config)}")


def cell_shape(cell: dict) -> Shape:
    """Slots, concurrency and RSS for any cell shape, with a note for a topology.

    `run_topology` writes products over its instances; `run_cell` writes the
    server's own numbers. Reading `slots`/`concurrency`/`server_rss_gb` off a
    topology row gave 0 slots, 0 concurrency and 0 GB, so its rate per GB was
    zero and its position in the table was a fiction.
    """
    if "instances" in cell or "total_concurrency" in cell:
        instances = int(cell.get("instances") or 1)
        per_instance = int(cell.get("slots_per_instance") or 0)
        concurrency = int(cell.get("total_concurrency") or 0)
        shape = (f"{instances} instance{'s' if instances != 1 else ''} "
                 f"x {per_instance} slot{'s' if per_instance != 1 else ''}")
        topology = cell.get("topology")
        label = f"{shape} at total concurrency {concurrency}"
        note = f"{label} ({topology})" if topology else label
        return Shape(per_instance * instances, concurrency,
                     float(cell.get("rss_total_gb") or 0.0), note)
    return Shape(int(cell.get("slots") or 0), int(cell.get("concurrency") or 0),
                 float(cell.get("server_rss_gb") or 0.0))


def _throttled(cell: dict) -> bool:
    """True when this measurement ran on a machine that was not itself.

    A topology row keeps its instances' telemetry in `cells` and has none of
    its own; looking only at the row would rank a throttled multi-instance run
    as a clean one.
    """
    telemetry = cell.get("telemetry")
    if isinstance(telemetry, dict) and "throttled" in telemetry:
        return bool(telemetry["throttled"])
    children = cell.get("cells")
    return any(_throttled(child) for child in children if isinstance(child, dict)) \
        if isinstance(children, list) else False


def is_usable(cell: dict) -> bool:
    """A cell that measured the workload on a machine that was itself."""
    return not _throttled(cell) and int(cell.get("content_requests", 1) or 0) > 0


def _why_not(cell: dict) -> str:
    reasons: list[str] = []
    if _throttled(cell):
        reasons.append("telemetry flagged it throttled")
    if not int(cell.get("content_requests", 1) or 0):
        reasons.append("it produced no content")
    return " and ".join(reasons) or "it is not a usable measurement"


def pick_cell(cells: list[dict]) -> tuple[dict | None, dict | None]:
    """The cell a model is ranked by, and the faster one that was passed over.

    `best_cell` maximised output_tok_s with no filter, so a throttled cell or a
    model that reasoned and never emitted content became the headline number -
    and `recommend` could then exclude a model whose usable cell was slower.
    The peak is still returned so the row can say what it skipped and why.
    """
    if not cells:
        return None, None
    peak = max(cells, key=lambda c: float(c.get("output_tok_s", 0.0)))
    usable = [c for c in cells if is_usable(c)]
    best = max(usable, key=lambda c: float(c.get("output_tok_s", 0.0))) if usable else peak
    return best, (peak if peak is not best else None)


def best_cell(cells: list[dict]) -> dict | None:
    """The cell a model ranks by: the fastest usable one, else the fastest."""
    return pick_cell(cells)[0]


def rank(results: Path, hw: fit_mod.Hardware | None = None,
         paths: dict[str, Path] | None = None, ctx_per_slot: int = 4096) -> list[Row]:
    groups = by_identity(load_cells(results))
    cells = [group[-1] for group in groups.values()]
    verdicts = load_verdicts(results)
    by_model: dict[str, list[dict]] = {}
    for cell in cells:
        by_model.setdefault(cell["model"], []).append(cell)

    rows: list[Row] = []
    for model in sorted(set(by_model) | set(verdicts)):
        model_cells = by_model.get(model, [])
        best, skipped = pick_cell(model_cells)
        shape = cell_shape(best) if best is not None else Shape(0, 0, 0.0)
        notes: list[str] = []
        throttled = [c for c in model_cells if _throttled(c)]
        if throttled:
            notes.append(f"{len(throttled)}/{len(model_cells)} cells flagged throttled")
        runs = groups.get(_identity(best), []) if best is not None else []
        if len(runs) > 1:
            rates = sorted(float(run.get("output_tok_s", 0.0)) for run in runs)
            notes.append(f"measured {len(runs)} times, {rates[0]:.1f} to {rates[-1]:.1f} "
                         f"out tok/s; the newest ranks")
        if best is None:
            notes.append("no throughput cells")
        if shape.note:
            notes.append(shape.note)
        if skipped is not None:
            notes.append(f"peak {float(skipped.get('output_tok_s', 0.0)):.1f} out tok/s "
                         f"was skipped: {_why_not(skipped)}")

        verdict, mismatch = verdict_for(verdicts, model, best)
        if mismatch:
            notes.append(mismatch)

        plan = None
        path = (paths or {}).get(model)
        if hw is not None and path is not None:
            try:
                plan = fit_mod.plan_for(model, path, hw, ctx_per_slot=ctx_per_slot)
            except (ValueError, OSError) as exc:
                notes.append(f"no memory estimate: {exc}")

        rss = shape.rss_gb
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
            # A server that omits usage reports no tokens at all, which reads as
            # a zero rate rather than as a server that did not answer the
            # question. Say so instead of letting the zero stand unexplained.
            missing = int(best.get("usage_missing") or 0)
            if missing:
                notes.append(f"{missing}/{best.get('requests', 0)} samples had no usage "
                             f"block: the server reported no tokens, so this rate is not "
                             f"a measurement of the model")

        overhead = None
        if plan is not None and rss:
            overhead = round(rss - plan.weights_gb - plan.kv_gb, 2)
        rows.append(Row(
            model=model,
            verdict=verdict,
            out_tok_s=out_tok_s,
            concurrency=shape.concurrency,
            slots=shape.slots,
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
            # Both cases are unknown: no gate result at all, and a result for a
            # different configuration. The row's notes name which.
            lines.append(f"unverified: {row.model} has no gate result for its "
                         f"measured configuration")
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
