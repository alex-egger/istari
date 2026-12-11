"""CLI: python -m istari.bench {fetch,verify,bench,raw}"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path

import psutil

from istari.envfile import load as load_env_file

from . import bench as bench_mod
from . import fetch as fetch_mod
from . import fit as fit_mod
from . import report as report_mod
from . import toolcall
from .models import MODELS, SETS, results_dir, weights_dir
from .telemetry import ThermalMonitor


def _results(name: str) -> Path:
    directory = results_dir()
    directory.mkdir(parents=True, exist_ok=True)
    return directory / name


def _jsonl(obj: object) -> bytes:
    """One compact JSON line, in the shape the existing result files use.

    The standard library is the only JSON this project depends on: orjson has
    unpatched critical vulnerabilities and its patched fork is temporary. The
    separators and ensure_ascii keep appended lines comparable with the ones
    already in bench-results.
    """
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode() + b"\n"


def cmd_fetch(args: argparse.Namespace) -> int:
    keys = list(args.model) or list(SETS[args.set])
    unknown = [k for k in keys if k not in MODELS]
    if unknown:
        raise SystemExit(f"unknown model key(s): {unknown}; known: {sorted(MODELS)}")
    print(f"weights dir: {weights_dir()}")
    fetch_mod.fetch_keys(keys)
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    path = fetch_mod.resolve(args.model)
    log = _results(f"verify-{args.model}-np{args.slots}.server.log")
    server = bench_mod.server_for(path, slots=args.slots, threads=args.threads, ctx_per_slot=args.ctx,
                                  kv_quant=args.kv_quant, flash_attn=args.flash_attn,
                                  log_path=log)
    with server:
        checks = toolcall.run_gate(server.cfg.base_url, args.model, server.props(),
                                   repeats=args.repeats)
    for check in checks:
        mark = "ERR " if check.error else ("PASS" if check.passed else "FAIL")
        print(f"  {mark}  {check.name:<12} {check.successes}/{check.attempts:<4} {check.detail}",
              flush=True)
    result = toolcall.verdict(checks, threshold=args.threshold)
    out = _results(f"verify-{args.model}-np{args.slots}.json")
    out.write_text(json.dumps({
        "model": args.model,
        "path": str(path),
        # A verdict is only meaningful alongside the config that produced it:
        # the 21 GB MoE passed under one config and scored 0/3 under another.
        "slots": args.slots,
        "ctx_per_slot": args.ctx,
        "threads": args.threads,
        "kv_quant": args.kv_quant,
        "flash_attn": args.flash_attn,
        "verdict": result,
        "repeats": args.repeats,
        "threshold": args.threshold,
        "checks": toolcall.to_json(checks),
        "at": time.time(),
    }, indent=2))
    print(f"{args.model} np={args.slots}: {result.upper()} -> {out}", flush=True)
    # 0 pass, 1 fail, 2 inconclusive - so a pipeline can retry rather than delete.
    return {"pass": 0, "fail": 1, "inconclusive": 2}[result]


def cmd_bench(args: argparse.Namespace) -> int:
    path = fetch_mod.resolve(args.model)
    slots = [int(x) for x in args.slots.split(",")]
    concurrencies = [int(x) for x in args.concurrency.split(",")]
    corpus = bench_mod.build_corpus(n=args.requests, shared_prefix=not args.no_shared_prefix)
    out = _results(f"{args.model}.jsonl")
    header = (f"{'slots':>5} {'conc':>5} {'out tok/s':>10} {'p50 ttft':>9} {'p95 ttft':>9} "
              f"{'req/min':>8} {'rss GB':>7} {'peak C':>7} {'MHz':>7}")
    print(header, flush=True)
    print("-" * len(header), flush=True)
    throttled: list[tuple[int, int, list[str]]] = []
    for n_slots in slots:
        log = _results(f"{args.model}-np{n_slots}.server.log")
        server = bench_mod.server_for(path, slots=n_slots, threads=args.threads,
                                      ctx_per_slot=args.ctx_per_slot,
                                      kv_quant=args.kv_quant, flash_attn=args.flash_attn,
                                      log_path=log)
        with server:
            for conc in concurrencies:
                cell = asyncio.run(bench_mod.run_cell(server, args.model, corpus, conc,
                                                      repeats=args.repeats, warmup=args.warmup))
                cell["shared_prefix"] = not args.no_shared_prefix
                cell["at"] = time.time()
                with out.open("ab") as fh:
                    fh.write(_jsonl(cell))
                tel = cell["telemetry"]
                print(f"{cell['slots']:>5} {cell['concurrency']:>5} {cell['output_tok_s']:>10.1f} "
                      f"{cell['ttft_p50_s']:>9.2f} {cell['ttft_p95_s']:>9.2f} "
                      f"{cell['completed_per_min']:>8.1f} {cell['server_rss_gb']:>7.1f} "
                      f"{tel['temp_c_peak']:>7.1f} {tel['clock_mhz_end_max']:>7.0f}",
                      flush=True)
                if tel["throttled"]:
                    throttled.append((cell["slots"], cell["concurrency"], tel["throttle_reasons"]))
    if throttled:
        print("\nTHROTTLED CELLS - treat these numbers as suspect:")
        for slots, conc, reasons in throttled:
            print(f"  np={slots} conc={conc}: {'; '.join(reasons)}")
    print(f"\nappended to {out}")
    return 0


def cmd_raw(args: argparse.Namespace) -> int:
    path = fetch_mod.resolve(args.model)
    threads = [int(x) for x in args.threads.split(",")]
    rows: list[dict] = []
    for t in threads:
        # One monitor per thread count, so throttling is attributed to the cell
        # that caused it rather than smeared across the whole sweep.
        thermal = ThermalMonitor()
        thermal.sample()
        batch = bench_mod.llama_bench(
            path, prompt=args.prompt, gen=args.gen, threads=(t,), reps=args.reps,
            kv_quant=args.kv_quant, flash_attn=args.flash_attn,
        )
        thermal.sample()
        report = thermal.report()
        for row in batch:
            row["telemetry"] = report
        rows += batch

    tag = f"{args.kv_quant}{'-' + args.flash_attn if args.flash_attn else ''}"
    out = _results(f"raw-{args.model}-{tag}.json")
    out.write_text(json.dumps(rows, indent=2))
    for row in rows:
        tel = row["telemetry"]
        # This build omits a 'test' key; derive a label from the prompt/gen split.
        label = row.get("test") or (f"pp{row['n_prompt']}" if row.get("n_prompt") else f"tg{row.get('n_gen')}")
        print(f"  t={row['threads_requested']:>2}  {label:<8} "
              f"avg={row.get('avg_ts'):>8.2f} tok/s  std={row.get('stddev_ts'):>5.2f}  "
              f"peak={tel['temp_c_peak']:.0f}C  {tel['clock_mhz_end_max']:.0f}MHz")
        if tel["throttled"]:
            print(f"       THROTTLED: {'; '.join(tel['throttle_reasons'])}")
    print(f"-> {out}")
    return 0


def cmd_fit(args: argparse.Namespace) -> int:
    hw = fit_mod.probe(weights_dir())
    print(f"{hw.cpu_brand}")
    print(f"  {hw.physical_cores} physical / {hw.logical_cores} logical cores | "
          f"{hw.ram_total_gb} GB RAM ({hw.ram_available_gb} GB available) | "
          f"{hw.disk_free_gb} GB free disk")
    print(f"  gpu={hw.gpu} | {hw.thermal_sensors} thermal sensors | "
          f"clocks={hw.clock_source}", flush=True)

    keys = list(args.model) or sorted(MODELS)
    plans: list[dict] = []
    for key in keys:
        try:
            path = fetch_mod.resolve(key)
        except SystemExit as exc:
            print(f"  {key:<18} not downloaded ({exc})")
            continue
        plan = fit_mod.plan_for(key, path, hw, ctx_per_slot=args.ctx)
        mark = "fits" if plan.fits else "NO FIT"
        print(f"  {key:<18} {mark:<7} slots={plan.slots} threads={plan.threads} "
              f"ctx={plan.ctx_per_slot} kv={plan.kv_quant} "
              f"~{plan.rss_estimate_gb} GB (weights {plan.weights_gb} + kv {plan.kv_gb})")
        for line in plan.rationale:
            print(f"      - {line}")
        for line in plan.warnings:
            print(f"      ! {line}")
        plans.append(asdict(plan))

    if args.json:
        out = _results("fit.json")
        out.write_text(json.dumps({"hardware": asdict(hw), "plans": plans}, indent=2))
        print(f"-> {out}")
    return 0


def cmd_scale(args: argparse.Namespace) -> int:
    """Compare one wide server against several narrow ones at equal load."""
    path = fetch_mod.resolve(args.model)
    corpus = bench_mod.build_corpus(n=args.requests, shared_prefix=not args.no_shared_prefix)
    cores = psutil.cpu_count(logical=False) or 12
    out = _results(f"{args.model}-scale.jsonl")

    header = (f"{'topology':<10} {'inst':>4} {'slots':>5} {'thr':>4} {'conc':>5} "
              f"{'out tok/s':>10} {'req/min':>8} {'ttft p50':>9} {'rss GB':>7}")
    print(header, flush=True)
    print("-" * len(header), flush=True)

    for spec in [s.strip() for s in args.topology.split(",") if s.strip()]:
        instances, slots, pinned = bench_mod.parse_topology(spec)
        # Splitting threads is the point: N instances at the full core count
        # oversubscribe the box and each one starves the others.
        threads = pinned or max(1, cores // instances)
        conc = max(1, args.concurrency // instances)
        warmup = slots if args.warmup is None else args.warmup

        with ExitStack() as stack:
            servers = [
                stack.enter_context(bench_mod.server_for(
                    path, slots=slots, threads=threads, ctx_per_slot=args.ctx_per_slot,
                    kv_quant=args.kv_quant, flash_attn=args.flash_attn,
                    log_path=_results(f"{args.model}-scale-{spec}.server.log"),
                ))
                for _ in range(instances)
            ]
            row = asyncio.run(bench_mod.run_topology(
                servers, args.model, corpus, conc,
                repeats=args.repeats, warmup=warmup,
            ))
        row["topology"] = spec
        row["at"] = time.time()
        with out.open("ab") as fh:
            fh.write(_jsonl(row))
        print(f"{spec:<10} {row['instances']:>4} {row['slots_per_instance']:>5} "
              f"{row['threads_per_instance']:>4} {row['total_concurrency']:>5} "
              f"{row['output_tok_s']:>10.1f} {row['completed_per_min']:>8.1f} "
              f"{row['ttft_p50_s']:>9.2f} {row['rss_total_gb']:>7.1f}", flush=True)

    print(f"\nappended to {out}")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    hw = fit_mod.probe(weights_dir())
    paths: dict[str, Path] = {}
    for key in MODELS:
        try:
            paths[key] = fetch_mod.resolve(key)
        except SystemExit:
            continue
    rows = report_mod.rank(results_dir(), hw, paths)
    print(report_mod.format_table(rows))
    print()
    for line in report_mod.recommend(rows):
        print(f"  {line}")
    return 0


def main(argv: list[str] | None = None) -> int:
    load_env_file()
    parser = argparse.ArgumentParser(prog="python -m istari.bench")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("fetch", help="download weights from the Hub")
    p.add_argument("--set", default="broad", choices=sorted(SETS))
    p.add_argument("--model", action="append", default=[], help="repeatable; overrides --set")
    p.set_defaults(func=cmd_fetch)

    p = sub.add_parser("verify", help="run the tool-calling gate against a downloaded model")
    p.add_argument("--model", required=True, choices=sorted(MODELS))
    p.add_argument("--ctx", type=int, default=8192)
    p.add_argument("--threads", type=int, default=12)
    p.add_argument("--kv-quant", default="f16")
    p.add_argument("--flash-attn", default=None, choices=["on", "off", "auto"])
    p.add_argument("--slots", type=int, default=1,
                   help="llama-server slots; verdicts may be config-sensitive")
    p.add_argument("--repeats", type=int, default=3,
                   help="attempts per live check; one sample is a coin flip")
    p.add_argument("--threshold", type=float, default=0.8,
                   help="per-check success rate required to pass")
    p.set_defaults(func=cmd_verify)

    p = sub.add_parser("bench", help="serving throughput/latency sweep")
    p.add_argument("--model", required=True, choices=sorted(MODELS))
    p.add_argument("--slots", default="1,2,4")
    p.add_argument("--concurrency", default="1,2,4,8")
    p.add_argument("--threads", type=int, default=12)
    p.add_argument("--kv-quant", default="f16")
    p.add_argument("--flash-attn", default=None, choices=["on", "off", "auto"])
    p.add_argument("--ctx-per-slot", type=int, default=4096)
    p.add_argument("--requests", type=int, default=20)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--no-shared-prefix", action="store_true")
    p.set_defaults(func=cmd_bench)

    p = sub.add_parser("raw", help="stage A: llama-bench compute ceiling")
    p.add_argument("--model", required=True, choices=sorted(MODELS))
    p.add_argument("--prompt", type=int, default=2048)
    p.add_argument("--gen", type=int, default=512)
    p.add_argument("--threads", default="12")
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--kv-quant", default="f16", help="f16 | q8_0 | q4_0")
    p.add_argument("--flash-attn", default=None, choices=["on", "off", "auto"])
    p.set_defaults(func=cmd_raw)

    p = sub.add_parser("fit", help="probe this machine and plan a serving config")
    p.add_argument("--model", action="append", default=[], help="repeatable; default all")
    p.add_argument("--ctx", type=int, default=4096, help="context per slot")
    p.add_argument("--json", action="store_true", help="also write bench-results/fit.json")
    p.set_defaults(func=cmd_fit)

    p = sub.add_parser("scale", help="one wide server vs several narrow ones")
    p.add_argument("--model", required=True, choices=sorted(MODELS))
    p.add_argument("--topology", default="1x4,2x2,4x1",
                   help="comma-separated NxS specs; '2x2@12' pins threads per instance")
    p.add_argument("--concurrency", type=int, default=4,
                   help="TOTAL in-flight requests, split evenly across instances")
    p.add_argument("--ctx-per-slot", type=int, default=4096)
    p.add_argument("--kv-quant", default="f16")
    p.add_argument("--flash-attn", default=None, choices=["on", "off", "auto"])
    p.add_argument("--requests", type=int, default=4)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--warmup", type=int, default=None,
                   help="defaults to slots per instance, so every slot is warm")
    p.add_argument("--no-shared-prefix", action="store_true")
    p.set_defaults(func=cmd_scale)

    p = sub.add_parser("report", help="rank models for this machine from bench-results")
    p.set_defaults(func=cmd_report)

    args = parser.parse_args(argv)
    return int(args.func(args))
