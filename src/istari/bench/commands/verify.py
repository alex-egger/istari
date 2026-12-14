"""`istari bench verify`: the empirical tool-calling gate.

A verdict is only meaningful alongside the config that produced it, so the
server settings are written into the result file rather than left in the shell
history.
"""

from __future__ import annotations

import argparse
import time

from istari.results import results_path, write_json

from .. import fetch as fetch_mod
from .. import provenance, toolcall
from .. import server as server_mod

# 0 pass, 1 fail, 2 inconclusive - so a pipeline can retry rather than delete.
EXIT_CODES = {"pass": 0, "fail": 1, "inconclusive": 2}


def cmd_verify(args: argparse.Namespace) -> int:
    path = fetch_mod.resolve(args.model)
    log = results_path(f"verify-{args.model}-np{args.slots}.server.log")
    server = server_mod.server_for(path, slots=args.slots, threads=args.threads, ctx_per_slot=args.ctx,
                                   kv_quant=args.kv_quant, flash_attn=args.flash_attn,
                                   log_path=log)
    with server:
        checks = toolcall.run_gate(server.cfg.base_url, args.model, server.props(),
                                   repeats=args.repeats, threshold=args.threshold)
    for check in checks:
        mark = "ERR " if check.error else ("PASS" if check.passed else "FAIL")
        print(f"  {mark}  {check.name:<12} {check.successes}/{check.attempts:<4} {check.detail}",
              flush=True)
    result = toolcall.verdict(checks, threshold=args.threshold)
    out = results_path(f"verify-{args.model}-np{args.slots}.json")
    write_json(out, {
        "model": args.model,
        "path": str(path),
        # A verdict is only meaningful alongside the config that produced it:
        # the 21 GB MoE passed under one config and scored 0/3 under another.
        "slots": args.slots,
        "ctx_per_slot": args.ctx,
        "threads": args.threads,
        "kv_quant": args.kv_quant,
        "flash_attn": args.flash_attn,
        "weight_sha256": provenance.weight_sha256(args.model),
        "verdict": result,
        "repeats": args.repeats,
        "threshold": args.threshold,
        "checks": toolcall.to_json(checks),
        "at": time.time(),
    })
    print(f"{args.model} np={args.slots}: {result.upper()} -> {out}", flush=True)
    return EXIT_CODES[result]
