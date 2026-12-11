"""Stage A: the raw compute ceiling, with no HTTP and no client noise.

llama-bench measures the machine rather than the serving stack, so a number that
looks bad here is a model or a thread count, not a client.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path


def llama_bench(model: Path, prompt: int = 2048, gen: int = 512,
                threads: tuple[int, ...] = (12,), reps: int = 3,
                kv_quant: str = "f16", flash_attn: str | None = None) -> list[dict]:
    """Stage A: raw compute ceiling, no HTTP, no client noise.

    Threads default to 12 because this box has 12 physical cores. Using all 24
    logical CPUs collapses generation throughput roughly 13x - see
    bench-results/raw-*.json for the measured comparison.
    """
    rows: list[dict] = []
    for t in threads:
        argv = ["llama-bench", "-m", str(model), "-p", str(prompt), "-n", str(gen),
                "-t", str(t), "-r", str(reps), "-ctk", kv_quant, "-ctv", kv_quant,
                "-o", "json"]
        if flash_attn:
            argv += ["-fa", flash_attn]
        proc = subprocess.run(argv, capture_output=True, text=True, check=True)
        for row in json.loads(proc.stdout):
            row["threads_requested"] = t
            rows.append(row)
    return rows
