"""A cell measured against a fake whose timings are known.

MODEL, TOKENS and TOK_S are the numbers every cell test is written against;
corpus builds the prompts a cell sends and measure runs one cell on a fake
server and returns the row it produced.
"""

from __future__ import annotations

import asyncio

from istari.bench import cell
from istari.bench import corpus as corpus_mod
from tests.support.fake_llama import FakeLlama

MODEL = "qwen3.5-4b"
TOK_S = 500.0
TOKENS = 40


def corpus(n: int = 4, max_tokens: int = TOKENS) -> list[dict]:
    return corpus_mod.build_corpus(n=n, max_tokens=max_tokens)


def measure(server: FakeLlama, *, concurrency: int = 1, n: int = 4,
            repeats: int = 1, warmup: int = 0) -> dict:
    with server:
        return asyncio.run(cell.run_cell(server, MODEL, corpus(n), concurrency,
                                              repeats=repeats, warmup=warmup))
