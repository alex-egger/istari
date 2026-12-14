"""The workload: agent-shaped requests, not hello-world prompts.

What is pinned is the shape a cell sends - one system prompt reused across the
corpus, a substantial user prompt, and a schema-constrained answer - and that
the variant without a shared prefix really gives every request its own.
"""

from __future__ import annotations

from istari.bench import corpus as corpus_mod


def test_corpus_shape_and_shared_prefix():
    corpus = corpus_mod.build_corpus(n=3)
    assert len(corpus) == 3
    systems = {r["messages"][0]["content"] for r in corpus}
    assert len(systems) == 1, "shared_prefix should reuse one system prompt"
    for r in corpus:
        assert r["messages"][0]["role"] == "system"
        assert r["messages"][1]["role"] == "user"
        assert r["response_format"]["type"] == "json_schema"
        assert r["max_tokens"] > 0


def test_corpus_without_shared_prefix_differs():
    corpus = corpus_mod.build_corpus(n=3, shared_prefix=False)
    assert len({r["messages"][0]["content"] for r in corpus}) == 3


def test_corpus_prompts_are_substantial():
    # Agent traffic is long-prompt; a short corpus measures the wrong workload.
    corpus = corpus_mod.build_corpus(n=1)
    assert len(corpus[0]["messages"][1]["content"]) > 2000
