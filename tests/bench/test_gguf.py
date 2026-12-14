"""GGUF metadata: the model's own description of its attention shape.

Only the header is parsed and the fixtures are synthesised byte for byte, so
these tests need no weights and no machine. What is pinned is that a skipped
array does not desynchronise the reader, that the KV arithmetic is right for a
shape whose answer is known by hand, and that a file which is not a GGUF - or
whose metadata is cut short - is refused rather than read.
"""

from __future__ import annotations

import pytest

from istari.bench import gguf
from tests.support.gguf import pairs, write_gguf

# ---------- metadata ----------

def test_metadata_reads_scalars_and_skips_large_arrays(tmp_path):
    path = write_gguf(tmp_path / "m.gguf", [
        ("general.architecture", gguf.STRING, "llama"),
        ("llama.block_count", gguf.UINT32, 32),
        ("tokenizer.ggml.scores", gguf.ARRAY, (gguf.FLOAT32, [0.5] * 9000)),
        ("tokenizer.ggml.tokens", gguf.ARRAY, (gguf.STRING, ["a"] * 2000)),
        ("general.name", gguf.STRING, "after the arrays"),
    ])
    meta = gguf.read_metadata(path)
    assert meta["general.architecture"] == "llama"
    assert meta["llama.block_count"] == 32
    assert meta["tokenizer.ggml.scores"] is None
    # A skipped array must not desynchronise the reader, or every key after the
    # tokenizer would silently read as garbage.
    assert meta["general.name"] == "after the arrays"


def test_small_numeric_arrays_are_kept(tmp_path):
    path = write_gguf(tmp_path / "m.gguf", [
        ("llama.attention.head_count_kv", gguf.ARRAY, (gguf.UINT32, [0, 8, 0, 8])),
    ])
    assert gguf.read_metadata(path)["llama.attention.head_count_kv"] == [0, 8, 0, 8]


def test_rejects_a_file_that_is_not_gguf(tmp_path):
    path = tmp_path / "x.gguf"
    path.write_bytes(b"NOPE" + b"\0" * 64)
    with pytest.raises(ValueError, match="not a GGUF"):
        gguf.read_metadata(path)


def test_rejects_truncated_metadata(tmp_path):
    good = write_gguf(tmp_path / "g.gguf", [("general.architecture", gguf.STRING, "llama")])
    path = tmp_path / "t.gguf"
    path.write_bytes(good.read_bytes()[:-4])
    with pytest.raises(ValueError, match="truncated"):
        gguf.read_metadata(path)


# ---------- KV arithmetic ----------

def test_kv_bytes_per_token_for_a_known_shape(tmp_path):
    meta = gguf.read_metadata(write_gguf(tmp_path / "m.gguf", pairs()))
    # 32 layers x 8 kv heads x (128 + 128) x 2 bytes = 128 KiB per token.
    assert gguf.kv_bytes_per_token(meta, "f16") == 32 * 8 * 256 * 2
    assert gguf.kv_bytes_per_token(meta, "q8_0") == pytest.approx(32 * 8 * 256 * 34 / 32)


def test_kv_falls_back_to_head_count_without_kv_heads(tmp_path):
    meta = gguf.read_metadata(write_gguf(tmp_path / "m.gguf", pairs(kv_heads=None)))
    assert gguf.kv_bytes_per_token(meta, "f16") == 32 * 32 * 256 * 2


def test_kv_honours_explicit_key_and_value_lengths(tmp_path):
    meta = gguf.read_metadata(write_gguf(
        tmp_path / "m.gguf", pairs(key_length=192, value_length=128)))
    assert gguf.kv_bytes_per_token(meta, "f16") == 32 * 8 * (192 + 128) * 2


def test_kv_sums_per_layer_arrays_and_skips_cache_free_layers(tmp_path):
    path = write_gguf(tmp_path / "m.gguf", [
        ("general.architecture", gguf.STRING, "lfm2"),
        ("lfm2.block_count", gguf.UINT32, 4),
        ("lfm2.embedding_length", gguf.UINT32, 4096),
        ("lfm2.attention.head_count", gguf.UINT32, 32),
        ("lfm2.attention.head_count_kv", gguf.ARRAY, (gguf.UINT32, [0, 8, 0, 8])),
    ])
    meta = gguf.read_metadata(path)
    # Two of four layers keep a cache; a zero must not be counted as a head.
    assert gguf.kv_bytes_per_token(meta, "f16") == 16 * 256 * 2


def test_unknown_kv_quant_is_rejected(tmp_path):
    meta = gguf.read_metadata(write_gguf(tmp_path / "m.gguf", pairs()))
    with pytest.raises(ValueError, match="unknown KV quantisation"):
        gguf.kv_bytes_per_token(meta, "q2_k")
