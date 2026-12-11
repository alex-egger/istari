"""GGUF metadata: the model's own description of its attention shape.

Only the header is parsed and tensor data is never touched, so reading a 20 GB
file costs a few kilobytes of I/O. The KV-cache arithmetic that follows is the
model's declared shape rather than a guess from its name.
"""

from __future__ import annotations

import struct
from pathlib import Path

GGUF_MAGIC = b"GGUF"

(UINT8, INT8, UINT16, INT16, UINT32, INT32, FLOAT32, BOOL, STRING, ARRAY,
 UINT64, INT64, FLOAT64) = range(13)

_SCALARS: dict[int, tuple[str, int]] = {
    UINT8: ("<B", 1), INT8: ("<b", 1), UINT16: ("<H", 2), INT16: ("<h", 2),
    UINT32: ("<I", 4), INT32: ("<i", 4), FLOAT32: ("<f", 4), BOOL: ("<?", 1),
    UINT64: ("<Q", 8), INT64: ("<q", 8), FLOAT64: ("<d", 8),
}

# Numeric arrays up to this size are kept; larger ones are tokenizer data.
MAX_ARRAY = 4096


class _Reader:
    def __init__(self, fh) -> None:
        self.fh = fh

    def scalar(self, type_id: int):
        try:
            fmt, size = _SCALARS[type_id]
        except KeyError:
            raise ValueError(f"unknown GGUF value type {type_id}") from None
        raw = self.fh.read(size)
        if len(raw) != size:
            raise ValueError("truncated GGUF metadata")
        return struct.unpack(fmt, raw)[0]

    def string(self) -> str:
        length = self.scalar(UINT64)
        raw = self.fh.read(length)
        if len(raw) != length:
            raise ValueError("truncated GGUF string")
        return raw.decode("utf-8", "replace")

    def value(self, type_id: int):
        if type_id == STRING:
            return self.string()
        if type_id == ARRAY:
            return self.array()
        return self.scalar(type_id)

    def array(self):
        elem = self.scalar(UINT32)
        count = self.scalar(UINT64)
        if elem in _SCALARS:
            fmt, size = _SCALARS[elem]
            if count <= MAX_ARRAY:
                raw = self.fh.read(size * count)
                if len(raw) != size * count:
                    raise ValueError("truncated GGUF array")
                return list(struct.unpack(f"<{count}{fmt[1:]}", raw))
            self.fh.seek(size * count, 1)
            return None
        if elem == STRING:
            for _ in range(count):
                self.fh.seek(self.scalar(UINT64), 1)
            return None
        raise ValueError(f"unsupported GGUF array element type {elem}")


def read_metadata(path: Path) -> dict:
    """Parse the GGUF header. Tensor data is never touched."""
    with open(path, "rb") as fh:
        reader = _Reader(fh)
        if fh.read(4) != GGUF_MAGIC:
            raise ValueError(f"{path} is not a GGUF file")
        version = reader.scalar(UINT32)
        if version < 2:
            raise ValueError(f"GGUF v{version} is unsupported; expected v2 or v3")
        fh.seek(8, 1)  # tensor count; only metadata is wanted
        kv_count = reader.scalar(UINT64)
        meta: dict = {}
        for _ in range(kv_count):
            key = reader.string()
            meta[key] = reader.value(reader.scalar(UINT32))
        return meta


# Bytes per cached element, including the block scale llama.cpp stores.
KV_BYTES_PER_ELEMENT: dict[str, float] = {
    "f16": 2.0,
    "bf16": 2.0,
    "q8_0": 34 / 32,
    "q5_1": 24 / 32,
    "q5_0": 22 / 32,
    "q4_1": 20 / 32,
    "q4_0": 18 / 32,
}


def _ints(value) -> list[int]:
    if value is None:
        return []
    if isinstance(value, list):
        return [int(v) for v in value]
    return [int(value)]


def kv_bytes_per_token(meta: dict, kv_quant: str = "f16") -> float:
    """Bytes of KV cache one token occupies, from the model's own metadata.

    K and V are both cached, so the cost is layers x kv_heads x (key_dim +
    value_dim) x bytes-per-element. Hybrid stacks store head_count_kv as a
    per-layer array, where a zero marks a layer that keeps no cache at all.
    """
    try:
        bpe = KV_BYTES_PER_ELEMENT[kv_quant]
    except KeyError:
        raise ValueError(f"unknown KV quantisation {kv_quant!r}") from None

    arch = meta.get("general.architecture")
    if not isinstance(arch, str):
        raise ValueError("GGUF metadata has no general.architecture")  # noqa: TRY004 - bad value, not bad type
    layers = _ints(meta.get(f"{arch}.block_count"))
    heads = _ints(meta.get(f"{arch}.attention.head_count"))
    embed = _ints(meta.get(f"{arch}.embedding_length"))
    if not layers or not heads or not embed:
        raise ValueError(f"GGUF metadata for {arch!r} lacks the attention shape")

    kv_heads = _ints(meta.get(f"{arch}.attention.head_count_kv")) or heads
    key_dim = max(_ints(meta.get(f"{arch}.attention.key_length")) or [embed[0] // heads[0]])
    value_dim = max(_ints(meta.get(f"{arch}.attention.value_length")) or [key_dim])

    if len(kv_heads) > 1:
        kv_head_total = sum(kv_heads)
    else:
        kv_head_total = kv_heads[0] * layers[0]
    return kv_head_total * (key_dim + value_dim) * bpe
