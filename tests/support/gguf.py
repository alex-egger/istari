"""A GGUF file written byte for byte, so the reader is tested without weights.

write_gguf takes the key-value pairs a header holds; pairs builds the ones a
model of a given shape would have, and is what the KV arithmetic is checked
against.
"""

from __future__ import annotations

import struct
from pathlib import Path

from istari.bench import gguf


def _encode(type_id: int, value) -> bytes:
    if type_id == gguf.STRING:
        raw = value.encode()
        return struct.pack("<Q", len(raw)) + raw
    if type_id == gguf.ARRAY:
        elem, items = value
        out = struct.pack("<I", elem) + struct.pack("<Q", len(items))
        if elem == gguf.STRING:
            for item in items:
                raw = item.encode()
                out += struct.pack("<Q", len(raw)) + raw
        else:
            fmt = gguf._SCALARS[elem][0]  # the module's own format table
            out += struct.pack(f"<{len(items)}{fmt[1:]}", *items)
        return out
    return struct.pack(gguf._SCALARS[type_id][0], value)


def write_gguf(path: Path, kv: list[tuple[str, int, object]]) -> Path:
    out = bytearray(b"GGUF")
    out += struct.pack("<I", 3)          # version
    out += struct.pack("<Q", 0)          # tensor count
    out += struct.pack("<Q", len(kv))
    for key, type_id, value in kv:
        raw = key.encode()
        out += struct.pack("<Q", len(raw)) + raw
        out += struct.pack("<I", type_id)
        out += _encode(type_id, value)
    path.write_bytes(bytes(out))
    return path


def pairs(*, arch: str = "llama", layers: int = 32, heads: int = 32,
          kv_heads: int | None = 8, embed: int = 4096, key_length: int | None = None,
          value_length: int | None = None,
          extra: tuple = ()) -> list[tuple[str, int, object]]:
    out: list[tuple[str, int, object]] = [
        ("general.architecture", gguf.STRING, arch),
        (f"{arch}.block_count", gguf.UINT32, layers),
        (f"{arch}.embedding_length", gguf.UINT32, embed),
        (f"{arch}.attention.head_count", gguf.UINT32, heads),
    ]
    if kv_heads is not None:
        out.append((f"{arch}.attention.head_count_kv", gguf.UINT32, kv_heads))
    if key_length is not None:
        out.append((f"{arch}.attention.key_length", gguf.UINT32, key_length))
    if value_length is not None:
        out.append((f"{arch}.attention.value_length", gguf.UINT32, value_length))
    return out + list(extra)
