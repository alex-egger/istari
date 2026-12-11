"""Download GGUF weights and record exactly what we got.

The manifest is the provenance record: repo, filename, size, sha256. Later
phases use it to prove that a benchmark cell ran against a known weight file.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

from huggingface_hub import hf_hub_download

from .models import MODELS, ModelSpec, weights_dir

MANIFEST = "manifest.json"


def sha256(path: Path, chunk: int = 8 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def load_manifest(root: Path | None = None) -> dict[str, dict]:
    path = (root or weights_dir()) / MANIFEST
    return json.loads(path.read_text()) if path.exists() else {}


def save_manifest(entries: dict[str, dict], root: Path | None = None) -> Path:
    path = (root or weights_dir()) / MANIFEST
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(entries, indent=2, sort_keys=True))
    return path


def _record_path(path: Path, root: Path) -> str:
    """The path as it is written into the manifest.

    Relative to the weights root whenever the file is inside it, so a manifest
    that is committed carries no machine's home directory and still resolves on
    another one.
    """
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(path)


def fetch(spec: ModelSpec, root: Path | None = None) -> dict:
    base = Path(root) if root is not None else weights_dir()
    dest = base / spec.key
    dest.mkdir(parents=True, exist_ok=True)
    path = Path(hf_hub_download(repo_id=spec.repo, filename=spec.filename, local_dir=dest))
    return {
        "key": spec.key,
        "repo": spec.repo,
        "filename": spec.filename,
        "path": _record_path(path, base),
        "size_bytes": path.stat().st_size,
        "sha256": sha256(path),
        "fetched_at": time.time(),
    }


def fetch_keys(keys: list[str], root: Path | None = None) -> dict[str, dict]:
    manifest = load_manifest(root)
    for key in keys:
        spec = MODELS[key]
        print(f"-> {key}: {spec.repo} / {spec.filename}", flush=True)
        manifest[key] = fetch(spec, root)
        save_manifest(manifest, root)
        print(f"   {manifest[key]['size_bytes'] / 2**30:.2f} GB ok", flush=True)
    return manifest


def resolve(key: str, root: Path | None = None) -> Path:
    """Absolute path to a downloaded weight file, or a clear error."""
    base = Path(root) if root is not None else weights_dir()
    entry = load_manifest(root).get(key)
    if entry is None:
        raise SystemExit(f"{key} is not in the manifest - run 'python -m istari.bench fetch' first")
    recorded = Path(entry["path"])
    # A relative entry is relative to the weights root; an absolute one is a
    # manifest written before paths were recorded that way, and still resolves.
    path = recorded if recorded.is_absolute() else base / recorded
    if not path.exists():
        raise SystemExit(f"{key} is in the manifest but {path} is missing")
    return path
