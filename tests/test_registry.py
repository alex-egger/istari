"""Registry and provenance: models.py and fetch.py."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from istari.bench import fetch as fetch_mod
from istari.bench import models as models_mod


def test_weights_dir_honours_env(monkeypatch, tmp_path):
    monkeypatch.setenv("ISTARI_WEIGHTS_DIR", str(tmp_path / "custom"))
    assert models_mod.weights_dir() == tmp_path / "custom"


def test_weights_dir_defaults_to_repo_weights(monkeypatch):
    monkeypatch.delenv("ISTARI_WEIGHTS_DIR", raising=False)
    assert models_mod.weights_dir() == models_mod.REPO_ROOT / "weights"


def test_installed_layout_defaults_to_the_working_directory(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    installed = tmp_path / "site-packages" / "istari" / "bench" / "models.py"
    assert models_mod._anchor_root(installed) == tmp_path


def test_a_source_checkout_still_anchors_at_the_repo_root():
    assert models_mod._anchor_root(Path(models_mod.__file__)) == models_mod.REPO_ROOT
    assert models_mod.REPO_ROOT == Path(__file__).resolve().parents[1]


def test_every_model_is_well_formed():
    for key, spec in models_mod.MODELS.items():
        assert spec.key == key
        assert "/" in spec.repo, f"{key} repo should be a namespace/name pair"
        assert spec.filename.endswith(".gguf")
        assert spec.role in {"worker", "planner"}


def test_sets_reference_known_models():
    for name, keys in models_mod.SETS.items():
        assert keys, f"{name} is empty"
        for key in keys:
            assert key in models_mod.MODELS, f"{name} references unknown {key}"


def test_manifest_round_trip(tmp_path):
    entry = {"key": "x", "path": str(tmp_path / "x.gguf"), "sha256": "abc"}
    fetch_mod.save_manifest({"x": entry}, root=tmp_path)
    assert fetch_mod.load_manifest(root=tmp_path) == {"x": entry}


def test_load_manifest_missing_is_empty(tmp_path):
    assert fetch_mod.load_manifest(root=tmp_path) == {}


def test_resolve_raises_for_unknown_model(tmp_path):
    with pytest.raises(SystemExit) as exc:
        fetch_mod.resolve("nope", root=tmp_path)
    assert "not in the manifest" in str(exc.value)


def test_resolve_raises_when_file_missing(tmp_path):
    fetch_mod.save_manifest({"x": {"path": str(tmp_path / "gone.gguf")}}, root=tmp_path)
    with pytest.raises(SystemExit) as exc:
        fetch_mod.resolve("x", root=tmp_path)
    assert "missing" in str(exc.value)


def test_resolve_returns_path_when_present(tmp_path):
    weight = tmp_path / "x.gguf"
    weight.write_bytes(b"weights")
    fetch_mod.save_manifest({"x": {"path": str(weight)}}, root=tmp_path)
    assert fetch_mod.resolve("x", root=tmp_path) == weight


def test_fetch_records_provenance(monkeypatch, tmp_path):
    spec = models_mod.MODELS["qwen3.5-4b"]
    target = tmp_path / spec.key / spec.filename
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"0123456789")

    monkeypatch.setattr(fetch_mod, "hf_hub_download", lambda **kw: str(target))
    entry = fetch_mod.fetch(spec, root=tmp_path)

    assert entry["repo"] == spec.repo
    assert entry["filename"] == spec.filename
    assert entry["size_bytes"] == 10
    assert len(entry["sha256"]) == 64


def test_sha256_matches_hashlib(tmp_path):
    blob = tmp_path / "b.bin"
    payload = b"hello world" * 1000
    blob.write_bytes(payload)
    assert fetch_mod.sha256(blob) == hashlib.sha256(payload).hexdigest()


def test_results_dir_honours_env(monkeypatch, tmp_path):
    monkeypatch.setenv("ISTARI_RESULTS_DIR", str(tmp_path / "custom"))
    assert models_mod.results_dir() == tmp_path / "custom"


def test_results_dir_defaults_to_repo_bench_results(monkeypatch):
    monkeypatch.delenv("ISTARI_RESULTS_DIR", raising=False)
    assert models_mod.results_dir() == models_mod.REPO_ROOT / "bench-results"


def test_fetch_records_a_path_relative_to_the_weights_root(monkeypatch, tmp_path):
    spec = models_mod.MODELS["qwen3.5-4b"]
    target = tmp_path / spec.key / spec.filename
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"0123456789")
    monkeypatch.setattr(fetch_mod, "hf_hub_download", lambda **kw: str(target))

    entry = fetch_mod.fetch(spec, root=tmp_path)
    fetch_mod.save_manifest({spec.key: entry}, root=tmp_path)

    assert entry["path"] == f"{spec.key}/{spec.filename}", "a manifest must not carry a home directory"
    assert fetch_mod.resolve(spec.key, root=tmp_path) == target


def test_resolve_reads_a_relative_path_against_the_weights_root(tmp_path):
    weight = tmp_path / "x" / "x.gguf"
    weight.parent.mkdir(parents=True)
    weight.write_bytes(b"weights")
    fetch_mod.save_manifest({"x": {"path": "x/x.gguf"}}, root=tmp_path)
    assert fetch_mod.resolve("x", root=tmp_path) == weight


def test_resolve_still_accepts_an_absolute_manifest_path(tmp_path):
    weight = tmp_path / "x.gguf"
    weight.write_bytes(b"weights")
    fetch_mod.save_manifest({"x": {"path": str(weight)}}, root=tmp_path)
    assert fetch_mod.resolve("x", root=tmp_path) == weight
