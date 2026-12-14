"""The registry of candidate weights, and the directories weights and results live in.

The registry is a claim about what exists on the Hub. The directories follow
the environment when it names another place, and otherwise anchor at the
checkout - or at the working directory when the package is installed rather
than run from source.
"""

from __future__ import annotations

from pathlib import Path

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


def test_a_source_checkout_still_anchors_at_the_repo_root(repo_root):
    assert models_mod._anchor_root(Path(models_mod.__file__)) == models_mod.REPO_ROOT
    assert models_mod.REPO_ROOT == repo_root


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


def test_results_dir_honours_env(monkeypatch, tmp_path):
    monkeypatch.setenv("ISTARI_RESULTS_DIR", str(tmp_path / "custom"))
    assert models_mod.results_dir() == tmp_path / "custom"


def test_results_dir_defaults_to_repo_bench_results(monkeypatch):
    monkeypatch.delenv("ISTARI_RESULTS_DIR", raising=False)
    assert models_mod.results_dir() == models_mod.REPO_ROOT / "bench-results"
