"""`istari bench fit`: probe this machine and plan a serving config per model.

The command reports the hardware it found and the plan for each model, and a
model that is not downloaded yet is reported rather than skipped silently.
"""

from __future__ import annotations

import argparse
import json

from istari.bench.commands import fit as fit_cmd
from tests.support.gguf import pairs, write_gguf
from tests.support.hardware import hardware


def test_cmd_fit_reports_hardware_and_plans(monkeypatch, tmp_path, capsys):
    path = write_gguf(tmp_path / "m.gguf", pairs())
    monkeypatch.setattr(fit_cmd.fetch_mod, "resolve", lambda *a, **kw: path)
    monkeypatch.setattr(fit_cmd.hardware_mod, "probe", lambda *a, **kw: hardware())
    monkeypatch.setenv("ISTARI_RESULTS_DIR", str(tmp_path))

    args = argparse.Namespace(model=["qwen3.5-4b"], ctx=4096, json=True)
    assert fit_cmd.cmd_fit(args) == 0

    out = capsys.readouterr().out
    assert "physical" in out and "fits" in out
    written = json.loads((tmp_path / "fit.json").read_text())
    assert written["hardware"]["physical_cores"] == 12
    assert written["plans"][0]["slots"] == 4
    assert written["plans"][0]["model"] == "qwen3.5-4b"


def test_cmd_fit_skips_a_model_that_is_not_downloaded(monkeypatch, tmp_path, capsys):
    def missing(*a, **kw):
        raise SystemExit("not in the manifest")

    monkeypatch.setattr(fit_cmd.fetch_mod, "resolve", missing)
    monkeypatch.setattr(fit_cmd.hardware_mod, "probe", lambda *a, **kw: hardware())
    monkeypatch.setenv("ISTARI_RESULTS_DIR", str(tmp_path))

    args = argparse.Namespace(model=["qwen3.5-4b"], ctx=4096, json=False)
    assert fit_cmd.cmd_fit(args) == 0
    assert "not downloaded" in capsys.readouterr().out
