"""S4 audit: the frozen record must not be overwritten by accident."""

from __future__ import annotations

import pytest

from solar_fault_classification import cli
from solar_fault_classification import manifest as MF


def _selection(tmp_path):
    (tmp_path / "selection").mkdir()
    (tmp_path / "selection" / "choice.json").write_text('{"default_model": "ens-cnn-mlp"}')


def test_freeze_manifest_refuses_to_overwrite_an_existing_frozen_record(tmp_path, monkeypatch):
    _selection(tmp_path)
    frozen = tmp_path / "manifest.yaml"
    frozen.write_text("frozen: true\n")
    monkeypatch.setattr(MF, "MANIFEST", frozen)
    monkeypatch.setattr(MF, "FROZEN_MD", tmp_path / "frozen.md")
    monkeypatch.setattr(MF, "build_manifest", lambda *a, **k: pytest.fail("manifest rebuilt"))
    with pytest.raises(SystemExit):
        cli.main(["freeze-manifest", "--out", str(tmp_path)])
    assert frozen.read_text() == "frozen: true\n"


def test_freeze_manifest_rewrites_only_with_refreeze(tmp_path, monkeypatch):
    _selection(tmp_path)
    frozen = tmp_path / "manifest.yaml"
    frozen.write_text("frozen: true\n")
    monkeypatch.setattr(MF, "MANIFEST", frozen)
    monkeypatch.setattr(MF, "FROZEN_MD", tmp_path / "frozen.md")
    monkeypatch.setattr(MF, "build_manifest", lambda choice, ids: {})
    monkeypatch.setattr(MF, "write_manifest", lambda manifest: frozen)
    monkeypatch.setattr(MF, "write_frozen_md", lambda manifest, sel: tmp_path / "frozen.md")
    assert cli.main(["freeze-manifest", "--out", str(tmp_path), "--refreeze"]) == 0
