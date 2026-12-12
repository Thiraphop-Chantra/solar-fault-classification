"""The frozen-model manifest (D33): file hashes, skops zip contents that ignore timestamps, and a
verification that catches any changed file before the test set is read."""

import time
import zipfile

import numpy as np
import pandas as pd
import pytest

from solar_fault_classification import manifest as MF
from solar_fault_classification.paths import RESULTS


def _zip(path, members, when):
    with zipfile.ZipFile(path, "w") as z:
        for name, data in members.items():
            info = zipfile.ZipInfo(name, date_time=when)
            z.writestr(info, data)


def test_zip_content_hash_ignores_timestamps_but_not_contents(tmp_path):
    a, b, c = tmp_path / "a.skops", tmp_path / "b.skops", tmp_path / "c.skops"
    _zip(a, {"schema.json": b"{}", "w.npy": b"123"}, (2026, 11, 29, 10, 0, 0))
    _zip(b, {"schema.json": b"{}", "w.npy": b"123"}, (2026, 11, 30, 11, 5, 2))
    _zip(c, {"schema.json": b"{}", "w.npy": b"124"}, (2026, 11, 29, 10, 0, 0))
    assert MF.sha256_file(a) != MF.sha256_file(b)
    assert MF.zip_content_sha256(a) == MF.zip_content_sha256(b)
    assert MF.zip_content_sha256(a) != MF.zip_content_sha256(c)


def test_file_entries_record_size_hash_and_project_relative_path(tmp_path, monkeypatch):
    monkeypatch.setattr(MF, "PROJECT_ROOT", tmp_path)
    f = tmp_path / "models" / "m.safetensors"
    f.parent.mkdir()
    f.write_bytes(b"abc")
    e = MF.file_entry(f)
    assert e == {
        "path": "models/m.safetensors",
        "bytes": 3,
        "sha256": "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
    }


def test_verify_reports_every_changed_or_missing_file(tmp_path, monkeypatch):
    monkeypatch.setattr(MF, "PROJECT_ROOT", tmp_path)
    keep, change, gone = (tmp_path / n for n in ("keep.bin", "change.bin", "gone.bin"))
    for f in (keep, change, gone):
        f.write_bytes(f.name.encode())
    manifest = {
        "models": {"m": {"files": [MF.file_entry(f) for f in (keep, change, gone)]}},
        "extra_files": [MF.file_entry(keep)],
    }
    assert MF.verify_files(manifest) == []
    time.sleep(0.01)
    change.write_bytes(b"other")
    gone.unlink()
    problems = MF.verify_files(manifest)
    assert any("change.bin" in p for p in problems) and any("gone.bin" in p for p in problems)
    assert not any("keep.bin" in p for p in problems)


def test_skops_files_are_verified_by_content_so_the_same_file_rezipped_passes(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(MF, "PROJECT_ROOT", tmp_path)
    f = tmp_path / "model.skops"
    _zip(f, {"schema.json": b"{}"}, (2026, 11, 29, 10, 0, 0))
    manifest = {"models": {"m": {"files": [MF.file_entry(f)]}}}
    assert "content_sha256" in manifest["models"]["m"]["files"][0]
    _zip(f, {"schema.json": b"{}"}, (2026, 12, 1, 9, 0, 0))  # same content, new timestamp
    assert MF.verify_files(manifest, by_content=True) == []
    assert MF.verify_files(manifest, by_content=False) != []


def test_freeze_manifest_covers_every_model_the_test_evaluation_scores(tmp_path, monkeypatch):
    from solar_fault_classification import cli
    from solar_fault_classification.predict import CLASSICAL, CNNS
    from solar_fault_classification.selection import ENSEMBLES

    (tmp_path / "selection").mkdir()
    (tmp_path / "selection" / "choice.json").write_text('{"default_model": "ens-cnn-mlp"}')
    seen = {}

    def fake_build(choice, ids):
        seen["ids"] = list(ids)
        return {}

    monkeypatch.setattr(MF, "MANIFEST", tmp_path / "not-yet" / "manifest.yaml")
    monkeypatch.setattr(MF, "FROZEN_MD", tmp_path / "not-yet" / "frozen.md")
    monkeypatch.setattr(MF, "build_manifest", fake_build)
    monkeypatch.setattr(MF, "write_manifest", lambda manifest: tmp_path / "manifest.yaml")
    monkeypatch.setattr(MF, "write_frozen_md", lambda manifest, sel: tmp_path / "frozen.md")
    assert cli.main(["freeze-manifest", "--out", str(tmp_path)]) == 0
    assert seen["ids"] == [*CLASSICAL, *CNNS, *ENSEMBLES]


class _MeanColour:
    model_id = "m"

    def predict(self, items, images):
        return np.array([np.asarray(im, dtype=float).mean(axis=(0, 1)) for im in images]) / 255


def test_chunked_scoring_covers_every_item_and_changes_no_number(tmp_path):
    from PIL import Image

    paths = []
    for i in range(5):
        p = tmp_path / f"{i}.png"
        Image.new("RGB", (8, 6), (i * 40, 10, 200 - i * 30)).save(p)
        paths.append(str(p))
    items = pd.DataFrame({"relpath": [f"{i}.png" for i in range(5)], "path": paths})
    whole = MF.predict_in_chunks(_MeanColour(), items, chunk=100)
    assert whole.shape == (5, 3) and whole.dtype == np.float64
    assert MF.fingerprint(MF.predict_in_chunks(_MeanColour(), items, chunk=2)) == MF.fingerprint(
        whole
    )


@pytest.mark.skipif(not (RESULTS / "data" / "split.csv").exists(), reason="needs the S1 split")
def test_fingerprints_use_every_development_image():
    split = pd.read_csv(RESULTS / "data" / "split.csv")
    assert len(MF.fingerprint_items()) == int((split["split"] == "train").sum()) == 521


def test_frozen_md_names_every_model_with_its_settings_files_and_the_default(tmp_path):
    sel = tmp_path / "selection"
    sel.mkdir()
    pd.DataFrame(
        {
            "model_id": ["ens-cnn-mlp", "mlp", "cnn"],
            "kind": ["ensemble", "single", "single"],
            "accuracy_mean": [0.917, 0.898, 0.893],
            "accuracy_ci_low": [0.896, 0.87, 0.871],
            "accuracy_ci_high": [0.939, 0.92, 0.916],
            "balanced_accuracy_mean": [0.918, 0.901, 0.887],
            "macro_f1_mean": [0.91, 0.9, 0.88],
        }
    ).to_csv(sel / "metrics_summary.csv", index=False)
    (sel / "choice.json").write_text('{"repeats": [0, 1, 2, 3, 4]}')
    files = [{"path": "models/x.bin", "bytes": 2_000_000, "sha256": "ab" * 32}]
    manifest = {
        "created": "2026-12-02",
        "git_commit": "abc1234",
        "default_model": "ens-cnn-mlp",
        "main_nn_model": "mlp",
        "models": {
            "mlp": {"files": files, "fingerprint": "f1"},
            "cnn": {"files": files, "fingerprint": "f2"},
            "ens-cnn-mlp": {
                "files": files + files,
                "fingerprint": "f3",
                "members": ["cnn", "mlp"],
                "deploy_temperatures": {"cnn": 0.74, "mlp": 2.56},
            },
        },
        "extra_files": [{"path": "uv.lock", "sha256": "cd" * 32}],
    }
    text = MF.write_frozen_md(manifest, sel, tmp_path / "frozen.md").read_text("utf-8")
    assert "### `ens-cnn-mlp` (default)" in text and "cnn T=0.740" in text
    assert "| `ens-cnn-mlp` | ensemble | 91.7% |" in text  # controls are told apart
    assert "hidden=[512, 512]" in text and "activation=tanh" in text  # the MLP's own settings
    assert "dinov3_vitb16" in text and "512 px" in text  # its features
    assert "lr=0.0001" in text and "label_smoothing=0.1" in text  # the CNN's settings
    assert "`ens-cnn-mlp` needs 4.0 MB" in text


def test_a_fingerprint_follows_the_probabilities_bit_for_bit():
    p = np.array([[0.1, 0.9], [0.7, 0.3]])
    q = p.copy()
    q[0, 0] = np.nextafter(0.1, 1.0)
    assert MF.fingerprint(p) == MF.fingerprint(p.copy())
    assert MF.fingerprint(p) != MF.fingerprint(q)
    with pytest.raises(ValueError):
        MF.fingerprint(p.astype(np.float32))
