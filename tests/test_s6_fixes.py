"""S6: portability and hygiene fixes. None of them changes a number of any model.

* results and records name files relative to the project, not this machine's home folder;
* the prediction CSV keeps width and height as integers and names skipped files relatively;
* the CNN pipeline module imports on Windows (no ``resource`` module there);
* the one-command pipeline checks its inputs before training and can run without the strict
  bit-identity checks on other platforms (``--no-strict``);
* ``freeze-manifest --verify --files-only`` checks the shipped files without the raw data.
"""

from __future__ import annotations

import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from solar_fault_classification import cli
from solar_fault_classification import predict as P
from solar_fault_classification.paths import PROJECT_ROOT, RESULTS, rel_to_root

# --- paths inside the project are written relative to it -----------------------------------


def test_paths_inside_the_project_are_written_relative_to_it():
    assert rel_to_root(PROJECT_ROOT / "models" / "trained" / "cnn") == "models/trained/cnn"
    assert (
        rel_to_root(str(PROJECT_ROOT / "results" / "test" / "cost.csv")) == "results/test/cost.csv"
    )


def test_paths_outside_the_project_are_kept_as_given(tmp_path):
    assert rel_to_root(tmp_path / "x.skops") == str(tmp_path / "x.skops")


def test_the_cost_table_names_model_files_relative_to_the_project():
    from solar_fault_classification import holdout as H

    f = PROJECT_ROOT / "models" / "trained" / "classical" / "logreg" / "model.skops"
    row = H._cost_row("logreg", seconds=2.0, n_images=4, files=[f])
    assert json.loads(row["files"]) == ["models/trained/classical/logreg/model.skops"]
    assert row["seconds_per_image"] == 0.5
    assert row["n_images"] == 4
    assert row["bytes"] == (f.stat().st_size if f.exists() else 0)


def test_the_final_fit_record_names_the_models_folder_relative_to_the_project():
    from solar_fault_classification.cnn import run as cnn_run

    models = [{"model_id": "cnn", "sha256": "x"}]
    summary = cnn_run.final_summary(models, PROJECT_ROOT / "models" / "trained" / "cnn")
    assert summary == {"models": models, "models_dir": "models/trained/cnn"}


def test_no_tracked_text_file_holds_a_home_folder_path():
    if not (PROJECT_ROOT / ".git").exists():
        pytest.skip("not a git checkout (an extracted copy)")
    names = subprocess.run(
        ["git", "ls-files", "-z"], cwd=PROJECT_ROOT, capture_output=True, check=True
    ).stdout.split(b"\0")
    needles = {("/" + "Users" + "/").encode(), str(Path.home()).encode()}
    found = []
    for name in filter(None, names):
        path = PROJECT_ROOT / name.decode()
        if not path.is_file():
            continue
        data = path.read_bytes()
        if b"\0" in data[:8192]:  # binary
            continue
        found += [f"{name.decode()}: {n.decode()}" for n in needles if n in data]
    assert found == []


# --- the prediction CSV ---------------------------------------------------------------------


class _Uniform(P.Predictor):
    model_id = "uniform"

    def files(self):
        return []

    def predict(self, items, images):
        return np.full((len(images), 6), 1 / 6)


def _mixed_folder(tmp_path: Path) -> Path:
    folder = tmp_path / "pictures"
    folder.mkdir()
    Image.new("RGB", (40, 30), (120, 80, 40)).save(folder / "a.png")
    (folder / "b.png").write_text("not a picture", "utf-8")
    return folder


def test_width_and_height_stay_integers_when_another_file_is_skipped(tmp_path):
    df = P.predict_folder(_mixed_folder(tmp_path), predictor=_Uniform())
    lines = P.write_predictions(df, tmp_path / "out.csv").read_text("utf-8").splitlines()
    ok = next(line for line in lines if line.startswith("a.png,"))
    skipped = next(line for line in lines if line.startswith("b.png,"))
    assert ok.endswith(",40,30,")
    assert ",skipped:" in skipped


def test_notes_of_skipped_files_name_the_file_relative_to_the_folder(tmp_path):
    folder = _mixed_folder(tmp_path)
    df = P.predict_folder(folder, predictor=_Uniform())
    note = df.loc[df["file"] == "b.png", "note"].item()
    assert str(folder) not in note
    assert "b.png" in note


# --- Windows: no `resource` module -----------------------------------------------------------


def test_the_cnn_pipeline_module_imports_where_there_is_no_resource_module(monkeypatch):
    from solar_fault_classification.cnn import runner

    monkeypatch.setitem(sys.modules, "resource", None)  # `import resource` -> ImportError
    path = Path(runner.__file__).with_name("run.py")
    spec = importlib.util.spec_from_file_location("solar_fault_classification.cnn._run_copy", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # must not raise
    assert math.isnan(runner._peak_rss_mb())


# --- the S2 rerun's out-of-fold check ---------------------------------------------------------


def test_an_oof_mismatch_stops_a_strict_rerun_and_is_only_logged_otherwise():
    from solar_fault_classification.classical import run as s2

    logs: list[str] = []
    assert s2.check_oof("logreg", 0.9, 0.9, strict=True, log=logs.append) is True
    with pytest.raises(RuntimeError):
        s2.check_oof("logreg", 0.8, 0.9, strict=True, log=logs.append)
    assert s2.check_oof("logreg", 0.8, 0.9, strict=False, log=logs.append) is False
    assert "--no-strict" in logs[-1]


# --- the pipeline's preflight -----------------------------------------------------------------


def _ready(tmp_path: Path) -> dict:
    """Inputs of a pipeline run that is ready: raw data, weights and the CNN check record."""
    import hashlib

    raw = tmp_path / "raw"
    (raw / "Clean").mkdir(parents=True)
    (raw / "Clean" / "a.jpg").write_bytes(b"picture")
    manifest = tmp_path / "raw_manifest.csv"
    sha = hashlib.sha256(b"picture").hexdigest()
    manifest.write_text(f"relpath,sha256\nClean/a.jpg,{sha}\n", "utf-8")
    weight = tmp_path / "w.safetensors"
    weight.write_bytes(b"weights")
    record = tmp_path / "r0f0.npz"
    record.write_bytes(b"x")
    record.with_suffix(".json").write_text("{}", "utf-8")
    return {
        "raw_root": raw,
        "raw_manifest": manifest,
        "weights": [("dinov3_vitb16", weight, hashlib.sha256(b"weights").hexdigest())],
        "record": record,
        "modules": ("json",),
    }


def test_a_ready_pipeline_has_no_problems(tmp_path):
    from solar_fault_classification import preflight as PF

    assert PF.pipeline_problems(tmp_path / "out", strict=True, **_ready(tmp_path)) == []


def test_the_frozen_results_folder_is_refused_as_pipeline_output(tmp_path):
    from solar_fault_classification import preflight as PF

    problems = PF.pipeline_problems(RESULTS, strict=True, **_ready(tmp_path))
    assert any("results" in p for p in problems)


def test_missing_or_changed_inputs_are_all_reported_before_training(tmp_path):
    from solar_fault_classification import preflight as PF

    kw = _ready(tmp_path)
    (kw["raw_root"] / "Clean" / "a.jpg").unlink()
    kw["weights"][0][1].write_bytes(b"other weights")
    kw["record"].unlink()
    kw["modules"] = ("no_such_module_s6",)
    problems = PF.pipeline_problems(tmp_path / "out", strict=True, **kw)
    text = "\n".join(problems)
    assert len(problems) == 4
    assert "raw" in text and "dinov3_vitb16" in text and "r0f0" in text
    assert "no_such_module_s6" in text


def test_a_missing_check_record_does_not_matter_without_the_strict_checks(tmp_path):
    from solar_fault_classification import preflight as PF

    kw = _ready(tmp_path)
    kw["record"].unlink()
    assert PF.pipeline_problems(tmp_path / "out", strict=False, **kw) == []


def test_the_default_inputs_are_the_two_backbones_and_the_record_the_fold_check_reads():
    from solar_fault_classification import preflight as PF

    assert {key for key, _, _ in PF.needed_weights()} == {"dinov3_vitb16", "convnext_tiny"}
    rec = PF.cnn_check_record()
    assert rec.relative_to(PROJECT_ROOT).as_posix() == (
        "data/interim/s3/runs/4c89d4aafbdab046/s20261215/r0f0.npz"
    )


def test_the_pipeline_stops_before_training_when_the_preflight_finds_a_problem(
    tmp_path, monkeypatch
):
    from solar_fault_classification import preflight as PF
    from solar_fault_classification.data import build

    monkeypatch.setattr(PF, "pipeline_problems", lambda out, strict=True: ["missing thing"])
    monkeypatch.setattr(build, "run_build", lambda **kw: pytest.fail("trained before preflight"))
    with pytest.raises(SystemExit, match="missing thing"):
        cli.main(["pipeline", "--out", str(tmp_path / "rerun")])


def test_no_strict_turns_off_both_reproduction_checks(tmp_path, monkeypatch):
    from solar_fault_classification import preflight as PF
    from solar_fault_classification.classical import run as s2_run
    from solar_fault_classification.cnn import run as cnn_run
    from solar_fault_classification.data import build, dataset

    got = {}
    monkeypatch.delenv(dataset.UNLOCK_ENV, raising=False)
    monkeypatch.setattr(
        PF, "pipeline_problems", lambda out, strict=True: got.setdefault("preflight", strict) and []
    )
    monkeypatch.setattr(build, "run_build", lambda **kw: None)
    monkeypatch.setattr(s2_run, "train_final", lambda *a, **k: got.setdefault("s2", k["strict"]))
    monkeypatch.setattr(cnn_run, "train_final", lambda *a, **k: got.setdefault("cnn", k["check"]))
    out = tmp_path / "rerun"
    assert cli.main(["pipeline", "--out", str(out), "--no-strict", "--no-figures"]) == 0
    assert got == {"preflight": False, "s2": False, "cnn": False}


# --- checking the shipped files without the raw data ------------------------------------------


def test_files_only_verification_skips_the_fingerprints(monkeypatch):
    from solar_fault_classification import manifest as mf

    got = {}

    def verify(manifest, fingerprints=True, data_dir=None):
        got["fingerprints"] = fingerprints
        return []

    monkeypatch.setattr(mf, "verify_manifest", verify)
    assert cli.main(["freeze-manifest", "--verify", "--files-only"]) == 0
    assert got == {"fingerprints": False}
