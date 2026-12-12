"""The command line pins the math libraries' threads before any command runs."""

import os

import pytest

from solar_fault_classification import cli


def test_cli_pins_math_threads_before_running_anything(monkeypatch):
    monkeypatch.setenv("VECLIB_MAXIMUM_THREADS", "7")
    monkeypatch.setenv("OMP_NUM_THREADS", "7")
    with pytest.raises(SystemExit):
        cli.main(["--help"])
    assert os.environ["VECLIB_MAXIMUM_THREADS"] == "1"
    assert os.environ["OMP_NUM_THREADS"] == "1"


def test_s2_commands_are_registered():
    for cmd in ("features", "train-classical", "pipeline"):
        with pytest.raises(SystemExit) as e:
            cli.main([cmd, "--help"])
        assert e.value.code == 0


def test_s3_commands_are_registered():
    s3 = ("train-cnn", "explain", "select-models", "freeze-manifest", "evaluate-test")
    for cmd in (*s3, "test-errors", "predict"):
        with pytest.raises(SystemExit) as e:
            cli.main([cmd, "--help"])
        assert e.value.code == 0, cmd


def test_the_pipeline_check_retrains_into_its_own_folders_and_logs_a_check(tmp_path, monkeypatch):
    from solar_fault_classification import holdout
    from solar_fault_classification import manifest as mf
    from solar_fault_classification.classical import run as s2_run
    from solar_fault_classification.cnn import run as cnn_run
    from solar_fault_classification.data import build, dataset

    calls = {}

    def check(manifest, models_root):
        calls["checked"] = models_root
        return []

    def evaluate(out, data_dir, **kw):
        calls["evaluated"] = (out, data_dir, kw)
        return {}

    def cnn_final(out, n_jobs, **kw):
        calls["cnn"] = kw
        return {}

    from solar_fault_classification import preflight

    monkeypatch.setattr(preflight, "pipeline_problems", lambda out, strict=True: [])
    monkeypatch.setattr(build, "run_build", lambda **kw: None)
    monkeypatch.setattr(s2_run, "train_final", lambda *a, **k: {})
    monkeypatch.setattr(cnn_run, "train_final", cnn_final)
    manifest = tmp_path / "manifest.yaml"
    manifest.write_text("models: {}\n")
    monkeypatch.setattr(mf, "MANIFEST", manifest)
    monkeypatch.setattr(holdout, "reproduction_check", check)
    monkeypatch.setattr(holdout, "evaluate_test", evaluate)
    monkeypatch.setenv(dataset.UNLOCK_ENV, "1")
    out = tmp_path / "check"
    assert cli.main(["pipeline", "--out", str(out), "--no-figures"]) == 0
    assert calls["cnn"]["image_cache"] == out / "image-cache"  # resized again from data/raw
    assert calls["cnn"]["check"] is True  # the strict fold check is on by default
    assert calls["checked"] == out / "models"
    got_out, data_dir, kw = calls["evaluated"]
    assert got_out == out and data_dir == out / "data"
    assert kw["models_root"] == out / "models" and kw["verify"] is False
    assert kw["test_cache"] == out / "features-test"  # recomputed, not the official run's cache
    assert "pipeline check" in kw["purpose"]


def test_figures_redraws_every_s3_set_from_saved_tables(tmp_path, monkeypatch):
    from solar_fault_classification.classical import data as cdata
    from solar_fault_classification.cnn import run as cnn_run
    from solar_fault_classification.viz import cnn_figures, compare_figures

    drawn = []
    for module, name in (
        (compare_figures, "make_selection_figures"),
        (compare_figures, "make_test_figures"),
        (cnn_run, "redraw_cnn_figures"),
    ):
        monkeypatch.setattr(module, name, lambda out, *a, _n=name: drawn.append(_n) or [out])
    monkeypatch.setattr(cnn_figures, "occlusion_sheets", lambda out, dev: drawn.append("occ") or [])
    monkeypatch.setattr(cdata, "load_dev", lambda data_dir: None)
    for part in ("selection", "test"):
        (tmp_path / part).mkdir()
        (tmp_path / part / "metrics_summary.csv").write_text("model_id\n")
    assert cli.main(["figures", "--out", str(tmp_path)]) == 0
    assert sorted(drawn) == sorted(
        ["make_selection_figures", "make_test_figures", "redraw_cnn_figures", "occ"]
    )
