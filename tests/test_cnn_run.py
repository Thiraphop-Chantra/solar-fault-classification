"""The frozen CNN config file and the ``train-cnn`` command layer (D30, D31)."""

import pytest
import yaml

from solar_fault_classification import cli
from solar_fault_classification.classical.freeze import read_frozen
from solar_fault_classification.cnn import freeze as F
from solar_fault_classification.cnn import run as RUN
from solar_fault_classification.cnn.train import CNNConfig


def _entry():
    cfg = CNNConfig(backbone="efficientnet_b0", img_size=32, epochs=2, batch=4)
    return {
        "model_id": "cnn",
        "algorithm": "cnn",
        "config": cfg.to_dict(),
        "config_hash": cfg.hash(),
        "eval_variant": {"name": "V3", "views": ["centre", "centre-flip"]},
        "final_seeds": {"cnn": 5, "cnn-seed1": 6},
        "evidence": {"acc_mean": 0.9},
    }


def test_the_frozen_cnn_round_trips_and_is_never_silently_replaced(tmp_path):
    path = tmp_path / "cnn_frozen.yaml"
    F.write_frozen_cnn(_entry(), path)
    back = F.read_frozen_cnn(path)
    assert back["config_hash"] == _entry()["config_hash"]
    assert F.frozen_config(back) == CNNConfig.from_dict(_entry()["config"])
    with pytest.raises(FileExistsError):
        F.write_frozen_cnn(_entry() | {"evidence": {"acc_mean": 0.5}}, path)
    F.write_frozen_cnn(_entry() | {"evidence": {"acc_mean": 0.5}}, path, refreeze=True)
    assert yaml.safe_load(path.read_text())["evidence"]["acc_mean"] == 0.5


def test_a_frozen_cnn_whose_hash_does_not_match_its_config_is_refused(tmp_path):
    path = tmp_path / "cnn_frozen.yaml"
    F.write_frozen_cnn(_entry() | {"config_hash": "0" * 16}, path)
    with pytest.raises(ValueError):
        F.frozen_config(F.read_frozen_cnn(path))


def test_the_default_frozen_cnn_path_is_outside_the_s2_frozen_folder():
    assert F.FROZEN_CNN.parent.name == "models" and "frozen" not in F.FROZEN_CNN.parent.parts[-1:]
    assert sorted(read_frozen()) == ["dtree", "knn", "logreg", "mlp", "svm"]


def test_pause_and_resume_commands_set_and_clear_the_flag(tmp_path, monkeypatch):
    monkeypatch.setattr(RUN, "STORE", tmp_path / "runs")
    assert cli.main(["train-cnn", "--pause"]) == 0
    assert (tmp_path / "runs" / "PAUSE").exists()
    assert RUN.status()["paused"] is True
    assert cli.main(["train-cnn", "--resume"]) == 0
    assert not (tmp_path / "runs" / "PAUSE").exists()


def test_status_counts_records_and_open_checkpoints(tmp_path, monkeypatch):
    store = tmp_path / "runs"
    (store / "abc" / "s5").mkdir(parents=True)
    (store / "abc" / "s5" / "r0f0.json").write_text(
        '{"fit_seconds": 3600, "eval_seconds": 0, "workers": 1}'
    )
    (store / "ckpt").mkdir()
    (store / "ckpt" / "abc_s5_r0f1.pt").write_bytes(b"")
    monkeypatch.setattr(RUN, "STORE", store)
    st = RUN.status()
    assert st["records"] == 1 and st["open_checkpoints"] == ["abc_s5_r0f1.pt"]
    assert st["used_hours"] == pytest.approx(1.0) and st["paused"] is False
