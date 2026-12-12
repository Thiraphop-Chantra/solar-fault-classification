"""The dataset API: development folds, and the locked, logged test set."""

import pandas as pd
import pytest

from solar_fault_classification.data import dataset

SPLIT = pd.DataFrame(
    {
        "relpath": ["A/1.jpg", "A/2.jpg", "B/1.jpg", "B/2.jpg", "B/3.jpg"],
        "label": ["A", "A", "B", "B", "B"],
        "group_id": ["A/1.jpg", "A/2.jpg", "B/1.jpg", "B/1.jpg", "B/3.jpg"],
        "split": ["train", "train", "train", "train", "test"],
        "fold_r0": [0, 1, 0, 0, -1],
    }
)
IMAGES = pd.DataFrame(
    {
        "relpath": SPLIT["relpath"],
        "framing": ["cell"] * 5,
        "view": ["photo"] * 5,
        "flags": ["", "watermark", "", "", ""],
    }
)


@pytest.fixture
def data_dir(tmp_path):
    SPLIT.to_csv(tmp_path / "split.csv", index=False)
    IMAGES.to_csv(tmp_path / "images.csv", index=False)
    return tmp_path


def test_dev_table_holds_only_training_images_with_their_tags(data_dir):
    dev = dataset.dev_table(data_dir)
    assert dev["relpath"].tolist() == ["A/1.jpg", "A/2.jpg", "B/1.jpg", "B/2.jpg"]
    assert dev.loc[1, "flags"] == "watermark"


def test_cv_splits_return_positions_of_each_fold(data_dir):
    folds = dataset.cv_splits(0, data_dir)
    assert folds == [([1], [0, 2, 3]), ([0, 2, 3], [1])]


def test_test_set_is_locked_without_the_unlock_variable(data_dir, tmp_path, monkeypatch):
    monkeypatch.delenv(dataset.UNLOCK_ENV, raising=False)
    with pytest.raises(PermissionError):
        dataset.test_table("peek", data_dir, log=tmp_path / "log.csv")
    assert not (tmp_path / "log.csv").exists()


def test_every_test_access_is_logged(data_dir, tmp_path, monkeypatch):
    monkeypatch.setenv(dataset.UNLOCK_ENV, "1")
    log = tmp_path / "log.csv"
    test = dataset.test_table("final evaluation", data_dir, log=log)
    assert test["relpath"].tolist() == ["B/3.jpg"]
    rows = pd.read_csv(log)
    assert rows["purpose"].tolist() == ["final evaluation"]
    assert rows["caller"].iloc[0].startswith("test_dataset_api.py:")
