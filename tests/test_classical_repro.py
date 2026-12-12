"""The frozen configs reproduce their validation evidence exactly (skipped until S2 has frozen
them and the development features are cached). This is the "train from frozen configs without
searching again" check of S2's done-when, on the real data."""

import numpy as np
import pytest

from solar_fault_classification.classical import freeze
from solar_fault_classification.classical.data import load_dev
from solar_fault_classification.classical.factory import ClassicalTrainer
from solar_fault_classification.evaluation import cv
from solar_fault_classification.features import catalog
from solar_fault_classification.features.catalog import FeatureSpec
from solar_fault_classification.paths import CLASSES, RAW_IMAGES, RESULTS
from solar_fault_classification.runtime import MAIN_SEED

FROZEN = freeze.read_frozen() if freeze.FROZEN_DIR.exists() else {}
pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(
        not FROZEN or not RAW_IMAGES.is_dir() or not (RESULTS / "data" / "split.csv").exists(),
        reason="needs the frozen S2 configs, data/raw and results/data",
    ),
]
CHEAP = ("logreg", "knn", "dtree")


@pytest.fixture(scope="module")
def dev():
    return load_dev()


@pytest.mark.parametrize("model_id", [m for m in FROZEN if FROZEN[m]["algorithm"] in CHEAP])
def test_frozen_config_reproduces_its_oof_accuracy(model_id, dev):
    entry = FROZEN[model_id]
    spec = FeatureSpec.from_dict(entry["feature"])
    X = catalog.get_features([spec], dev.items)[spec.key]
    config = {k: v for k, v in entry["config"].items() if k != "feature"}
    trainer = ClassicalTrainer(config, MAIN_SEED)
    oof = cv.run_cv(trainer, X, dev.labels, dev.groups, dev.folds, n_jobs=4)
    acc = float(np.mean(cv.repeat_scores(oof, dev.labels, len(CLASSES))["accuracy"]))
    assert acc == entry["evidence"]["acc_mean"]


@pytest.mark.parametrize("model_id", list(FROZEN))
def test_saved_models_load_with_the_allowlist(model_id):
    path = freeze.TRAINED_DIR / model_id / "model.skops"
    if not path.exists():
        pytest.skip("models not trained yet (run `solar-fault train-classical`)")
    model = freeze.load_model(path)
    assert list(model.classes_) == list(range(len(CLASSES)))
