"""Frozen configs, saved models (skops with an allowlist), baselines and the dev-only data."""

import numpy as np
import pandas as pd
import pytest
import skops.io as sio
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from solar_fault_classification.classical import baselines, data, freeze
from solar_fault_classification.classical.factory import ClassicalTrainer

CONFIGS = {
    "logreg": {"algorithm": "logreg", "prep": "l2+std", "C": 0.1, "class_weight": "balanced"},
    "svm": {
        "algorithm": "svm",
        "prep": "std+pca8",
        "kernel": "rbf",
        "C": 3.0,
        "gamma_mult": 1.0,
        "class_weight": None,
    },
    "knn": {
        "algorithm": "knn",
        "prep": "std+pca8w",
        "k": 5,
        "weights": "distance",
        "metric": "cosine",
    },
    "dtree": {
        "algorithm": "dtree",
        "prep": "std+pca8",
        "criterion": "entropy",
        "ccp_alpha": 0.001,
        "class_weight": "balanced",
    },
    "mlp": {
        "algorithm": "mlp",
        "prep": "std",
        "hidden": [32, 32],
        "activation": "tanh",
        "alpha": 1e-3,
        "lr": 1e-3,
        "batch": 32,
        "epochs": 5,
        "class_weight": "balanced",
    },
}


def _data():
    X, y = make_classification(
        n_samples=300,
        n_features=40,
        n_informative=20,
        n_classes=6,
        n_clusters_per_class=1,
        random_state=0,
    )
    return X, y, np.arange(300) // 2


@pytest.mark.parametrize("name", list(CONFIGS))
def test_saved_model_loads_and_predicts_identically(name, tmp_path):
    X, y, g = _data()
    model = ClassicalTrainer(CONFIGS[name], seed=0).fit(X, y, g)
    path = freeze.save_model(model, tmp_path / name, meta={"model_id": name})
    loaded = freeze.load_model(path)
    assert np.array_equal(loaded.predict_proba(X), model.predict_proba(X))


class Unexpected(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X


def test_loading_refuses_types_outside_the_allowlist(tmp_path):
    X, y, _ = _data()
    model = make_pipeline(Unexpected(), LogisticRegression(max_iter=500)).fit(X, y)
    path = tmp_path / "m" / "model.skops"
    path.parent.mkdir()
    sio.dump(model, path)
    with pytest.raises(ValueError, match="Unexpected"):
        freeze.load_model(path)


def test_frozen_config_round_trip_and_no_silent_overwrite(tmp_path):
    entry = {
        "model_id": "knn",
        "algorithm": "knn",
        "track": "own",
        "aliases": ["knn-common"],
        "feature": {"kind": "pixels", "pixels": 16},
        "config": CONFIGS["knn"] | {"feature": "pixels16"},
        "evidence": {"acc_mean": 0.81},
    }
    freeze.write_frozen(entry, tmp_path)
    assert freeze.read_frozen(tmp_path)["knn"] == entry
    with pytest.raises(FileExistsError):
        freeze.write_frozen(entry, tmp_path)
    freeze.write_frozen(entry | {"evidence": {"acc_mean": 0.82}}, tmp_path, refreeze=True)
    assert freeze.read_frozen(tmp_path)["knn"]["evidence"]["acc_mean"] == 0.82


def test_aliases_resolve_to_their_frozen_entry(tmp_path):
    entry = {"model_id": "svm", "aliases": ["svm-common"], "config": {}, "feature": {}}
    freeze.write_frozen(entry, tmp_path)
    frozen = freeze.read_frozen(tmp_path)
    assert freeze.resolve(frozen, "svm-common")["model_id"] == "svm"
    with pytest.raises(KeyError):
        freeze.resolve(frozen, "nope")


def test_majority_baseline_predicts_the_most_common_training_class():
    t = baselines.BaselineTrainer("majority")
    model = t.fit(np.zeros((5, 1)), np.array([2, 2, 1, 0, 2]), np.arange(5))
    assert t.scores(model, np.zeros((3, 1))).argmax(axis=1).tolist() == [2, 2, 2]


def test_attribute_baseline_ignores_levels_unseen_in_training():
    X = np.array([["a", "x"], ["a", "y"], ["b", "x"], ["b", "y"]] * 5, dtype=object)
    y = np.array([0, 0, 1, 1] * 5)
    t = baselines.BaselineTrainer("attributes")
    model = t.fit(X, y, np.arange(20))
    p = t.scores(model, np.array([["c", "x"], ["a", "x"]], dtype=object))  # "c" never seen
    assert p.shape == (2, 2) and p[1].argmax() == 0


def test_dev_rows_keeps_development_images_in_their_order():
    dev = ["b.jpg", "a.jpg"]
    table = pd.DataFrame({"relpath": ["a.jpg", "t.jpg", "b.jpg"], "v": [1, 2, 3]})
    out = data.dev_rows(table, dev)
    assert out["relpath"].tolist() == ["b.jpg", "a.jpg"] and out["v"].tolist() == [3, 1]


def test_dev_rows_refuses_a_table_missing_a_development_image():
    with pytest.raises(ValueError):
        data.dev_rows(pd.DataFrame({"relpath": ["a.jpg"]}), ["a.jpg", "b.jpg"])
