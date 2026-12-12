"""Model configs → sklearn pipelines for the five algorithms."""

import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.decomposition import PCA
from sklearn.preprocessing import Normalizer, StandardScaler

from solar_fault_classification.classical import factory
from solar_fault_classification.classical.factory import ClassicalTrainer


def _data(n=300, d=40, classes=6, weights=None, seed=0):
    X, y = make_classification(
        n_samples=n,
        n_features=d,
        n_informative=20,
        n_classes=classes,
        n_clusters_per_class=1,
        weights=weights,
        random_state=seed,
    )
    return X, y, np.arange(n) // 2


CONFIGS = {
    "logreg": {"algorithm": "logreg", "prep": "std", "C": 0.1, "class_weight": "balanced"},
    "svm": {
        "algorithm": "svm",
        "prep": "std",
        "kernel": "rbf",
        "C": 3.0,
        "gamma_mult": 1.0,
        "class_weight": None,
    },
    "knn": {"algorithm": "knn", "prep": "l2", "k": 5, "weights": "distance", "metric": "cosine"},
    "dtree": {
        "algorithm": "dtree",
        "prep": "std+pca8",
        "criterion": "gini",
        "ccp_alpha": 0.001,
        "class_weight": "balanced",
    },
    "mlp": {
        "algorithm": "mlp",
        "prep": "std",
        "hidden": [32],
        "activation": "relu",
        "alpha": 1e-3,
        "lr": 1e-3,
        "batch": 32,
        "epochs": 30,
        "class_weight": None,
    },
}


@pytest.mark.parametrize("name", list(CONFIGS))
def test_every_algorithm_gives_probabilities_over_all_classes(name):
    X, y, g = _data()
    t = ClassicalTrainer(CONFIGS[name], seed=0)
    model = t.fit(X, y, g)
    p = t.scores(model, X)
    assert p.shape == (300, 6)
    assert np.allclose(p.sum(axis=1), 1.0)


@pytest.mark.parametrize("name", list(CONFIGS))
def test_fits_are_repeatable(name):
    X, y, g = _data()
    a = ClassicalTrainer(CONFIGS[name], seed=0)
    b = ClassicalTrainer(CONFIGS[name], seed=0)
    assert np.array_equal(a.scores(a.fit(X, y, g), X), b.scores(b.fit(X, y, g), X))


def test_calibrated_svm_predicts_the_same_classes_as_the_raw_svm():
    X, y, g = _data(n=400, seed=3)
    raw = ClassicalTrainer(CONFIGS["svm"], seed=0, calibrate=False)
    cal = ClassicalTrainer(CONFIGS["svm"], seed=0, calibrate=True)
    assert raw.kind == "decision" and cal.kind == "proba"
    raw_model = raw.fit(X, y, g)
    d = raw.scores(raw_model, X)
    p = cal.scores(cal.fit(X, y, g), X)
    assert np.array_equal(d.argmax(axis=1), p.argmax(axis=1))
    assert np.array_equal(d.argmax(axis=1), raw_model.predict(X))  # break_ties=True


def test_svm_calibration_folds_keep_groups_together():
    X, y, _ = _data(n=300)
    groups = np.arange(300) // 3
    model = ClassicalTrainer(CONFIGS["svm"], seed=0).fit(X, y, groups)
    assert len(model.cv) == 5
    for train, test in model.cv:
        assert not set(groups[train]) & set(groups[test])


def test_mlp_trains_for_exactly_the_given_epochs():
    X, y, g = _data()
    model = ClassicalTrainer(CONFIGS["mlp"], seed=0).fit(X, y, g)
    assert model.named_steps["clf"].n_iter_ == 30


def test_balanced_mlp_uses_sample_weights():
    X, y, g = _data(weights=[0.5, 0.3, 0.1, 0.04, 0.03, 0.03], seed=1)
    plain = ClassicalTrainer(CONFIGS["mlp"], seed=0)
    bal = ClassicalTrainer(CONFIGS["mlp"] | {"class_weight": "balanced"}, seed=0)
    assert not np.array_equal(plain.scores(plain.fit(X, y, g), X), bal.scores(bal.fit(X, y, g), X))


def test_rbf_gamma_is_a_multiple_of_one_over_the_input_dimension():
    pipe = factory.build_pipeline(CONFIGS["svm"] | {"prep": "std+pca8", "gamma_mult": 2.0}, 40, 0)
    assert pipe.named_steps["clf"].gamma == pytest.approx(0.25)
    pipe = factory.build_pipeline(CONFIGS["svm"] | {"gamma_mult": 2.0}, 40, 0)
    assert pipe.named_steps["clf"].gamma == pytest.approx(0.05)


def test_preprocessing_strings():
    steps = [type(s).__name__ for _, s in factory.make_prep("l2+std", 0)]
    assert steps == ["Normalizer", "StandardScaler"]
    (_, scaler), (_, pca) = factory.make_prep("std+pca16w", 0)
    assert isinstance(scaler, StandardScaler) and isinstance(pca, PCA)
    assert pca.n_components == 16 and pca.whiten
    assert factory.make_prep("none", 0) == []
    assert isinstance(factory.make_prep("l2", 0)[0][1], Normalizer)
    with pytest.raises(ValueError):
        factory.make_prep("std+magic", 0)


def test_unknown_algorithm_is_refused():
    with pytest.raises(ValueError):
        factory.build_pipeline({"algorithm": "forest", "prep": "std"}, 10, 0)
