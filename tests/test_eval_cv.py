"""The cross-validation runner every S2 model (and S3's comparison) goes through."""

import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from solar_fault_classification.evaluation import cv


def _folds(y, groups, n_repeats, n_folds=3):
    out = np.empty((n_repeats, len(y)), dtype=int)
    for r in range(n_repeats):
        sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=r)
        for k, (_, va) in enumerate(sgkf.split(np.zeros(len(y)), y, groups)):
            out[r, va] = k
    return out


class RowIdTrainer:
    """Column 0 of X is the row id. Fit remembers the ids it saw; scoring refuses any of them and
    returns a one-hot of (row id mod n_classes), so each score shows which row it belongs to."""

    kind = "proba"
    n_classes = 3

    def fit(self, X, y, groups):
        return frozenset(X[:, 0].astype(int).tolist())

    def scores(self, model, X):
        ids = X[:, 0].astype(int)
        seen = set(ids.tolist())
        # scoring the training fold itself (train accuracy) is fine; any other overlap is a leak
        if model & seen and seen != model:
            raise AssertionError("a validation row was in the training fold")
        out = np.zeros((len(ids), self.n_classes))
        out[np.arange(len(ids)), ids % self.n_classes] = 1.0
        return out


class SklearnTrainer:
    kind = "proba"

    def __init__(self, which):
        self.which = which

    def fit(self, X, y, groups):
        if self.which == "pca_lr":
            m = make_pipeline(
                StandardScaler(), PCA(64, svd_solver="full"), LogisticRegression(max_iter=2000)
            )
        elif self.which == "mlp":
            m = make_pipeline(
                StandardScaler(),
                MLPClassifier((64,), max_iter=60, tol=0.0, n_iter_no_change=61, random_state=0),
            )
        else:
            m = make_pipeline(StandardScaler(), SVC(C=3.0, break_ties=True))
            self.kind = "decision"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            return m.fit(X, y)

    def scores(self, model, X):
        if self.which == "svm":
            return model.decision_function(X)
        return model.predict_proba(X)


class WarningTrainer(RowIdTrainer):
    def fit(self, X, y, groups):
        warnings.warn("did not converge", ConvergenceWarning, stacklevel=1)
        return frozenset()


def _toy(n=60):
    X = np.column_stack([np.arange(n), np.random.default_rng(0).normal(size=(n, 2))])
    y = np.arange(n) % 3
    groups = np.arange(n) // 2
    return X, y, groups


def test_every_image_is_predicted_once_per_repeat_on_its_own_row():
    X, y, groups = _toy()
    folds = _folds(y, groups, n_repeats=2)
    oof = cv.run_cv(RowIdTrainer(), X, y, groups, folds, n_jobs=1)
    assert oof.scores.shape == (2, 60, 3)
    assert not np.isnan(oof.scores).any()
    # each row's score came from its own row: the trainer encodes the row id in the score
    assert (oof.pred == np.arange(60) % 3).all()
    assert np.array_equal(oof.folds, folds)


@pytest.mark.parametrize("n_jobs", [1, 2])
def test_training_never_sees_validation_rows(n_jobs):
    X, y, groups = _toy()
    folds = _folds(y, groups, n_repeats=2)
    cv.run_cv(RowIdTrainer(), X, y, groups, folds, n_jobs=n_jobs)  # the trainer raises on a leak


def test_convergence_warnings_are_counted_per_fit():
    X, y, groups = _toy()
    folds = _folds(y, groups, n_repeats=2)
    oof = cv.run_cv(WarningTrainer(), X, y, groups, folds, n_jobs=1)
    assert oof.n_warnings == 6  # 2 repeats x 3 folds


@pytest.mark.parametrize("which", ["pca_lr", "mlp", "svm"])
def test_results_are_bit_identical_across_reruns_and_worker_counts(which):
    X, y = make_classification(
        n_samples=400, n_features=300, n_informative=40, n_classes=4, random_state=0
    )
    groups = np.arange(400) // 2
    folds = _folds(y, groups, n_repeats=2, n_folds=5)
    a = cv.run_cv(SklearnTrainer(which), X, y, groups, folds, n_jobs=1)
    b = cv.run_cv(SklearnTrainer(which), X, y, groups, folds, n_jobs=4)
    c = cv.run_cv(SklearnTrainer(which), X, y, groups, folds, n_jobs=4)
    assert np.array_equal(a.scores, b.scores)
    assert np.array_equal(b.scores, c.scores)


def _hand_oof():
    # 1 repeat, 2 folds, 4 images, 2 classes; predictions 0,1,1,1 for truth 0,1,0,1
    scores = np.array([[[0.9, 0.1], [0.2, 0.8], [0.4, 0.6], [0.3, 0.7]]])
    folds = np.array([[0, 0, 1, 1]])
    return cv.OOFResult(
        scores=scores,
        folds=folds,
        kind="proba",
        train_accuracy=np.ones((1, 2)),
        fit_seconds=np.zeros((1, 2)),
        n_warnings=0,
    )


def test_fold_accuracy_is_per_validation_fold():
    y = np.array([0, 1, 0, 1])
    # fold 0: images 0,1 both right -> 1.0 ; fold 1: image 2 wrong, image 3 right -> 0.5
    assert cv.fold_accuracy(_hand_oof(), y).tolist() == [1.0, 0.5]


def test_repeat_scores_pool_the_folds_of_a_repeat():
    y = np.array([0, 1, 0, 1])
    s = cv.repeat_scores(_hand_oof(), y, n_classes=2)
    assert s["accuracy"] == [0.75]
    # recall class 0: 1/2, class 1: 2/2
    assert s["balanced_accuracy"] == [0.75]
    # -(ln .9 + ln .8 + ln .4 + ln .7) / 4
    assert s["log_loss"][0] == pytest.approx((0.1053605 + 0.2231436 + 0.9162907 + 0.3566749) / 4)


def test_decision_scores_have_no_log_loss():
    oof = _hand_oof()
    oof.kind = "decision"
    assert np.isnan(cv.repeat_scores(oof, np.array([0, 1, 0, 1]), 2)["log_loss"][0])


def test_fold_matrix_orders_repeats_by_number():
    dev = pd.DataFrame({"fold_r1": [1, 0], "fold_r0": [0, 1], "label": ["a", "b"]})
    assert cv.fold_matrix(dev).tolist() == [[0, 1], [1, 0]]


class ColumnOneTrainer:
    """Ignores training; scores one-hot of (column 1 mod 3)."""

    kind = "proba"

    def fit(self, X, y, groups):
        return None

    def scores(self, model, X):
        out = np.zeros((len(X), 3))
        out[np.arange(len(X)), X[:, 1].astype(int) % 3] = 1.0
        return out


def test_validation_rows_can_be_scored_from_other_features():
    # the robustness ablation trains on normal features and validates on degraded ones
    n = 60
    X = np.column_stack([np.arange(n), np.zeros(n)])
    X_val = np.column_stack([np.arange(n), np.arange(n) + 1])
    y = np.arange(n) % 3
    groups = np.arange(n) // 2
    folds = _folds(y, groups, n_repeats=1)
    oof = cv.run_cv(ColumnOneTrainer(), X, y, groups, folds, n_jobs=1, X_val=X_val)
    assert (oof.pred[0] == (np.arange(n) + 1) % 3).all()
    plain = cv.run_cv(ColumnOneTrainer(), X, y, groups, folds, n_jobs=1)
    assert (plain.pred[0] == 0).all()
