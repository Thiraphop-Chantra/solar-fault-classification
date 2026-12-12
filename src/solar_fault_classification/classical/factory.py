"""Model configs → sklearn pipelines (decisions D20, D23).

A config is a flat dict: ``algorithm``, ``prep`` and the algorithm's parameters. Everything a
pipeline fits (scaler, PCA, calibration) is fitted inside :meth:`ClassicalTrainer.fit` on the
training rows it is given, so in cross-validation it never sees a validation image.

* ``logreg``: multinomial L2 logistic regression (lbfgs), ``C``, ``class_weight``.
* ``svm``: ``SVC`` with ``kernel`` rbf or linear, ``C``, ``gamma_mult`` (γ = gamma_mult / input
  dimension, on standardised input), ``class_weight``; ``break_ties=True`` so its prediction is
  the argmax of its decision function. Probabilities come from temperature scaling with grouped
  inner folds (``CalibratedClassifierCV(ensemble=False)``; ``SVC(probability=True)`` is
  deprecated in scikit-learn 1.9). Temperature scaling keeps that argmax, so a search can score
  the uncalibrated SVM (``calibrate=False``) and get the same predictions. The resulting
  probabilities carry little information (SVC's one-vs-rest scores are vote counts), so they
  are labelled ``vote-based``.
* ``knn``: ``k``, ``weights`` (uniform/distance), ``metric`` (cosine/euclidean), brute force.
* ``dtree``: CART grown fully and pruned by cost-complexity: ``criterion``, ``ccp_alpha``,
  ``class_weight``.
* ``mlp``: ``hidden`` layer widths, ``activation``, ``alpha`` (L2), ``lr``, ``batch``, ``epochs``
  (an exact epoch count: no early stopping, whose random hold-out would ignore the duplicate
  groups), ``class_weight`` (as sample weights).

``prep`` joins steps with "+": ``std`` (StandardScaler), ``l2`` (unit-length rows), ``pca<k>``
or ``pca<k>w`` (whitened), or ``none``.
"""

from __future__ import annotations

import re
import warnings
from typing import Any

import numpy as np

ALGORITHMS = ("logreg", "svm", "knn", "dtree", "mlp")
PROB_QUALITY = {"svm": "vote-based"}  # every other algorithm: "model"


def make_prep(prep: str, seed: int) -> list[tuple[str, Any]]:
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import Normalizer, StandardScaler

    if prep == "none":
        return []
    steps: list[tuple[str, Any]] = []
    for token in prep.split("+"):
        if token == "std":
            steps.append(("std", StandardScaler()))
        elif token == "l2":
            steps.append(("l2", Normalizer()))
        elif m := re.fullmatch(r"pca(\d+)(w?)", token):
            pca = PCA(
                int(m.group(1)), whiten=bool(m.group(2)), svd_solver="full", random_state=seed
            )
            steps.append(("pca", pca))
        else:
            raise ValueError(f"unknown preprocessing step {token!r} in {prep!r}")
    return steps


def input_dim(prep: str, n_features: int) -> int:
    m = re.search(r"pca(\d+)", prep)
    return int(m.group(1)) if m else n_features


def make_classifier(config: dict, n_in: int, seed: int):
    alg = config["algorithm"]
    cw = config.get("class_weight")
    if alg == "logreg":
        from sklearn.linear_model import LogisticRegression

        return LogisticRegression(C=float(config["C"]), class_weight=cw, max_iter=5000)
    if alg == "svm":
        from sklearn.svm import SVC

        kernel = config["kernel"]
        gamma = float(config["gamma_mult"]) / n_in if kernel == "rbf" else "scale"
        return SVC(  # pyright: ignore[reportArgumentType]
            kernel=kernel, C=float(config["C"]), gamma=gamma, class_weight=cw, break_ties=True
        )
    if alg == "knn":
        from sklearn.neighbors import KNeighborsClassifier

        return KNeighborsClassifier(
            n_neighbors=int(config["k"]),
            weights=config["weights"],
            metric=config["metric"],
            algorithm="brute",
        )
    if alg == "dtree":
        from sklearn.tree import DecisionTreeClassifier

        return DecisionTreeClassifier(
            criterion=config["criterion"],
            ccp_alpha=float(config["ccp_alpha"]),
            class_weight=cw,
            random_state=seed,
        )
    if alg == "mlp":
        from sklearn.neural_network import MLPClassifier

        epochs = int(config["epochs"])
        return MLPClassifier(  # pyright: ignore[reportArgumentType]
            hidden_layer_sizes=tuple(int(h) for h in config["hidden"]),
            activation=config["activation"],
            alpha=float(config["alpha"]),
            learning_rate_init=float(config["lr"]),
            batch_size=int(config["batch"]),
            max_iter=epochs,
            tol=0.0,
            n_iter_no_change=epochs,  # never stops before `epochs`
            early_stopping=False,
            shuffle=True,
            random_state=seed,
        )
    raise ValueError(f"unknown algorithm {alg!r}; expected one of {ALGORITHMS}")


def build_pipeline(config: dict, n_features: int, seed: int):
    from sklearn.pipeline import Pipeline

    if config["algorithm"] not in ALGORITHMS:
        raise ValueError(f"unknown algorithm {config['algorithm']!r}")
    steps = make_prep(config["prep"], seed)
    clf = make_classifier(config, input_dim(config["prep"], n_features), seed)
    return Pipeline([*steps, ("clf", clf)])


def grouped_inner_splits(y: np.ndarray, groups: np.ndarray, seed: int, n_splits: int = 5):
    """Stratified folds inside a training fold that keep duplicate groups together."""
    from sklearn.model_selection import StratifiedGroupKFold

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(sgkf.split(np.zeros(len(y)), y, groups))


class ClassicalTrainer:
    """Fits one config on the rows it is given (the :class:`~..evaluation.cv.Trainer` protocol).

    ``calibrate=False`` leaves the SVM uncalibrated (decision scores), for cheap searches."""

    def __init__(self, config: dict, seed: int, calibrate: bool = True) -> None:
        self.config = dict(config)
        self.seed = seed
        self.calibrate = calibrate
        self.kind = "decision" if config["algorithm"] == "svm" and not calibrate else "proba"

    def fit(self, X: np.ndarray, y: np.ndarray, groups: np.ndarray):
        from sklearn.calibration import CalibratedClassifierCV
        from sklearn.exceptions import ConvergenceWarning
        from sklearn.utils.class_weight import compute_sample_weight

        alg = self.config["algorithm"]
        pipe = build_pipeline(self.config, X.shape[1], self.seed)
        if alg == "svm" and self.calibrate:
            model = CalibratedClassifierCV(  # pyright: ignore[reportArgumentType]
                pipe,
                method="temperature",
                ensemble=False,
                cv=grouped_inner_splits(y, groups, self.seed),
            )
            return model.fit(X, y)
        if alg == "mlp":
            fit_params = {}
            if self.config.get("class_weight") == "balanced":
                fit_params["clf__sample_weight"] = compute_sample_weight("balanced", y)
            with warnings.catch_warnings():
                # the epoch count is a hyperparameter: stopping at it is the design, not a failure
                warnings.simplefilter("ignore", ConvergenceWarning)
                return pipe.fit(X, y, **fit_params)
        return pipe.fit(X, y)

    def scores(self, model, X: np.ndarray) -> np.ndarray:
        if self.kind == "decision":
            return model.decision_function(X)
        return model.predict_proba(X)
