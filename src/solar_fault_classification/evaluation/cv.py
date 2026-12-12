"""Repeated, grouped cross-validation with out-of-fold (OOF) predictions (decisions D18, D19).

Every model goes through :func:`run_cv` on the same folds (S1's ``fold_r0``–``fold_r4``), so
all models are measured on the same images. A *trainer* fits on the training rows of one fold
and scores the validation rows; everything it fits (scaler, PCA, calibration, class weights)
therefore sees training rows only.

Folds run in parallel worker processes (joblib's ``multiprocessing`` backend: loky's start-up
check of semaphore limits is blocked by the sandbox, plain multiprocessing pools are not).
Workers are spawned with the parent's environment, so their math libraries are limited to one
thread like the main process (``runtime.pin_math_threads``) and the scores are bit-identical
for any number of workers. Use :func:`workers` to keep one pool alive across many runs.
"""

from __future__ import annotations

import contextlib
import time
import warnings
from collections.abc import Generator
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
import pandas as pd

from . import metrics


class Trainer(Protocol):
    """Fits one model per training fold and scores images; the argmax of the scores is the
    predicted class. ``kind`` is "proba" (probabilities) or "decision" (uncalibrated scores)."""

    kind: str

    def fit(self, X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> Any: ...

    def scores(self, model: Any, X: np.ndarray) -> np.ndarray: ...


@dataclass
class OOFResult:
    scores: np.ndarray  # (repeats, images, classes)
    folds: np.ndarray  # (repeats, images) fold number of each image
    kind: str  # "proba" or "decision"
    train_accuracy: np.ndarray  # (repeats, folds) accuracy on each training fold
    fit_seconds: np.ndarray  # (repeats, folds)
    n_warnings: int  # ConvergenceWarnings raised while fitting
    repeats: tuple[int, ...] = ()  # S1 repeat number of each row of ``scores`` (default 0..R-1)

    def __post_init__(self) -> None:
        if not self.repeats:
            self.repeats = tuple(range(self.scores.shape[0]))

    @property
    def pred(self) -> np.ndarray:
        return self.scores.argmax(axis=2)


def fold_matrix(dev: pd.DataFrame) -> np.ndarray:
    """(repeats, images) fold numbers from the ``fold_r<k>`` columns, in repeat order."""
    cols = sorted((c for c in dev.columns if c.startswith("fold_r")), key=lambda c: int(c[6:]))
    return dev[cols].to_numpy(dtype=np.int64).T


def _fit_one(trainer: Trainer, X, y, groups, train: np.ndarray, val: np.ndarray, X_val=None):
    from sklearn.exceptions import ConvergenceWarning

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        t0 = time.perf_counter()
        model = trainer.fit(X[train], y[train], groups[train])
        seconds = time.perf_counter() - t0
    n_warn = sum(issubclass(w.category, ConvergenceWarning) for w in caught)
    source = X if X_val is None else X_val
    val_scores = np.asarray(trainer.scores(model, source[val]), dtype=np.float64)
    train_pred = np.asarray(trainer.scores(model, X[train])).argmax(axis=1)
    return val_scores, float(np.mean(train_pred == y[train])), seconds, n_warn


@contextlib.contextmanager
def workers(n_jobs: int = 4) -> Generator[Any]:
    """A joblib ``Parallel`` whose worker pool is reused by every :func:`run_cv` inside it."""
    from joblib import Parallel

    with Parallel(n_jobs=n_jobs, backend="multiprocessing") as parallel:
        yield parallel


def run_cv(
    trainer: Trainer,
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    folds: np.ndarray,
    n_jobs: int = 4,
    parallel: Any = None,
    repeats: tuple[int, ...] = (),
    X_val: np.ndarray | None = None,
) -> OOFResult:
    """Fit ``trainer`` on every (repeat, fold) training part and score its validation part.

    ``parallel`` is an open :func:`workers` pool; without one, a pool of ``n_jobs`` is made.
    ``repeats`` names the S1 repeat of each row of ``folds`` (default 0..R-1), so a model run on
    fewer repeats can be compared with others on the repeats they share. ``X_val`` (same rows
    as ``X``) scores the validation rows from other features, e.g. degraded pictures.
    """
    from joblib import delayed

    X = np.asarray(X)
    y = np.asarray(y)
    groups = np.asarray(groups)
    folds = np.asarray(folds)
    n_rep, n = folds.shape
    fold_ids = [np.unique(folds[r]) for r in range(n_rep)]
    tasks = [
        (r, k, np.flatnonzero(folds[r] != f), np.flatnonzero(folds[r] == f))
        for r in range(n_rep)
        for k, f in enumerate(fold_ids[r])
    ]
    X_val = None if X_val is None else np.asarray(X_val)
    jobs = (delayed(_fit_one)(trainer, X, y, groups, tr, va, X_val) for _, _, tr, va in tasks)
    if parallel is None:
        with workers(n_jobs) as pool:
            out = list(pool(jobs))
    else:
        out = list(parallel(jobs))
    n_classes = out[0][0].shape[1]
    n_folds = max(len(f) for f in fold_ids)
    scores = np.full((n_rep, n, n_classes), np.nan)
    train_acc = np.full((n_rep, n_folds), np.nan)
    fit_s = np.full((n_rep, n_folds), np.nan)
    n_warn = 0
    for (r, k, _, va), (val_scores, tr_acc, sec, w) in zip(tasks, out, strict=True):
        scores[r, va] = val_scores
        train_acc[r, k] = tr_acc
        fit_s[r, k] = sec
        n_warn += w
    return OOFResult(scores, folds.copy(), trainer.kind, train_acc, fit_s, n_warn, repeats)


def fold_accuracy(oof: OOFResult, y: np.ndarray) -> np.ndarray:
    """Accuracy of each validation fold, ordered by (repeat, fold)."""
    y = np.asarray(y)
    pred = oof.pred
    out = []
    for r in range(oof.folds.shape[0]):
        for f in np.unique(oof.folds[r]):
            m = oof.folds[r] == f
            out.append(float(np.mean(pred[r, m] == y[m])))
    return np.array(out)


def repeat_scores(oof: OOFResult, y: np.ndarray, n_classes: int) -> dict[str, list[float]]:
    """Scores of the OOF predictions pooled within each repeat (one value per repeat)."""
    y = np.asarray(y)
    out: dict[str, list[float]] = {
        "accuracy": [],
        "balanced_accuracy": [],
        "macro_f1": [],
        "log_loss": [],
    }
    for r in range(oof.scores.shape[0]):
        s = metrics.class_scores(y, oof.pred[r], n_classes)
        out["accuracy"].append(s["accuracy"])
        out["balanced_accuracy"].append(s["balanced_accuracy"])
        out["macro_f1"].append(s["macro_f1"])
        out["log_loss"].append(
            metrics.log_loss(y, oof.scores[r]) if oof.kind == "proba" else float("nan")
        )
    return out


def single_run(scores: np.ndarray, kind: str = "proba") -> OOFResult:
    """One scored set (e.g. S3's one-time test predictions) as a one-repeat, one-fold result,
    so :func:`~.store.summarize` and the prediction files work on it unchanged."""
    scores = np.asarray(scores, dtype=np.float64)
    n = scores.shape[0]
    return OOFResult(
        scores=scores[None],
        folds=np.zeros((1, n), dtype=np.int64),
        kind=kind,
        train_accuracy=np.full((1, 1), np.nan),
        fit_seconds=np.full((1, 1), np.nan),
        n_warnings=0,
        repeats=(0,),
    )
