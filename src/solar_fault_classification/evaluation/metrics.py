"""Metrics and their uncertainty (decision D19).

* :func:`class_scores` — accuracy (the headline metric), balanced accuracy, macro-F1 and
  per-class precision / recall / F1 / support, from the confusion matrix.
* :func:`log_loss`, :func:`brier` — quality of the probabilities.
* :func:`group_bootstrap_indices` + :func:`bootstrap_ci` — percentile intervals that resample
  whole split groups (near-duplicates stay together, as in the split).
* :func:`corrected_t` — the corrected resampled t-test for repeated k-fold CV (Nadeau & Bengio
  2003; Bouckaert & Frank 2004): the plain t-test on CV folds is far too confident because the
  training sets overlap. Its standard error is also the tie window of the selection rule (D20).
* :func:`holm` — Holm's step-down adjustment for several comparisons.
* :func:`mcnemar_exact` — paired test of two models on one test set (S3).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence

import numpy as np

EPS = 1e-15


def confusion_matrix(y_true, y_pred, n_classes: int) -> np.ndarray:
    """Counts with true classes as rows and predicted classes as columns."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def scores_from_confusion(cm: np.ndarray) -> dict:
    """Accuracy, balanced accuracy, macro-F1 and per-class scores from a confusion matrix.

    A class that is never predicted gets precision 0 (and F1 0). Classes with no true images
    have undefined recall (NaN) and are left out of balanced accuracy and macro-F1.
    """
    cm = np.asarray(cm, dtype=np.float64)
    support = cm.sum(axis=1)
    predicted = cm.sum(axis=0)
    tp = np.diag(cm)
    present = support > 0
    recall = np.where(present, tp / np.where(present, support, 1), np.nan)
    precision = np.where(predicted > 0, tp / np.where(predicted > 0, predicted, 1), 0.0)
    rec0 = np.nan_to_num(recall)
    denom = precision + rec0
    f1 = np.where(denom > 0, 2 * precision * rec0 / np.where(denom > 0, denom, 1), 0.0)
    total = cm.sum()
    return {
        "accuracy": float(tp.sum() / total) if total else float("nan"),
        "balanced_accuracy": float(np.mean(recall[present])) if present.any() else float("nan"),
        "macro_f1": float(np.mean(f1[present])) if present.any() else float("nan"),
        "precision": precision.tolist(),
        "recall": recall.tolist(),
        "f1": f1.tolist(),
        "support": [int(s) for s in support],
    }


def class_scores(y_true, y_pred, n_classes: int) -> dict:
    return scores_from_confusion(confusion_matrix(y_true, y_pred, n_classes))


def accuracy(y_true, y_pred) -> float:
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))


def balanced_accuracy(y_true, y_pred, n_classes: int) -> float:
    return class_scores(y_true, y_pred, n_classes)["balanced_accuracy"]


def log_loss(y_true, proba) -> float:
    """Mean negative log-probability of the true class (clipped away from zero)."""
    proba = np.asarray(proba, dtype=np.float64)
    p = proba[np.arange(len(proba)), np.asarray(y_true, dtype=np.int64)]
    return float(-np.mean(np.log(np.clip(p, EPS, 1.0))))


def brier(y_true, proba) -> float:
    """Multi-class Brier score: mean over images of the squared distance to the one-hot label."""
    proba = np.asarray(proba, dtype=np.float64)
    onehot = np.zeros_like(proba)
    onehot[np.arange(len(proba)), np.asarray(y_true, dtype=np.int64)] = 1.0
    return float(np.mean(np.sum((proba - onehot) ** 2, axis=1)))


def group_bootstrap_indices(groups, n_boot: int, seed: int) -> list[np.ndarray]:
    """Bootstrap resamples (row indices) that draw whole groups with replacement."""
    uniq, inverse = np.unique(np.asarray(groups), return_inverse=True)
    members = [np.flatnonzero(inverse == g) for g in range(len(uniq))]
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), size=len(uniq))
        draws.append(np.concatenate([members[g] for g in pick]))
    return draws


def bootstrap_ci(
    stat: Callable[[np.ndarray], float], indices: Iterable[np.ndarray], alpha: float = 0.05
) -> tuple[float, float]:
    """Percentile interval of ``stat`` over the resamples."""
    values = np.array([stat(idx) for idx in indices], dtype=np.float64)
    lo, hi = np.quantile(values, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def corrected_se(d, test_train_ratio: float) -> float:
    """Standard error of the mean of J paired CV-fold differences, corrected for the overlap of
    training sets: sqrt((1/J + n_test/n_train) * var(d))."""
    d = np.asarray(d, dtype=np.float64)
    if len(d) < 2:
        return float("nan")
    return float(np.sqrt((1.0 / len(d) + test_train_ratio) * d.var(ddof=1)))


def corrected_t(d, test_train_ratio: float) -> dict:
    """Corrected resampled t-test (two-sided) on paired fold differences ``d``."""
    from scipy import stats

    d = np.asarray(d, dtype=np.float64)
    mean = float(d.mean())
    se = corrected_se(d, test_train_ratio)
    df = len(d) - 1
    if se == 0.0:
        t = 0.0 if mean == 0.0 else float(np.sign(mean) * np.inf)
        p = 1.0 if mean == 0.0 else 0.0
    else:
        t = mean / se
        p = float(2 * stats.t.sf(abs(t), df))
    return {"mean": mean, "se": se, "t": float(t), "df": df, "p": p}


def holm(pvalues: Sequence[float]) -> list[float]:
    """Holm step-down adjusted p-values, in the input order."""
    p = np.asarray(pvalues, dtype=np.float64)
    order = np.argsort(p, kind="stable")
    n = len(p)
    adjusted = np.empty(n)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (n - rank) * p[i]))
        adjusted[i] = running
    return adjusted.tolist()


def mcnemar_exact(correct_a, correct_b) -> dict:
    """Exact McNemar test: binomial test on the images exactly one of the two models gets right."""
    from scipy import stats

    a = np.asarray(correct_a, dtype=bool)
    b = np.asarray(correct_b, dtype=bool)
    a_only = int(np.sum(a & ~b))
    b_only = int(np.sum(~a & b))
    n = a_only + b_only
    p = 1.0 if n == 0 else float(stats.binomtest(min(a_only, b_only), n, 0.5).pvalue)
    return {"a_only": a_only, "b_only": b_only, "p": p}
