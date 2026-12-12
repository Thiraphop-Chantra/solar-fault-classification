"""Prediction files, model summaries and model comparisons (decision D19).

* One long CSV format for every model's per-image predictions, used for the OOF predictions in
  S2 and for the test predictions in S3: ``model_id, relpath, repeat, fold, label, pred,
  p_<class>…``. The predicted class is the argmax of the probabilities.
* :func:`summarize` — mean over the repeats of the pooled OOF scores, their spread across
  repeats and folds, and a 95 % group-bootstrap interval; per-class scores; confusion matrix.
* :func:`comparison` — every model against the most accurate one on the (repeat, fold) pairs
  they share, with the corrected resampled t-test and Holm's adjustment.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import cv, metrics


@dataclass
class Predictions:
    model_id: str
    relpaths: list[str]
    labels: np.ndarray  # (images,) class indices
    scores: np.ndarray  # (repeats, images, classes)
    folds: np.ndarray  # (repeats, images)
    repeats: tuple[int, ...]


def predictions_frame(model_id: str, relpaths, labels, oof: cv.OOFResult, classes) -> pd.DataFrame:
    """Long table of per-image probabilities, one block of rows per repeat."""
    if oof.kind != "proba":
        raise ValueError(f"{model_id}: only probabilities are written, not {oof.kind} scores")
    classes = list(classes)
    labels = np.asarray(labels)
    relpaths = list(relpaths)
    blocks = []
    for r, rep in enumerate(oof.repeats):
        block = pd.DataFrame(
            {
                "model_id": model_id,
                "relpath": relpaths,
                "repeat": rep,
                "fold": oof.folds[r],
                "label": [classes[i] for i in labels],
                "pred": [classes[i] for i in oof.pred[r]],
            }
        )
        for c, name in enumerate(classes):
            block[f"p_{name}"] = oof.scores[r, :, c]
        blocks.append(block)
    return pd.concat(blocks, ignore_index=True)


def write_predictions(df: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, float_format="%.6f", lineterminator="\n")
    return path


def read_predictions(path: Path, classes) -> dict[str, Predictions]:
    classes = list(classes)
    df = pd.read_csv(path, keep_default_na=False)
    out: dict[str, Predictions] = {}
    for model_id, part in df.groupby("model_id", sort=False):
        repeats = tuple(int(r) for r in pd.unique(part["repeat"]))
        first = part[part["repeat"] == repeats[0]]
        relpaths = first["relpath"].tolist()
        pos = {r: i for i, r in enumerate(relpaths)}
        scores = np.zeros((len(repeats), len(relpaths), len(classes)))
        folds = np.zeros((len(repeats), len(relpaths)), dtype=np.int64)
        for k, rep in enumerate(repeats):
            block = part[part["repeat"] == rep]
            idx = np.array([pos[r] for r in block["relpath"]])
            scores[k, idx] = np.asarray(block[[f"p_{c}" for c in classes]], dtype=np.float64)
            folds[k, idx] = np.asarray(block["fold"], dtype=np.int64)
        labels = np.array([classes.index(c) for c in first["label"]])
        out[str(model_id)] = Predictions(str(model_id), relpaths, labels, scores, folds, repeats)
    return out


def _mean_or_nan(values) -> float:
    values = np.asarray(values, dtype=np.float64)
    finite = values[np.isfinite(values)]
    return float(finite.mean()) if finite.size else float("nan")


def _sd(values) -> float:
    values = np.asarray(values, dtype=np.float64)
    return float(values.std(ddof=1)) if len(values) > 1 else float("nan")


def summarize(oof: cv.OOFResult, y, groups, classes, n_boot: int = 2000, seed: int = 0) -> dict:
    """Validation summary of one model's OOF predictions."""
    y = np.asarray(y)
    n_classes = len(classes)
    pred = oof.pred
    n_rep = pred.shape[0]
    rs = cv.repeat_scores(oof, y, n_classes)
    boot = np.zeros((n_boot, 3))
    for b, idx in enumerate(metrics.group_bootstrap_indices(groups, n_boot, seed)):
        vals = np.zeros((n_rep, 3))
        for r in range(n_rep):
            s = metrics.class_scores(y[idx], pred[r, idx], n_classes)
            vals[r] = (s["accuracy"], s["balanced_accuracy"], s["macro_f1"])
        boot[b] = vals.mean(axis=0)
    out_metrics: dict[str, dict] = {}
    for j, name in enumerate(("accuracy", "balanced_accuracy", "macro_f1")):
        lo, hi = np.quantile(boot[:, j], [0.025, 0.975])
        out_metrics[name] = {
            "mean": float(np.mean(rs[name])),
            "sd_repeats": _sd(rs[name]),
            "per_repeat": [float(v) for v in rs[name]],
            "ci95": [float(lo), float(hi)],
        }
    fold_acc = cv.fold_accuracy(oof, y)
    out_metrics["accuracy"]["sd_folds"] = _sd(fold_acc)
    out_metrics["accuracy"]["per_fold"] = [float(v) for v in fold_acc]
    if oof.kind == "proba":
        ll = [metrics.log_loss(y, oof.scores[r]) for r in range(n_rep)]
        br = [metrics.brier(y, oof.scores[r]) for r in range(n_rep)]
        out_metrics["log_loss"] = {"mean": float(np.mean(ll)), "sd_repeats": _sd(ll)}
        out_metrics["brier"] = {"mean": float(np.mean(br)), "sd_repeats": _sd(br)}
    per_rep = [metrics.class_scores(y, pred[r], n_classes) for r in range(n_rep)]
    per_class = {
        k: np.mean([p[k] for p in per_rep], axis=0).tolist() for k in ("precision", "recall", "f1")
    }
    per_class["support"] = per_rep[0]["support"]
    confusion = np.mean(
        [metrics.confusion_matrix(y, pred[r], n_classes) for r in range(n_rep)], axis=0
    )
    return {
        "n_images": int(len(y)),
        "repeats": [int(r) for r in oof.repeats],
        "kind": oof.kind,
        "metrics": out_metrics,
        "per_class": per_class,
        "classes": list(classes),
        "confusion_mean": confusion.tolist(),
        "n_warnings": int(oof.n_warnings),
        "fit_seconds_mean": _mean_or_nan(oof.fit_seconds),
        "train_accuracy_mean": _mean_or_nan(oof.train_accuracy),
    }


def _fold_acc_map(oof: cv.OOFResult, y: np.ndarray) -> dict[tuple[int, int], float]:
    out = {}
    pred = oof.pred
    for r, rep in enumerate(oof.repeats):
        for f in np.unique(oof.folds[r]):
            m = oof.folds[r] == f
            out[(int(rep), int(f))] = float(np.mean(pred[r, m] == y[m]))
    return out


def comparison(models: dict[str, cv.OOFResult], y, test_train_ratio: float) -> pd.DataFrame:
    """Each model against the most accurate one (mean pooled OOF accuracy over its repeats)."""
    y = np.asarray(y)
    names = list(models)
    mean_acc = {
        n: float(np.mean(cv.repeat_scores(models[n], y, models[n].scores.shape[2])["accuracy"]))
        for n in names
    }
    ref = max(names, key=lambda n: mean_acc[n])  # first of equals, in the given order
    ref_folds = _fold_acc_map(models[ref], y)
    rows = []
    for n in names:
        mine = _fold_acc_map(models[n], y)
        shared = sorted(set(ref_folds) & set(mine))
        row = {
            "model_id": n,
            "is_reference": n == ref,
            "mean_accuracy": mean_acc[n],
            "shared_folds": len(shared),
        }
        if n == ref:
            row |= {"mean_diff": 0.0, "se": np.nan, "t": np.nan, "p": np.nan}
        else:
            d = np.array([ref_folds[k] - mine[k] for k in shared])
            t = metrics.corrected_t(d, test_train_ratio)
            row |= {"mean_diff": t["mean"], "se": t["se"], "t": t["t"], "p": t["p"]}
        rows.append(row)
    table = pd.DataFrame(rows)
    others = ~table["is_reference"]
    table["p_holm"] = np.nan
    if others.any():
        table.loc[others, "p_holm"] = metrics.holm(table.loc[others, "p"].tolist())
    return table
