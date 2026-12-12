"""Prediction files, model summaries and comparisons (the formats S3 reuses)."""

import numpy as np
import pandas as pd
import pytest

from solar_fault_classification.evaluation import store
from solar_fault_classification.evaluation.cv import OOFResult

CLASSES = ("A", "B")


def _oof(scores, folds, repeats=()):
    scores = np.asarray(scores, dtype=float)
    r, _, _ = scores.shape
    k = len(np.unique(folds[0]))
    return OOFResult(
        scores=scores,
        folds=np.asarray(folds),
        kind="proba",
        train_accuracy=np.ones((r, k)),
        fit_seconds=np.zeros((r, k)),
        n_warnings=0,
        repeats=repeats,
    )


# 2 repeats x 4 images; truth A, B, A, B
Y = np.array([0, 1, 0, 1])
SCORES = [
    [[0.9, 0.1], [0.2, 0.8], [0.4, 0.6], [0.3, 0.7]],  # repeat 0: pred A B B B -> 3/4
    [[0.6, 0.4], [0.7, 0.3], [0.8, 0.2], [0.1, 0.9]],  # repeat 1: pred A A A B -> 3/4
]
FOLDS = np.array([[0, 0, 1, 1], [0, 1, 0, 1]])


def test_prediction_file_round_trip(tmp_path):
    oof = _oof(SCORES, FOLDS)
    df = store.predictions_frame("m1", ["a.jpg", "b.jpg", "c.jpg", "d.jpg"], Y, oof, CLASSES)
    assert list(df.columns) == [
        "model_id",
        "relpath",
        "repeat",
        "fold",
        "label",
        "pred",
        "p_A",
        "p_B",
    ]
    assert df.loc[(df["repeat"] == 0) & (df["relpath"] == "c.jpg"), "pred"].item() == "B"
    path = tmp_path / "oof.csv"
    store.write_predictions(df, path)
    back = store.read_predictions(path, CLASSES)["m1"]
    assert back.relpaths == ["a.jpg", "b.jpg", "c.jpg", "d.jpg"]
    assert back.labels.tolist() == [0, 1, 0, 1]
    assert back.repeats == (0, 1)
    assert np.array_equal(back.folds, FOLDS)
    assert np.allclose(back.scores, SCORES, atol=1e-6)


def test_prediction_files_are_written_identically_twice(tmp_path):
    df = store.predictions_frame("m1", list("abcd"), Y, _oof(SCORES, FOLDS), CLASSES)
    store.write_predictions(df, tmp_path / "1.csv")
    store.write_predictions(df, tmp_path / "2.csv")
    assert (tmp_path / "1.csv").read_bytes() == (tmp_path / "2.csv").read_bytes()


def test_decision_scores_are_not_written_as_probabilities():
    oof = _oof(SCORES, FOLDS)
    oof.kind = "decision"
    with pytest.raises(ValueError):
        store.predictions_frame("svm", list("abcd"), Y, oof, CLASSES)


def test_summary_averages_repeats_and_brackets_with_a_group_bootstrap():
    oof = _oof(SCORES, FOLDS)
    s = store.summarize(oof, Y, groups=np.array([0, 1, 2, 3]), classes=CLASSES, n_boot=200, seed=0)
    acc = s["metrics"]["accuracy"]
    assert acc["mean"] == pytest.approx(0.75)
    assert acc["per_repeat"] == [0.75, 0.75]
    assert acc["sd_repeats"] == pytest.approx(0.0)
    assert acc["ci95"][0] <= 0.75 <= acc["ci95"][1]
    # repeat 0 recall: A 1/2, B 2/2 ; repeat 1: A 2/2, B 1/2 -> mean 0.75 each
    assert s["per_class"]["recall"] == pytest.approx([0.75, 0.75])
    # confusion averaged over repeats: r0 [[1,1],[0,2]], r1 [[2,0],[1,1]] -> [[1.5,.5],[.5,1.5]]
    assert s["confusion_mean"] == [[1.5, 0.5], [0.5, 1.5]]
    assert s["n_images"] == 4 and s["repeats"] == [0, 1]


def test_comparison_uses_only_the_repeats_both_models_have():
    a = _oof(SCORES, FOLDS)  # repeats 0 and 1
    b = _oof(np.asarray(SCORES)[:1], FOLDS[:1], repeats=(0,))  # repeat 0 only, same predictions
    table = store.comparison({"a": a, "b": b}, Y, test_train_ratio=0.25)
    row = table.set_index("model_id").loc["b"]
    assert row["shared_folds"] == 2  # the two folds of repeat 0
    assert row["mean_diff"] == pytest.approx(0.0)
    assert table.set_index("model_id").loc["a", "is_reference"]


def test_comparison_reference_is_the_most_accurate_model():
    good = _oof(SCORES, FOLDS)
    worse_scores = np.asarray(SCORES).copy()
    worse_scores[:, 1] = [0.9, 0.1]  # image 1 (B) now predicted A in both repeats
    worse = _oof(worse_scores, FOLDS)
    table = store.comparison({"worse": worse, "good": good}, Y, test_train_ratio=0.25)
    t = table.set_index("model_id")
    assert t.loc["good", "is_reference"] and not t.loc["worse", "is_reference"]
    assert t.loc["worse", "mean_diff"] > 0  # reference minus model, in fold accuracy
    assert isinstance(table, pd.DataFrame)


def test_a_single_scored_set_is_summarised_like_one_repeat():
    # S3's one-time test predictions: one repeat, one "fold", no fold-level spread
    from solar_fault_classification.evaluation.cv import single_run

    scores = np.asarray(SCORES[0])
    oof = single_run(scores)
    assert oof.scores.shape == (1, 4, 2) and oof.repeats == (0,)
    s = store.summarize(oof, Y, groups=np.array([0, 1, 2, 3]), classes=CLASSES, n_boot=100, seed=0)
    assert s["metrics"]["accuracy"]["mean"] == pytest.approx(0.75)
    assert np.isnan(s["metrics"]["accuracy"]["sd_repeats"])
