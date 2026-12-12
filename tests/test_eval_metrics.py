"""The shared metric functions (S2 builds them, S3 reuses them on the test set).

Expected values are worked out by hand in the comments, not computed with the code under test.
"""

import numpy as np
import pytest

from solar_fault_classification.evaluation import metrics as m

# 3 classes: true 0,0,0,1,1,2 ; predicted 0,0,1,1,2,2
Y = np.array([0, 0, 0, 1, 1, 2])
P = np.array([0, 0, 1, 1, 2, 2])


def test_confusion_matrix_rows_are_true_classes():
    assert m.confusion_matrix(Y, P, 3).tolist() == [[2, 1, 0], [0, 1, 1], [0, 0, 1]]


def test_class_scores_match_hand_computation():
    s = m.class_scores(Y, P, 3)
    assert s["accuracy"] == pytest.approx(4 / 6)
    # recall 2/3, 1/2, 1/1
    assert s["recall"] == pytest.approx([2 / 3, 1 / 2, 1.0])
    assert s["balanced_accuracy"] == pytest.approx((2 / 3 + 1 / 2 + 1) / 3)
    # precision: column sums 2, 2, 2 -> 2/2, 1/2, 1/2
    assert s["precision"] == pytest.approx([1.0, 0.5, 0.5])
    # F1: 0.8, 0.5, 2*0.5*1/1.5
    assert s["f1"] == pytest.approx([0.8, 0.5, 2 / 3])
    assert s["macro_f1"] == pytest.approx((0.8 + 0.5 + 2 / 3) / 3)
    assert s["support"] == [3, 2, 1]


def test_a_class_never_predicted_gets_zero_precision_and_f1():
    s = m.class_scores(np.array([0, 1, 1]), np.array([0, 0, 0]), 2)
    assert s["precision"][1] == 0.0
    assert s["f1"][1] == 0.0
    assert s["recall"][1] == 0.0


def test_absent_classes_are_left_out_of_balanced_accuracy_and_macro_f1():
    # class 2 has no true images and is never predicted: averages run over classes 0 and 1 only
    s = m.class_scores(np.array([0, 1]), np.array([0, 1]), 3)
    assert s["balanced_accuracy"] == 1.0
    assert s["macro_f1"] == 1.0
    assert np.isnan(s["recall"][2])


def test_log_loss_and_brier():
    y = np.array([0, 1])
    proba = np.array([[0.8, 0.2], [0.4, 0.6]])
    # -(ln 0.8 + ln 0.6) / 2
    assert m.log_loss(y, proba) == pytest.approx((0.2231435513 + 0.5108256238) / 2)
    # ((0.2^2 + 0.2^2) + (0.4^2 + 0.4^2)) / 2
    assert m.brier(y, proba) == pytest.approx(0.2)


def test_log_loss_is_finite_for_a_zero_probability():
    assert np.isfinite(m.log_loss(np.array([0]), np.array([[0.0, 1.0]])))


def test_group_bootstrap_resamples_whole_groups():
    groups = np.array(["a", "a", "b", "b", "b", "c"])
    for idx in m.group_bootstrap_indices(groups, n_boot=50, seed=1):
        counts = np.bincount(idx, minlength=6)
        # members of one group are drawn together, the same number of times
        assert counts[0] == counts[1]
        assert counts[2] == counts[3] == counts[4]


def test_group_bootstrap_is_deterministic_for_a_seed():
    groups = np.arange(30) // 3
    a = m.group_bootstrap_indices(groups, n_boot=5, seed=7)
    b = m.group_bootstrap_indices(groups, n_boot=5, seed=7)
    assert all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))


def test_bootstrap_ci_of_a_constant_statistic_is_a_point():
    groups = np.arange(10)
    ci = m.bootstrap_ci(lambda idx: 0.5, m.group_bootstrap_indices(groups, n_boot=20, seed=0))
    assert ci == (0.5, 0.5)


def test_bootstrap_ci_brackets_the_full_sample_accuracy():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400)
    pred = np.where(rng.random(400) < 0.8, y, 1 - y)
    groups = np.arange(400) // 2
    lo, hi = m.bootstrap_ci(
        lambda idx: float((y[idx] == pred[idx]).mean()),
        m.group_bootstrap_indices(groups, n_boot=500, seed=0),
    )
    full = float((y == pred).mean())
    assert lo < full < hi
    assert hi - lo < 0.15


def test_corrected_t_matches_the_worked_example():
    # d = 1,2,3,4: mean 2.5, var 5/3; se = sqrt((1/4 + 1/4) * 5/3) = 0.912871; t = 2.738613
    r = m.corrected_t(np.array([1.0, 2.0, 3.0, 4.0]), test_train_ratio=0.25)
    assert r["mean"] == pytest.approx(2.5)
    assert r["se"] == pytest.approx(0.9128709292)
    assert r["t"] == pytest.approx(2.7386127875)
    assert r["df"] == 3
    assert r["p"] == pytest.approx(0.0714215382)


def test_corrected_t_of_identical_models_is_not_significant():
    r = m.corrected_t(np.zeros(25), test_train_ratio=0.25)
    assert r["se"] == 0.0 and r["p"] == 1.0


def test_holm_adjustment():
    # sorted 0.01, 0.03, 0.04 -> 0.03, 0.06, 0.04 -> monotone 0.03, 0.06, 0.06
    assert m.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_holm_caps_at_one():
    assert m.holm([0.6, 0.7]) == pytest.approx([1.0, 1.0])


def test_mcnemar_exact_uses_only_discordant_pairs():
    a = np.array([1, 1, 1, 1, 0, 0], dtype=bool)
    b = np.array([1, 0, 0, 0, 0, 1], dtype=bool)
    r = m.mcnemar_exact(a, b)
    # b-wrong-only 3, a-wrong-only 1: p = 2 * P(X <= 1 | n = 4) = 2 * 5/16
    assert (r["a_only"], r["b_only"]) == (3, 1)
    assert r["p"] == pytest.approx(0.625)
