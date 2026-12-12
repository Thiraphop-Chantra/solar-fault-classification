"""Cross-model selection (D32): shared repeats, temperature-scaled ensembles fitted without the
scored repeat, the main neural network and the default model by D20."""

import numpy as np
import pytest

from solar_fault_classification import selection as SEL
from solar_fault_classification.evaluation import cv


def _oof(scores, folds, repeats):
    scores = np.asarray(scores, dtype=float)
    r, n = scores.shape[:2]
    return cv.OOFResult(
        scores=scores,
        folds=np.asarray(folds),
        kind="proba",
        train_accuracy=np.full((r, 2), np.nan),
        fit_seconds=np.full((r, 2), np.nan),
        n_warnings=0,
        repeats=tuple(repeats),
    )


def test_temper_raises_probabilities_to_one_over_t_and_renormalises():
    out = SEL.temper(np.array([[0.5, 0.25, 0.25]]), 2.0)
    assert out[0] == pytest.approx([0.414214, 0.292893, 0.292893], abs=1e-6)


def test_fitted_temperature_softens_an_overconfident_model_and_keeps_its_argmax():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 400)
    logits = rng.normal(0, 1, (400, 3))
    logits[np.arange(400), y] += 1.0  # right about 2/3 of the time
    p = np.exp(4 * logits) / np.exp(4 * logits).sum(axis=1, keepdims=True)  # far too confident
    t = SEL.fit_temperature(p, y)
    assert t > 1.5
    assert (SEL.temper(p, t).argmax(axis=1) == p.argmax(axis=1)).all()
    assert SEL.nll(SEL.temper(p, t), y) < SEL.nll(p, y)


def test_restricting_keeps_only_the_named_repeats():
    folds = np.array([[0, 1, 0, 1]] * 3)
    oof = _oof(np.full((3, 4, 2), 0.5), folds, (0, 2, 4))
    sub = SEL.restrict(oof, [0, 4])
    assert sub.repeats == (0, 4) and sub.scores.shape == (2, 4, 2)
    assert np.array_equal(sub.folds, folds[[0, 2]])
    with pytest.raises(KeyError):
        SEL.restrict(oof, [1])


def test_ensemble_temperatures_never_see_the_repeat_they_score():
    y = np.array([0, 1, 0, 1])
    folds = np.array([[0, 0, 1, 1], [0, 1, 0, 1]])
    # one confident mistake (best temperature > 1) versus all right but unsure (best < 1)
    sharp = np.array([[0.99, 0.01], [0.98, 0.02], [0.97, 0.03], [0.05, 0.95]])
    soft = np.array([[0.6, 0.4], [0.4, 0.6], [0.55, 0.45], [0.45, 0.55]])
    assert SEL.fit_temperature(sharp, y) > 1.0 > SEL.fit_temperature(soft, y)
    a = _oof(np.stack([sharp, soft]), folds, (0, 1))
    b = _oof(np.stack([soft, sharp]), folds, (0, 1))
    ens, temps = SEL.ensemble_oof({"a": a, "b": b}, y)
    assert temps["a"][0] == pytest.approx(SEL.fit_temperature(soft, y))  # repeat 0 uses repeat 1
    assert temps["a"][1] == pytest.approx(SEL.fit_temperature(sharp, y))
    expected0 = (SEL.temper(sharp, temps["a"][0]) + SEL.temper(soft, temps["b"][0])) / 2
    assert np.allclose(ens.scores[0], expected0)


def test_the_pre_registered_ensembles_never_contain_the_svm():
    assert SEL.ENSEMBLES == {
        "ens-cnn-mlp": ("cnn", "mlp"),
        "ens-cnn-mlp-logreg": ("cnn", "mlp", "logreg"),
    }
    assert all("svm" not in m for m in SEL.ENSEMBLES.values())


def _toy_models():
    rng = np.random.default_rng(1)
    n, folds = 60, np.array([[i % 3 for i in range(60)]] * 2)
    y = rng.integers(0, 3, n)

    def model(acc):
        s = np.full((2, n, 3), 0.1)
        for r in range(2):
            right = rng.random(n) < acc
            pred = np.where(right, y, (y + 1) % 3)
            s[r, np.arange(n), pred] = 0.8
        return _oof(s, folds, (0, 1))

    return y, model


def test_an_extra_model_must_be_at_least_as_accurate_as_the_best_single_one():
    y, model = _toy_models()
    singles = {"mlp": model(0.9), "logreg": model(0.6)}
    best = max(SEL.mean_accuracy(o, y) for o in singles.values())
    weaker_extra = {"ens-x": model(0.5)}
    choice = SEL.choose_default(singles, weaker_extra, y, 0.25)
    assert "ens-x" not in choice["eligible"] and choice["chosen"] in singles
    stronger = {"ens-y": singles["mlp"]}  # equal accuracy: eligible
    assert SEL.mean_accuracy(stronger["ens-y"], y) >= best
    assert "ens-y" in SEL.choose_default(singles, stronger, y, 0.25)["eligible"]


def test_the_main_neural_network_is_d20_between_the_cnn_and_the_mlp():
    y, model = _toy_models()
    clear = SEL.choose_main_nn(model(0.95), model(0.6), y, 0.25)
    assert clear["chosen"] == "cnn"
    assert SEL.choose_main_nn(model(0.5), model(0.95), y, 0.25)["chosen"] == "mlp"
