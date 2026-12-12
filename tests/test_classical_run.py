"""The S2 orchestration end to end on synthetic features: screening, the A2 recipe, tuning
(grids with edge extension, TPE with its time-set budget) and freezing."""

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification
from sklearn.model_selection import StratifiedGroupKFold

from solar_fault_classification.classical import run
from solar_fault_classification.classical.data import DevData
from solar_fault_classification.evaluation import cv
from solar_fault_classification.features.catalog import FeatureSpec

DINO = FeatureSpec(kind="backbone", backbone="dinov2_vits14", img_size=224, pooling="cls")
CLIP = FeatureSpec(kind="backbone", backbone="clip_vitb16", img_size=224, pooling="cls")
PIX = FeatureSpec(kind="pixels", pixels=16)

CFG = {
    "seed": 0,
    "test_train_ratio": 0.5,
    "screening": {
        "logreg": {"prep": ["std"], "C": [0.1, 1.0], "class_weight": [None]},
        "svm": {"prep": ["std"], "kernel": ["linear"], "C": [0.1], "class_weight": [None]},
        "knn": {"prep": ["l2"], "metric": ["cosine"], "k": [3], "weights": ["distance"]},
        "dtree": {
            "prep": ["none"],
            "criterion": ["gini"],
            "ccp_alpha": [0.0],
            "class_weight": [None],
        },
        "mlp": {
            "prep": ["std"],
            "hidden": [[16]],
            "activation": ["relu"],
            "alpha": [0.01],
            "lr": [0.01],
            "batch": [32],
            "epochs": [10],
            "class_weight": [None],
        },
    },
    "tuning": {
        "logreg": {"prep": ["std"], "C": {"logspace": [-2, 0, 3]}, "class_weight": [None]},
        "svm": {"prep": ["std"], "kernel": ["linear"], "C": [0.01, 0.1], "class_weight": [None]},
        "knn": {"prep": ["l2"], "metric": ["cosine"], "k": [1, 3, 5], "weights": ["distance"]},
        "dtree": {
            "prep": ["none"],
            "criterion": ["gini"],
            "ccp_alpha": [0.0, 0.01],
            "class_weight": [None],
        },
        "mlp": {
            "method": "tpe",
            "n_trials_max": 3,
            "pilot_trials": 2,
            "budget_hours": 1.0,
            "extension": {"last_fraction": 0.2, "extra_fraction": 0.5},
            "space": {
                "prep": ["std"],
                "n_layers": [1],
                "width": [8, 16],
                "alpha": {"log_uniform": [1e-4, 1e-1]},
                "lr": {"log_uniform": [1e-3, 1e-2]},
                "batch": [32],
                "activation": ["relu"],
                "epochs": {"int": [5, 15, 5]},
                "class_weight": [None, "balanced"],
            },
        },
    },
}


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "TRIALS", tmp_path / "trials")
    monkeypatch.setattr(run, "OPTUNA_DB", tmp_path / "optuna.sqlite3")
    monkeypatch.setattr(run, "SAMPLERS", tmp_path / "samplers")
    n = 120
    Xa, y = make_classification(
        n_samples=n,
        n_features=12,
        n_informative=8,
        n_classes=6,
        n_clusters_per_class=1,
        random_state=0,
    )
    rng = np.random.default_rng(1)
    X = {
        DINO.key: Xa,
        CLIP.key: Xa + rng.normal(0, 1.0, Xa.shape),
        PIX.key: rng.normal(size=(n, 12)),
    }
    groups = np.arange(n) // 2
    folds = np.empty((2, n), dtype=int)
    for r in range(2):
        sgkf = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=r)
        for k, (_, va) in enumerate(sgkf.split(np.zeros(n), y, groups)):
            folds[r, va] = k
    rel = [f"x/{i}.jpg" for i in range(n)]
    dev = DevData(
        relpaths=rel,
        labels=y,
        groups=groups,
        folds=folds,
        items=pd.DataFrame({"relpath": rel, "path": rel, "sha256": rel}),
        attrs=pd.DataFrame(index=range(n)),
        content_ids=rel,
    )
    return dev, X, tmp_path


def test_screening_tuning_and_freezing_end_to_end(setup):
    dev, X, tmp = setup
    specs = [DINO, CLIP, PIX]
    by_key = {s.key: s for s in specs}
    with cv.workers(2) as parallel:
        records = run.screen(specs, X, dev, CFG, parallel)
        assert set(records) == {(a, s.key) for a in run.ALGORITHMS for s in specs}
        scores = run.feature_scores(run.best_per_feature(records, 0.5), list(by_key))
        assert set(scores) == set(by_key)
        (tmp / "tuning").mkdir()
        selection = run.tune(dev, X, by_key, records, CFG, parallel, tmp)
    saved = json.loads((tmp / "tuning" / "selection.json").read_text())
    assert saved["common_feature"] == selection["common_feature"]
    for alg in run.ALGORITHMS:
        s = selection["algorithms"][alg]
        assert len(s["top2"]) == 2
        assert {run.family(by_key[k]) for k in s["top2"]} == {
            run.family(by_key[k]) for k in s["top2"]
        }
        assert run.family(by_key[s["top2"][0]]) != run.family(by_key[s["top2"][1]])
        assert (tmp / "tuning" / f"tuning_{alg}.csv").exists()
    budget = json.loads(
        (tmp / "samplers" / f"mlp_{run._safe(selection['common_feature'])}.json").read_text()
    )
    assert budget["n_trials"] == 3  # the pilot is fast, so the cap applies
    paths = run.freeze_selection(selection, by_key, refreeze=False, out_dir=tmp / "frozen")
    ids = {p.stem for p in paths}
    assert set(run.ALGORITHMS) <= ids
    with pytest.raises(FileExistsError):
        run.freeze_selection(selection, by_key, refreeze=False, out_dir=tmp / "frozen")


def test_logreg_edge_extension_runs_once(setup):
    dev, X, tmp = setup
    with cv.workers(2) as parallel:
        ev = run.Evaluator(X, dev, parallel, 0)
        records = run.run_grid_study("logreg", DINO.key, ev, CFG)
        again = run.run_grid_study("logreg", DINO.key, ev, CFG)  # resumes: nothing new
    cs = sorted(r["config"]["C"] for r in records)
    assert len(records) in (3, 5)  # 3 grid values, plus 2 beyond an edge when one is chosen
    assert [r["hash"] for r in again] == [r["hash"] for r in records]
    if len(records) == 5:
        assert cs[0] < 0.01 or cs[-1] > 1.0


def test_a2_recipe_varies_one_factor_of_the_top_backbones():
    a1 = [DINO, CLIP, PIX]
    scores = {DINO.key: 0.9, CLIP.key: 0.8, PIX.key: 0.5}
    recipe = {
        "top_backbones": 3,
        "other_poolings": {"cls": ["mean", "cls+mean"]},
        "double_size": {"dinov2": 448, "dinov3": 512},
        "centre_view": True,
        "flip": True,
        "concat_top_two": True,
    }
    keys = [s.key for s in run.a2_specs(a1, scores, recipe)]
    assert keys == [
        "dinov2_vits14@224/squash/mean",
        "dinov2_vits14@224/squash/cls+mean",
        "dinov2_vits14@448/squash/cls",
        "dinov2_vits14@224/centre/cls",
        "dinov2_vits14@224/squash/cls/flip",
        "clip_vitb16@224/squash/mean",
        "clip_vitb16@224/squash/cls+mean",
        "clip_vitb16@224/centre/cls",
        "clip_vitb16@224/squash/cls/flip",
        f"concat[{DINO.key} & {CLIP.key}]",
    ]


def test_combined_spec_takes_each_factor_that_helped():
    variants = [
        FeatureSpec(kind="backbone", backbone="dinov2_vits14", img_size=224, pooling="cls+mean"),
        FeatureSpec(kind="backbone", backbone="dinov2_vits14", img_size=448, pooling="cls"),
        FeatureSpec(
            kind="backbone", backbone="dinov2_vits14", img_size=224, pooling="cls", flip=True
        ),
    ]
    scores = {DINO.key: 0.90, variants[0].key: 0.92, variants[1].key: 0.89, variants[2].key: 0.91}
    comb = run.combined_spec(DINO, variants, scores)
    assert comb is not None and comb.key == "dinov2_vits14@224/squash/cls+mean/flip"
    worse = {k: (0.95 if k == DINO.key else 0.8) for k in scores}
    assert run.combined_spec(DINO, variants, worse) is None
