"""The pre-registered CNN search (D30): configs per stage, level choice by D20, the combined
config, finalists decided on fresh repeats, and the budget rule (cost only, never results)."""

import numpy as np
import pytest

from solar_fault_classification.cnn import search as S

PLAN = {
    "seed": 20261215,
    "threads": 2,
    "backbones": {
        "convnext_tiny": {"drop_path": 0.1},
        "resnet50": {"drop_path": 0.05},
        "vgg16": {"drop_rate": 0.5},
    },
    "recipe": {
        "img_size": 224,
        "epochs": 15,
        "batch": 16,
        "lr": 1.0e-4,
        "head_lr_mult": 10.0,
        "weight_decay": 0.05,
        "warmup_epochs": 1,
        "final_lr_frac": 0.01,
        "label_smoothing": 0.1,
        "freeze": False,
        "layer_decay": None,
        "class_weight": None,
        "aug": "light",
        "degrade": False,
    },
    "augmentations": {
        "light": {"scale": [0.4, 1.0], "ratio": [0.75, 1.3333333], "hflip": 0.5},
        "strong": {"scale": [0.25, 1.0], "ratio": [0.75, 1.3333333], "hflip": 0.5, "rotate": 15.0},
    },
    "degrade_aug": {"p": 0.5, "short": [128, 320], "quality": [40, 90]},
    "stages": {
        "C1": {"backbones": ["convnext_tiny", "resnet50", "vgg16"]},
        "C2": {
            "factors": {
                "img_size": [288],
                "freeze": [True],
                "aug": ["strong"],
                "degrade": [True],
                "class_weight": ["balanced"],
                "lr_mult": [0.3, 3.0],
                "epochs": [30],
                "layer_decay": [0.75],
            },
        },
    },
}


def _diff(a, b) -> set[str]:
    da, db = a.to_dict(), b.to_dict()
    return {k for k in da if da[k] != db[k]}


def test_c1_resolves_each_family_default():
    configs = S.c1_configs(PLAN)
    assert [c.backbone for c in configs] == ["convnext_tiny", "resnet50", "vgg16"]
    by = {c.backbone: c for c in configs}
    assert by["convnext_tiny"].drop_path == 0.1 and by["resnet50"].drop_path == 0.05
    assert by["vgg16"].drop_rate == 0.5 and by["vgg16"].drop_path is None
    assert by["convnext_tiny"].aug == PLAN["augmentations"]["light"] and by["resnet50"].threads == 2
    assert len({c.hash() for c in configs}) == 3


def test_c2_changes_exactly_one_factor_from_r0():
    r0 = S.r0_config(PLAN, "convnext_tiny")
    variants = S.c2_variants(PLAN, "convnext_tiny")
    assert [(v.factor, v.level) for v in variants] == [
        ("img_size", 288),
        ("freeze", True),
        ("aug", "strong"),
        ("degrade", True),
        ("class_weight", "balanced"),
        ("lr_mult", 0.3),
        ("lr_mult", 3.0),
        ("epochs", 30),
        ("layer_decay", 0.75),
    ]
    expected_field = {"lr_mult": "lr", "degrade": "aug"}
    for v in variants:
        assert _diff(r0, v.config) == {expected_field.get(v.factor, v.factor)}
    lrs = {v.level: v.config.lr for v in variants if v.factor == "lr_mult"}
    assert lrs[0.3] == pytest.approx(3e-5) and lrs[3.0] == pytest.approx(3e-4)
    degrade = next(v for v in variants if v.factor == "degrade").config.aug
    assert degrade == PLAN["augmentations"]["light"] | {"degrade": PLAN["degrade_aug"]}


def _rec(name, folds, bacc):
    folds = np.asarray(folds, dtype=float)
    return {
        "hash": name,
        "config": {"name": name},
        "acc_mean": float(folds.mean()),
        "fold_acc": folds.tolist(),
        "bacc_mean": bacc,
    }


def test_a_level_must_win_by_d20_to_replace_r0():
    r0 = _rec("r0", [0.80, 0.82, 0.81, 0.79, 0.80], 0.79)
    clear = _rec("clear", [0.86, 0.88, 0.87, 0.85, 0.86], 0.85)
    tied_better_bacc = _rec("tied", [0.80, 0.83, 0.81, 0.80, 0.79], 0.82)
    tied_worse_bacc = _rec("tied2", [0.80, 0.83, 0.81, 0.80, 0.79], 0.70)
    assert S.choose({None: r0, "a": clear}, 0.25) == "a"
    assert S.choose({None: r0, "b": tied_better_bacc}, 0.25) == "b"
    assert S.choose({None: r0, "c": tied_worse_bacc}, 0.25) is None


def test_lr_edge_step_only_when_an_edge_wins():
    assert S.lr_edge(PLAN, chosen=3.0) == pytest.approx(9.0)
    assert S.lr_edge(PLAN, chosen=0.3) == pytest.approx(0.09)
    assert S.lr_edge(PLAN, chosen=1.0) is None
    assert S.lr_edge(PLAN, chosen=9.0) is None  # one extra step only


def test_combined_takes_the_chosen_level_of_every_factor():
    chosen = {
        "img_size": 288,
        "freeze": None,
        "aug": "strong",
        "degrade": True,
        "class_weight": None,
        "lr_mult": 3.0,
        "epochs": None,
        "layer_decay": 0.75,
    }
    c = S.combined_config(PLAN, "convnext_tiny", chosen)
    assert (c.img_size, c.freeze, c.class_weight, c.epochs, c.layer_decay) == (
        288,
        False,
        None,
        15,
        0.75,
    )
    assert c.lr == pytest.approx(3e-4)
    assert c.aug == PLAN["augmentations"]["strong"] | {"degrade": PLAN["degrade_aug"]}


def test_finalists_are_the_top_two_by_d20():
    best = _rec("best", [0.90, 0.91, 0.89, 0.90, 0.92], 0.88)
    second = _rec("second", [0.88, 0.89, 0.87, 0.88, 0.89], 0.89)
    third = _rec("third", [0.80, 0.81, 0.79, 0.80, 0.82], 0.80)
    # best beats second by 2.2 points with almost no fold spread: not tied, so best comes first
    assert S.finalists([third, second, best], 0.25) == ["best", "second"]
    assert S.finalists([best], 0.25) == ["best"]


def test_the_finalist_decision_uses_fresh_repeats_only():
    # on repeat 0 (where both were chosen) A looks better; on repeats 1-2 B is clearly better
    a_fresh = _rec("A", [0.80] * 10, 0.80)
    b_fresh = _rec("B", [0.88] * 9 + [0.86], 0.87)
    assert S.decide_finalists(a_fresh, b_fresh, 0.25) == "B"


@pytest.mark.parametrize(
    "cost_a, cost_b, available, expected",
    [(2.0, 3.0, 12.0, 2), (2.0, 3.0, 25.0, 4), (2.0, 3.0, 4.0, 0), (1.0, 1.0, 8.0, 4)],
)
def test_fresh_repeats_for_both_finalists_follow_cost_only(cost_a, cost_b, available, expected):
    assert S.fresh_repeats_both(cost_a, cost_b, available, max_repeats=4) == expected


@pytest.mark.parametrize(
    "cost, available, remaining, expected", [(2.0, 2.0, 2, 1), (3.0, 2.0, 2, 0), (1.0, 9.0, 2, 2)]
)
def test_extra_repeats_for_the_winner_follow_cost_only(cost, available, remaining, expected):
    assert S.extra_repeats(cost, available, remaining) == expected


def test_the_committed_plan_is_consistent():
    plan = S.load_plan()
    names = {v.name for v in S.views_of(plan)}
    assert set(plan["compare_variant"]) <= names
    assert all(set(views) <= names for views in plan["variants"].values())
    assert set(plan["degraded_variant"]) <= names
    c1 = S.c1_configs(plan)
    assert [c.backbone for c in c1] == plan["stages"]["C1"]["backbones"]
    assert all(c.threads == 2 and c.img_size == 224 and c.epochs == 15 for c in c1)
    assert len(S.c2_variants(plan, "convnext_tiny")) == 9
    assert set(plan["stages"]["C1"]["backbones"]) <= set(plan["backbones"])
    assert "efficientnetv2_s" not in plan["stages"]["C1"]["backbones"]
