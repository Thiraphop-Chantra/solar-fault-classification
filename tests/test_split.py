"""Grouped, stratified train/test split and repeated grouped CV folds."""

import numpy as np
import pandas as pd

from solar_fault_classification.data.split import (
    choose_test_split,
    cv_folds,
    make_groups,
    split_fingerprint,
)

COUNTS = {"A": 150, "B": 120, "C": 90, "D": 60}


def _data(seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    labels = np.concatenate([[k] * v for k, v in COUNTS.items()])
    rel = [f"{lab}/{i:04d}.jpg" for i, lab in enumerate(labels)]
    df = pd.DataFrame({"relpath": rel, "label": labels})
    edges, used = [], set()
    for _ in range(40):  # disjoint small groups of 2-4 images inside a class
        lab = rng.choice(list(COUNTS))
        free = [i for i in df.index[df["label"] == lab] if i not in used]
        members = rng.choice(free, size=rng.integers(2, 5), replace=False)
        used.update(int(m) for m in members)
        edges += [(rel[members[0]], rel[m]) for m in members[1:]]
    df["group"] = df["relpath"].map(make_groups(rel, edges))
    df["tag"] = rng.random(len(df)) < 0.2
    df["short_side"] = rng.integers(100, 2000, len(df))
    return df


def test_groups_join_linked_images_under_their_smallest_member():
    g = make_groups(["c", "a", "b", "d"], [("b", "c"), ("c", "a")])
    assert g == {"a": "a", "b": "a", "c": "a", "d": "d"}


def test_test_split_keeps_groups_whole_and_stratifies_within_one_image():
    df = _data()
    test, info = choose_test_split(df, test_fraction=0.2, n_seeds=20, base_seed=7)
    assert not set(df.loc[test, "group"]) & set(df.loc[~test, "group"])
    for lab, n in COUNTS.items():
        assert abs(int((df.loc[test, "label"] == lab).sum()) - 0.2 * n) <= 1.0
    assert info["seed"] in range(7, 27)


def test_test_split_is_deterministic():
    df = _data()
    a, ia = choose_test_split(df, n_seeds=10, base_seed=3)
    b, ib = choose_test_split(df, n_seeds=10, base_seed=3)
    assert (a == b).all() and ia == ib


def test_cv_folds_keep_groups_whole_in_every_repeat():
    df = _data()
    test, _ = choose_test_split(df, n_seeds=5, base_seed=1)
    dev = df[~test]
    folds = cv_folds(dev, n_folds=5, n_repeats=3, base_seed=11)
    assert list(folds.columns) == ["fold_r0", "fold_r1", "fold_r2"]
    for col in folds:
        per_group = dev.assign(f=folds[col]).groupby("group")["f"].nunique()
        assert (per_group == 1).all()
        assert sorted(folds[col].unique()) == [0, 1, 2, 3, 4]
    assert not (folds["fold_r0"] == folds["fold_r1"]).all()


def test_fingerprint_changes_when_any_assignment_changes():
    df = pd.DataFrame(
        {"relpath": ["a", "b", "c"], "split": ["train", "test", "train"], "fold_r0": [0, -1, 1]}
    )
    f1 = split_fingerprint(df)
    df.loc[2, "fold_r0"] = 0
    assert split_fingerprint(df) != f1 and len(f1) == 16
