"""Searches: grid expansion, crash-safe resume, the selection rule and its extensions."""

import json

import numpy as np
import pytest

from solar_fault_classification.classical import search


def test_grid_expansion_is_a_cartesian_product_in_listed_order():
    grid = [
        {"kernel": ["rbf"], "C": [1, 10], "gamma_mult": [0.5]},
        {"kernel": ["linear"], "C": [0.1]},
    ]
    configs = search.expand(grid, algorithm="svm", feature="f")
    assert [(c["kernel"], c["C"]) for c in configs] == [("rbf", 1), ("rbf", 10), ("linear", 0.1)]
    assert all(c["algorithm"] == "svm" and c["feature"] == "f" for c in configs)
    assert "gamma_mult" not in configs[2]


def test_logspace_notation_expands_to_rounded_values():
    configs = search.expand({"C": {"logspace": [-1, 1, 3]}}, algorithm="logreg", feature="f")
    assert [c["C"] for c in configs] == [0.1, 1.0, 10.0]


def test_config_hash_ignores_key_order_but_not_values():
    a = {"algorithm": "knn", "k": 5, "feature": "f"}
    b = {"feature": "f", "k": 5, "algorithm": "knn"}
    assert search.config_hash(a) == search.config_hash(b)
    assert search.config_hash(a) != search.config_hash(a | {"k": 7})


def _fake_eval(calls):
    def evaluate(config):
        calls.append(config["C"])
        return {"acc_mean": float(config["C"]), "fold_acc": [float(config["C"])] * 3}

    return evaluate


def test_grid_study_resumes_after_a_crash_mid_write(tmp_path):
    configs = search.expand({"C": [1, 2, 3, 4]}, algorithm="logreg", feature="f")
    path = tmp_path / "s.jsonl"
    calls = []
    search.GridStudy(path).run(configs[:3], _fake_eval(calls))
    # simulate a crash while the third record was being written
    lines = path.read_text("utf-8").splitlines(keepends=True)
    path.write_text("".join(lines[:2]) + lines[2][:10], "utf-8")
    calls.clear()
    records = search.GridStudy(path).run(configs, _fake_eval(calls))
    assert calls == [3, 4]  # the cut record and the new one; 1 and 2 are reused
    assert [r["config"]["C"] for r in records] == [1, 2, 3, 4]


def test_tpe_study_resumes_after_a_crash_during_a_trial(tmp_path):
    def space(trial):
        return {"algorithm": "mlp", "feature": "f", "x": trial.suggest_float("x", -2, 2)}

    def evaluate(config):
        return {"acc_mean": -((config["x"] - 0.5) ** 2), "fold_acc": [0.0, 0.0]}

    class Crash(Exception):
        pass

    def crashing_after(n):
        count = {"n": 0}

        def ev(config):
            count["n"] += 1
            if count["n"] > n:
                raise Crash
            return evaluate(config)

        return ev

    straight = search.TPEStudy("s", tmp_path / "a.sqlite3", tmp_path / "a.pkl", seed=3)
    want = [r["config"]["x"] for r in straight.run(space, evaluate, n_trials=14)]
    resumed = search.TPEStudy("s", tmp_path / "b.sqlite3", tmp_path / "b.pkl", seed=3)
    with pytest.raises(Crash):
        resumed.run(space, crashing_after(11), n_trials=14)  # trial 12 (TPE) left RUNNING
    again = search.TPEStudy("s", tmp_path / "b.sqlite3", tmp_path / "b.pkl", seed=3)
    got = [r["config"]["x"] for r in again.run(space, evaluate, n_trials=14)]
    assert got == want


def _rec(name, fold_acc, bacc):
    fold_acc = np.asarray(fold_acc, dtype=float)
    return {
        "hash": name,
        "config": {"algorithm": "logreg", "feature": "f", "name": name},
        "fold_acc": fold_acc.tolist(),
        "acc_mean": float(fold_acc.mean()),
        "bacc_mean": bacc,
    }


def test_a_clearly_less_accurate_config_is_not_tied():
    best = _rec("a", [0.80] * 25, bacc=0.70)
    worse = _rec("b", [0.79] * 25, bacc=0.90)  # constant gap: zero spread, so not noise
    sel = search.select([worse, best], test_train_ratio=0.25)
    assert sel["chosen"]["config"]["name"] == "a"
    assert sel["tie_set"] == ["a"]


def test_within_noise_the_higher_balanced_accuracy_wins():
    base = np.linspace(0.70, 0.90, 25)
    a = _rec("a", base + 0.002, bacc=0.70)
    b = _rec("b", base + 0.02 * (-1.0) ** np.arange(25), bacc=0.80)  # noisy, mean +0.0008
    assert a["acc_mean"] > b["acc_mean"]
    sel = search.select([a, b], test_train_ratio=0.25)
    assert sel["best"]["config"]["name"] == "a"
    assert sel["chosen"]["config"]["name"] == "b"


def test_exact_ties_follow_the_canonical_parameter_order():
    x = _rec("x", [0.8] * 25, bacc=0.7)
    y = _rec("y", [0.8] * 25, bacc=0.7)
    assert search.select([y, x], 0.25)["chosen"]["config"]["name"] == "x"
    assert search.select([x, y], 0.25)["chosen"]["config"]["name"] == "x"


def test_second_feature_set_comes_from_another_backbone():
    scores = {
        "dinov2_vitb14@224/squash/cls": ("dinov2_vitb14", 0.90),
        "dinov2_vitb14@224/squash/cls+mean": ("dinov2_vitb14", 0.89),
        "siglip2_vitb16@224/squash/map": ("siglip2_vitb16", 0.85),
    }
    recs = {k: _rec(k, [acc] * 25, bacc=0.5) for k, (_, acc) in scores.items()}
    top = search.top_two(recs, family={k: f for k, (f, _) in scores.items()}, test_train_ratio=0.25)
    assert top == ["dinov2_vitb14@224/squash/cls", "siglip2_vitb16@224/squash/map"]


@pytest.mark.parametrize(
    "grid, chosen, want",
    [
        ({"C": {"logspace": [-4, 2, 13]}}, {"C": 100.0}, [316.228, 1000.0]),
        ({"C": {"logspace": [-4, 2, 13]}}, {"C": 0.0001}, [3.16228e-05, 1e-05]),
        ({"C": {"logspace": [-4, 2, 13]}}, {"C": 0.1}, []),
        ({"k": [1, 3, 21, 31]}, {"k": 31}, [41, 51]),
        ({"k": [1, 3, 21, 31]}, {"k": 1}, []),
        ({"ccp_alpha": [0.0, 0.01, 0.1]}, {"ccp_alpha": 0.1}, [1.0, 10.0]),
        ({"ccp_alpha": [0.0, 0.01, 0.1]}, {"ccp_alpha": 0.0}, []),
    ],
)
def test_edge_extension_adds_two_steps_beyond_a_chosen_edge(grid, chosen, want):
    configs = search.expand(grid, algorithm="a", feature="f")
    axis = next(iter(chosen))
    pick = next(c for c in configs if c[axis] == pytest.approx(chosen[axis]))
    new = search.edge_extension(grid, pick, algorithm="a", feature="f")
    assert [c[axis] for c in new] == pytest.approx(want)


def test_edge_extension_of_a_pca_size_doubles_it():
    grid = {"prep": ["none", "std+pca8", "std+pca64"], "ccp_alpha": [0.0, 0.01, 0.1]}
    configs = search.expand(grid, algorithm="dtree", feature="f")
    pick = next(c for c in configs if c["prep"] == "std+pca64" and c["ccp_alpha"] == 0.01)
    new = search.edge_extension(grid, pick, algorithm="dtree", feature="f")
    assert sorted({c["prep"] for c in new}) == ["std+pca128", "std+pca256"]
    assert {c["ccp_alpha"] for c in new} == {0.0, 0.01, 0.1}  # crossed with the other axis


def test_records_are_json_lines(tmp_path):
    path = tmp_path / "s.jsonl"
    configs = search.expand({"C": [1]}, algorithm="logreg", feature="f")
    search.GridStudy(path).run(configs, lambda c: {"acc_mean": 1.0, "fold_acc": [1.0]})
    rec = json.loads(path.read_text("utf-8").splitlines()[0])
    assert rec["hash"] == search.config_hash(configs[0]) and rec["config"] == configs[0]


def test_an_axis_can_mix_values_and_a_logspace():
    configs = search.expand(
        {"ccp_alpha": [0.0, {"logspace": [-2, -1, 2]}]}, algorithm="dtree", feature="f"
    )
    assert [c["ccp_alpha"] for c in configs] == [0.0, 0.01, 0.1]
