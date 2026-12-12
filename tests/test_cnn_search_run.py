"""The CNN search end to end on a tiny synthetic plan (D30): C1 → C2 → C3 → seeds, resumable,
with every decision exported. Random-init networks on 24 small pictures; about a minute."""

import json

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from solar_fault_classification.classical.data import DevData
from solar_fault_classification.cnn import runner as R
from solar_fault_classification.cnn import search as S

pytestmark = pytest.mark.slow

TINY = {
    "seed": 5,
    "threads": 2,
    "test_train_ratio": 0.25,
    "pretrained": False,
    "pre_resize": 1.5,
    "budget_hours": 100.0,
    "freeze_date": "2099-01-01T00:00:00+00:00",
    "workers": {"default": 1},
    "backbones": {"efficientnet_b0": {"drop_path": 0.1}, "resnet50": {"drop_path": 0.05}},
    "recipe": {
        "img_size": 32,
        "epochs": 2,
        "batch": 4,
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
    "augmentations": {"light": {"scale": [0.4, 1.0], "ratio": [0.75, 1.3333333], "hflip": 0.5}},
    "degrade_aug": {"p": 0.5, "short": [16, 24], "quality": [40, 90]},
    "views": [{"mode": "centre"}, {"mode": "centre", "flip": True}, {"mode": "squash"}],
    "compare_variant": ["centre", "centre-flip"],
    "variants": {"V1": ["centre"], "V2": ["squash"], "V3": ["centre", "centre-flip"]},
    "stages": {
        "C1": {"repeats": [0], "backbones": ["efficientnet_b0", "resnet50"]},
        "C2": {"repeats": [0], "factors": {"lr_mult": [3.0], "epochs": [3]}},
        "C3": {"finalists": 2, "repeats": [1]},
        "seeds": {"base_seeds": [6], "repeats": [0]},
        "final": {"seeds": [5, 6]},
    },
}


def _dev(tmp_path, n=24) -> DevData:
    rng = np.random.default_rng(1)
    rows = []
    for i in range(n):
        arr = np.clip(rng.integers(0, 80, (36, 44, 3)) + (i % 6) * 30, 0, 255).astype(np.uint8)
        path = tmp_path / "img" / f"{i}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(arr).save(path)
        rows.append({"relpath": f"c/{i}.png", "path": str(path), "sha256": f"{i:064x}"})
    items = pd.DataFrame(rows)
    return DevData(
        relpaths=items["relpath"].tolist(),
        labels=np.array([i % 6 for i in range(n)]),
        groups=np.arange(n),
        folds=np.array([[i % 3 for i in range(n)], [(i // 2) % 3 for i in range(n)]]),
        items=items,
        attrs=pd.DataFrame({"relpath": items["relpath"]}),
        content_ids=[f"X-{i:03d}" for i in range(n)],
    )


def test_the_search_runs_every_stage_by_the_rules(tmp_path):
    dev, store, out = _dev(tmp_path), tmp_path / "runs", tmp_path / "results"
    search = S.Search(TINY, dev, store, out, n_jobs=1, log=lambda m: None)
    assert search.all() == "done"
    sel = json.loads((out / "cnn" / "selection.json").read_text())
    table = pd.read_csv(out / "cnn" / "screening.csv")
    # C1 compared both backbones on repeat 0 and kept the rule's choice
    c1 = table[table["stage"] == "C1"]
    assert sorted(c1["backbone"]) == ["efficientnet_b0", "resnet50"]
    assert sel["C1"]["backbone"] in ("efficientnet_b0", "resnet50")
    # C2 varied one factor at a time on the C1 winner only
    c2 = table[table["stage"] == "C2"]
    assert set(c2["backbone"]) == {sel["C1"]["backbone"]}
    assert {"lr_mult", "epochs"} <= set(c2["factor"].dropna())
    top = sel["C2"]["finalists"]
    assert len(top) == 2 and len(set(top)) == 2 and set(top) <= set(sel["C2"]["pool"])
    # C3 ran the fresh repeat for both finalists and the winner is one of them
    assert sel["C3"]["pairs_run"] == [1] and sel["C3"]["winner"] in top
    assert sel["C3"]["winner_repeats"] == [0, 1]
    # seeds: the winner on repeat 0 with the main seed and the extra one
    assert [row["base_seed"] for row in sel["seeds"]["per_seed"]] == [5, 6]
    assert R.read_record(store, sel["C3"]["winner"], 6, 0, 0).meta["base_seed"] == 6
    # a second run finds every record and repeats the same decisions
    again = S.Search(TINY, dev, store, out, n_jobs=1, log=lambda m: None)
    assert again.all() == "done"
    assert json.loads((out / "cnn" / "selection.json").read_text())["C3"] == sel["C3"]


def test_a_paused_search_stops_and_resumes(tmp_path):
    dev, store, out = _dev(tmp_path), tmp_path / "runs", tmp_path / "results"
    R.pause(store)
    assert S.Search(TINY, dev, store, out, n_jobs=1, log=lambda m: None).all() == "paused"
    assert not list(store.glob("*/s*/r*f*.json"))
    R.resume(store)
    assert S.Search(TINY, dev, store, out, n_jobs=1, log=lambda m: None).all() == "done"


def test_the_budget_plan_is_made_once_and_kept(tmp_path):
    dev, store, out = _dev(tmp_path), tmp_path / "runs", tmp_path / "results"
    tight = dict(TINY, budget_hours=0.0)  # nothing fits: the repeat-0 winner goes on alone
    search = S.Search(tight, dev, store, out, n_jobs=1, log=lambda m: None)
    assert search.all() == "done"
    sel = json.loads((out / "cnn" / "selection.json").read_text())
    assert sel["budget"]["fresh_repeats_both"] == 0 and sel["C3"]["pairs_run"] == []
    assert sel["C3"]["winner"] == sel["C2"]["finalists"][0]
    assert sel["C3"]["winner_repeats"] == [0]
    planned = sel["budget"]["planned_at"]
    S.Search(TINY, dev, store, out, n_jobs=1, log=lambda m: None).all()
    assert (
        json.loads((out / "cnn" / "selection.json").read_text())["budget"]["planned_at"] == planned
    )


def test_the_frozen_entry_and_exports_follow_the_search(tmp_path):
    from solar_fault_classification.cnn.export import export_cnn, frozen_entry

    dev, store, out = _dev(tmp_path), tmp_path / "runs", tmp_path / "results"
    assert S.Search(TINY, dev, store, out, n_jobs=1, log=lambda m: None).all() == "done"
    state = json.loads((store / "state.json").read_text())
    entry = frozen_entry(TINY, store, dev, state, 0.25)
    assert entry["config_hash"] == state["C3"]["winner"]
    assert entry["eval_variant"]["name"] in TINY["variants"]
    assert entry["final_seeds"] == {"cnn": 5, "cnn-seed1": 6}
    summary = export_cnn(TINY, store, dev, entry, state, out)
    assert 0.0 <= summary["accuracy"] <= 1.0
    for name in (
        "metrics_summary",
        "per_class",
        "confusion",
        "fold_metrics",
        "oof_predictions",
        "tta",
        "seeds",
        "factors",
    ):
        assert (out / "cnn" / f"{name}.csv").exists(), name
    assert not (out / "cnn" / "robustness.csv").exists()  # TINY has no degraded views
    seeds = pd.read_csv(out / "cnn" / "seeds.csv")
    assert seeds["model"].str.startswith("cnn-x3").sum() == 1
    tta = pd.read_csv(out / "cnn" / "tta.csv")
    assert tta["chosen"].sum() == 1 and set(tta["variant"]) == set(TINY["variants"])
    from solar_fault_classification.viz.cnn_figures import make_cnn_figures

    figs = make_cnn_figures(out, store, entry, dev, None)
    names = {p.stem for p in figs}
    assert {"cnn_backbones", "cnn_factors", "cnn_seeds_tta", "cnn_training"} <= names
    assert all(p.exists() and p.stat().st_size > 10_000 for p in figs)
