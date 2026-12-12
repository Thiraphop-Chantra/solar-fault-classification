"""The one-time test evaluation (D33) on a synthetic split: refused without the unlock variable or
with a changed model file, refused a second time without a logged reason, predictions written
before any analysis, and the same probabilities as the prediction command."""

import json
import shutil

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from solar_fault_classification import holdout as H
from solar_fault_classification import predict as P
from solar_fault_classification.data import dataset
from solar_fault_classification.paths import CLASSES, RESULTS

PROB_COLS = [f"p_{c}" for c in CLASSES]


class MeanColour(P.Predictor):
    def __init__(self, model_id, shift=0.0):
        self.model_id, self.shift = model_id, shift

    def files(self):
        return []

    def predict(self, items, images):
        out = []
        for img in images:
            m = np.asarray(img, dtype=float).mean(axis=(0, 1)) / 255.0 + self.shift
            v = np.abs(np.array([m[0], m[1], m[2], 1 - m[0], 1 - m[1], 1 - m[2]])) + 0.01
            out.append(v / v.sum())
        return np.array(out)


@pytest.fixture
def synthetic(tmp_path, monkeypatch):
    """A tiny dataset: 12 development and 6 test images, in a fake raw folder."""
    raw = tmp_path / "raw"
    data = tmp_path / "data"
    data.mkdir()
    rng = np.random.default_rng(0)
    rows = []
    for i in range(18):
        label = CLASSES[i % 6]
        rel = f"{label}/img{i}.png"
        (raw / label).mkdir(parents=True, exist_ok=True)
        arr = rng.integers(0, 255, (24, 32, 3), dtype=np.uint8)
        Image.fromarray(arr).save(raw / rel)
        rows.append(
            {
                "relpath": rel,
                "label": label,
                "split": "test" if i >= 12 else "train",
                "group_id": f"g{i}",
                "fold_r0": i % 3,
            }
        )
    split = pd.DataFrame(rows)
    split.to_csv(data / "split.csv", index=False)
    images = split[["relpath"]].assign(
        content_id=[f"X-{i:03d}" for i in range(18)],
        original_label=split["label"],
        final_label=split["label"],
        status="kept",
        copy_of="",
        framing="module",
        view="photo",
        flags="",
        sha256=[f"{i:064x}" for i in range(18)],
        split=split["split"],
    )
    images.to_csv(data / "images.csv", index=False)
    monkeypatch.setattr(dataset, "RAW_IMAGES", raw)
    return {"data": data, "raw": raw, "out": tmp_path / "results", "log": tmp_path / "log.csv"}


def _models():
    return {"a": MeanColour("a"), "b": MeanColour("b", shift=0.2)}


def test_the_test_set_stays_locked_without_the_unlock_variable(synthetic, monkeypatch):
    monkeypatch.delenv(dataset.UNLOCK_ENV, raising=False)
    with pytest.raises(PermissionError):
        H.evaluate_test(
            synthetic["out"], synthetic["data"], _models(), verify=False, log=synthetic["log"]
        )
    assert not synthetic["log"].exists()


def test_a_changed_model_file_stops_the_evaluation_before_the_test_set_is_read(
    synthetic, monkeypatch, tmp_path
):
    monkeypatch.setenv(dataset.UNLOCK_ENV, "1")
    f = tmp_path / "model.bin"
    f.write_bytes(b"frozen")
    from solar_fault_classification import manifest as MF

    manifest = {"models": {"a": {"files": [MF.file_entry(f)]}}}
    f.write_bytes(b"changed")
    with pytest.raises(SystemExit, match="manifest"):
        H.evaluate_test(
            synthetic["out"], synthetic["data"], _models(), manifest=manifest, log=synthetic["log"]
        )
    assert not synthetic["log"].exists()


def test_a_second_evaluation_needs_a_logged_reason(synthetic, monkeypatch):
    monkeypatch.setenv(dataset.UNLOCK_ENV, "1")
    kw = {"verify": False, "log": synthetic["log"], "figures": False}
    H.evaluate_test(synthetic["out"], synthetic["data"], _models(), **kw)
    with pytest.raises(SystemExit, match="rerun"):
        H.evaluate_test(synthetic["out"], synthetic["data"], _models(), **kw)
    H.evaluate_test(synthetic["out"], synthetic["data"], _models(), rerun_reason="bug fix X", **kw)
    log = pd.read_csv(synthetic["log"])
    assert len(log) == 2 and "bug fix X" in log["purpose"].iloc[1]


def test_predictions_are_on_disk_before_any_analysis(synthetic, monkeypatch):
    monkeypatch.setenv(dataset.UNLOCK_ENV, "1")

    def boom(*a, **k):
        raise RuntimeError("analysis failed")

    monkeypatch.setattr(H, "analyse", boom)
    with pytest.raises(RuntimeError):
        H.evaluate_test(
            synthetic["out"], synthetic["data"], _models(), verify=False, log=synthetic["log"]
        )
    pred = pd.read_csv(synthetic["out"] / "test" / "predictions.csv")
    assert sorted(pred["model_id"].unique()) == ["a", "b"] and len(pred) == 12


def test_test_probabilities_equal_the_prediction_command(synthetic, monkeypatch, tmp_path):
    monkeypatch.setenv(dataset.UNLOCK_ENV, "1")
    H.evaluate_test(
        synthetic["out"],
        synthetic["data"],
        _models(),
        verify=False,
        log=synthetic["log"],
        figures=False,
    )
    pred = pd.read_csv(synthetic["out"] / "test" / "predictions.csv")
    copy = tmp_path / "copy"
    test_rel = pred.loc[pred["model_id"] == "a", "relpath"].tolist()
    for rel in test_rel:
        (copy / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(synthetic["raw"] / rel, copy / rel)
    direct = P.predict_folder(copy, predictor=MeanColour("a")).set_index("file")
    here = pred[pred["model_id"] == "a"].set_index("relpath")
    assert np.allclose(
        here.loc[test_rel, PROB_COLS].to_numpy(),
        direct.loc[test_rel, PROB_COLS].to_numpy(),
        atol=1e-6,
        rtol=0,
    )
    summary = json.loads((synthetic["out"] / "test" / "metrics.json").read_text())
    assert set(summary) >= {"a", "b"} and summary["a"]["n_images"] == 6


def test_the_test_figures_are_drawn_from_the_written_tables(synthetic, monkeypatch):
    monkeypatch.setenv(dataset.UNLOCK_ENV, "1")
    H.evaluate_test(
        synthetic["out"], synthetic["data"], _models(), verify=False, log=synthetic["log"]
    )
    figs = synthetic["out"] / "figures" / "test"
    for name in ("test_models", "test_confusion", "test_per_class", "test_cost", "test_robustness"):
        assert (figs / f"{name}.png").exists(), name
    rob = pd.read_csv(synthetic["out"] / "test" / "robustness.csv")
    assert set(rob["condition"]) == {"normal", "degraded_s160q70"}


def test_error_causes_need_one_registered_code_per_wrong_image(tmp_path):
    tdir = tmp_path / "test"
    tdir.mkdir()
    pd.DataFrame(
        {
            "relpath": ["a.jpg", "b.jpg", "c.jpg"],
            "content_id": ["X-1", "X-2", "X-3"],
            "label": ["Clean", "Dusty", "Dusty"],
            "n_models_wrong": [1, 3, 2],
            "ens-cnn-mlp_pred": ["Clean", "Clean", "Bird-drop"],
        }
    ).to_csv(tdir / "errors.csv", index=False)
    review = tmp_path / "review.csv"

    def write(rows):
        pd.DataFrame(rows, columns=["relpath", "cause", "note"]).to_csv(review, index=False)

    good = [["a.jpg", "low_quality", ""], ["b.jpg", "dust_boundary", "faint film"]]
    write([*good, ["c.jpg", "made_up", ""]])
    with pytest.raises(ValueError, match="unknown"):
        H.error_causes(review, tdir, "ens-cnn-mlp")
    write(good)
    with pytest.raises(ValueError, match="missing"):
        H.error_causes(review, tdir, "ens-cnn-mlp")
    write([*good, ["c.jpg", "multi_condition", ""], ["d.jpg", "unclear", ""]])
    with pytest.raises(ValueError, match="extra"):
        H.error_causes(review, tdir, "ens-cnn-mlp")
    write([*good, ["c.jpg", "dust_boundary", ""]])
    H.error_causes(review, tdir, "ens-cnn-mlp")
    joined = pd.read_csv(tdir / "error_causes.csv", keep_default_na=False)
    assert list(joined["cause"]) == ["low_quality", "dust_boundary", "dust_boundary"]
    assert list(joined["default_wrong"]) == [False, True, True]
    summary = pd.read_csv(tdir / "error_causes_summary.csv").set_index("cause")
    assert summary.loc["dust_boundary", "images"] == 2
    assert summary.loc["dust_boundary", "default_wrong"] == 2
    assert summary.loc["low_quality", "default_wrong"] == 0


def test_error_review_sheets_put_the_default_errors_first(tmp_path):
    raw = tmp_path / "raw"
    rows = []
    for i, (label, pred) in enumerate(
        [("Clean", "Clean"), ("Dusty", "Bird-drop"), ("Snow-Covered", "Snow-Covered")]
    ):
        rel = f"{label}/x{i}.png"
        (raw / label).mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (60, 40), (40 * i, 90, 120)).save(raw / rel)
        rows.append(
            {
                "relpath": rel,
                "content_id": f"X-{i}",
                "label": label,
                "framing": "array",
                "flags": "",
                "n_models_wrong": 1 + i,
                **{f"{m}_pred": pred for m in ("logreg", "svm", "knn", "mlp", "cnn")},
                "dtree_pred": "Bird-drop",
                "ens-cnn-mlp_pred": pred,
            }
        )
    tdir = tmp_path / "test"
    tdir.mkdir()
    pd.DataFrame(rows).to_csv(tdir / "errors.csv", index=False)
    sheets = H.error_review_sheets(tdir, tmp_path / "sheets", "ens-cnn-mlp", raw_dir=raw)
    assert len(sheets) == 1 and sheets[0].exists()
    order = pd.read_csv(tmp_path / "sheets" / "order.csv", keep_default_na=False)
    assert order["content_id"].iloc[0] == "X-1"  # the one the default gets wrong


def test_the_test_feature_cache_folder_can_be_chosen(synthetic, monkeypatch, tmp_path):
    seen = {}

    def fake(manifest, models_root=None, cache=None):
        seen["cache"] = cache
        return _models()

    monkeypatch.setattr(H, "manifest_predictors", fake)
    monkeypatch.setenv(dataset.UNLOCK_ENV, "1")
    kw = {"verify": False, "log": synthetic["log"], "figures": False}
    H.evaluate_test(synthetic["out"], synthetic["data"], test_cache=tmp_path / "tc", **kw)
    assert seen["cache"] == tmp_path / "tc"


def test_the_timed_pass_has_every_model_compute_its_own_features(synthetic, monkeypatch):
    calls = []

    class Cached(MeanColour):
        def __init__(self, model_id, cached=True):
            super().__init__(model_id)
            self.cached = cached

        def uncached(self):
            return Cached(self.model_id, cached=False)

        def predict(self, items, images):
            calls.append((self.model_id, self.cached))
            return super().predict(items, images)

    monkeypatch.setenv(dataset.UNLOCK_ENV, "1")
    H.evaluate_test(
        synthetic["out"],
        synthetic["data"],
        {"a": Cached("a"), "b": Cached("b")},
        verify=False,
        log=synthetic["log"],
        figures=False,
    )
    assert calls[:2] == [("a", False), ("b", False)]  # timed: no shared feature cache
    assert ("a", True) in calls[2:]  # the untimed degraded pass may share it


@pytest.mark.skipif(
    not (P.TRAINED / "classical" / "logreg" / "model.skops").exists(), reason="no S2 model"
)
def test_an_uncached_classical_predictor_keeps_its_model_and_spec(tmp_path):
    pred = P.ClassicalPredictor("logreg", cache_dir=tmp_path).degraded()
    plain = pred.uncached()
    assert plain.cache_dir is None and plain.spec == pred.spec and plain.path == pred.path


def test_the_s2_baselines_are_reported_next_to_the_models_but_kept_out_of_comparisons(
    synthetic, monkeypatch
):
    from solar_fault_classification.classical.baselines import ATTRIBUTE_COLUMNS

    split = pd.read_csv(synthetic["data"] / "split.csv")
    attrs = pd.DataFrame({"relpath": split["relpath"]})
    for k, col in enumerate(ATTRIBUTE_COLUMNS):
        attrs[col] = [f"v{(i + k) % 3}" for i in range(len(split))]
    attrs.to_csv(synthetic["data"] / "image_attributes.csv", index=False)
    monkeypatch.setenv(dataset.UNLOCK_ENV, "1")
    shifts = {"cnn": 0.0, "cnn-seed1": 0.1, "cnn-seed2": 0.2}
    seeds = {m: MeanColour(m, shift=s) for m, s in shifts.items()}
    H.evaluate_test(
        synthetic["out"], synthetic["data"], _models() | seeds, verify=False, log=synthetic["log"]
    )
    assert (synthetic["out"] / "figures" / "test" / "test_confusion.png").exists()
    tdir = synthetic["out"] / "test"
    names = {"baseline-majority", "baseline-attributes"}
    assert names <= set(pd.read_csv(tdir / "metrics_summary.csv")["model_id"])
    assert names <= set(pd.read_csv(tdir / "confusion.csv")["model_id"])
    assert set(pd.read_csv(tdir / "predictions_baselines.csv")["model_id"]) == names
    assert set(pd.read_csv(tdir / "predictions.csv")["model_id"]) == {"a", "b", *seeds, "cnn-x3"}
    mc = pd.read_csv(tdir / "mcnemar.csv")
    assert not names & (set(mc["model_a"]) | set(mc["model_b"]))
    errors = pd.read_csv(tdir / "errors.csv")
    assert not any(c.startswith("baseline") for c in errors.columns)


@pytest.mark.skipif(
    not (RESULTS / "data" / "image_attributes.csv").exists(), reason="needs the S1 tables"
)
def test_the_baselines_are_fitted_on_the_development_images():
    dev = dataset.dev_table(RESULTS / "data")
    some = dev["relpath"].tolist()[:5]  # development rows: nothing here touches the test set
    b = H.baseline_probs(RESULTS / "data", some)
    assert set(b) == {"baseline-majority", "baseline-attributes"}
    y = np.array([CLASSES.index(c) for c in dev["label"]])
    shares = np.bincount(y, minlength=len(CLASSES)) / len(y)
    assert np.allclose(b["baseline-majority"], np.tile(shares, (5, 1)))
    assert b["baseline-attributes"].shape == (5, 6)
    assert np.allclose(b["baseline-attributes"].sum(axis=1), 1)


def test_the_mean_of_the_three_cnn_seeds_is_reported_as_cnn_x3(synthetic, monkeypatch):
    monkeypatch.setenv(dataset.UNLOCK_ENV, "1")
    seeds = {"cnn": 0.0, "cnn-seed1": 0.1, "cnn-seed2": 0.3}
    H.evaluate_test(
        synthetic["out"],
        synthetic["data"],
        {m: MeanColour(m, shift=s) for m, s in seeds.items()},
        verify=False,
        log=synthetic["log"],
        figures=False,
    )
    tdir = synthetic["out"] / "test"
    pred = pd.read_csv(tdir / "predictions.csv")
    p = {m: pred[pred["model_id"] == m].set_index("relpath")[PROB_COLS] for m in [*seeds, "cnn-x3"]}
    mean = (p["cnn"] + p["cnn-seed1"] + p["cnn-seed2"]) / 3
    assert len(p["cnn-x3"]) == 6
    assert np.allclose(p["cnn-x3"], mean.loc[p["cnn-x3"].index], atol=1e-6, rtol=0)
    for table in ("metrics_summary", "robustness", "original_labels"):
        assert "cnn-x3" in set(pd.read_csv(tdir / f"{table}.csv")["model_id"]), table
    cost = pd.read_csv(tdir / "cost.csv")
    assert "cnn-x3" not in set(cost["model_id"])  # no model of its own: the three seeds' files


def test_a_real_cnn_predictor_scores_test_and_gets_a_gradcam_error_gallery(
    synthetic, monkeypatch, tmp_path
):
    import torch

    from solar_fault_classification.cnn.model import build_cnn, save_cnn

    torch.manual_seed(0)
    model, _ = build_cnn("efficientnet_b0", pretrained=False)
    meta = {
        "backbone": "efficientnet_b0",
        "img_size": 32,
        "threads": 2,
        "eval_variant": {"name": "V3", "views": ["centre", "centre-flip"]},
    }
    save_cnn(model.eval(), tmp_path / "models" / "cnn", meta)
    cnn = P.CNNPredictor("cnn", tmp_path / "models")
    assert cnn.files()[0].name == "model.safetensors"
    monkeypatch.setenv(dataset.UNLOCK_ENV, "1")
    H.evaluate_test(
        synthetic["out"],
        synthetic["data"],
        {"cnn": cnn, "a": MeanColour("a")},
        verify=False,
        log=synthetic["log"],
    )
    pred = pd.read_csv(synthetic["out"] / "test" / "predictions.csv")
    assert set(pred["model_id"]) == {"cnn", "a"}
    gal = np.load(synthetic["out"] / "test" / "gradcam_errors.npz")
    assert gal["maps"].shape[1:] == (2, 56, 56) and len(gal["relpaths"]) >= 1
    assert list((synthetic["out"] / "figures" / "test").glob("test_errors_*.png"))
