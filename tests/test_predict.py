"""The prediction command (D34): any folder of images, any names and extensions, status rows for
unreadable files, the same probabilities for renamed copies, and an offline run that leaves the
cache folders empty."""

import os
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from solar_fault_classification import predict as P
from solar_fault_classification.paths import CLASSES, RAW_IMAGES, RESULTS, TRAINED

PROB_COLS = [f"p_{c}" for c in CLASSES]


class FakePredictor(P.Predictor):
    """Probabilities from the mean colour, so the tests need no model files."""

    model_id = "fake"

    def files(self):
        return []

    def predict(self, items, images):
        out = []
        for img in images:
            m = np.asarray(img, dtype=float).mean(axis=(0, 1)) / 255.0
            v = np.array([m[0], m[1], m[2], 1 - m[0], 1 - m[1], 1 - m[2]]) + 0.01
            out.append(v / v.sum())
        return np.array(out)


def _png(path, colour, size=(40, 30)):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, colour).save(path, format="PNG")


def test_list_images_recurses_skips_hidden_and_sorts_naturally(tmp_path):
    for name in ["b/img10.png", "b/img2.png", "a.png", ".hidden.png", "._a.png", ".cache/x.png"]:
        _png(tmp_path / name, (10, 20, 30))
    found = [p.relative_to(tmp_path).as_posix() for p in P.list_images(tmp_path)]
    assert found == ["a.png", "b/img2.png", "b/img10.png"]


def test_unreadable_files_get_status_rows_and_images_get_probabilities(tmp_path):
    _png(tmp_path / "ok.png", (200, 10, 10))
    (tmp_path / "notes.txt").write_text("not an image")
    (tmp_path / "empty.jpg").write_bytes(b"")
    noise = np.random.default_rng(0).integers(0, 256, (256, 256, 3), dtype=np.uint8)
    jpg = tmp_path / "cut.jpg"
    Image.fromarray(noise).save(jpg, quality=90)
    jpg.write_bytes(jpg.read_bytes()[: len(jpg.read_bytes()) * 6 // 10])  # scan data cut short
    head = tmp_path / "headcut.jpg"
    Image.new("RGB", (64, 64), (0, 90, 200)).save(head, quality=95)
    head.write_bytes(head.read_bytes()[:150])  # cut inside the headers: no picture at all
    df = P.predict_folder(tmp_path, predictor=FakePredictor())
    rows = df.set_index("file")
    assert list(df.columns[:4]) == ["file", "status", "model_id", "pred"]
    assert rows.loc["ok.png", "status"] == "ok" and rows.loc["ok.png", "pred"] in CLASSES
    assert rows.loc["notes.txt", "status"] == "skipped:not_an_image"
    assert rows.loc["empty.jpg", "status"] == "skipped:empty"
    assert rows.loc["cut.jpg", "status"] == "ok:truncated"
    assert rows.loc["headcut.jpg", "status"] == "skipped:unreadable"
    ok = df[df["status"].str.startswith("ok")]
    assert np.allclose(ok[PROB_COLS].sum(axis=1), 1.0)
    assert df.loc[~df["status"].str.startswith("ok"), PROB_COLS].isna().all().all()
    assert (df["model_id"] == "fake").all()


def test_a_folder_with_no_image_is_an_error(tmp_path):
    (tmp_path / "a.txt").write_text("x")
    with pytest.raises(SystemExit):
        P.predict_folder(tmp_path, predictor=FakePredictor(), require_images=True)


def test_the_raw_data_folder_is_refused():
    with pytest.raises(SystemExit):
        P.predict_folder(RAW_IMAGES, predictor=FakePredictor())


def test_unknown_model_ids_are_refused():
    with pytest.raises(SystemExit):
        P.load_predictor("not-a-model")


def _dev_examples(n_per_class=1):
    from solar_fault_classification.data import dataset

    dev = dataset.dev_table()
    picks = dev.groupby("label", sort=True).head(n_per_class)
    return list(picks["path"]), list(picks["label"])


def _available(model_id):
    from solar_fault_classification.selection import ENSEMBLES

    if model_id in ENSEMBLES:
        return P.CHOICE.exists() and all(_available(m) for m in ENSEMBLES[model_id])
    if model_id.startswith("cnn"):
        return (TRAINED / "cnn" / model_id / "model.safetensors").exists()
    return (TRAINED / "classical" / model_id / "model.skops").exists()


# logreg and the CNN cover both loaders; the ensemble is the default (D39).
SLOW_CANDIDATES = ("logreg", "cnn", "ens-cnn-mlp")
SLOW_MODELS = [
    m
    for m in SLOW_CANDIDATES
    if (RESULTS / "data" / "split.csv").exists() and RAW_IMAGES.is_dir() and _available(m)
]  # empty (skipped) in a copy without the raw pictures (S6)


def _dev_features_cached() -> bool:
    from solar_fault_classification.features.catalog import CACHE_DIR

    return any(CACHE_DIR.glob("dinov3_vitb16_512_*.npz"))


@pytest.mark.skipif(
    not (_available("knn") and _available("mlp") and _dev_features_cached()),
    reason="needs the trained S2 models and the cached development features",
)
@pytest.mark.parametrize("model_id", ["knn", "mlp"])
def test_a_picture_gets_the_same_probabilities_whatever_else_is_scored(model_id):
    from solar_fault_classification.classical.data import load_dev
    from solar_fault_classification.features.catalog import CACHE_DIR

    items = load_dev().items.iloc[:64].reset_index(drop=True)  # cached development features
    pred = P.ClassicalPredictor(model_id, cache_dir=CACHE_DIR)

    def score(rows):
        part = items.iloc[rows].reset_index(drop=True)
        return pred.predict(part, [None] * len(part))

    whole = score(list(range(64)))
    alone = np.vstack([score([i]) for i in range(64)])
    sixes = np.vstack([score(list(range(i, min(i + 6, 64)))) for i in range(0, 64, 6)])
    assert np.array_equal(whole, alone) and np.array_equal(whole, sixes)


@pytest.mark.skipif(not P.CHOICE.exists(), reason="no model selection yet")
def test_the_default_model_is_among_the_slow_tested_models():
    assert P.default_model_id() in SLOW_CANDIDATES


@pytest.mark.slow
@pytest.mark.parametrize("model_id", SLOW_MODELS)
def test_renamed_copies_give_identical_probabilities(tmp_path, model_id):
    paths, _ = _dev_examples()
    plain, odd = tmp_path / "plain", tmp_path / "odd"
    odd_names = [
        "รูป ทดสอบ 01.JPG",
        "nested/deeper/second.png",
        "no_extension",
        "UPPER.JPEG",
        "wrong-ext.webp",
        "space name .tif",
    ]
    for i, (src, name) in enumerate(zip(paths, odd_names, strict=True)):
        (plain / f"{i}{os.path.splitext(src)[1]}").parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(src, plain / f"{i}{os.path.splitext(src)[1]}")
        (odd / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(src, odd / name)
    (odd / "readme.txt").write_text("not an image")
    (odd / "empty.png").write_bytes(b"")
    a = P.predict_folder(plain, model_id=model_id)
    b = P.predict_folder(odd, model_id=model_id)
    a_ok = a[a["status"] == "ok"].reset_index(drop=True)
    b_ok = b[b["status"] == "ok"]
    assert len(a_ok) == len(b_ok) == 6
    order = {name: i for i, name in enumerate(odd_names)}
    b_ok = b_ok.assign(k=b_ok["file"].map(order)).sort_values("k").reset_index(drop=True)
    assert np.array_equal(a_ok[PROB_COLS].to_numpy(), b_ok[PROB_COLS].to_numpy())
    assert set(b.loc[~b["status"].str.startswith("ok"), "file"]) == {"readme.txt", "empty.png"}


@pytest.mark.slow
@pytest.mark.parametrize("model_id", SLOW_MODELS)
def test_offline_run_leaves_the_cache_folders_empty(tmp_path, model_id):
    paths, _ = _dev_examples()
    folder = tmp_path / "images"
    folder.mkdir()
    for i, src in enumerate(paths[:3]):
        shutil.copy(src, folder / f"x{i}.img")
    empty = tmp_path / "empty-cache"
    empty.mkdir()
    blocker = tmp_path / "block"
    blocker.mkdir()
    (blocker / "sitecustomize.py").write_text(
        "import socket\n"
        "def _refuse(*a, **k):\n"
        "    raise OSError('network disabled for this test')\n"
        "socket.socket.connect = _refuse\n"
        "socket.create_connection = _refuse\n"
        "socket.getaddrinfo = _refuse\n"
    )
    env = dict(os.environ)
    env |= {
        "TORCH_HOME": str(empty),
        "HF_HOME": str(empty),
        "XDG_CACHE_HOME": str(empty),
        "HF_HUB_OFFLINE": "1",
        "PYTHONPATH": str(blocker),
    }
    out = tmp_path / "pred.csv"
    run = subprocess.run(
        [
            sys.executable,
            "-m",
            "solar_fault_classification.cli",
            "predict",
            str(folder),
            "--model",
            model_id,
            "--out",
            str(out),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert run.returncode == 0, run.stderr[-2000:]
    assert list(empty.rglob("*")) == []
    sub = pd.read_csv(out)
    here = P.predict_folder(folder, model_id=model_id)
    assert np.allclose(sub[PROB_COLS].to_numpy(), here[PROB_COLS].to_numpy(), rtol=0, atol=1e-6)
    assert (sub["status"] == "ok").all() and (sub["model_id"] == model_id).all()
