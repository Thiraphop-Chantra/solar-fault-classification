"""The CNN fold runner (D31): one record per (config, seed, repeat, fold), fold isolation, resume
after a pause, OOF assembly, code stamps. Fits are tiny random-init EfficientNet-B0 runs."""

import json
import threading
import time

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from solar_fault_classification.classical.data import DevData
from solar_fault_classification.cnn import runner as R
from solar_fault_classification.cnn.train import CNNConfig
from solar_fault_classification.cnn.transforms import View, pre_resize
from solar_fault_classification.data.image_io import load_rgb

VIEWS = [View("centre"), View("centre", flip=True), View("squash"), View("squash", scale=1.15)]


def _dev(tmp_path, n=24, n_folds=3) -> DevData:
    rng = np.random.default_rng(0)
    rows = []
    for i in range(n):
        label = i % 6
        arr = np.clip(rng.integers(0, 80, (40, 52, 3)) + label * 30, 0, 255).astype(np.uint8)
        path = tmp_path / "img" / f"c{label}" / f"{i}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(arr).save(path)
        rows.append({"relpath": f"c{label}/{i}.png", "path": str(path), "sha256": f"{i:064x}"})
    items = pd.DataFrame(rows)
    return DevData(
        relpaths=items["relpath"].tolist(),
        labels=np.array([i % 6 for i in range(n)]),
        groups=np.arange(n),
        folds=np.array([[i % n_folds for i in range(n)]]),
        items=items,
        attrs=pd.DataFrame({"relpath": items["relpath"]}),
        content_ids=[f"X-{i:03d}" for i in range(n)],
    )


def _cfg(**kw) -> CNNConfig:
    return CNNConfig(
        **({"backbone": "efficientnet_b0", "img_size": 32, "epochs": 2, "batch": 4} | kw)
    )


def _tasks(cfg, folds=(0, 1, 2), gallery=None, base_seed=11):
    return [
        R.FoldTask(
            config=cfg.to_dict(),
            base_seed=base_seed,
            repeat=0,
            fold=f,
            views=VIEWS,
            gallery=gallery or {},
            pretrained=False,
        )
        for f in folds
    ]


def _val(dev, fold):
    return [r for r, k in zip(dev.relpaths, dev.folds[0], strict=True) if k == fold]


def test_fold_seed_depends_on_base_repeat_and_fold_only():
    assert R.fold_seed(11, 0, 1) == R.fold_seed(11, 0, 1)
    assert len({R.fold_seed(11, r, f) for r in range(5) for f in range(5)}) == 25
    assert R.fold_seed(11, 0, 1) != R.fold_seed(12, 0, 1)


def test_records_score_every_validation_image_once(tmp_path):
    dev, store = _dev(tmp_path), tmp_path / "store"
    status = R.run_tasks(_tasks(_cfg()), dev, store, n_jobs=1)
    assert sorted(status.values()) == ["done"] * 3
    oof = R.load_oof(store, _cfg().hash(), 11, [0], dev, ["centre", "centre-flip"])
    assert oof.scores.shape == (1, 24, 6) and np.allclose(oof.scores.sum(axis=2), 1.0)
    for f in range(3):
        rec = R.read_record(store, _cfg().hash(), 11, 0, f)
        assert rec.relpaths == _val(dev, f)
        assert rec.views == [v.name for v in VIEWS] and rec.probs.shape == (8, 4, 6)
        idx = [dev.relpaths.index(r) for r in rec.relpaths]
        assert np.allclose(oof.scores[0, idx], rec.probs[:, [0, 1]].mean(axis=1))


def test_training_never_sees_the_validation_fold(tmp_path):
    dev, store = _dev(tmp_path), tmp_path / "store"
    R.run_tasks(_tasks(_cfg(), folds=(1,)), dev, store, n_jobs=1)
    meta = R.read_record(store, _cfg().hash(), 11, 0, 1).meta
    train = [r for r, k in zip(dev.relpaths, dev.folds[0], strict=True) if k != 1]
    assert meta["n_train"] == 16 and meta["train_relpaths_sha256"] == R.relpaths_hash(train)
    assert not set(_val(dev, 1)) & set(train)


def test_every_config_gets_the_same_fold_seed(tmp_path):
    dev, store = _dev(tmp_path), tmp_path / "store"
    R.run_tasks(_tasks(_cfg(), folds=(0,)) + _tasks(_cfg(lr=3e-4), folds=(0,)), dev, store, 1)
    a = R.read_record(store, _cfg().hash(), 11, 0, 0).meta["seed"]
    b = R.read_record(store, _cfg(lr=3e-4).hash(), 11, 0, 0).meta["seed"]
    assert a == b == R.fold_seed(11, 0, 0)


def test_finished_folds_are_skipped(tmp_path):
    dev, store = _dev(tmp_path), tmp_path / "store"
    R.run_tasks(_tasks(_cfg()), dev, store, n_jobs=1)
    again = R.run_tasks(_tasks(_cfg()), dev, store, n_jobs=1)
    assert sorted(again.values()) == ["skipped"] * 3


def test_nothing_starts_while_paused(tmp_path):
    dev, store = _dev(tmp_path), tmp_path / "store"
    R.pause(store)
    status = R.run_tasks(_tasks(_cfg()), dev, store, n_jobs=1)
    assert sorted(status.values()) == ["paused"] * 3
    assert not list(store.rglob("r*f*.json")) and not list(store.rglob("*.pt"))


def test_pause_mid_run_then_resume_matches_an_unbroken_run(tmp_path):
    dev, cfg = _dev(tmp_path), _cfg(epochs=6, drop_path=0.2)
    R.run_tasks(_tasks(cfg), dev, tmp_path / "a", n_jobs=1)
    store, out = tmp_path / "b", {}
    worker = threading.Thread(target=lambda: out.update(R.run_tasks(_tasks(cfg), dev, store, 1)))
    worker.start()
    deadline = time.time() + 120
    while not list(store.rglob("*.pt")) and time.time() < deadline:
        time.sleep(0.02)
    R.pause(store)
    worker.join(timeout=300)
    assert sorted(out.values()) == ["paused"] * 3
    assert not list(store.rglob("r*f*.json")) and len(list(store.rglob("*.pt"))) == 1
    R.resume(store)
    assert sorted(R.run_tasks(_tasks(cfg), dev, store, 1).values()) == ["done"] * 3
    for f in range(3):
        a = R.read_record(tmp_path / "a", cfg.hash(), 11, 0, f)
        b = R.read_record(store, cfg.hash(), 11, 0, f)
        assert np.array_equal(a.probs, b.probs)
    assert not list(store.rglob("*.pt"))  # checkpoints go once their record exists


def test_missing_fold_or_another_code_stamp_is_refused(tmp_path):
    dev, store = _dev(tmp_path), tmp_path / "store"
    R.run_tasks(_tasks(_cfg()), dev, store, n_jobs=1)
    side = R.record_path(store, _cfg().hash(), 11, 0, 2).with_suffix(".json")
    meta = json.loads(side.read_text())
    side.write_text(json.dumps(meta | {"code_stamp": "0" * 16}))
    with pytest.raises(ValueError, match="stamp"):
        R.load_oof(store, _cfg().hash(), 11, [0], dev, ["centre"])
    side.unlink()
    with pytest.raises(FileNotFoundError):
        R.load_oof(store, _cfg().hash(), 11, [0], dev, ["centre"])


def test_gallery_images_get_cams_and_masked_scores(tmp_path):
    dev, store = _dev(tmp_path), tmp_path / "store"
    gallery = {dev.relpaths[0]: None, dev.relpaths[3]: (0.1, 0.1, 0.5, 0.5)}  # both in fold 0
    R.run_tasks(_tasks(_cfg(), folds=(0, 1), gallery=gallery), dev, store, n_jobs=1)
    rec = R.read_record(store, _cfg().hash(), 11, 0, 0)
    assert rec.cam_relpaths == [dev.relpaths[0], dev.relpaths[3]]
    assert rec.cam.shape == (
        2,
        2,
        2,
        56,
        56,
    )  # images, views (centre, squash), targets (pred, true)
    assert 0.0 <= float(rec.cam.min()) and float(rec.cam.max()) <= 1.0
    assert rec.mask_relpaths == [dev.relpaths[3]] and rec.mask_probs.shape == (1, 4, 6)
    other = R.read_record(store, _cfg().hash(), 11, 0, 1)
    assert other.cam_relpaths == [] and other.mask_relpaths == []


def test_the_training_image_cache_is_lossless(tmp_path):
    dev = _dev(tmp_path)
    cached = R.train_images(dev.items.iloc[:3], short=24, cache_dir=tmp_path / "cache")
    again = R.train_images(dev.items.iloc[:3], short=24, cache_dir=tmp_path / "cache")
    for img, img2, path in zip(cached, again, dev.items["path"][:3], strict=True):
        direct = pre_resize(load_rgb(path), 24)
        assert np.array_equal(np.asarray(img), np.asarray(direct))
        assert np.array_equal(np.asarray(img2), np.asarray(direct))


@pytest.mark.slow
def test_the_worker_count_never_changes_a_record(tmp_path):
    dev = _dev(tmp_path)
    R.run_tasks(_tasks(_cfg()), dev, tmp_path / "one", n_jobs=1)
    R.run_tasks(_tasks(_cfg()), dev, tmp_path / "two", n_jobs=2)
    for f in range(3):
        a = R.read_record(tmp_path / "one", _cfg().hash(), 11, 0, f)
        b = R.read_record(tmp_path / "two", _cfg().hash(), 11, 0, f)
        assert np.array_equal(a.probs, b.probs) and a.meta["epoch_loss"] == b.meta["epoch_loss"]
