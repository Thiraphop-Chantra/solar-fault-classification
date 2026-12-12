"""CNN training: LR schedule, class weights, bit-identical and resumable fits, view scoring
(D30, D31). Fits use a random-init EfficientNet-B0 on tiny pictures, so they take seconds."""

import numpy as np
import pytest
import torch
from PIL import Image

from solar_fault_classification.cnn import train as TR
from solar_fault_classification.cnn.transforms import View


def test_lr_warmup_then_cosine_to_one_percent():
    f = [TR.lr_factor(k, total=10, warmup=2, final=0.01) for k in range(10)]
    assert f[0] == pytest.approx(0.5) and f[1] == pytest.approx(1.0) and f[2] == pytest.approx(1.0)
    assert f[5] == pytest.approx(0.615148, abs=1e-6)  # 0.01 + 0.99 * (1 + cos(3*pi/7)) / 2
    assert f[9] == pytest.approx(0.01)
    assert all(a >= b for a, b in zip(f[2:], f[3:], strict=False))


def test_class_weights_are_balanced_over_the_given_rows():
    assert TR.class_weights(np.array([0, 0, 0, 1]), 2).tolist() == pytest.approx([4 / 6, 2.0])


def test_class_weights_refuse_a_missing_class():
    with pytest.raises(ValueError):
        TR.class_weights(np.array([0, 0, 1]), 3)


def _data(n=12, seed=0):
    rng = np.random.default_rng(seed)
    imgs = [Image.fromarray(rng.integers(0, 256, (48, 56, 3), dtype=np.uint8)) for _ in range(n)]
    return imgs, np.array([i % 6 for i in range(n)]), [f"img{i}.jpg" for i in range(n)]


def _cfg(**kw):
    base = {"backbone": "efficientnet_b0", "img_size": 32, "epochs": 2, "batch": 4}
    return TR.CNNConfig(**(base | kw))


def _state(model):
    return {k: v.clone() for k, v in model.state_dict().items()}


def _same(a, b):
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def test_config_hash_follows_every_setting():
    assert _cfg().hash() == _cfg().hash()
    assert _cfg().hash() != _cfg(lr=3e-4).hash()
    assert _cfg().hash() != _cfg(aug={"scale": [0.25, 1.0], "ratio": [0.75, 1.3333333]}).hash()
    assert TR.CNNConfig.from_dict(_cfg(freeze=True).to_dict()) == _cfg(freeze=True)


def test_fit_twice_is_bit_identical_and_the_seed_matters():
    imgs, y, keys = _data()
    a = TR.fit_cnn(_cfg(), imgs, y, keys, seed=3, pretrained=False)
    b = TR.fit_cnn(_cfg(), imgs, y, keys, seed=3, pretrained=False)
    assert _same(_state(a.model), _state(b.model))
    assert a.epoch_loss == b.epoch_loss and len(a.epoch_loss) == 2
    c = TR.fit_cnn(_cfg(), imgs, y, keys, seed=4, pretrained=False)
    assert not _same(_state(a.model), _state(c.model))


def test_pause_then_resume_matches_an_unbroken_fit(tmp_path):
    imgs, y, keys = _data()
    cfg = _cfg(epochs=3, drop_path=0.3)  # drop-path uses the torch RNG the checkpoint keeps
    unbroken = TR.fit_cnn(cfg, imgs, y, keys, seed=3, pretrained=False)
    flag, ckpt = tmp_path / "PAUSE", tmp_path / "ckpt.pt"
    flag.touch()
    paused = TR.fit_cnn(cfg, imgs, y, keys, seed=3, pretrained=False, ckpt=ckpt, pause_flag=flag)
    assert isinstance(paused, TR.Paused) and paused.next_epoch == 1 and ckpt.exists()
    flag.unlink()
    resumed = TR.fit_cnn(cfg, imgs, y, keys, seed=3, pretrained=False, ckpt=ckpt, pause_flag=flag)
    assert isinstance(resumed, TR.FitResult)
    assert _same(_state(unbroken.model), _state(resumed.model))
    assert resumed.epoch_loss == unbroken.epoch_loss


def test_a_checkpoint_of_another_config_is_refused(tmp_path):
    imgs, y, keys = _data()
    flag, ckpt = tmp_path / "PAUSE", tmp_path / "ckpt.pt"
    flag.touch()
    TR.fit_cnn(_cfg(epochs=3), imgs, y, keys, seed=3, pretrained=False, ckpt=ckpt, pause_flag=flag)
    flag.unlink()
    with pytest.raises(ValueError):
        TR.fit_cnn(_cfg(epochs=3, lr=3e-4), imgs, y, keys, seed=3, pretrained=False, ckpt=ckpt)


def test_class_weights_reach_the_loss():
    imgs, _, keys = _data()
    skew = np.array([0] * 7 + [1, 2, 3, 4, 5])
    a = TR.fit_cnn(_cfg(), imgs, skew, keys, seed=3, pretrained=False)
    b = TR.fit_cnn(_cfg(class_weight="balanced"), imgs, skew, keys, seed=3, pretrained=False)
    assert a.epoch_loss != b.epoch_loss


def test_scoring_leaves_the_model_unchanged():
    imgs, y, keys = _data()
    fit = TR.fit_cnn(_cfg(), imgs, y, keys, seed=3, pretrained=False)
    fit.model.train()  # scoring must switch to eval itself (BatchNorm statistics stay fixed)
    before = _state(fit.model)
    views = [View("centre"), View("squash", flip=True), View("centre", scale=1.15)]
    p1 = TR.score_views(fit.model, imgs[0], 32, fit.data_cfg, views)
    p2 = TR.score_views(fit.model, imgs[0], 32, fit.data_cfg, views)
    assert p1.shape == (3, 6) and p1.dtype == np.float64
    assert np.allclose(p1.sum(axis=1), 1.0)
    assert np.array_equal(p1, p2)
    assert _same(before, _state(fit.model))


def test_scores_come_back_in_view_order():
    imgs, y, keys = _data()
    fit = TR.fit_cnn(_cfg(), imgs, y, keys, seed=3, pretrained=False)
    a, b, c = View("centre"), View("squash"), View("centre", scale=1.15)
    p = TR.score_views(fit.model, imgs[1], 32, fit.data_cfg, [a, c, b])
    q = TR.score_views(fit.model, imgs[1], 32, fit.data_cfg, [b, a, c])
    assert np.allclose(p[0], q[1]) and np.allclose(p[1], q[2]) and np.allclose(p[2], q[0])
    assert not np.allclose(p[0], p[2])
