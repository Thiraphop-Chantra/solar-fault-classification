"""CNN image transforms (D30): per-op random streams, training views, evaluation views."""

import numpy as np
import pytest
import torch
from PIL import Image, ImageOps

from solar_fault_classification.cnn import transforms as T
from solar_fault_classification.features.backbone import image_to_tensor
from solar_fault_classification.features.degrade import degrade

CFG = {
    "input_size": (3, 224, 224),
    "mean": (0.485, 0.456, 0.406),
    "std": (0.229, 0.224, 0.225),
    "interpolation": "bicubic",
}
LIGHT = {"scale": [0.4, 1.0], "ratio": [0.75, 1.3333333], "hflip": 0.5}


def _img(w=320, h=240, seed=0):
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8))


def test_op_streams_are_deterministic_and_separate():
    a = T.op_rng(7, 0, "Clean/a.jpg", "crop").random(4)
    assert np.array_equal(a, T.op_rng(7, 0, "Clean/a.jpg", "crop").random(4))
    others = [
        T.op_rng(7, 1, "Clean/a.jpg", "crop"),
        T.op_rng(7, 0, "Clean/b.jpg", "crop"),
        T.op_rng(7, 0, "Clean/a.jpg", "flip"),
        T.op_rng(8, 0, "Clean/a.jpg", "crop"),
    ]
    for other in others:
        assert not np.array_equal(a, other.random(4))


def test_pre_resize_shrinks_to_the_short_side_and_never_enlarges():
    assert T.pre_resize(_img(1000, 800), 448).size == (560, 448)
    assert T.pre_resize(_img(100, 80), 448).size == (100, 80)


def test_sample_crop_stays_inside_the_image_and_respects_the_scale():
    rng = np.random.default_rng(0)
    for _ in range(300):
        left, top, w, h = T.sample_crop(400, 300, (0.4, 1.0), (3 / 4, 4 / 3), rng)
        assert left >= 0 and top >= 0 and left + w <= 400 and top + h <= 300
        assert 0.39 <= (w * h) / (400 * 300) <= 1.0


def test_train_view_is_deterministic_per_image_and_epoch():
    img = _img()
    a = T.train_view(img, LIGHT, 224, CFG, seed=1, epoch=0, key="k")
    assert a.shape == (3, 224, 224) and a.dtype == torch.float32
    assert torch.equal(a, T.train_view(img, LIGHT, 224, CFG, seed=1, epoch=0, key="k"))
    assert not torch.equal(a, T.train_view(img, LIGHT, 224, CFG, seed=1, epoch=1, key="k"))
    assert not torch.equal(a, T.train_view(img, LIGHT, 224, CFG, seed=1, epoch=0, key="j"))


def test_enabling_an_earlier_op_keeps_the_crop_and_flip():
    # rotate and degrade run before the crop; enabled but inert here, they must not shift the
    # crop or flip draws (each op has its own stream: common random numbers across configs)
    img = _img()
    inert = dict(LIGHT, rotate=0.0, degrade={"p": 0.0, "short": [128, 320], "quality": [40, 90]})
    for epoch in range(3):
        a = T.train_view(img, LIGHT, 224, CFG, 1, epoch, "k")
        b = T.train_view(img, inert, 224, CFG, 1, epoch, "k")
        assert torch.equal(a, b)


def test_strong_ops_change_the_view():
    img = _img()
    strong = dict(LIGHT, rotate=15.0, jitter=[0.2, 0.2, 0.1], erase=1.0)
    assert not torch.equal(
        T.train_view(img, LIGHT, 224, CFG, 1, 0, "k"),
        T.train_view(img, strong, 224, CFG, 1, 0, "k"),
    )


def test_eval_views_equal_the_feature_preprocessing():
    img = _img()
    assert torch.equal(
        T.eval_tensor(img, 224, CFG, T.View("centre")), image_to_tensor(img, CFG, "centre")
    )
    assert torch.equal(
        T.eval_tensor(img, 224, CFG, T.View("squash", flip=True)),
        image_to_tensor(ImageOps.mirror(img), CFG, "squash"),
    )


def test_scaled_view_is_1_15_times_larger():
    x = T.eval_tensor(_img(), 224, CFG, T.View("centre", scale=1.15))
    assert x.shape == (3, 258, 258)


def test_degraded_view_is_s160q70():
    img = _img(640, 480)
    expected = image_to_tensor(degrade(img, 160, 70), CFG, "squash")
    assert torch.equal(T.eval_tensor(img, 224, CFG, T.View("squash", degrade=True)), expected)


def test_mask_box_fills_only_the_box_with_the_mean_colour():
    img = _img(100, 50)
    src = np.asarray(img)
    out = np.asarray(T.mask_box(img, (0.2, 0.2, 0.6, 0.8)))
    fill = np.round(src.reshape(-1, 3).mean(axis=0)).astype(np.uint8)
    assert (out[10:40, 20:60] == fill).all()  # x 20..60, y 10..40 in pixels
    outside = np.ones(src.shape[:2], dtype=bool)
    outside[10:40, 20:60] = False
    assert (out[outside] == src[outside]).all()


def test_several_boxes_are_masked_with_the_mean_of_the_original():
    img = _img(100, 50)
    src = np.asarray(img)
    out = np.asarray(T.mask_box(img, [(0.0, 0.0, 0.1, 0.2), (0.9, 0.8, 1.0, 1.0)]))
    fill = np.round(src.reshape(-1, 3).mean(axis=0)).astype(np.uint8)
    assert (out[0:10, 0:10] == fill).all() and (out[40:50, 90:100] == fill).all()
    assert (out[10:40, 10:90] == src[10:40, 10:90]).all()


def test_masked_view_needs_a_box():
    with pytest.raises(ValueError):
        T.eval_tensor(_img(), 224, CFG, T.View("centre", mask=True), box=None)


def test_view_names_are_unique():
    views = [
        T.View(m, s, f, d, k)
        for m in ("centre", "squash")
        for s in (1.0, 1.15)
        for f in (False, True)
        for d in (False, True)
        for k in (False, True)
    ]
    assert len({v.name for v in views}) == len(views)
