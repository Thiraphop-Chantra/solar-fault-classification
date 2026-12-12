"""Hand-crafted colour, texture and edge features, pixels, and the robustness degradation."""

import io

import numpy as np
from PIL import Image

from solar_fault_classification.features import handcrafted as hc
from solar_fault_classification.features.degrade import degrade


def _solid(rgb, size=(300, 200)):
    return Image.new("RGB", size, rgb)


def _noise(seed=0, size=(320, 240)):
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 256, (size[1], size[0], 3), dtype=np.uint8))


def test_every_family_has_one_length_for_any_picture_size():
    for fn in (hc.colour_features, hc.texture_features, hc.edge_features):
        a = fn(_noise(0, (320, 240)))
        b = fn(_noise(1, (149, 600)))
        assert a.shape == b.shape and a.ndim == 1
        assert np.isfinite(a).all() and np.isfinite(b).all()


def test_features_are_deterministic():
    img = _noise(3)
    for fn in (hc.colour_features, hc.texture_features, hc.edge_features):
        assert np.array_equal(fn(img), fn(img))


def test_colour_fractions_of_a_white_and_a_brown_picture():
    white = hc.colour_fractions(_solid((250, 250, 250)))
    brown = hc.colour_fractions(_solid((150, 100, 40)))
    assert white["near_white"] == 1.0 and white["brown"] == 0.0
    assert brown["brown"] == 1.0 and brown["near_white"] == 0.0


def test_a_flat_picture_has_no_edges():
    flat = _solid((120, 120, 120))
    assert hc.edge_densities(flat).tolist() == [0.0, 0.0, 0.0]
    assert not hc.edge_features(flat)[: hc.HOG_DIM].any()


def test_a_striped_picture_has_edges():
    a = np.zeros((256, 256, 3), dtype=np.uint8)
    a[:, ::32] = 255
    assert (hc.edge_densities(Image.fromarray(a)) > 0).all()


def test_pixel_features_are_the_squashed_rgb_values():
    f = hc.pixel_features(_solid((255, 0, 0), (640, 100)), size=16)
    assert f.shape == (16 * 16 * 3,)
    rgb = f.reshape(16, 16, 3)
    assert np.allclose(rgb[..., 0], 1.0) and np.allclose(rgb[..., 1:], 0.0)


def test_degrade_shrinks_large_pictures_to_the_short_side():
    out = degrade(_noise(0, (640, 480)), short=160, quality=70)
    assert out.size == (213, 160) and out.mode == "RGB"


def test_degrade_never_enlarges_but_still_recompresses():
    small = _noise(0, (100, 80))
    out = degrade(small, short=160, quality=70)
    assert out.size == (100, 80)
    assert not np.array_equal(np.asarray(out), np.asarray(small))  # JPEG changed the pixels


def test_degrade_is_deterministic():
    a = degrade(_noise(5), short=160, quality=70)
    b = degrade(_noise(5), short=160, quality=70)
    buf_a, buf_b = io.BytesIO(), io.BytesIO()
    a.save(buf_a, "PNG")
    b.save(buf_b, "PNG")
    assert buf_a.getvalue() == buf_b.getvalue()
