"""Backbone preprocessing: 'squash' keeps the whole picture, 'centre' crops it like timm's eval."""

import numpy as np
from PIL import Image

from solar_fault_classification.features.backbone import image_to_tensor

CFG = {
    "input_size": (3, 224, 224),
    "mean": (0.0, 0.0, 0.0),
    "std": (1.0, 1.0, 1.0),
    "interpolation": "bicubic",
}


def _wide_with_red_left_edge() -> Image.Image:
    a = np.zeros((100, 400, 3), dtype=np.uint8)
    a[:, :, 2] = 255  # blue
    a[:, :20] = (255, 0, 0)  # red strip at the left edge (5 % of the width)
    return Image.fromarray(a)


def test_squash_view_keeps_the_left_edge_of_a_wide_picture():
    t = image_to_tensor(_wide_with_red_left_edge(), CFG, mode="squash")
    assert tuple(t.shape) == (3, 224, 224)
    assert float(t[0, 112, 2]) > 0.9 and float(t[2, 112, 2]) < 0.1


def test_centre_view_crops_the_sides_of_a_wide_picture():
    t = image_to_tensor(_wide_with_red_left_edge(), CFG, mode="centre")
    assert tuple(t.shape) == (3, 224, 224)
    assert float(t[0, 112, 2]) < 0.1 and float(t[2, 112, 2]) > 0.9


# --- named poolings (S2, decision D21) ----------------------------------------------------------

import pytest  # noqa: E402

from solar_fault_classification.features.backbone import embed_one, pool  # noqa: E402


def _tiny(name, size):
    import timm
    import torch

    torch.manual_seed(0)
    return timm.create_model(name, pretrained=False, num_classes=0, img_size=size).eval()


@pytest.mark.parametrize(
    "name, size, default",
    [
        ("vit_small_patch14_dinov2.lvd142m", 56, "cls"),  # DINOv2: class token
        ("vit_small_patch16_dinov3.lvd1689m", 64, "mean"),  # DINOv3 (Eva): patch-token mean
        ("vit_base_patch16_siglip_224.v2_webli", 32, "map"),  # SigLIP 2: attention-pool head
    ],
)
def test_named_pooling_matches_the_models_own_output(name, size, default):
    import torch

    model = _tiny(name, size)
    x = torch.randn(1, 3, size, size)
    with torch.inference_mode():
        own = model(x).numpy()
    out = embed_one(model, x)
    assert np.array_equal(pool(out, default), own)


def test_mean_pooling_skips_the_prefix_tokens():
    import torch

    model = _tiny("vit_small_patch16_dinov3.lvd1689m", 64)  # 1 class + 4 register tokens
    x = torch.randn(1, 3, 64, 64)
    with torch.inference_mode():
        tokens = model.forward_features(x)
    out = embed_one(model, x)
    assert np.allclose(out["mean"], tokens[:, 5:].mean(dim=1).numpy())
    assert np.allclose(out["cls"], tokens[:, 0].numpy())


def test_combined_pooling_concatenates_in_the_named_order():
    out = {"cls": np.array([[1.0, 2.0]]), "mean": np.array([[3.0]])}
    assert pool(out, "cls+mean").tolist() == [[1.0, 2.0, 3.0]]
    assert pool(out, "mean+cls").tolist() == [[3.0, 1.0, 2.0]]


def test_cnn_pooling_is_the_global_average():
    import timm
    import torch

    torch.manual_seed(0)
    model = timm.create_model("resnet18", pretrained=False, num_classes=0).eval()
    x = torch.randn(1, 3, 64, 64)
    with torch.inference_mode():
        fmap = model.forward_features(x)
    out = embed_one(model, x)
    assert np.allclose(out["avg"], fmap.mean(dim=(2, 3)).numpy(), atol=1e-6)
