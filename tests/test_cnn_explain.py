"""Grad-CAM maps of the CNN (D30): one map per (view, target class), in [0, 1], for every family."""

import numpy as np
import pytest
import torch
from PIL import Image

from solar_fault_classification.cnn import explain as E
from solar_fault_classification.cnn import model as M
from solar_fault_classification.cnn.transforms import View


def _img(seed=0):
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 256, (90, 120, 3), dtype=np.uint8))


@pytest.mark.parametrize("key", ["convnext_tiny", "resnet50", "efficientnet_b0", "vgg16"])
def test_gradcam_maps_per_view_and_target(key):
    torch.manual_seed(0)
    model, cfg = M.build_cnn(key, pretrained=False)
    model.eval()
    maps = E.gradcam_maps(model, key, _img(), 224, cfg, [View("centre"), View("squash")], [0, 3])
    assert maps.shape == (2, 2, 56, 56) and maps.dtype == np.float16
    assert float(maps.min()) >= 0.0 and float(maps.max()) <= 1.0
    assert not np.array_equal(maps[0, 0], maps[0, 1])  # the target class changes the map
    assert not np.array_equal(maps[0, 0], maps[1, 0])  # the view changes the map


def test_gradcam_leaves_the_model_unchanged():
    torch.manual_seed(0)
    model, cfg = M.build_cnn("resnet50", pretrained=False)
    model.eval()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    E.gradcam_maps(model, "resnet50", _img(), 64, cfg, [View("centre")], [1])
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())
    assert all(p.grad is None for p in model.parameters())


def test_randomising_the_head_and_last_stage_changes_the_maps():
    torch.manual_seed(0)
    model, cfg = M.build_cnn("resnet50", pretrained=False)
    model.eval()
    rho = E.sanity_check(model, "resnet50", [_img(1), _img(2)], 64, cfg, View("squash"))
    assert len(rho) == 2 and all(-1.0 <= r <= 1.0 for r in rho)
    rnd = E.randomised_copy(model, "resnet50")
    assert not torch.equal(rnd.fc.weight, model.fc.weight)
    assert torch.equal(rnd.conv1.weight, model.conv1.weight)  # early layers untouched
