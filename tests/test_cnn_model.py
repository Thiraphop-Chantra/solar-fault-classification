"""Building, freezing, parameter groups, CAM layers and saving of the CNN backbones (D30, D31)."""

import time

import pytest
import torch

from solar_fault_classification.cnn import model as M
from solar_fault_classification.features.catalog import weights_present

CNN_KEYS = ("convnext_tiny", "dinov3_convnext_tiny", "resnet50", "efficientnet_b0", "vgg16")


def _frozen_names(model):
    return {n for n, p in model.named_parameters() if not p.requires_grad}


@pytest.mark.parametrize(
    "key, frozen, trainable",
    [
        (
            "convnext_tiny",
            ["stem.0.weight", "stages.0.blocks.0.conv_dw.weight", "stages.1.downsample.1.weight"],
            ["stages.2.blocks.0.conv_dw.weight", "head.norm.weight", "head.fc.weight"],
        ),
        (
            "resnet50",
            ["conv1.weight", "bn1.weight", "layer1.0.conv1.weight", "layer2.3.bn3.bias"],
            ["layer3.0.conv1.weight", "fc.weight"],
        ),
        (
            "efficientnet_b0",
            ["conv_stem.weight", "bn1.weight", "blocks.2.1.conv_pw.weight"],
            ["blocks.3.0.conv_pw.weight", "conv_head.weight", "classifier.weight"],
        ),
        (
            "vgg16",
            ["features.0.weight", "features.7.bias"],
            ["features.10.weight", "pre_logits.fc1.weight", "head.fc.weight"],
        ),
    ],
)
def test_freeze_definitions(key, frozen, trainable):
    model, _ = M.build_cnn(key, pretrained=False)
    prefixes = M.freeze_early(model, key)
    names = _frozen_names(model)
    assert set(frozen) <= names
    assert not set(trainable) & names
    assert all(any(n == p or n.startswith(p + ".") for p in prefixes) for n in names)


def test_frozen_parts_stay_in_eval_mode_while_training():
    model, _ = M.build_cnn("resnet50", pretrained=False)
    frozen = M.freeze_early(model, "resnet50")
    M.set_train_mode(model, frozen)
    assert model.training and model.layer3.training and model.layer3[0].bn1.training
    assert not model.bn1.training and not model.layer2.training and not model.layer2[0].bn1.training


def test_param_groups_set_head_lr_and_skip_decay_on_norms_and_biases():
    model, _ = M.build_cnn("convnext_tiny", pretrained=False)
    groups = M.param_groups(model, "convnext_tiny", lr=1e-4, head_mult=10.0, wd=0.05)
    by = {id(p): g for g in groups for p in g["params"]}
    named = dict(model.named_parameters())
    assert by[id(named["head.fc.weight"])]["lr"] == pytest.approx(1e-3)
    assert by[id(named["stem.0.weight"])]["lr"] == pytest.approx(1e-4)
    assert by[id(named["stem.0.weight"])]["weight_decay"] == 0.05
    assert by[id(named["stages.0.blocks.0.norm.weight"])]["weight_decay"] == 0.0
    assert by[id(named["head.fc.bias"])]["weight_decay"] == 0.0
    assert sum(len(g["params"]) for g in groups) == len(named)


def test_layer_decay_lowers_the_lr_of_early_layers():
    model, _ = M.build_cnn("convnext_tiny", pretrained=False)
    groups = M.param_groups(
        model, "convnext_tiny", lr=1e-4, head_mult=10.0, wd=0.05, layer_decay=0.5
    )
    lr = {id(p): g["lr"] for g in groups for p in g["params"]}
    named = dict(model.named_parameters())
    # layers: stem 0, stages 1-4, head norm 5 (top of the backbone): lr = 1e-4 * 0.5 ** (5 - layer)
    assert lr[id(named["stem.0.weight"])] == pytest.approx(1e-4 / 32)
    assert lr[id(named["stages.0.blocks.0.conv_dw.weight"])] == pytest.approx(1e-4 / 16)
    assert lr[id(named["stages.3.blocks.0.conv_dw.weight"])] == pytest.approx(1e-4 / 2)
    assert lr[id(named["head.norm.weight"])] == pytest.approx(1e-4)
    assert lr[id(named["head.fc.weight"])] == pytest.approx(1e-3)


def test_frozen_parameters_are_left_out_of_the_groups():
    model, _ = M.build_cnn("resnet50", pretrained=False)
    M.freeze_early(model, "resnet50")
    groups = M.param_groups(model, "resnet50", lr=1e-4, head_mult=10.0, wd=0.05)
    assert all(p.requires_grad for g in groups for p in g["params"])
    assert sum(len(g["params"]) for g in groups) == sum(p.requires_grad for p in model.parameters())


@pytest.mark.parametrize("key", CNN_KEYS)
def test_cam_layer_gives_a_spatial_map(key):
    model, _ = M.build_cnn(key, pretrained=False)
    layer = M.cam_layer(model, key)
    out = {}
    hook = layer.register_forward_hook(lambda m, i, o: out.setdefault("x", o))
    with torch.no_grad():
        model.eval()(torch.zeros(1, 3, 224, 224))
    hook.remove()
    assert out["x"].ndim == 4 and min(out["x"].shape[2:]) >= 7


def test_save_load_round_trip_is_bit_identical(tmp_path):
    torch.manual_seed(0)
    model, _ = M.build_cnn("efficientnet_b0", pretrained=False)
    model.eval()
    sha = M.save_cnn(model, tmp_path / "m", {"backbone": "efficientnet_b0", "note": "x"})
    loaded, meta, cfg = M.load_cnn(tmp_path / "m")
    x = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        assert torch.equal(model(x), loaded(x))
    assert meta["note"] == "x" and len(sha) == 64 and cfg["mean"]
    assert not loaded.training


def test_saved_weights_carry_no_timestamp(tmp_path):
    torch.manual_seed(0)
    model, _ = M.build_cnn("efficientnet_b0", pretrained=False)
    a = M.save_cnn(model, tmp_path / "a", {"backbone": "efficientnet_b0"})
    time.sleep(1.1)
    b = M.save_cnn(model, tmp_path / "b", {"backbone": "efficientnet_b0"})
    assert a == b
    assert (tmp_path / "a" / "meta.json").read_bytes() == (
        tmp_path / "b" / "meta.json"
    ).read_bytes()


@pytest.mark.slow
@pytest.mark.skipif(not all(weights_present(k) for k in CNN_KEYS), reason="weights missing")
def test_every_pinned_cnn_loads_offline_from_the_project(tmp_path, monkeypatch):
    empty = tmp_path / "cache"
    empty.mkdir()
    for var in ("TORCH_HOME", "HF_HOME", "XDG_CACHE_HOME"):
        monkeypatch.setenv(var, str(empty))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    for key in CNN_KEYS:
        torch.manual_seed(0)
        a, cfg = M.build_cnn(key)
        torch.manual_seed(1)
        b, _ = M.build_cnn(key)
        assert a.get_classifier().out_features == 6
        first = next(iter(dict(a.named_parameters())))
        # backbone weights come from the pinned file; only the new head is random
        assert torch.equal(dict(a.named_parameters())[first], dict(b.named_parameters())[first])
        assert not torch.equal(a.get_classifier().weight, b.get_classifier().weight)
        assert cfg["input_size"] and len(cfg["mean"]) == 3
    assert list(empty.iterdir()) == []
