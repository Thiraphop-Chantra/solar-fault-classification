"""CNN backbones for fine-tuning (decisions D30, D31): built offline from the pinned weight files,
early stages frozen by a fixed definition per family, parameter groups (head learning-rate
multiplier, no weight decay on norms and biases, optional layer-wise decay), the Grad-CAM layer,
and safetensors files with no timestamps so a retrained model has the same hash."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

FAMILY = {
    "convnext_tiny": "convnext",
    "dinov3_convnext_tiny": "convnext",
    "resnet50": "resnet",
    "efficientnet_b0": "efficientnet",
    "vgg16": "vgg",
}
# Stem and the first two stages (D30): the generic low-level layers.
FROZEN = {
    "convnext": ("stem", "stages.0", "stages.1"),
    "resnet": ("conv1", "bn1", "layer1", "layer2"),
    "efficientnet": ("conv_stem", "bn1", "blocks.0", "blocks.1", "blocks.2"),
    "vgg": tuple(f"features.{i}" for i in range(10)),  # conv blocks 1-2
}
WEIGHTS = "model.safetensors"
META = "meta.json"


def family(backbone: str) -> str:
    try:
        return FAMILY[backbone]
    except KeyError:
        raise ValueError(f"{backbone!r} is not a CNN backbone of this project") from None


def build_cnn(
    backbone: str,
    n_classes: int = 6,
    pretrained: bool = True,
    drop_path: float | None = None,
    drop_rate: float | None = None,
):
    """(model with a new ``n_classes`` head, data config). Pretrained weights come only from the
    pinned file in ``models/pretrained`` (never a library cache or the network)."""
    import timm
    from timm.data.config import resolve_model_data_config

    from ..assets import backbones
    from ..runtime import set_offline

    set_offline()
    fam = family(backbone)
    b = backbones()[backbone]
    kwargs: dict = {"pretrained": pretrained, "num_classes": n_classes}
    if pretrained:
        if not b.local_file.exists():
            raise FileNotFoundError(
                f"{b.local_file} is missing; run `uv run solar-fault fetch-assets`"
            )
        kwargs["pretrained_cfg_overlay"] = {"file": str(b.local_file)}
    if drop_path and fam != "vgg":
        kwargs["drop_path_rate"] = drop_path
    if drop_rate is not None:
        kwargs["drop_rate"] = drop_rate
    model = timm.create_model(b.timm, **kwargs)
    return model, dict(resolve_model_data_config(model))


def _under(name: str, prefixes) -> bool:
    return any(name == p or name.startswith(p + ".") for p in prefixes)


def freeze_early(model, backbone: str) -> list[str]:
    """Freeze the family's early layers; returns the frozen module names."""
    prefixes = list(FROZEN[family(backbone)])
    for name, p in model.named_parameters():
        if _under(name, prefixes):
            p.requires_grad = False
    return prefixes


def set_train_mode(model, frozen=()) -> None:
    """Training mode, except frozen modules, which stay in eval (fixed BatchNorm statistics, no
    dropout or drop-path), so they behave as the pretrained feature extractor they are."""
    model.train()
    for prefix in frozen:
        model.get_submodule(prefix).eval()


def _layer_id(name: str, fam: str) -> int:
    """Depth of a backbone parameter (0 = stem); the top of the backbone has the largest id."""
    parts = name.split(".")
    if fam == "convnext":
        if parts[0] == "stem":
            return 0
        if parts[0] == "stages":
            return int(parts[1]) + 1
        return 5  # norm_pre, head.norm
    if fam == "resnet":
        if parts[0].startswith("layer"):
            return int(parts[0][5:])
        return 0  # conv1, bn1
    if fam == "efficientnet":
        if parts[0] in ("conv_stem", "bn1"):
            return 0
        if parts[0] == "blocks":
            return int(parts[1]) + 1
        return 8  # conv_head, bn2
    if fam == "vgg":
        if parts[0] == "features":
            i = int(parts[1])
            return sum(i > edge for edge in (4, 9, 16, 23))  # the 5 conv blocks end at pools
        return 5  # pre_logits (fc6/fc7)
    raise ValueError(fam)


TOP_LAYER = {"convnext": 5, "resnet": 4, "efficientnet": 8, "vgg": 5}


def param_groups(
    model,
    backbone: str,
    lr: float,
    head_mult: float,
    wd: float,
    layer_decay: float | None = None,
) -> list[dict]:
    """AdamW groups of the trainable parameters. The classifier gets ``lr * head_mult``; backbone
    layers get ``lr`` (times ``layer_decay ** (top - depth)`` when set). Norm weights and biases
    (1-d tensors) get no weight decay. Each group keeps its ``base_lr`` for the schedule."""
    fam = family(backbone)
    head = {id(p) for p in model.get_classifier().parameters()}
    groups: dict[tuple, dict] = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if id(p) in head:
            key, rate = ("head",), lr * head_mult
        else:
            depth = _layer_id(name, fam)
            rate = lr * (layer_decay ** (TOP_LAYER[fam] - depth) if layer_decay else 1.0)
            key = ("layer", depth)
        decay = 0.0 if p.ndim <= 1 else wd
        g = groups.setdefault(
            (*key, decay), {"params": [], "lr": rate, "base_lr": rate, "weight_decay": decay}
        )
        g["params"].append(p)
    return [groups[k] for k in sorted(groups, key=str)]


def cam_layer(model, backbone: str):
    """The last convolutional stage (Grad-CAM target)."""
    fam = family(backbone)
    if fam == "convnext":
        return model.stages[-1]
    if fam == "resnet":
        return model.layer4[-1]
    if fam == "efficientnet":
        return model.bn2
    return model.features[29]  # VGG: ReLU after the last convolution (14 x 14 at 224 px)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_cnn(model, out_dir: Path, meta: dict) -> str:
    """Weights (safetensors, no timestamp) plus ``meta.json``; returns the weights' SHA-256.
    ``meta`` must name the ``backbone``."""
    from safetensors.torch import save_file

    if "backbone" not in meta:
        raise ValueError("meta must name the backbone")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().contiguous().clone() for k, v in model.state_dict().items()}
    tmp = out_dir / (WEIGHTS + ".tmp")
    save_file(state, str(tmp), metadata={"format": "pt"})
    tmp.replace(out_dir / WEIGHTS)
    n_classes = int(model.get_classifier().out_features)
    full = {"n_classes": n_classes, **meta}
    (out_dir / META).write_text(json.dumps(full, indent=2, sort_keys=True) + "\n", "utf-8")
    return sha256_file(out_dir / WEIGHTS)


def load_cnn(model_dir: Path):
    """(model in eval mode, meta, data config) from a folder written by :func:`save_cnn`. The
    architecture is built without pretrained weights; every tensor comes from the file."""
    from safetensors.torch import load_file

    model_dir = Path(model_dir)
    meta = json.loads((model_dir / META).read_text("utf-8"))
    model, cfg = build_cnn(meta["backbone"], n_classes=int(meta["n_classes"]), pretrained=False)
    model.load_state_dict(load_file(str(model_dir / WEIGHTS)), strict=True)
    return model.eval(), meta, cfg
