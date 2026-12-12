"""Pretrained backbones, loaded offline from the pinned files, and image-to-feature extraction.

Two preprocessing modes:
* ``squash``: resize the whole picture to the input size, ignoring the aspect ratio, so nothing
  at the edges is lost (wide images keep their sides);
* ``centre``: timm's usual evaluation view — shorter side to the input size, then a centre crop.
S0's helper used only the centre view, which cuts 25–72 % of the width off the widest images.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from PIL import Image


def _interp(cfg: dict) -> Image.Resampling:
    name = str(cfg.get("interpolation", "bicubic"))
    return Image.Resampling.BICUBIC if name == "bicubic" else Image.Resampling.BILINEAR


def image_to_tensor(img: Image.Image, cfg: dict, mode: str = "squash"):
    """Normalised CHW float tensor for one RGB image, using the model's data config."""
    import torch

    _, h, w = cfg["input_size"]
    img = img.convert("RGB")
    if mode == "squash":
        im = img.resize((w, h), _interp(cfg))
    elif mode == "centre":
        iw, ih = img.size
        s = max(w / iw, h / ih)
        im = img.resize((max(w, round(iw * s)), max(h, round(ih * s))), _interp(cfg))
        left, top = (im.width - w) // 2, (im.height - h) // 2
        im = im.crop((left, top, left + w, top + h))
    else:
        raise ValueError(f"unknown mode {mode!r}")
    mean = np.asarray(cfg["mean"], dtype=np.float32)
    std = np.asarray(cfg["std"], dtype=np.float32)
    arr = (np.asarray(im, dtype=np.float32) / 255.0 - mean) / std
    return torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1)))


def load_backbone(key: str, img_size: int | None = None):
    """(model in eval mode with no classifier head, data config) for a pinned backbone key."""
    import timm
    from timm.data.config import resolve_model_data_config

    from ..assets import backbones
    from ..runtime import set_offline

    set_offline()
    b = backbones()[key]
    kwargs: dict = {
        "pretrained": True,
        "num_classes": 0,
        "pretrained_cfg_overlay": {"file": str(b.local_file)},
    }
    if img_size:
        kwargs["img_size"] = img_size
    model = timm.create_model(b.timm, **kwargs).eval()
    cfg = dict(resolve_model_data_config(model))
    if img_size:  # timm keeps the pretrained size (518 for DINOv2) unless told otherwise
        cfg["input_size"] = (3, img_size, img_size)
    return model, cfg


def embed_tensors(model, tensors: Sequence, batch: int = 32, threads: int = 4) -> np.ndarray:
    """L2-normalised features (float32) of preprocessed tensors."""
    import torch

    torch.set_num_threads(threads)
    out = []
    with torch.inference_mode():
        for i in range(0, len(tensors), batch):
            out.append(model(torch.stack(list(tensors[i : i + batch]))).float().numpy())
    if not out:
        return np.zeros((0, 0), dtype=np.float32)
    f = np.concatenate(out).astype(np.float32)
    return f / np.linalg.norm(f, axis=1, keepdims=True)


def embed_one(model, x) -> dict[str, np.ndarray]:
    """Every pooling of one forward pass, by name (decision D21).

    ViTs return normed tokens: ``mean`` averages the patch tokens (after the class and register
    tokens), ``cls`` is the class token, and SigLIP's attention-pool head gives ``map``. CNNs give
    ``avg``, the model's own global-average head (VGG: its fc6/fc7 pre-logits). With one image
    per call, an image's features never depend on which other images are processed.
    """
    import torch

    with torch.inference_mode():
        feats = model.forward_features(x)
        out = {}
        if feats.ndim == 3:
            n_prefix = int(getattr(model, "num_prefix_tokens", 0))
            out["mean"] = feats[:, n_prefix:].mean(dim=1)
            if n_prefix:
                out["cls"] = feats[:, 0]
            if getattr(model, "global_pool", None) == "map":
                out["map"] = model.forward_head(feats, pre_logits=True)
        else:
            out["avg"] = model.forward_head(feats, pre_logits=True)
    return {k: v.float().numpy() for k, v in out.items()}


def pool(out: dict[str, np.ndarray], pooling: str) -> np.ndarray:
    """The named pooling, or several joined by "+" (concatenated in that order)."""
    return np.concatenate([out[p] for p in pooling.split("+")], axis=1)
