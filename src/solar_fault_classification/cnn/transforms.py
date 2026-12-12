"""Image transforms of the CNN (decision D30).

* Training views are random and used on training images only. Every operation draws from its
  own stream, seeded by (seed, epoch, image, operation), so a view never depends on the order of
  the batch, and switching one operation on never shifts the draws of the others (configs that
  differ in one factor share their remaining random numbers).
* Evaluation views are deterministic and shared by validation, test and ``predict``: S2's
  ``image_to_tensor`` (centre crop or squash) at the training size or 1.15 times it, optionally
  mirrored, degraded (D28's s160q70) or with an overlay box masked.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageEnhance, ImageOps

from ..features.backbone import _interp, image_to_tensor
from ..features.degrade import degrade

OPS = ("order", "crop", "flip", "rotate", "jitter", "erase", "degrade")
MODES = ("centre", "squash")


def _key_int(key: str) -> int:
    return int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:8], "little")


def op_rng(seed: int, epoch: int, key: str, op: str) -> np.random.Generator:
    """The random stream of one operation for one image in one epoch."""
    return np.random.default_rng(
        np.random.SeedSequence([seed, epoch, _key_int(key), OPS.index(op)])
    )


def pre_resize(img: Image.Image, short: int) -> Image.Image:
    """Shrink so the shorter side is ``short`` px; smaller pictures are kept as they are."""
    w, h = img.size
    s = short / min(w, h)
    if s >= 1:
        return img
    return img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.Resampling.BICUBIC)


def sample_crop(width: int, height: int, scale, ratio, rng: np.random.Generator):
    """(left, top, w, h) of a random-resized crop (Szegedy et al. 2015): area fraction from
    ``scale``, log-uniform aspect ratio; after 10 misses, the largest centred crop in range."""
    area = width * height
    log_lo, log_hi = math.log(ratio[0]), math.log(ratio[1])
    for _ in range(10):
        target = area * rng.uniform(scale[0], scale[1])
        r = math.exp(rng.uniform(log_lo, log_hi))
        w = int(round(math.sqrt(target * r)))
        h = int(round(math.sqrt(target / r)))
        if 0 < w <= width and 0 < h <= height:
            left = int(rng.integers(0, width - w + 1))
            top = int(rng.integers(0, height - h + 1))
            return left, top, w, h
    in_ratio = width / height
    if in_ratio < ratio[0]:
        w, h = width, int(round(width / ratio[0]))
    elif in_ratio > ratio[1]:
        w, h = int(round(height * ratio[1])), height
    else:
        w, h = width, height
    return (width - w) // 2, (height - h) // 2, w, h


def _normalise(img: Image.Image, data_cfg: dict):
    import torch

    mean = np.asarray(data_cfg["mean"], dtype=np.float32)
    std = np.asarray(data_cfg["std"], dtype=np.float32)
    arr = (np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0 - mean) / std
    return torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1)))


def train_view(
    img: Image.Image, aug: dict, size: int, data_cfg: dict, seed: int, epoch: int, key: str
):
    """One random training view (CHW float tensor) of a (pre-resized) training image.

    ``aug`` keys: ``scale``, ``ratio``, ``hflip`` (probability); optional ``rotate`` (max degrees),
    ``jitter`` ([brightness, contrast, saturation] strengths, no hue), ``erase`` (probability) and
    ``degrade`` ({p, short: [lo, hi], quality: [lo, hi]}). An optional key that is present draws
    from its stream even when its strength is zero.
    """
    img = img.convert("RGB")
    fill = tuple(int(round(255 * m)) for m in data_cfg["mean"])
    if "degrade" in aug:
        d = aug["degrade"]
        rng = op_rng(seed, epoch, key, "degrade")
        hit = rng.random() < d["p"]
        short = int(rng.integers(d["short"][0], d["short"][1] + 1))
        quality = int(rng.integers(d["quality"][0], d["quality"][1] + 1))
        if hit:
            img = degrade(img, short=short, quality=quality)
    if "rotate" in aug:
        angle = float(op_rng(seed, epoch, key, "rotate").uniform(-aug["rotate"], aug["rotate"]))
        if angle != 0.0:
            img = img.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=fill)
    rng = op_rng(seed, epoch, key, "crop")
    left, top, w, h = sample_crop(img.width, img.height, aug["scale"], aug["ratio"], rng)
    img = img.resize((size, size), _interp(data_cfg), box=(left, top, left + w, top + h))
    if op_rng(seed, epoch, key, "flip").random() < aug.get("hflip", 0.0):
        img = ImageOps.mirror(img)
    if "jitter" in aug:
        rng = op_rng(seed, epoch, key, "jitter")
        b, c, s = (1.0 + rng.uniform(-x, x) for x in aug["jitter"])
        img = ImageEnhance.Brightness(img).enhance(b)
        img = ImageEnhance.Contrast(img).enhance(c)
        img = ImageEnhance.Color(img).enhance(s)
    x = _normalise(img, data_cfg)
    if "erase" in aug:
        rng = op_rng(seed, epoch, key, "erase")
        hit = rng.random() < aug["erase"]
        frac = rng.uniform(0.02, 0.1)
        aspect = math.exp(rng.uniform(math.log(0.3), math.log(1 / 0.3)))
        eh = min(size, max(1, int(round(math.sqrt(frac * size * size / aspect)))))
        ew = min(size, max(1, int(round(math.sqrt(frac * size * size * aspect)))))
        top = int(rng.integers(0, size - eh + 1))
        left = int(rng.integers(0, size - ew + 1))
        if hit:
            x[:, top : top + eh, left : left + ew] = 0.0
    return x


@dataclass(frozen=True)
class View:
    """One deterministic evaluation view."""

    mode: str  # "centre" or "squash"
    scale: float = 1.0  # evaluation size / training size
    flip: bool = False
    degrade: bool = False  # D28's s160q70
    mask: bool = False  # the image's overlay box filled with its mean colour

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"unknown view mode {self.mode!r}")

    @property
    def name(self) -> str:
        n = self.mode + ("-flip" if self.flip else "")
        n += f"-x{self.scale:g}" if self.scale != 1.0 else ""
        n += "-deg" if self.degrade else ""
        return n + ("-mask" if self.mask else "")


def view_size(size: int, view: View) -> int:
    return int(round(size * view.scale))


def _box_list(box) -> list[tuple[float, float, float, float]]:
    if len(box) == 4 and all(isinstance(v, (int, float)) for v in box):
        return [tuple(float(v) for v in box)]  # type: ignore[list-item]
    return [tuple(float(v) for v in b) for b in box]  # type: ignore[misc]


def mask_box(img: Image.Image, box) -> Image.Image:
    """Fill one box (x0, y0, x1, y1, as fractions of width and height) or a list of boxes with
    the mean colour of the original picture."""
    arr = np.array(img.convert("RGB"))
    h, w = arr.shape[:2]
    fill = np.round(arr.reshape(-1, 3).mean(axis=0)).astype(np.uint8)
    for x0, y0, x1, y1 in _box_list(box):
        arr[round(y0 * h) : round(y1 * h), round(x0 * w) : round(x1 * w)] = fill
    return Image.fromarray(arr)


def eval_tensor(img: Image.Image, size: int, data_cfg: dict, view: View, box=None):
    """The CHW tensor of one evaluation view (masking, then degrading, then mirroring)."""
    img = img.convert("RGB")
    if view.mask:
        if box is None:
            raise ValueError("a masked view needs the image's overlay box")
        img = mask_box(img, box)
    if view.degrade:
        img = degrade(img, short=160, quality=70)
    if view.flip:
        img = ImageOps.mirror(img)
    s = view_size(size, view)
    cfg = dict(data_cfg, input_size=(3, s, s))
    return image_to_tensor(img, cfg, view.mode)
