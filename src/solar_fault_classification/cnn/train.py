"""Deterministic, resumable CNN fine-tuning (decisions D30, D31).

* A fit depends only on (config, images, labels, keys, seed): batch order and every augmentation
  draw come from seeded streams, torch runs with a fixed thread count and deterministic kernels.
* With ``ckpt`` set, the model, optimiser, completed epoch and torch RNG state are saved
  atomically after every epoch, and an existing checkpoint is continued; a resumed fit is
  bit-identical to an unbroken one. With ``pause_flag`` set, the fit stops after the epoch in
  which the flag file appears and returns :class:`Paused`.
* There is no early stopping (as for S2's MLP, D23): the model after the last epoch is the model.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .transforms import View, eval_tensor, train_view, view_size

LIGHT_AUG = {"scale": [0.4, 1.0], "ratio": [0.75, 1.3333333], "hflip": 0.5}


@dataclass
class CNNConfig:
    backbone: str
    n_classes: int = 6
    img_size: int = 224
    epochs: int = 15
    batch: int = 16
    lr: float = 1e-4  # peak learning rate of the backbone
    head_lr_mult: float = 10.0
    weight_decay: float = 0.05
    warmup_epochs: int = 1
    final_lr_frac: float = 0.01
    label_smoothing: float = 0.1
    drop_path: float | None = None
    drop_rate: float | None = None
    freeze: bool = False
    layer_decay: float | None = None
    class_weight: str | None = None  # None or "balanced"
    aug: dict = field(default_factory=lambda: dict(LIGHT_AUG))
    threads: int = 2

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> CNNConfig:
        return cls(**d)

    def hash(self) -> str:
        text = json.dumps(self.to_dict(), sort_keys=True)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


@dataclass
class FitResult:
    model: Any
    data_cfg: dict
    epoch_loss: list[float]
    seconds: float
    img_per_s: float
    frozen: list[str]


@dataclass
class Paused:
    next_epoch: int
    ckpt: Path


def lr_factor(step: int, total: int, warmup: int, final: float) -> float:
    """Linear warm-up over ``warmup`` steps, then cosine from 1 to ``final`` at the last step."""
    if step < warmup:
        return (step + 1) / warmup
    span = max(1, total - 1 - warmup)
    t = min(1.0, (step - warmup) / span)
    return final + (1.0 - final) * 0.5 * (1.0 + math.cos(math.pi * t))


def class_weights(y: np.ndarray, n_classes: int) -> np.ndarray:
    """Balanced weights n / (k · count), from the given (training) rows only."""
    y = np.asarray(y)
    counts = np.bincount(y, minlength=n_classes).astype(np.float64)
    if (counts == 0).any():
        raise ValueError(f"class(es) {np.flatnonzero(counts == 0).tolist()} have no training rows")
    return len(y) / (n_classes * counts)


def _order(seed: int, epoch: int, n: int) -> np.ndarray:
    return np.random.default_rng(np.random.SeedSequence([seed, epoch, 7919])).permutation(n)


def _save_ckpt(path: Path, state: dict) -> None:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def fit_cnn(
    cfg: CNNConfig,
    images: list,
    labels: np.ndarray,
    keys: list[str],
    seed: int,
    *,
    pretrained: bool = True,
    ckpt: Path | None = None,
    pause_flag: Path | None = None,
    log=None,
) -> FitResult | Paused:
    """Fine-tune on (pre-resized) training ``images``; ``keys`` (relpaths) seed their views."""
    import torch

    from ..runtime import seed_everything
    from .model import build_cnn, freeze_early, param_groups, set_train_mode

    if not (len(images) == len(labels) == len(keys)):
        raise ValueError("images, labels and keys differ in length")
    old_threads = torch.get_num_threads()
    try:
        seed_everything(seed, threads=cfg.threads)
        model, data_cfg = build_cnn(
            cfg.backbone, cfg.n_classes, pretrained, cfg.drop_path, cfg.drop_rate
        )
        frozen = freeze_early(model, cfg.backbone) if cfg.freeze else []
        groups = param_groups(
            model, cfg.backbone, cfg.lr, cfg.head_lr_mult, cfg.weight_decay, cfg.layer_decay
        )
        opt = torch.optim.AdamW(groups, betas=(0.9, 0.999), eps=1e-8)
        labels = np.asarray(labels)
        weight = None
        if cfg.class_weight == "balanced":
            weight = torch.tensor(class_weights(labels, cfg.n_classes), dtype=torch.float32)
        elif cfg.class_weight is not None:
            raise ValueError(f"unknown class_weight {cfg.class_weight!r}")
        loss_fn = torch.nn.CrossEntropyLoss(weight=weight, label_smoothing=cfg.label_smoothing)
        n = len(images)
        per_epoch = n // cfg.batch
        if per_epoch == 0:
            raise ValueError("fewer images than one batch")
        total, warmup = per_epoch * cfg.epochs, per_epoch * cfg.warmup_epochs
        start, epoch_loss, seconds = 0, [], 0.0
        if ckpt is not None and Path(ckpt).exists():
            state = torch.load(ckpt, weights_only=True)
            if state["config_hash"] != cfg.hash() or state["seed"] != seed:
                raise ValueError(f"{ckpt} belongs to another config or seed")
            model.load_state_dict(state["model"])
            opt.load_state_dict(state["opt"])
            torch.set_rng_state(state["rng"])
            start, epoch_loss, seconds = (
                state["epoch"] + 1,
                list(state["epoch_loss"]),
                state["seconds"],
            )
        y_all = torch.as_tensor(labels, dtype=torch.long)
        for epoch in range(start, cfg.epochs):
            t0 = time.perf_counter()
            set_train_mode(model, frozen)
            order = _order(seed, epoch, n)
            losses = []
            for b in range(per_epoch):
                idx = order[b * cfg.batch : (b + 1) * cfg.batch]
                x = torch.stack(
                    [
                        train_view(images[i], cfg.aug, cfg.img_size, data_cfg, seed, epoch, keys[i])
                        for i in idx
                    ]
                )
                factor = lr_factor(epoch * per_epoch + b, total, warmup, cfg.final_lr_frac)
                for g in opt.param_groups:
                    g["lr"] = g["base_lr"] * factor
                opt.zero_grad(set_to_none=True)
                loss = loss_fn(model(x), y_all[torch.as_tensor(idx)])
                loss.backward()
                opt.step()
                losses.append(float(loss.item()))
            epoch_loss.append(float(np.mean(losses)))
            seconds += time.perf_counter() - t0
            if log:
                log(f"epoch {epoch + 1}/{cfg.epochs} loss {epoch_loss[-1]:.4f}")
            if ckpt is not None:
                _save_ckpt(
                    Path(ckpt),
                    {
                        "config_hash": cfg.hash(),
                        "seed": seed,
                        "epoch": epoch,
                        "model": model.state_dict(),
                        "opt": opt.state_dict(),
                        "rng": torch.get_rng_state(),
                        "epoch_loss": epoch_loss,
                        "seconds": seconds,
                    },
                )
            if pause_flag is not None and Path(pause_flag).exists() and epoch + 1 < cfg.epochs:
                return Paused(next_epoch=epoch + 1, ckpt=Path(ckpt) if ckpt else Path())
        model.eval()
        done = per_epoch * cfg.batch * cfg.epochs
        return FitResult(
            model, data_cfg, epoch_loss, seconds, done / seconds if seconds else 0.0, frozen
        )
    finally:
        torch.set_num_threads(old_threads)


def score_views(model, img, size: int, data_cfg: dict, views: list[View], box=None) -> np.ndarray:
    """Softmax probabilities (views × classes, float64) of one image, in the order of ``views``.
    Views of the same size run as one batch of this image only, so an image's scores never
    depend on other images."""
    import torch

    model.eval()
    out: list[np.ndarray | None] = [None] * len(views)
    by_size: dict[int, list[int]] = {}
    for i, v in enumerate(views):
        by_size.setdefault(view_size(size, v), []).append(i)
    with torch.inference_mode():
        for s in sorted(by_size):
            idx = by_size[s]
            x = torch.stack([eval_tensor(img, size, data_cfg, views[i], box) for i in idx])
            p = torch.softmax(model(x), dim=1).double().numpy()
            for row, i in enumerate(idx):
                out[i] = p[row]
    return np.stack(out)  # type: ignore[arg-type]
