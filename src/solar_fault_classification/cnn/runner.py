"""The CNN fold runner (decision D31).

One *fold-run* trains a config on the training part of one (repeat, fold) of S1's CV and scores
the validation part. Each one writes a record of two files: ``r<repeat>f<fold>.npz`` (scores of
every evaluation view, Grad-CAM maps and masked scores of gallery images) and its ``.json`` side
file (losses, timings, training accuracy, code stamp). The ``.json`` is written last, so its
presence means the record is complete.

* **Resume:** finished fold-runs are skipped; a running fit checkpoints every epoch, and a
  stopped one continues from its checkpoint bit-identically (``train.fit_cnn``).
* **Pause:** ``pause(store)`` creates a flag file. Running fits stop after their current epoch,
  and no new fold-run starts until ``resume(store)`` removes it.
* **Fold seeds** come from (base seed, repeat, fold) only, so every config sees the same random
  numbers on the same fold, and the worker count never changes a record.
* **Code stamp:** a hash of the code and lock file that determine a record's numbers. Records with
  another stamp are refused, so a code change mid-search can never mix two versions.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from ..evaluation import cv
from ..paths import INTERIM, PROJECT_ROOT
from .train import CNNConfig
from .transforms import View

S3_INTERIM = INTERIM / "s3"
STORE = S3_INTERIM / "runs"
PAUSE_NAME = "PAUSE"
STAMP_FILES = (
    "src/solar_fault_classification/cnn/transforms.py",
    "src/solar_fault_classification/cnn/model.py",
    "src/solar_fault_classification/cnn/train.py",
    "src/solar_fault_classification/features/backbone.py",
    "src/solar_fault_classification/features/degrade.py",
    "src/solar_fault_classification/data/image_io.py",
    "uv.lock",
)
CAM_VIEWS = (View("centre"), View("squash"))
MASK_VIEWS = (
    View("centre", mask=True),
    View("centre", flip=True, mask=True),
    View("squash", mask=True),
    View("squash", flip=True, mask=True),
)
PRED_VIEWS = ("centre", "centre-flip")  # the comparison variant V3 picks the CAM's predicted class


def code_stamp() -> str:
    h = hashlib.sha256()
    for rel in STAMP_FILES:
        h.update(rel.encode("utf-8"))
        h.update((PROJECT_ROOT / rel).read_bytes())
    return h.hexdigest()[:16]


def fold_seed(base: int, repeat: int, fold: int) -> int:
    digest = hashlib.sha256(f"{base}:{repeat}:{fold}".encode()).digest()
    return int.from_bytes(digest[:4], "little")


def relpaths_hash(relpaths) -> str:
    return hashlib.sha256("\n".join(relpaths).encode("utf-8")).hexdigest()


@dataclass
class FoldTask:
    config: dict
    base_seed: int
    repeat: int
    fold: int
    views: list
    gallery: dict = field(default_factory=dict)  # relpath -> overlay box (x0, y0, x1, y1) or None
    pretrained: bool = True
    pre_resize: float = 2.0  # training images are shrunk to this × the training size
    workers: int = 1  # processes sharing the CPU (budget accounting only; never changes a result)

    @property
    def config_hash(self) -> str:
        return CNNConfig.from_dict(self.config).hash()

    @property
    def task_id(self) -> str:
        return f"{self.config_hash}/s{self.base_seed}/r{self.repeat}f{self.fold}"


def record_path(store: Path, cfg_hash: str, base_seed: int, repeat: int, fold: int) -> Path:
    return Path(store) / cfg_hash / f"s{base_seed}" / f"r{repeat}f{fold}.npz"


def ckpt_path(store: Path, task: FoldTask) -> Path:
    return Path(store) / "ckpt" / (task.task_id.replace("/", "_") + ".pt")


def pause(store: Path) -> Path:
    store = Path(store)
    store.mkdir(parents=True, exist_ok=True)
    flag = store / PAUSE_NAME
    flag.touch()
    return flag


def resume(store: Path) -> None:
    (Path(store) / PAUSE_NAME).unlink(missing_ok=True)


def is_paused(store: Path) -> bool:
    return (Path(store) / PAUSE_NAME).exists()


def is_done(store: Path, task: FoldTask) -> bool:
    return (
        record_path(store, task.config_hash, task.base_seed, task.repeat, task.fold)
        .with_suffix(".json")
        .exists()
    )


@dataclass
class Record:
    relpaths: list[str]
    probs: np.ndarray  # (images, views, classes)
    views: list[str]
    cam: np.ndarray  # (gallery images, CAM views, targets [pred, true], side, side)
    cam_relpaths: list[str]
    cam_targets: np.ndarray
    mask_probs: np.ndarray  # (masked images, mask views, classes)
    mask_relpaths: list[str]
    mask_views: list[str]
    meta: dict


def read_record(store: Path, cfg_hash: str, base_seed: int, repeat: int, fold: int) -> Record:
    path = record_path(store, cfg_hash, base_seed, repeat, fold)
    side = path.with_suffix(".json")
    if not side.exists():
        raise FileNotFoundError(f"no record {path}")
    meta = json.loads(side.read_text("utf-8"))
    with np.load(path, allow_pickle=False) as z:
        return Record(
            relpaths=z["relpaths"].tolist(),
            probs=z["probs"],
            views=z["views"].tolist(),
            cam=z["cam"],
            cam_relpaths=z["cam_relpaths"].tolist(),
            cam_targets=z["cam_targets"],
            mask_probs=z["mask_probs"],
            mask_relpaths=z["mask_relpaths"].tolist(),
            mask_views=z["mask_views"].tolist(),
            meta=meta,
        )


def train_images(items: pd.DataFrame, short: int, cache_dir: Path | None) -> list:
    """Training images loaded with S1's loader and shrunk to ``short`` px (short side). With a
    cache folder, each one is kept as a lossless PNG keyed by file hash and code stamp."""
    from PIL import Image

    from ..data.image_io import load_rgb
    from .transforms import pre_resize

    folder = Path(cache_dir) / code_stamp() / str(short) if cache_dir is not None else None
    out = []
    for path, sha in zip(items["path"], items["sha256"], strict=True):
        cached = folder / f"{sha}.png" if folder is not None else None
        if cached is not None and cached.exists():
            with Image.open(cached) as im:
                out.append(im.convert("RGB"))
            continue
        img = pre_resize(load_rgb(path), short)
        if cached is not None:
            cached.parent.mkdir(parents=True, exist_ok=True)
            tmp = cached.with_name(f"{cached.stem}.{os.getpid()}.tmp.png")
            img.save(tmp, format="PNG")
            os.replace(tmp, cached)
        out.append(img)
    return out


def _versions() -> dict[str, str]:
    import importlib.metadata as md

    return {p: md.version(p) for p in ("torch", "timm", "numpy", "pillow", "grad-cam")}


def _peak_rss_mb() -> float:
    """Peak resident memory of this process in MB; NaN where the Unix-only ``resource`` module
    does not exist (Windows, S6)."""
    import sys

    try:
        import resource
    except ImportError:
        return float("nan")
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 1e6 if sys.platform == "darwin" else peak / 1e3  # bytes on macOS, KiB on Linux


def _train_accuracy(model, images, labels, size, data_cfg, batch: int = 32) -> float:
    import torch

    from .transforms import eval_tensor

    view = View("centre")
    model.eval()
    correct = 0
    with torch.inference_mode():
        for i in range(0, len(images), batch):
            x = torch.stack([eval_tensor(im, size, data_cfg, view) for im in images[i : i + batch]])
            correct += int((model(x).argmax(dim=1).numpy() == labels[i : i + batch]).sum())
    return correct / len(images)


def _write_record(path: Path, arrays: dict, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    with open(tmp, "wb") as f:
        np.savez(f, **arrays)
    os.replace(tmp, path)
    side = path.with_suffix(".json")
    tmp_side = side.with_name(side.name + ".tmp")
    tmp_side.write_text(json.dumps(meta, indent=1, sort_keys=True) + "\n", "utf-8")
    os.replace(tmp_side, side)


def _run_one(task: FoldTask, dev, store: Path, cache_dir: Path | None) -> str:
    import torch

    from ..data.image_io import load_rgb
    from .explain import gradcam_maps
    from .train import Paused, fit_cnn, score_views

    if is_done(store, task):
        return "skipped"
    if is_paused(store):
        return "paused"
    cfg = CNNConfig.from_dict(task.config)
    fold_of = np.asarray(dev.folds[task.repeat])
    tr = np.flatnonzero(fold_of != task.fold)
    va = np.flatnonzero(fold_of == task.fold)
    seed = fold_seed(task.base_seed, task.repeat, task.fold)
    images = train_images(dev.items.iloc[tr], int(round(task.pre_resize * cfg.img_size)), cache_dir)
    train_rel = [dev.relpaths[i] for i in tr]
    ckpt = ckpt_path(store, task)
    fit = fit_cnn(
        cfg,
        images,
        np.asarray(dev.labels)[tr],
        train_rel,
        seed,
        pretrained=task.pretrained,
        ckpt=ckpt,
        pause_flag=Path(store) / PAUSE_NAME,
    )
    if isinstance(fit, Paused):
        return "paused"
    t0 = time.perf_counter()
    torch.set_num_threads(cfg.threads)
    model, data_cfg = fit.model, fit.data_cfg
    views = list(task.views)
    names = [v.name for v in views]
    pred_idx = [names.index(n) for n in PRED_VIEWS if n in names] or list(range(len(views)))
    probs = np.zeros((len(va), len(views), cfg.n_classes))
    cams, cam_rel, cam_targets, masked, mask_rel = [], [], [], [], []
    for k, i in enumerate(va):
        img = load_rgb(dev.items["path"].iloc[i])
        probs[k] = score_views(model, img, cfg.img_size, data_cfg, views)
        rel = dev.relpaths[i]
        if rel in task.gallery:
            targets = [int(probs[k][pred_idx].mean(axis=0).argmax()), int(dev.labels[i])]
            cams.append(
                gradcam_maps(model, cfg.backbone, img, cfg.img_size, data_cfg, CAM_VIEWS, targets)
            )
            cam_rel.append(rel)
            cam_targets.append(targets)
            box = task.gallery[rel]
            if box is not None:
                masked.append(
                    score_views(model, img, cfg.img_size, data_cfg, list(MASK_VIEWS), box=box)
                )
                mask_rel.append(rel)
    train_acc = _train_accuracy(model, images, np.asarray(dev.labels)[tr], cfg.img_size, data_cfg)
    side = cams[0].shape[-1] if cams else 56
    arrays = {
        "relpaths": np.array([dev.relpaths[i] for i in va]),
        "probs": probs,
        "views": np.array(names),
        "cam": np.stack(cams) if cams else np.zeros((0, 2, 2, side, side), np.float16),
        "cam_relpaths": np.array(cam_rel, dtype=str),
        "cam_targets": np.array(cam_targets, dtype=np.int64).reshape(-1, 2),
        "mask_probs": np.stack(masked) if masked else np.zeros((0, len(MASK_VIEWS), cfg.n_classes)),
        "mask_relpaths": np.array(mask_rel, dtype=str),
        "mask_views": np.array([v.name for v in MASK_VIEWS]),
    }
    meta = {
        "config": cfg.to_dict(),
        "config_hash": cfg.hash(),
        "base_seed": task.base_seed,
        "seed": seed,
        "repeat": task.repeat,
        "fold": task.fold,
        "n_train": len(tr),
        "n_val": len(va),
        "train_relpaths_sha256": relpaths_hash(train_rel),
        "epoch_loss": fit.epoch_loss,
        "fit_seconds": fit.seconds,
        "eval_seconds": time.perf_counter() - t0,
        "img_per_s": fit.img_per_s,
        "train_accuracy": train_acc,
        "peak_rss_mb": _peak_rss_mb(),
        "code_stamp": code_stamp(),
        "threads": cfg.threads,
        "workers": task.workers,
        "pretrained": task.pretrained,
        "versions": _versions(),
    }
    _write_record(
        record_path(store, cfg.hash(), task.base_seed, task.repeat, task.fold), arrays, meta
    )
    ckpt.unlink(missing_ok=True)
    print(f"done {task.task_id}: train acc {train_acc:.3f}, {fit.img_per_s:.2f} img/s", flush=True)
    return "done"


def _run_star(args) -> tuple[str, str]:
    task = args[0]
    return task.task_id, _run_one(*args)


def run_tasks(
    tasks: list[FoldTask], dev, store: Path, n_jobs: int, cache_dir: Path | None = None
) -> dict[str, str]:
    """Run the fold-runs that have no record yet; returns {task id: done/skipped/paused}.
    With ``n_jobs`` > 1, each fold-run runs in a fresh spawned process (one per task)."""
    store = Path(store)
    store.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(cache_dir) if cache_dir is not None else store.parent / "imgcache"
    status: dict[str, str] = {}
    todo = []
    for t in tasks:
        if is_done(store, t):
            status[t.task_id] = "skipped"
        else:
            todo.append(t)
    if n_jobs <= 1 or len(todo) <= 1:
        for t in todo:
            status[t.task_id] = _run_one(t, dev, store, cache_dir)
        return status
    import multiprocessing as mp

    ctx = mp.get_context("spawn")
    with ctx.Pool(n_jobs, maxtasksperchild=1) as pool:
        for task_id, result in pool.imap(_run_star, [(t, dev, store, cache_dir) for t in todo], 1):
            status[task_id] = result
    return status


def load_oof(
    store: Path,
    cfg_hash: str,
    base_seed: int,
    repeats,
    dev,
    variant: list[str],
    stamp: str | None = None,
) -> cv.OOFResult:
    """OOF probabilities of one config: per image, the mean over the ``variant`` views. Every
    fold of every repeat must have a record with the current code stamp (or ``stamp``)."""
    stamp = stamp or code_stamp()
    repeats = [int(r) for r in repeats]
    n = len(dev.relpaths)
    pos = {r: i for i, r in enumerate(dev.relpaths)}
    n_folds = max(len(np.unique(dev.folds[r])) for r in repeats)
    scores = None
    train_acc = np.full((len(repeats), n_folds), np.nan)
    fit_s = np.full((len(repeats), n_folds), np.nan)
    for ri, r in enumerate(repeats):
        fold_of = np.asarray(dev.folds[r])
        for k, f in enumerate(np.unique(fold_of)):
            rec = read_record(store, cfg_hash, base_seed, r, int(f))
            if rec.meta["code_stamp"] != stamp:
                raise ValueError(
                    f"record {cfg_hash} r{r}f{f} has code stamp {rec.meta['code_stamp']}, "
                    f"not {stamp}: it was made by other code"
                )
            expected = [dev.relpaths[i] for i in np.flatnonzero(fold_of == f)]
            if rec.relpaths != expected:
                raise ValueError(f"record {cfg_hash} r{r}f{f} scored other images than the fold")
            missing = [v for v in variant if v not in rec.views]
            if missing:
                raise ValueError(f"record {cfg_hash} r{r}f{f} has no views {missing}")
            p = rec.probs[:, [rec.views.index(v) for v in variant]].mean(axis=1)
            if scores is None:
                scores = np.full((len(repeats), n, p.shape[1]), np.nan)
            scores[ri, [pos[x] for x in rec.relpaths]] = p
            train_acc[ri, k] = rec.meta["train_accuracy"]
            fit_s[ri, k] = rec.meta["fit_seconds"]
    assert scores is not None
    folds = np.asarray(dev.folds)[repeats]
    return cv.OOFResult(scores, folds.copy(), "proba", train_acc, fit_s, 0, tuple(repeats))
