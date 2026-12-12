"""Feature specifications, the catalog file and the per-image feature cache (decision D21).

A :class:`FeatureSpec` says exactly how one feature vector is made from one picture: a pinned
backbone at an input size, a view (``squash`` keeps the whole picture, ``centre`` is timm's
centre crop), a named pooling, optional flip averaging and optional degradation (robustness
ablation); or a hand-crafted family; or raw pixels; or a concatenation of other specs.

:func:`get_features` returns the rows for a table of images (``relpath``, ``path``, ``sha256``).
Each spec has a cache file in ``data/processed/features/`` keyed by relpath and checked against
the file's SHA-256 and the spec's own hash, so only missing or changed rows are computed. Each
picture goes through its own forward pass (with its mirror, when flipping), so its features
never depend on the other pictures in the table.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..paths import CONFIGS, PROCESSED

CATALOG = CONFIGS / "models" / "features.yaml"
CACHE_DIR = PROCESSED / "features"
KINDS = ("backbone", "colour", "texture", "edges", "pixels", "concat")
VIEWS = ("squash", "centre")
DEGRADATIONS = {"s160q70": (160, 70)}  # short side 160 px, then JPEG quality 70


@dataclass(frozen=True)
class FeatureSpec:
    kind: str
    backbone: str = ""
    img_size: int = 0
    view: str = "squash"
    pooling: str = ""
    flip: bool = False
    pixels: int = 0
    parts: tuple[FeatureSpec, ...] = ()
    degrade: str = ""

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"unknown feature kind {self.kind!r}")
        if self.kind == "backbone" and not (self.backbone and self.img_size and self.pooling):
            raise ValueError("a backbone spec needs backbone, img_size and pooling")
        if self.view not in VIEWS:
            raise ValueError(f"unknown view {self.view!r}")
        if self.degrade and self.degrade not in DEGRADATIONS:
            raise ValueError(f"unknown degradation {self.degrade!r}")
        if self.kind == "pixels" and self.pixels <= 0:
            raise ValueError("a pixels spec needs a side length")
        if self.kind == "concat" and len(self.parts) < 2:
            raise ValueError("a concat spec needs at least two parts")

    @property
    def key(self) -> str:
        if self.kind == "backbone":
            k = f"{self.backbone}@{self.img_size}/{self.view}/{self.pooling}"
            k += "/flip" if self.flip else ""
        elif self.kind == "pixels":
            k = f"pixels{self.pixels}"
        elif self.kind == "concat":
            return "concat[" + " & ".join(p.key for p in self.parts) + "]"
        else:
            k = f"hand-{self.kind}"
        return k + (f"/{self.degrade}" if self.degrade else "")

    @property
    def forward(self) -> tuple:
        """Specs with the same forward pass (they differ only in pooling)."""
        return (self.backbone, self.img_size, self.view, self.flip, self.degrade)

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"kind": self.kind}
        defaults = FeatureSpec.__dataclass_fields__
        for name in ("backbone", "img_size", "view", "pooling", "flip", "pixels", "degrade"):
            value = getattr(self, name)
            if value != defaults[name].default:
                d[name] = value
        if self.parts:
            d["parts"] = [p.to_dict() for p in self.parts]
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> FeatureSpec:
        d = dict(d)
        d.pop("stage", None)
        parts = tuple(
            p if isinstance(p, FeatureSpec) else cls.from_dict(p) for p in d.pop("parts", ())
        )
        return cls(parts=parts, **d)

    def spec_hash(self) -> str:
        text = json.dumps(self.to_dict(), sort_keys=True)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]

    def base_specs(self) -> list[FeatureSpec]:
        """The specs that are actually computed (a concatenation's parts, recursively)."""
        if self.kind != "concat":
            return [self]
        return [b for p in self.parts for b in p.base_specs()]


def load_catalog(path: Path = CATALOG) -> dict[str, FeatureSpec]:
    """Specs listed in a YAML file (``specs:``); a concat names its parts by key."""
    import yaml

    entries = yaml.safe_load(path.read_text(encoding="utf-8"))["specs"]
    specs: dict[str, FeatureSpec] = {}
    for entry in entries:
        entry = dict(entry)
        if entry.get("kind") == "concat":
            try:
                entry["parts"] = [specs[k] for k in entry["parts"]]
            except KeyError as e:
                raise ValueError(f"concat part {e.args[0]!r} is not defined above it") from e
        spec = FeatureSpec.from_dict(entry)
        if spec.key in specs:
            raise ValueError(f"duplicate feature spec {spec.key}")
        specs[spec.key] = spec
    return specs


def load_stages(path: Path = CATALOG) -> dict[str, str]:
    """The ``stage`` label (A1, ablation …) of each catalog entry, by key."""
    import yaml

    out = {}
    specs = list(load_catalog(path).values())
    entries = yaml.safe_load(path.read_text(encoding="utf-8"))["specs"]
    for spec, entry in zip(specs, entries, strict=True):
        out[spec.key] = str(entry.get("stage", ""))
    return out


def _safe(key: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", key).strip("_")


def cache_file(spec: FeatureSpec, cache_dir: Path) -> Path:
    return cache_dir / f"{_safe(spec.key)}-{spec.spec_hash()[:8]}.npz"


def weights_present(backbone: str) -> bool:
    from ..assets import backbones

    try:
        return backbones()[backbone].local_file.exists()
    except KeyError:
        return False


def _versions() -> dict[str, str]:
    import importlib.metadata as md

    out = {}
    for pkg in ("numpy", "torch", "timm", "scikit-image", "pillow"):
        try:
            out[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            out[pkg] = ""
    return out


def _load_cache(spec: FeatureSpec, cache_dir: Path) -> dict[str, tuple[str, np.ndarray]]:
    path = cache_file(spec, cache_dir)
    side = path.with_suffix(".json")
    if not path.exists() or not side.exists():
        return {}
    meta = json.loads(side.read_text(encoding="utf-8"))
    if meta.get("spec_hash") != spec.spec_hash():
        return {}
    with np.load(path, allow_pickle=False) as z:
        return {
            r: (s, x)
            for r, s, x in zip(z["relpath"].tolist(), z["sha256"].tolist(), z["X"], strict=True)
        }


def _save_cache(
    spec: FeatureSpec, cache_dir: Path, rows: dict[str, tuple[str, np.ndarray]]
) -> None:
    from ..runtime import math_thread_env

    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_file(spec, cache_dir)
    rel = sorted(rows)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez(
            f,
            relpath=np.array(rel),
            sha256=np.array([rows[r][0] for r in rel]),
            X=np.stack([rows[r][1] for r in rel]).astype(np.float32),
        )
    os.replace(tmp, path)
    meta: dict[str, Any] = {
        "key": spec.key,
        "spec": spec.to_dict(),
        "spec_hash": spec.spec_hash(),
        "n_rows": len(rel),
        "versions": _versions(),
        "math_threads": math_thread_env(),
    }
    if spec.kind == "backbone":
        from ..assets import backbones
        from ..runtime import DEFAULT_THREADS

        b = backbones()[spec.backbone]
        meta |= {"timm_model": b.timm, "weights_sha256": b.sha256, "torch_threads": DEFAULT_THREADS}
    side = path.with_suffix(".json")
    side.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _prepare(img, spec: FeatureSpec):
    if spec.degrade:
        from .degrade import degrade

        short, quality = DEGRADATIONS[spec.degrade]
        img = degrade(img, short=short, quality=quality)
    return img


def _compute_backbone(
    group: list[FeatureSpec],
    rows: dict[str, list[int]],
    items: pd.DataFrame,
    load: Callable,
    progress: bool,
) -> dict[str, dict[int, np.ndarray]]:
    import torch
    from PIL import ImageOps

    from ..runtime import DEFAULT_THREADS
    from .backbone import embed_one, image_to_tensor, load_backbone, pool

    torch.set_num_threads(DEFAULT_THREADS)
    torch.use_deterministic_algorithms(True)
    first = group[0]
    from ..assets import backbones

    # ViTs are built at the spec's size (position embeddings resized); CNN constructors take no
    # size, as convolutions accept any input, so only their data config is set.
    is_vit = "vit" in backbones()[first.backbone].timm
    model, cfg = load_backbone(first.backbone, first.img_size if is_vit else None)
    cfg["input_size"] = (3, first.img_size, first.img_size)
    todo = sorted({i for s in group for i in rows[s.key]})
    out: dict[str, dict[int, np.ndarray]] = {s.key: {} for s in group}
    for n, i in enumerate(todo):
        img = _prepare(load(items.at[i, "path"]), first)
        x = image_to_tensor(img, cfg, first.view)[None]
        if first.flip:
            x = torch.cat([x, image_to_tensor(ImageOps.mirror(img), cfg, first.view)[None]])
        emb = embed_one(model, x)
        for s in group:
            if i in rows[s.key]:
                v = pool(emb, s.pooling)
                out[s.key][i] = (v.mean(axis=0) if s.flip else v[0]).astype(np.float32)
        if progress and (n + 1) % 100 == 0:
            print(f"  {first.backbone}@{first.img_size}: {n + 1}/{len(todo)}", flush=True)
    return out


def _compute_simple(
    spec: FeatureSpec, idx: list[int], items: pd.DataFrame, load: Callable
) -> dict[int, np.ndarray]:
    from . import handcrafted as hc

    fn = {
        "colour": hc.colour_features,
        "texture": hc.texture_features,
        "edges": hc.edge_features,
        "pixels": lambda im: hc.pixel_features(im, spec.pixels),
    }[spec.kind]
    return {i: fn(_prepare(load(items.at[i, "path"]), spec)).astype(np.float32) for i in idx}


def get_features(
    specs: list[FeatureSpec],
    items: pd.DataFrame,
    cache_dir: Path | None = CACHE_DIR,
    load: Callable | None = None,
    progress: bool = False,
) -> dict[str, np.ndarray]:
    """Feature matrices (float32, rows in ``items`` order) for every spec, by key.

    ``items`` holds ``relpath``, ``path`` and ``sha256``. With ``cache_dir=None`` nothing is
    read or written (prediction on a new folder). ``load`` defaults to the strict
    :func:`~solar_fault_classification.data.image_io.load_rgb`.
    """
    if load is None:
        from ..data.image_io import load_rgb as load
    items = items.reset_index(drop=True)
    rel = items["relpath"].tolist()
    sha = items["sha256"].tolist()
    base: dict[str, FeatureSpec] = {}
    for s in specs:
        for b in s.base_specs():
            base.setdefault(b.key, b)
    cached: dict[str, dict[str, tuple[str, np.ndarray]]] = {}
    missing: dict[str, list[int]] = {}
    for key, s in base.items():
        cached[key] = _load_cache(s, cache_dir) if cache_dir is not None else {}
        missing[key] = [i for i in range(len(rel)) if cached[key].get(rel[i], ("",))[0] != sha[i]]
    computed: dict[str, dict[int, np.ndarray]] = {k: {} for k in base}
    groups: dict[tuple, list[FeatureSpec]] = {}
    for key, s in base.items():
        if not missing[key]:
            continue
        if s.kind == "backbone":
            groups.setdefault(s.forward, []).append(s)
        else:
            computed[key] = _compute_simple(s, missing[key], items, load)
    for group in groups.values():
        computed |= _compute_backbone(group, missing, items, load, progress)
    out: dict[str, np.ndarray] = {}
    for key, s in base.items():
        rows = cached[key]
        for i, v in computed[key].items():
            rows[rel[i]] = (sha[i], v)
        if cache_dir is not None and computed[key]:
            _save_cache(s, cache_dir, rows)
        out[key] = np.stack([rows[r][1] for r in rel]).astype(np.float32)
    for s in specs:
        if s.kind == "concat":
            out[s.key] = np.hstack([out[b.key] for b in s.base_specs()])
    return out
