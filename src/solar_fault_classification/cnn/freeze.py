"""The frozen CNN (decision D30): ``configs/models/cnn_frozen.yaml``.

It sits outside ``configs/models/frozen/`` on purpose: S2's ``read_frozen()`` loads every YAML in
that folder as a classical model. The file holds the full training config with its hash, the
chosen TTA variant, the final-fit seeds per model id and the evidence; it is never replaced
unless ``refreeze`` is asked for.
"""

from __future__ import annotations

from pathlib import Path

import yaml

from ..paths import CONFIGS
from .train import CNNConfig

FROZEN_CNN = CONFIGS / "models" / "cnn_frozen.yaml"


def write_frozen_cnn(entry: dict, path: Path = FROZEN_CNN, refreeze: bool = False) -> Path:
    path = Path(path)
    if path.exists() and not refreeze:
        raise FileExistsError(f"{path} is frozen; pass --refreeze to replace it")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(entry, sort_keys=False, allow_unicode=True, width=100), "utf-8")
    return path


def read_frozen_cnn(path: Path = FROZEN_CNN) -> dict:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; run `solar-fault train-cnn --freeze`")
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def frozen_config(entry: dict) -> CNNConfig:
    """The training config of a frozen entry, checked against its recorded hash."""
    cfg = CNNConfig.from_dict(entry["config"])
    if cfg.hash() != entry["config_hash"]:
        raise ValueError(f"frozen config hash {entry['config_hash']} != {cfg.hash()}")
    return cfg
