"""Frozen configs and saved models (decision D26).

* ``configs/models/frozen/<model_id>.yaml`` holds everything needed to retrain a selected model
  without searching: the feature spec, the full config and the evidence it was chosen on.
  A frozen file is never overwritten unless ``refreeze`` is asked for. Identical configs are
  frozen once; their other ids are listed as ``aliases``.
* Models are saved with skops (no pickle code runs on load). Loading trusts only the four
  scikit-learn types these pipelines contain and refuses a file with anything else.
"""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from ..paths import CONFIGS, TRAINED

FROZEN_DIR = CONFIGS / "models" / "frozen"
TRAINED_DIR = TRAINED / "classical"
SKOPS_TRUSTED = (
    "sklearn.calibration._CalibratedClassifier",  # SVM temperature calibration
    "sklearn.calibration._TemperatureScaling",
    "sklearn.tree._tree.Tree",  # decision tree
    "sklearn.neural_network._stochastic_optimizers.AdamOptimizer",  # MLP
)


def write_frozen(entry: dict, out_dir: Path = FROZEN_DIR, refreeze: bool = False) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{entry['model_id']}.yaml"
    if path.exists() and not refreeze:
        raise FileExistsError(f"{path} is frozen; pass --refreeze to replace it")
    text = yaml.safe_dump(entry, sort_keys=False, allow_unicode=True, width=100)
    path.write_text(text, encoding="utf-8")
    return path


def read_frozen(out_dir: Path = FROZEN_DIR) -> dict[str, dict]:
    out = {}
    for path in sorted(Path(out_dir).glob("*.yaml")):
        entry = yaml.safe_load(path.read_text(encoding="utf-8"))
        out[entry["model_id"]] = entry
    return out


def resolve(frozen: dict[str, dict], model_id: str) -> dict:
    """The frozen entry for ``model_id``, directly or through an alias."""
    if model_id in frozen:
        return frozen[model_id]
    for entry in frozen.values():
        if model_id in entry.get("aliases", []):
            return entry
    raise KeyError(model_id)


def save_model(model, out_dir: Path, meta: dict) -> Path:
    import importlib.metadata as md

    import skops.io as sio

    from ..runtime import math_thread_env

    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "model.skops"
    sio.dump(model, path)
    full = {
        **meta,
        "scikit_learn": md.version("scikit-learn"),
        "skops": md.version("skops"),
        "math_threads": math_thread_env(),
    }
    (out_dir / "meta.json").write_text(json.dumps(full, indent=2, sort_keys=True) + "\n", "utf-8")
    return path


def load_model(path: Path):
    import skops.io as sio

    untrusted = sio.get_untrusted_types(file=path)
    unknown = [t for t in untrusted if t not in SKOPS_TRUSTED]
    if unknown:
        raise ValueError(f"refusing to load {path}: unexpected types {unknown}")
    return sio.load(path, trusted=untrusted)
