"""The frozen-model manifest (D33): ``configs/models/manifest.yaml`` and ``docs/frozen.md``.

The manifest names every model the test evaluation will score, every file each one loads (path,
size, SHA-256; for skops files also the hash of the zip's member names and bytes, which ignores
the zip timestamps), the behaviour fingerprint of each model (SHA-256 of its float64
probabilities on the 521 development images through the prediction path), the default model and
the main neural network. ``evaluate-test`` checks it before the test set is read.

The content hash only shows that a skops file was re-zipped unchanged. A refit with the same
parameters does not pass it: skops names the array members and the ``__id__`` fields of its
schema after Python object ids, which differ in every process (S4 audit). A refit is compared by
its behaviour fingerprint instead (``holdout.reproduction_check``).
"""

from __future__ import annotations

import hashlib
import zipfile
from pathlib import Path

import numpy as np

from .paths import CONFIGS, DOCS, PROJECT_ROOT

MANIFEST = CONFIGS / "models" / "manifest.yaml"
FROZEN_MD = DOCS / "frozen.md"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def zip_content_sha256(path: Path) -> str:
    """SHA-256 over the names and bytes of a zip's members, in name order (timestamps ignored)."""
    h = hashlib.sha256()
    with zipfile.ZipFile(path) as z:
        for name in sorted(z.namelist()):
            h.update(name.encode("utf-8") + b"\0")
            h.update(z.read(name))
    return h.hexdigest()


def _rel(path: Path) -> str:
    path = Path(path).resolve()
    try:
        return path.relative_to(Path(PROJECT_ROOT).resolve()).as_posix()
    except ValueError:
        return str(path)


def file_entry(path: Path) -> dict:
    path = Path(path)
    entry = {"path": _rel(path), "bytes": path.stat().st_size, "sha256": sha256_file(path)}
    if path.suffix == ".skops":
        entry["content_sha256"] = zip_content_sha256(path)
    return entry


def _resolve(rel: str) -> Path:
    p = Path(rel)
    return p if p.is_absolute() else Path(PROJECT_ROOT) / p


def verify_files(manifest: dict, by_content: bool = False) -> list[str]:
    """Problems with the files the manifest lists (empty when every file matches). With
    ``by_content``, skops files are compared by their zip members' names and bytes, so the same
    file re-zipped passes; a refit does not (object ids in the member names: see the module
    docstring)."""
    entries = [e for m in manifest.get("models", {}).values() for e in m.get("files", [])]
    entries += manifest.get("extra_files", [])
    problems, seen = [], set()
    for e in entries:
        if e["path"] in seen:
            continue
        seen.add(e["path"])
        path = _resolve(e["path"])
        if not path.exists():
            problems.append(f"{e['path']}: missing")
            continue
        if by_content and "content_sha256" in e:
            if zip_content_sha256(path) != e["content_sha256"]:
                problems.append(f"{e['path']}: zip contents differ")
        elif sha256_file(path) != e["sha256"]:
            problems.append(f"{e['path']}: SHA-256 differs")
    return problems


def fingerprint(probs: np.ndarray) -> str:
    """SHA-256 of float64 probabilities (rows in a fixed image order)."""
    probs = np.asarray(probs)
    if probs.dtype != np.float64:
        raise ValueError("fingerprints are taken on float64 probabilities")
    return hashlib.sha256(np.ascontiguousarray(probs).tobytes()).hexdigest()


# --- models, fingerprints and docs/frozen.md ------------------------------------------------

FINGERPRINT_CHUNK = 32  # pictures held in memory at a time (all 521 decoded take about 2.2 GB)
EXTRA_FILES = (
    "uv.lock",
    "configs/models/cnn.yaml",
    "configs/models/cnn_frozen.yaml",
    "configs/models/frozen/logreg.yaml",
    "configs/models/frozen/svm.yaml",
    "configs/models/frozen/knn.yaml",
    "configs/models/frozen/dtree.yaml",
    "configs/models/frozen/mlp.yaml",
)


def model_ids() -> list[str]:
    """Every model the test evaluation scores (D32, D33): the five S2 models, the three CNN seeds
    and the two registered ensembles."""
    from .predict import CLASSICAL, CNNS
    from .selection import ENSEMBLES

    return [*CLASSICAL, *CNNS, *ENSEMBLES]


def fingerprint_items(data_dir=None):
    """All development images in S1's fixed order (D33: the fingerprint covers all 521)."""
    from .classical.data import load_dev
    from .data import dataset

    return load_dev(Path(data_dir) if data_dir else dataset.DATA).items.reset_index(drop=True)


def predict_in_chunks(pred, items, chunk: int = FINGERPRINT_CHUNK) -> np.ndarray:
    """float64 probabilities of ``pred`` on ``items``, loading ``chunk`` pictures at a time with
    S1's loader. Every model scores each picture on its own, so the chunk size changes no number."""
    from .data.image_io import load_rgb

    parts = []
    for start in range(0, len(items), chunk):
        part = items.iloc[start : start + chunk].reset_index(drop=True)
        images = [load_rgb(p) for p in part["path"]]
        parts.append(np.asarray(pred.predict(part, images), dtype=np.float64))
    return np.concatenate(parts)


def model_fingerprint(model_id: str, items) -> str:
    from .features.catalog import CACHE_DIR
    from .predict import CLASSICAL, ClassicalPredictor, load_predictor

    if model_id.removesuffix("-common") in CLASSICAL:
        pred = ClassicalPredictor(model_id, cache_dir=CACHE_DIR)  # development features only
    else:
        pred = load_predictor(model_id)
    return fingerprint(predict_in_chunks(pred, items))


def verify_manifest(manifest: dict, fingerprints: bool = True, data_dir=None) -> list[str]:
    """Problems found (files, then fingerprints); empty when everything matches."""
    problems = verify_files(manifest)
    if fingerprints and not problems:
        items = fingerprint_items(data_dir)
        for model_id, m in manifest.get("models", {}).items():
            if "fingerprint" in m and model_fingerprint(model_id, items) != m["fingerprint"]:
                problems.append(f"{model_id}: behaviour fingerprint differs")
    return problems


def build_manifest(choice: dict, model_ids: list[str], data_dir=None) -> dict:
    """The manifest for the given models, from the selection record (``choice.json``)."""
    import datetime as dt

    from .classical.run import git_head
    from .predict import load_predictor

    items = fingerprint_items(data_dir)
    models = {}
    for model_id in model_ids:
        pred = load_predictor(model_id)
        entry = {
            "files": [file_entry(f) for f in pred.files()],
            "fingerprint": model_fingerprint(model_id, items),
        }
        if model_id in choice.get("ensembles", {}):
            e = choice["ensembles"][model_id]
            entry |= {"members": e["members"], "deploy_temperatures": e["deploy_temperatures"]}
        models[model_id] = entry
    return {
        "created": dt.date.today().isoformat(),
        "git_commit": git_head(),
        "default_model": choice["default_model"],
        "main_nn_model": choice["main_nn_model"],
        "fingerprint_images": len(items),
        "ensembles": {k: v for k, v in choice.get("ensembles", {}).items()},
        "models": models,
        "extra_files": [file_entry(_resolve(f)) for f in EXTRA_FILES if _resolve(f).exists()],
    }


def write_manifest(manifest: dict, path: Path = MANIFEST) -> Path:
    import yaml

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(manifest, sort_keys=False, width=100), encoding="utf-8")
    return path


def _mb(n: int) -> str:
    return f"{n / 1e6:.1f} MB"


def _settings(cfg: dict, skip: tuple[str, ...] = ()) -> str:
    """``key=value`` pairs of a frozen config, in file order (floats in their short form)."""

    def show(v) -> str:
        if isinstance(v, float):
            return f"{v:g}"
        if isinstance(v, dict):
            return "{" + ", ".join(f"{k}={show(x)}" for k, x in v.items()) + "}"
        if isinstance(v, (list, tuple)):
            return "[" + ", ".join(show(x) for x in v) + "]"
        return str(v)

    return ", ".join(f"{k}={show(v)}" for k, v in cfg.items() if k not in skip)


def write_frozen_md(manifest: dict, selection_dir: Path, path: Path = FROZEN_MD) -> Path:
    """``docs/frozen.md``, generated from the manifest and the validation tables (no number typed
    by hand)."""
    import json

    import pandas as pd

    from .classical import freeze as frz
    from .cnn.freeze import read_frozen_cnn

    summary = pd.read_csv(Path(selection_dir) / "metrics_summary.csv").set_index("model_id")
    choice = json.loads((Path(selection_dir) / "choice.json").read_text("utf-8"))
    cnn = read_frozen_cnn()
    s2 = frz.read_frozen()
    default = manifest["default_model"]
    lines = [
        "# Frozen models (before the test set is read)",
        "",
        f"Generated by `uv run solar-fault freeze-manifest` on {manifest['created']} at commit "
        f"`{manifest['git_commit']}`, from `configs/models/manifest.yaml` and "
        "`results/selection/`. The one-time test evaluation (`evaluate-test`) checks every hash "
        "and fingerprint below before it reads the test set (D33).",
        "",
        f"- **Default model:** `{default}` (rule D32 on validation; D39).",
        f"- **Main neural network:** `{manifest['main_nn_model']}` "
        "(D20 between the CNN and the MLP).",
        f"- **Validation repeats compared:** {choice['repeats']} (5 folds each, S1's grouped CV).",
        "",
        "## Validation results (OOF, mean over the repeats; 95 % group-bootstrap interval)",
        "",
        "Kind: `single` and `ensemble` rows were candidates; `control` rows are reported only.",
        "",
        "| Model | Kind | Accuracy | 95 % CI | Balanced accuracy | Macro-F1 |",
        "|---|---|---|---|---|---|",
    ]
    for m, r in summary.sort_values("accuracy_mean", ascending=False).iterrows():
        lines.append(
            f"| `{m}` | {r['kind']} | {r['accuracy_mean']:.1%} "
            f"| {r['accuracy_ci_low']:.1%}–{r['accuracy_ci_high']:.1%} "
            f"| {r['balanced_accuracy_mean']:.1%} | {r['macro_f1_mean']:.1%} |"
        )
    lines += ["", "## Models, files and hashes", ""]
    for model_id, m in manifest["models"].items():
        total = sum(f["bytes"] for f in m["files"])
        lines.append(f"### `{model_id}`" + (" (default)" if model_id == default else ""))
        lines.append("")
        if model_id.startswith("cnn"):
            seed = cnn["final_seeds"].get(model_id)
            lines.append(
                f"- Config: `configs/models/cnn_frozen.yaml` (hash `{cnn['config_hash']}`), "
                f"trained on all 521 development images with seed {seed}: "
                f"{_settings(cnn['config'], skip=('threads', 'n_classes'))}."
            )
            lines.append(
                f"- Test-time views: `{cnn['eval_variant']['name']}` "
                f"({', '.join(cnn['eval_variant']['views'])}), probabilities averaged."
            )
        elif "members" in m:
            temps = ", ".join(f"{k} T={v:.3f}" for k, v in m["deploy_temperatures"].items())
            lines.append(f"- Ensemble of {', '.join(m['members'])}; temperatures {temps}.")
        else:
            base = model_id.removesuffix("-common")
            e = frz.resolve(s2, base)
            f = e["feature"]
            lines.append(
                f"- Config: `configs/models/frozen/{base}.yaml` (S2, D26): "
                f"{_settings(e['config'], skip=('feature', 'algorithm'))}."
            )
            flip = ", averaged with the mirror image" if f["flip"] else ""
            lines.append(
                f"- Features: `{f['backbone']}` at {f['img_size']} px, {f['view']} view, "
                f"{f['pooling']} pooling{flip}."
            )
        lines.append(f"- Behaviour fingerprint: `{m['fingerprint']}`.")
        lines.append(f"- Files it loads ({_mb(total)} in all):")
        for f in m["files"]:
            extra = f", zip content `{f['content_sha256']}`" if "content_sha256" in f else ""
            lines.append(f"  - `{f['path']}`: {_mb(f['bytes'])}, SHA-256 `{f['sha256']}`{extra}")
        lines.append("")
    d_total = sum(f["bytes"] for f in manifest["models"][default]["files"])
    lines += [
        "## Size of the default model",
        "",
        f"`{default}` needs {_mb(d_total)} of model files.",
        "",
        "## Other files that pin the results",
        "",
    ]
    for f in manifest["extra_files"]:
        lines.append(f"- `{f['path']}`: SHA-256 `{f['sha256']}`")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
