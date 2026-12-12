"""Prediction on a folder of new images (decision D34): ``solar-fault predict FOLDER``.

* Every file in the folder and its subfolders is tried, whatever its name or extension; hidden
  files and folders (``.DS_Store``, macOS ``._*``, ``.cache``) are skipped. The real format comes
  from the file's content through S1's loader; files that cannot be read get a status row.
* Weights come only from the project's ``models/`` folder (pretrained backbones and trained
  models), loaded offline; nothing is downloaded or read from a library cache.
* Thread counts are those of the evaluation (CNN 2, DINOv3 features 4), and each image is
  processed on its own (its features, the S2 model's scores and the CNN alike), so a picture gets
  exactly the probabilities the test evaluation gave it, whatever else is in the folder.
* ``data/raw`` and ``data/interim`` are refused, and so is any folder that holds them (such as
  the project folder or ``data/``): they hold the locked test images or copies of them (only the
  one-time evaluation reads them, through its own logged gate). A file that links into them is
  skipped with the status ``skipped:locked`` (S4 audit).
* Pictures are decoded and scored ``CHUNK`` at a time, so a large folder of big photos does not
  have to fit in memory at once; every picture is scored on its own, so this changes no number.
"""

from __future__ import annotations

import hashlib
import json
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from .paths import CLASSES, CONFIGS, INTERIM, RAW, RESULTS, TRAINED

MANIFEST = CONFIGS / "models" / "manifest.yaml"
CHOICE = RESULTS / "selection" / "choice.json"
CLASSICAL = ("logreg", "svm", "knn", "dtree", "mlp")
CNNS = ("cnn", "cnn-seed1", "cnn-seed2")
PROB_COLS = [f"p_{c}" for c in CLASSES]
COLUMNS = ["file", "status", "model_id", "pred", *PROB_COLS, "width", "height", "note"]
LOCKED = (RAW, INTERIM)  # folders that hold test images or copies of them
CHUNK = 16  # pictures decoded and scored per call; each is scored on its own


def _inside(path: Path, folder: Path) -> bool:
    return path == folder or folder in path.parents


def locked_folder(path: Path) -> Path | None:
    """The locked folder ``path`` is in (after resolving links), if any."""
    real = Path(path).resolve()
    for lk in LOCKED:
        if _inside(real, Path(lk).resolve()):
            return Path(lk)
    return None


def _natural_key(s: str) -> list:
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def list_images(folder: Path) -> list[Path]:
    """Candidate files under ``folder`` (any extension), hidden ones skipped, natural order."""
    folder = Path(folder)
    out = []
    for p in folder.rglob("*"):
        rel = p.relative_to(folder)
        if any(part.startswith(".") for part in rel.parts) or not p.is_file():
            continue
        out.append(p)
    return sorted(out, key=lambda p: _natural_key(p.relative_to(folder).as_posix()))


def _scrub(note: str, path: Path, rel: str) -> str:
    """A skipped file's note without its absolute location (S6): the ``file`` column names it
    relative to the folder, and the CSV should not carry the machine's folder names."""
    for form in {str(path), str(Path(path).resolve())}:
        note = note.replace(form, rel).replace(form.replace("\\", "\\\\"), rel)
    return note


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def view_from_name(name: str):
    """The evaluation view written as ``centre-flip-x1.15-deg-mask`` (see ``View.name``)."""
    from .cnn.transforms import View

    parts = name.split("-")
    scale = 1.0
    for p in parts[1:]:
        if p.startswith("x"):
            scale = float(p[1:])
    return View(parts[0], scale, "flip" in parts, "deg" in parts, "mask" in parts)


class Predictor:
    """Class probabilities (images × 6, ``paths.CLASSES`` order) of one model."""

    model_id = ""

    def files(self) -> list[Path]:
        raise NotImplementedError

    def predict(self, items: pd.DataFrame, images: list) -> np.ndarray:
        raise NotImplementedError


class ClassicalPredictor(Predictor):
    """An S2 model: DINOv3 features of the frozen spec, then the skops pipeline. ``cache_dir``
    (evaluation only) shares computed features between models; ``degrade`` scores D28's
    s160q70 version of each picture."""

    def __init__(
        self,
        model_id: str,
        models_dir: Path = TRAINED / "classical",
        cache_dir: Path | None = None,
        degrade: str = "",
    ) -> None:
        from dataclasses import replace

        from .classical import freeze as frz
        from .features.catalog import FeatureSpec

        self.model_id = model_id
        self.models_dir, self.cache_dir = Path(models_dir), cache_dir
        self.entry = frz.resolve(frz.read_frozen(), model_id)
        self.spec = replace(FeatureSpec.from_dict(self.entry["feature"]), degrade=degrade)
        self.path = self.models_dir / self.entry["model_id"] / "model.skops"
        if not self.path.exists():
            raise SystemExit(
                f"{self.path} is missing; run `uv run --no-sync solar-fault train-classical`"
            )
        self.model = frz.load_model(self.path)

    def degraded(self) -> ClassicalPredictor:
        return ClassicalPredictor(self.model_id, self.models_dir, self.cache_dir, "s160q70")

    def uncached(self) -> ClassicalPredictor:
        """The same model computing its own features (timing: no cache shared between models)."""
        return ClassicalPredictor(self.model_id, self.models_dir, None, self.spec.degrade)

    def files(self) -> list[Path]:
        from .assets import backbones

        return [self.path, backbones()[self.spec.backbone].local_file]

    def predict(self, items: pd.DataFrame, images: list) -> np.ndarray:
        from .data.image_io import load_rgb
        from .features.catalog import get_features

        def load(path):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)  # truncation is reported per file
                return load_rgb(path, allow_truncated=True)

        X = get_features([self.spec], items, cache_dir=self.cache_dir, load=load)[self.spec.key]
        # One picture at a time: the batch's shape changes the last bits of the k-NN's distances
        # and the MLP's matrix products, and a picture must get the same numbers whatever else
        # is scored with it (renamed copies, a lone picture, the test evaluation).
        rows = [self.model.predict_proba(X[i : i + 1]) for i in range(len(X))]
        return np.vstack(rows).astype(np.float64) if rows else np.zeros((0, len(CLASSES)))


class CNNPredictor(Predictor):
    """The fine-tuned CNN with its frozen TTA views."""

    def __init__(self, model_id: str, models_dir: Path = TRAINED / "cnn") -> None:
        from .cnn.model import load_cnn

        self.model_id = model_id
        self.dir = Path(models_dir) / model_id
        if not (self.dir / "model.safetensors").exists():
            raise SystemExit(
                f"{self.dir} has no model; run `uv run --no-sync solar-fault train-cnn`"
            )
        self.model, self.meta, self.data_cfg = load_cnn(self.dir)
        self.views = [view_from_name(n) for n in self.meta["eval_variant"]["views"]]
        self.size = int(self.meta["img_size"])
        self.threads = int(self.meta["threads"])

    def files(self) -> list[Path]:
        return [self.dir / "model.safetensors", self.dir / "meta.json"]

    def degraded(self) -> Predictor:
        return DegradedImages(self)

    def predict(self, items: pd.DataFrame, images: list) -> np.ndarray:
        import torch

        from .cnn.train import score_views

        old = torch.get_num_threads()
        torch.set_num_threads(self.threads)
        torch.use_deterministic_algorithms(True)
        try:
            return np.stack(
                [
                    score_views(self.model, img, self.size, self.data_cfg, self.views).mean(axis=0)
                    for img in images
                ]
            )
        finally:
            torch.set_num_threads(old)


class DegradedImages(Predictor):
    """An in-memory predictor scored on D28's s160q70 version of each picture."""

    def __init__(self, inner: Predictor) -> None:
        self.inner, self.model_id = inner, inner.model_id

    def files(self) -> list[Path]:
        return self.inner.files()

    def predict(self, items: pd.DataFrame, images: list) -> np.ndarray:
        from .features.degrade import degrade

        return self.inner.predict(items, [degrade(im, 160, 70) for im in images])


class EnsemblePredictor(Predictor):
    """Mean of temperature-scaled member probabilities (D32)."""

    def __init__(
        self, model_id: str, members, temperatures: dict, predictors=None, models_root=TRAINED
    ) -> None:
        self.model_id = model_id
        self.members = predictors or {m: load_predictor(m, models_root) for m in members}
        self.temperatures = {m: float(temperatures[m]) for m in members}

    def degraded(self) -> EnsemblePredictor:
        parts = {m: p.degraded() for m, p in self.members.items()}  # type: ignore[attr-defined]
        return EnsemblePredictor(self.model_id, list(parts), self.temperatures, parts)

    def files(self) -> list[Path]:
        seen: dict[Path, None] = {}
        for p in self.members.values():
            seen.update(dict.fromkeys(p.files()))
        return list(seen)

    def predict(self, items: pd.DataFrame, images: list) -> np.ndarray:
        from .selection import temper

        parts = [
            temper(p.predict(items, images), self.temperatures[m]) for m, p in self.members.items()
        ]
        return np.mean(parts, axis=0)


def _selection_record() -> dict:
    if MANIFEST.exists():
        import yaml

        return yaml.safe_load(MANIFEST.read_text(encoding="utf-8"))
    if CHOICE.exists():
        return json.loads(CHOICE.read_text(encoding="utf-8"))
    raise SystemExit("no model selection yet: run `uv run --no-sync solar-fault select-models`")


def default_model_id() -> str:
    return str(_selection_record()["default_model"])


def load_predictor(model_id: str = "default", models_root: Path = TRAINED) -> Predictor:
    """The predictor of ``model_id``; ``models_root`` holds ``classical/`` and ``cnn/``."""
    from .selection import ENSEMBLES

    models_root = Path(models_root)
    if model_id == "default":
        model_id = default_model_id()
    base = model_id.removesuffix("-common")
    if base in CLASSICAL:
        return ClassicalPredictor(model_id, models_root / "classical")
    if model_id in CNNS:
        return CNNPredictor(model_id, models_root / "cnn")
    if model_id in ENSEMBLES:
        temps = _selection_record()["ensembles"][model_id]["deploy_temperatures"]
        return EnsemblePredictor(model_id, ENSEMBLES[model_id], temps, models_root=models_root)
    choices = ", ".join([*CLASSICAL, *CNNS, *ENSEMBLES, "default"])
    raise SystemExit(f"unknown model {model_id!r}; choose one of: {choices}")


def predict_folder(
    folder: Path,
    model_id: str = "default",
    predictor: Predictor | None = None,
    require_images: bool = False,
) -> pd.DataFrame:
    """One row per file: status, predicted class and the six probabilities (empty when the file
    is not a readable image)."""
    from .data.image_io import safe_load_rgb

    folder = Path(folder).resolve()
    for lk in LOCKED:
        lk = Path(lk).resolve()
        if _inside(folder, lk) or folder in lk.parents:
            raise SystemExit(
                f"refusing to read {folder}: it is, holds or sits inside {lk}, which holds the "
                "locked test images; put the pictures to predict in a folder of their own"
            )
    if not folder.is_dir():
        raise SystemExit(f"{folder} is not a folder")
    pred = predictor or load_predictor(model_id)
    rows, items, images, ok_rows = [], [], [], []
    n_read = 0

    def flush() -> None:
        if not images:
            return
        probs = pred.predict(pd.DataFrame(items), images)
        for k, i in enumerate(ok_rows):
            rows[i]["pred"] = CLASSES[int(np.argmax(probs[k]))]
            for c, col in enumerate(PROB_COLS):
                rows[i][col] = float(probs[k, c])
        items.clear()
        images.clear()
        ok_rows.clear()

    for path in list_images(folder):
        rel = path.relative_to(folder).as_posix()
        row = {c: None for c in COLUMNS} | {"file": rel, "model_id": pred.model_id, "note": ""}
        if locked_folder(path) is not None:
            row |= {"status": "skipped:locked", "note": "links into a locked folder"}
            rows.append(row)
            continue
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                img, err = safe_load_rgb(path, allow_truncated=True)
        except Exception as e:  # noqa: BLE001 - e.g. a JPEG cut inside its headers: never crash
            note = _scrub(f"{type(e).__name__}: {e}", path, rel)
            row |= {"status": "skipped:unreadable", "note": note[:200]}
            rows.append(row)
            continue
        if err is not None:
            row |= {"status": f"skipped:{err.reason}", "note": _scrub(err.detail, path, rel)[:200]}
            rows.append(row)
            continue
        assert img is not None
        truncated = any("truncated" in str(w.message) for w in caught)
        row |= {
            "status": "ok:truncated" if truncated else "ok",
            "width": img.width,
            "height": img.height,
        }
        ok_rows.append(len(rows))
        rows.append(row)
        items.append({"relpath": rel, "path": str(path), "sha256": _sha256(path)})
        images.append(img)
        n_read += 1
        if len(images) >= CHUNK:
            flush()
    flush()
    if require_images and not n_read:
        raise SystemExit(f"no readable image in {folder}")
    return pd.DataFrame(rows, columns=COLUMNS)


def write_predictions(df: pd.DataFrame, out: Path) -> Path:
    """The CSV: probabilities with six decimals; width and height stay integers even when a
    skipped file leaves them empty in its row (S6)."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df = df.astype({"width": "Int64", "height": "Int64"})
    df.to_csv(out, index=False, float_format="%.6f", lineterminator="\n", encoding="utf-8")
    return out
