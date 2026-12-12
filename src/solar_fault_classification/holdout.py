"""The one-time test evaluation (decision D33): ``solar-fault evaluate-test``.

This is the only S3 module that reads the test set, and it does so through the locked, logged
``data/dataset.test_table``. Steps, each before the next:

1. a second evaluation is refused unless a reason is given (it goes into the logged purpose);
2. the test set must be unlocked (``SOLAR_FAULT_TEST_UNLOCK=1``);
3. the manifest is checked (file hashes and behaviour fingerprints) before the test set is read;
4. the test table is read once, every model predicts through the prediction path, and the
   predictions are written to disk;
5. only then are they analysed, from what was written.

Besides the test images, the same run scores their 48 test-side copies (each under its own folder
label) and the 14 files S1 excluded, for the "original labels" view; none of them were ever used.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .data import dataset
from .evaluation import cv, metrics, store
from .paths import CLASSES, CONFIGS, PROCESSED, rel_to_root

PURPOSE = (
    "S3 one-time evaluation of all frozen models (D33): test images, their test-side copies and "
    "the files S1 excluded"
)
TEST_FEATURES = PROCESSED / "features-test"
ELEC = CLASSES.index("Electrical-damage")
CNN_SEEDS = ("cnn", "cnn-seed1", "cnn-seed2")
SEED_MEAN = "cnn-x3"


def with_seed_mean(probs: dict) -> dict:
    """``probs`` plus ``cnn-x3``, the mean of the three CNN seeds' probabilities, when all three
    are there (D32: reported only, never a candidate; it has no model files of its own)."""
    if not all(m in probs for m in CNN_SEEDS):
        return probs
    return {**probs, SEED_MEAN: np.mean([probs[m] for m in CNN_SEEDS], axis=0)}


def _items(table: pd.DataFrame, images_tbl: pd.DataFrame) -> pd.DataFrame:
    sha = images_tbl.set_index("relpath")["sha256"]
    return pd.DataFrame(
        {
            "relpath": table["relpath"].tolist(),
            "path": table["path"].tolist(),
            "sha256": [sha.get(r, "") for r in table["relpath"]],
        }
    )


def _load(paths) -> list:
    from .data.image_io import load_rgb

    return [load_rgb(p) for p in paths]


def _cost_row(model_id: str, seconds: float, n_images: int, files) -> dict:
    """One row of ``cost.csv``: time per picture and the files the model loads, named relative
    to the project so the table carries no home folder (S6)."""
    files = [Path(f) for f in files]
    return {
        "model_id": model_id,
        "seconds_per_image": seconds / n_images,
        "n_images": n_images,
        "files": json.dumps([rel_to_root(f) for f in files]),
        "bytes": int(sum(f.stat().st_size for f in files if f.exists())),
    }


def manifest_predictors(
    manifest: dict, models_root: Path | None = None, cache: Path | None = TEST_FEATURES
) -> dict:
    """A predictor for every model the manifest names (classical ones share a test cache)."""
    from .paths import TRAINED
    from .predict import ClassicalPredictor, load_predictor

    root = Path(models_root) if models_root else TRAINED
    out = {}
    for model_id in manifest["models"]:
        if model_id.removesuffix("-common") in ("logreg", "svm", "knn", "dtree", "mlp"):
            out[model_id] = ClassicalPredictor(model_id, root / "classical", cache_dir=cache)
        else:
            out[model_id] = load_predictor(model_id, root)
    return out


def reproduction_check(manifest: dict, models_root: Path) -> list[str]:
    """For the one-command pipeline: models retrained into ``models_root`` must behave exactly as
    the frozen ones (fingerprints), and the CNN weights must have the frozen SHA-256."""
    from .manifest import fingerprint, fingerprint_items, predict_in_chunks, sha256_file
    from .paths import TRAINED

    items = fingerprint_items()
    problems = []
    preds = manifest_predictors(manifest, models_root, cache=None)
    for model_id, pred in preds.items():
        fp = fingerprint(predict_in_chunks(pred, items))
        if fp != manifest["models"][model_id]["fingerprint"]:
            problems.append(f"{model_id}: retrained model behaves differently")
        if model_id.startswith("cnn"):
            frozen = {f["path"]: f["sha256"] for f in manifest["models"][model_id]["files"]}
            rel = (TRAINED / "cnn" / model_id / "model.safetensors").relative_to(
                TRAINED.parent.parent
            )
            mine = sha256_file(Path(models_root) / "cnn" / model_id / "model.safetensors")
            if frozen.get(rel.as_posix()) != mine:
                problems.append(f"{model_id}: retrained weights have another SHA-256")
    return problems


def baseline_probs(data_dir: Path, relpaths: list[str]) -> dict[str, np.ndarray]:
    """S2's two baselines (D19) refitted on all development images, exactly as S2 built them,
    and applied to ``relpaths``: reference points on test, never candidates (D33)."""
    from .classical.baselines import ATTRIBUTE_COLUMNS, BaselineTrainer

    attr_path = Path(data_dir) / "image_attributes.csv"
    if not attr_path.exists():
        return {}
    dev = dataset.dev_table(data_dir)
    attrs = pd.read_csv(attr_path, keep_default_na=False).set_index("relpath")
    y = np.array([CLASSES.index(c) for c in dev["label"]])
    groups = dev["group_id"].to_numpy()

    def attr_x(rows: list[str]) -> np.ndarray:
        return attrs.loc[rows, ATTRIBUTE_COLUMNS].astype(str).to_numpy(dtype=object)

    inputs = {
        "majority": (np.zeros((len(dev), 1)), np.zeros((len(relpaths), 1))),
        "attributes": (attr_x(dev["relpath"].tolist()), attr_x(list(relpaths))),
    }
    out = {}
    for which, (x_dev, x_new) in inputs.items():
        trainer = BaselineTrainer(which)
        model = trainer.fit(x_dev, y, groups)
        out[f"baseline-{which}"] = np.asarray(trainer.scores(model, x_new), dtype=np.float64)
    return out


def _degraded_probs(pred, items: pd.DataFrame, images: list) -> np.ndarray:
    """Predictions on D28's s160q70 versions of the same pictures."""
    from .features.degrade import degrade

    if hasattr(pred, "degraded"):
        return pred.degraded().predict(items, images)
    return pred.predict(items, [degrade(im, 160, 70) for im in images])


def evaluate_test(
    out: Path,
    data_dir: Path = dataset.DATA,
    predictors: dict | None = None,
    *,
    manifest: dict | None = None,
    verify: bool = True,
    fingerprints: bool = True,
    rerun_reason: str | None = None,
    log: Path = dataset.ACCESS_LOG,
    figures: bool = True,
    purpose: str = PURPOSE,
    models_root: Path | None = None,
    test_cache: Path | None = TEST_FEATURES,
) -> dict:
    out, data_dir = Path(out), Path(data_dir)
    tdir = out / "test"
    if (tdir / "predictions.csv").exists() and not rerun_reason:
        raise SystemExit(
            "the test set was already evaluated; a rerun needs --rerun-reason (it is logged)"
        )
    if os.environ.get(dataset.UNLOCK_ENV) != "1":
        raise PermissionError(f"the test set is locked; set {dataset.UNLOCK_ENV}=1 to evaluate it")
    if verify:
        from .manifest import MANIFEST, verify_manifest

        if manifest is None:
            import yaml

            manifest = yaml.safe_load(MANIFEST.read_text(encoding="utf-8"))
        problems = verify_manifest(manifest, fingerprints=fingerprints)
        if problems:
            raise SystemExit(
                "manifest check failed, test set not read: " + "; ".join(problems[:10])
            )
    purpose = purpose + (f" (rerun: {rerun_reason})" if rerun_reason else "")
    table = dataset.test_table(purpose, data_dir, log)  # the one read of the test set
    images_tbl = dataset.images_table(data_dir)
    if predictors is None:
        predictors = manifest_predictors(manifest or {}, models_root, cache=test_cache)
    items = _items(table, images_tbl)
    images = _load(items["path"])
    labels = np.array([CLASSES.index(c) for c in table["label"]])
    probs, cost, degraded = {}, [], {}
    for model_id, pred in predictors.items():
        # Timed from decoded pictures, each model computing its own features: with the shared
        # test cache, every S2 model after the first would read the DINOv3 features for free.
        timed = pred.uncached() if hasattr(pred, "uncached") else pred
        t0 = time.perf_counter()
        probs[model_id] = np.asarray(timed.predict(items, images), dtype=np.float64)
        seconds = time.perf_counter() - t0
        cost.append(_cost_row(model_id, seconds, len(images), pred.files()))
    probs = with_seed_mean(probs)
    tdir.mkdir(parents=True, exist_ok=True)
    frames = [
        store.predictions_frame(m, items["relpath"], labels, cv.single_run(p), CLASSES)
        for m, p in probs.items()
    ]
    store.write_predictions(pd.concat(frames, ignore_index=True), tdir / "predictions.csv")
    pd.DataFrame(cost).to_csv(tdir / "cost.csv", index=False)
    baselines = baseline_probs(data_dir, items["relpath"].tolist())
    if baselines:
        store.write_predictions(
            pd.concat(
                [
                    store.predictions_frame(m, items["relpath"], labels, cv.single_run(p), CLASSES)
                    for m, p in baselines.items()
                ],
                ignore_index=True,
            ),
            tdir / "predictions_baselines.csv",
        )
    extra = _extra_views(data_dir, images_tbl, predictors, tdir)
    for model_id, pred in predictors.items():
        degraded[model_id] = _degraded_probs(pred, items, images)
    degraded = with_seed_mean(degraded)
    deg_frames = [
        store.predictions_frame(m, items["relpath"], labels, cv.single_run(p), CLASSES)
        for m, p in degraded.items()
    ]
    store.write_predictions(
        pd.concat(deg_frames, ignore_index=True), tdir / "predictions_degraded.csv"
    )
    summary = analyse(tdir, table, labels, probs, degraded, extra, data_dir, baselines)
    _error_gallery(out, tdir, table, images, labels, probs, predictors, draw=figures)
    if figures:
        from .viz.compare_figures import make_test_figures

        make_test_figures(out, data_dir)
    return summary


def _extra_views(data_dir: Path, images_tbl: pd.DataFrame, predictors: dict, tdir: Path) -> dict:
    """Predictions for the test-side copies and the excluded files (original folder labels)."""
    from .paths import RAW_IMAGES

    kept = images_tbl[images_tbl["status"] == "kept"].set_index("relpath")
    if "copy_of" not in images_tbl or kept.empty:
        return {}
    copies = images_tbl[images_tbl["status"] == "copy"]
    copies = copies[copies["copy_of"].map(kept["split"]) == "test"]
    excluded = images_tbl[images_tbl["status"] == "excluded"]
    out = {}
    for name, rows in (("copies", copies), ("excluded", excluded)):
        if rows.empty:
            continue
        items = pd.DataFrame(
            {
                "relpath": rows["relpath"].tolist(),
                "path": [str(RAW_IMAGES / r) for r in rows["relpath"]],
                "sha256": rows["sha256"].tolist(),
            }
        )
        imgs = _load(items["path"])
        labels = np.array([CLASSES.index(c) for c in rows["original_label"]])
        probs = with_seed_mean(
            {m: np.asarray(p.predict(items, imgs), dtype=np.float64) for m, p in predictors.items()}
        )
        frames = [
            store.predictions_frame(m, items["relpath"], labels, cv.single_run(p), CLASSES)
            for m, p in probs.items()
        ]
        store.write_predictions(
            pd.concat(frames, ignore_index=True), tdir / f"predictions_{name}.csv"
        )
        out[name] = {"labels": labels, "probs": probs, "rows": rows}
    return out


def _acc(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean(p.argmax(axis=1) == y))


def analyse(
    tdir: Path,
    table,
    labels,
    probs: dict,
    degraded: dict,
    extra: dict,
    data_dir: Path,
    baselines: dict | None = None,
) -> dict:
    """Every comparison of D33, written next to the predictions. The baselines get the metric,
    per-class and confusion tables only; every comparison is between the frozen models."""
    groups = table["group_id"].to_numpy()
    summaries = {}
    rows, per_class, conf = [], [], []
    for m, p in {**probs, **(baselines or {})}.items():
        s = store.summarize(cv.single_run(p), labels, groups, CLASSES, 2000, 20261215)
        summaries[m] = s
        met = s["metrics"]
        rows.append(
            {
                "model_id": m,
                **{f"{k}": met[k]["mean"] for k in ("accuracy", "balanced_accuracy", "macro_f1")},
                **{
                    f"{k}_ci_low": met[k]["ci95"][0]
                    for k in ("accuracy", "balanced_accuracy", "macro_f1")
                },
                **{
                    f"{k}_ci_high": met[k]["ci95"][1]
                    for k in ("accuracy", "balanced_accuracy", "macro_f1")
                },
                "n_correct": int((p.argmax(axis=1) == labels).sum()),
                "n_images": int(len(labels)),
                "log_loss": met.get("log_loss", {}).get("mean"),
                "brier": met.get("brier", {}).get("mean"),
            }
        )
        cm = metrics.confusion_matrix(labels, p.argmax(axis=1), len(CLASSES))
        for c, name in enumerate(CLASSES):
            per_class.append(
                {
                    "model_id": m,
                    "class": name,
                    **{k: s["per_class"][k][c] for k in ("precision", "recall", "f1", "support")},
                }
            )
            for q, qname in enumerate(CLASSES):
                conf.append({"model_id": m, "true": name, "pred": qname, "count": int(cm[c, q])})
    (tdir / "metrics.json").write_text(json.dumps(summaries, indent=1) + "\n", "utf-8")
    pd.DataFrame(rows).to_csv(tdir / "metrics_summary.csv", index=False)
    pd.DataFrame(per_class).to_csv(tdir / "per_class.csv", index=False)
    pd.DataFrame(conf).to_csv(tdir / "confusion.csv", index=False)
    _mcnemar(tdir, labels, probs)
    _robustness(tdir, labels, probs, degraded)
    _original_labels(tdir, table, labels, probs, extra)
    _errors(tdir, table, labels, probs, data_dir)
    _shortcuts(tdir, table, labels, probs, groups, data_dir)
    return {r["model_id"]: {"accuracy": r["accuracy"], "n_images": r["n_images"]} for r in rows}


def _default_model(probs: dict) -> str:
    from .predict import default_model_id

    try:
        m = default_model_id()
    except SystemExit:
        return next(iter(probs))
    return m if m in probs else next(iter(probs))


def _mcnemar(tdir: Path, labels, probs: dict) -> None:
    names = list(probs)
    correct = {m: probs[m].argmax(axis=1) == labels for m in names}
    ref = _default_model(probs)
    pairs = []
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            r = metrics.mcnemar_exact(correct[a], correct[b])
            pairs.append({"model_a": a, "model_b": b, **r, "vs_default": ref in (a, b)})
    df = pd.DataFrame(pairs)
    if df.empty:
        df.to_csv(tdir / "mcnemar.csv", index=False)
        return
    df["p_holm_all"] = metrics.holm(df["p"].tolist())
    df["p_holm_vs_default"] = np.nan
    mask = df["vs_default"]
    if mask.any():
        df.loc[mask, "p_holm_vs_default"] = metrics.holm(df.loc[mask, "p"].tolist())
    df.to_csv(tdir / "mcnemar.csv", index=False)


def _robustness(tdir: Path, labels, probs: dict, degraded: dict) -> None:
    rows = []
    other = labels != ELEC
    for m in probs:
        for cond, p in (("normal", probs[m]), ("degraded_s160q70", degraded.get(m))):
            if p is None:
                continue
            pred = p.argmax(axis=1)
            rows.append(
                {
                    "model_id": m,
                    "condition": cond,
                    "accuracy": _acc(p, labels),
                    "balanced_accuracy": metrics.balanced_accuracy(labels, pred, len(CLASSES)),
                    "false_electrical_rate": float(np.mean(pred[other] == ELEC)),
                }
            )
    pd.DataFrame(rows).to_csv(tdir / "robustness.csv", index=False)


def _original_labels(tdir: Path, table, labels, probs: dict, extra: dict) -> None:
    rows = []
    for m, p in probs.items():
        row = {"model_id": m, "test_final_labels": _acc(p, labels)}
        if "original_label" in table:
            orig = np.array([CLASSES.index(c) for c in table["original_label"]])
            row["test_original_labels"] = _acc(p, orig)
        for name in ("copies", "excluded"):
            if name in extra:
                row[f"{name}_n"] = int(len(extra[name]["labels"]))
                row[f"{name}_original_labels"] = _acc(
                    extra[name]["probs"][m], extra[name]["labels"]
                )
        rows.append(row)
    pd.DataFrame(rows).to_csv(tdir / "original_labels.csv", index=False)


def _errors(tdir: Path, table, labels, probs: dict, data_dir: Path) -> None:
    preds = {m: p.argmax(axis=1) for m, p in probs.items()}
    wrong_any = np.zeros(len(labels), dtype=bool)
    for m in preds:
        wrong_any |= preds[m] != labels
    images = dataset.images_table(data_dir).set_index("relpath")
    rows = []
    for i in np.flatnonzero(wrong_any):
        rel = table["relpath"].iloc[i]
        row = {
            "relpath": rel,
            "content_id": images.at[rel, "content_id"] if rel in images.index else "",
            "label": CLASSES[labels[i]],
            "framing": table["framing"].iloc[i] if "framing" in table else "",
            "flags": table["flags"].iloc[i] if "flags" in table else "",
            "n_models_wrong": int(sum(preds[m][i] != labels[i] for m in preds)),
        }
        for m in preds:
            row[f"{m}_pred"] = CLASSES[preds[m][i]]
            row[f"{m}_p"] = float(probs[m][i].max())
        rows.append(row)
    pd.DataFrame(rows).to_csv(tdir / "errors.csv", index=False)


def _shortcuts(tdir: Path, table, labels, probs: dict, groups, data_dir: Path) -> None:
    from .evaluation import shortcuts

    lift_path = Path(data_dir) / "shortcut_by_class.csv"
    attr_path = Path(data_dir) / "image_attributes.csv"
    if not (lift_path.exists() and attr_path.exists()):
        return
    lift = pd.read_csv(lift_path, keep_default_na=False)
    links = shortcuts.strong_links(lift, 2.0, 5)
    attrs = pd.read_csv(attr_path, keep_default_na=False).set_index("relpath").loc[table["relpath"]]
    attrs = attrs.reset_index()
    tables, smalls = [], []
    for m, p in probs.items():
        t, small = shortcuts.link_table(
            p.argmax(axis=1),
            labels,
            attrs,
            links,
            CLASSES,
            groups,
            table["relpath"],
            5,
            1000,
            20261215,
        )
        tables.append(t.assign(model_id=m))
        if len(small):
            smalls.append(small.assign(model_id=m))
    pd.concat(tables, ignore_index=True).to_csv(tdir / "shortcut_links.csv", index=False)
    if smalls:
        pd.concat(smalls, ignore_index=True).to_csv(tdir / "shortcut_small_cells.csv", index=False)


SINGLE = ("logreg", "svm", "knn", "dtree", "mlp", "cnn")


def _error_gallery(out, tdir, table, images, labels, probs, predictors, draw=True) -> None:
    """Every test image a single model gets wrong, with the final CNN's Grad-CAM for its predicted
    and its true class (from the images already in memory: no further read of the test set)."""
    from .cnn.explain import gradcam_maps

    cnn = predictors.get("cnn")
    if cnn is None or not hasattr(cnn, "model"):
        return
    singles = [m for m in SINGLE if m in probs]
    wrong = np.zeros(len(labels), dtype=bool)
    for m in singles:
        wrong |= probs[m].argmax(axis=1) != labels
    idx = np.flatnonzero(wrong)
    view = cnn.views[0]
    maps, rows = [], []
    for i in idx:
        pred = int(probs["cnn"][i].argmax())
        maps.append(
            gradcam_maps(
                cnn.model,
                cnn.meta["backbone"],
                images[i],
                cnn.size,
                cnn.data_cfg,
                [view],
                [pred, int(labels[i])],
            )[0]
        )
        rows.append(table["relpath"].iloc[i])
    np.savez(
        tdir / "gradcam_errors.npz",
        relpaths=np.array(rows, dtype=str),
        maps=np.stack(maps) if maps else np.zeros((0, 2, 56, 56), np.float16),
        view=view.name,
    )
    if not draw or not len(idx):
        return
    default = next((m for m in ("ens-cnn-mlp", "ens-cnn-mlp-logreg") if m in probs), "cnn")
    try:
        from .predict import default_model_id

        default = default_model_id() if default_model_id() in probs else default
    except SystemExit:
        pass
    tiles = []
    for k, i in enumerate(idx):
        n_wrong = sum(int(probs[m][i].argmax() != labels[i]) for m in singles)
        header = _error_header(
            Path(table["relpath"].iloc[i]).name,
            CLASSES[labels[i]],
            (n_wrong, len(singles)),
            (default, CLASSES[int(probs[default][i].argmax())]),
            CLASSES[int(probs["cnn"][i].argmax())],
            view.name,
        )
        tiles.append(_error_tile(images[i], maps[k], view.name, header))
    _save_error_sheets(tiles, Path(out) / "figures" / "test")


def centre_square_box(w: int, h: int) -> tuple[int, int, int, int]:
    """(left, top, right, bottom) of the centred square of the short side: the part of a picture
    the CNN's centre views score (``image_to_tensor`` in centre mode crops it after resizing)."""
    side = min(w, h)
    left, top = (w - side) // 2, (h - side) // 2
    return left, top, left + side, top + side


def _error_header(name, label, wrong, default, cnn_pred, view: str) -> str:
    region = "centre square" if view.startswith("centre") else "whole picture"
    return (
        f"{name}  true {label}  ({wrong[0]}/{wrong[1]} single models wrong)\n"
        f"{default[0]}: {default[1]}   CNN: {cnn_pred}\n"
        f"maps: CNN predicted | true class, over the {region} the CNN scored (outlined)"
    )


def _error_tile(img, maps, view: str, header: str, side: int = 220):
    """One gallery tile: the whole picture squashed with the scored region outlined, then the
    final CNN's Grad-CAM for its predicted and the true class over that region only. (S4 fix:
    the maps of a centre view were stretched over the whole picture.)"""
    from PIL import Image, ImageDraw

    from .viz.cnn_figures import _overlay_cam

    rgb = img.convert("RGB")
    w, h = rgb.size
    box = centre_square_box(w, h) if view.startswith("centre") else (0, 0, w, h)
    region = rgb.crop(box)
    tile = Image.new("RGB", (3 * side + 8, side + 44), "white")
    tile.paste(rgb.resize((side, side)), (0, 44))
    draw = ImageDraw.Draw(tile)
    x0, x1 = round(box[0] * side / w), round(box[2] * side / w) - 1
    y0, y1 = 44 + round(box[1] * side / h), 44 + round(box[3] * side / h) - 1
    draw.rectangle((x0, y0, x1, y1), outline="black", width=1)
    draw.rectangle((x0 + 1, y0 + 1, x1 - 1, y1 - 1), outline="white", width=1)
    for k in range(2):
        cam = np.asarray(maps[k], dtype=np.float32)
        if "-flip" in view:  # a mirrored view's map is in mirrored coordinates
            cam = cam[:, ::-1]
        tile.paste(_overlay_cam(region, cam, side), ((k + 1) * (side + 4), 44))
    draw.text((3, 2), header, fill="black")
    return tile


def _save_error_sheets(tiles, fig_dir: Path, side: int = 220) -> list[Path]:
    from PIL import Image

    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    tw, th = 3 * side + 8, side + 44
    paths = []
    for page in range(0, len(tiles), 8):
        part = tiles[page : page + 8]
        sheet = Image.new("RGB", (2 * (tw + 8), ((len(part) + 1) // 2) * (th + 4)), "white")
        for j, t in enumerate(part):
            sheet.paste(t, ((j % 2) * (tw + 8), (j // 2) * (th + 4)))
        paths.append(fig_dir / f"test_errors_{page // 8 + 1}.png")
        sheet.save(paths[-1])
    return paths


def redraw_error_gallery(
    tdir: Path, fig_dir: Path, default_model: str, raw_dir: Path | None = None, side: int = 220
) -> list[Path]:
    """Redraw ``test_errors_*.png`` from what the one-time evaluation saved (``gradcam_errors.npz``
    and ``errors.csv``) and the pictures read by path, as ``error_review_sheets`` does: no model
    is loaded and nothing is scored."""
    from .data.image_io import load_rgb
    from .paths import RAW_IMAGES

    raw = Path(raw_dir) if raw_dir else RAW_IMAGES
    z = np.load(Path(tdir) / "gradcam_errors.npz")
    view = str(z["view"])
    e = pd.read_csv(Path(tdir) / "errors.csv", keep_default_na=False).set_index("relpath")
    singles = [m for m in SINGLE if f"{m}_pred" in e.columns]
    tiles = []
    for rel, maps in zip([str(r) for r in z["relpaths"]], z["maps"], strict=True):
        r = e.loc[rel]
        header = _error_header(
            Path(rel).name,
            r["label"],
            (sum(int(r[f"{m}_pred"] != r["label"]) for m in singles), len(singles)),
            (default_model, r[f"{default_model}_pred"]),
            r["cnn_pred"],
            view,
        )
        tiles.append(_error_tile(load_rgb(raw / rel), maps, view, header, side))
    return _save_error_sheets(tiles, Path(fig_dir), side)


# --- causes of the test errors (D33: codes fixed before the test set was read) ----------------

# One code per wrong image: the first one in this order that explains the error, judged from the
# full-resolution picture, S1's tags and the CNN's Grad-CAM for the predicted and true class.
# Written down before the test set was read (D40); test labels are never changed.
ERROR_CAUSE_RULES = {
    "label_debatable": "by S1's labelling rules the predicted class is as defensible as the label",
    "multi_condition": "a second condition is visible besides the label, and the model names it",
    "dust_boundary": "a light, patchy or partial film where Clean and Dusty can both be argued",
    "closeup_framing": "a cell-level close-up of another class predicted from its framing "
    "(usually Electrical-damage), not from the visible condition",
    "overlay": "a watermark, caption, logo, drawn mark or screen element covers or competes with "
    "the condition, and the error or the map points at it",
    "view_scale": "the condition fills a tiny part of the frame (wide, distant or aerial view) or "
    "is seen from an unusual side",
    "low_quality": "too small, blurred, compressed, dark or overexposed to show the condition",
    "look_alike": "the visible condition looks like the predicted class (burn vs dropping, frost "
    "vs dust, glare vs damage)",
    "unclear": "none of the above explains the error",
}
ERROR_CAUSES = tuple(ERROR_CAUSE_RULES)
ERROR_REVIEW_CSV = CONFIGS / "models" / "test_error_review.csv"


def error_causes(review_csv: Path, tdir: Path, default_model: str) -> pd.DataFrame:
    """The by-eye cause of every image in ``<tdir>/errors.csv`` (one registered code each),
    joined with the errors and counted per cause; test labels are never changed (D33)."""
    errors = pd.read_csv(Path(tdir) / "errors.csv", keep_default_na=False)
    review = pd.read_csv(review_csv, dtype=str, keep_default_na=False)
    unknown = sorted(set(review["cause"]) - set(ERROR_CAUSES))
    if unknown:
        raise ValueError(f"unknown error causes: {unknown}")
    want, have = set(errors["relpath"]), list(review["relpath"])
    dup = sorted({r for r in have if have.count(r) > 1})
    missing, extra = sorted(want - set(have)), sorted(set(have) - want)
    if dup or missing or extra:
        raise ValueError(f"error review: duplicated {dup}, missing {missing}, extra {extra}")
    out = errors.merge(review, on="relpath", how="left", validate="one_to_one")
    out["default_wrong"] = out[f"{default_model}_pred"] != out["label"]
    out.to_csv(Path(tdir) / "error_causes.csv", index=False)
    summary = (
        out.groupby("cause", sort=False)
        .agg(
            images=("relpath", "size"),
            default_wrong=("default_wrong", "sum"),
            content_ids=("content_id", lambda s: " ".join(s)),
        )
        .reindex([c for c in ERROR_CAUSES if c in set(out["cause"])])
        .reset_index()
    )
    summary.to_csv(Path(tdir) / "error_causes_summary.csv", index=False)
    return out


REVIEW_MODELS = (  # (model id, short name) on the review sheets
    ("ens-cnn-mlp", "DEF"),
    ("cnn", "CNN"),
    ("mlp", "MLP"),
    ("svm", "SVM"),
    ("logreg", "LR"),
    ("knn", "kNN"),
    ("dtree", "DT"),
)


def error_review_sheets(
    tdir: Path, sheet_dir: Path, default_model: str, raw_dir: Path | None = None, side: int = 680
) -> list[Path]:
    """Sheets of every picture in ``<tdir>/errors.csv`` for the by-eye cause review (D42): the
    picture at up to ``side`` px with its label, S1's tags and the main models' predictions, the
    default model's errors first, four to a sheet. The pictures are read by path after the
    one-time evaluation; nothing is scored. ``order.csv`` lists the sheet order."""
    from PIL import Image, ImageDraw

    from .data.image_io import load_rgb
    from .paths import RAW_IMAGES

    raw = Path(raw_dir) if raw_dir else RAW_IMAGES
    e = pd.read_csv(Path(tdir) / "errors.csv", keep_default_na=False)
    e["default_wrong"] = e[f"{default_model}_pred"] != e["label"]
    e = e.sort_values(
        ["default_wrong", "n_models_wrong", "content_id"], ascending=[False, False, True]
    ).reset_index(drop=True)
    short = dict(zip(CLASSES, ("Bird", "Clean", "Dusty", "Elec", "Phys", "Snow"), strict=True))
    head = 58
    tiles = []
    for r in e.to_dict("records"):
        img = load_rgb(raw / r["relpath"]).convert("RGB")
        img.thumbnail((side, side))
        tile = Image.new("RGB", (side, side + head), "white")
        tile.paste(img, ((side - img.width) // 2, head + (side - img.height) // 2))
        preds = "  ".join(
            f"{name}:{short[r[f'{m}_pred']]}" for m, name in REVIEW_MODELS if f"{m}_pred" in r
        )
        text = (
            f"{r['content_id']}  TRUE {r['label']}  [{r['framing']}; {r['flags'] or '-'}]  "
            f"{r['n_models_wrong']} models wrong\n{preds}   ({r['relpath']})"
        )
        ImageDraw.Draw(tile).text((4, 4), text, fill="black")
        tiles.append(tile)
    sheet_dir = Path(sheet_dir)
    sheet_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for k in range(0, len(tiles), 4):
        sheet = Image.new("RGB", (2 * side + 10, 2 * (side + head) + 10), "white")
        for j, t in enumerate(tiles[k : k + 4]):
            sheet.paste(t, ((j % 2) * (side + 10), (j // 2) * (side + head + 10)))
        paths.append(sheet_dir / f"errors_{k // 4 + 1:02d}.png")
        sheet.save(paths[-1])
    cols = ["content_id", "relpath", "label", "framing", "flags", "n_models_wrong"]
    e[[*cols, "default_wrong"]].to_csv(sheet_dir / "order.csv", index=False)
    return paths
