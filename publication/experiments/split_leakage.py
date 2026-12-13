"""Supplementary analysis: file-level versus grouped splits (pre-registered in
split_leakage_plan.md beside this script; decision D64).

Development files only: the 521 kept development images and the 171 copy files whose kept
representative is a development image. No test image is read, no frozen artefact is written,
and nothing is selected from the results. Outputs go to ``results/publication/``.

Protocols (5 repeats x 5 folds, OOF accuracy pooled per repeat):
- K: kept images with the frozen folds; must reproduce each frozen model's evidence exactly.
- G: all 692 files, each copy in the fold of its representative (duplicate-aware).
- F: all 692 files, StratifiedKFold over files (duplicates may cross folds).

Run: ``uv run --no-sync python publication/experiments/split_leakage.py [--n-jobs 4]``
"""

from __future__ import annotations

from solar_fault_classification import runtime

runtime.pin_math_threads()  # before numpy: bit-identical numerics
runtime.set_offline()
runtime.set_cache_dirs()

import argparse  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from solar_fault_classification.classical import freeze as frz  # noqa: E402
from solar_fault_classification.classical.data import load_dev  # noqa: E402
from solar_fault_classification.classical.factory import ClassicalTrainer  # noqa: E402
from solar_fault_classification.evaluation import cv  # noqa: E402
from solar_fault_classification.features import catalog  # noqa: E402
from solar_fault_classification.features.catalog import FeatureSpec  # noqa: E402
from solar_fault_classification.paths import (  # noqa: E402
    CLASSES,
    PROJECT_ROOT,
    RAW_IMAGES,
    RESULTS,
)

OUT = RESULTS / "publication"
CACHE = PROJECT_ROOT / "data" / "interim" / "publication" / "features"
SEED = 20261215  # configs/models/search.yaml `seed` (= runtime.MAIN_SEED)
FILE_SEED = 20261216  # file-level folds: StratifiedKFold(random_state=FILE_SEED + repeat)
N_SIM = 1000  # random 80/20 file-level splits for the model-free count
VAL_SHARE = 0.2
MODELS = ("logreg", "svm", "knn", "dtree", "mlp")
HARNESS_ROWS = 5  # kept images recomputed in the separate cache (must match bit for bit)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def representative(images: pd.DataFrame, relpath: str) -> str:
    """Follow ``copy_of`` to the kept file a copy stands for."""
    seen: set[str] = set()
    while images.at[relpath, "status"] == "copy":
        if relpath in seen:
            raise RuntimeError(f"copy_of cycle at {relpath}")
        seen.add(relpath)
        relpath = images.at[relpath, "copy_of"]
    return relpath


def file_folds(y: np.ndarray, repeats: int) -> np.ndarray:
    from sklearn.model_selection import StratifiedKFold

    folds = np.empty((repeats, len(y)), dtype=np.int64)
    for r in range(repeats):
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=FILE_SEED + r)
        for k, (_, va) in enumerate(skf.split(np.zeros(len(y)), y)):
            folds[r, va] = k
    return folds


def relative_in_train(rep: np.ndarray, folds: np.ndarray) -> np.ndarray:
    """(repeats, files): does another file of the same photograph sit in a training fold?"""
    out = np.zeros(folds.shape, dtype=bool)
    for r in range(folds.shape[0]):
        for i in range(folds.shape[1]):
            same = rep == rep[i]
            same[i] = False
            out[r, i] = bool(np.any(folds[r, same] != folds[r, i]))
    return out


def simulate_counts(images: pd.DataFrame) -> pd.DataFrame:
    """Model-free: random 80/20 file-level splits of all raw files (as `validation_split=0.2`)."""
    rel = images.index.to_list()
    photo, scene = [], []
    for r in rel:
        st = images.at[r, "status"]
        if st == "excluded":
            photo.append(r)
            scene.append(r)
            continue
        rep = representative(images, r)
        photo.append(rep)
        scene.append(images.at[rep, "group_id"] or rep)
    photo_a = pd.factorize(pd.Series(photo))[0]
    scene_a = pd.factorize(pd.Series(scene))[0]
    n = len(rel)
    n_val = int(VAL_SHARE * n)
    rows = []
    for s in range(N_SIM):
        perm = np.random.default_rng(s).permutation(n)
        val, train = perm[n - n_val :], perm[: n - n_val]
        train_photo = set(photo_a[train].tolist())
        train_scene = set(scene_a[train].tolist())
        rows.append(
            {
                "seed": s,
                "n_files": n,
                "n_val": n_val,
                "val_with_same_photo_in_train": int(sum(p in train_photo for p in photo_a[val])),
                "val_with_same_group_in_train": int(sum(g in train_scene for g in scene_a[val])),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--n-jobs", type=int, default=4)
    args = ap.parse_args()
    t_start = time.time()
    OUT.mkdir(parents=True, exist_ok=True)

    images = pd.read_csv(RESULTS / "data" / "images.csv", dtype=str, keep_default_na=False)
    images = images.set_index("relpath")
    dev = load_dev()
    dev_index = {r: i for i, r in enumerate(dev.relpaths)}

    # copies whose representative is a development image (test-side copies are never touched)
    copies = []
    for r in images.index[images["status"] == "copy"]:
        rep = representative(images, r)
        if rep in dev_index:
            copies.append((r, rep))
    log(f"{len(copies)} development copy files")
    if images.loc[[c for c, _ in copies], "split"].ne("").any():
        raise RuntimeError("a copy file carries its own split; the design assumes none does")

    frozen = frz.read_frozen()
    keys = {e["feature_key"] for e in frozen.values()}
    if len(keys) != 1 or set(frozen) != set(MODELS):
        raise RuntimeError(f"expected five frozen models on one feature set, got {keys}")
    spec = FeatureSpec.from_dict(next(iter(frozen.values()))["feature"])

    # kept development images: the main cache must already hold every row (nothing computed)
    cached = catalog._load_cache(spec, catalog.CACHE_DIR)
    stale = [
        r
        for r, s in zip(dev.items["relpath"], dev.items["sha256"], strict=True)
        if cached.get(r, ("",))[0] != s
    ]
    if stale:
        raise RuntimeError(f"{len(stale)} development rows missing from the main feature cache")
    X_kept = catalog.get_features([spec], dev.items, cache_dir=catalog.CACHE_DIR)[spec.key]

    # copies (and a few kept images as a harness check) in the separate cache
    probe = dev.items.iloc[:HARNESS_ROWS]
    copy_items = pd.DataFrame(
        {
            "relpath": [c for c, _ in copies],
            "path": [str(RAW_IMAGES / c) for c, _ in copies],
            "sha256": images.loc[[c for c, _ in copies], "sha256"].to_list(),
        }
    )
    CACHE.mkdir(parents=True, exist_ok=True)
    runtime.seed_everything()
    t0 = time.time()
    feats = catalog.get_features(
        [spec], pd.concat([probe, copy_items], ignore_index=True), cache_dir=CACHE, progress=True
    )[spec.key]
    t_feat = time.time() - t0
    if not np.array_equal(feats[:HARNESS_ROWS], X_kept[:HARNESS_ROWS]):
        raise RuntimeError("harness: recomputed kept-image features differ from the main cache")
    log(f"features: {len(copy_items)} copies in {t_feat:.0f} s; harness rows bit-identical")
    X_copy = feats[HARNESS_ROWS:]

    X = np.vstack([X_kept, X_copy])
    y = np.concatenate(
        [dev.labels, [CLASSES.index(images.at[rep, "final_label"]) for _, rep in copies]]
    )
    rep_of = np.array([*dev.relpaths, *[rep for _, rep in copies]])
    rep_idx = np.array([dev_index[r] for r in rep_of])
    groups_g = dev.groups[rep_idx]
    folds_g = dev.folds[:, rep_idx]
    folds_f = file_folds(y, dev.folds.shape[0])
    groups_f = np.array([f"file{i}" for i in range(len(y))])
    rel_f = relative_in_train(rep_of, folds_f)
    rel_g = relative_in_train(rep_of, folds_g)
    if rel_g.any():
        raise RuntimeError("grouped protocol: a copy crossed folds")
    n_kept = dev.n

    summary, relatives = [], []
    t0 = time.time()
    with cv.workers(args.n_jobs) as parallel:
        for model_id in MODELS:
            e = frozen[model_id]
            trainer = ClassicalTrainer(
                {k: v for k, v in e["config"].items() if k != "feature"}, SEED
            )
            runs = {
                "K": (X_kept, dev.labels, dev.groups, dev.folds),
                "G": (X, y, groups_g, folds_g),
                "F": (X, y, groups_f, folds_f),
            }
            for proto, (Xp, yp, gp, fp) in runs.items():
                oof = cv.run_cv(trainer, Xp, yp, gp, fp, parallel=parallel)
                sc = cv.repeat_scores(oof, yp, len(CLASSES))
                acc = float(np.mean(sc["accuracy"]))
                if proto == "K" and acc != e["evidence"]["acc_mean"]:
                    raise RuntimeError(
                        f"harness: {model_id} K accuracy {acc!r} != frozen "
                        f"{e['evidence']['acc_mean']!r}"
                    )
                row = {
                    "model": model_id,
                    "protocol": proto,
                    "n_files": int(len(yp)),
                    "n_copies": int(len(yp) - n_kept),
                    "acc_mean": acc,
                    "acc_sd": float(np.std(sc["accuracy"], ddof=1)),
                    "bacc_mean": float(np.mean(sc["balanced_accuracy"])),
                }
                row |= {f"acc_r{r}": float(a) for r, a in enumerate(sc["accuracy"])}
                summary.append(row)
                if proto in ("G", "F"):
                    rel = rel_f if proto == "F" else rel_g
                    correct = oof.pred == yp[None, :]
                    for name, mask in (("with_relative", rel), ("without_relative", ~rel)):
                        per_rep = [
                            float(correct[r, mask[r]].mean()) if mask[r].any() else float("nan")
                            for r in range(mask.shape[0])
                        ]
                        relatives.append(
                            {
                                "model": model_id,
                                "protocol": proto,
                                "subset": name,
                                "n_per_repeat_mean": float(mask.sum(axis=1).mean()),
                                "acc_mean": float(np.nanmean(per_rep)),
                            }
                        )
                log(f"{model_id} {proto}: acc {acc:.4f}")
    t_fit = time.time() - t0

    sim = simulate_counts(images)
    sim_summary = {
        "n_splits": N_SIM,
        "n_files": int(sim["n_files"].iloc[0]),
        "n_val": int(sim["n_val"].iloc[0]),
        "share_same_photo_mean": float((sim["val_with_same_photo_in_train"] / sim["n_val"]).mean()),
        "share_same_photo_min": float((sim["val_with_same_photo_in_train"] / sim["n_val"]).min()),
        "share_same_photo_max": float((sim["val_with_same_photo_in_train"] / sim["n_val"]).max()),
        "share_same_group_mean": float((sim["val_with_same_group_in_train"] / sim["n_val"]).mean()),
        "share_same_group_min": float((sim["val_with_same_group_in_train"] / sim["n_val"]).min()),
        "share_same_group_max": float((sim["val_with_same_group_in_train"] / sim["n_val"]).max()),
    }

    pd.DataFrame(summary).to_csv(OUT / "split_leakage_summary.csv", index=False)
    pd.DataFrame(relatives).to_csv(OUT / "split_leakage_relatives.csv", index=False)
    sim.to_csv(OUT / "split_leakage_random_splits.csv", index=False)
    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=PROJECT_ROOT
    ).stdout.strip()
    meta = {
        "design": "publication/experiments/split_leakage_plan.md (D64), committed before this run",
        "git_commit": commit,
        "feature_key": spec.key,
        "n_kept_dev": n_kept,
        "n_copy_files": len(copies),
        "n_copy_exact": int((images.loc[[c for c, _ in copies], "dup_type"] == "exact").sum()),
        "n_copy_edited": int((images.loc[[c for c, _ in copies], "dup_type"] == "near").sum()),
        "file_fold_seed": FILE_SEED,
        "model_seed": SEED,
        "f_heldout_with_relative_share": float(rel_f.mean()),
        "harness": "K reproduces every frozen acc_mean exactly; recomputed kept rows identical",
        "feature_seconds": round(t_feat, 1),
        "fit_seconds": round(t_fit, 1),
        "total_seconds": round(time.time() - t_start, 1),
        "random_splits": sim_summary,
        "test_images_read": 0,
    }
    (OUT / "split_leakage.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    log(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
