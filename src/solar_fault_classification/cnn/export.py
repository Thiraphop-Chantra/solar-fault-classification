"""Validation tables of the frozen CNN (S3, Task 5), written to ``<out>/cnn/`` from the search
records alone (no training): metrics, per-class scores, confusion, fold accuracies and OOF
predictions with the frozen TTA views; the TTA comparison; seed variance (with the 3-seed mean);
robustness on degraded views (D28); shortcut links (D27); overlay masking; factor effects of C2."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..evaluation import cv, metrics, shortcuts, store
from ..paths import CLASSES
from . import runner as R
from .train import CNNConfig

ELEC = CLASSES.index("Electrical-damage")


def frozen_entry(plan: dict, store_dir: Path, dev, state: dict, ratio: float) -> dict:
    """The frozen-CNN entry (without dates): C3 winner, TTA by D20, final seeds, evidence."""
    from .search import Search, choose_tta, record_of

    winner, repeats = state["C3"]["winner"], state["C3"]["winner_repeats"]
    cfg = Search(plan, dev, store_dir, store_dir, 1, {}, lambda m: None)._config(winner)
    tta = choose_tta(plan, store_dir, cfg, repeats, dev, ratio)
    rec = record_of(plan, store_dir, cfg, repeats, plan["seed"], dev, variant=tta["views"])
    v3 = record_of(plan, store_dir, cfg, repeats, plan["seed"], dev)
    seeds = plan["stages"]["final"]["seeds"]
    ids = ["cnn"] + [f"cnn-seed{i}" for i in range(1, len(seeds))]
    return {
        "model_id": "cnn",
        "algorithm": "cnn",
        "config": cfg.to_dict(),
        "config_hash": cfg.hash(),
        "eval_variant": {"name": tta["chosen"], "views": tta["views"]},
        "final_seeds": {i: int(s) for i, s in zip(ids, seeds, strict=True)},
        "repeats": repeats,
        "evidence": {
            "acc_mean": rec["acc_mean"],
            "acc_sd": rec["acc_sd"],
            "bacc_mean": rec["bacc_mean"],
            "f1_mean": rec["f1_mean"],
            "compare_variant_acc": v3["acc_mean"],
            "tta": tta,
            "c1": state["C1"]["backbone"],
            "c2_levels": state["C2"]["chosen_levels"],
            "c3": state["C3"]["decision"],
        },
        "code_stamp": R.code_stamp(),
    }


def _oof(store_dir, cfg_hash, seed, repeats, dev, views) -> cv.OOFResult:
    return R.load_oof(store_dir, cfg_hash, seed, repeats, dev, views)


def export_cnn(plan: dict, store_dir: Path, dev, entry: dict, state: dict, out: Path) -> dict:
    out = Path(out) / "cnn"
    out.mkdir(parents=True, exist_ok=True)
    y = np.asarray(dev.labels)
    cfg = CNNConfig.from_dict(entry["config"])
    h, seed, repeats = cfg.hash(), int(plan["seed"]), entry["repeats"]
    views = entry["eval_variant"]["views"]
    oof = _oof(store_dir, h, seed, repeats, dev, views)
    s = store.summarize(oof, y, dev.groups, CLASSES, 2000, seed)
    met = s["metrics"]
    pd.DataFrame(
        [
            {
                "model_id": "cnn",
                "variant": entry["eval_variant"]["name"],
                "repeats": json.dumps(repeats),
                **{
                    f"{k}_mean": met[k]["mean"]
                    for k in ("accuracy", "balanced_accuracy", "macro_f1")
                },
                **{
                    f"{k}_ci_low": met[k]["ci95"][0]
                    for k in ("accuracy", "balanced_accuracy", "macro_f1")
                },
                **{
                    f"{k}_ci_high": met[k]["ci95"][1]
                    for k in ("accuracy", "balanced_accuracy", "macro_f1")
                },
                "accuracy_sd_repeats": met["accuracy"]["sd_repeats"],
                "accuracy_sd_folds": met["accuracy"]["sd_folds"],
                "log_loss_mean": met["log_loss"]["mean"],
                "brier_mean": met["brier"]["mean"],
                "train_accuracy_mean": s["train_accuracy_mean"],
            }
        ]
    ).to_csv(out / "metrics_summary.csv", index=False)
    (out / "metrics.json").write_text(json.dumps(s, indent=1) + "\n", "utf-8")
    pd.DataFrame(
        [
            {
                "class": c,
                **{k: s["per_class"][k][i] for k in ("precision", "recall", "f1", "support")},
            }
            for i, c in enumerate(CLASSES)
        ]
    ).to_csv(out / "per_class.csv", index=False)
    pd.DataFrame(
        [
            {"true": c, "pred": p, "mean_count": s["confusion_mean"][i][j]}
            for i, c in enumerate(CLASSES)
            for j, p in enumerate(CLASSES)
        ]
    ).to_csv(out / "confusion.csv", index=False)
    folds = []
    k = 0
    for r, rep in enumerate(oof.repeats):
        for f in np.unique(oof.folds[r]):
            folds.append(
                {"repeat": rep, "fold": int(f), "accuracy": met["accuracy"]["per_fold"][k]}
            )
            k += 1
    pd.DataFrame(folds).to_csv(out / "fold_metrics.csv", index=False)
    store.write_predictions(
        store.predictions_frame("cnn", dev.relpaths, y, oof, CLASSES), out / "oof_predictions.csv"
    )
    tta = entry["evidence"]["tta"]
    pd.DataFrame(
        [
            {
                "variant": v,
                "views": " + ".join(plan["variants"][v]),
                "accuracy": tta["acc"][v],
                "balanced_accuracy": tta["bacc"][v],
                "chosen": v == tta["chosen"],
            }
            for v in plan["variants"]
        ]
    ).to_csv(out / "tta.csv", index=False)
    _seeds(plan, store_dir, dev, entry, state, out)
    _robustness(plan, store_dir, dev, h, seed, repeats, views, out)
    _shortcuts(dev, oof, out)
    _overlay(store_dir, dev, h, seed, repeats, views, out)
    _factors(state, out)
    return {
        "accuracy": met["accuracy"]["mean"],
        "balanced_accuracy": met["balanced_accuracy"]["mean"],
    }


def _seeds(plan, store_dir, dev, entry, state, out: Path) -> None:
    y = np.asarray(dev.labels)
    h, views = entry["config_hash"], entry["eval_variant"]["views"]
    reps = plan["stages"]["seeds"]["repeats"]
    seeds = [int(plan["seed"]), *[int(s) for s in plan["stages"]["seeds"]["base_seeds"]]]
    rows, probs = [], []
    for s in seeds:
        o = _oof(store_dir, h, s, reps, dev, views)
        probs.append(o.scores)
        rs = cv.repeat_scores(o, y, len(CLASSES))
        rows.append(
            {
                "model": f"seed {s}",
                "base_seed": s,
                "repeats": json.dumps(reps),
                "accuracy": float(np.mean(rs["accuracy"])),
                "balanced_accuracy": float(np.mean(rs["balanced_accuracy"])),
            }
        )
    mean = cv.OOFResult(
        np.mean(probs, axis=0),
        np.asarray(dev.folds)[reps],
        "proba",
        np.full((len(reps), 5), np.nan),
        np.full((len(reps), 5), np.nan),
        0,
        tuple(reps),
    )
    rs = cv.repeat_scores(mean, y, len(CLASSES))
    rows.append(
        {
            "model": "cnn-x3 (mean of the 3 seeds)",
            "base_seed": -1,
            "repeats": json.dumps(reps),
            "accuracy": float(np.mean(rs["accuracy"])),
            "balanced_accuracy": float(np.mean(rs["balanced_accuracy"])),
        }
    )
    main = _oof(store_dir, h, int(plan["seed"]), entry["repeats"], dev, views)
    for r, rep in enumerate(main.repeats):
        acc = float(np.mean(main.pred[r] == y))
        rows.append(
            {
                "model": f"repeat {rep} (main seed)",
                "base_seed": int(plan["seed"]),
                "repeats": json.dumps([rep]),
                "accuracy": acc,
                "balanced_accuracy": metrics.balanced_accuracy(y, main.pred[r], len(CLASSES)),
            }
        )
    pd.DataFrame(rows).to_csv(out / "seeds.csv", index=False)


def _robustness(plan, store_dir, dev, h, seed, repeats, views, out: Path) -> None:
    if "degraded_variant" not in plan:
        return
    y = np.asarray(dev.labels)
    rows = []
    for cond, v in (("normal", views), ("degraded_s160q70", plan["degraded_variant"])):
        o = _oof(store_dir, h, seed, repeats, dev, v)
        rows.append(
            {
                "condition": cond,
                "views": " + ".join(v),
                "accuracy_mean": float(np.mean(cv.repeat_scores(o, y, len(CLASSES))["accuracy"])),
                "false_electrical_rate": float(np.mean(o.pred[:, y != ELEC] == ELEC)),
                "pred_electrical_share": float(np.mean(o.pred == ELEC)),
            }
        )
    pd.DataFrame(rows).to_csv(out / "robustness.csv", index=False)


def _shortcuts(dev, oof: cv.OOFResult, out: Path) -> None:
    from ..paths import RESULTS

    lift_path = RESULTS / "data" / "shortcut_by_class.csv"
    if not lift_path.exists() or "framing" not in dev.attrs:
        return
    links = shortcuts.strong_links(pd.read_csv(lift_path, keep_default_na=False), 2.0, 5)
    table, small = shortcuts.link_table(
        oof.pred,
        np.asarray(dev.labels),
        dev.attrs,
        links,
        CLASSES,
        dev.groups,
        dev.relpaths,
        5,
        1000,
        20261215,
    )
    table.assign(model_id="cnn").to_csv(out / "shortcut_links.csv", index=False)
    if len(small):
        small.assign(model_id="cnn").to_csv(out / "shortcut_small_cells.csv", index=False)


def _overlay(store_dir, dev, h, seed, repeats, views, out: Path) -> None:
    """Probability of the true class with and without the overlay boxes (same views, masked)."""
    pairs = {
        "centre-mask": "centre",
        "centre-flip-mask": "centre-flip",
        "squash-mask": "squash",
        "squash-flip-mask": "squash-flip",
    }
    pos = {r: i for i, r in enumerate(dev.relpaths)}
    rows = []
    for rep in repeats:
        for f in np.unique(dev.folds[rep]):
            rec = R.read_record(store_dir, h, seed, rep, int(f))
            for k, rel in enumerate(rec.mask_relpaths):
                i = rec.relpaths.index(rel)
                y = int(dev.labels[pos[rel]])
                masked = rec.mask_probs[k].mean(axis=0)
                plain = rec.probs[i, [rec.views.index(pairs[v]) for v in rec.mask_views]].mean(
                    axis=0
                )
                rows.append(
                    {
                        "relpath": rel,
                        "content_id": dev.content_ids[pos[rel]],
                        "repeat": rep,
                        "label": CLASSES[y],
                        "p_label_plain": float(plain[y]),
                        "p_label_masked": float(masked[y]),
                        "pred_plain": CLASSES[int(plain.argmax())],
                        "pred_masked": CLASSES[int(masked.argmax())],
                    }
                )
    cols = [
        "relpath",
        "content_id",
        "repeat",
        "label",
        "p_label_plain",
        "p_label_masked",
        "pred_plain",
        "pred_masked",
    ]
    pd.DataFrame(rows, columns=cols).to_csv(out / "overlay_masking.csv", index=False)


def _factors(state: dict, out: Path) -> None:
    path = out / "screening.csv"
    if not path.exists():
        return
    t = pd.read_csv(path, keep_default_na=False)
    c2 = t[t["stage"] == "C2"].copy()
    r0 = c2[c2["label"].str.startswith("R0")]
    if r0.empty:
        return
    base = float(r0["acc_mean"].iloc[0])
    c2["delta_accuracy_vs_r0"] = c2["acc_mean"].astype(float) - base
    # D20 against R0 on the same folds: R0's lead and its corrected SE; tied when lead <= SE
    from .search import load_plan

    ratio = float(load_plan()["test_train_ratio"])
    f0 = np.asarray(json.loads(r0["fold_acc"].iloc[0]), dtype=float)
    leads, ses = [], []
    for fa in c2["fold_acc"]:
        d = f0 - np.asarray(json.loads(fa), dtype=float)
        leads.append(float(d.mean()))
        ses.append(metrics.corrected_se(d, ratio) if d.any() else 0.0)
    c2["r0_lead"], c2["corrected_se"] = leads, ses
    c2["tied_with_r0"] = [lead <= se for lead, se in zip(leads, ses, strict=True)]
    chosen = state.get("C2", {}).get("chosen_levels", {})
    c2["chosen"] = [
        str(chosen.get(f, "")) == str(level) if f else False
        for f, level in zip(c2["factor"], c2["level"], strict=True)
    ]
    c2.to_csv(out / "factors.csv", index=False)


GRADCAM_VERDICTS = (
    "on_condition",  # peak on a visible instance of the labelled condition
    "diffuse_surface",  # spread over panel surfaces (expected for Clean, Dusty, even soiling)
    "cell_texture",  # close-up: cell texture, busbars or frame, not the defect
    "second_condition",  # on another visible condition than the label (multi)
    "animal",  # on a bird or other animal
    "glare",  # on a sun glint or reflection
    "overlay",  # on a watermark, caption, arrow, drawn ring, logo or screen element
    "background",  # on the scene outside the panels (sky, roof, ground, surroundings)
    "unclear",  # none of the above
)


def gradcam_review(
    review_csv: Path, gallery: pd.DataFrame, store_dir: Path, entry: dict, dev, out: Path
) -> pd.DataFrame:
    """Join the by-eye verdict of every Grad-CAM gallery map (``review_csv``, one row per gallery
    image) with the repeat-0 out-of-fold prediction the map was drawn from, and write
    ``<out>/cnn/gradcam_review.csv`` and ``gradcam_review_summary.csv``. Every gallery image
    needs exactly one verdict from ``GRADCAM_VERDICTS``."""
    rev = pd.read_csv(review_csv, dtype=str, keep_default_na=False)
    bad = sorted(set(rev["verdict"]) - set(GRADCAM_VERDICTS))
    if bad:
        raise ValueError(f"unknown Grad-CAM verdicts: {bad}")
    dup = rev["content_id"][rev["content_id"].duplicated()].tolist()
    missing = sorted(set(gallery["content_id"]) - set(rev["content_id"]))
    extra = sorted(set(rev["content_id"]) - set(gallery["content_id"]))
    if dup or missing or extra:
        raise ValueError(f"Grad-CAM review: duplicated {dup}, missing {missing}, extra {extra}")
    seed, h = int(entry["final_seeds"]["cnn"]), entry["config_hash"]
    probs = {}
    for f in np.unique(dev.folds[0]):
        rec = R.read_record(store_dir, h, seed, 0, int(f))
        views = [rec.views.index(v) for v in entry["eval_variant"]["views"]]
        for rel in rec.cam_relpaths:
            probs[rel] = rec.probs[rec.relpaths.index(rel)][views].mean(axis=0)
    t = gallery[["relpath", "content_id", "label", "groups"]].merge(rev, on="content_id")
    t["pred"] = [CLASSES[int(probs[r].argmax())] for r in t["relpath"]]
    t["p_pred"] = [float(probs[r].max()) for r in t["relpath"]]
    t["correct"] = t["pred"] == t["label"]
    t = t.sort_values("content_id").reset_index(drop=True)
    out = Path(out) / "cnn"
    out.mkdir(parents=True, exist_ok=True)
    t.to_csv(out / "gradcam_review.csv", index=False)
    rows = []
    for v in GRADCAM_VERDICTS:
        s = t[t["verdict"] == v]
        rows.append(
            {
                "verdict": v,
                "images": len(s),
                "wrong": int((~s["correct"]).sum()),
                "content_ids": ";".join(s["content_id"]),
            }
        )
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "gradcam_review_summary.csv", index=False)
    return t
