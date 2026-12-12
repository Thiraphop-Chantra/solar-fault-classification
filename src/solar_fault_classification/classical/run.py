"""S2 orchestration: features, screening, the early data check, tuning, selection, freezing and
the final validation run (`solar-fault features` and `solar-fault train-classical`).

Everything here works on the development images only (:func:`.data.load_dev`), through the
shared evaluation code (``evaluation/``). The searches are resumable (``search.py``); the default
`train-classical` run never searches: it retrains the frozen configs.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from ..evaluation import cv, metrics, shortcuts, store
from ..features import catalog
from ..features.catalog import FeatureSpec
from ..paths import CLASSES, CONFIGS, INTERIM, PROJECT_ROOT, RESULTS
from . import freeze as frz
from . import search
from .baselines import ATTRIBUTE_COLUMNS, BaselineTrainer
from .data import DevData, load_dev
from .factory import PROB_QUALITY, ClassicalTrainer

SEARCH_YAML = CONFIGS / "models" / "search.yaml"
S2_INTERIM = INTERIM / "s2"
TRIALS = S2_INTERIM / "trials"
OPTUNA_DB = S2_INTERIM / "optuna.sqlite3"
SAMPLERS = S2_INTERIM / "samplers"
ALGORITHMS = ("logreg", "svm", "knn", "dtree", "mlp")
ALGO_NAMES = {
    "logreg": "Logistic regression",
    "svm": "SVM",
    "knn": "k-NN",
    "dtree": "Decision tree",
    "mlp": "MLP",
}


def log(msg: str) -> None:
    print(f"[{dt.datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def load_cfg(path: Path = SEARCH_YAML) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def git_head() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
        )
        return out.stdout.strip()
    except OSError:
        return ""


def family(spec: FeatureSpec) -> str:
    """Specs of one family share a source: a backbone, the hand-crafted set, or the pixels."""
    if spec.kind == "backbone":
        return spec.backbone
    if spec.kind == "pixels":
        return "pixels"
    if spec.kind == "concat":
        return "+".join(sorted({family(p) for p in spec.parts}))
    return "hand"


def _safe(key: str) -> str:
    return catalog._safe(key)


# --- one trial ------------------------------------------------------------------------------


def trial_record(oof: cv.OOFResult, y: np.ndarray) -> dict:
    n_classes = oof.scores.shape[2]
    rs = cv.repeat_scores(oof, y, n_classes)
    recall = np.mean(
        [
            metrics.class_scores(y, oof.pred[r], n_classes)["recall"]
            for r in range(len(rs["accuracy"]))
        ],
        axis=0,
    )
    ll = [v for v in rs["log_loss"] if not math.isnan(v)]
    return {
        "acc": rs["accuracy"],
        "bacc": rs["balanced_accuracy"],
        "f1": rs["macro_f1"],
        "acc_mean": float(np.mean(rs["accuracy"])),
        "acc_sd": float(np.std(rs["accuracy"], ddof=1)),
        "bacc_mean": float(np.mean(rs["balanced_accuracy"])),
        "f1_mean": float(np.mean(rs["macro_f1"])),
        "logloss_mean": float(np.mean(ll)) if ll else None,
        "fold_acc": cv.fold_accuracy(oof, y).tolist(),
        "recall": recall.tolist(),
        "train_acc": float(np.nanmean(oof.train_accuracy)),
        "fit_s": float(np.nanmean(oof.fit_seconds)),
        "n_warnings": int(oof.n_warnings),
    }


class Evaluator:
    """Scores a config (with its ``feature`` key) by the 5 × 5 CV; SVMs uncalibrated (same
    predictions, ~6× cheaper)."""

    def __init__(self, X: dict[str, np.ndarray], dev: DevData, parallel, seed: int) -> None:
        self.X, self.dev, self.parallel, self.seed = X, dev, parallel, seed

    def __call__(self, config: dict) -> dict:
        t0 = time.perf_counter()
        cfg = {k: v for k, v in config.items() if k != "feature"}
        trainer = ClassicalTrainer(cfg, self.seed, calibrate=False)
        oof = cv.run_cv(
            trainer,
            self.X[config["feature"]],
            self.dev.labels,
            self.dev.groups,
            self.dev.folds,
            parallel=self.parallel,
        )
        rec = trial_record(oof, self.dev.labels)
        rec["wall_s"] = time.perf_counter() - t0
        return rec


def study_path(kind: str, alg: str, key: str) -> Path:
    return TRIALS / kind / alg / f"{_safe(key)}.jsonl"


# --- features -------------------------------------------------------------------------------


def extract(
    specs: list[FeatureSpec], dev: DevData, cache_dir: Path | None
) -> dict[str, np.ndarray]:
    """Feature matrices of the development images (computed once, then read from the cache)."""
    out = {}
    for spec in specs:
        t0 = time.perf_counter()
        out |= catalog.get_features([spec], dev.items, cache_dir, progress=True)
        took = time.perf_counter() - t0
        if took > 5:
            log(f"features {spec.key}: {out[spec.key].shape[1]}-d, {took:.0f} s")
    return out


def feature_table(
    specs: list[FeatureSpec], X: dict[str, np.ndarray], stages: dict[str, str]
) -> pd.DataFrame:
    rows = []
    for s in specs:
        rows.append(
            {
                "feature": s.key,
                "stage": stages.get(s.key, ""),
                "family": family(s),
                "kind": s.kind,
                "backbone": s.backbone,
                "img_size": s.img_size,
                "view": s.view,
                "pooling": s.pooling,
                "flip": s.flip,
                "degrade": s.degrade,
                "dim": X[s.key].shape[1],
                "spec": json.dumps(s.to_dict(), sort_keys=True),
            }
        )
    return pd.DataFrame(rows)


# --- screening ------------------------------------------------------------------------------


def screen(specs, X, dev, cfg, parallel) -> dict[tuple[str, str], list[dict]]:
    ev = Evaluator(X, dev, parallel, cfg["seed"])
    out = {}
    for spec in specs:
        t0 = time.perf_counter()
        for alg in ALGORITHMS:
            configs = search.expand(cfg["screening"][alg], alg, spec.key)
            out[(alg, spec.key)] = search.GridStudy(study_path("screen", alg, spec.key)).run(
                configs, ev
            )
        best = {
            a: max(r["acc_mean"] for r in out[(a, spec.key)])
            for a in ALGORITHMS
            if (a, spec.key) in out
        }
        took = time.perf_counter() - t0
        log(
            f"screen {spec.key}: "
            + " ".join(f"{a} {v:.3f}" for a, v in best.items())
            + f" ({took:.0f} s)"
        )
    return out


def records_table(
    records: dict[tuple[str, str], list[dict]], stage_of: dict[str, str]
) -> pd.DataFrame:
    rows = []
    for (alg, key), recs in records.items():
        for r in recs:
            cfg = r["config"]
            row = {
                "algorithm": alg,
                "feature": key,
                "stage": stage_of.get(key, ""),
                "hash": r["hash"],
                **{
                    f"param_{k}": (json.dumps(v) if isinstance(v, list) else v)
                    for k, v in cfg.items()
                    if k not in ("algorithm", "feature")
                },
                "acc_mean": r["acc_mean"],
                "acc_sd": r["acc_sd"],
                "bacc_mean": r["bacc_mean"],
                "f1_mean": r["f1_mean"],
                "logloss_mean": r.get("logloss_mean"),
                "train_acc": r["train_acc"],
                "fit_s": r["fit_s"],
                "wall_s": r.get("wall_s"),
                "n_warnings": r["n_warnings"],
                "trial": r.get("trial"),
            }
            for c, v in zip(CLASSES, r["recall"], strict=True):
                row[f"recall_{c}"] = v
            row["acc_per_repeat"] = ";".join(f"{v:.6f}" for v in r["acc"])
            row["fold_acc"] = ";".join(f"{v:.6f}" for v in r["fold_acc"])
            rows.append(row)
    return pd.DataFrame(rows)


def best_per_feature(records, ratio) -> dict[tuple[str, str], dict]:
    return {k: search.select(v, ratio)["chosen"] for k, v in records.items()}


def feature_scores(best: dict[tuple[str, str], dict], keys) -> dict[str, float]:
    """Mean over the five algorithms of each feature set's best screening accuracy."""
    out = {}
    for key in keys:
        vals = [best[(a, key)]["acc_mean"] for a in ALGORITHMS if (a, key) in best]
        if len(vals) == len(ALGORITHMS):
            out[key] = float(np.mean(vals))
    return out


def _ranked(scores: dict[str, float], keys) -> list[str]:
    return sorted([k for k in keys if k in scores], key=lambda k: (-scores[k], k))


def a2_specs(a1: list[FeatureSpec], scores: dict[str, float], recipe: dict) -> list[FeatureSpec]:
    """Stage A2's one-factor variants and the top-two concatenation (D21 recipe)."""
    from ..assets import backbones

    bbs = backbones()
    ranked = _ranked(scores, [s.key for s in a1 if s.kind == "backbone"])
    top = [next(s for s in a1 if s.key == k) for k in ranked[: recipe["top_backbones"]]]
    out = []
    for s in top:
        d = s.to_dict()
        for p in recipe["other_poolings"].get(s.pooling, []):
            out.append(FeatureSpec.from_dict(d | {"pooling": p}))
        is_vit = "vit" in bbs[s.backbone].timm
        for prefix, size in recipe["double_size"].items():
            if is_vit and s.backbone.startswith(prefix):
                out.append(FeatureSpec.from_dict(d | {"img_size": size}))
        if recipe.get("centre_view"):
            out.append(FeatureSpec.from_dict(d | {"view": "centre"}))
        if recipe.get("flip"):
            out.append(FeatureSpec.from_dict(d | {"flip": True}))
    if recipe.get("concat_top_two") and len(top) >= 2:
        out.append(FeatureSpec(kind="concat", parts=(top[0], top[1])))
    return out


FACTORS = ("pooling", "img_size", "view", "flip")


def _factors(s: FeatureSpec) -> dict:
    return {f: getattr(s, f) for f in FACTORS}


def combined_spec(
    top: FeatureSpec, variants: list[FeatureSpec], scores: dict[str, float]
) -> FeatureSpec | None:
    """The top backbone with, for each factor, the level that scored best among the A1 spec and
    its one-factor variants (the A1 level wins ties). None if that is an existing spec."""
    from dataclasses import replace

    base = _factors(top)
    chosen = dict(base)
    for f in FACTORS:
        rest = {g: v for g, v in base.items() if g != f}
        cands = [top] + [
            v
            for v in variants
            if v.kind == "backbone"
            and v.backbone == top.backbone
            and v.degrade == top.degrade
            and getattr(v, f) != base[f]
            and {g: x for g, x in _factors(v).items() if g != f} == rest
            and v.key in scores
        ]
        best = max(cands, key=lambda c: (scores.get(c.key, -1.0), c is top))
        chosen[f] = getattr(best, f)
    spec = replace(top, **chosen)
    if spec.key == top.key or spec.key in {v.key for v in variants}:
        return None
    return spec


# --- the early data check (D22) --------------------------------------------------------------


def _oof(config: dict, X: dict[str, np.ndarray], dev: DevData, parallel, seed: int, X_val=None):
    cfg = {k: v for k, v in config.items() if k != "feature"}
    return cv.run_cv(
        ClassicalTrainer(cfg, seed, calibrate=True),
        X[config["feature"]],
        dev.labels,
        dev.groups,
        dev.folds,
        parallel=parallel,
        X_val=X_val,
    )


def _mode(pred: np.ndarray) -> np.ndarray:
    """Most frequent prediction over the repeats (lowest class index wins ties)."""
    return np.array([np.bincount(col, minlength=len(CLASSES)).argmax() for col in pred.T])


def early_check(dev, X, records, scores, specs_by_key, cfg, parallel, out: Path) -> dict:
    from ..viz.model_figures import contact_sheet

    ratio, ec = cfg["test_train_ratio"], cfg["early_check"]
    tdir, fdir = out / "tuning", out / "figures" / "models"
    pairs = pd.read_csv(CONFIGS / "data" / "pair_review.csv", dtype=str, keep_default_na=False)
    different = {
        frozenset((a, b))
        for a, b, v in zip(pairs["a_sha256"], pairs["b_sha256"], pairs["verdict"], strict=True)
        if v == "different"
    }
    sha = dev.items["sha256"].to_numpy()
    backbone_keys, seen = [], set()
    for k in _ranked(scores, scores):  # the best feature set of each of the top two backbones
        s = specs_by_key[k]
        if s.kind == "backbone" and s.backbone not in seen:
            backbone_keys.append(k)
            seen.add(s.backbone)
    same_group = dev.groups[:, None] == dev.groups[None, :]
    iu = np.triu_indices(dev.n, 1)
    rows = []
    for key in backbone_keys[:2]:
        F = X[key] / np.linalg.norm(X[key], axis=1, keepdims=True)
        S = F @ F.T
        keep = ~same_group[iu]
        order = np.argsort(-S[iu][keep], kind="stable")
        taken = 0
        for i, j in zip(iu[0][keep][order], iu[1][keep][order], strict=True):
            if frozenset((sha[i], sha[j])) in different:
                continue
            taken += 1
            rows.append(
                {
                    "feature": key,
                    "rank": taken,
                    "cosine": round(float(S[i, j]), 4),
                    "a": dev.relpaths[i],
                    "a_id": dev.content_ids[i],
                    "a_label": CLASSES[dev.labels[i]],
                    "b": dev.relpaths[j],
                    "b_id": dev.content_ids[j],
                    "b_label": CLASSES[dev.labels[j]],
                }
            )
            if taken == ec["leakage_pairs"]:
                break
    leak = pd.DataFrame(rows)
    leak.to_csv(tdir / "early_check_leakage.csv", index=False)
    paths = dict(zip(dev.relpaths, dev.items["path"], strict=True))
    for n, key in enumerate(backbone_keys[:2], start=1):
        part = leak[leak["feature"] == key]
        contact_sheet(
            [[paths[a], paths[b]] for a, b in zip(part["a"], part["b"], strict=True)],
            [
                f"#{r.rank} cos {r.cosine:.3f}  {r.a_id} {r.a_label} | {r.b_id} {r.b_label}"
                for r in part.itertuples()
            ],
            fdir / f"early_check_pairs_{n}.png",
            f"Most similar cross-group pairs not judged 'different' ({key})",
            cols=3,
        )
    chosen = {}
    for alg in ("logreg", "knn"):
        recs = [r for (a, _), rs in records.items() if a == alg for r in rs]
        chosen[alg] = search.select(recs, ratio)["chosen"]["config"]
    oofs = {alg: _oof(chosen[alg], X, dev, parallel, cfg["seed"]) for alg in chosen}
    p_label = {
        alg: o.scores[:, np.arange(dev.n), dev.labels].mean(axis=0) for alg, o in oofs.items()
    }
    bad = (p_label["logreg"] < ec["confident_error_p"]) & (p_label["knn"] < ec["confident_error_p"])
    idx = np.flatnonzero(bad)
    errs = pd.DataFrame(
        {
            "relpath": [dev.relpaths[i] for i in idx],
            "content_id": [dev.content_ids[i] for i in idx],
            "label": [CLASSES[dev.labels[i]] for i in idx],
            "logreg_pred": [CLASSES[c] for c in _mode(oofs["logreg"].pred)[idx]],
            "knn_pred": [CLASSES[c] for c in _mode(oofs["knn"].pred)[idx]],
            "p_label_logreg": np.round(p_label["logreg"][idx], 4),
            "p_label_knn": np.round(p_label["knn"][idx], 4),
        }
    )
    errs.to_csv(tdir / "early_check_errors.csv", index=False)
    if len(errs):
        contact_sheet(
            [[paths[r]] for r in errs["relpath"]],
            [
                f"{r.content_id} {r.label} -> LR {r.logreg_pred} / kNN {r.knn_pred}"
                for r in errs.itertuples()
            ],
            fdir / "early_check_errors.png",
            "Images both the best screening LR and k-NN reject (OOF p(label) < 0.1)",
            cols=5,
        )
    summary = {
        "leakage_features": backbone_keys[:2],
        "n_pairs_listed": int(len(leak)),
        "n_confident_errors": int(len(errs)),
        "logreg_config": chosen["logreg"],
        "knn_config": chosen["knn"],
    }
    (tdir / "early_check.json").write_text(json.dumps(summary, indent=2) + "\n", "utf-8")
    return summary


# --- tuning (D23) ----------------------------------------------------------------------------


def mlp_space(space_cfg: dict, feature: str):
    def space(trial) -> dict:
        cfg: dict = {"algorithm": "mlp", "feature": feature}
        for name, spec in space_cfg.items():
            if isinstance(spec, list):
                cfg[name] = trial.suggest_categorical(name, spec)
            elif "log_uniform" in spec:
                lo, hi = spec["log_uniform"]
                cfg[name] = trial.suggest_float(name, float(lo), float(hi), log=True)
            elif "int" in spec:
                lo, hi, step = spec["int"]
                cfg[name] = trial.suggest_int(name, int(lo), int(hi), step=int(step))
            else:
                raise ValueError(f"unknown search dimension {name}: {spec}")
        n_layers, width = cfg.pop("n_layers"), cfg.pop("width")
        cfg["hidden"] = [int(width)] * int(n_layers)
        return cfg

    return space


def run_mlp_study(key: str, ev: Evaluator, mlp_cfg: dict, seed: int) -> list[dict]:
    """TPE study with a trial count set once from the pilot's speed (recorded, so a resumed
    or repeated search uses the same count) and the pre-registered late-best extension."""
    tag = _safe(key)
    meta_path = SAMPLERS / f"mlp_{tag}.json"
    study = search.TPEStudy(f"mlp/{key}", OPTUNA_DB, SAMPLERS / f"mlp_{tag}.pkl", seed)
    space = mlp_space(mlp_cfg["space"], key)
    meta = json.loads(meta_path.read_text("utf-8")) if meta_path.exists() else {}
    if "n_trials" not in meta:
        pilot = study.run(space, ev, int(mlp_cfg["pilot_trials"]))
        mean_s = float(np.mean([r["wall_s"] for r in pilot]))
        fits = math.floor(float(mlp_cfg["budget_hours"]) * 3600 / mean_s)
        n = int(min(mlp_cfg["n_trials_max"], max(mlp_cfg["pilot_trials"], fits)))
        meta = {"pilot_mean_wall_s": mean_s, "n_trials": n}
        SAMPLERS.mkdir(parents=True, exist_ok=True)
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", "utf-8")
        log(f"mlp {key}: pilot {mean_s:.0f} s/trial -> {n} trials")
    records = study.run(space, ev, meta["n_trials"])
    if "extended_to" not in meta:
        n = meta["n_trials"]
        best = min(range(n), key=lambda i: (-records[i]["acc_mean"], search.canonical(records[i])))
        ext = mlp_cfg["extension"]
        late = best >= math.ceil((1 - float(ext["last_fraction"])) * n)
        meta["extended_to"] = n + math.ceil(float(ext["extra_fraction"]) * n) if late else n
        meta["best_trial_index"] = best
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", "utf-8")
    if meta["extended_to"] > meta["n_trials"]:
        records = study.run(space, ev, meta["extended_to"])
    return records


def run_grid_study(alg: str, key: str, ev: Evaluator, cfg: dict) -> list[dict]:
    grid = cfg["tuning"][alg]
    study = search.GridStudy(study_path("tune", alg, key))
    records = study.run(search.expand(grid, alg, key), ev)
    chosen = search.select(records, cfg["test_train_ratio"])["chosen"]["config"]
    extra = search.edge_extension(grid, chosen, alg, key)
    if extra:
        have = {r["hash"] for r in records}
        records += [r for r in study.run(extra, ev) if r["hash"] not in have]
        log(f"  {alg} {key}: edge extension +{len(extra)} configs")
    return records


def _selection_summary(sel: dict) -> dict:
    return {
        "chosen": sel["chosen"],
        "best_hash": sel["best"]["hash"],
        "best_acc_mean": sel["best"]["acc_mean"],
        "tie_set": sel["tie_set"],
    }


def tune(dev, X, specs_by_key, screen_records, cfg, parallel, out: Path) -> dict:
    ratio = cfg["test_train_ratio"]
    best = best_per_feature(screen_records, ratio)
    keys = list(dict.fromkeys(k for _, k in screen_records))
    scores = feature_scores(best, keys)
    fam = {k: family(specs_by_key[k]) for k in keys}
    common = _ranked(scores, keys)[0]
    ev = Evaluator(X, dev, parallel, cfg["seed"])
    selection: dict = {"common_feature": common, "feature_scores": scores, "algorithms": {}}
    for alg in ALGORITHMS:
        feat_recs = {k: best[(alg, k)] for k in keys if (alg, k) in best}
        top2 = search.top_two(feat_recs, fam, ratio)
        studies: dict[str, list[dict]] = {}
        for key in dict.fromkeys([*top2, common]):
            t0 = time.perf_counter()
            if alg == "mlp":
                studies[key] = run_mlp_study(key, ev, cfg["tuning"]["mlp"], cfg["seed"])
            else:
                studies[key] = run_grid_study(alg, key, ev, cfg)
            top = max(r["acc_mean"] for r in studies[key])
            log(
                f"tune {alg} {key}: {len(studies[key])} trials, best {top:.4f} "
                f"({time.perf_counter() - t0:.0f} s)"
            )
        own = search.select([r for k in top2 for r in studies[k]], ratio)
        com = search.select(studies[common], ratio)
        selection["algorithms"][alg] = {
            "top2": top2,
            "own": _selection_summary(own),
            "common": _selection_summary(com),
            "n_trials": {k: len(v) for k, v in studies.items()},
        }
        table = records_table({(alg, k): v for k, v in studies.items()}, {})
        table.insert(2, "in_top2", table["feature"].isin(top2))
        table.to_csv(out / "tuning" / f"tuning_{alg}.csv", index=False)
    path = out / "tuning" / "selection.json"
    path.write_text(json.dumps(selection, indent=2, default=search._json_default) + "\n", "utf-8")
    return selection


# --- freezing (D26) --------------------------------------------------------------------------


def specs_from_table(path: Path) -> dict[str, FeatureSpec]:
    table = pd.read_csv(path, keep_default_na=False)
    return {
        k: FeatureSpec.from_dict(json.loads(s))
        for k, s in zip(table["feature"], table["spec"], strict=True)
    }


def freeze_selection(
    selection: dict,
    specs_by_key: dict[str, FeatureSpec],
    refreeze: bool,
    out_dir: Path = frz.FROZEN_DIR,
) -> list[Path]:
    written = []
    today = dt.date.today().isoformat()
    for alg, s in selection["algorithms"].items():
        own, com = s["own"]["chosen"], s["common"]["chosen"]
        same = own["hash"] == com["hash"]
        plan = [("own", alg, own, s["own"], [f"{alg}-common"] if same else [])]
        if not same:
            plan.append(("common", f"{alg}-common", com, s["common"], []))
        for track, model_id, rec, sel, aliases in plan:
            key = rec["config"]["feature"]
            entry = {
                "model_id": model_id,
                "algorithm": alg,
                "track": track,
                "aliases": aliases,
                "feature_key": key,
                "feature": specs_by_key[key].to_dict(),
                "config": rec["config"],
                "prob_quality": PROB_QUALITY.get(alg, "model"),
                "evidence": {
                    "acc_mean": rec["acc_mean"],
                    "acc_sd": rec["acc_sd"],
                    "bacc_mean": rec["bacc_mean"],
                    "f1_mean": rec["f1_mean"],
                    "trial_hash": rec["hash"],
                    "best_hash": sel["best_hash"],
                    "best_acc_mean": sel["best_acc_mean"],
                    "tie_set_size": len(sel["tie_set"]),
                },
                "frozen": {"date": today, "git_commit": git_head()},
            }
            written.append(frz.write_frozen(entry, out_dir, refreeze))
    return written


# --- the final validation run (default `train-classical`) ------------------------------------


def _metrics_rows(model_id: str, summary: dict, info: dict) -> dict:
    m = summary["metrics"]
    row = {"model_id": model_id, **info}
    for name in ("accuracy", "balanced_accuracy", "macro_f1"):
        row[f"{name}_mean"] = m[name]["mean"]
        row[f"{name}_sd_repeats"] = m[name]["sd_repeats"]
        row[f"{name}_ci_low"], row[f"{name}_ci_high"] = m[name]["ci95"]
    row["accuracy_sd_folds"] = m["accuracy"]["sd_folds"]
    for name in ("log_loss", "brier"):
        row[f"{name}_mean"] = m.get(name, {}).get("mean")
    row["train_accuracy_mean"] = summary["train_accuracy_mean"]
    row["n_warnings"] = summary["n_warnings"]
    return row


def check_oof(model_id: str, acc: float, frozen_acc: float, strict: bool = True, log=log) -> bool:
    """The rerun's OOF accuracy must equal the frozen evidence exactly (bit-identical numerics on
    the platform that froze it). ``strict=False`` (``--no-strict``, S6) logs a mismatch instead
    of stopping, for other platforms where the last bits of the arithmetic can differ."""
    if acc == frozen_acc:
        log(f"{model_id}: OOF accuracy {acc:.4f} matches the frozen evidence")
        return True
    msg = f"{model_id}: OOF accuracy {acc!r} != frozen {frozen_acc!r}"
    if strict:
        raise RuntimeError(msg)
    log(f"WARNING (--no-strict): {msg}")
    return False


def train_final(
    out: Path,
    data_dir: Path,
    cache_dir: Path | None,
    figures: bool,
    n_jobs: int,
    models_dir: Path | None = None,
    strict: bool = True,
) -> dict:
    """Retrain the frozen configs: OOF predictions on the 5 × 5 folds (checked against the
    frozen evidence; ``strict=False`` only logs a mismatch, for other platforms), one model per
    config fitted on all development images, metrics, baselines, shortcut links, the robustness
    ablation and the error gallery.

    Models go to ``models/trained/classical`` for ``--out results`` and to ``<out>/models``
    otherwise, so a check rerun never overwrites the real models."""
    from dataclasses import replace

    cfg = load_cfg()
    seed, ratio = cfg["seed"], cfg["test_train_ratio"]
    if models_dir is None:
        same = Path(out).resolve() == RESULTS.resolve()
        models_dir = frz.TRAINED_DIR if same else Path(out) / "models" / "classical"
    dev = load_dev(data_dir)
    frozen = frz.read_frozen()
    if not frozen:
        raise SystemExit("no frozen configs: run `solar-fault train-classical --search --freeze`")
    specs = {e["feature_key"]: FeatureSpec.from_dict(e["feature"]) for e in frozen.values()}
    common_key = next(
        e["feature_key"]
        for e in frozen.values()
        if e["track"] == "common" or f"{e['algorithm']}-common" in e.get("aliases", [])
    )
    recipe = yaml.safe_load(catalog.CATALOG.read_text(encoding="utf-8"))
    degraded = replace(specs[common_key], degrade=recipe["ablation"]["degrade"])
    X = extract([*specs.values(), degraded], dev, cache_dir)
    vdir = out / "validation"
    vdir.mkdir(parents=True, exist_ok=True)
    oofs: dict[str, cv.OOFResult] = {}
    info: dict[str, dict] = {}
    robustness = []
    with cv.workers(n_jobs) as parallel:
        for model_id, e in frozen.items():
            trainer = ClassicalTrainer(
                {k: v for k, v in e["config"].items() if k != "feature"}, seed
            )
            Xm = X[e["feature_key"]]
            oof = cv.run_cv(trainer, Xm, dev.labels, dev.groups, dev.folds, parallel=parallel)
            acc = float(np.mean(cv.repeat_scores(oof, dev.labels, len(CLASSES))["accuracy"]))
            check_oof(model_id, acc, e["evidence"]["acc_mean"], strict=strict, log=log)
            model = trainer.fit(Xm, dev.labels, dev.groups)
            frz.save_model(
                model,
                models_dir / model_id,
                {
                    "model_id": model_id,
                    "aliases": e.get("aliases", []),
                    "feature": e["feature"],
                    "feature_key": e["feature_key"],
                    "config": e["config"],
                    "classes": list(CLASSES),
                    "n_train": dev.n,
                    "train_relpaths_sha256": metrics_hash(dev.relpaths),
                    "oof_accuracy": acc,
                },
            )
            for mid in [model_id, *e.get("aliases", [])]:
                track = "common" if mid.endswith("-common") else "own"
                oofs[mid] = oof
                info[mid] = {
                    "algorithm": e["algorithm"],
                    "track": track,
                    "feature": e["feature_key"],
                    "alias_of": model_id if mid != model_id else "",
                    "prob_quality": e.get("prob_quality", "model"),
                }
        n = dev.n
        oofs["baseline-majority"] = cv.run_cv(
            BaselineTrainer("majority"),
            np.zeros((n, 1)),
            dev.labels,
            dev.groups,
            dev.folds,
            parallel=parallel,
        )
        attr_X = dev.attrs[ATTRIBUTE_COLUMNS].astype(str).to_numpy(dtype=object)
        oofs["baseline-attributes"] = cv.run_cv(
            BaselineTrainer("attributes"),
            attr_X,
            dev.labels,
            dev.groups,
            dev.folds,
            parallel=parallel,
        )
        for b in ("majority", "attributes"):
            info[f"baseline-{b}"] = {
                "algorithm": "baseline",
                "track": "baseline",
                "feature": b,
                "alias_of": "",
                "prob_quality": "model",
            }
        for alg in ALGORITHMS:
            e = frz.resolve(frozen, f"{alg}-common")
            trainer = ClassicalTrainer(
                {k: v for k, v in e["config"].items() if k != "feature"}, seed
            )
            normal = oofs[f"{alg}-common"]
            cross = cv.run_cv(
                trainer,
                X[common_key],
                dev.labels,
                dev.groups,
                dev.folds,
                parallel=parallel,
                X_val=X[degraded.key],
            )
            both = cv.run_cv(
                trainer, X[degraded.key], dev.labels, dev.groups, dev.folds, parallel=parallel
            )
            elec = CLASSES.index("Electrical-damage")
            for cond, o in (
                ("normal", normal),
                ("degraded_validation", cross),
                ("degraded_both", both),
            ):
                rs = cv.repeat_scores(o, dev.labels, len(CLASSES))
                robustness.append(
                    {
                        "model_id": f"{alg}-common",
                        "condition": cond,
                        "accuracy_mean": float(np.mean(rs["accuracy"])),
                        "balanced_accuracy_mean": float(np.mean(rs["balanced_accuracy"])),
                        "pred_electrical_share": float(np.mean(o.pred == elec)),
                        "false_electrical_rate": float(
                            np.mean(o.pred[:, dev.labels != elec] == elec)
                        ),
                    }
                )
    summaries = {
        mid: store.summarize(o, dev.labels, dev.groups, CLASSES, cfg["bootstrap"]["n_boot"], seed)
        for mid, o in oofs.items()
    }
    for mid, s in summaries.items():
        s.update(info[mid])
    (vdir / "metrics.json").write_text(json.dumps(summaries, indent=2) + "\n", "utf-8")
    pd.DataFrame([_metrics_rows(m, s, info[m]) for m, s in summaries.items()]).to_csv(
        vdir / "metrics_summary.csv", index=False
    )
    per_class, conf, folds_rows, frames = [], [], [], []
    for mid, s in summaries.items():
        for c, name in enumerate(CLASSES):
            per_class.append(
                {
                    "model_id": mid,
                    "class": name,
                    **{k: s["per_class"][k][c] for k in ("precision", "recall", "f1", "support")},
                }
            )
            for p, pname in enumerate(CLASSES):
                conf.append(
                    {
                        "model_id": mid,
                        "true": name,
                        "pred": pname,
                        "mean_count": s["confusion_mean"][c][p],
                    }
                )
        o = oofs[mid]
        k = 0
        for r, rep in enumerate(o.repeats):
            for f in np.unique(o.folds[r]):
                folds_rows.append(
                    {
                        "model_id": mid,
                        "repeat": rep,
                        "fold": int(f),
                        "accuracy": s["metrics"]["accuracy"]["per_fold"][k],
                    }
                )
                k += 1
        frames.append(store.predictions_frame(mid, dev.relpaths, dev.labels, o, CLASSES))
    pd.DataFrame(per_class).to_csv(vdir / "per_class.csv", index=False)
    pd.DataFrame(conf).to_csv(vdir / "confusion.csv", index=False)
    pd.DataFrame(folds_rows).to_csv(vdir / "fold_metrics.csv", index=False)
    store.write_predictions(pd.concat(frames, ignore_index=True), vdir / "oof_predictions.csv")
    store.comparison(oofs, dev.labels, ratio).to_csv(vdir / "comparison.csv", index=False)
    lift = pd.read_csv(Path(data_dir) / "shortcut_by_class.csv", keep_default_na=False)
    sc = cfg["shortcuts"]
    links = shortcuts.strong_links(lift, sc["min_lift"], sc["min_count"])
    link_rows, small_rows = [], []
    for mid, o in oofs.items():
        table, small = shortcuts.link_table(
            o.pred,
            dev.labels,
            dev.attrs,
            links,
            CLASSES,
            dev.groups,
            dev.relpaths,
            sc["min_cell"],
            sc["n_boot"],
            seed,
        )
        link_rows.append(table.assign(model_id=mid))
        if len(small):
            small_rows.append(small.assign(model_id=mid))
    pd.concat(link_rows, ignore_index=True).to_csv(vdir / "shortcut_links.csv", index=False)
    if small_rows:
        pd.concat(small_rows, ignore_index=True).to_csv(
            vdir / "shortcut_small_cells.csv", index=False
        )
    pd.DataFrame(robustness).to_csv(vdir / "robustness.csv", index=False)
    wrong = np.ones(dev.n, dtype=bool)
    for alg in ALGORITHMS:
        wrong &= _mode(oofs[alg].pred) != dev.labels
    gallery = pd.DataFrame(
        {
            "relpath": [dev.relpaths[i] for i in np.flatnonzero(wrong)],
            "content_id": [dev.content_ids[i] for i in np.flatnonzero(wrong)],
            "label": [CLASSES[dev.labels[i]] for i in np.flatnonzero(wrong)],
            **{
                f"{alg}_pred": [CLASSES[c] for c in _mode(oofs[alg].pred)[wrong]]
                for alg in ALGORITHMS
            },
        }
    )
    gallery.to_csv(vdir / "error_gallery.csv", index=False)
    if figures:
        from ..viz.model_figures import make_all

        make_all(out, data_dir)
    return {mid: round(s["metrics"]["accuracy"]["mean"], 4) for mid, s in summaries.items()}


def metrics_hash(relpaths) -> str:
    import hashlib

    return hashlib.sha256("\n".join(relpaths).encode("utf-8")).hexdigest()


# --- entry points ----------------------------------------------------------------------------


def run_features(
    out: Path, data_dir: Path, cache_dir: Path | None, keys=None, stage=None
) -> pd.DataFrame:
    dev = load_dev(data_dir)
    cat, stages = catalog.load_catalog(), catalog.load_stages()
    specs = [
        s for k, s in cat.items() if (not keys or k in keys) and (not stage or stages[k] == stage)
    ]
    X = extract(specs, dev, cache_dir)
    table = feature_table(specs, X, stages)
    (out / "features").mkdir(parents=True, exist_ok=True)
    return table


def run_search(out: Path, data_dir: Path, cache_dir: Path | None, stage: str, n_jobs: int) -> dict:
    cfg = load_cfg()
    ratio = cfg["test_train_ratio"]
    recipe = yaml.safe_load(catalog.CATALOG.read_text(encoding="utf-8"))["a2_recipe"]
    dev = load_dev(data_dir)
    cat, stages = catalog.load_catalog(), catalog.load_stages()
    a1 = [s for k, s in cat.items() if stages[k] == "A1"]
    (out / "tuning").mkdir(parents=True, exist_ok=True)
    (out / "features").mkdir(parents=True, exist_ok=True)
    X = extract(a1, dev, cache_dir)
    with cv.workers(n_jobs) as parallel:
        records = screen(a1, X, dev, cfg, parallel)
        scores = feature_scores(best_per_feature(records, ratio), [s.key for s in a1])
        variants = a2_specs(a1, scores, recipe)
        X |= extract(variants, dev, cache_dir)
        records |= screen(variants, X, dev, cfg, parallel)
        keys = [s.key for s in a1 + variants]
        scores = feature_scores(best_per_feature(records, ratio), keys)
        top_key = _ranked(scores, [s.key for s in a1 if s.kind == "backbone"])[0]
        extra = []
        if recipe.get("combined"):
            top = next(s for s in a1 if s.key == top_key)
            comb = combined_spec(top, variants, scores)
            if comb is not None:
                X |= extract([comb], dev, cache_dir)
                records |= screen([comb], X, dev, cfg, parallel)
                extra = [comb]
        all_specs = a1 + variants + extra
        stage_of = {s.key: ("A1" if s in a1 else "A2") for s in all_specs}
        specs_by_key = {s.key: s for s in all_specs}
        feature_table(all_specs, X, stage_of).to_csv(out / "features" / "catalog.csv", index=False)
        records_table(records, stage_of).to_csv(out / "tuning" / "screening.csv", index=False)
        best = best_per_feature(records, ratio)
        scores = feature_scores(best, list(specs_by_key))
        score_rows = [
            {
                "feature": k,
                "stage": stage_of[k],
                "family": family(specs_by_key[k]),
                **{f"{a}_acc": best[(a, k)]["acc_mean"] for a in ALGORITHMS},
                "mean_acc": scores[k],
            }
            for k in _ranked(scores, list(specs_by_key))
        ]
        pd.DataFrame(score_rows).to_csv(out / "tuning" / "feature_scores.csv", index=False)
        summary = early_check(dev, X, records, scores, specs_by_key, cfg, parallel, out)
        log(
            f"early check: {summary['n_pairs_listed']} pairs listed, "
            f"{summary['n_confident_errors']} confident errors"
        )
        if stage == "screen":
            return {"screened": len(all_specs), **summary}
        return tune(dev, X, specs_by_key, records, cfg, parallel, out)


def run_freeze(out: Path, refreeze: bool) -> list[Path]:
    selection = json.loads((out / "tuning" / "selection.json").read_text("utf-8"))
    specs = specs_from_table(out / "features" / "catalog.csv")
    return freeze_selection(selection, specs, refreeze)
