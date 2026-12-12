"""Cross-model selection on validation (decision D32).

* Every comparison uses the repeats all its models share; each model's OOF result is cut to them
  first, so the D20 records (accuracy, balanced accuracy, per-fold accuracy) are comparable.
* The pre-registered ensembles average temperature-scaled member probabilities. A member's
  temperature for repeat r is fitted on its OOF predictions of the other repeats, so an
  ensemble's validation score never uses the repeat it is scored on (leave-one-repeat-out).
  The SVM is never a member: its probabilities are vote counts (D23).
* The main neural network is D20's choice between the CNN and the MLP. The default model is
  D20's choice among the single models and the extras whose accuracy is at least the best
  single model's (extras only if they truly improve accuracy).
"""

from __future__ import annotations

import numpy as np

from .classical import search as s2search
from .evaluation import cv, metrics

ENSEMBLES = {"ens-cnn-mlp": ("cnn", "mlp"), "ens-cnn-mlp-logreg": ("cnn", "mlp", "logreg")}
CONTROLS = {"ctl-mlp-logreg": ("mlp", "logreg")}  # report only
SINGLES = ("logreg", "svm", "knn", "dtree", "mlp", "cnn")
EPS = 1e-12


def temper(p: np.ndarray, t: float) -> np.ndarray:
    """Temperature scaling of probabilities: p^(1/t), renormalised (softmax(logit / t))."""
    q = np.clip(np.asarray(p, dtype=np.float64), EPS, 1.0) ** (1.0 / t)
    return q / q.sum(axis=-1, keepdims=True)


def nll(p: np.ndarray, y: np.ndarray) -> float:
    y = np.asarray(y)
    return float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], EPS, 1.0))))


def fit_temperature(p: np.ndarray, y: np.ndarray) -> float:
    """The temperature that minimises the negative log-likelihood (Guo et al. 2017)."""
    from scipy.optimize import minimize_scalar

    res = minimize_scalar(
        lambda lt: nll(temper(p, float(np.exp(lt))), y),
        bounds=(-3.0, 4.0),
        method="bounded",
        options={"xatol": 1e-6},
    )
    return float(np.exp(res.x))


def restrict(oof: cv.OOFResult, repeats) -> cv.OOFResult:
    """``oof`` cut to some of its repeats (KeyError if one is missing)."""
    repeats = [int(r) for r in repeats]
    missing = [r for r in repeats if r not in oof.repeats]
    if missing:
        raise KeyError(f"repeats {missing} not in {oof.repeats}")
    idx = [oof.repeats.index(r) for r in repeats]
    return cv.OOFResult(
        scores=oof.scores[idx],
        folds=oof.folds[idx],
        kind=oof.kind,
        train_accuracy=oof.train_accuracy[idx],
        fit_seconds=oof.fit_seconds[idx],
        n_warnings=oof.n_warnings,
        repeats=tuple(repeats),
    )


def shared_repeats(models: dict[str, cv.OOFResult]) -> list[int]:
    sets = [set(o.repeats) for o in models.values()]
    return sorted(set.intersection(*sets))


def ensemble_oof(members: dict[str, cv.OOFResult], y) -> tuple[cv.OOFResult, dict]:
    """Mean of temperature-scaled member probabilities; returns (OOF, temperatures per repeat)."""
    y = np.asarray(y)
    repeats = shared_repeats(members)
    members = {m: restrict(o, repeats) for m, o in members.items()}
    first = next(iter(members.values()))
    n_rep, n, k = first.scores.shape
    scores = np.zeros((n_rep, n, k))
    temps: dict[str, list[float]] = {m: [] for m in members}
    for ri in range(n_rep):
        others = [j for j in range(n_rep) if j != ri]
        for m, o in members.items():
            if others:
                t = fit_temperature(o.scores[others].reshape(-1, k), np.tile(y, len(others)))
            else:
                t = 1.0
            temps[m].append(t)
            scores[ri] += temper(o.scores[ri], t)
        scores[ri] /= len(members)
    nan = np.full((n_rep, first.train_accuracy.shape[1]), np.nan)
    return cv.OOFResult(
        scores, first.folds.copy(), "proba", nan, nan.copy(), 0, tuple(repeats)
    ), temps


def mean_accuracy(oof: cv.OOFResult, y) -> float:
    return float(np.mean(cv.repeat_scores(oof, np.asarray(y), oof.scores.shape[2])["accuracy"]))


def record(name: str, oof: cv.OOFResult, y) -> dict:
    import warnings

    from .classical.run import trial_record

    with warnings.catch_warnings():  # ensembles have no training accuracy or fit time
        warnings.simplefilter("ignore", RuntimeWarning)
        rec = trial_record(oof, np.asarray(y))
    return rec | {"hash": name, "config": {"model": name}}


def _decide(models: dict[str, cv.OOFResult], y, ratio: float) -> dict:
    repeats = shared_repeats(models)
    recs = [record(name, restrict(o, repeats), y) for name, o in models.items()]
    sel = s2search.select(recs, ratio)
    return {
        "chosen": sel["chosen"]["hash"],
        "best": sel["best"]["hash"],
        "tie_set": sel["tie_set"],
        "repeats": repeats,
        "acc": {r["hash"]: r["acc_mean"] for r in recs},
        "bacc": {r["hash"]: r["bacc_mean"] for r in recs},
        "windows": {h: [float(w[0]), float(w[1])] for h, w in sel["windows"].items()},
    }


def choose_main_nn(cnn: cv.OOFResult, mlp: cv.OOFResult, y, ratio: float) -> dict:
    return _decide({"cnn": cnn, "mlp": mlp}, y, ratio)


def choose_default(singles: dict, extras: dict, y, ratio: float) -> dict:
    """D20 among the single models and the extras at least as accurate as the best single one,
    all on the repeats every candidate shares."""
    repeats = shared_repeats({**singles, **extras})
    best_single = max(mean_accuracy(restrict(o, repeats), y) for o in singles.values())
    eligible = {
        name: o
        for name, o in extras.items()
        if mean_accuracy(restrict(o, repeats), y) >= best_single
    }
    out = _decide({**singles, **eligible}, y, ratio)
    out["eligible"] = sorted(eligible)
    out["best_single_accuracy"] = best_single
    out["extras_accuracy"] = {n: mean_accuracy(restrict(o, repeats), y) for n, o in extras.items()}
    return out


def brier_and_logloss(oof: cv.OOFResult, y) -> dict:
    y = np.asarray(y)
    return {
        "log_loss": float(
            np.mean([metrics.log_loss(y, oof.scores[r]) for r in range(len(oof.repeats))])
        ),
        "brier": float(np.mean([metrics.brier(y, oof.scores[r]) for r in range(len(oof.repeats))])),
    }


# --- the validation comparison of every model (``solar-fault select-models``) ---------------


def s2_oofs(path, dev) -> dict[str, cv.OOFResult]:
    """The S2 models' OOF results (aliases and baselines left out), in development order."""
    from .evaluation import store
    from .paths import CLASSES

    preds = store.read_predictions(path, CLASSES)
    out = {}
    for name in ("logreg", "svm", "knn", "dtree", "mlp"):
        p = preds[name]
        if p.relpaths != list(dev.relpaths):
            raise ValueError(f"{name}: OOF rows are not in development order")
        r = len(p.repeats)
        nan = np.full((r, 5), np.nan)
        out[name] = cv.OOFResult(p.scores, p.folds, "proba", nan, nan.copy(), 0, p.repeats)
    return out


def cnn_oof(dev, entry=None, base_seed=None) -> cv.OOFResult:
    """The frozen CNN's OOF result with its frozen TTA views, on its repeats."""
    from .cnn import runner
    from .cnn.freeze import frozen_config, read_frozen_cnn

    entry = entry or read_frozen_cnn()
    cfg = frozen_config(entry)
    seed = int(base_seed if base_seed is not None else entry["final_seeds"]["cnn"])
    return runner.load_oof(
        runner.STORE, cfg.hash(), seed, entry["repeats"], dev, entry["eval_variant"]["views"]
    )


def deploy_temperatures(members: dict[str, cv.OOFResult], y) -> dict[str, float]:
    """Each member's temperature fitted on all its OOF repeats (used by ``predict``)."""
    y = np.asarray(y)
    out = {}
    for m, o in members.items():
        k = o.scores.shape[2]
        out[m] = fit_temperature(o.scores.reshape(-1, k), np.tile(y, len(o.repeats)))
    return out


def mlp_seed_spread(dev, seeds) -> list[dict]:
    """The frozen MLP refitted with other seeds on the 25 folds (cheap; report only)."""
    from .classical import freeze as frz
    from .classical.factory import ClassicalTrainer
    from .classical.run import extract
    from .features.catalog import CACHE_DIR, FeatureSpec

    entry = frz.resolve(frz.read_frozen(), "mlp")
    spec = FeatureSpec.from_dict(entry["feature"])
    X = extract([spec], dev, CACHE_DIR)[spec.key]
    rows = []
    with cv.workers(4) as parallel:
        for s in seeds:
            cfg = {k: v for k, v in entry["config"].items() if k != "feature"}
            trainer = ClassicalTrainer(cfg, int(s))
            oof = cv.run_cv(trainer, X, dev.labels, dev.groups, dev.folds, parallel=parallel)
            rows.append({"seed": int(s), "accuracy": mean_accuracy(oof, dev.labels)})
    return rows


def run_selection(
    out, data_dir, mlp_seeds=(20261215, 20261216, 20261217, 20261218, 20261219)
) -> dict:
    """Compare every model on the repeats they share, pick the main neural network and the
    default model (D32), and write ``<out>/selection/``."""
    import datetime as dt
    import json
    from pathlib import Path

    import pandas as pd

    from .classical.data import load_dev
    from .cnn.freeze import read_frozen_cnn
    from .evaluation import store
    from .paths import CLASSES

    out = Path(out)
    sdir = out / "selection"
    sdir.mkdir(parents=True, exist_ok=True)
    dev = load_dev(Path(data_dir))
    y = np.asarray(dev.labels)
    ratio = 0.25
    singles = s2_oofs(out / "validation" / "oof_predictions.csv", dev)
    entry = read_frozen_cnn()
    singles["cnn"] = cnn_oof(dev, entry)
    repeats = shared_repeats(singles)
    singles = {m: restrict(o, repeats) for m, o in singles.items()}
    extras, temps_cv, temps_deploy = {}, {}, {}
    for name, members in ENSEMBLES.items():
        mem = {m: singles[m] for m in members}
        extras[name], temps_cv[name] = ensemble_oof(mem, y)
        temps_deploy[name] = deploy_temperatures(mem, y)
    controls = {}
    for name, members in CONTROLS.items():
        controls[name], _ = ensemble_oof({m: singles[m] for m in members}, y)
    for name, members in ENSEMBLES.items():  # untempered versions, report only
        mean = np.mean([singles[m].scores for m in members], axis=0)
        o = singles[members[0]]
        controls[f"{name}-untempered"] = cv.OOFResult(
            mean, o.folds.copy(), "proba", o.train_accuracy, o.fit_seconds, 0, o.repeats
        )
    main = choose_main_nn(singles["cnn"], singles["mlp"], y, ratio)
    default = choose_default(singles, extras, y, ratio)
    everything = {**singles, **extras, **controls}
    summaries = {
        m: store.summarize(o, y, dev.groups, CLASSES, 2000, 20261215) for m, o in everything.items()
    }
    rows, per_class, conf = [], [], []
    for m, s in summaries.items():
        met = s["metrics"]
        kind = "single" if m in singles else ("ensemble" if m in extras else "control")
        rows.append(
            {
                "model_id": m,
                "kind": kind,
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
                "log_loss_mean": met.get("log_loss", {}).get("mean"),
                "brier_mean": met.get("brier", {}).get("mean"),
                "prob_quality": "vote-based" if m == "svm" else "model",
            }
        )
        for c, name in enumerate(CLASSES):
            per_class.append(
                {
                    "model_id": m,
                    "class": name,
                    **{k: s["per_class"][k][c] for k in ("precision", "recall", "f1", "support")},
                }
            )
            for p, pname in enumerate(CLASSES):
                conf.append(
                    {
                        "model_id": m,
                        "true": name,
                        "pred": pname,
                        "mean_count": s["confusion_mean"][c][p],
                    }
                )
    pd.DataFrame(rows).to_csv(sdir / "metrics_summary.csv", index=False)
    pd.DataFrame(per_class).to_csv(sdir / "per_class.csv", index=False)
    pd.DataFrame(conf).to_csv(sdir / "confusion.csv", index=False)
    comp = store.comparison({**singles, **extras}, y, ratio)
    comp.to_csv(sdir / "comparison.csv", index=False)
    frames = [
        store.predictions_frame(m, dev.relpaths, y, o, CLASSES)
        for m, o in {**{"cnn": singles["cnn"]}, **extras}.items()
    ]
    store.write_predictions(pd.concat(frames, ignore_index=True), sdir / "oof_predictions.csv")
    seeds = {"mlp": mlp_seed_spread(dev, mlp_seeds)}
    choice = {
        "date": dt.date.today().isoformat(),
        "repeats": repeats,
        "main_nn": main,
        "default": default,
        "default_model": default["chosen"],
        "main_nn_model": main["chosen"],
        "ensembles": {
            name: {
                "members": list(ENSEMBLES[name]),
                "cv_temperatures": temps_cv[name],
                "deploy_temperatures": temps_deploy[name],
            }
            for name in ENSEMBLES
        },
        "cnn": {"config_hash": entry["config_hash"], "eval_variant": entry["eval_variant"]},
        "seeds": seeds,
    }
    (sdir / "choice.json").write_text(json.dumps(choice, indent=1) + "\n", "utf-8")
    from .viz.compare_figures import make_selection_figures

    make_selection_figures(out)
    return choice
