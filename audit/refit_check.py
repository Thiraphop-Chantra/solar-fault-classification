# ruff: noqa: I001  (_common must be imported first: it pins the math thread pools)
"""S4: show that every fitted step of the five S2 models was fitted on training folds only.

Our own cross-validation loop (written here, not the project's run_cv) builds each frozen
pipeline from scikit-learn parts, fits it on the training part of every (repeat, fold) of
results/data/split.csv and predicts the validation part. If the project had fitted the scaler,
the PCA or the class weights on all 521 pictures, its saved out-of-fold predictions would differ
from ours. Features are read from the development feature cache (numpy only).
Writes results/audit/refit_check.csv.

    uv run python audit/refit_check.py
"""

from __future__ import annotations

import _common as C

import warnings

import numpy as np
import pandas as pd
import yaml
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight

SEED = 20261215
CACHE = C.ROOT / "data/processed/features/dinov3_vitb16_512_centre_cls_mean_flip-8215da58.npz"


def pipeline(cfg: dict, d: int) -> Pipeline:
    steps = []
    prep = cfg["prep"]
    if "std" in prep:
        steps.append(("std", StandardScaler()))
    if "pca" in prep:
        steps.append(
            (
                "pca",
                PCA(int(prep.split("pca")[1].rstrip("w")), svd_solver="full", random_state=SEED),
            )
        )
    n_in = int(prep.split("pca")[1].rstrip("w")) if "pca" in prep else d
    cw = cfg.get("class_weight")
    a = cfg["algorithm"]
    if a == "logreg":
        clf = LogisticRegression(C=float(cfg["C"]), class_weight=cw, max_iter=5000)
    elif a == "svm":
        clf = SVC(
            kernel="rbf",
            C=float(cfg["C"]),
            gamma=float(cfg["gamma_mult"]) / n_in,
            class_weight=cw,
            break_ties=True,
        )
    elif a == "knn":
        clf = KNeighborsClassifier(
            n_neighbors=int(cfg["k"]),
            weights=cfg["weights"],
            metric=cfg["metric"],
            algorithm="brute",
        )
    elif a == "dtree":
        clf = DecisionTreeClassifier(
            criterion=cfg["criterion"],
            ccp_alpha=float(cfg["ccp_alpha"]),
            class_weight=cw,
            random_state=SEED,
        )
    else:
        e = int(cfg["epochs"])
        clf = MLPClassifier(
            hidden_layer_sizes=tuple(cfg["hidden"]),
            activation=cfg["activation"],
            alpha=float(cfg["alpha"]),
            learning_rate_init=float(cfg["lr"]),
            batch_size=int(cfg["batch"]),
            max_iter=e,
            tol=0.0,
            n_iter_no_change=e,
            early_stopping=False,
            shuffle=True,
            random_state=SEED,
        )
    return Pipeline([*steps, ("clf", clf)])


def main() -> None:
    split = C.read_csv(C.RESULTS / "data/split.csv")
    dev = split[split.split == "train"].reset_index(drop=True)
    z = np.load(CACHE)
    row = {r: k for k, r in enumerate(z["relpath"])}
    X = z["X"][[row[r] for r in dev.relpath]]  # the dtype the project trains on
    y = dev.label.map({c: k for k, c in enumerate(C.CLASSES)}).to_numpy()
    oof = C.read_csv(C.RESULTS / "validation/oof_predictions.csv")
    rows = []
    for algo in ("logreg", "knn", "dtree", "svm", "mlp"):
        cfg = yaml.safe_load((C.ROOT / f"configs/models/frozen/{algo}.yaml").read_text())["config"]
        saved = oof[oof.model_id == algo]
        n_pred_diff, max_dp, n = 0, 0.0, 0
        for r in range(5):
            folds = dev[f"fold_r{r}"].astype(int).to_numpy()
            s = saved[saved.repeat == str(r)].set_index("relpath").loc[dev.relpath]
            for f in sorted(set(folds)):
                tr, va = folds != f, folds == f
                pipe = pipeline(cfg, X.shape[1])
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    if algo == "mlp" and cfg.get("class_weight") == "balanced":
                        pipe.fit(
                            X[tr],
                            y[tr],
                            clf__sample_weight=compute_sample_weight("balanced", y[tr]),
                        )
                    else:
                        pipe.fit(X[tr], y[tr])
                if algo == "svm":
                    pred = pipe.decision_function(X[va]).argmax(1)
                else:
                    P = pipe.predict_proba(X[va])
                    pred = P.argmax(1)
                    Ps = s.loc[dev.relpath[va], C.PROB_COLS].to_numpy(dtype=np.float64)
                    max_dp = max(max_dp, float(np.abs(np.round(P, 6) - Ps).max()))
                saved_pred = (
                    s.loc[dev.relpath[va], "pred"]
                    .map({c: k for k, c in enumerate(C.CLASSES)})
                    .to_numpy()
                )
                n_pred_diff += int((pred != saved_pred).sum())
                n += int(va.sum())
        rows.append(
            {
                "model_id": algo,
                "predictions": n,
                "predictions_differing": n_pred_diff,
                "max_abs_prob_diff_after_6dp_rounding": max_dp if algo != "svm" else np.nan,
            }
        )
        print(rows[-1], flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(C.AUDIT / "refit_check.csv", index=False)
    print(out.to_string())


if __name__ == "__main__":
    main()
