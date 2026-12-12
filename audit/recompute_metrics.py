# ruff: noqa: I001, E501  (_common must be imported first; report strings are long)
"""S4: recompute every reported metric from the saved predictions with our own code.

Nothing from the project package is imported. Sources:
- validation: results/validation/oof_predictions.csv (S2 models, aliases, baselines) and
  results/selection/oof_predictions.csv (CNN with V6 views, the two ensembles);
- ensembles and controls rebuilt from their members' probabilities and the temperatures in
  results/selection/choice.json (and the temperatures refitted here);
- test: results/test/predictions*.csv (saved by the one official evaluation; no test read here).
Every recomputed number is compared with the saved tables under the tolerances registered in
docs/audit.md section 3. Writes results/audit/metrics_check.csv (one row per compared number),
results/audit/temperature_check.csv and prints a summary.

    uv run python audit/recompute_metrics.py
"""

from __future__ import annotations

import _common as C

import json

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize_scalar

K = len(C.CLASSES)
IDX = {c: k for k, c in enumerate(C.CLASSES)}
ROUND = 5e-7  # the saved probabilities are written with 6 decimals
N_BOOT = 10_000
CI_TOL = {"validation": 0.005, "test": 0.010}
TEST_TRAIN_RATIO = 0.25  # 5-fold CV: each validation fold is a quarter of its training part
TEMP_EPS = 1e-12  # temperature scaling clips probabilities here (selection's documented rule)
LOG_EPS = 1e-15  # log loss clips here
ROWS: list[dict] = []


# ----------------------------------------------------------------------------- comparisons


def check(area, source, model, quantity, saved, mine, tol, note="", lo=None, hi=None):
    """Record one comparison. With ``lo``/``hi`` the saved value must lie inside the interval
    (widened by ``tol``); otherwise |saved - mine| <= tol."""
    saved_f = float(saved) if saved is not None and saved != "" else float("nan")
    mine_f = float(mine)
    if lo is not None:
        ok = (lo - tol) <= saved_f <= (hi + tol)
        diff = 0.0 if ok else min(abs(saved_f - lo), abs(saved_f - hi))
    else:
        both_nan = np.isnan(saved_f) and np.isnan(mine_f)
        diff = 0.0 if both_nan else abs(saved_f - mine_f)
        ok = both_nan or diff <= tol
    ROWS.append(
        {
            "area": area,
            "source": source,
            "model_id": model,
            "quantity": quantity,
            "saved": saved_f,
            "recomputed": mine_f,
            "interval_low": lo,
            "interval_high": hi,
            "abs_diff": diff,
            "tolerance": tol,
            "passed": bool(ok),
            "note": note,
        }
    )


# ----------------------------------------------------------------------------- metrics


def confusion(y, yhat, w=None) -> np.ndarray:
    return np.bincount(np.asarray(y) * K + np.asarray(yhat), weights=w, minlength=K * K).reshape(
        K, K
    )


def scores(cm: np.ndarray) -> dict:
    cm = np.asarray(cm, dtype=np.float64)
    support, predicted, tp = cm.sum(axis=1), cm.sum(axis=0), np.diag(cm)
    present = support > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        recall = np.where(present, tp / support, np.nan)
        precision = np.where(predicted > 0, tp / predicted, 0.0)
        r0 = np.nan_to_num(recall)
        f1 = np.where(precision + r0 > 0, 2 * precision * r0 / (precision + r0), 0.0)
    return {
        "accuracy": tp.sum() / cm.sum(),
        "balanced_accuracy": float(np.mean(recall[present])),
        "macro_f1": float(np.mean(f1[present])),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "support": support,
    }


def log_loss_point_and_bounds(y, P):
    p = P[np.arange(len(y)), y]
    point = float(np.mean(-np.log(np.clip(p, LOG_EPS, 1.0))))
    lo = float(np.mean(-np.log(np.clip(p + ROUND, LOG_EPS, 1.0))))
    hi = float(np.mean(-np.log(np.clip(p - ROUND, LOG_EPS, 1.0))))
    return point, lo, hi


def brier_point_and_bounds(y, P):
    onehot = np.zeros_like(P)
    onehot[np.arange(len(y)), y] = 1.0
    d = P - onehot
    point = float(np.mean(np.sum(d**2, axis=1)))
    slack = float(np.mean(np.sum(2 * np.abs(d) * ROUND + ROUND**2, axis=1)))
    return point, point - slack, point + slack


def as_arrays(df: pd.DataFrame):
    y = df.label.map(IDX).to_numpy()
    yhat = df.pred.map(IDX).to_numpy()
    P = df[C.PROB_COLS].to_numpy(dtype=np.float64)
    return y, yhat, P


def temper(P, t):
    q = np.clip(P, TEMP_EPS, 1.0) ** (1.0 / t)
    return q / q.sum(axis=1, keepdims=True)


def tempered_interval(P_hat, t):
    """Bounds of temper(P, t) over every P within the 6-decimal rounding of P_hat: each entry's
    lower bound pairs its own smallest value with the largest values of the others."""
    q_lo = np.clip(P_hat - ROUND, TEMP_EPS, 1.0) ** (1.0 / t)
    q_hi = np.clip(P_hat + ROUND, TEMP_EPS, 1.0) ** (1.0 / t)
    s_lo, s_hi = q_lo.sum(axis=1, keepdims=True), q_hi.sum(axis=1, keepdims=True)
    return q_lo / (q_lo + s_hi - q_hi), q_hi / (q_hi + s_lo - q_lo)


def fit_temperature(P, y) -> float:
    def nll(lt):
        q = temper(P, float(np.exp(lt)))
        return float(-np.mean(np.log(np.clip(q[np.arange(len(y)), y], TEMP_EPS, 1.0))))

    res = minimize_scalar(nll, bounds=(-3.0, 4.0), method="bounded", options={"xatol": 1e-6})
    return float(np.exp(res.x))


def holm(p) -> np.ndarray:
    p = np.asarray(p, dtype=np.float64)
    order = np.argsort(p, kind="stable")
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj


def corrected_t(d):
    d = np.asarray(d, dtype=np.float64)
    mean = float(d.mean())
    se = float(np.sqrt((1 / len(d) + TEST_TRAIN_RATIO) * d.var(ddof=1)))
    t = mean / se if se > 0 else (0.0 if mean == 0 else np.sign(mean) * np.inf)
    p = float(2 * stats.t.sf(abs(t), len(d) - 1)) if se > 0 else (1.0 if mean == 0 else 0.0)
    return mean, se, float(t), p


def mcnemar_exact(a_only: int, b_only: int) -> float:
    n = a_only + b_only
    if n == 0:
        return 1.0
    k = min(a_only, b_only)
    return float(min(1.0, 2 * stats.binom.cdf(k, n, 0.5)))


def group_weights(groups: np.ndarray, rng) -> np.ndarray:
    """(N_BOOT, n) image weights: whole groups drawn with replacement."""
    uniq, inv = np.unique(groups, return_inverse=True)
    counts = np.stack(
        [
            np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))
            for _ in range(N_BOOT)
        ]
    )
    return counts[:, inv].astype(np.float64)


def bootstrap_ci(y, yhat_by_repeat, W) -> dict:
    """Percentile intervals of the mean over repeats of accuracy, balanced accuracy, macro-F1."""
    out = {"accuracy": [], "balanced_accuracy": [], "macro_f1": []}
    for w in W:
        vals = [scores(confusion(y, yh, w)) for yh in yhat_by_repeat]
        for key in out:
            out[key].append(np.mean([v[key] for v in vals]))
    return {k: np.quantile(np.array(v), [0.025, 0.975]) for k, v in out.items()}


# ----------------------------------------------------------------------------- validation


def oof_by_repeat(df: pd.DataFrame, relpaths: list[str]):
    """{repeat: (y, yhat, P, fold)} with rows in the order of ``relpaths``."""
    out = {}
    for r, g in df.groupby("repeat"):
        g = g.set_index("relpath").loc[relpaths]
        y, yhat, P = as_arrays(g.reset_index())
        out[int(r)] = (y, yhat, P, g.fold.astype(int).to_numpy())
    return out


def validation(rng) -> dict:
    split = C.read_csv(C.RESULTS / "data/split.csv")
    dev = split[split.split == "train"].reset_index(drop=True)
    relpaths = dev.relpath.tolist()
    groups = dev.group_id.to_numpy()
    W = group_weights(groups, rng)
    val = C.read_csv(C.RESULTS / "validation/oof_predictions.csv")
    sel = C.read_csv(C.RESULTS / "selection/oof_predictions.csv")
    oof = {m: oof_by_repeat(g, relpaths) for m, g in pd.concat([val, sel]).groupby("model_id")}
    for m, rep in oof.items():  # labels and folds agree with the split everywhere
        for r, (y, _, _, fold) in rep.items():
            assert (y == dev.label.map(IDX).to_numpy()).all(), (m, r)
            assert (fold == dev[f"fold_r{r}"].astype(int).to_numpy()).all(), (m, r)

    # ensembles and controls rebuilt from their members
    choice = json.loads((C.RESULTS / "selection/choice.json").read_text())
    y = dev.label.map(IDX).to_numpy()
    repeats = sorted(oof["cnn"])
    rebuilt = {}
    temps_rows = []
    for name, spec in choice["ensembles"].items():
        members = spec["members"]
        for m in members:  # refit the leave-one-repeat-out temperatures ourselves
            for k, r in enumerate(repeats):
                others = [q for q in repeats if q != r]
                P = np.concatenate([oof[m][q][2] for q in others])
                mine = fit_temperature(P, np.tile(y, len(others)))
                temps_rows.append(
                    {
                        "ensemble": name,
                        "member": m,
                        "held_out_repeat": r,
                        "saved": spec["cv_temperatures"][m][k],
                        "refit": mine,
                    }
                )
        for kind in ("tempered", "untempered"):
            mid = name if kind == "tempered" else f"{name}-untempered"
            rebuilt[mid] = {}
            for k, r in enumerate(repeats):
                Ps = [
                    temper(oof[m][r][2], spec["cv_temperatures"][m][k])
                    if kind == "tempered"
                    else oof[m][r][2]
                    for m in members
                ]
                P = np.mean(Ps, axis=0)
                rebuilt[mid][r] = (y, P.argmax(1), P, oof["cnn"][r][3])
    ctl = choice["ensembles"]["ens-cnn-mlp-logreg"]["cv_temperatures"]
    rebuilt["ctl-mlp-logreg"] = {}
    for k, r in enumerate(repeats):
        P = np.mean([temper(oof[m][r][2], ctl[m][k]) for m in ("mlp", "logreg")], axis=0)
        rebuilt["ctl-mlp-logreg"][r] = (y, P.argmax(1), P, oof["cnn"][r][3])
    for name in choice["ensembles"]:  # rebuilt ensembles must predict what was saved
        saved_pred = np.concatenate([oof[name][r][1] for r in repeats])
        mine = np.concatenate([rebuilt[name][r][1] for r in repeats])
        Pm = np.concatenate([rebuilt[name][r][2] for r in repeats])
        top2 = np.sort(Pm, axis=1)[:, -2:]
        close = (top2[:, 1] - top2[:, 0]) < 1e-4
        diff = saved_pred != mine
        check(
            "validation",
            "selection/oof_predictions.csv",
            name,
            "rebuilt ensemble: predictions differing",
            0,
            int((diff & ~close).sum()),
            0,
            note=f"{int((diff & close).sum())} differ where the top two are < 1e-4 apart",
        )
        Ps = np.concatenate([oof[name][r][2] for r in repeats])
        check(
            "validation",
            "selection/oof_predictions.csv",
            name,
            "rebuilt ensemble: max |p - saved|",
            0,
            float(np.abs(Pm - Ps).max()),
            2e-5,
            note="saved and member probabilities are rounded to 6 decimals",
        )
    trow = pd.DataFrame(temps_rows)
    trow["rel_diff"] = (trow.refit - trow.saved).abs() / trow.saved
    for r in trow.itertuples():
        check(
            "validation",
            "selection/choice.json",
            f"{r.ensemble}:{r.member}",
            f"cv temperature r{r.held_out_repeat}",
            r.saved,
            r.refit,
            2e-3 * r.saved,
            note="refit on rounded probabilities (CNN saved at 6 decimals)",
        )
    oof |= {k: v for k, v in rebuilt.items() if k not in oof}

    summary = {}
    for m, rep in oof.items():
        per = {r: scores(confusion(y, yh)) for r, (y, yh, _, _) in rep.items()}
        folds = {
            (r, f): float(np.mean(yh[fold == f] == y[fold == f]))
            for r, (y, yh, _, fold) in rep.items()
            for f in sorted(set(fold))
        }
        ll = [log_loss_point_and_bounds(y, P) for (y, _, P, _) in rep.values()]
        br = [brier_point_and_bounds(y, P) for (y, _, P, _) in rep.values()]
        summary[m] = {
            "accuracy_mean": np.mean([s["accuracy"] for s in per.values()]),
            "accuracy_sd_repeats": np.std([s["accuracy"] for s in per.values()], ddof=1),
            "balanced_accuracy_mean": np.mean([s["balanced_accuracy"] for s in per.values()]),
            "macro_f1_mean": np.mean([s["macro_f1"] for s in per.values()]),
            "accuracy_sd_folds": np.std(list(folds.values()), ddof=1),
            "log_loss": tuple(np.mean([x[i] for x in ll]) for i in range(3)),
            "brier": tuple(np.mean([x[i] for x in br]) for i in range(3)),
            "precision": np.mean([s["precision"] for s in per.values()], axis=0),
            "recall": np.mean([s["recall"] for s in per.values()], axis=0),
            "f1": np.mean([s["f1"] for s in per.values()], axis=0),
            "confusion": np.mean([confusion(y, yh) for (y, yh, _, _) in rep.values()], axis=0),
            "folds": folds,
            "ci": bootstrap_ci(rep[0][0], [rep[r][1] for r in sorted(rep)], W),
        }
    compare_validation_tables(summary)
    temperature_effect(oof, choice, y, repeats, dev)
    return summary


def compare_validation_tables(S: dict) -> None:
    def summary_rows(path, models=None):
        t = C.read_csv(C.RESULTS / path)
        for r in t.to_dict("records"):
            m = r["model_id"]
            if models and m not in models:
                continue
            s = S[m]
            for q in ("accuracy_mean", "balanced_accuracy_mean", "macro_f1_mean"):
                check("validation", path, m, q, r[q], s[q], 1e-9)
            if "accuracy_sd_repeats" in r:
                check(
                    "validation",
                    path,
                    m,
                    "accuracy_sd_repeats",
                    r["accuracy_sd_repeats"],
                    s["accuracy_sd_repeats"],
                    1e-9,
                )
            if "accuracy_sd_folds" in r:
                check(
                    "validation",
                    path,
                    m,
                    "accuracy_sd_folds",
                    r["accuracy_sd_folds"],
                    s["accuracy_sd_folds"],
                    1e-9,
                )
            for q, key in (("log_loss_mean", "log_loss"), ("brier_mean", "brier")):
                if q in r and r[q] != "":
                    pt, lo, hi = s[key]
                    check(
                        "validation",
                        path,
                        m,
                        q,
                        r[q],
                        pt,
                        1e-12,
                        lo=lo,
                        hi=hi,
                        note="saved value must lie in the interval allowed by 6-decimal rounding",
                    )
            for q in ("accuracy", "balanced_accuracy", "macro_f1"):
                for side, j in (("ci_low", 0), ("ci_high", 1)):
                    col = f"{q}_{side}"
                    if col in r and r[col] != "":
                        check(
                            "validation",
                            path,
                            m,
                            col,
                            r[col],
                            S[m]["ci"][q][j],
                            CI_TOL["validation"],
                            note="our group bootstrap: 10,000 draws, another random stream",
                        )

    summary_rows("validation/metrics_summary.csv")
    summary_rows("selection/metrics_summary.csv")
    cnn = C.read_csv(C.RESULTS / "cnn/metrics_summary.csv").iloc[0].to_dict()
    cnn["model_id"] = "cnn"
    for q in (
        "accuracy_mean",
        "balanced_accuracy_mean",
        "macro_f1_mean",
        "accuracy_sd_repeats",
        "accuracy_sd_folds",
    ):
        check("validation", "cnn/metrics_summary.csv", "cnn", q, cnn[q], S["cnn"][q], 1e-9)
    for path, model_col in (
        ("validation/per_class.csv", True),
        ("selection/per_class.csv", True),
        ("cnn/per_class.csv", False),
    ):
        t = C.read_csv(C.RESULTS / path)
        for r in t.to_dict("records"):
            m = r["model_id"] if model_col else "cnn"
            k = IDX[r["class"]]
            for q in ("precision", "recall", "f1"):
                check("validation", path, m, f"{q}:{r['class']}", r[q], S[m][q][k], 1e-9)
    for path, model_col in (
        ("validation/confusion.csv", True),
        ("selection/confusion.csv", True),
        ("cnn/confusion.csv", False),
    ):
        t = C.read_csv(C.RESULTS / path)
        for r in t.to_dict("records"):
            m = r["model_id"] if model_col else "cnn"
            check(
                "validation",
                path,
                m,
                f"confusion:{r['true']}->{r['pred']}",
                r["mean_count"],
                S[m]["confusion"][IDX[r["true"]], IDX[r["pred"]]],
                1e-9,
            )
    for path, model_col in (("validation/fold_metrics.csv", True), ("cnn/fold_metrics.csv", False)):
        t = C.read_csv(C.RESULTS / path)
        for r in t.to_dict("records"):
            m = r["model_id"] if model_col else "cnn"
            check(
                "validation",
                path,
                m,
                f"fold r{r['repeat']}f{r['fold']}",
                r["accuracy"],
                S[m]["folds"][(int(r["repeat"]), int(r["fold"]))],
                1e-12,
            )
    # paired comparisons (corrected resampled t + Holm)
    for path in ("validation/comparison.csv", "selection/comparison.csv"):
        t = C.read_csv(C.RESULTS / path)
        ref = t[t.is_reference == "True"].model_id.iloc[0]
        others = t[t.is_reference != "True"]
        res = {}
        for m in others.model_id:
            keys = sorted(set(S[m]["folds"]) & set(S[ref]["folds"]))
            d = [S[ref]["folds"][k] - S[m]["folds"][k] for k in keys]
            res[m] = corrected_t(d)
        adj = dict(zip(res, holm([v[3] for v in res.values()]), strict=True))
        for r in others.to_dict("records"):
            m = r["model_id"]
            mean, se, tt, p = res[m]
            check("validation", path, m, f"mean_diff vs {ref}", r["mean_diff"], mean, 1e-12)
            check("validation", path, m, "corrected se", r["se"], se, 1e-9)
            check("validation", path, m, "t", r["t"], tt, 1e-6)
            check("validation", path, m, "p", r["p"], p, 1e-6)
            check("validation", path, m, "p_holm", r["p_holm"], adj[m], 1e-6)
    choice = json.loads((C.RESULTS / "selection/choice.json").read_text())
    for block in ("default", "main_nn"):
        best = choice[block]["best"]
        for m, (lead, se) in choice[block]["windows"].items():
            keys = sorted(set(S[m]["folds"]) & set(S[best]["folds"]))
            d = np.array([S[best]["folds"][k] - S[m]["folds"][k] for k in keys])
            mine_se = (
                float(np.sqrt((1 / len(d) + TEST_TRAIN_RATIO) * d.var(ddof=1)))
                if m != best
                else 0.0
            )
            check(
                "validation",
                "selection/choice.json",
                m,
                f"{block}: lead over best",
                lead,
                d.mean() if m != best else 0.0,
                1e-12,
            )
            check(
                "validation",
                "selection/choice.json",
                m,
                f"{block}: corrected se",
                se,
                mine_se,
                1e-9,
            )
            check(
                "validation",
                "selection/choice.json",
                m,
                f"{block}: accuracy",
                choice[block]["acc"][m],
                S[m]["accuracy_mean"],
                1e-12,
            )
            check(
                "validation",
                "selection/choice.json",
                m,
                f"{block}: balanced accuracy",
                choice[block]["bacc"][m],
                S[m]["balanced_accuracy_mean"],
                1e-9,
            )


def temperature_effect(oof, choice, y, repeats, dev) -> None:
    """How much does fitting the ensemble temperatures on other repeats (same images) help?
    Compare with fits that never see the scored images (other repeats minus the scored fold,
    and the other folds of the same repeat)."""
    rows = []
    for name, spec in choice["ensembles"].items():
        members = spec["members"]
        acc = {"as_saved": [], "other_repeats_minus_fold": [], "same_repeat_other_folds": []}
        bacc = {k: [] for k in acc}
        for r in repeats:
            fold = oof["cnn"][r][3]
            preds = {k: np.empty(len(y), dtype=int) for k in acc}
            for f in sorted(set(fold)):
                rows_f = fold == f
                for scheme in acc:
                    Ps = []
                    for m in members:
                        if scheme == "as_saved":
                            t = spec["cv_temperatures"][m][repeats.index(r)]
                        elif scheme == "other_repeats_minus_fold":
                            others = [q for q in repeats if q != r]
                            keep = ~rows_f
                            P = np.concatenate([oof[m][q][2][keep] for q in others])
                            t = fit_temperature(P, np.tile(y[keep], len(others)))
                        else:
                            keep = ~rows_f
                            t = fit_temperature(oof[m][r][2][keep], y[keep])
                        Ps.append(temper(oof[m][r][2][rows_f], t))
                    preds[scheme][rows_f] = np.mean(Ps, axis=0).argmax(1)
            for scheme in acc:
                s = scores(confusion(y, preds[scheme]))
                acc[scheme].append(s["accuracy"])
                bacc[scheme].append(s["balanced_accuracy"])
        for scheme in acc:
            rows.append(
                {
                    "ensemble": name,
                    "temperature_fit": scheme,
                    "accuracy_mean": np.mean(acc[scheme]),
                    "balanced_accuracy_mean": np.mean(bacc[scheme]),
                }
            )
    pd.DataFrame(rows).to_csv(C.AUDIT / "temperature_check.csv", index=False, float_format="%.6f")
    print(pd.DataFrame(rows).to_string())


# ----------------------------------------------------------------------------- test


def test(rng) -> None:
    split = C.read_csv(C.RESULTS / "data/split.csv")
    tst = split[split.split == "test"].reset_index(drop=True)
    relpaths = tst.relpath.tolist()
    W = group_weights(tst.group_id.to_numpy(), rng)
    P_all = C.read_csv(C.RESULTS / "test/predictions.csv")
    base = C.read_csv(C.RESULTS / "test/predictions_baselines.csv")
    deg = C.read_csv(C.RESULTS / "test/predictions_degraded.csv")
    pred = {
        m: g.set_index("relpath").loc[relpaths].reset_index()
        for m, g in pd.concat([P_all, base]).groupby("model_id")
    }
    y = tst.label.map(IDX).to_numpy()
    for m, g in pred.items():
        assert (as_arrays(g)[0] == y).all(), m
    choice = json.loads((C.RESULTS / "selection/choice.json").read_text())
    # rebuilt test ensembles (deploy temperatures) and cnn-x3
    for name, spec in choice["ensembles"].items():
        Pm = np.mean(
            [
                temper(as_arrays(pred[m])[2], spec["deploy_temperatures"][m])
                for m in spec["members"]
            ],
            axis=0,
        )
        _, yhat, Ps = as_arrays(pred[name])
        top2 = np.sort(Pm, axis=1)[:, -2:]
        close = (top2[:, 1] - top2[:, 0]) < 1e-4
        diff = Pm.argmax(1) != yhat
        check(
            "test",
            "test/predictions.csv",
            name,
            "rebuilt ensemble: predictions differing",
            0,
            int((diff & ~close).sum()),
            0,
            note=f"{int((diff & close).sum())} differ where the top two are < 1e-4 apart",
        )
        bounds = [
            tempered_interval(as_arrays(pred[m])[2], spec["deploy_temperatures"][m])
            for m in spec["members"]
        ]
        lo = np.mean([b[0] for b in bounds], axis=0) - ROUND
        hi = np.mean([b[1] for b in bounds], axis=0) + ROUND
        outside = int(((Ps < lo) | (Ps > hi)).sum())
        check(
            "test",
            "test/predictions.csv",
            name,
            "saved ensemble probabilities outside the rounding bounds",
            0,
            outside,
            0,
            note=f"members saved at 6 decimals; T > 1 inflates near-zero values (max |rebuilt - saved| = {np.abs(Pm - Ps).max():.4g})",
        )
    x3 = np.mean([as_arrays(pred[m])[2] for m in ("cnn", "cnn-seed1", "cnn-seed2")], axis=0)
    check(
        "test",
        "test/predictions.csv",
        "cnn-x3",
        "rebuilt mean of 3 seeds: max |p - saved|",
        0,
        float(np.abs(x3 - as_arrays(pred["cnn-x3"])[2]).max()),
        2e-6,
    )
    check(
        "test",
        "test/predictions.csv",
        "cnn-x3",
        "rebuilt mean of 3 seeds: predictions differing",
        0,
        int((x3.argmax(1) != as_arrays(pred["cnn-x3"])[1]).sum()),
        0,
    )

    summ = C.read_csv(C.RESULTS / "test/metrics_summary.csv")
    for r in summ.to_dict("records"):
        m = r["model_id"]
        yy, yhat, P = as_arrays(pred[m])
        s = scores(confusion(yy, yhat))
        check(
            "test",
            "test/metrics_summary.csv",
            m,
            "n_correct",
            r["n_correct"],
            int((yhat == yy).sum()),
            0,
        )
        check("test", "test/metrics_summary.csv", m, "n_images", r["n_images"], len(yy), 0)
        for q in ("accuracy", "balanced_accuracy", "macro_f1"):
            check("test", "test/metrics_summary.csv", m, q, r[q], s[q], 1e-9)
        pt, lo, hi = log_loss_point_and_bounds(yy, P)
        check(
            "test",
            "test/metrics_summary.csv",
            m,
            "log_loss",
            r["log_loss"],
            pt,
            1e-12,
            lo=lo,
            hi=hi,
        )
        pt, lo, hi = brier_point_and_bounds(yy, P)
        check("test", "test/metrics_summary.csv", m, "brier", r["brier"], pt, 1e-12, lo=lo, hi=hi)
        ci = bootstrap_ci(yy, [yhat], W)
        for q in ("accuracy", "balanced_accuracy", "macro_f1"):
            for side, j in (("ci_low", 0), ("ci_high", 1)):
                if r.get(f"{q}_{side}", "") != "":
                    check(
                        "test",
                        "test/metrics_summary.csv",
                        m,
                        f"{q}_{side}",
                        r[f"{q}_{side}"],
                        ci[q][j],
                        CI_TOL["test"],
                        note="our group bootstrap: 10,000 draws, another random stream",
                    )
    for r in C.read_csv(C.RESULTS / "test/per_class.csv").to_dict("records"):
        m, k = r["model_id"], IDX[r["class"]]
        yy, yhat, _ = as_arrays(pred[m])
        s = scores(confusion(yy, yhat))
        for q in ("precision", "recall", "f1"):
            check("test", "test/per_class.csv", m, f"{q}:{r['class']}", r[q], s[q][k], 1e-9)
        check(
            "test",
            "test/per_class.csv",
            m,
            f"support:{r['class']}",
            r["support"],
            s["support"][k],
            0,
        )
    for r in C.read_csv(C.RESULTS / "test/confusion.csv").to_dict("records"):
        yy, yhat, _ = as_arrays(pred[r["model_id"]])
        check(
            "test",
            "test/confusion.csv",
            r["model_id"],
            f"confusion:{r['true']}->{r['pred']}",
            r["count"],
            confusion(yy, yhat)[IDX[r["true"]], IDX[r["pred"]]],
            0,
        )
    # McNemar (exact) for every pair, Holm over all pairs and over the pairs with the default
    mc = C.read_csv(C.RESULTS / "test/mcnemar.csv")
    correct = {m: as_arrays(pred[m])[1] == y for m in pred}
    p_all = {}
    for r in mc.to_dict("records"):
        a, b = r["model_a"], r["model_b"]
        a_only = int((correct[a] & ~correct[b]).sum())
        b_only = int((correct[b] & ~correct[a]).sum())
        check("test", "test/mcnemar.csv", f"{a} vs {b}", "a_only", r["a_only"], a_only, 0)
        check("test", "test/mcnemar.csv", f"{a} vs {b}", "b_only", r["b_only"], b_only, 0)
        p_all[(a, b)] = mcnemar_exact(a_only, b_only)
        check("test", "test/mcnemar.csv", f"{a} vs {b}", "p", r["p"], p_all[(a, b)], 1e-9)
    keys = list(p_all)
    adj_all = dict(zip(keys, holm([p_all[k] for k in keys]), strict=True))
    vs = [k for k, r in zip(keys, mc.to_dict("records"), strict=True) if r["vs_default"] == "True"]
    adj_vs = dict(zip(vs, holm([p_all[k] for k in vs]), strict=True))
    for k, r in zip(keys, mc.to_dict("records"), strict=True):
        check(
            "test",
            "test/mcnemar.csv",
            f"{k[0]} vs {k[1]}",
            "p_holm_all",
            r["p_holm_all"],
            adj_all[k],
            1e-9,
        )
        if r["vs_default"] == "True":
            check(
                "test",
                "test/mcnemar.csv",
                f"{k[0]} vs {k[1]}",
                "p_holm_vs_default",
                r["p_holm_vs_default"],
                adj_vs[k],
                1e-9,
            )
    # degraded pictures, original labels
    dpred = {
        m: g.set_index("relpath").loc[relpaths].reset_index() for m, g in deg.groupby("model_id")
    }
    el = IDX["Electrical-damage"]
    for r in C.read_csv(C.RESULTS / "test/robustness.csv").to_dict("records"):
        m = r["model_id"]
        g = pred[m] if r["condition"] == "normal" else dpred[m]
        yy, yhat, _ = as_arrays(g)
        s = scores(confusion(yy, yhat))
        other = yy != el
        check(
            "test",
            "test/robustness.csv",
            m,
            f"{r['condition']}: accuracy",
            r["accuracy"],
            s["accuracy"],
            1e-12,
        )
        check(
            "test",
            "test/robustness.csv",
            m,
            f"{r['condition']}: balanced_accuracy",
            r["balanced_accuracy"],
            s["balanced_accuracy"],
            1e-9,
        )
        check(
            "test",
            "test/robustness.csv",
            m,
            f"{r['condition']}: false_electrical_rate",
            r["false_electrical_rate"],
            float(np.mean(yhat[other] == el)),
            1e-12,
        )
    cop = C.read_csv(C.RESULTS / "test/predictions_copies.csv")
    exc = C.read_csv(C.RESULTS / "test/predictions_excluded.csv")
    for r in C.read_csv(C.RESULTS / "test/original_labels.csv").to_dict("records"):
        m = r["model_id"]
        for col_n, col_a, df in (
            ("copies_n", "copies_original_labels", cop),
            ("excluded_n", "excluded_original_labels", exc),
        ):
            g = df[df.model_id == m]
            check("test", "test/original_labels.csv", m, col_n, r[col_n], len(g), 0)
            check(
                "test",
                "test/original_labels.csv",
                m,
                col_a,
                r[col_a],
                float(np.mean(g.label == g.pred)),
                1e-12,
            )
        check(
            "test",
            "test/original_labels.csv",
            m,
            "test_final_labels",
            r["test_final_labels"],
            float(np.mean(as_arrays(pred[m])[1] == y)),
            1e-12,
        )


def main() -> None:
    C.AUDIT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261215 + 4)
    validation(rng)
    test(rng)
    out = pd.DataFrame(ROWS)
    out.to_csv(C.AUDIT / "metrics_check.csv", index=False, float_format="%.12g")
    print(f"{len(out)} comparisons; failed {int((~out.passed).sum())}")
    print(out.groupby(["area", "source"]).passed.agg(["size", "sum"]).to_string())
    bad = out[~out.passed]
    if len(bad):
        print(bad.head(40).to_string())


if __name__ == "__main__":
    main()
