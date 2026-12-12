# ruff: noqa: I001, E501  (_common must be imported first; report strings are long)
"""S4: audit the hyperparameter searches from their saved records (nothing is rerun).

Re-applies the selection rule D20 with our own code to the raw search records
(data/interim/s2/trials/*.jsonl, the Optuna study records, the CNN run store) and checks that it
picks the frozen configs; profiles every numeric or ordinal axis to show whether the chosen
value sits at the edge of the searched range; and checks that no search record contains a test
picture. Writes results/audit/tuning_check.csv and results/audit/tuning_edges.csv.

    uv run python audit/tuning_check.py
"""

from __future__ import annotations

import _common as C

import hashlib
import json
import sqlite3

import numpy as np
import pandas as pd
import yaml

TTR = 0.25  # n_test / n_train of 5-fold CV
S2 = C.ROOT / "data/interim/s2"
STORE = C.ROOT / "data/interim/s3/runs"
ALGOS = ["logreg", "svm", "knn", "dtree", "mlp"]
CHECKS: list[dict] = []
EDGES: list[dict] = []


def check(item, expected, found, note=""):
    CHECKS.append(
        {
            "item": item,
            "expected": str(expected),
            "found": str(found),
            "match": expected == found,
            "note": note,
        }
    )


def canonical(config: dict) -> str:
    return json.dumps(config, sort_keys=True)


def d20(records: list[dict]) -> dict:
    """Our implementation of D20: best = highest mean accuracy (exact ties: smallest canonical
    config); tied = mean paired fold difference to the best <= its corrected SE; chosen = highest
    balanced accuracy among the tied (exact ties: smallest canonical config)."""
    best = min(records, key=lambda r: (-r["acc_mean"], canonical(r["config"])))
    fb = np.asarray(best["fold_acc"], dtype=np.float64)
    tied = []
    for r in records:
        d = fb - np.asarray(r["fold_acc"], dtype=np.float64)
        se = np.sqrt((1 / len(d) + TTR) * d.var(ddof=1)) if r is not best else 0.0
        if r is best or d.mean() <= se:
            tied.append(r)
    chosen = min(tied, key=lambda r: (-r["bacc_mean"], canonical(r["config"])))
    return {"best": best, "tied": tied, "chosen": chosen}


# ----------------------------------------------------------------------------- S2 records


def s2_records(algo: str, stage: str = "tune") -> list[dict]:
    if algo == "mlp" and stage == "tune":
        con = sqlite3.connect(f"file:{S2 / 'optuna.sqlite3'}?mode=ro", uri=True)
        rows = con.execute(
            "select a.value_json, t.state from trial_user_attributes a join trials t "
            "on a.trial_id = t.trial_id where a.key = 'record'"
        ).fetchall()
        return [
            json.loads(json.loads(v)) if isinstance(json.loads(v), str) else json.loads(v)
            for v, _ in rows
        ]
    out = []
    for path in sorted((S2 / "trials" / stage / algo).glob("*.jsonl")):
        out += [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return out


def frozen(algo: str) -> dict:
    return yaml.safe_load((C.ROOT / f"configs/models/frozen/{algo}.yaml").read_text())


def audit_s2() -> None:
    sel = json.loads((C.RESULTS / "tuning/selection.json").read_text())
    for algo in ALGOS:
        recs = s2_records(algo)
        csv = pd.read_csv(C.RESULTS / f"tuning/tuning_{algo}.csv")
        check(f"{algo}: trials in the record store vs results/tuning CSV", len(csv), len(recs))
        check(
            f"{algo}: same mean accuracies in store and CSV",
            sorted(np.round(csv.acc_mean, 9)),
            sorted(np.round([r["acc_mean"] for r in recs], 9)),
        )
        fz = frozen(algo)
        res = d20(recs)
        check(
            f"{algo}: D20 chosen config = frozen config",
            canonical(fz["config"]),
            canonical(res["chosen"]["config"]),
        )
        check(f"{algo}: best hash", fz["evidence"]["best_hash"], res["best"].get("hash"))
        check(
            f"{algo}: best accuracy",
            round(fz["evidence"]["best_acc_mean"], 12),
            round(res["best"]["acc_mean"], 12),
        )
        check(f"{algo}: tie-set size", fz["evidence"]["tie_set_size"], len(res["tied"]))
        check(f"{algo}: chosen hash", fz["evidence"]["trial_hash"], res["chosen"].get("hash"))
        common = [r for r in recs if r["config"]["feature"] == sel["common_feature"]]
        rc = d20(common)
        check(
            f"{algo}-common: D20 chosen within the common feature = frozen",
            canonical(fz["config"]),
            canonical(rc["chosen"]["config"]),
        )
        edges_s2(algo, recs, res["chosen"]["config"])
    # feature screening: the score of a feature set = accuracy of the D20 choice within it
    fs = pd.read_csv(C.RESULTS / "tuning/feature_scores.csv")
    scores = {}
    for algo in ALGOS:
        by_feat: dict[str, list] = {}
        for r in s2_records(algo, "screen"):
            by_feat.setdefault(r["config"]["feature"], []).append(r)
        for feat, rs in by_feat.items():
            scores[(algo, feat)] = d20(rs)["chosen"]["acc_mean"]
    mism = 0
    for r in fs.to_dict("records"):
        for algo in ALGOS:
            if algo in r and not pd.isna(r[algo]) and (algo, r["feature"]) in scores:
                mism += abs(r[algo] - scores[(algo, r["feature"])]) > 1e-12
    check(
        "screening: feature scores recomputed from the screening records",
        0,
        int(mism),
        note=f"{len(scores)} (algorithm, feature) cells",
    )
    feats = sorted({f for _, f in scores})
    mean = {f: np.mean([scores[(a, f)] for a in ALGOS if (a, f) in scores]) for f in feats}
    full = {f: v for f, v in mean.items() if all((a, f) in scores for a in ALGOS)}
    check(
        "screening: common feature = highest mean over the five algorithms",
        sel["common_feature"],
        max(full, key=full.get),
    )
    # top two per algorithm: the D20 choice over all feature sets, then the best from another backbone
    for algo in ALGOS:
        cands = []
        for feat in feats:
            if (algo, feat) in scores:
                by = [r for r in s2_records(algo, "screen") if r["config"]["feature"] == feat]
                cands.append(dict(d20(by)["chosen"], feature=feat))
        first = d20(cands)["chosen"]["feature"]
        fam = lambda f: f.split("@")[0].split("+")[0]  # noqa: E731  (backbone or feature family)
        rest = [c for c in cands if fam(c["feature"]) != fam(first)]
        second = d20(rest)["chosen"]["feature"] if rest else None
        check(
            f"{algo}: top-two feature sets for tuning",
            sel["algorithms"][algo]["top2"],
            [first, second],
            note="family = text before '@' (and before '+' for concatenations)",
        )


def edges_s2(algo: str, recs: list[dict], chosen: dict) -> None:
    """Where the chosen value sits on each numeric or ordinal axis (same feature and same
    categorical settings as the chosen config where the axis depends on them)."""
    df = pd.DataFrame(
        [dict(r["config"], acc_mean=r["acc_mean"], wall_s=r.get("wall_s", np.nan)) for r in recs]
    )
    df = df[df.feature == chosen["feature"]]
    axes = {
        "logreg": ["C"],
        "svm": ["C", "gamma_mult"],
        "knn": ["k"],
        "dtree": ["ccp_alpha", "pca"],
        "mlp": ["width", "layers", "batch", "epochs", "alpha", "lr"],
    }[algo]
    if algo == "mlp":
        df["width"] = df.hidden.map(lambda h: h[0])
        df["layers"] = df.hidden.map(len)
        chosen = dict(chosen, width=chosen["hidden"][0], layers=len(chosen["hidden"]))
    if algo == "dtree":
        df["pca"] = df.prep.map(lambda p: int(p.split("pca")[1]) if "pca" in str(p) else 0)
        chosen = dict(
            chosen, pca=int(chosen["prep"].split("pca")[1]) if "pca" in chosen["prep"] else 0
        )
    if algo == "svm":
        df = df[df.kernel == chosen["kernel"]]
    space = yaml.safe_load((C.ROOT / "configs/models/search.yaml").read_text())
    for ax in axes:
        col = df[ax].astype(float)
        levels = np.sort(col.unique())
        v = float(chosen[ax])
        prof = df.groupby(col).acc_mean.agg(["max", "median", "size"])
        lo, hi = levels.min(), levels.max()
        if algo == "mlp" and ax in ("alpha", "lr", "epochs"):  # continuous TPE ranges
            spec = space["tuning"]["mlp"]["space"][ax]
            bounds = spec.get("log_uniform") or spec.get("int")
            lo, hi = float(bounds[0]), float(bounds[1])
            if ax == "epochs":
                prof = df.groupby(pd.cut(col, [49, 100, 150, 200, 250, 301])).acc_mean.agg(
                    ["max", "median", "size"]
                )
            else:
                prof = df.groupby(pd.qcut(col, 5, duplicates="drop")).acc_mean.agg(
                    ["max", "median", "size"]
                )
        at_edge = "low" if v <= lo else "high" if v >= hi else ""
        if algo == "mlp" and ax in ("alpha", "lr"):
            frac = (np.log(v) - np.log(lo)) / (np.log(hi) - np.log(lo))
            at_edge = "low" if frac < 0.05 else "high" if frac > 0.95 else ""
        if algo == "mlp" and ax == "epochs":
            at_edge = (
                "high" if v >= hi - 0.1 * (hi - lo) else "low" if v <= lo + 0.1 * (hi - lo) else ""
            )
        best_level = prof["max"].idxmax()
        EDGES.append(
            {
                "model": algo,
                "axis": ax,
                "levels_or_range": f"{lo:g}..{hi:g}"
                if len(levels) > 12
                else " ".join(f"{x:g}" for x in levels),
                "chosen": v,
                "at_edge": at_edge,
                "level_with_best_accuracy": str(best_level),
                "profile_max_acc": "; ".join(
                    f"{k}: {m:.4f} (n={n})" for k, (m, _, n) in prof.iterrows()
                ),
                "mean_trial_wall_s": float(np.nanmean(df.wall_s)) if "wall_s" in df else np.nan,
            }
        )


# ----------------------------------------------------------------------------- CNN


def fold_acc_list(s) -> list[float]:
    return json.loads(s) if isinstance(s, str) else list(s)


def audit_cnn() -> None:
    sc = pd.read_csv(C.RESULTS / "cnn/screening.csv")
    st = json.loads((C.RESULTS / "cnn/selection.json").read_text())
    frozen_cnn = yaml.safe_load((C.ROOT / "configs/models/cnn_frozen.yaml").read_text())

    def recs(df):
        return [
            {
                "config": {"hash": r.config_hash},
                "hash": r.config_hash,
                "acc_mean": r.acc_mean,
                "bacc_mean": r.bacc_mean,
                "fold_acc": fold_acc_list(r.fold_acc),
            }
            for r in df.itertuples()
        ]

    c1 = d20(recs(sc[sc.stage == "C1"]))
    check("CNN C1: D20 choice (5 backbones, repeat 0)", st["C1"]["chosen"], c1["chosen"]["hash"])
    check("CNN C1: tie set", sorted(st["C1"]["tie_set"]), sorted(r["hash"] for r in c1["tied"]))
    fac = pd.read_csv(C.RESULTS / "cnn/factors.csv")
    r0 = fac[fac.label.str.startswith("R0")].iloc[0]
    f0 = np.array(fold_acc_list(r0.fold_acc))
    adopted = {}
    for r in fac[~fac.label.str.startswith("R0")].itertuples():
        d = f0 - np.array(fold_acc_list(r.fold_acc))
        se = float(np.sqrt((1 / len(d) + TTR) * d.var(ddof=1)))
        tied = d.mean() <= se
        check(
            f"CNN C2 {r.label}: lead of R0 and its SE",
            (round(r.r0_lead, 6), round(r.corrected_se, 6)),
            (round(d.mean(), 6), round(se, 6)),
        )
        win = d20(recs(fac[fac.label.str.startswith("R0") | (fac.factor == r.factor)]))["chosen"][
            "hash"
        ]
        if win != r0.config_hash:
            adopted[r.factor] = r.level
        check(
            f"CNN C2 {r.label}: tied with R0",
            bool(r.tied_with_r0) if not pd.isna(r.tied_with_r0) else False,
            bool(tied),
        )
    check(
        "CNN C2: adopted levels",
        {k: str(v) for k, v in st["C2"]["chosen_levels"].items() if v is not None},
        {k: str(v).replace(".0", "") for k, v in adopted.items()},
    )
    c3 = sc[(sc.stage == "C3") & sc.label.str.startswith("finalist")]
    res = d20(recs(c3))
    check(
        "CNN C3: D20 on fresh repeats 1-4 (20 folds)",
        st["C3"]["decision"]["chosen"],
        res["chosen"]["hash"],
    )
    check("CNN C3 winner = frozen config hash", frozen_cnn["config_hash"], res["chosen"]["hash"])
    other = [r for r in recs(c3) if r["hash"] != res["best"]["hash"]][0]
    d = np.array(res["best"]["fold_acc"]) - np.array(other["fold_acc"])
    recorded = st["C3"]["decision"]["windows"][other["hash"]]
    mine = [float(d.mean()), float(np.sqrt((1 / len(d) + TTR) * d.var(ddof=1)))]
    check(
        "CNN C3: mean paired fold difference and SE as recorded (within 2e-6)",
        True,
        all(abs(a - b) <= 2e-6 for a, b in zip(recorded, mine, strict=True)),
        note=f"recorded {recorded}, recomputed {[round(x, 7) for x in mine]} from fold accuracies saved at 6 decimals",
    )
    audit_tta(frozen_cnn)
    # CNN edges: ordinal factors tried at two or three levels
    for ax, lv, v in (
        ("epochs", "15 30", 30),
        ("img_size", "224 288", 224),
        ("lr_mult", "0.3 1 3", 1),
        ("tta_scale", "1.0 1.15", 1.15),
        ("layer_decay", "none 0.75", "none"),
    ):
        edge = {
            "epochs": "high",
            "img_size": "low",
            "lr_mult": "",
            "tta_scale": "high",
            "layer_decay": "two levels",
        }[ax]
        EDGES.append(
            {
                "model": "cnn",
                "axis": ax,
                "levels_or_range": lv,
                "chosen": v,
                "at_edge": edge,
                "level_with_best_accuracy": "",
                "profile_max_acc": "",
                "mean_trial_wall_s": np.nan,
            }
        )


def audit_tta(frozen_cnn: dict) -> None:
    """D20 over the eight TTA variants, from the probabilities in the 25 fold records."""
    plan = yaml.safe_load((C.ROOT / "configs/models/cnn.yaml").read_text())
    split = C.read_csv(C.RESULTS / "data/split.csv")
    label = dict(zip(split.relpath, split.label, strict=True))
    seed = int(plan["seed"])
    per_var = {v: {"fold_acc": [], "y": [], "pred": []} for v in plan["variants"]}
    for r in range(5):
        for f in range(5):
            z = np.load(STORE / frozen_cnn["config_hash"] / f"s{seed}" / f"r{r}f{f}.npz")
            views = list(z["views"])
            y = np.array([C.CLASSES.index(label[p]) for p in z["relpaths"]])
            for v, names in plan["variants"].items():
                P = z["probs"][:, [views.index(n) for n in names]].mean(axis=1)
                pred = P.argmax(1)
                per_var[v]["fold_acc"].append(float(np.mean(pred == y)))
                per_var[v]["y"].append((r, y))
                per_var[v]["pred"].append((r, pred))
    recs = []
    for v, d in per_var.items():
        accs, baccs = [], []
        for r in range(5):
            y = np.concatenate([yy for rr, yy in d["y"] if rr == r])
            p = np.concatenate([pp for rr, pp in d["pred"] if rr == r])
            accs.append(np.mean(p == y))
            baccs.append(np.mean([np.mean(p[y == k] == k) for k in range(6)]))
        recs.append(
            {
                "config": {"variant": v},
                "hash": v,
                "acc_mean": float(np.mean(accs)),
                "bacc_mean": float(np.mean(baccs)),
                "fold_acc": d["fold_acc"],
            }
        )
    res = d20(recs)
    check(
        "CNN TTA: D20 over V1-V8 (25 folds)",
        frozen_cnn["eval_variant"]["name"],
        res["chosen"]["hash"],
    )
    check("CNN TTA: variants tied with the best (of 8)", 8, len(res["tied"]))
    tta = pd.read_csv(C.RESULTS / "cnn/tta.csv").set_index("variant")
    worst = max(abs(tta.loc[r["hash"], "accuracy"] - r["acc_mean"]) for r in recs)
    check(
        "CNN TTA: accuracies in tta.csv recomputed from the records (max |diff| <= 1e-12)",
        True,
        bool(worst <= 1e-12),
    )


# ----------------------------------------------------------------------------- no test in any search


def audit_no_test() -> None:
    split = C.read_csv(C.RESULTS / "data/split.csv")
    dev = split[split.split == "train"]
    test_rel = set(split[split.split == "test"].relpath)
    bad, n_rec, hashes_ok = 0, 0, 0
    for npz in STORE.glob("*/s*/r*f*.npz"):
        z = np.load(npz)
        meta = json.loads(npz.with_suffix(".json").read_text())
        n_rec += 1
        rels = set(z["relpaths"]) | set(z["cam_relpaths"]) | set(z["mask_relpaths"])
        bad += len(rels & test_rel)
        r, f = int(meta["repeat"]), int(meta["fold"])
        train = dev[dev[f"fold_r{r}"].astype(int) != f].relpath.tolist()
        ok = (
            hashlib.sha256("\n".join(train).encode("utf-8")).hexdigest()
            == meta["train_relpaths_sha256"]
        )
        val = set(dev[dev[f"fold_r{r}"].astype(int) == f].relpath)
        hashes_ok += ok and set(z["relpaths"]) == val
    check(
        "CNN run store: records whose scored pictures are exactly their dev fold and whose training-set hash matches the dev complement",
        n_rec,
        hashes_ok,
    )
    check("CNN run store: test pictures in any record (scored, Grad-CAM or masking)", 0, bad)
    for path in (
        C.RESULTS / "validation/oof_predictions.csv",
        C.RESULTS / "selection/oof_predictions.csv",
        C.RESULTS / "cnn/oof_predictions.csv",
    ):
        rel = set(C.read_csv(path).relpath)
        check(f"{path.relative_to(C.ROOT)}: test pictures", 0, len(rel & test_rel))
    gal = C.read_csv(C.ROOT / "configs/models/cnn_gallery.csv")
    col = "relpath" if "relpath" in gal else gal.columns[0]
    check("CNN Grad-CAM gallery: test pictures", 0, len(set(gal[col]) & test_rel))


def main() -> None:
    audit_s2()
    audit_cnn()
    audit_no_test()
    C.AUDIT.mkdir(parents=True, exist_ok=True)
    out = pd.DataFrame(CHECKS)
    out.to_csv(C.AUDIT / "tuning_check.csv", index=False)
    pd.DataFrame(EDGES).to_csv(C.AUDIT / "tuning_edges.csv", index=False, float_format="%.6g")
    print(out.to_string(max_colwidth=90))
    print(
        pd.DataFrame(EDGES)[
            ["model", "axis", "levels_or_range", "chosen", "at_edge", "level_with_best_accuracy"]
        ].to_string()
    )
    print(f"{len(out)} checks, {int((~out.match).sum())} mismatches")


if __name__ == "__main__":
    main()
