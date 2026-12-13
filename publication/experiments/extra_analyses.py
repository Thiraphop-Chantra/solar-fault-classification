"""Additional analyses of saved predictions and result tables, added for the paper (no model is
run, no test image is read, nothing is selected). Writes ``results/publication/``:

- ``action_groups.csv``: the default model's test predictions grouped by the maintenance action they
  would trigger (soiling, damage, clean, snow), with exact (Clopper-Pearson) 95 % intervals;
- ``class_exact_ci.csv``: exact intervals of the default's per-class test recall;
- ``paired_group_bootstrap.csv``: test accuracy difference of every model to the default, with a
  95 % percentile interval from a paired bootstrap over the split groups (the test images are not
  independent: 27 of them sit in 9 multi-image groups);
- ``extra_analyses.json``: the 95 % half-widths of the cross-validated accuracy differences to the
  MLP (corrected resampled t, 25 folds), an estimate of undetected same-scene test leaks from the
  audit's measured recall (and whether the first review had seen the leaked pairs), the largest
  change of the ensemble when its temperatures are refitted without the scored fold, the
  second-pass counts, and whether any second-pass review change touched a test image.

Run: ``uv run --no-sync python publication/experiments/extra_analyses.py``
"""

from __future__ import annotations

from solar_fault_classification import runtime

runtime.pin_math_threads()

import json  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from solar_fault_classification.paths import CLASSES, CONFIGS, RESULTS  # noqa: E402

OUT = RESULTS / "publication"
DEFAULT = "ens-cnn-mlp"
SEED = 20261215
N_BOOT = 2000
GROUPS = {
    "Bird-drop": "soiling",
    "Dusty": "soiling",
    "Clean": "clean",
    "Electrical-damage": "damage",
    "Physical-Damage": "damage",
    "Snow-Covered": "snow",
}


def exact_ci(k: int, n: int) -> tuple[float, float]:
    lo = 0.0 if k == 0 else float(stats.beta.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(0.975, k + 1, n - k))
    return lo, hi


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pred = pd.read_csv(RESULTS / "test" / "predictions.csv")
    d = pred[pred["model_id"] == DEFAULT].set_index("relpath")

    rows = []
    tg, pg = d["label"].map(GROUPS), d["pred"].map(GROUPS)
    for g in ("soiling", "damage", "clean", "snow"):
        m = tg == g
        k, n = int((pg[m] == g).sum()), int(m.sum())
        lo, hi = exact_ci(k, n)
        rows.append(
            {"group": g, "n": n, "correct_group": k, "ci_low": lo, "ci_high": hi}
            | {
                f"predicted_{h}": int((pg[m] == h).sum())
                for h in ("soiling", "damage", "clean", "snow")
            }
        )
    pd.DataFrame(rows).to_csv(OUT / "action_groups.csv", index=False)

    rows = []
    for c in CLASSES:
        m = d["label"] == c
        k, n = int((d.loc[m, "pred"] == c).sum()), int(m.sum())
        lo, hi = exact_ci(k, n)
        rows.append({"class": c, "n": n, "correct": k, "ci_low": lo, "ci_high": hi})
    pd.DataFrame(rows).to_csv(OUT / "class_exact_ci.csv", index=False)

    split = pd.read_csv(RESULTS / "data" / "split.csv").set_index("relpath")
    gid = split.loc[d.index, "group_id"].to_numpy()
    groups = np.unique(gid)
    members = {g: np.flatnonzero(gid == g) for g in groups}
    rng = np.random.default_rng(SEED)
    boots = [
        np.concatenate([members[g] for g in rng.choice(groups, len(groups), replace=True)])
        for _ in range(N_BOOT)
    ]
    dc = (d["pred"] == d["label"]).to_numpy()
    rows = []
    for mid in sorted(set(pred["model_id"]) - {DEFAULT}):
        x = pred[pred["model_id"] == mid].set_index("relpath").loc[d.index]
        mc = (x["pred"] == x["label"]).to_numpy()
        diffs = np.array([mc[b].mean() - dc[b].mean() for b in boots])
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        rows.append(
            {
                "model_id": mid,
                "diff": float(mc.mean() - dc.mean()),
                "ci_low": float(lo),
                "ci_high": float(hi),
                "excludes_zero": bool(lo > 0 or hi < 0),
            }
        )
    pb = pd.DataFrame(rows)
    pb.to_csv(OUT / "paired_group_bootstrap.csv", index=False)

    comp = pd.read_csv(RESULTS / "validation" / "comparison.csv").drop_duplicates("model_id")
    comp = comp.set_index("model_id")
    choice = json.loads((RESULTS / "selection" / "choice.json").read_text(encoding="utf-8"))
    t = float(stats.t.ppf(0.975, 24))
    # per fold: MLP minus candidate (mean and corrected SE); report candidate minus MLP
    win = {
        "logreg": (float(comp.loc["logreg", "mean_diff"]), float(comp.loc["logreg", "se"])),
        "svm": (float(comp.loc["svm", "mean_diff"]), float(comp.loc["svm", "se"])),
        "cnn": tuple(float(x) for x in choice["main_nn"]["windows"]["cnn"]),
    }
    half = {f"{m}_vs_mlp": t * se for m, (_, se) in win.items()}
    ci = {f"{m}_minus_mlp": [-dm - t * se, -dm + t * se] for m, (dm, se) in win.items()}
    bound = max(abs(x) for v in ci.values() for x in v)
    rec = pd.read_csv(RESULTS / "audit" / "duplicate_rule_recall.csv").set_index("positives")
    recall = float(rec.loc["S1 same_scene", "union"])
    links = pd.read_csv(RESULTS / "audit" / "leak_links.csv")
    # test images with a same-scene partner in development (one image can have several pairs)
    found = int(links.loc[links["verdict"] == "same_scene", "test_relpath"].nunique())
    est_total = found / recall
    undetected = est_total - found
    tc = pd.read_csv(RESULTS / "audit" / "temperature_check.csv")
    saved = tc[tc["temperature_fit"] == "as_saved"].set_index("ensemble")["accuracy_mean"]
    refit = tc[tc["temperature_fit"] != "as_saved"]
    refit_shift = float(
        max(abs(r["accuracy_mean"] - saved[r["ensemble"]]) for _, r in refit.iterrows())
    )
    pairs = pd.read_csv(CONFIGS / "data" / "pair_review.csv", dtype=str, keep_default_na=False)
    first = {
        frozenset((a, b)): v
        for a, b, v in zip(pairs["a"], pairs["b"], pairs["verdict"], strict=True)
    }
    same = links[links["verdict"] == "same_scene"]
    status = {}
    for img, g in same.groupby("test_relpath"):
        seen = [first.get(frozenset((img, b))) for b in g["train_relpath"]]
        status[img] = "judged_different" if "different" in seen else "not_a_candidate"
    q = pd.read_csv(RESULTS / "data" / "review_pass2.csv", dtype=str, keep_default_na=False)
    flag = {c: q[c] == "True" for c in ("tool_flag", "control", "own_note")}
    own_only = int((flag["own_note"] & ~flag["tool_flag"] & ~flag["control"]).sum())
    changed = q[q["decision_changed"] == "True"]
    split_of = split["split"].to_dict()
    in_test = int(sum(split_of.get(r) == "test" for r in changed["relpath"]))
    n_test = len(d)
    meta = {
        "cv_difference_halfwidth_95": half,
        "cv_difference_ci95_candidate_minus_mlp": ci,
        "cv_difference_ci95_max_abs": bound,
        "leak_first_review_status": status,
        "t_quantile_24df": t,
        "leak_found_same_scene": found,
        "same_scene_recall_of_second_search": recall,
        "leak_estimated_total": est_total,
        "leak_estimated_undetected": undetected,
        "leak_undetected_share_of_test": undetected / n_test,
        "leak_undetected_rounded": int(round(undetected)),
        "default_drop_if_undetected_were_wrong_points": 100 * round(undetected) / n_test,
        "temperature_refit_max_shift": refit_shift,
        "pass2_changes": len(changed),
        "pass2_changes_on_test_images": in_test,
        "pass2_images": len(q),
        "pass2_tool_and_control_overlap": int((flag["tool_flag"] & flag["control"]).sum()),
        "pass2_own_note_only": own_only,
        "test_groups": int(len(groups)),
        "test_multi_image_groups": int(sum(len(v) > 1 for v in members.values())),
        "test_images_in_multi_image_groups": int(
            sum(len(v) for v in members.values() if len(v) > 1)
        ),
        "paired_bootstrap_models_excluding_zero": pb.loc[pb["excludes_zero"], "model_id"].tolist(),
        "n_boot": N_BOOT,
        "seed": SEED,
        "test_images_read": 0,
    }
    (OUT / "extra_analyses.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
