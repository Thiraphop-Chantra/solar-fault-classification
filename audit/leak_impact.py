"""S4: effect on the test numbers of the test pictures that have a picture of the same scene in
train (results/audit/duplicate_review.csv and duplicate_review_ext.csv). Reads only the saved
test predictions; no model is run and the test set is not read.

    uv run python audit/leak_impact.py
"""

from __future__ import annotations

import _common as C  # noqa: F401  (thread settings before numpy)
import numpy as np
import pandas as pd


def intervals(pred: pd.DataFrame, linked: pd.DataFrame) -> pd.DataFrame:
    """Group-bootstrap 95 % intervals (own code from recompute_metrics, 10,000 resamples of the
    test groups) and exact McNemar tests against the default model (Holm over the models), for
    each scope."""
    import json

    from recompute_metrics import IDX, bootstrap_ci, group_weights, holm, mcnemar_exact

    split = C.read_csv(C.RESULTS / "data" / "split.csv")
    groups = dict(zip(split.relpath, split.group_id, strict=True))
    default = json.loads((C.RESULTS / "selection" / "choice.json").read_text())["default_model"]
    rows = []
    for scope, drop in (
        ("all 131", set()),
        ("without same_scene links", set(linked[linked.verdict != "unsure"].test_relpath)),
        ("without same_scene and unsure links", set(linked.test_relpath)),
    ):
        keep = pred[~pred.relpath.isin(drop)]
        order = sorted(set(keep.relpath))
        W = group_weights(np.array([groups[r] for r in order]), np.random.default_rng(20261215))
        by = {m: g.set_index("relpath").loc[order] for m, g in keep.groupby("model_id")}
        y = by[default].label.map(IDX).to_numpy()
        ok_default = (by[default].pred == by[default].label).to_numpy()
        part = []
        for m, g in by.items():
            yhat = g.pred.map(IDX).to_numpy()
            ci = bootstrap_ci(y, [yhat], W)
            ok = (g.pred == g.label).to_numpy()
            p = mcnemar_exact(int((ok & ~ok_default).sum()), int((~ok & ok_default).sum()))
            part.append(
                {
                    "scope": scope,
                    "model_id": m,
                    **{f"{k}_ci_low": v[0] for k, v in ci.items()},
                    **{f"{k}_ci_high": v[1] for k, v in ci.items()},
                    "mcnemar_p_vs_default": np.nan if m == default else p,
                }
            )
        part = pd.DataFrame(part)
        mask = part.model_id != default
        part.loc[mask, "mcnemar_p_holm_vs_default"] = holm(part.loc[mask, "mcnemar_p_vs_default"])
        rows.append(part)
    return pd.concat(rows, ignore_index=True)


def main() -> None:
    rev = pd.concat(
        [
            C.read_csv(C.AUDIT / "duplicate_review.csv"),
            C.read_csv(C.AUDIT / "duplicate_review_ext.csv"),
        ],
        ignore_index=True,
    )
    links = rev[rev.set.isin(["cross", "cross_ext"]) & (rev.verdict != "different")]
    im = C.read_csv(C.RESULTS / "data" / "images.csv")
    rep = {r: (c or r) for r, c in zip(im.relpath, im.copy_of, strict=True)}
    side = dict(zip(im.relpath, im.split, strict=True))
    cid = dict(zip(im.relpath, im.content_id, strict=True))
    rows = []
    for r in links.itertuples():
        for rel, other in ((r.file_a, r.file_b), (r.file_b, r.file_a)):
            k = rep[rel]
            if side.get(k) == "test":
                rows.append(
                    {
                        "pair_id": r.pair_id,
                        "verdict": r.verdict,
                        "test_relpath": k,
                        "test_id": cid[k],
                        "train_relpath": rep[other],
                        "train_id": cid[rep[other]],
                    }
                )
    linked = pd.DataFrame(rows).drop_duplicates(["pair_id", "test_relpath"])
    linked.to_csv(C.AUDIT / "leak_links.csv", index=False)
    pred = C.read_csv(C.RESULTS / "test" / "predictions.csv")
    out = []
    for scope, drop in (
        ("all 131", set()),
        ("without same_scene links", set(linked[linked.verdict != "unsure"].test_relpath)),
        ("without same_scene and unsure links", set(linked.test_relpath)),
    ):
        for m, g in pred.groupby("model_id", sort=False):
            g = g[~g.relpath.isin(drop)]
            ok = (g.pred == g.label).to_numpy()
            recall, f1 = [], []
            for c in sorted(set(g.label)):
                tp = int(((g.pred == c) & (g.label == c)).sum())
                n_true, n_pred = int((g.label == c).sum()), int((g.pred == c).sum())
                r = tp / n_true
                pr = tp / n_pred if n_pred else 0.0
                recall.append(r)
                f1.append(2 * pr * r / (pr + r) if pr + r else 0.0)
            out.append(
                {
                    "scope": scope,
                    "model_id": m,
                    "n": len(g),
                    "correct": int(ok.sum()),
                    "accuracy": ok.mean(),
                    "balanced_accuracy": float(np.mean(recall)),
                    "macro_f1": float(np.mean(f1)),
                }
            )
    res = pd.DataFrame(out)
    res = res.merge(intervals(pred, linked), on=["scope", "model_id"], how="left")
    res.to_csv(C.AUDIT / "leak_impact.csv", index=False, float_format="%.6f")
    wide = res.pivot(index="model_id", columns="scope", values="accuracy").round(4)
    print(linked.to_string())
    print(wide.to_string())
    per = pred[pred.relpath.isin(set(linked.test_relpath))]
    print(per.pivot(index="relpath", columns="model_id", values="pred").T.to_string())
    print(np.unique(per.label))


if __name__ == "__main__":
    main()
