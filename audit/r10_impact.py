"""S4: validation accuracy with and without the 8 development pictures whose same-scene links
(R10, ``same_scene_with`` in configs/data/image_review.csv) were not used to build the split
groups (D46). Reads only saved out-of-fold predictions.

    uv run python audit/r10_impact.py   # -> results/audit/r10_impact.csv
"""

from __future__ import annotations

import _common as C
import pandas as pd

# the groups that the four unused links would have merged (label_rules_check.csv)
GROUPS = {
    "Bird-drop/Bird (149).jpg",
    "Bird-drop/Bird (150).jpg",
    "Bird-drop/New/1.JPG",
    "Bird-drop/New/4.JPG",
    "Bird-drop/New/5.JPG",
    "Bird-drop/New/6.JPG",
}
MODELS = ["logreg", "svm", "knn", "dtree", "mlp", "cnn", "ens-cnn-mlp", "ens-cnn-mlp-logreg"]


def main() -> None:
    sp = C.read_csv(C.RESULTS / "data" / "split.csv")
    affected = set(sp[sp.group_id.isin(GROUPS)].relpath)
    oof = pd.concat(
        [
            C.read_csv(C.RESULTS / "validation" / "oof_predictions.csv"),
            C.read_csv(C.RESULTS / "selection" / "oof_predictions.csv"),
        ]
    )
    rows = []
    for m in MODELS:
        g = oof[oof.model_id == m]
        ok = g.label == g.pred
        inside = g.relpath.isin(affected)
        all_521 = ok.groupby(g.repeat).mean().mean()
        without = ok[~inside].groupby(g.repeat[~inside]).mean().mean()
        rows.append(
            {
                "model_id": m,
                "accuracy_all": all_521,
                "accuracy_without_affected": without,
                "difference_points": 100 * (all_521 - without),
                "affected_pictures": len(affected),
                "affected_correct_over_repeats": f"{int(ok[inside].sum())}/{int(inside.sum())}",
            }
        )
    out = pd.DataFrame(rows)
    out.to_csv(C.AUDIT / "r10_impact.csv", index=False, float_format="%.6f")
    print(out.to_string())


if __name__ == "__main__":
    main()
