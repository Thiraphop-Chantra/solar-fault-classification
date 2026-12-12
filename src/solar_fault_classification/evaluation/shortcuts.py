"""Does a model lean on a shortcut? (decisions D17, D27)

S1 measured, on the development images only, which attributes (framing, image size, source
clusters, watermarks …) go with which class (``results/data/shortcut_by_class.csv``). For each
strong link "level L → class C" this module compares a model's out-of-fold predictions on four
cells of images:

* recall of C on C-images **with** L vs **without** L — a shortcut user finds the C-images that
  lack the cue harder;
* the rate of false "C" predictions on other-class images **with** L vs **without** L — a
  shortcut user calls images with the cue "C" even when they are not.

Accuracy per attribute level alone mostly mirrors the class mix, so it is not used. Cells with
fewer than ``min_cell`` images get no interval; their images are listed one by one instead.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import metrics

CELLS = ("recall_with", "recall_without", "false_with", "false_without")


def strong_links(lift: pd.DataFrame, min_lift: float = 2.0, min_count: int = 5) -> pd.DataFrame:
    """Level → class links from S1's lift table with lift ≥ ``min_lift`` and ≥ ``min_count``
    images."""
    keep = (lift["lift"].astype(float) >= min_lift) & (lift["count"].astype(int) >= min_count)
    cols = ["attribute", "level", "label", "count", "lift"]
    return lift.loc[keep, cols].reset_index(drop=True)


def _cell_masks(has: np.ndarray, inc: np.ndarray) -> dict[str, np.ndarray]:
    return {
        "recall_with": has & inc,
        "recall_without": ~has & inc,
        "false_with": has & ~inc,
        "false_without": ~has & ~inc,
    }


def link_table(
    pred: np.ndarray,
    y: np.ndarray,
    attrs: pd.DataFrame,
    links: pd.DataFrame,
    classes,
    groups,
    relpaths,
    min_cell: int = 5,
    n_boot: int = 1000,
    seed: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(one row per link, images of the cells below ``min_cell``). ``pred`` is (repeats, images)."""
    classes = list(classes)
    pred = np.atleast_2d(np.asarray(pred))
    y = np.asarray(y)
    groups = np.asarray(groups)
    relpaths = np.asarray(list(relpaths))
    rows, small = [], []
    for link in links[["attribute", "level", "label"]].astype(str).to_dict("records"):
        attribute, level, label = link["attribute"], link["level"], link["label"]
        c = classes.index(label)
        has = (attrs[attribute].astype(str) == level).to_numpy()
        inc = y == c
        hit = pred == c  # (repeats, images): predicted as the linked class
        row: dict = {"attribute": attribute, "level": level, "label": label}
        for cell, mask in _cell_masks(has, inc).items():
            idx = np.flatnonzero(mask)
            n = len(idx)
            rate = float(hit[:, idx].mean()) if n else float("nan")
            lo = hi = float("nan")
            if n >= min_cell:
                draws = metrics.group_bootstrap_indices(groups[idx], n_boot, seed)
                lo, hi = metrics.bootstrap_ci(
                    lambda b, idx=idx, hit=hit: float(hit[:, idx[b]].mean()), draws
                )
            elif n:
                for i in idx:
                    small.append(
                        {
                            "attribute": attribute,
                            "level": level,
                            "label": label,
                            "cell": cell,
                            "relpath": relpaths[i],
                            "true": classes[y[i]],
                            "rate": float(hit[:, i].mean()),
                            "predictions": ";".join(classes[p] for p in pred[:, i]),
                        }
                    )
            row |= {f"n_{cell}": n, cell: rate, f"{cell}_lo": lo, f"{cell}_hi": hi}
        row["recall_gap"] = row["recall_with"] - row["recall_without"]
        row["false_gap"] = row["false_with"] - row["false_without"]
        rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(small)
