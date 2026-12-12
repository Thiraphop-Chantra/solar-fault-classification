"""Grouped, stratified train/test split and repeated grouped CV folds (decision D18).

The unit of splitting is the duplicate group: images linked as the same scene (or an unsure
duplicate) always land on the same side and in the same fold. The test fold is chosen among
``n_seeds`` StratifiedGroupKFold shuffles by a fixed, model-free rule: first the per-class counts
must be within one image of the target share, then the smallest mean difference of tag shares
between test and development plus the KS distance of image sizes. Nothing here looks at a model.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Sequence

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.model_selection import StratifiedGroupKFold

from .duplicates import UnionFind


def make_groups(items: Sequence[str], edges: Iterable[tuple[str, str]]) -> dict[str, str]:
    """Map each item to its group id: the smallest member of its connected component."""
    uf = UnionFind(items)
    for a, b in edges:
        uf.union(a, b)
    return {x: uf.find(x) for x in items}


def _class_deviation(labels: pd.Series, test: np.ndarray, frac: float) -> float:
    return max(
        abs(float((labels[test] == c).sum()) - frac * float((labels == c).sum()))
        for c in labels.unique()
    )


def _tag_deviation(df: pd.DataFrame, test: np.ndarray, tag_cols: Sequence[str]) -> float:
    devs = []
    for col in tag_cols:
        dummies = pd.get_dummies(df[col].astype(str))
        devs += list((dummies[test].mean() - dummies[~test].mean()).abs())
    return float(np.mean(devs)) if devs else 0.0


def choose_test_split(
    df: pd.DataFrame,
    test_fraction: float = 0.2,
    n_seeds: int = 200,
    base_seed: int = 0,
    tag_cols: Sequence[str] = (),
    size_col: str | None = None,
) -> tuple[pd.Series, dict]:
    """Boolean test mask (aligned with ``df``) and how the seed was chosen.

    ``df`` needs ``label`` and ``group`` columns.
    """
    k = round(1 / test_fraction)
    y, groups = df["label"].to_numpy(), df["group"].to_numpy()
    candidates = []
    for seed in range(base_seed, base_seed + n_seeds):
        sgkf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
        _, test_idx = next(iter(sgkf.split(np.zeros(len(df)), y, groups)))
        test = np.zeros(len(df), dtype=bool)
        test[test_idx] = True
        ks = (
            float(ks_2samp(df[size_col][test], df[size_col][~test]).statistic)  # type: ignore[attr-defined]
            if size_col
            else 0.0
        )
        candidates.append(
            {
                "seed": seed,
                "class_dev": round(_class_deviation(df["label"], test, len(test_idx) / len(df)), 4),
                "tag_dev": round(_tag_deviation(df, test, tag_cols), 6),
                "ks": round(ks, 6),
                "test": test,
            }
        )
    ok = [c for c in candidates if c["class_dev"] <= 1.0]
    pool = ok or [min(candidates, key=lambda c: (c["class_dev"], c["seed"]))]
    best = min(pool, key=lambda c: (c["tag_dev"] + c["ks"], c["seed"]))
    info = {key: best[key] for key in ("seed", "class_dev", "tag_dev", "ks")}
    info["seeds_tried"] = n_seeds
    info["seeds_within_one_image"] = len(ok)
    return pd.Series(best["test"], index=df.index, name="test"), info


def cv_folds(dev: pd.DataFrame, n_folds: int = 5, n_repeats: int = 5, base_seed: int = 0):
    """Fold number (0..n_folds-1) per development image for each repeat, groups kept whole."""
    y, groups = dev["label"].to_numpy(), dev["group"].to_numpy()
    out = pd.DataFrame(index=dev.index)
    for r in range(n_repeats):
        fold = np.full(len(dev), -1, dtype=int)
        sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=base_seed + r)
        for f, (_, val_idx) in enumerate(sgkf.split(np.zeros(len(dev)), y, groups)):
            fold[val_idx] = f
        out[f"fold_r{r}"] = fold
    return out


def split_fingerprint(split: pd.DataFrame) -> str:
    """Short hash of every image's split and folds; any change to the split changes it."""
    cols = ["relpath", "split"] + sorted(c for c in split.columns if c.startswith("fold_"))
    lines = sorted(",".join(str(v) for v in row) for row in split[cols].itertuples(index=False))
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()[:16]
