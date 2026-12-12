"""Shortcut checks (decision D17): how strongly nuisance attributes are tied to the class.

Measured on the development (training) set only; the test set is kept out of every
model-based measurement until S3. Attributes come from the files (size, format, colour
profile, JPEG tables, EXIF) and from the human tags (framing, view, watermark, text ...).

* Bias-corrected Cramér's V (Bergsma 2013) with a bootstrap CI that resamples split groups
  and a permutation p-value (labels shuffled across images; groups make it slightly optimistic).
* Lift of every attribute level in every class.
* Probes: how well simple classifiers predict the class from attributes alone, on the same
  grouped CV folds S2 uses; chance is 1/6 balanced accuracy.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

FLAGS = (
    "animal",
    "annotation",
    "composite",
    "multi",
    "people_tools",
    "screenshot",
    "snow_in_scene",
    "studio",
    "text",
    "watermark",
)
SRGB_LIKE = ("srgb", "c2", "black scaled", "mozjpeg")
WIDE_GAMUT = ("display p3", "adobe rgb", "generic rgb", "display")
SHORT_EDGES = [0, 300, 600, 1000, np.inf]
SHORT_LABELS = ["<300", "300-599", "600-999", ">=1000"]
ASPECT_EDGES = [0, 1.05, 1.4, 1.8, np.inf]
ASPECT_LABELS = ["~1:1", "~4:3", "~16:9", ">1.8"]
QUALITY_EDGES = [0, 70, 85, 95, 101]
QUALITY_LABELS = ["<=70", "71-85", "86-95", ">95"]

METADATA_ATTRIBUTES = [
    "short_side_bin",
    "aspect_bin",
    "real_format",
    "icc_family",
    "qtable_cluster",
    "jpeg_quality_bin",
    "bytes_per_pixel_bin",
    "exif_camera_present",
    "uniform_border",
]
TAG_ATTRIBUTES = ["framing", "view"] + [f"flag_{f}" for f in FLAGS]


def _icc_family(desc: str) -> str:
    d = str(desc).strip().lower()
    if not d:
        return "none"
    if d == "urgb":
        return "uRGB"
    if any(k in d for k in WIDE_GAMUT):
        return "wide-gamut"
    if any(k in d for k in SRGB_LIKE):
        return "sRGB-like"
    return "other"


def _cut(values, edges, labels, **kw) -> pd.Series:
    cats = pd.cut(np.asarray(values, dtype=float), list(edges), labels=list(labels), **kw)
    return pd.Series(np.asarray(cats).astype(str), dtype=str)


def attribute_table(
    images: pd.DataFrame, bpp_edges: Sequence[float], top_qtables: Sequence[str]
) -> pd.DataFrame:
    """Categorical attributes per image. ``bpp_edges`` and ``top_qtables`` are fixed by the
    caller (from the development set), so the same bins apply to every split."""
    w = images["width"].astype(float)
    h = images["height"].astype(float)
    short = np.minimum(w, h)
    aspect = np.maximum(w, h) / short
    q = pd.to_numeric(images["jpeg_quality"], errors="coerce")
    flags = images["flags"].fillna("").astype(str).str.split(";")
    out = pd.DataFrame(index=images.index)
    out["short_side_bin"] = _cut(short, SHORT_EDGES, SHORT_LABELS, right=False).to_numpy()
    out["aspect_bin"] = _cut(aspect, ASPECT_EDGES, ASPECT_LABELS, right=False).to_numpy()
    out["real_format"] = images["real_format"].astype(str)
    out["icc_family"] = images["icc_description"].fillna("").map(_icc_family)
    sig = images["qtable_sig"].fillna("").astype(str)
    out["qtable_cluster"] = np.where(
        sig == "", "none", np.where(sig.isin(top_qtables), sig, "other")
    )
    out["jpeg_quality_bin"] = (
        _cut(q, QUALITY_EDGES, QUALITY_LABELS, right=True).replace("nan", "none").to_numpy()
    )
    bpp = images["bytes_per_pixel"].astype(float)
    n_bins = len(bpp_edges) - 1
    out["bytes_per_pixel_bin"] = _cut(
        bpp, bpp_edges, [f"q{i + 1}" for i in range(n_bins)], include_lowest=True
    ).to_numpy()
    out["exif_camera_present"] = images["exif_camera"].fillna("").astype(str).str.len() > 0
    out["uniform_border"] = images["border_fraction"].astype(float) > 0.05
    out["framing"] = images["framing"].astype(str)
    out["view"] = images["view"].astype(str)
    for f in FLAGS:
        out[f"flag_{f}"] = flags.map(lambda fs, f=f: f in fs)
    return out


def cramers_v(x: pd.Series, y: pd.Series) -> float:
    """Bias-corrected Cramér's V (Bergsma 2013)."""
    table = pd.crosstab(np.asarray(x).astype(str), np.asarray(y).astype(str)).to_numpy()
    if min(table.shape) < 2:
        return 0.0
    n = table.sum()
    chi2 = chi2_contingency(table, correction=False)[0]
    r, k = table.shape
    phi2 = max(0.0, chi2 / n - (k - 1) * (r - 1) / (n - 1))
    rc = r - (r - 1) ** 2 / (n - 1)
    kc = k - (k - 1) ** 2 / (n - 1)
    denom = min(kc - 1, rc - 1)
    return float(np.sqrt(phi2 / denom)) if denom > 0 else 0.0


def level_lift(df: pd.DataFrame, attr: str, label: str = "label") -> pd.DataFrame:
    """Count, share within class and lift (P(class | level) / P(class)) for every level."""
    lev = df[attr].astype(str)
    counts = pd.crosstab(lev, df[label])
    p_class = df[label].value_counts(normalize=True)
    rows = []
    for level, row in counts.iterrows():
        n_level = row.sum()
        for cls, c in row.items():
            rows.append(
                {
                    "attribute": attr,
                    "level": level,
                    "label": cls,
                    "count": int(c),
                    "share_of_class": round(c / (df[label] == cls).sum(), 4),
                    "lift": (c / n_level) / p_class[cls] if n_level else np.nan,
                }
            )
    return pd.DataFrame(rows)


def association(
    df: pd.DataFrame, attrs: Sequence[str], n_boot: int = 1000, n_perm: int = 1000, seed: int = 0
) -> pd.DataFrame:
    """V, group-bootstrap 95 % CI, permutation p-value and the strongest (level, class) lift."""
    rng = np.random.default_rng(seed)
    groups = df["group"].to_numpy()
    uniq = np.unique(groups)
    index = {g: np.flatnonzero(groups == g) for g in uniq}
    labels = df["label"].to_numpy()
    rows = []
    for a in attrs:
        x = df[a].astype(str).to_numpy()
        v = cramers_v(pd.Series(x), pd.Series(labels))
        boots = []
        for _ in range(n_boot):
            take = np.concatenate([index[g] for g in rng.choice(uniq, size=len(uniq))])
            boots.append(cramers_v(pd.Series(x[take]), pd.Series(labels[take])))
        perms = [cramers_v(pd.Series(x), pd.Series(rng.permutation(labels))) for _ in range(n_perm)]
        lift = level_lift(df.assign(**{a: x}), a)
        lift = lift.loc[lift["count"] >= 5].sort_values(by="lift", ascending=False)
        top = lift.iloc[0] if len(lift) else None
        rows.append(
            {
                "attribute": a,
                "n_levels": int(len(np.unique(x))),
                "cramers_v": round(v, 4),
                "v_ci_low": round(float(np.quantile(boots, 0.025)), 4),
                "v_ci_high": round(float(np.quantile(boots, 0.975)), 4),
                "p_perm": round((1 + sum(p >= v for p in perms)) / (1 + n_perm), 4),
                "top_level": "" if top is None else top["level"],
                "top_class": "" if top is None else top["label"],
                "top_lift": np.nan if top is None else round(float(top["lift"]), 3),
                "top_count": 0 if top is None else int(top["count"]),
            }
        )
    return pd.DataFrame(rows).sort_values("cramers_v", ascending=False).reset_index(drop=True)


def probe(
    attrs: pd.DataFrame,
    labels: pd.Series,
    folds: pd.DataFrame,
    feature_sets: dict[str, Sequence[str]],
    seed: int = 0,
) -> pd.DataFrame:
    """Balanced accuracy per CV fold of models that see only the given attributes.

    Two models per feature set: a depth-4 decision tree and an L2 logistic regression on one-hot
    attributes. ``folds`` holds one fold-number column per repeat (as in split.csv).
    """
    from sklearn.dummy import DummyClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.tree import DecisionTreeClassifier

    models = {
        "majority": lambda: DummyClassifier(strategy="most_frequent"),
        "tree_depth4": lambda: DecisionTreeClassifier(
            max_depth=4, min_samples_leaf=5, random_state=seed
        ),
        "logreg": lambda: LogisticRegression(C=1.0, max_iter=5000),
    }
    rows = []
    for name, cols in feature_sets.items():
        X = pd.get_dummies(attrs[list(cols)].astype(str)).to_numpy(dtype=float)
        y = labels.to_numpy()
        for rep in folds.columns:
            for f in sorted(folds[rep].unique()):
                val = (folds[rep] == f).to_numpy()
                for mname, make in models.items():
                    if mname == "majority" and name != next(iter(feature_sets)):
                        continue
                    m = make().fit(X[~val], y[~val])
                    rows.append(
                        {
                            "features": "none" if mname == "majority" else name,
                            "model": mname,
                            "repeat": rep,
                            "fold": int(f),
                            "balanced_accuracy": balanced_accuracy_score(y[val], m.predict(X[val])),
                        }
                    )
    return pd.DataFrame(rows)
