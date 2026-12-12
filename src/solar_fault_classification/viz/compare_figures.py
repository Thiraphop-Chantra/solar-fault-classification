"""Figures comparing every model (S3): the validation selection (``<out>/selection/``) and the
one-time test evaluation (``<out>/test/``). Single models use ``style.MODEL_COLORS``; ensembles,
controls, seed variants and baselines use the validated neutrals with their own markers, and
every figure names the models in text. Saved to ``<out>/figures/selection|test/``."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..paths import CLASSES
from . import style
from .model_figures import _head, _plt, _save

EXTRA = {  # model_id: (colour, marker, name)
    "ens-cnn-mlp": (style.NEUTRALS[0], "P", "Ensemble CNN+MLP"),
    "ens-cnn-mlp-logreg": (style.NEUTRALS[1], "X", "Ensemble CNN+MLP+LR"),
    "ctl-mlp-logreg": (style.NEUTRALS[2], "h", "Control MLP+LR"),
    "ens-cnn-mlp-untempered": (style.NEUTRALS[3], "p", "CNN+MLP, untempered"),
    "ens-cnn-mlp-logreg-untempered": (style.NEUTRALS[3], "8", "CNN+MLP+LR, untempered"),
    "cnn-seed1": (style.MODEL_COLORS["cnn"], "1", "CNN, seed 2"),
    "cnn-seed2": (style.MODEL_COLORS["cnn"], "2", "CNN, seed 3"),
    "cnn-x3": (style.MODEL_COLORS["cnn"], "d", "CNN, mean of 3 seeds"),
    "baseline-majority": (style.BASELINE_COLORS["majority"], ">", "Majority class"),
    "baseline-attributes": (style.BASELINE_COLORS["attributes"], "<", "Attributes only (LR)"),
}


LINE_MARKERS = {"1", "2", "3", "4", "+", "x", "|", "_"}  # strokes only: no face, no edge


def look(model_id: str) -> tuple[str, str, str]:
    base = model_id.removesuffix("-common")
    if base in style.MODEL_COLORS:
        return style.MODEL_COLORS[base], style.MODEL_MARKERS[base], style.MODEL_NAMES[base]
    return EXTRA.get(model_id, (style.NEUTRALS[2], "o", model_id))


def _edge(marker: str, colour: str = style.SURFACE) -> dict:
    """``edgecolors`` for a filled shape; nothing for a line marker, which has no edge."""
    return {} if marker in LINE_MARKERS else {"edgecolors": colour}


CLASS_SHORT = {
    "Bird-drop": "Bird",
    "Clean": "Clean",
    "Dusty": "Dusty",
    "Electrical-damage": "Elec.",
    "Physical-Damage": "Phys.",
    "Snow-Covered": "Snow",
}
FEATURE_MODELS = ("logreg", "svm", "knn", "dtree", "mlp")
SEED_VARIANTS = ("cnn-seed1", "cnn-seed2")  # same cost as the CNN; left out of the cost figure


def _default_model(out: Path) -> str | None:
    p = Path(out) / "selection" / "choice.json"
    return json.loads(p.read_text())["default_model"] if p.exists() else None


def _name(model_id: str, default: str | None = None) -> str:
    return look(model_id)[2] + (" (default)" if model_id == default else "")


def _lower(name: str) -> str:
    """``Decision tree`` becomes ``decision tree`` inside a sentence; SVM and k-NN stay."""
    return name[0].lower() + name[1:] if name[1:2].islower() else name


def _spread(values: list[float], gap: float) -> list[float]:
    """Label positions for ``values``, in the same order and at least ``gap`` apart: each label
    moves down only as far as the one above it requires."""
    order = sorted(range(len(values)), key=lambda i: -values[i])
    pos = list(values)
    for prev, i in zip(order, order[1:], strict=False):
        pos[i] = min(values[i], pos[prev] - gap)
    return pos


def _dot_ci(
    ax, rows: pd.DataFrame, acc: str, lo: str, hi: str, bacc: str, default: str | None = None
) -> None:
    rows = rows.sort_values(acc).reset_index(drop=True)
    for i, r in rows.iterrows():
        c, m, _ = look(r["model_id"])
        ax.plot([r[lo] * 100, r[hi] * 100], [i, i], color=c, linewidth=1.4, alpha=0.8)
        ax.scatter(
            [r[acc] * 100],
            [i],
            color=c,
            marker=m,
            s=style.marker_area(m, 46),
            zorder=3,
            **_edge(m),
        )
        ax.scatter([r[bacc] * 100], [i], color=c, marker="|", s=60, zorder=3)
        ax.text(r[hi] * 100 + 0.4, i, f"{r[acc]:.1%}", va="center", fontsize=6.4, color=style.INK_2)
    ax.set_yticks(range(len(rows)), [_name(m, default) for m in rows["model_id"]])
    ax.grid(axis="x")


def fig_selection(out: Path, fig_dir: Path) -> list[Path]:
    plt = _plt()
    s = pd.read_csv(Path(out) / "selection" / "metrics_summary.csv")
    choice = json.loads((Path(out) / "selection" / "choice.json").read_text())
    fig, ax = plt.subplots(figsize=(style.WIDTH_IN, 0.3 * len(s) + 1.2))
    _dot_ci(
        ax,
        s,
        "accuracy_mean",
        "accuracy_ci_low",
        "accuracy_ci_high",
        "balanced_accuracy_mean",
        choice["default_model"],
    )
    ax.set_xlabel(
        f"Validation accuracy, % (marker; line = 95 % CI; tick = balanced accuracy), "
        f"repeats {choice['repeats']}"
    )
    _head(
        fig,
        "Every model on the shared validation repeats. "
        f"Default: {look(choice['default_model'])[2]}; "
        f"main neural network: {look(choice['main_nn_model'])[2]}",
    )
    return _save(fig, fig_dir, "selection_models")


def _confusion_grid(
    models: list[str], mats: dict, titles: dict, fig_dir: Path, name: str, head: str, counts: bool
) -> list[Path]:
    plt = _plt()
    n = len(models)
    cols = min(4, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(style.WIDTH_IN, 1.95 * rows + 0.7), squeeze=False)
    short = [CLASS_SHORT.get(c, c[:5]) for c in CLASSES]
    for k, ax in enumerate(axes.ravel()):
        if k >= n:
            ax.axis("off")
            continue
        m = np.asarray(mats[models[k]], dtype=float)
        frac = m / np.maximum(m.sum(axis=1, keepdims=True), 1e-9)
        ax.imshow(frac, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(CLASSES)):
            for j in range(len(CLASSES)):
                v = m[i, j]
                if v:
                    ax.text(
                        j,
                        i,
                        f"{v:.0f}" if counts else f"{v:.1f}",
                        ha="center",
                        va="center",
                        fontsize=4.8,
                        color="white" if frac[i, j] > 0.55 else style.INK,
                    )
        ax.set_title(titles[models[k]], fontsize=6.4)
        ax.set_xticks(range(len(CLASSES)), short, fontsize=4.8, rotation=90)
        ax.set_yticks(range(len(CLASSES)), short, fontsize=4.8)
    _head(fig, head)
    return _save(fig, fig_dir, name)


def _test_models(s: pd.DataFrame, tdir: Path, default: str | None, fig_dir: Path) -> list[Path]:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(style.WIDTH_IN, 0.3 * len(s) + 1.2))
    _dot_ci(ax, s, "accuracy", "accuracy_ci_low", "accuracy_ci_high", "balanced_accuracy", default)
    ax.set_xlabel(
        f"Test accuracy, % (n = {int(s['n_images'].iloc[0])}; line = 95 % group-bootstrap "
        "CI; tick = balanced accuracy)"
    )
    acc = s.set_index("model_id")["accuracy"]
    title = "One-time test evaluation of every frozen model"
    if default is not None and default in acc.index and (tdir / "mcnemar.csv").exists():
        mc = pd.read_csv(tdir / "mcnemar.csv")
        sig = mc[mc["vs_default"] & (mc["p_holm_vs_default"] < 0.05)]
        worse = [m for a, b in zip(sig["model_a"], sig["model_b"], strict=True) for m in (a, b)]
        worse = [m for m in worse if m != default]
        if worse:
            names = " and ".join(_lower(look(m)[2]) for m in worse)
            tail = f"only the {names} {'differs' if len(worse) == 1 else 'differ'} significantly"
        else:
            tail = "no other model differs significantly"
        title = (
            f"Test: the default {_lower(look(default)[2])} scores {acc[default]:.1%}; "
            f"{tail} from it (McNemar, Holm; the two baselines were not tested)"
        )
    _head(fig, title)
    return _save(fig, fig_dir, "test_models")


def _test_confusion(
    tdir: Path, models: list[str], acc: pd.Series, default: str | None, fig_dir: Path
) -> list[Path]:
    conf = pd.read_csv(tdir / "confusion.csv")
    mats = {
        m: conf[conf["model_id"] == m]
        .pivot(index="true", columns="pred", values="count")
        .loc[list(CLASSES), list(CLASSES)]
        .to_numpy()
        for m in models
    }
    titles = {
        m: f"{look(m)[2]}\n{acc[m]:.1%}" + (", default" if m == default else "") for m in models
    }
    return _confusion_grid(
        models,
        mats,
        titles,
        fig_dir,
        "test_confusion",
        "Test confusion matrices (rows: true class; columns: predicted class; counts)",
        counts=True,
    )


def _test_per_class(
    tdir: Path, models: list[str], default: str | None, fig_dir: Path
) -> list[Path]:
    plt = _plt()
    pc = pd.read_csv(tdir / "per_class.csv")
    fig, ax = plt.subplots(figsize=(style.WIDTH_IN, 2.6))
    off = np.linspace(-0.32, 0.32, len(models))
    for k, m in enumerate(models):
        c, mk, _ = look(m)
        r = pc[pc["model_id"] == m].set_index("class").loc[list(CLASSES)]
        ax.scatter(
            np.arange(len(CLASSES)) + off[k],
            r["recall"],
            color=c,
            marker=mk,
            s=style.marker_area(mk, 18),
            label=_name(m, default),
            **_edge(mk),
            linewidths=0.4,
        )
    ax.set_xticks(range(len(CLASSES)), CLASSES, fontsize=6.6)
    ax.set_ylabel("Recall on test")
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y")
    h, lab = ax.get_legend_handles_labels()
    sup = pc[pc["model_id"] == models[0]].set_index("class").loc[list(CLASSES), "support"]
    support = ", ".join(f"{c} {int(n)}" for c, n in sup.items())
    title = f"Test recall per class (support: {support})"
    if default is not None and default in set(pc["model_id"]):
        d = pc[pc["model_id"] == default].set_index("class")
        low = str(d["recall"].idxmin())
        right = int(round(d.at[low, "recall"] * d.at[low, "support"]))
        title = (
            f"Test recall per class: the default is lowest on {low} ({right} of "
            f"{int(d.at[low, 'support'])}). Support: {support}"
        )
    _head(fig, title, h, lab, ncol=4)
    return _save(fig, fig_dir, "test_per_class")


def _test_cost(tdir: Path, acc: pd.Series, default: str | None, fig_dir: Path) -> list[Path]:
    plt = _plt()
    cost = pd.read_csv(tdir / "cost.csv").set_index("model_id")
    shown = [m for m in cost.index if m in acc.index and m not in SEED_VARIANTS]
    sec = cost["seconds_per_image"]
    fig, ax = plt.subplots(figsize=(style.WIDTH_IN, 3.0))
    for m in shown:
        c, mk, _ = look(m)
        ax.scatter(
            sec[m],
            acc[m] * 100,
            color=c,
            marker=mk,
            s=style.marker_area(mk, 40),
            zorder=3,
            **_edge(mk),
        )
    span = float(sec[shown].max() - min(0.0, float(sec[shown].min())))
    dx = 0.02 * span
    feature = [m for m in shown if m.removesuffix("-common") in FEATURE_MODELS]
    others = [m for m in shown if m not in feature]
    for group, side in ((feature, -1), (others, 1)):
        # the S2 models share one x (their cost is the DINOv3 features), so only their labels
        # need spreading; the CNN and the ensembles sit apart
        ys = [float(acc.at[m]) * 100 for m in group]
        ys = _spread(ys, 1.7) if side < 0 else ys
        for m, y in zip(group, ys, strict=True):
            x, y0 = float(sec.at[m]), float(acc.at[m]) * 100
            if abs(y - y0) > 0.05:
                ax.plot([x + side * dx * 0.4, x + side * dx], [y0, y], color=style.AXIS, lw=0.5)
            ax.text(
                x + side * dx * 1.2,
                y,
                # the right-hand labels sit close in x: name on one line, the rest on the next
                f"{_name(m, default)}, {cost.at[m, 'bytes'] / 1e6:.0f} MB"
                if side < 0
                else f"{look(m)[2]}\n{'default, ' if m == default else ''}"
                f"{cost.at[m, 'bytes'] / 1e6:.0f} MB",
                ha="left" if side > 0 else "right",
                va="center",
                fontsize=5.6,
                color=style.INK_2,
            )
    ax.set_xlim(0, float(sec[shown].max()) * 1.45)
    ax.set_xlabel(
        "Seconds per picture on this CPU, from the decoded picture (feature extraction included;"
        "\nCNN seeds 2 and 3 cost the same as the CNN)"
    )
    ax.set_ylabel("Test accuracy (%)")
    ax.grid(True, axis="both")
    title = "Cost of prediction: time per picture and model files to load"
    if default is not None and default in shown and feature and "cnn" in shown:
        title = (
            f"Cost of prediction: the default takes {sec[default]:.2f} s per picture and loads "
            f"{cost.at[default, 'bytes'] / 1e6:.0f} MB of model files; an S2 model "
            f"{sec[feature].mean():.2f} s, the CNN {sec['cnn']:.2f} s"
        )
    _head(fig, title)
    return _save(fig, fig_dir, "test_cost")


def _test_robustness(tdir: Path, default: str | None, fig_dir: Path) -> list[Path]:
    plt = _plt()
    rob = pd.read_csv(tdir / "robustness.csv")
    piv = rob.pivot(index="model_id", columns="condition", values="accuracy")
    piv = piv.sort_values("normal")
    fig, ax = plt.subplots(figsize=(style.WIDTH_IN, 0.3 * len(piv) + 1.1))
    for i, (m, r) in enumerate(piv.iterrows()):
        c, mk, _ = look(str(m))
        ax.plot([r["degraded_s160q70"] * 100, r["normal"] * 100], [i, i], color=c, linewidth=1.2)
        ax.scatter(
            [r["normal"] * 100], [i], color=c, marker=mk, s=style.marker_area(mk, 40), zorder=3
        )
        # hollow shape; a line marker has no face to leave empty, so it is drawn faint
        line = mk in LINE_MARKERS
        ax.scatter(
            [r["degraded_s160q70"] * 100],
            [i],
            color=c if line else style.SURFACE,
            **_edge(mk, c),
            alpha=0.4 if line else 1.0,
            marker=mk,
            s=style.marker_area(mk, 40),
            zorder=3,
        )
    ax.set_yticks(range(len(piv)), [_name(str(m), default) for m in piv.index])
    ax.set_xlabel(
        "Test accuracy (%): solid = as given; hollow or faint = shrunk to 160 px, JPEG q70"
    )
    ax.grid(axis="x")
    drop = (piv["normal"] - piv["degraded_s160q70"]) * 100
    title = "Robustness on test: the same pictures degraded (D28)"
    if default is not None and default in piv.index:
        title = (
            f"Degraded test pictures (160 px, JPEG q70) cost the models {drop.min():.1f} to "
            f"{drop.max():.1f} points; the default keeps {piv.at[default, 'degraded_s160q70']:.1%}"
        )
    _head(fig, title)
    return _save(fig, fig_dir, "test_robustness")


def _test_vs_validation(
    val: pd.DataFrame, s: pd.DataFrame, default: str | None, fig_dir: Path
) -> list[Path]:
    plt = _plt()
    v = val.set_index("model_id")["accuracy_mean"]
    t = s.set_index("model_id")["accuracy"]
    both = [str(m) for m in t.sort_values().index if m in v.index]
    fig, ax = plt.subplots(figsize=(style.WIDTH_IN, 0.3 * len(both) + 1.3))
    for i, m in enumerate(both):
        c, mk, _ = look(m)
        a, b = float(v.at[m]) * 100, float(t.at[m]) * 100
        ax.plot([a, b], [i, i], color=c, linewidth=1.2)
        line = mk in LINE_MARKERS
        ax.scatter(
            [a],
            [i],
            color=c if line else style.SURFACE,
            **_edge(mk, c),
            alpha=0.4 if line else 1.0,
            marker=mk,
            s=style.marker_area(mk, 40),
            zorder=3,
        )
        ax.scatter([b], [i], color=c, marker=mk, s=style.marker_area(mk, 40), zorder=3, **_edge(mk))
        ax.text(max(a, b) + 0.5, i, f"{b - a:+.1f}", va="center", fontsize=6.4, color=style.INK_2)
    ax.set_yticks(range(len(both)), [_name(m, default) for m in both])
    n_test = int(s["n_images"].max()) if "n_images" in s else 0
    reps = json.loads(str(val["repeats"].iloc[0])) if "repeats" in val else []
    ax.set_xlabel(
        f"Accuracy (%): hollow = validation (OOF mean of {len(reps)} repeats × 5 folds), solid = "
        f"test\n({n_test} pictures); number = test minus validation, in points"
    )
    ax.grid(axis="x")
    diff = (t[both] - v[both]) * 100
    title = "Validation against test"
    if default is not None and default in both:
        title = (
            f"Test against validation: {int((diff > 0).sum())} of {len(both)} models score higher "
            f"on test (up to {diff.max():+.1f} points); the default moves {diff[default]:+.1f}"
        )
    _head(fig, title)
    return _save(fig, fig_dir, "test_vs_validation")


def fig_test(out: Path, fig_dir: Path) -> list[Path]:
    tdir = Path(out) / "test"
    s = pd.read_csv(tdir / "metrics_summary.csv")
    default = _default_model(out)
    acc = s.set_index("model_id")["accuracy"]
    models = [
        m
        for m in s.sort_values("accuracy", ascending=False)["model_id"]
        if not str(m).startswith("baseline")
    ]
    paths = _test_models(s, tdir, default, fig_dir)
    paths += _test_confusion(tdir, models, acc, default, fig_dir)
    paths += _test_per_class(tdir, models, default, fig_dir)
    if (tdir / "cost.csv").exists():
        paths += _test_cost(tdir, acc, default, fig_dir)
    if (tdir / "robustness.csv").exists():
        paths += _test_robustness(tdir, default, fig_dir)
    val = Path(out) / "selection" / "metrics_summary.csv"
    if val.exists():
        paths += _test_vs_validation(pd.read_csv(val), s, default, fig_dir)
    return paths


def make_selection_figures(out: Path) -> list[Path]:
    return fig_selection(out, Path(out) / "figures" / "selection")


def make_test_figures(out: Path, data_dir: Path | None = None) -> list[Path]:
    return fig_test(out, Path(out) / "figures" / "test")
