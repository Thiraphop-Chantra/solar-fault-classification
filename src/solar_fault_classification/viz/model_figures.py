"""S2 figures (decisions D24–D28): why each feature set and hyperparameter was chosen, the
validation results, the shortcut and robustness checks, and the contact sheets of the early
data check. Colours, markers and names come from ``viz/style.py`` only; every number is read
from the files in ``results/tuning`` and ``results/validation``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from ..data.image_io import load_rgb
from ..paths import CLASSES

ALGS = ("logreg", "svm", "knn", "dtree", "mlp")
BACKBONE_NAMES = {
    "dinov2_vits14": "DINOv2 ViT-S/14",
    "dinov2_vits14_reg4": "DINOv2 ViT-S/14 reg",
    "dinov2_vitb14": "DINOv2 ViT-B/14",
    "dinov3_vits16": "DINOv3 ViT-S/16",
    "dinov3_vitb16": "DINOv3 ViT-B/16",
    "dinov3_convnext_tiny": "DINOv3 ConvNeXt-T",
    "clip_vitb16": "CLIP ViT-B/16",
    "siglip2_vitb16": "SigLIP 2 ViT-B/16",
    "convnext_tiny": "ConvNeXt-T (IN-22k)",
    "efficientnet_b0": "EfficientNet-B0",
    "efficientnetv2_s": "EfficientNetV2-S",
    "resnet50": "ResNet-50",
    "vgg16": "VGG16",
}
DEFAULT_SIZE = {"efficientnetv2_s": 300, "dinov3_vits16": 256, "dinov3_vitb16": 256}
HAND_NAMES = {"colour": "colour", "texture": "texture", "edges": "edges"}


# --- names -----------------------------------------------------------------------------------


def feature_name(spec: dict) -> str:
    """Readable name of a feature spec (from its JSON dict)."""
    kind = spec["kind"]
    if kind == "backbone":
        bits = [BACKBONE_NAMES.get(spec["backbone"], spec["backbone"])]
        if spec.get("img_size", 224) != DEFAULT_SIZE.get(spec["backbone"], 224):
            bits.append(f"{spec['img_size']} px")
        if spec.get("view", "squash") != "squash":
            bits.append("centre crop")
        bits.append(spec.get("pooling", ""))
        if spec.get("flip"):
            bits.append("flip-avg")
        if spec.get("degrade"):
            bits.append("degraded")
        return " · ".join(b for b in bits if b)
    if kind == "pixels":
        return f"Pixels {spec['pixels']}×{spec['pixels']}"
    if kind == "concat":
        parts = spec["parts"]
        if all(p["kind"] in HAND_NAMES for p in parts):
            return "Hand-crafted (all)"
        return " + ".join(feature_name(p) for p in parts)
    return f"Hand-crafted {HAND_NAMES.get(kind, kind)}"


def _specs(out: Path) -> dict[str, dict]:
    """Feature specs by key: the catalog a search wrote, or, in an output folder made without a
    search (``pipeline --out <dir>``), the feature specs of the frozen configs."""
    path = out / "features" / "catalog.csv"
    if path.exists():
        table = pd.read_csv(path, keep_default_na=False)
        return {k: json.loads(s) for k, s in zip(table["feature"], table["spec"], strict=True)}
    from ..classical.freeze import read_frozen
    from ..features.catalog import FeatureSpec

    specs = [FeatureSpec.from_dict(e["feature"]) for e in read_frozen().values()]
    return {spec.key: spec.to_dict() for spec in specs}


# --- helpers ---------------------------------------------------------------------------------


def _save(fig, out_dir: Path, name: str) -> list[Path]:
    from .data_figures import _save as save

    return save(fig, out_dir, name)


def _plt():
    import matplotlib.pyplot as plt

    from . import style

    style.apply()
    return plt


def _value_grid(ax, axis: str = "x") -> None:
    from . import style

    ax.grid(True, axis=axis, color=style.GRID, linewidth=0.5)
    ax.set_axisbelow(True)


def _seq_cmap():
    from matplotlib.colors import LinearSegmentedColormap

    from . import style

    return LinearSegmentedColormap.from_list("seq_blue", style.SEQ_BLUE)


def _wcag_luminance(rgb) -> float:
    def lin(c: float) -> float:
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    r, g, b = (lin(float(c)) for c in rgb[:3])
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _ink_on(rgba) -> str:
    """White or black text for a cell, whichever has the higher WCAG contrast. Pure black (not
    the #0b0b0b ink token) keeps every step of the blue ramp at >= 4.5:1 for small text."""
    lum = _wcag_luminance(rgba)
    white = 1.05 / (lum + 0.05)
    black = (lum + 0.05) / 0.05
    return "#ffffff" if white >= black else "#000000"


def _selection(out: Path) -> dict:
    path = out / "tuning" / "selection.json"
    return json.loads(path.read_text("utf-8")) if path.exists() else {}


def _params(df: pd.DataFrame) -> pd.DataFrame:
    """The ``param_*`` columns, renamed, with JSON lists decoded."""
    cols = [c for c in df.columns if c.startswith("param_")]
    out = df.loc[:, cols].copy()
    out.columns = [c[6:] for c in cols]
    return out


def _select_hash(df: pd.DataFrame, ratio: float = 0.25) -> str:
    """The selection rule applied to one table of trials (as in classical/search.select)."""
    from ..classical import search

    recs = []
    for h, folds, acc, bacc in zip(
        df["hash"], df["fold_acc"], df["acc_mean"], df["bacc_mean"], strict=True
    ):
        recs.append(
            {
                "hash": h,
                "config": {"h": h},
                "fold_acc": [float(v) for v in str(folds).split(";")],
                "acc_mean": float(acc),
                "bacc_mean": float(bacc),
            }
        )
    return search.select(recs, ratio)["chosen"]["hash"]


def _thumb(path: str, side: int = 256) -> np.ndarray:
    img = load_rgb(path)
    img.thumbnail((side, side), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (side, side), (64, 64, 64))
    canvas.paste(img, ((side - img.width) // 2, (side - img.height) // 2))
    return np.asarray(canvas)


def contact_sheet(
    cells: list[list[str]], captions: list[str], out: Path, title: str, cols: int = 4
) -> Path:
    """A grid of cells; each cell shows one or more pictures side by side with a caption."""
    plt = _plt()
    n = max(len(cells), 1)
    rows = int(np.ceil(n / cols))
    per = max((len(c) for c in cells), default=1)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.2 * per, rows * 2.6), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, paths, cap in zip(axes.ravel(), cells, captions, strict=False):
        ax.imshow(np.hstack([_thumb(p) for p in paths]))
        ax.set_title(cap, fontsize=6.5, loc="left", fontweight="normal")
    fig.suptitle(title, x=0.01, ha="left", fontsize=9, fontweight="bold")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


# --- feature choice --------------------------------------------------------------------------


def _screening_sd(out: Path) -> float:
    """Median SD over repeats (in points) of the screening trials."""
    sc = pd.read_csv(out / "tuning" / "screening.csv", usecols=["acc_sd"])
    return 100 * float(sc["acc_sd"].median())


def fig_feature_screening(out: Path, fig_dir: Path) -> list[Path]:
    """Screening accuracy of every feature set × algorithm; each algorithm's two tuned sets
    outlined, the chosen one with a dot; the common feature set in bold."""
    from matplotlib.patches import Rectangle

    from . import style

    plt = _plt()
    fs = pd.read_csv(out / "tuning" / "feature_scores.csv")
    specs = _specs(out)
    sel = _selection(out)
    M = fs[[f"{a}_acc" for a in ALGS]].to_numpy(dtype=float)
    M = np.column_stack([M, fs["mean_acc"].to_numpy(dtype=float)])
    n = len(fs)
    fig, ax = plt.subplots(figsize=(style.WIDTH_IN, 0.6 + 0.165 * n))
    cmap = _seq_cmap()
    lo, hi = np.floor(M.min() * 20) / 20, 1.0
    im = ax.imshow(M, aspect="auto", cmap=cmap, vmin=lo, vmax=hi, interpolation="nearest")
    for i in range(n):
        for j in range(M.shape[1]):
            ax.text(
                j,
                i,
                f"{100 * M[i, j]:.1f}",
                ha="center",
                va="center",
                fontsize=5.6,
                color=_ink_on(cmap((M[i, j] - lo) / (hi - lo))),
            )
    ax.axvline(len(ALGS) - 0.5, color=style.SURFACE, linewidth=3)
    names = [feature_name(specs[k]) for k in fs["feature"]]
    ax.set_yticks(range(n), names, fontsize=6)
    heads = {"logreg": "Logistic\nregression", "dtree": "Decision\ntree"}
    ax.set_xticks(
        range(len(ALGS) + 1),
        [heads.get(a, style.MODEL_NAMES[a]) for a in ALGS] + ["Mean"],
        fontsize=7,
    )
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    keys = fs["feature"].tolist()
    if sel:
        for j, a in enumerate(ALGS):
            info = sel["algorithms"][a]
            own_feat = info["own"]["chosen"]["config"]["feature"]
            for k in info["top2"]:
                i = keys.index(k)
                ax.add_patch(
                    Rectangle(
                        (j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor=style.INK, linewidth=1.0
                    )
                )
            i = keys.index(own_feat)
            ax.plot(j + 0.38, i - 0.28, marker="o", markersize=2.6, color=style.INK)
        common = keys.index(sel["common_feature"])
        ax.get_yticklabels()[common].set_fontweight("bold")
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.ax.tick_params(labelsize=6)
    cb.set_label("OOF accuracy (mean of 5 repeats)", fontsize=6.5)
    best_each = {fs.loc[fs[f"{a}_acc"].idxmax(), "feature"] for a in ALGS}
    top_name = feature_name(specs[fs.iloc[0]["feature"]])
    claim = (
        f"{top_name} is the best set for all five algorithms"
        if best_each == {fs.iloc[0]["feature"]}
        else f"{top_name} has the best mean over the five algorithms"
    )
    _suptitle(fig, f"Feature screening: {claim}", size=8.2)
    fig.text(
        0.01,
        0.005,
        "Outlined: the two sets each algorithm was tuned on; dot: the chosen one. Bold row: the "
        f"common feature set. Values ×100. Median SD of a value over the 5 repeats: "
        f"{_screening_sd(out):.1f} points, so smaller differences are within CV noise.",
        fontsize=6,
        color=style.INK_2,
    )
    fig.tight_layout()
    paths = _save(fig, fig_dir, "feature_screening")
    return paths


def fig_feature_variants(out: Path, fig_dir: Path) -> list[Path]:
    """Stage A2: one factor changed at a time on the top backbones (mean of the five algorithms
    as a bar tick, each algorithm as a dot)."""
    from matplotlib.lines import Line2D

    from . import style

    plt = _plt()
    fs = pd.read_csv(out / "tuning" / "feature_scores.csv").set_index("feature")
    specs = _specs(out)
    a1 = [k for k in fs.index if fs.loc[k, "stage"] == "A1" and specs[k]["kind"] == "backbone"]
    top = sorted(a1, key=lambda k: -fs.loc[k, "mean_acc"])[:3]
    panels = []
    for k in top:
        base = specs[k]
        rows = [(f"A1 default ({base['pooling']})", k)]
        for v in fs.index:
            s = specs[v]
            if (
                v == k
                or s["kind"] != "backbone"
                or s["backbone"] != base["backbone"]
                or fs.loc[v, "stage"] == "A1"
            ):
                continue
            diff = [
                f
                for f in ("pooling", "img_size", "view", "flip")
                if s.get(f, None) != base.get(f, None)
            ]
            label = ", ".join(
                {
                    "pooling": f"pooling {s.get('pooling')}",
                    "img_size": f"input {s.get('img_size')} px",
                    "view": "centre crop",
                    "flip": "flip average",
                }[f]
                for f in diff
            )
            if len(diff) > 1:
                label = "combined (" + label.replace("pooling ", "").replace("input ", "") + ")"
            rows.append((label, v))
        for v in fs.index:
            s = specs[v]
            if s["kind"] == "concat" and any(
                p.get("backbone") == base["backbone"] for p in s["parts"]
            ):
                other = [p for p in s["parts"] if p.get("backbone") != base["backbone"]][0]
                rows.append(("+ concat " + BACKBONE_NAMES.get(other["backbone"], ""), v))
        panels.append((k, rows))
    heights = [len(r) for _, r in panels]
    fig, axes = plt.subplots(
        len(panels),
        1,
        figsize=(style.WIDTH_IN, 0.9 + 0.26 * sum(heights)),
        gridspec_kw={"height_ratios": heights},
        sharex=True,
        squeeze=False,
    )
    for ax, (k, rows) in zip(axes[:, 0], panels, strict=True):
        for i, (_, v) in enumerate(rows):
            vals = [fs.loc[v, f"{a}_acc"] for a in ALGS]
            for off, a, x in zip(np.linspace(-0.26, 0.26, len(ALGS)), ALGS, vals, strict=True):
                ax.plot(
                    x,
                    i + off,
                    marker=style.MODEL_MARKERS[a],
                    color=style.MODEL_COLORS[a],
                    markersize=4.5,
                    markeredgecolor=style.SURFACE,
                    markeredgewidth=0.6,
                    linestyle="none",
                )
            ax.plot(
                [fs.loc[v, "mean_acc"]] * 2, [i - 0.32, i + 0.32], color=style.INK, linewidth=1.6
            )
        ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=6.5)
        ax.invert_yaxis()
        ax.set_title(feature_name(specs[k]), fontsize=7.5)
        _value_grid(ax)
    axes[-1, 0].set_xlabel(
        "OOF accuracy (mean of 5 repeats); black tick = mean of the five algorithms"
    )
    handles = [
        Line2D(
            [],
            [],
            marker=style.MODEL_MARKERS[a],
            color=style.MODEL_COLORS[a],
            linestyle="none",
            markersize=5,
            label=style.MODEL_NAMES[a],
        )
        for a in ALGS
    ]
    fig.legend(handles=handles, loc="upper center", ncol=5, fontsize=6.5, bbox_to_anchor=(0.5, 1.0))
    fig.suptitle(
        "Feature variants on the top three backbones (stage A2)",
        x=0.01,
        ha="left",
        fontsize=8.5,
        fontweight="bold",
        y=1.04,
    )
    fig.tight_layout()
    return _save(fig, fig_dir, "feature_variants")


# --- hyperparameter choice -------------------------------------------------------------------


def _tuning(out: Path, alg: str) -> tuple[pd.DataFrame, dict]:
    df = pd.read_csv(out / "tuning" / f"tuning_{alg}.csv", keep_default_na=False)
    return df, _selection(out).get("algorithms", {}).get(alg, {})


def _wrapped_name(spec: dict, width: int = 34) -> str:
    parts = feature_name(spec).split(" · ")
    if len(" · ".join(parts)) <= width or len(parts) < 3:
        return " · ".join(parts)
    return " · ".join(parts[:2]) + "\n" + " · ".join(parts[2:])


def _panel_title(specs, key: str, info: dict) -> str:
    tags = []
    if info:
        if key == info["own"]["chosen"]["config"]["feature"]:
            tags.append("chosen feature set")
        if key == _common(info):
            tags.append("common set")
    return _wrapped_name(specs[key]) + (f"\n[{', '.join(tags)}]" if tags else "")


def _highlight(sub: pd.DataFrame, key: str, info: dict) -> tuple[str, str]:
    """(hash to highlight in this panel, its label): the frozen own-best choice in its feature
    set's panel, otherwise the selection rule applied to this feature set alone."""
    if info and key == info["own"]["chosen"]["config"]["feature"]:
        return info["own"]["chosen"]["hash"], "chosen"
    return _select_hash(sub), "rule's pick on this set"


def _suptitle(fig, text: str, size: float = 7.4) -> None:
    import textwrap

    fig.suptitle(textwrap.fill(text, 105), x=0.01, ha="left", fontsize=size, fontweight="bold")


def _fmt_num(v: float) -> str:
    if v >= 100:
        return f"{v:.0f}"
    return f"{v:.2g}"


def _common(info: dict) -> str:
    return info["common"]["chosen"]["config"]["feature"] if info else ""


def _features_of(df: pd.DataFrame, info: dict) -> list[str]:
    keys = list(dict.fromkeys(df["feature"]))
    if info:
        order = list(dict.fromkeys([*info["top2"], _common(info)]))
        keys = [k for k in order if k in keys]
    return keys


PARAM_TEXT = {
    "logreg": lambda c: (
        f"C = {_fmt_num(float(c['C']))}, {c['prep']}, "
        f"class weight {c.get('class_weight') or 'none'}"
    ),
    "svm": lambda c: (
        f"{c['kernel']} kernel, C = {_fmt_num(float(c['C']))}"
        + (f", γ = {_fmt_num(float(c['gamma_mult']))}/d" if c["kernel"] == "rbf" else "")
        + f", class weight {c.get('class_weight') or 'none'}"
    ),
    "knn": lambda c: f"k = {int(c['k'])}, {c['prep']} {c['metric']}, {c['weights']} weights",
    "dtree": lambda c: (
        f"{c['criterion']}, α = {_fmt_num(float(c['ccp_alpha']))}, {c['prep']}, "
        f"class weight {c.get('class_weight') or 'none'}"
    ),
    "mlp": lambda c: (
        f"{c['hidden']} {c['activation']}, α = {float(c['alpha']):.1e}, "
        f"{int(c['epochs'])} epochs, {c['prep']}, class weight {c.get('class_weight') or 'none'}"
    ),
}


def _chosen_line(out: Path, alg: str) -> str:
    """The frozen choice of one algorithm as a title sentence (empty before selection)."""
    info = _selection(out).get("algorithms", {}).get(alg)
    if not info:
        return ""
    rec = info["own"]["chosen"]
    feat = _wrapped_name(_specs(out)[rec["config"]["feature"]], 999)
    return (
        f"Chosen: {PARAM_TEXT[alg](rec['config'])} on {feat}: "
        f"{100 * rec['acc_mean']:.1f} % OOF accuracy (balanced {100 * rec['bacc_mean']:.1f} %). "
    )


def _curve_plot(
    ax,
    sub,
    x,
    group_cols,
    chosen_hash,
    color,
    xlog=True,
    label_fmt=None,
    label="chosen",
    train=True,
):
    """Lines of accuracy against ``x`` for each combination of ``group_cols``; the group that
    holds the chosen config is drawn in the model colour with its repeat-SD band and its train
    curve, the others in grey."""
    from . import style

    chosen_group = None
    for keyvals, g in sub.groupby(group_cols, sort=False, dropna=False):
        g = g.sort_values(x)
        is_chosen = chosen_hash in set(g["hash"])
        if is_chosen:
            chosen_group = (keyvals, g)
            continue
        ax.plot(g[x], g["acc_mean"], color=style.NEUTRALS[3], linewidth=1.0, alpha=0.9)
    if chosen_group is not None:
        keyvals, g = chosen_group
        ax.fill_between(
            g[x],
            g["acc_mean"] - g["acc_sd"],
            g["acc_mean"] + g["acc_sd"],
            color=color,
            alpha=0.12,
            linewidth=0,
        )
        if train:
            ax.plot(g[x], g["train_acc"], color=color, linewidth=1.0, alpha=0.45)
        ax.plot(g[x], g["acc_mean"], color=color, linewidth=2.0)
        c = g[g["hash"] == chosen_hash].iloc[0]
        ax.plot(
            c[x],
            c["acc_mean"],
            marker="o",
            markersize=6,
            color=color,
            markeredgecolor=style.SURFACE,
            markeredgewidth=1.2,
            zorder=5,
        )
        txt = label_fmt(c) if label_fmt else ""
        ax.annotate(
            f"{label}{txt}\n{100 * c['acc_mean']:.1f} %",
            (c[x], c["acc_mean"]),
            xytext=(4, -14),
            textcoords="offset points",
            fontsize=6,
            color=style.INK,
        )
    if xlog:
        ax.set_xscale("log")
    _value_grid(ax, "y")


def fig_tuning_logreg(out: Path, fig_dir: Path) -> list[Path]:
    from . import style

    plt = _plt()
    df, info = _tuning(out, "logreg")
    p = _params(df)
    df = pd.concat([df, p], axis=1)
    specs = _specs(out)
    keys = _features_of(df, info)
    fig, axes = plt.subplots(
        1, len(keys), figsize=(style.WIDTH_IN, 2.5), sharey=True, squeeze=False
    )
    for ax, k in zip(axes[0], keys, strict=True):
        sub = df[df["feature"] == k].copy()
        sub["C"] = sub["C"].astype(float)
        sub["group"] = (
            sub["prep"].astype(str) + " / " + sub["class_weight"].replace("", "none").astype(str)
        )
        chosen, word = _highlight(sub, k, info)
        _curve_plot(
            ax,
            sub,
            "C",
            ["group"],
            chosen,
            style.MODEL_COLORS["logreg"],
            label_fmt=lambda c: f" C={float(c['C']):.3g}\n{c['group']}",
            label=word,
        )
        ax.set_title(_panel_title(specs, k, info), fontsize=6.5)
        ax.set_xlabel("C (inverse L2 strength)")
    axes[0, 0].set_ylabel("OOF accuracy")
    _suptitle(
        fig,
        _chosen_line(out, "logreg")
        + "Logistic regression: accuracy against C (coloured: the preprocessing and class weight "
        "of the marked config, band ±1 SD over repeats, light line = training folds; grey: the "
        "other three)",
    )
    fig.tight_layout()
    return _save(fig, fig_dir, "tuning_logreg")


def fig_tuning_svm(out: Path, fig_dir: Path) -> list[Path]:
    from . import style

    plt = _plt()
    df, info = _tuning(out, "svm")
    df = pd.concat([df, _params(df)], axis=1)
    specs = _specs(out)
    keys = _features_of(df, info)
    fig, axes = plt.subplots(
        2,
        len(keys),
        figsize=(style.WIDTH_IN, 4.6),
        squeeze=False,
        gridspec_kw={"height_ratios": [2.2, 1]},
    )
    for ax in axes[1, 1:]:
        ax.sharey(axes[1, 0])
    cmap = _seq_cmap()
    rbf_all = df[df["kernel"] == "rbf"]
    lo = max(0.0, np.floor(float(rbf_all["acc_mean"].astype(float).min()) * 10) / 10)
    for j, k in enumerate(keys):
        sub = df[df["feature"] == k].copy()
        chosen, word = _highlight(sub, k, info)
        c = sub[sub["hash"] == chosen].iloc[0]
        cw = c["class_weight"]
        rbf = sub[(sub["kernel"] == "rbf") & (sub["class_weight"] == cw)].copy()
        rbf["C"] = rbf["C"].astype(float)
        rbf["gamma_mult"] = rbf["gamma_mult"].astype(float)
        piv = rbf.pivot_table(index="gamma_mult", columns="C", values="acc_mean")
        ax = axes[0, j]
        im = ax.imshow(piv.to_numpy(), origin="lower", aspect="auto", cmap=cmap, vmin=lo, vmax=1.0)
        ax.set_xticks(range(len(piv.columns)), [_fmt_num(v) for v in piv.columns], fontsize=5)
        ax.set_yticks(range(len(piv.index)), [_fmt_num(v) for v in piv.index], fontsize=5.5)
        ax.set_xlabel("C", fontsize=6.5)
        if j == 0:
            ax.set_ylabel("γ × input dimension", fontsize=6.5)
        if c["kernel"] == "rbf":
            ci = list(piv.columns).index(float(c["C"]))
            gi = list(piv.index).index(float(c["gamma_mult"]))
            ax.plot(
                ci,
                gi,
                marker="s",
                markersize=7,
                fillstyle="none",
                color=style.INK,
                markeredgewidth=1.4,
            )
        ax.set_title(
            _panel_title(specs, k, info) + f"\nRBF, class weight {cw or 'none'}", fontsize=6.3
        )
        for s in ax.spines.values():
            s.set_visible(False)
        cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02)
        cb.ax.tick_params(labelsize=5.5)
        lin = sub[(sub["kernel"] == "linear")].copy()
        lin["C"] = lin["C"].astype(float)
        lin["group"] = lin["class_weight"].replace("", "none")
        ax2 = axes[1, j]
        _curve_plot(
            ax2,
            lin,
            "C",
            ["group"],
            chosen if c["kernel"] == "linear" else "",
            style.MODEL_COLORS["svm"],
            label_fmt=lambda r: f" C={float(r['C']):.3g}",
            label=word,
        )
        if c["kernel"] != "linear":
            for _, g in lin.groupby("group"):
                g = g.sort_values("C")
                ax2.plot(g["C"], g["acc_mean"], color=style.NEUTRALS[2], linewidth=1.0)
        ax2.set_xlabel("C (linear kernel)", fontsize=6.5)
        ax2.set_ylabel("OOF accuracy", fontsize=6.5)
    _suptitle(
        fig,
        _chosen_line(out, "svm")
        + "SVM: RBF accuracy over C × γ for the marked config's class weight (square: the marked "
        "config when it is RBF; one colour scale for both panels) and the linear kernel against C "
        "(grey: one line per class weight; when a linear config is marked, its light line = "
        "training folds)",
    )
    fig.tight_layout()
    return _save(fig, fig_dir, "tuning_svm")


def fig_tuning_knn(out: Path, fig_dir: Path) -> list[Path]:
    from . import style

    plt = _plt()
    df, info = _tuning(out, "knn")
    df = pd.concat([df, _params(df)], axis=1)
    specs = _specs(out)
    keys = _features_of(df, info)
    fig, axes = plt.subplots(
        1, len(keys), figsize=(style.WIDTH_IN, 2.5), sharey=True, squeeze=False
    )
    for ax, k in zip(axes[0], keys, strict=True):
        sub = df[df["feature"] == k].copy()
        sub["k"] = sub["k"].astype(int)
        sub["group"] = sub["prep"] + " " + sub["metric"] + " / " + sub["weights"]
        chosen, word = _highlight(sub, k, info)
        _curve_plot(
            ax,
            sub,
            "k",
            ["group"],
            chosen,
            style.MODEL_COLORS["knn"],
            label_fmt=lambda c: f" k={int(c['k'])}\n{c['group']}",
            label=word,
            train=False,  # distance weighting puts every training image on itself: always 1.0
        )
        ax.set_xticks([1, 3, 5, 9, 15, 31], ["1", "3", "5", "9", "15", "31"])
        ax.minorticks_off()
        ax.set_title(_panel_title(specs, k, info), fontsize=6.5)
        ax.set_xlabel("k (neighbours)")
    axes[0, 0].set_ylabel("OOF accuracy")
    _suptitle(
        fig,
        _chosen_line(out, "knn")
        + "k-NN: accuracy against k (coloured: the distance and weighting of the marked config, "
        "band ±1 SD over repeats; grey: the other seven)",
    )
    fig.tight_layout()
    return _save(fig, fig_dir, "tuning_knn")


def fig_tuning_dtree(out: Path, fig_dir: Path) -> list[Path]:
    from . import style

    plt = _plt()
    df, info = _tuning(out, "dtree")
    df = pd.concat([df, _params(df)], axis=1)
    specs = _specs(out)
    keys = _features_of(df, info)
    fig, axes = plt.subplots(
        1, len(keys), figsize=(style.WIDTH_IN, 2.6), sharey=True, squeeze=False
    )
    for ax, k in zip(axes[0], keys, strict=True):
        sub = df[df["feature"] == k].copy()
        sub["ccp_alpha"] = sub["ccp_alpha"].astype(float)
        chosen, word = _highlight(sub, k, info)
        c = sub[sub["hash"] == chosen].iloc[0]
        same = sub[
            (sub["criterion"] == c["criterion"]) & (sub["class_weight"] == c["class_weight"])
        ].copy()
        same["x"] = same["ccp_alpha"].where(same["ccp_alpha"] > 0, 3e-5)
        _curve_plot(
            ax,
            same,
            "x",
            ["prep"],
            chosen,
            style.MODEL_COLORS["dtree"],
            label_fmt=lambda r: f" α={float(r['ccp_alpha']):.2g}\n{r['prep']}",
            label=word,
        )
        ax.set_xticks([3e-5, 1e-4, 1e-3, 1e-2, 1e-1], ["0", "1e-4", "1e-3", "1e-2", "1e-1"])
        ax.minorticks_off()
        ax.set_title(
            _panel_title(specs, k, info)
            + f"\n{c['criterion']}, class weight {c['class_weight'] or 'none'}",
            fontsize=6.3,
        )
        ax.set_xlabel("cost-complexity α (pruning)")
    axes[0, 0].set_ylabel("OOF accuracy")
    _suptitle(
        fig,
        _chosen_line(out, "dtree")
        + "Decision tree: pruning strength against accuracy (coloured: the input of the marked "
        "config, light line = training folds; grey: the other inputs, same criterion and class "
        "weight)",
    )
    fig.tight_layout()
    return _save(fig, fig_dir, "tuning_dtree")


def fig_tuning_mlp(out: Path, fig_dir: Path) -> list[Path]:
    from . import style

    plt = _plt()
    df, info = _tuning(out, "mlp")
    df = pd.concat([df, _params(df)], axis=1)
    specs = _specs(out)
    keys = _features_of(df, info)
    color = style.MODEL_COLORS["mlp"]
    fig, axes = plt.subplots(
        len(keys), 3, figsize=(style.WIDTH_IN, 1.9 * len(keys) + 0.6), squeeze=False, sharey=True
    )
    for i, k in enumerate(keys):
        sub = df[df["feature"] == k].copy().sort_values("trial")
        chosen, word = _highlight(sub, k, info)
        c = sub[sub["hash"] == chosen].iloc[0]
        ax = axes[i, 0]
        ax.plot(
            sub["trial"],
            sub["acc_mean"],
            marker="o",
            linestyle="none",
            markersize=3,
            color=style.NEUTRALS[2],
        )
        ax.step(sub["trial"], sub["acc_mean"].cummax(), where="post", color=color, linewidth=1.6)
        ax.plot(
            c["trial"],
            c["acc_mean"],
            marker="o",
            markersize=6,
            color=color,
            markeredgecolor=style.SURFACE,
        )
        ax.set_xlabel("TPE trial")
        ax.set_ylabel("OOF accuracy")
        ax.set_title(_panel_title(specs, k, info), fontsize=6.5)
        _value_grid(ax, "y")
        ax = axes[i, 1]
        ax.plot(
            sub["alpha"].astype(float),
            sub["acc_mean"],
            marker="o",
            linestyle="none",
            markersize=3,
            color=style.NEUTRALS[2],
        )
        ax.plot(
            float(c["alpha"]),
            c["acc_mean"],
            marker="o",
            markersize=6,
            color=color,
            markeredgecolor=style.SURFACE,
        )
        ax.set_xscale("log")
        ax.set_xlabel("α (L2)")
        _value_grid(ax, "y")
        ax = axes[i, 2]
        widths = sub["hidden"].map(lambda h: json.loads(h)[0] if isinstance(h, str) else h)
        layers = sub["hidden"].map(lambda h: len(json.loads(h)) if isinstance(h, str) else 1)
        jitter = (layers - 1.5) * 0.15
        ax.plot(
            np.log2(widths.astype(float)) + jitter,
            sub["acc_mean"],
            marker="o",
            linestyle="none",
            markersize=3,
            color=style.NEUTRALS[2],
        )
        cw = json.loads(c["hidden"]) if isinstance(c["hidden"], str) else [c["hidden"]]
        ax.plot(
            np.log2(cw[0]) + (len(cw) - 1.5) * 0.15,
            c["acc_mean"],
            marker="o",
            markersize=6,
            color=color,
            markeredgecolor=style.SURFACE,
        )
        ax.set_xticks([6, 7, 8, 9], ["64", "128", "256", "512"])
        ax.set_xlabel("width (left: 1 layer, right: 2)")
        _value_grid(ax, "y")
        ax.set_title(
            f"{word}: {cw} {c['activation']}\n"
            f"{int(c['epochs'])} epochs · batch {int(c['batch'])} · {c['prep']}",
            fontsize=6,
            fontweight="normal",
            color=style.INK_2,
        )
    _suptitle(
        fig,
        _chosen_line(out, "mlp")
        + "MLP: TPE search history (line = best so far) and accuracy against α and width. "
        "Coloured dot: the marked trial; the chosen one can sit below the line because the "
        "selection rule takes the highest balanced accuracy among trials tied with the best.",
    )
    fig.tight_layout()
    return _save(fig, fig_dir, "tuning_mlp")


# --- validation results ----------------------------------------------------------------------


def _summary(out: Path) -> pd.DataFrame:
    return pd.read_csv(out / "validation" / "metrics_summary.csv", keep_default_na=False)


def fig_model_comparison(out: Path, fig_dir: Path) -> list[Path]:
    """Accuracy and balanced accuracy with group-bootstrap CIs: the frozen models (a common-
    feature model appears separately only when it differs from the algorithm's own best) and
    the two baselines."""
    from . import style

    plt = _plt()
    s = _summary(out)
    specs = _specs(out)
    s = s[s["alias_of"].astype(str) == ""]
    order = [*ALGS, *[f"{a}-common" for a in ALGS], "baseline-attributes", "baseline-majority"]
    s = s.set_index("model_id").loc[[m for m in order if m in set(s["model_id"])]].reset_index()
    feats = sorted({f for f, t in zip(s["feature"], s["track"], strict=True) if t != "baseline"})

    def label(r) -> str:
        if r["track"] == "baseline":
            return {
                "baseline-majority": "Majority class",
                "baseline-attributes": "Attributes only (LR)",
            }[r["model_id"]]
        name = style.MODEL_NAMES[r["algorithm"]]
        return name if len(feats) == 1 else f"{name} ({r['track']})"

    fig, axes = plt.subplots(1, 2, figsize=(style.WIDTH_IN, 1.2 + 0.3 * len(s)), sharey=True)
    for ax, metric, title in (
        (axes[0], "accuracy", "Accuracy"),
        (axes[1], "balanced_accuracy", "Balanced accuracy"),
    ):
        for i, r in s.iterrows():
            if r["track"] == "baseline":
                color, marker = style.BASELINE_COLORS[r["model_id"].split("-")[1]], "X"
            else:
                color, marker = (
                    style.MODEL_COLORS[r["algorithm"]],
                    style.MODEL_MARKERS[r["algorithm"]],
                )
            lo, hi = float(r[f"{metric}_ci_low"]), float(r[f"{metric}_ci_high"])
            ax.plot([lo, hi], [i, i], color=color, linewidth=1.6, solid_capstyle="round")
            ax.plot(
                float(r[f"{metric}_mean"]),
                i,
                marker=marker,
                color=color,
                markersize=6,
                markeredgecolor=style.SURFACE,
                markeredgewidth=0.8,
                linestyle="none",
            )
            ax.text(
                # clear of the marker even when the interval has no width (majority class)
                max(hi, float(r[f"{metric}_mean"]) + 0.02) + 0.01,
                i,
                f"{100 * float(r[f'{metric}_mean']):.1f}",
                va="center",
                fontsize=6,
                color=style.INK_2,
            )
        ax.set_title(title, fontsize=7.5)
        ax.set_xlim(0.1, 1.0)
        _value_grid(ax)
    axes[0].set_yticks(range(len(s)), [label(r) for _, r in s.iterrows()], fontsize=6.8)
    axes[0].invert_yaxis()
    fig.supxlabel(
        "Out-of-fold score, mean of 5 repeats; line = 95 % group-bootstrap interval", fontsize=6.8
    )
    feat_text = feature_name(specs[feats[0]]) if len(feats) == 1 else "own-best and common sets"
    _suptitle(
        fig,
        "Validation results of the frozen models and two baselines. All five models use "
        f"{feat_text} (each algorithm's own best set, which is also the common set).",
        size=7.4,
    )
    fig.tight_layout()
    return _save(fig, fig_dir, "model_comparison")


def fig_confusion(out: Path, fig_dir: Path) -> list[Path]:
    from . import style

    plt = _plt()
    metrics = json.loads((out / "validation" / "metrics.json").read_text("utf-8"))
    cmap = _seq_cmap()
    short = ["Bird", "Clean", "Dusty", "Electr.", "Phys.", "Snow"]
    fig, axes = plt.subplots(2, 3, figsize=(style.WIDTH_IN, 4.6))
    for ax, a in zip(axes.ravel(), ALGS, strict=False):
        cm = np.asarray(metrics[a]["confusion_mean"], dtype=float)
        rown = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(rown, cmap=cmap, vmin=0, vmax=1)
        for i in range(6):
            for j in range(6):
                if cm[i, j] >= 0.5:
                    ax.text(
                        j,
                        i,
                        f"{cm[i, j]:.0f}",
                        ha="center",
                        va="center",
                        fontsize=5.5,
                        color=_ink_on(cmap(rown[i, j])),
                    )
        ax.set_xticks(range(6), short, fontsize=5.5, rotation=45, ha="right")
        ax.set_yticks(range(6), short, fontsize=5.5)
        acc = metrics[a]["metrics"]["accuracy"]["mean"]
        ax.set_title(f"{style.MODEL_NAMES[a]} ({100 * acc:.1f} %)", fontsize=7)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0)
    axes[1, 2].axis("off")
    axes[1, 2].text(
        0.0,
        0.6,
        "Rows: true class; columns: predicted.\nShade: share of the true class\n"
        "(row-normalised); number: images,\nmean over the 5 repeats.",
        fontsize=6.3,
        color=style.INK_2,
        transform=axes[1, 2].transAxes,
    )
    fig.suptitle(
        "Confusion matrices of the five frozen models (OOF)",
        x=0.01,
        ha="left",
        fontsize=8.5,
        fontweight="bold",
    )
    fig.tight_layout()
    return _save(fig, fig_dir, "confusion_matrices")


def fig_per_class(out: Path, fig_dir: Path) -> list[Path]:
    from . import style

    plt = _plt()
    pc = pd.read_csv(out / "validation" / "per_class.csv")
    fig, axes = plt.subplots(1, 2, figsize=(style.WIDTH_IN, 3.0), sharey=True)
    offsets = np.linspace(-0.28, 0.28, len(ALGS))
    for ax, metric in zip(axes, ("recall", "precision"), strict=True):
        for off, a in zip(offsets, ALGS, strict=True):
            sub = pc[pc["model_id"] == a].set_index("class").loc[list(CLASSES)]
            ax.plot(
                sub[metric],
                np.arange(6) + off,
                marker=style.MODEL_MARKERS[a],
                linestyle="none",
                color=style.MODEL_COLORS[a],
                markersize=4.5,
                markeredgecolor=style.SURFACE,
                markeredgewidth=0.5,
                label=style.MODEL_NAMES[a],
            )
        ax.set_title(metric.capitalize(), fontsize=7.5)
        _value_grid(ax)
        ax.set_xlim(min(0.5, float(pc[pc["model_id"].isin(ALGS)][metric].min()) - 0.03), 1.01)
    axes[0].set_yticks(range(6), list(CLASSES), fontsize=6.5)
    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    _head(
        fig,
        "Per-class recall and precision of the five frozen models (OOF, mean of 5 repeats)",
        handles,
        labels,
        ncol=5,
        size=8,
    )
    return _save(fig, fig_dir, "per_class")


LINK_NAMES = {
    "short_side_bin": "short side",
    "aspect_bin": "aspect",
    "icc_family": "ICC profile",
    "qtable_cluster": "JPEG table",
    "framing": "framing",
    "flag_multi": "other fault visible",
    "flag_snow_in_scene": "snow in scene",
    "flag_text": "text overlay",
    "flag_watermark": "watermark",
}
SHORT_CLASS = {
    "Electrical-damage": "Electrical",
    "Physical-Damage": "Physical",
    "Snow-Covered": "Snow",
}


def _head(
    fig,
    title: str,
    handles=None,
    labels=None,
    ncol: int = 1,
    size: float = 7.8,
    legend_size: float = 6.2,
) -> None:
    """Bold title at the top left, an optional figure legend under it, and ``tight_layout`` for
    the panels below both. The offsets are in inches, so the title and the legend never run into
    the panel titles whatever the figure height."""
    import textwrap

    h = fig.get_figheight()
    text = textwrap.fill(title, int(105 * 7.4 / size))
    used = 0.05
    title_artist = fig.suptitle(
        text, x=0.01, y=1 - used / h, ha="left", va="top", fontsize=size, fontweight="bold"
    )
    head = [title_artist]
    used += (text.count("\n") + 1) * size * 1.3 / 72
    if handles:
        rows = -(-len(handles) // ncol)
        legend = fig.legend(
            handles,
            labels,
            loc="upper center",
            ncol=ncol,
            fontsize=legend_size,
            bbox_to_anchor=(0.5, 1 - (used + 0.02) / h),
            frameon=False,
            handletextpad=0.4,
            columnspacing=1.4,
        )
        head.append(legend)
        used += 0.02 + rows * legend_size * 1.8 / 72
    # tight_layout would reserve the title's height a second time; savefig's tight bounding box
    # needs them back in the layout, or it crops them off
    for artist in head:
        artist.set_in_layout(False)
    fig.tight_layout(rect=(0, 0, 1, 1 - (used + 0.04) / h))
    for artist in head:
        artist.set_in_layout(True)


def _min_cell() -> int:
    """The smallest cell the shortcut table gives an interval for (``configs/models/
    search.yaml``); smaller cells are listed image by image."""
    import yaml

    from ..paths import CONFIGS

    cfg = yaml.safe_load((CONFIGS / "models" / "search.yaml").read_text())
    return int(cfg["shortcuts"]["min_cell"])


def _link_label(r) -> str:
    attr = LINK_NAMES.get(r["attribute"], r["attribute"])
    level = str(r["level"])
    if level == "True":
        cue = attr
    elif r["attribute"] == "qtable_cluster":
        cue = f"{attr} {level[:6]}"
    elif level and level[0] in "<>":
        cue = f"{attr} {level[0]} {level[1:]}"
    else:
        cue = f"{attr} = {level}"
    return f"{cue} → {SHORT_CLASS.get(r['label'], r['label'])}"


def fig_shortcuts(out: Path, fig_dir: Path) -> list[Path]:
    from matplotlib.lines import Line2D

    from . import style

    plt = _plt()
    sl = pd.read_csv(out / "validation" / "shortcut_links.csv", keep_default_na=False)
    models = [*ALGS, "baseline-attributes"]
    first = sl[sl["model_id"] == ALGS[0]]
    labels = [
        f"{_link_label(r)}\nn = {int(r['n_recall_with'])} | {int(r['n_false_with'])}"
        for _, r in first.iterrows()
    ]
    n = len(first)
    min_cell = _min_cell()
    fig, axes = plt.subplots(1, 2, figsize=(style.WIDTH_IN, 1.3 + 0.36 * n), sharey=True)
    offsets = np.linspace(-0.3, 0.3, len(models))
    for ax, col, cells, title in (
        (
            axes[0],
            "recall_gap",
            ("n_recall_with", "n_recall_without"),
            "Recall gap (with − without cue)",
        ),
        (
            axes[1],
            "false_gap",
            ("n_false_with", "n_false_without"),
            "False-call gap (with − without cue)",
        ),
    ):
        for off, m in zip(offsets, models, strict=True):
            sub = sl[sl["model_id"] == m]
            vals = np.asarray(pd.to_numeric(sub[col], errors="coerce"), dtype=float)
            small = np.zeros(len(sub), dtype=bool)
            for c in cells:
                small |= np.asarray(pd.to_numeric(sub[c]), dtype=float) < min_cell
            if m.startswith("baseline"):
                color, marker = style.BASELINE_COLORS["attributes"], "X"
            else:
                color, marker = style.MODEL_COLORS[m], style.MODEL_MARKERS[m]
            ys = np.arange(n) + off
            ax.plot(
                vals[~small],
                ys[~small],
                marker=marker,
                linestyle="none",
                color=color,
                markersize=4.3,
                markeredgecolor=style.SURFACE,
                markeredgewidth=0.5,
            )
            ax.plot(
                vals[small],
                ys[small],
                # the filled X's outline reads as two crosses, so the baseline's small cells
                # get the thin cross instead of a hollow one
                marker="x" if marker == "X" else marker,
                linestyle="none",
                markersize=4.3,
                markerfacecolor=style.SURFACE,
                markeredgecolor=color,
                markeredgewidth=0.9,
            )
        ax.axvline(0, color=style.AXIS, linewidth=0.8)
        ax.set_title(title, fontsize=7)
        _value_grid(ax)
    axes[0].set_yticks(range(n), labels, fontsize=5.8)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("recall with cue − recall without (class images)", fontsize=6.3)
    axes[1].set_xlabel("false-call rate with cue − without (other classes)", fontsize=6.3)
    handles = [
        Line2D(
            [],
            [],
            marker=style.MODEL_MARKERS[a],
            linestyle="none",
            color=style.MODEL_COLORS[a],
            markeredgecolor=style.SURFACE,
            markersize=5,
        )
        for a in ALGS
    ]
    handles += [
        Line2D(
            [],
            [],
            marker="X",
            linestyle="none",
            color=style.BASELINE_COLORS["attributes"],
            markeredgecolor=style.SURFACE,
            markersize=5,
        ),
        Line2D(
            [],
            [],
            marker="o",
            linestyle="none",
            markerfacecolor=style.SURFACE,
            markeredgecolor=style.NEUTRALS[1],
            markersize=5,
        ),
    ]
    names = [style.MODEL_NAMES[a] for a in ALGS] + [
        "Attributes only (LR)",
        f"hollow: a cell under {min_cell} images",
    ]
    _head(
        fig,
        "Shortcut check: does the cue change the prediction? (OOF; positive = the model leans "
        "on it; n = class images | other-class images that show the cue)",
        handles,
        names,
        ncol=4,
    )
    return _save(fig, fig_dir, "shortcut_links")


def fig_robustness(out: Path, fig_dir: Path) -> list[Path]:
    from . import style

    plt = _plt()
    rb = pd.read_csv(out / "validation" / "robustness.csv")
    conds = [
        ("normal", "normal pictures", "full"),
        ("degraded_validation", "validated on degraded", "none"),
        ("degraded_both", "trained and validated on degraded", "left"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(style.WIDTH_IN, 2.3), sharey=True)
    for ax, col, title in (
        (axes[0], "accuracy_mean", "Accuracy"),
        (axes[1], "false_electrical_rate", "False 'Electrical-damage' rate"),
    ):
        for i, a in enumerate(ALGS):
            sub = rb[rb["model_id"] == f"{a}-common"].set_index("condition")
            xs = [sub.loc[c, col] for c, _, _ in conds]
            ax.plot(xs, [i] * 3, color=style.MODEL_COLORS[a], linewidth=1.0, alpha=0.6)
            for (_c, lab, fill), x in zip(conds, xs, strict=True):
                ax.plot(
                    x,
                    i,
                    marker=style.MODEL_MARKERS[a],
                    color=style.MODEL_COLORS[a],
                    fillstyle=fill,
                    markersize=6,
                    markerfacecolor=style.SURFACE if fill == "none" else style.MODEL_COLORS[a],
                    markeredgewidth=1.2,
                    markerfacecoloralt=style.SURFACE,
                    linestyle="none",
                    label=lab if i == 0 else None,
                )
        ax.set_title(title, fontsize=7.5)
        _value_grid(ax)
    axes[0].set_yticks(range(len(ALGS)), [style.MODEL_NAMES[a] for a in ALGS], fontsize=6.5)
    axes[0].invert_yaxis()
    from matplotlib.lines import Line2D

    handles = [
        Line2D(
            [],
            [],
            marker="o",
            linestyle="none",
            color=style.NEUTRALS[1],
            fillstyle=fill,  # pyright: ignore[reportArgumentType]
            markerfacecolor=style.SURFACE if fill == "none" else style.NEUTRALS[1],
            markerfacecoloralt=style.SURFACE,
            markeredgewidth=1.2,
            markersize=6,
        )
        for _c, _lab, fill in conds
    ]
    _head(
        fig,
        "Robustness: pictures shrunk to a 160-px short side and re-saved as JPEG q70 "
        "(common feature set)",
        handles,
        [lab for _c, lab, _f in conds],
        ncol=3,
        size=7.6,
    )
    return _save(fig, fig_dir, "robustness")


def fig_error_gallery(out: Path, fig_dir: Path, data_dir: Path) -> list[Path]:
    g = pd.read_csv(out / "validation" / "error_gallery.csv", keep_default_na=False)
    if g.empty:
        return []
    from ..data.dataset import dev_table

    dev = dev_table(data_dir)
    paths = dict(zip(dev["relpath"], dev["path"], strict=True))
    short = SHORT_CLASS
    caps = []
    for _, r in g.iterrows():
        preds = sorted({str(r[f"{a}_pred"]) for a in ALGS})
        label = str(r["label"])
        caps.append(
            f"{r['content_id']} {short.get(label, label)} -> "
            + ", ".join(short.get(x, x) for x in preds)
        )
    path = contact_sheet(
        [[paths[r]] for r in g["relpath"]],
        caps,
        fig_dir / "error_gallery.png",
        "Development images all five frozen models get wrong (OOF, majority of repeats)",
        cols=6,
    )
    return [path]


# --- alt text and the full set ---------------------------------------------------------------


def _pct(v) -> str:
    return f"{100 * float(v):.1f} %"


def _feature_texts(out: Path, specs: dict[str, dict]) -> dict[str, str]:
    """Alt text for the two feature figures, read from the screening tables of a search."""
    texts: dict[str, str] = {}
    fs = pd.read_csv(out / "tuning" / "feature_scores.csv")
    fsi = fs.set_index("feature")
    name = lambda k: feature_name(specs[k])  # noqa: E731
    top = fs.iloc[0]
    hand = [k for k in fs["feature"] if k.startswith("concat[hand-")]
    texts["feature_screening"] = (
        f"Heatmap of out-of-fold accuracy for {len(fs)} feature sets (rows) and the five "
        f"algorithms (columns). {name(top['feature'])} is the best set for every algorithm "
        f"(mean {_pct(top['mean_acc'])}). Pretrained backbones lead; VGG16, the reference "
        f"notebook's model, averages {_pct(fsi.loc['vgg16@224/squash/avg', 'mean_acc'])}; "
        + (f"hand-crafted features together {_pct(fsi.loc[hand[0], 'mean_acc'])}; " if hand else "")
        + f"raw 16x16 pixels {_pct(fsi.loc['pixels16', 'mean_acc'])}."
    )
    a1 = fs[(fs["stage"] == "A1") & fs["feature"].map(lambda k: specs[k]["kind"] == "backbone")]
    parts = []
    for k in list(a1["feature"])[:3]:
        base = specs[k]
        centre = [
            v
            for v in fs["feature"]
            if specs[v].get("backbone") == base["backbone"]
            and specs[v].get("view") == "centre"
            and specs[v].get("pooling") == base["pooling"]
            and specs[v].get("img_size") == base["img_size"]
            and not specs[v].get("flip")
        ]
        if centre:
            parts.append(
                f"{BACKBONE_NAMES[base['backbone']]} {_pct(fsi.loc[k, 'mean_acc'])} to "
                f"{_pct(fsi.loc[centre[0], 'mean_acc'])}"
            )
    texts["feature_variants"] = (
        "Dot plots of out-of-fold accuracy for one-factor variants of the top three backbones, "
        "one marker per algorithm and a tick for their mean. A centre crop raised the mean for "
        "all three (" + "; ".join(parts) + f"). The combined spec reached "
        f"{_pct(top['mean_acc'])}; flip-averaging changed little."
    )
    return texts


def alt_texts(out: Path) -> dict[str, str]:
    """Alt text for every figure: chart type, the main pattern and the key numbers, all read
    from the result tables (a figure whose tables are missing gets no entry)."""
    texts: dict[str, str] = {}
    specs = _specs(out)
    if (out / "tuning" / "feature_scores.csv").exists():
        texts |= _feature_texts(out, specs)
    sel = _selection(out).get("algorithms", {})
    what = {
        "logreg": "accuracy against the regularisation strength C",
        "svm": "a C x gamma heatmap (RBF kernel) and accuracy against C (linear kernel)",
        "knn": "accuracy against the number of neighbours k",
        "dtree": "accuracy against the cost-complexity pruning strength, with training accuracy",
        "mlp": "the TPE search history and accuracy against the L2 strength and the width",
    }
    for alg in ALGS:
        if alg not in sel or not (out / "tuning" / f"tuning_{alg}.csv").exists():
            continue
        rec = sel[alg]["own"]["chosen"]
        n = sum(sel[alg]["n_trials"].values())
        texts[f"tuning_{alg}"] = (
            f"{ALG_TITLES[alg]} tuning: {what[alg]} over {n} configurations on two feature sets. "
            f"Chosen: {PARAM_TEXT[alg](rec['config'])}, out-of-fold accuracy "
            f"{_pct(rec['acc_mean'])} (balanced {_pct(rec['bacc_mean'])}); "
            f"{len(sel[alg]['own']['tie_set'])} configurations "
            "were within one corrected standard error of the best."
        )
    vdir = out / "validation"
    if (vdir / "metrics_summary.csv").exists():
        sm = _summary(out).set_index("model_id")
        acc = ", ".join(f"{ALG_TITLES[a]} {_pct(sm.loc[a, 'accuracy_mean'])}" for a in ALGS)
        best = max(ALGS, key=lambda a: float(sm.loc[a, "accuracy_mean"]))
        texts["model_comparison"] = (
            "Dot plot of out-of-fold accuracy and balanced accuracy with 95 % group-bootstrap "
            f"intervals for the frozen models and two baselines. Accuracy: {acc}. Best: "
            f"{ALG_TITLES[best]} (95 % CI {_pct(sm.loc[best, 'accuracy_ci_low'])} to "
            f"{_pct(sm.loc[best, 'accuracy_ci_high'])}). Baselines: majority class "
            f"{_pct(sm.loc['baseline-majority', 'accuracy_mean'])}, attributes only "
            f"{_pct(sm.loc['baseline-attributes', 'accuracy_mean'])}."
        )
        metrics = json.loads((vdir / "metrics.json").read_text("utf-8"))
        conf = []
        for a in ALGS:
            cm = np.asarray(metrics[a]["confusion_mean"], dtype=float)
            np.fill_diagonal(cm, 0)
            t, q = np.unravel_index(int(cm.argmax()), cm.shape)
            conf.append(f"{ALG_TITLES[a]}: {CLASSES[t]} as {CLASSES[q]} ({cm[t, q]:.1f})")
        texts["confusion_matrices"] = (
            "Five row-normalised confusion matrices (true class in rows). The largest confusion "
            "per model, in images per repeat: " + "; ".join(conf) + "."
        )
        pc = pd.read_csv(vdir / "per_class.csv")
        low = []
        for a in ALGS:
            sub = pc[pc["model_id"] == a].set_index("class")
            c = sub["recall"].idxmin()
            low.append(f"{ALG_TITLES[a]} {c} {_pct(sub.loc[c, 'recall'])}")
        texts["per_class"] = (
            "Dot plot of per-class recall and precision for the five frozen models. The lowest "
            "recall per model: " + "; ".join(low) + "."
        )
    if (vdir / "shortcut_links.csv").exists():
        sl = pd.read_csv(vdir / "shortcut_links.csv", keep_default_na=False)
        for c in ("false_gap", "recall_gap", "n_false_with", "n_false_without"):
            sl[c] = pd.to_numeric(sl[c], errors="coerce")
        min_cell = _min_cell()
        # the same cells the figure draws filled: at least min_cell images on both sides
        full = sl[(sl["n_false_with"] >= min_cell) & (sl["n_false_without"] >= min_cell)]
        own = full[full["model_id"].isin(ALGS)]
        fg = own.loc[own["false_gap"].idxmax()]
        cell = own[(own["attribute"] == "framing") & (own["level"].astype(str) == "cell")]
        att = full[full["model_id"] == "baseline-attributes"]
        close_up = (
            f" Close-up (cell-level) framing raises false Electrical-damage calls by "
            f"{100 * cell['false_gap'].min():.0f} to {100 * cell['false_gap'].max():.0f} points "
            f"across the five models ({int(cell['n_false_with'].iloc[0])} other-class images)."
            if not cell.empty
            else ""
        )
        texts["shortcut_links"] = (
            "Dot plot, one row per strong attribute-to-class link found in S1, of how much the "
            "cue changes recall of the class and false calls of the class (positive = the model "
            f"leans on the cue). Among cells with at least {min_cell} images, the largest "
            f"false-call gap is {100 * fg['false_gap']:.0f} points ({ALG_TITLES[fg['model_id']]}, "
            f"{_link_label(fg).replace(' → ', ' to ')}, {int(fg['n_false_with'])} other-class "
            f"images); the attributes-only baseline reaches up to "
            f"{100 * att['false_gap'].max():.0f} points." + close_up + " Hollow markers: cells "
            f"under {min_cell} images (for example the single non-snow image with snow)."
        )
    if (vdir / "robustness.csv").exists():
        rbt = pd.read_csv(vdir / "robustness.csv")
        rb = {str(c): float(g["accuracy_mean"].mean()) for c, g in rbt.groupby("condition")}
        fe = rbt.pivot_table(index="model_id", columns="condition", values="false_electrical_rate")
        rises = bool((fe["degraded_validation"] > fe["normal"]).all())
        texts["robustness"] = (
            "Dot plot of accuracy and false Electrical-damage rate for the five common-feature "
            "models on normal and degraded pictures (160-px short side, JPEG quality 70). Mean "
            f"accuracy over the five models: normal {_pct(rb['normal'])}, degraded validation "
            f"only {_pct(rb['degraded_validation'])}, trained and validated on degraded "
            f"{_pct(rb['degraded_both'])}. "
            + (
                "The false Electrical-damage rate rises for every model when only the "
                "validation pictures are degraded."
                if rises
                else "The false Electrical-damage rate does not rise for every model when only "
                "the validation pictures are degraded."
            )
        )
    if (vdir / "error_gallery.csv").exists():
        g = pd.read_csv(vdir / "error_gallery.csv", keep_default_na=False)
        counts = g["label"].value_counts()
        texts["error_gallery"] = (
            f"Contact sheet of the {len(g)} development images that all five frozen models get "
            "wrong out of fold (" + ", ".join(f"{c} {n}" for c, n in counts.items()) + ")."
        )
    tdir = out / "tuning"
    if (tdir / "early_check.json").exists():
        ec = json.loads((tdir / "early_check.json").read_text("utf-8"))
        texts["early_check_pairs_1"] = texts["early_check_pairs_2"] = (
            f"Contact sheet of the {ec['n_pairs_listed'] // 2} most similar cross-group image "
            "pairs per backbone that no human had judged different; none shows the same photo "
            "or scene (decision D24)."
        )
        texts["early_check_errors"] = (
            f"Contact sheet of the {ec['n_confident_errors']} images that the best screening "
            "logistic regression and k-NN both reject (out-of-fold p(label) < 0.1)."
        )
    return texts


ALG_TITLES = {
    "logreg": "Logistic regression",
    "svm": "SVM",
    "knn": "k-NN",
    "dtree": "Decision tree",
    "mlp": "MLP",
}


def make_all(out: Path, data_dir: Path) -> list[Path]:
    fig_dir = out / "figures" / "models"
    paths: list[Path] = []
    tdir = out / "tuning"
    if (tdir / "feature_scores.csv").exists() and (tdir / "screening.csv").exists():
        paths += fig_feature_screening(out, fig_dir)
        paths += fig_feature_variants(out, fig_dir)
    else:
        # an output folder made without --search: the search history lives in results/tuning
        print(f"feature and tuning figures skipped: no search tables in {tdir}", flush=True)
    if (tdir / "tuning_logreg.csv").exists():
        paths += fig_tuning_logreg(out, fig_dir)
        paths += fig_tuning_svm(out, fig_dir)
        paths += fig_tuning_knn(out, fig_dir)
        paths += fig_tuning_dtree(out, fig_dir)
        paths += fig_tuning_mlp(out, fig_dir)
    if (out / "validation" / "metrics_summary.csv").exists():
        paths += fig_model_comparison(out, fig_dir)
        paths += fig_confusion(out, fig_dir)
        paths += fig_per_class(out, fig_dir)
        paths += fig_shortcuts(out, fig_dir)
        paths += fig_robustness(out, fig_dir)
        paths += fig_error_gallery(out, fig_dir, data_dir)
    (out / "validation").mkdir(parents=True, exist_ok=True)
    (out / "validation" / "figure_alt_text.json").write_text(
        json.dumps(alt_texts(out), indent=2, ensure_ascii=False) + "\n", "utf-8"
    )
    return paths
