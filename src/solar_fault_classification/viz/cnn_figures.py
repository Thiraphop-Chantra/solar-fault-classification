"""Figures of the CNN search and the frozen CNN (S3), from the tables in ``<out>/cnn/`` and the
search records. Text in English; colours from ``viz/style.py`` (the CNN's near-black for the
chosen item, neutrals for the rest, so no new hue is needed). Saved to ``<out>/figures/cnn/``."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..paths import CLASSES
from . import style
from .model_figures import _head, _plt, _save

BACKBONE_NAMES = {
    "convnext_tiny": "ConvNeXt-T (IN-22k)",
    "dinov3_convnext_tiny": "DINOv3 ConvNeXt-T",
    "resnet50": "ResNet-50",
    "efficientnet_b0": "EfficientNet-B0",
    "vgg16": "VGG16 (reference notebook)",
}
CHOSEN, OTHER = style.MODEL_COLORS["cnn"], style.NEUTRALS[3]
# Annotation arrows are drawn from point to point: matplotlib's default 2 pt shrink at each end
# reverses or hides an arrow shorter than about 4 pt (S4 audit: most masking arrows).
MASK_ARROW = {"arrowstyle": "->", "color": CHOSEN, "lw": 1, "shrinkA": 0, "shrinkB": 0}


def gradcam_caption(content_id: str, label: str, pred: int, p_pred: float, map_class: int) -> str:
    """Caption of one Grad-CAM tile: the frozen (V6) prediction, and the class the map explains
    when that is not the same class (the record keeps the map of the class the fold model
    predicted from its V3 views; they differ for 5 of the 128 gallery pictures)."""
    ok = "right" if pred == CLASSES.index(label) else "WRONG"
    text = f"{content_id}  true {label}\npred {CLASSES[pred]} ({p_pred:.2f}) {ok}"
    if map_class != pred:
        text += f"\nmap: {CLASSES[map_class]} (the fold model's V3 class)"
    return text


def _fold_accs(row) -> np.ndarray:
    return np.asarray(json.loads(row["fold_acc"]), dtype=float)


def fig_backbones(out: Path, fig_dir: Path) -> list[Path]:
    plt = _plt()
    t = pd.read_csv(Path(out) / "cnn" / "screening.csv", keep_default_na=False)
    c1 = t[t["stage"] == "C1"].sort_values("acc_mean")
    sel = json.loads((Path(out) / "cnn" / "selection.json").read_text())
    winner = sel["C1"]["backbone"]
    fig, ax = plt.subplots(figsize=(style.WIDTH_IN, 2.6))
    for i, (_, r) in enumerate(c1.iterrows()):
        c = CHOSEN if r["backbone"] == winner else OTHER
        f = _fold_accs(r)
        ax.scatter(f, np.full(len(f), i), s=10, color=c, alpha=0.45, linewidths=0)
        ax.scatter(
            [r["acc_mean"]], [i], s=48, color=c, marker="*" if c == CHOSEN else "o", zorder=3
        )
        ax.text(
            r["acc_mean"],
            i + 0.28,
            f"{r['acc_mean']:.1%}  ({r['img_per_s']:.1f} img/s per worker)",
            fontsize=6.5,
            color=style.INK_2,
            ha="center",
        )
    ax.set_yticks(range(len(c1)), [BACKBONE_NAMES.get(b, b) for b in c1["backbone"]])
    ax.set_xlabel("Out-of-fold accuracy, repeat 0 (small dots: the 5 folds)")
    ax.grid(axis="x")
    _head(fig, "C1: every backbone fine-tuned with the same recipe R0 (the chosen one starred)")
    return _save(fig, fig_dir, "cnn_backbones")


def fig_factors(out: Path, fig_dir: Path) -> list[Path]:
    path = Path(out) / "cnn" / "factors.csv"
    if not path.exists():
        return []
    plt = _plt()
    t = pd.read_csv(path, keep_default_na=False)
    base = t[t["factor"] == ""]
    if base.empty:  # older exports: R0 only in the screening table
        r0 = pd.read_csv(Path(out) / "cnn" / "screening.csv", keep_default_na=False)
        base = r0[(r0["stage"] == "C2") & r0["label"].str.startswith("R0")]
    base = base.iloc[0]
    base_cost = float(base["fold_seconds"])
    t = t[t["factor"] != ""].copy()
    t["name"] = t["factor"] + " = " + t["level"]
    t["delta_bacc"] = t["bacc_mean"].astype(float) - float(base["bacc_mean"])
    t = t.sort_values("delta_accuracy_vs_r0")
    fig, ax = plt.subplots(figsize=(style.WIDTH_IN, 0.32 * len(t) + 1.0))
    for i, (_, r) in enumerate(t.iterrows()):
        c = CHOSEN if str(r["chosen"]) == "True" else OTHER
        ax.barh(i, r["delta_accuracy_vs_r0"] * 100, color=c, height=0.6)
        ax.scatter([r["delta_bacc"] * 100], [i], marker="|", s=110, color=style.INK, zorder=3)
        ax.text(
            1.01,
            i,
            f"cost x{float(r['fold_seconds']) / base_cost:.2f}",
            va="center",
            fontsize=6.3,
            color=style.INK_2,
            transform=ax.get_yaxis_transform(),
        )
    ax.axvline(0, color=style.AXIS, linewidth=0.8)
    ax.set_yticks(range(len(t)), t["name"])
    ax.set_xlabel(
        "Change against R0, percentage points (repeat 0): bar = accuracy, tick = balanced accuracy"
    )
    better = int((t["delta_accuracy_vs_r0"] > 0).sum())
    lead = (
        "C2: no single change beat R0 on repeat 0"
        if better == 0
        else f"C2: {better} of {len(t)} single changes beat R0 on repeat 0"
    )
    kept = t[t["chosen"].astype(str) == "True"]
    if kept.empty:
        tail = "; D20 kept none"
    else:
        how = (
            "better than R0"
            if float(kept["delta_accuracy_vs_r0"].max()) > 0
            else "tied with R0, higher balanced accuracy"
        )
        tail = f"; D20 kept {', '.join(kept['name'])} (dark: {how})"
    _head(fig, lead + tail)
    return _save(fig, fig_dir, "cnn_factors")


def _short_views(views: str) -> str:
    """'centre-x1.15 + centre-flip-x1.15' -> 'centre ×1.15 + flip'; all eight -> 'all 8 views'."""
    parts = [p.strip() for p in views.split("+")]
    if len(parts) == 8:
        return "all 8 views"
    bases: list[str] = []
    for p in parts:
        b = p.replace("-flip", "")
        if b not in bases:
            bases.append(b)
    names = [b.replace("-x1.15", " ×1.15") for b in bases]
    return " & ".join(names) + (" + flip" if any("-flip" in p for p in parts) else "")


def fig_seeds_tta(out: Path, fig_dir: Path) -> list[Path]:
    plt = _plt()
    seeds = pd.read_csv(Path(out) / "cnn" / "seeds.csv")
    tta = pd.read_csv(Path(out) / "cnn" / "tta.csv").sort_values("accuracy")
    reps = seeds[seeds["model"].str.startswith("repeat")]
    per_seed = seeds[seeds["model"].str.startswith("seed")]
    x3 = seeds[seeds["model"].str.startswith("cnn-x3")]
    main = int(np.asarray(reps["base_seed"])[0]) if len(reps) else None
    rows = [(f"{m}", a, OTHER, "o") for m, a in zip(reps["model"], reps["accuracy"], strict=True)]
    rows += [None]  # gap between the two groups
    rows += [
        (f"seed {s}" + (" (main)" if s == main else "") + ", repeat 0", a, style.NEUTRALS[1], "o")
        for s, a in zip(per_seed["base_seed"], per_seed["accuracy"], strict=True)
    ]
    rows += [("mean of the 3 seeds, repeat 0", a, CHOSEN, "D") for a in x3["accuracy"]]
    fig, (a, b) = plt.subplots(
        2,
        1,
        figsize=(style.WIDTH_IN, 4.6),
        sharex=True,
        gridspec_kw={"height_ratios": [len(rows), len(tta)]},
    )
    ticks, labels = [], []
    for i, r in enumerate(rows):
        if r is None:
            continue
        name, acc, c, m = r
        a.scatter(acc * 100, i, color=c, s=30, marker=m, zorder=3)
        ticks.append(i)
        labels.append(name)
    a.set_yticks(ticks, labels, fontsize=6.5)
    a.invert_yaxis()
    a.grid(axis="x")
    sub = {"loc": "left", "fontsize": 7.2, "fontweight": "normal", "color": style.INK}
    a.set_title("Five repeats with the main seed, and three seeds on repeat 0", **sub)
    for i, (_, r) in enumerate(tta.iterrows()):
        c = CHOSEN if bool(r["chosen"]) else OTHER
        mk = "*" if bool(r["chosen"]) else "o"
        b.scatter(r["accuracy"] * 100, i, color=c, s=style.marker_area(mk, 30), marker=mk, zorder=3)
    b.set_yticks(
        range(len(tta)),
        [f"{v}: {_short_views(w)}" for v, w in zip(tta["variant"], tta["views"], strict=True)],
        fontsize=6.5,
    )
    b.grid(axis="x")
    b.set_title("Test-time augmentation variants, repeats 0-4 (star: chosen by D20)", **sub)
    b.set_xlabel("Out-of-fold accuracy (%)")
    span = lambda s: (s.max() - s.min()) * 100  # noqa: E731
    _head(
        fig,
        f"Frozen CNN: seeds move accuracy by {span(per_seed['accuracy']):.1f} points and "
        f"repeats by {span(reps['accuracy']):.1f}; the TTA variants differ by "
        f"{span(tta['accuracy']):.1f}",
    )
    return _save(fig, fig_dir, "cnn_seeds_tta")


def fig_training(store_dir: Path, entry: dict, dev, fig_dir: Path) -> list[Path]:
    from ..cnn import runner as R

    plt = _plt()
    fig, ax = plt.subplots(figsize=(style.WIDTH_IN, 2.3))
    seed = int(entry["final_seeds"]["cnn"])
    for f in np.unique(dev.folds[0]):
        meta = R.read_record(store_dir, entry["config_hash"], seed, 0, int(f)).meta
        loss = meta["epoch_loss"]
        ax.plot(range(1, len(loss) + 1), loss, color=CHOSEN, alpha=0.35 + 0.1 * int(f), linewidth=1)
    eps = float(entry["config"].get("label_smoothing") or 0.0)
    k = int(entry["config"].get("n_classes", len(CLASSES)))
    if eps > 0:  # the lowest loss label smoothing allows: the entropy of the smoothed target
        hi, lo = 1 - eps + eps / k, eps / k
        floor = -(hi * np.log(hi) + (k - 1) * lo * np.log(lo))
        ax.axhline(floor, color=style.INK_2, linewidth=0.8, linestyle="--")
        ax.set_ylim(bottom=floor - 0.15)
        ax.text(
            int(entry["config"]["epochs"]),
            floor - 0.02,
            f"dashed: lowest loss possible with label smoothing {eps:g} ({floor:.2f})",
            fontsize=6.3,
            color=style.INK_2,
            ha="right",
            va="top",
        )
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Training loss")
    ax.grid(axis="y")
    _head(fig, "Frozen CNN: training loss per epoch, one line per repeat-0 fold")
    return _save(fig, fig_dir, "cnn_training")


def fig_overlay(out: Path, fig_dir: Path) -> list[Path]:
    path = Path(out) / "cnn" / "overlay_masking.csv"
    if not path.exists():
        return []
    raw = pd.read_csv(path)
    if raw.empty:
        return []
    raw["changed"] = raw["pred_plain"] != raw["pred_masked"]
    t = (
        raw.groupby(["content_id", "label"], as_index=False)
        .agg(
            plain=("p_label_plain", "mean"),
            masked=("p_label_masked", "mean"),
            changed=("changed", "sum"),
            n=("repeat", "nunique"),
        )
        .sort_values("content_id", ascending=False)
    )
    plt = _plt()
    fig, ax = plt.subplots(figsize=(style.WIDTH_IN, 0.28 * len(t) + 1.0))
    for i, r in enumerate(t.to_dict("records")):
        ax.annotate(
            "",
            xy=(r["masked"], i),
            xytext=(r["plain"], i),
            arrowprops=MASK_ARROW,
            zorder=4,  # above the dot, so an arrow shorter than the dot still shows its head
        )
        ax.scatter([r["plain"]], [i], color=OTHER, s=18, zorder=3)
        ax.text(
            1.01,
            i,
            f"{int(r['changed'])}/{int(r['n'])} changed",
            va="center",
            fontsize=6.0,
            color=style.INK_2,
            transform=ax.get_yaxis_transform(),
        )
    ax.set_yticks(
        range(len(t)),
        [f"{c} ({lab})" for c, lab in zip(t["content_id"], t["label"], strict=True)],
        fontsize=6.5,
    )
    ax.set_xlim(0, 1)
    n_rep = int(t["n"].max())
    ax.set_xlabel(
        f"Probability of the true class, mean of {n_rep} repeats: dot = as is, "
        "arrow head = overlay masked"
    )
    _head(
        fig,
        f"Masking arrows, rings and captions changes {int(raw['changed'].sum())} of {len(raw)} "
        "out-of-fold CNN predictions",
    )
    return _save(fig, fig_dir, "cnn_overlay_masking")


def _overlay_cam(img, cam: np.ndarray, side: int = 256):
    """The picture squashed to ``side`` with the CAM (0-1) as a translucent heat layer."""
    from matplotlib import colormaps
    from PIL import Image

    base = img.convert("RGB").resize((side, side), Image.Resampling.BICUBIC)
    heat = Image.fromarray((np.clip(cam, 0, 1) * 255).astype(np.uint8)).resize((side, side))
    rgba = colormaps["magma"](np.asarray(heat) / 255.0)
    layer = Image.fromarray((rgba[..., :3] * 255).astype(np.uint8))
    return Image.blend(base, layer, 0.45)


def gradcam_sheets(
    store_dir: Path, entry: dict, dev, gallery: pd.DataFrame, fig_dir: Path
) -> list[Path]:
    """One sheet per gallery group: picture, then the map for the predicted class (squash view)
    from the repeat-0 fold model that never saw the picture."""
    from PIL import Image, ImageDraw

    from ..cnn import runner as R
    from ..data.image_io import load_rgb

    seed = int(entry["final_seeds"]["cnn"])
    cams, targets, probs = {}, {}, {}
    for f in np.unique(dev.folds[0]):
        rec = R.read_record(store_dir, entry["config_hash"], seed, 0, int(f))
        views = [rec.views.index(v) for v in entry["eval_variant"]["views"]]
        for k, rel in enumerate(rec.cam_relpaths):
            cams[rel], targets[rel] = rec.cam[k], rec.cam_targets[k]
            probs[rel] = rec.probs[rec.relpaths.index(rel)][views].mean(axis=0)
    paths = {r: p for r, p in zip(dev.relpaths, dev.items["path"], strict=True)}
    out = []
    groups = sorted({g for gs in gallery["groups"] for g in gs.split(";")})
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    for group in groups:
        rows = gallery[gallery["groups"].str.split(";").apply(lambda gs, g=group: g in gs)]
        rows = rows[rows["relpath"].isin(cams)]
        if rows.empty:
            continue
        tiles = []
        for r in rows.itertuples():
            img = load_rgb(paths[r.relpath])
            p = probs[r.relpath]
            pred = int(p.argmax())
            cam = cams[r.relpath][1, 0].astype(np.float32)  # squash view, first map target
            pic = img.convert("RGB").resize((256, 256))
            tile = Image.new("RGB", (512 + 6, 256 + 46), "white")
            tile.paste(pic, (0, 46))
            tile.paste(_overlay_cam(img, cam), (262, 46))
            ImageDraw.Draw(tile).text(
                (3, 2),
                gradcam_caption(
                    r.content_id, r.label, pred, float(p[pred]), int(targets[r.relpath][0])
                ),
                fill="black",
            )
            tiles.append(tile)
        cols = 2
        for page in range(0, len(tiles), 12):
            part = tiles[page : page + 12]
            sheet = Image.new("RGB", (cols * 524, ((len(part) + 1) // 2) * 308 + 30), "white")
            ImageDraw.Draw(sheet).text(
                (6, 8),
                f"Grad-CAM, gallery group '{group}' (out-of-fold, squash view; map of the class "
                "the fold model predicted)",
                fill="black",
            )
            for i, t in enumerate(part):
                sheet.paste(t, ((i % 2) * 524, 30 + (i // 2) * 308))
            name = fig_dir / f"gradcam_{group}_{page // 12 + 1}.png"
            sheet.save(name)
            out.append(name)
    return out


def make_cnn_figures(
    out: Path, store_dir: Path, entry: dict, dev, gallery: pd.DataFrame | None
) -> list[Path]:
    fig_dir = Path(out) / "figures" / "cnn"
    paths = []
    paths += fig_backbones(out, fig_dir)
    paths += fig_factors(out, fig_dir)
    paths += fig_seeds_tta(out, fig_dir)
    paths += fig_training(store_dir, entry, dev, fig_dir)
    paths += fig_overlay(out, fig_dir)
    if gallery is not None:
        paths += gradcam_sheets(store_dir, entry, dev, gallery, fig_dir)
    return paths


OCCLUSION_FULL = 0.25  # a drop in probability this large or larger gets full colour


def occlusion_colour(drop: np.ndarray, full: float = OCCLUSION_FULL) -> np.ndarray:
    """Drops in probability on one fixed scale for every picture (0: none, ``full`` or more: full
    colour), so a map whose largest drop is 0.001 stays blank instead of being stretched."""
    return np.clip(np.asarray(drop, dtype=np.float32) / full, 0, 1)


def occlusion_sheets(out: Path, dev) -> list[Path]:
    """Picture, then the MLP's occlusion map for its predicted class (8 × 8 grid, upsampled), on
    one colour scale for every picture, with the largest drop written above it."""
    from PIL import Image, ImageDraw

    from ..data.image_io import load_rgb
    from ..features.backbone import image_to_tensor  # noqa: F401  (same view as the model)

    edir = Path(out) / "explain"
    if not (edir / "mlp_occlusion.npz").exists():
        return []
    z = np.load(edir / "mlp_occlusion.npz")
    rows = pd.read_csv(edir / "mlp_occlusion.csv", keep_default_na=False)
    paths = {r: p for r, p in zip(dev.relpaths, dev.items["path"], strict=True)}
    tiles = []
    for k, r in enumerate(rows.to_dict("records")):
        img = load_rgb(paths[r["relpath"]])
        w, h = img.size
        s = 256 / min(w, h)
        im = img.resize((max(256, round(w * s)), max(256, round(h * s))))
        left, top = (im.width - 256) // 2, (im.height - 256) // 2
        pic = im.crop((left, top, left + 256, top + 256))  # the centre view the features use
        drop = np.asarray(z["maps"][k][0], dtype=np.float32)
        tile = Image.new("RGB", (518, 290), "white")
        tile.paste(pic, (0, 34))
        tile.paste(_overlay_cam(pic, occlusion_colour(drop)), (262, 34))
        ImageDraw.Draw(tile).text(
            (3, 2),
            f"{r['content_id']} [{r['groups']}]\ntrue {r['label']}, MLP {r['pred']} "
            f"({r['p_pred']:.2f}); "
            f"largest drop {max(0.0, float(drop.max())):.2f}",
            fill="black",
        )
        tiles.append(tile)
    fig_dir = Path(out) / "figures" / "explain"
    fig_dir.mkdir(parents=True, exist_ok=True)
    out_paths = []
    for page in range(0, len(tiles), 12):
        part = tiles[page : page + 12]
        sheet = Image.new("RGB", (2 * 524, ((len(part) + 1) // 2) * 296 + 30), "white")
        ImageDraw.Draw(sheet).text(
            (6, 4),
            "Occlusion maps of the MLP on DINOv3 features (out-of-fold; centre view). Colour: drop "
            "in p(predicted class) when a cell is masked,\non one scale for every picture (full "
            f"at {OCCLUSION_FULL:g} or more). No colour: no single cell changes the decision.",
            fill="black",
        )
        for i, t in enumerate(part):
            sheet.paste(t, ((i % 2) * 524, 30 + (i // 2) * 296))
        name = fig_dir / f"mlp_occlusion_{page // 12 + 1}.png"
        sheet.save(name)
        out_paths.append(name)
    return out_paths
