"""Figures for the report's data section (S1). All text is English.

Every figure reads only the CSVs that `prepare-data` wrote and the raw images, and is written
as PNG (300 dpi) and SVG to ``<out>/figures/data/``.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import PathPatch, Rectangle  # noqa: E402
from matplotlib.path import Path as MplPath  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402
from PIL import Image  # noqa: E402

from ..data.image_io import load_rgb  # noqa: E402
from ..paths import CLASSES, RAW_IMAGES  # noqa: E402
from ..runtime import MAIN_SEED  # noqa: E402
from . import style  # noqa: E402

SHORT = {
    "Bird-drop": "Bird-drop",
    "Clean": "Clean",
    "Dusty": "Dusty",
    "Electrical-damage": "Electrical-damage",
    "Physical-Damage": "Physical-Damage",
    "Snow-Covered": "Snow-Covered",
}


ATTRIBUTE_NAMES = {
    "flag_snow_in_scene": "snow anywhere in the picture",
    "framing": "framing (cell / module / array / scene)",
    "icc_family": "colour profile (ICC) family",
    "qtable_cluster": "JPEG quantisation table (source)",
    "short_side_bin": "resolution (shorter side)",
    "flag_composite": "collage",
    "flag_annotation": "drawn arrows / circles",
    "flag_multi": "other class also visible",
    "flag_animal": "bird or animal in picture",
    "bytes_per_pixel_bin": "bytes per pixel (compression)",
    "aspect_bin": "aspect ratio",
    "flag_screenshot": "screenshot",
    "flag_text": "text overlay",
    "flag_watermark": "watermark",
    "flag_studio": "studio / product shot",
    "flag_people_tools": "people or tools",
    "uniform_border": "flat border / letterbox",
    "exif_camera_present": "camera EXIF present",
    "jpeg_quality_bin": "JPEG quality",
    "real_format": "file format (JPEG / PNG / MPO)",
}


def _save(fig, out_dir: Path, name: str) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / f"{name}.png", out_dir / f"{name}.svg"]
    fig.savefig(paths[0], bbox_inches="tight", pad_inches=0.04)
    fig.savefig(paths[1], bbox_inches="tight", pad_inches=0.04, metadata={"Date": None})
    plt.close(fig)
    return paths


def _rounded_hbar(ax, y, left, width, height, color, round_end=True, radius_pt=2.5):
    """Horizontal bar with a rounded data end and a square baseline end (call after limits)."""
    if width <= 0:
        return
    if not round_end:
        ax.add_patch(Rectangle((left, y - height / 2), width, height, color=color, lw=0))
        return
    px = ax.transData.transform([(0, 0), (1, 1)])
    ppu_x, ppu_y = abs(px[1, 0] - px[0, 0]), abs(px[1, 1] - px[0, 1])
    r_px = radius_pt * ax.figure.dpi / 72
    rx = min(r_px / ppu_x, width / 2)
    ry = min(r_px / ppu_y, height / 2)
    x0, x1, y0, y1 = left, left + width, y - height / 2, y + height / 2
    verts = [
        (x0, y0),
        (x1 - rx, y0),
        (x1, y0),
        (x1, y0 + ry),
        (x1, y1 - ry),
        (x1, y1),
        (x1 - rx, y1),
        (x0, y1),
        (x0, y0),
    ]
    codes = [
        MplPath.MOVETO,
        MplPath.LINETO,
        MplPath.CURVE3,
        MplPath.CURVE3,
        MplPath.LINETO,
        MplPath.CURVE3,
        MplPath.CURVE3,
        MplPath.LINETO,
        MplPath.CLOSEPOLY,
    ]
    ax.add_patch(PathPatch(MplPath(verts, codes), color=color, lw=0))


def _hgrid(ax):
    ax.xaxis.grid(True, color=style.GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)


def fig_cleaning_and_split(data: Path, out_dir: Path) -> list[Path]:
    """(a) What happened to each raw class folder; (b) the final train/test split."""
    cs = pd.read_csv(data / "cleaning_summary.csv").set_index("class")
    sp = pd.read_csv(data / "split_summary.csv").set_index("class")
    classes = list(CLASSES)[::-1]
    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(style.WIDTH_IN, 3.0),
        sharey=True,
        gridspec_kw={"width_ratios": [1.55, 1], "wspace": 0.06},
    )
    parts = [
        ("kept", None),
        ("exact copy removed", style.NEUTRALS[0]),
        ("near-duplicate copy removed", style.NEUTRALS[1]),
        ("excluded by rule", style.NEUTRALS[2]),
        ("moved to another class", style.NEUTRALS[3]),
    ]
    h = 0.56
    ax1.set_xlim(0, 262)
    ax1.set_xticks([0, 50, 100, 150, 200])
    ax1.set_ylim(-0.6, len(classes) - 0.4)
    for i, cls in enumerate(classes):
        r = cs.loc[cls]
        kept_own = int(r["final_kept"] - r["relabelled_in"])
        excluded = int(r[[c for c in cs.columns if c.startswith("excluded_")]].sum())
        values = [
            kept_own,
            int(r["exact_copies_removed"]),
            int(r["near_copies_removed"]),
            excluded,
            int(r["relabelled_out"]),
        ]
        left = 0
        last = max(k for k, v in enumerate(values) if v > 0)
        for k, ((_name, color), v) in enumerate(zip(parts, values, strict=True)):
            c = style.CLASS_COLORS[cls] if color is None else color
            _rounded_hbar(ax1, i, left, v, h, c, round_end=(k == last))
            if k < last and v > 0:  # 1.2 pt surface gap between touching segments
                ax1.add_patch(
                    Rectangle((left + v - 0.6, i - h / 2), 1.2, h, color=style.SURFACE, lw=0)
                )
            left += v
        ax1.text(
            left + 4,
            i,
            f"{int(r['raw_files'])} \u2192 {int(r['final_kept'])}",
            va="center",
            ha="left",
            fontsize=7,
            color=style.INK_2,
        )
    ax1.set_yticks(range(len(classes)), [SHORT[c] for c in classes])
    ax1.set_xlabel(
        "images in the raw class folder (label: raw \u2192 final, incl. images moved in)"
    )
    ax1.set_title("(a) Cleaning per raw folder\n(class colour = kept from this folder)")
    _hgrid(ax1)
    removal = [(n, c) for n, c in parts if c is not None]
    fig.legend(
        [Rectangle((0, 0), 1, 1, color=c) for _n, c in removal],
        [n for n, _c in removal],
        loc="upper center",
        ncol=4,
        bbox_to_anchor=(0.5, -0.02),
        fontsize=6.8,
        handlelength=1.0,
        columnspacing=1.2,
    )
    ax2.set_xlim(0, 215)
    for i, cls in enumerate(classes):
        tr, te = int(sp.loc[cls, "train"]), int(sp.loc[cls, "test"])
        c = style.CLASS_COLORS[cls]
        _rounded_hbar(ax2, i, 0, tr, h, c, round_end=False)
        ax2.add_patch(Rectangle((tr - 0.6, i - h / 2), 1.2, h, color=style.SURFACE, lw=0))
        _rounded_hbar(ax2, i, tr, te, h, c, round_end=True)
        ax2.add_patch(
            Rectangle(
                (tr, i - h / 2),
                te,
                h,
                facecolor="none",
                edgecolor=style.SURFACE,
                hatch="////",
                lw=0,
            )
        )
        ax2.text(
            tr + te + 3, i, f"{tr} + {te}", va="center", ha="left", fontsize=7, color=style.INK_2
        )
    ax2.set_xlabel("final images")
    n_tr, n_te = int(sp.loc["all", "train"]), int(sp.loc["all", "test"])
    ax2.set_title(f"(b) Final split\ntrain {n_tr} + test {n_te} (hatched)")
    _hgrid(ax2)
    return _save(fig, out_dir, "cleaning_and_split")


def _tile(img: Image.Image, size: int, bg=(64, 64, 64)) -> Image.Image:
    img = img.convert("RGB")
    s = size / max(img.size)
    im = img.resize(
        (max(1, round(img.width * s)), max(1, round(img.height * s))), Image.Resampling.LANCZOS
    )
    out = Image.new("RGB", (size, size), bg)
    out.paste(im, ((size - im.width) // 2, (size - im.height) // 2))
    return out


def fig_samples(data: Path, out_dir: Path, per_class: int = 6) -> list[Path]:
    split = pd.read_csv(data / "split.csv", keep_default_na=False)
    train = split[split["split"] == "train"]
    rng = np.random.default_rng(MAIN_SEED)
    fig, axes = plt.subplots(
        len(CLASSES),
        per_class,
        figsize=(style.WIDTH_IN, 6.6),
        gridspec_kw={"wspace": 0.04, "hspace": 0.06},
    )
    for r, cls in enumerate(CLASSES):
        pool = sorted(train.loc[train["label"] == cls, "relpath"])
        pick = rng.choice(pool, size=per_class, replace=False)
        for c, rel in enumerate(pick):
            ax = axes[r, c]
            ax.imshow(_tile(load_rgb(RAW_IMAGES / rel), 360))
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
        axes[r, 0].set_ylabel(
            SHORT[cls],
            rotation=0,
            ha="right",
            va="center",
            fontsize=8,
            color=style.INK,
            labelpad=14,
        )
        axes[r, 0].add_patch(
            Rectangle(
                (-0.075, 0.15),
                0.035,
                0.7,
                transform=axes[r, 0].transAxes,
                color=style.CLASS_COLORS[cls],
                clip_on=False,
            )
        )
    fig.suptitle(
        f"Random training images per class (seed {MAIN_SEED}), shown whole (letterboxed)",
        x=0.12,
        ha="left",
        fontsize=9,
        fontweight="bold",
        y=0.915,
    )
    return _save(fig, out_dir, "class_samples")


def fig_image_size(data: Path, out_dir: Path) -> list[Path]:
    images = pd.read_csv(data / "images.csv", keep_default_na=False)
    kept = images[images["status"] == "kept"]
    rng = np.random.default_rng(MAIN_SEED)
    fig, ax = plt.subplots(figsize=(style.WIDTH_IN * 0.8, 2.5))
    classes = list(CLASSES)[::-1]
    for i, cls in enumerate(classes):
        sub = kept[kept["final_label"] == cls]
        short = np.minimum(sub["width"].astype(int), sub["height"].astype(int)).to_numpy()
        y = i + rng.uniform(-0.22, 0.22, size=len(short))
        ax.scatter(
            short,
            y,
            s=7,
            color=style.CLASS_COLORS[cls],
            alpha=0.85,
            lw=0.4,
            edgecolor=style.SURFACE,
            marker=style.CLASS_MARKERS[cls],
            zorder=3,
        )
        q1, med, q3 = np.percentile(short, [25, 50, 75])
        ax.plot([q1, q3], [i, i], color=style.INK, lw=1.6, solid_capstyle="round", zorder=4)
        ax.plot([med], [i], marker="|", ms=11, mew=2, color=style.INK, zorder=5)
        ax.text(
            1.01,
            i,
            f"median {med:.0f} px (n={len(short)})",
            va="center",
            fontsize=7,
            color=style.INK_2,
            transform=blended_transform_factory(ax.transAxes, ax.transData),
        )
    ax.axvline(224, color=style.MUTED, lw=0.8, zorder=1)
    ax.text(
        224,
        len(classes) - 0.45,
        "224 px: typical model input",
        fontsize=6.8,
        color=style.INK_2,
        ha="center",
        va="bottom",
    )
    ax.set_xscale("log")
    ax.set_xlim(90, 5200)
    ax.set_xticks(
        [100, 224, 500, 1000, 2000, 4000], ["100", "224", "500", "1,000", "2,000", "4,000"]
    )
    ax.minorticks_off()
    ax.set_ylim(-0.6, len(classes) - 0.1)
    ax.set_yticks(range(len(classes)), [SHORT[c] for c in classes])
    ax.set_xlabel("shorter image side (px, log scale); black bar = middle 50 %, tick = median")
    ax.set_title("Image resolution of the final images, by class")
    _hgrid(ax)
    return _save(fig, out_dir, "image_size_by_class")


def _relpath(images: pd.DataFrame, content_id: str) -> str:
    return images.loc[images["content_id"] == content_id, "content_key"].iloc[0]


def problem_cells(images: pd.DataFrame) -> list[tuple[list[str], str]]:
    """The eight example cells of the problem figure: (files shown, caption). Captions must
    match the files (S4 audit: two cells showed a copy or an 'unsure' pair)."""
    return [
        (
            ["Physical-Damage/Physical (51).jpg"],
            "Exact copy in two classes: Physical (51) = 5 Bird-drop files; droppings, no "
            "damage \u2192 Bird-drop",
        ),
        (
            [_relpath(images, "PH-022"), _relpath(images, "PH-057")],
            "Near-duplicate: the same photo cropped and mirrored \u2192 one file kept, its 10 "
            "copies removed",
        ),
        (
            [_relpath(images, "CL-086"), _relpath(images, "DU-098")],
            "One roof before / after cleaning (Clean, Dusty): both kept, same split group",
        ),
        ([_relpath(images, "DU-033")], "Watermark: kept, tagged for shortcut checks"),
        ([_relpath(images, "EL-055")], "Drawn arrows: kept, tagged as annotation"),
        (
            [_relpath(images, "DU-134")],
            "Relabelled Dusty \u2192 Clean: no dust visible at full resolution",
        ),
        ([_relpath(images, "BD-155")], "Excluded (rule R5): leaves and twigs only, no droppings"),
        (
            [_relpath(images, "CL-181")],
            "Snow in the scene but clean panels: kept as Clean (shortcut risk)",
        ),
    ]


def fig_problem_examples(data: Path, out_dir: Path) -> list[Path]:
    import textwrap

    images = pd.read_csv(data / "images.csv", keep_default_na=False)
    cells = problem_cells(images)
    fig, axes = plt.subplots(
        2, 4, figsize=(style.WIDTH_IN, 4.3), gridspec_kw={"wspace": 0.06, "hspace": 0.62}
    )
    for ax, (rels, caption) in zip(axes.ravel(), cells, strict=True):
        tiles = [_tile(load_rgb(RAW_IMAGES / r), 360 if len(rels) == 1 else 180) for r in rels]
        if len(tiles) == 2:
            tile = Image.new("RGB", (360, 360), (64, 64, 64))
            tile.paste(tiles[0], (0, 90))
            tile.paste(tiles[1], (180, 90))
        else:
            tile = tiles[0]
        ax.imshow(tile)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.text(
            0.0,
            -0.04,
            textwrap.fill(caption, 24),
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=6.0,
            color=style.INK,
            linespacing=1.15,
        )
    return _save(fig, out_dir, "problem_examples")


def fig_shortcuts(data: Path, out_dir: Path) -> list[Path]:
    assoc = pd.read_csv(data / "shortcut_association.csv", keep_default_na=False)
    probe = pd.read_csv(data / "shortcut_probe.csv", keep_default_na=False)
    assoc = assoc[assoc["n_levels"] > 1].sort_values("cramers_v")
    names = ATTRIBUTE_NAMES
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(style.WIDTH_IN, 3.5), gridspec_kw={"width_ratios": [1.6, 1], "wspace": 0.95}
    )
    y = np.arange(len(assoc))
    for yi, (_, r) in zip(y, assoc.iterrows(), strict=True):
        filled = r["kind"] == "metadata"
        ax1.plot(
            [r["v_ci_low"], r["v_ci_high"]],
            [yi, yi],
            color=style.MUTED,
            lw=1.2,
            solid_capstyle="round",
            zorder=2,
        )
        ax1.plot(
            [r["cramers_v"]],
            [yi],
            marker="o",
            ms=5,
            mfc=style.INK if filled else style.SURFACE,
            mec=style.INK,
            mew=1.1,
            zorder=3,
        )
    ax1.set_yticks(y, [names.get(a, a) for a in assoc["attribute"]], fontsize=6.8)
    ax1.set_xlim(-0.03, 1.04)
    ax1.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax1.set_ylim(-0.7, len(assoc) - 0.3)
    ax1.set_xlabel("bias-corrected Cramér's V with class (95 % group-bootstrap CI)")
    ax1.set_title("(a) Association with the class\n(training images only)", fontsize=8.5)
    ax1.plot([], [], "o", mfc=style.INK, mec=style.INK, label="file metadata")
    ax1.plot([], [], "o", mfc=style.SURFACE, mec=style.INK, label="human tag")
    ax1.legend(loc="lower right", fontsize=6.8, handletextpad=0.3)
    _hgrid(ax1)
    rows = [
        ("none", "majority", "majority class"),
        ("metadata", "logreg", "metadata only"),
        ("tags", "logreg", "tags only"),
        ("metadata+tags", "logreg", "metadata + tags"),
    ]
    p = probe.set_index(["features", "model"])
    ax2.set_xlim(0, 1.0)
    ax2.set_ylim(-0.75, len(rows) - 0.4)
    for i, (feat, model, _label) in enumerate(rows[::-1]):
        m, s = p.loc[(feat, model), "mean"], p.loc[(feat, model), "std"]
        _rounded_hbar(ax2, i, 0, m, 0.3, style.INK_2)
        ax2.plot([m - s, m + s], [i, i], color=style.INK, lw=1.0, zorder=4)
        ax2.text(m + s + 0.02, i, f"{m:.2f}", va="center", fontsize=7, color=style.INK_2)
    chance = 1 / len(CLASSES)
    ax2.axvline(chance, color=style.MUTED, lw=0.8)
    ax2.text(chance + 0.015, -0.7, "chance 1/6", fontsize=6.6, color=style.INK_2, va="bottom")
    ax2.set_yticks(range(len(rows)), [r[2] for r in rows[::-1]], fontsize=6.8)
    ax2.set_xlabel(
        "balanced accuracy, 5×5 grouped CV\n(probes on attributes; majority = reference)"
    )
    ax2.set_title("(b) Predicted from\nattributes alone", fontsize=8.5)
    _hgrid(ax2)
    return _save(fig, out_dir, "shortcut_strength")


def fig_changed_images(data: Path, out_dir: Path) -> list[Path]:
    """Every relabelled and every excluded image (contact sheet for the review summary)."""
    import textwrap

    images = pd.read_csv(data / "images.csv", keep_default_na=False)
    kept = images["status"] == "kept"
    moved = images[kept & (images["final_label"] != images["original_label"])]
    excl = images[(images["status"] == "excluded") & (images["relpath"] == images["content_key"])]
    items = [
        (r["relpath"], r["content_id"], f"{r['original_label']} \u2192 {r['final_label']}")
        for _, r in moved.iterrows()
    ]
    items += [
        (r["relpath"], r["content_id"], f"excluded (rule {r['rule']})") for _, r in excl.iterrows()
    ]
    cols = 5
    rows = int(np.ceil(len(items) / cols))
    fig, axes = plt.subplots(
        rows,
        cols,
        figsize=(style.WIDTH_IN, 1.55 * rows + 0.35),
        gridspec_kw={"wspace": 0.06, "hspace": 0.45, "top": 0.93},
    )
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (rel, cid, cap) in zip(axes.ravel(), items, strict=False):
        ax.imshow(_tile(load_rgb(RAW_IMAGES / rel), 300))
        ax.text(
            0.0,
            -0.04,
            cid + "\n" + textwrap.fill(cap, 20),
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=6.0,
            color=style.INK,
            linespacing=1.15,
        )
    n_moved, n_excl = len(moved), len(excl)
    fig.suptitle(
        f"All {n_moved} relabelled and {n_excl} excluded images (unique contents)",
        x=0.125,
        ha="left",
        fontsize=9,
        fontweight="bold",
        y=0.975,
    )
    return _save(fig, out_dir, "relabelled_and_excluded")


def alt_texts(data: Path) -> dict[str, str]:
    """Alt text for every figure, with the numbers read from the result files (for the report)."""
    cs = pd.read_csv(data / "cleaning_summary.csv").set_index("class")
    sp = pd.read_csv(data / "split_summary.csv").set_index("class")
    images = pd.read_csv(data / "images.csv", keep_default_na=False)
    kept = images[images["status"] == "kept"]
    short = np.minimum(kept["width"].astype(int), kept["height"].astype(int))
    med = {c: int(np.median(short[kept["final_label"] == c])) for c in CLASSES}
    assoc = pd.read_csv(data / "shortcut_association.csv").sort_values("cramers_v", ascending=False)
    probe = pd.read_csv(data / "shortcut_probe.csv").set_index(["features", "model"])
    moved = int((kept["final_label"] != kept["original_label"]).sum())
    excl = int(
        ((images["status"] == "excluded") & (images["relpath"] == images["content_key"])).sum()
    )
    per_class = "; ".join(
        f"{c} {int(cs.loc[c, 'raw_files'])} raw to {int(cs.loc[c, 'final_kept'])} kept"
        for c in CLASSES
    )
    split = "; ".join(f"{c} {int(sp.loc[c, 'train'])} + {int(sp.loc[c, 'test'])}" for c in CLASSES)
    top = assoc.head(2)
    low = assoc[assoc["n_levels"] > 1].tail(2)
    p = {
        k: probe.loc[k, "mean"]
        for k in [
            ("none", "majority"),
            ("metadata", "logreg"),
            ("tags", "logreg"),
            ("metadata+tags", "logreg"),
        ]
    }
    smallest, largest = min(med, key=med.get), max(med, key=med.get)

    def nm(attr: str) -> str:
        return ATTRIBUTE_NAMES.get(attr, attr)

    return {
        "cleaning_and_split": (
            "Two horizontal bar charts. (a) For each raw class folder, a stacked bar splits the "
            "raw images into kept images and images removed as exact copies, as near-duplicate "
            f"copies, excluded by rule or moved to another class: {per_class}. (b) The "
            f"{int(sp.loc['all', 'total'])} final images split into "
            f"{int(sp.loc['all', 'train'])} training and {int(sp.loc['all', 'test'])} test "
            f"images, about 20 percent test in every class: {split}."
        ),
        "class_samples": (
            "Grid of 36 photos: six random training images for each of the six classes, shown "
            "whole. Bird-drop shows white splats, Clean shows clear panels, Dusty a grey film, "
            "Electrical-damage close-ups of burnt or discoloured cells, Physical-Damage cracked "
            "glass and Snow-Covered panels under snow."
        ),
        "image_size_by_class": (
            "Strip plot of the shorter image side, on a log scale, for the final images of each "
            "class, with the median and the middle 50 percent marked. "
            f"{smallest} has the smallest images (median {med[smallest]} px) and {largest} the "
            f"largest (median {med[largest]} px); {int((short < 224).sum())} images are smaller "
            "than the 224 px model input."
        ),
        "problem_examples": (
            "Eight example images of data problems: an exact copy filed under two classes, a "
            "cropped and mirrored near-duplicate shown beside the kept file, a before and after "
            "pair of one roof kept in one split group, a watermark, drawn arrows, an image "
            "relabelled from Dusty to Clean, an image excluded because it shows only leaves, and "
            "clean panels in a snowy scene."
        ),
        "shortcut_strength": (
            "(a) Dot plot of the bias-corrected Cramer's V between "
            f"{int((assoc['n_levels'] > 1).sum())} image attributes and the class on the "
            "training images, with 95 percent bootstrap intervals. The strongest are "
            f"{nm(top.iloc[0]['attribute'])} (V = {top.iloc[0]['cramers_v']:.2f}) and "
            f"{nm(top.iloc[1]['attribute'])} ({top.iloc[1]['cramers_v']:.2f}); the weakest are "
            f"{nm(low.iloc[0]['attribute'])} and {nm(low.iloc[1]['attribute'])} "
            f"({low.iloc[1]['cramers_v']:.2f}). (b) Balanced accuracy when the class is predicted "
            f"from attributes alone: majority class {p[('none', 'majority')]:.2f}, metadata only "
            f"{p[('metadata', 'logreg')]:.2f}, human tags only {p[('tags', 'logreg')]:.2f}, "
            f"metadata and tags {p[('metadata+tags', 'logreg')]:.2f}; chance is 0.17."
        ),
        "relabelled_and_excluded": (
            f"Contact sheet of all {moved} relabelled and {excl} excluded images, each with its "
            "ID, its old and new class or the cleaning rule that excluded it."
        ),
    }


def make_all(out: Path) -> list[Path]:
    style.apply()
    data = out / "data"
    out_dir = out / "figures" / "data"
    paths: list[Path] = []
    for f in (
        fig_cleaning_and_split,
        fig_samples,
        fig_image_size,
        fig_problem_examples,
        fig_shortcuts,
        fig_changed_images,
    ):
        paths += f(data, out_dir)
    alt = data / "figure_alt_text.json"
    alt.write_text(json.dumps(alt_texts(data), indent=2, ensure_ascii=False) + "\n", "utf-8")
    return paths + [alt]
