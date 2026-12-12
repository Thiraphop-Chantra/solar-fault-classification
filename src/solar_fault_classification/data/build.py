"""`solar-fault prepare-data`: rebuild the cleaned image list, the split and the S1 tables.

Inputs: the raw images, ``results/data/raw_manifest.csv`` and the committed files in
``configs/data/`` (image_review.csv, pair_review.csv, split.yaml). Nothing is learned from
pixels here except the deterministic inventory, so the outputs reproduce exactly.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from ..paths import CLASSES, CONFIGS, RAW_IMAGES, RESULTS
from ..runtime import MAIN_SEED
from .cleaning import resolve
from .inventory import build_inventory
from .raw import sha256_file
from .shortcuts import (
    FLAGS,
    METADATA_ATTRIBUTES,
    TAG_ATTRIBUTES,
    association,
    attribute_table,
    level_lift,
    probe,
)
from .split import choose_test_split, cv_folds, split_fingerprint

REVIEW = CONFIGS / "data" / "image_review.csv"
PAIRS = CONFIGS / "data" / "pair_review.csv"
SPLIT_YAML = CONFIGS / "data" / "split.yaml"
MANIFEST = RESULTS / "data" / "raw_manifest.csv"
INVENTORY_COLUMNS = [
    "width",
    "height",
    "bytes",
    "ext",
    "real_format",
    "ext_matches_content",
    "mode",
    "has_alpha",
    "alpha_used",
    "exif_orientation",
    "icc_description",
    "jpeg_quality",
    "qtable_sig",
    "exif_camera",
    "bytes_per_pixel",
    "border_fraction",
    "sha256",
]


def _read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def _write(df: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, lineterminator="\n")
    return path


def verify_raw(root: Path = RAW_IMAGES, manifest: Path = MANIFEST) -> int:
    rows = _read(manifest)
    bad = [
        r
        for r, s in zip(rows["relpath"], rows["sha256"], strict=True)
        if not (root / r).is_file() or sha256_file(root / r) != s
    ]
    if bad:
        raise RuntimeError(f"raw images differ from {manifest.name}: {bad[:5]}")
    return len(rows)


def flag_columns(flags: pd.Series) -> pd.DataFrame:
    split = flags.fillna("").astype(str).str.split(";")
    return pd.DataFrame(
        {f"flag_{f}": split.map(lambda fs, f=f: f in fs) for f in FLAGS}, index=flags.index
    )


def images_table(inv: pd.DataFrame, review: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    res = resolve(inv, review, pairs)
    tags = review.set_index("id")[["framing", "view", "flags", "note"]]
    out = res.join(tags, on="content_id")
    return out.join(inv.set_index("relpath")[INVENTORY_COLUMNS], on="relpath")


def make_split(images: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, dict]:
    kept = images[images["status"] == "kept"].copy().reset_index(drop=True)
    kept["label"] = kept["final_label"]
    kept["group"] = kept["group_id"]
    kept["short_side"] = np.minimum(kept["width"].astype(int), kept["height"].astype(int))
    kept = pd.concat([kept, flag_columns(kept["flags"])], axis=1)
    test, info = choose_test_split(
        kept,
        test_fraction=float(cfg["test_fraction"]),
        n_seeds=int(cfg["n_seeds"]),
        base_seed=int(cfg["base_seed"]),
        tag_cols=list(cfg["balance_tags"]),
        size_col=str(cfg["balance_size"]),
    )
    kept["split"] = np.where(test, "test", "train")
    dev = kept[kept["split"] == "train"]
    folds = cv_folds(dev, int(cfg["cv_folds"]), int(cfg["cv_repeats"]), int(cfg["cv_base_seed"]))
    for col in folds.columns:
        kept[col] = -1
        kept.loc[folds.index, col] = folds[col]
    cols = ["relpath", "label", "group_id", "split"] + list(folds.columns)
    split = kept[cols].sort_values("relpath").reset_index(drop=True)
    info["fingerprint"] = split_fingerprint(split)
    info["n_train"] = int((split["split"] == "train").sum())
    info["n_test"] = int((split["split"] == "test").sum())
    return split, info


def _stats_block(df: pd.DataFrame, label_col: str, stage: str) -> list[dict]:
    rows = []
    short = np.minimum(df["width"].astype(int), df["height"].astype(int))
    mp = df["width"].astype(int) * df["height"].astype(int) / 1e6
    flags = flag_columns(df["flags"])
    for cls in [*CLASSES, "all"]:
        m = (df[label_col] == cls) if cls != "all" else pd.Series(True, index=df.index)
        n = int(m.sum())
        if n == 0:
            continue
        rows.append(
            {
                "stage": stage,
                "class": cls,
                "n": n,
                "short_side_median": float(np.median(short[m])),
                "short_side_min": int(short[m].min()),
                "short_side_max": int(short[m].max()),
                "megapixels_median": round(float(np.median(mp[m])), 3),
                "kb_median": round(float(np.median(df.loc[m, "bytes"].astype(int))) / 1000, 1),
                "pct_png": round(100 * (df.loc[m, "real_format"] == "PNG").mean(), 1),
                "pct_alpha_used": round(100 * (df.loc[m, "alpha_used"] == "True").mean(), 1),
                "pct_exif_rotated": round(100 * (df.loc[m, "exif_orientation"] != "1").mean(), 1),
                "pct_icc": round(100 * (df.loc[m, "icc_description"] != "").mean(), 1),
                "pct_ext_mismatch": round(
                    100 * (df.loc[m, "ext_matches_content"] == "False").mean(), 1
                ),
                "pct_watermark": round(100 * flags.loc[m, "flag_watermark"].mean(), 1),
                "pct_text": round(100 * flags.loc[m, "flag_text"].mean(), 1),
            }
        )
    return rows


def class_stats(images: pd.DataFrame) -> pd.DataFrame:
    keys = images[images["relpath"] == images["content_key"]]
    photo = images[images["relpath"] == images["photo_rep"]]
    kept = images[images["status"] == "kept"]
    return pd.DataFrame(
        _stats_block(images, "original_label", "1_raw_files")
        + _stats_block(keys, "original_label", "2_without_exact_copies")
        + _stats_block(photo, "original_label", "3_without_near_duplicates")
        + _stats_block(kept, "final_label", "4_final")
    )


def cleaning_summary(images: pd.DataFrame) -> pd.DataFrame:
    rows = []
    kept = images[images["status"] == "kept"]
    for cls in [*CLASSES, "all"]:
        m = (
            (images["original_label"] == cls)
            if cls != "all"
            else pd.Series(True, index=images.index)
        )
        sub = images[m]
        k_in = kept["final_label"] == cls if cls != "all" else pd.Series(True, index=kept.index)
        k_orig = (
            kept["original_label"] == cls if cls != "all" else pd.Series(True, index=kept.index)
        )
        row = {
            "class": cls,
            "raw_files": len(sub),
            "exact_copies_removed": int(
                ((sub["status"] == "copy") & (sub["dup_type"] == "exact")).sum()
            ),
            "near_copies_removed": int(
                ((sub["status"] == "copy") & (sub["dup_type"] == "near")).sum()
            ),
        }
        for rule in ("R1", "R2", "R3", "R5", "R6"):
            row[f"excluded_{rule}"] = int(
                ((sub["status"] == "excluded") & (sub["rule"] == rule)).sum()
            )
        moved = kept[k_orig & (kept["final_label"] != kept["original_label"])]
        came = kept[k_in & (kept["final_label"] != kept["original_label"])]
        row["relabelled_out"] = (
            len(moved)
            if cls != "all"
            else int((kept["final_label"] != kept["original_label"]).sum())
        )
        row["relabelled_in"] = len(came) if cls != "all" else row["relabelled_out"]
        row["final_kept"] = int(k_in.sum())
        rows.append(row)
    return pd.DataFrame(rows)


def relabel_matrix(images: pd.DataFrame) -> pd.DataFrame:
    kept = images[images["status"] == "kept"]
    m = pd.crosstab(kept["original_label"], kept["final_label"]).reindex(
        index=list(CLASSES), columns=list(CLASSES), fill_value=0
    )
    m.index.name = "original_label"
    return m.reset_index()


def duplicate_groups(images: pd.DataFrame) -> pd.DataFrame:
    rows = []

    def add(kind: str, members: pd.DataFrame, key: str) -> None:
        labels = sorted(set(members["original_label"]))
        rows.append(
            {
                "type": kind,
                "group": key,
                "size": len(members),
                "members": ";".join(members["relpath"]),
                "original_labels": ";".join(labels),
                "cross_class": len(labels) > 1,
                "outcome": ";".join(
                    sorted(set(members["status"].where(members["status"] != "copy", "copy")))
                ),
            }
        )

    for key, g in images.groupby("content_key"):
        if len(g) > 1:
            add("exact", g, str(key))
    for key, g in images.groupby("photo_rep"):
        if g["content_key"].nunique() > 1:
            add("same_photo", g, str(key))
    kept = images[images["status"] == "kept"]
    for key, g in kept.groupby("group_id"):
        if len(g) > 1:
            add("split_group", g, str(key))
    return pd.DataFrame(rows)


def pair_review_summary(pairs: pd.DataFrame) -> pd.DataFrame:
    """Human pair verdicts by the review list they came from (the prefix of `evidence`)."""

    def source(ev: str) -> str:
        head = ev.split("#")[0].split(" ")[0]
        if head.startswith(("fullres/", "components/")):
            return "second look (full resolution / group sheets)"
        names = {
            "A": "A: every pair matching review_all",
            "B1_cos": "B1: by global cosine",
            "B2_crop": "B2: by crop score",
            "B3_sift": "B3: by SIFT inliers",
            "B4_nn": "B4: nearest neighbours",
        }
        return names.get(head, head)

    df = pairs.assign(source=pairs["evidence"].map(source))
    table = pd.crosstab(df["source"], df["verdict"]).reindex(
        columns=["same_photo", "same_scene", "unsure", "different"], fill_value=0
    )
    table["total"] = table.sum(axis=1)
    table.loc["all"] = table.sum()
    return table.reset_index()


def split_summary(split: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for cls in [*CLASSES, "all"]:
        m = (split["label"] == cls) if cls != "all" else pd.Series(True, index=split.index)
        n_tr = int((m & (split["split"] == "train")).sum())
        n_te = int((m & (split["split"] == "test")).sum())
        rows.append(
            {
                "class": cls,
                "train": n_tr,
                "test": n_te,
                "total": n_tr + n_te,
                "test_share": round(n_te / max(1, n_tr + n_te), 4),
            }
        )
    dev = split[split["split"] == "train"]
    fold_rows = []
    for rep in [c for c in split.columns if c.startswith("fold_")]:
        n_folds = dev[rep].nunique()
        for f in sorted(dev[rep].unique()):
            val = dev[dev[rep] == f]
            for cls in CLASSES:
                n_cls = int((dev["label"] == cls).sum())
                n_val = int((val["label"] == cls).sum())
                fold_rows.append(
                    {
                        "repeat": rep,
                        "fold": int(f),
                        "class": cls,
                        "n_val": n_val,
                        "n_train": n_cls - n_val,
                        "deviation": round(n_val - n_cls / n_folds, 2),
                    }
                )
    return pd.DataFrame(rows), pd.DataFrame(fold_rows)


def shortcut_tables(images: pd.DataFrame, split: pd.DataFrame, data_dir: Path) -> dict:
    kept = images[images["status"] == "kept"].set_index("relpath")
    dev_split = split[split["split"] == "train"].set_index("relpath")
    dev = kept.loc[dev_split.index]
    bpp = dev["bytes_per_pixel"].astype(float)
    edges = [0.0, *np.quantile(bpp, [0.25, 0.5, 0.75]).round(4).tolist(), np.inf]
    top_q = dev["qtable_sig"][dev["qtable_sig"] != ""].value_counts().head(8).index.tolist()
    attrs_all = attribute_table(kept.reset_index(), edges, top_q)
    attrs_all.index = kept.index
    _write(
        pd.concat([attrs_all, kept[["final_label"]]], axis=1).reset_index(),
        data_dir / "image_attributes.csv",
    )
    attrs = attrs_all.loc[dev_split.index]
    df = attrs.assign(label=dev_split["label"], group=dev_split["group_id"])
    names = METADATA_ATTRIBUTES + TAG_ATTRIBUTES
    assoc = association(df, names, n_boot=1000, n_perm=1000, seed=MAIN_SEED)
    assoc.insert(
        1, "kind", ["metadata" if a in METADATA_ATTRIBUTES else "tag" for a in assoc["attribute"]]
    )
    _write(assoc, data_dir / "shortcut_association.csv")
    lift = pd.concat([level_lift(df, a) for a in names], ignore_index=True)
    lift["lift"] = lift["lift"].round(3)
    _write(lift, data_dir / "shortcut_by_class.csv")
    folds = dev_split[[c for c in dev_split.columns if c.startswith("fold_")]]
    sets = {
        "metadata": METADATA_ATTRIBUTES,
        "tags": TAG_ATTRIBUTES,
        "metadata+tags": METADATA_ATTRIBUTES + TAG_ATTRIBUTES,
    }
    sets |= {f"single:{a}": [a] for a in names}
    per_fold = probe(attrs, dev_split["label"], folds, sets, seed=MAIN_SEED)
    _write(per_fold.round(4), data_dir / "shortcut_probe_folds.csv")
    summary = (
        per_fold.groupby(["features", "model"])["balanced_accuracy"]
        .agg(["mean", "std", "min", "max", "count"])
        .round(4)
        .reset_index()
        .sort_values("mean", ascending=False)
    )
    summary.insert(2, "chance", round(1 / len(CLASSES), 4))
    _write(summary, data_dir / "shortcut_probe.csv")
    best = summary[summary["features"].isin(["metadata", "tags", "metadata+tags"])]
    return {r["features"] + "/" + r["model"]: r["mean"] for _, r in best.iterrows()}


def run_build(
    out: Path = RESULTS, figures: bool = True, shortcuts: bool = True, refreeze: bool = False
) -> dict:
    data_dir = out / "data"
    n_raw = verify_raw()
    inv = build_inventory(RAW_IMAGES)
    _write(inv, data_dir / "inventory.csv")
    review, pairs = _read(REVIEW), _read(PAIRS)
    images = images_table(inv.astype(str).replace("nan", ""), review, pairs)
    cfg = yaml.safe_load(SPLIT_YAML.read_text(encoding="utf-8"))
    split, info = make_split(images, cfg)
    frozen = str(cfg.get("frozen_fingerprint") or "")
    if frozen and frozen != info["fingerprint"] and not refreeze:
        raise RuntimeError(
            f"split fingerprint {info['fingerprint']} differs from the frozen {frozen} in "
            f"{SPLIT_YAML.name}; rerun with --refreeze only if the change is intended"
        )
    images = images.merge(split[["relpath", "split"]], on="relpath", how="left")
    images["split"] = images["split"].fillna("")
    _write(images, data_dir / "images.csv")
    _write(split, data_dir / "split.csv")
    info["frozen_fingerprint"] = frozen
    (data_dir / "split_info.json").write_text(json.dumps(info, indent=2) + "\n", "utf-8")
    _write(class_stats(images), data_dir / "class_stats.csv")
    _write(cleaning_summary(images), data_dir / "cleaning_summary.csv")
    _write(relabel_matrix(images), data_dir / "relabel_matrix.csv")
    _write(duplicate_groups(images), data_dir / "duplicate_groups.csv")
    _write(pair_review_summary(pairs), data_dir / "pair_review_summary.csv")
    by_class, by_fold = split_summary(split)
    _write(by_class, data_dir / "split_summary.csv")
    _write(by_fold, data_dir / "cv_fold_summary.csv")
    result = {
        "raw_files": n_raw,
        "kept": int((images["status"] == "kept").sum()),
        "copies": int((images["status"] == "copy").sum()),
        "excluded": int((images["status"] == "excluded").sum()),
        **info,
    }
    if shortcuts:
        result["shortcut_probe"] = shortcut_tables(images, split, data_dir)
    if figures:
        from ..viz.data_figures import make_all

        result["figures"] = [str(p) for p in make_all(out)]
    return result
