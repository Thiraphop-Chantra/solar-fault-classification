"""Integrity of the cleaned data and the split, checked on the real files (skipped without them).

These are S1's "done when" checks: no duplicate or near-duplicate across train/test or across CV
folds, no image in two classes, every listed image loads, every candidate pair that had to be
reviewed has a verdict, and `prepare-data` reproduces the committed files byte for byte.
"""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from PIL import Image

from solar_fault_classification.data.audit import working_copy
from solar_fault_classification.data.duplicates import UnionFind, image_hashes, phash_distance
from solar_fault_classification.data.image_io import load_rgb
from solar_fault_classification.data.review import FLAGS, FRAMINGS, RULES_FOR, VIEWS
from solar_fault_classification.paths import CLASSES, CONFIGS, INTERIM, PROJECT_ROOT, RAW_IMAGES

DATA = PROJECT_ROOT / "results" / "data"
pytestmark = pytest.mark.skipif(
    not RAW_IMAGES.is_dir() or not (DATA / "split.csv").exists(),
    reason="needs data/raw and results/data/split.csv",
)
KNOWN_CROSS_CLASS = {"Physical-Damage/Physical (51).jpg", "Dusty/Dust (187).jpg"}


def _csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False)


@pytest.fixture(scope="module")
def images():
    return _csv(DATA / "images.csv")


@pytest.fixture(scope="module")
def split():
    return _csv(DATA / "split.csv")


@pytest.fixture(scope="module")
def review():
    return _csv(CONFIGS / "data" / "image_review.csv")


@pytest.fixture(scope="module")
def pairs():
    return _csv(CONFIGS / "data" / "pair_review.csv")


def test_every_raw_file_is_listed_once_with_its_original_label(images):
    from solar_fault_classification.data.raw import list_images

    files = [p.relative_to(RAW_IMAGES).as_posix() for p in list_images(RAW_IMAGES)]
    assert sorted(images["relpath"]) == sorted(files) and images["relpath"].is_unique
    assert (images["original_label"] == images["relpath"].str.split("/").str[0]).all()
    assert set(images["status"]) <= {"kept", "copy", "excluded"}


def test_kept_images_have_one_valid_label_and_copies_point_to_kept_images(images):
    kept = images[images["status"] == "kept"]
    assert set(kept["final_label"]) <= set(CLASSES)
    copies = images[images["status"] == "copy"]
    assert set(copies["copy_of"]) <= set(kept["relpath"])
    assert (images.loc[images["status"] == "excluded", "final_label"] == "").all()


def test_no_byte_or_pixel_duplicate_is_kept_twice(images):
    kept = images[images["status"] == "kept"]
    assert kept["sha256"].is_unique
    inv = _csv(DATA / "inventory.csv").set_index("relpath")
    assert inv.loc[kept["relpath"], "pixel_sha256"].is_unique


def test_split_covers_exactly_the_kept_images(images, split):
    kept = images[images["status"] == "kept"]
    assert sorted(split["relpath"]) == sorted(kept["relpath"])
    labels = kept.set_index("relpath")["final_label"]
    assert (split.set_index("relpath")["label"] == labels.loc[split["relpath"]]).all()
    assert set(split["split"]) == {"train", "test"}


def test_no_split_group_crosses_train_and_test_or_cv_folds(split):
    per_group = split.groupby("group_id")["split"].nunique()
    assert (per_group == 1).all()
    dev = split[split["split"] == "train"]
    for col in [c for c in split.columns if c.startswith("fold_")]:
        assert (dev.groupby("group_id")[col].nunique() == 1).all()
        assert (split.loc[split["split"] == "test", col] == "-1").all()


def test_every_reviewed_duplicate_pair_stays_together(images, split, pairs):
    kept = images[images["status"] == "kept"]
    # content key -> kept file representing it (directly or through a same-photo copy)
    rep = {}
    for _, r in images.iterrows():
        if r["status"] == "kept":
            rep[r["content_key"]] = r["relpath"]
        elif r["status"] == "copy" and r["relpath"] == r["content_key"]:
            rep[r["content_key"]] = r["copy_of"]
    where = split.set_index("relpath")
    fold_cols = [c for c in split.columns if c.startswith("fold_")]
    linked = pairs[pairs["verdict"] != "different"]
    checked = 0
    for a, b in zip(linked["a"], linked["b"], strict=True):
        if a in rep and b in rep and rep[a] in where.index and rep[b] in where.index:
            ra, rb = where.loc[rep[a]], where.loc[rep[b]]
            assert ra["split"] == rb["split"], (a, b)
            assert all(ra[c] == rb[c] for c in fold_cols), (a, b)
            checked += 1
    assert checked > 100 and len(kept) > 600


def test_review_files_use_only_known_words(review, pairs):
    assert review["id"].is_unique and review["relpath"].is_unique
    assert set(review["framing"]) <= set(FRAMINGS)
    assert set(review["view"]) <= set(VIEWS)
    used = {f for fs in review["flags"] for f in fs.split(";") if f}
    assert used <= set(FLAGS)
    for d, rule, label in zip(
        review["decision"], review["rule"], review["final_label"], strict=True
    ):
        assert rule in RULES_FOR[d]
        assert (label in CLASSES) if d == "relabel" else label == ""
    assert set(review["pass"]) <= {"1", "2"}
    assert set(pairs["verdict"]) <= {"same_photo", "same_scene", "unsure", "different"}


def test_relabels_beyond_the_known_cross_class_groups_stay_under_the_stop_rule(images):
    kept = images[images["status"] == "kept"]
    moved = kept[
        (kept["final_label"] != kept["original_label"]) & ~kept["relpath"].isin(KNOWN_CROSS_CLASS)
    ]
    assert len(moved) <= 10


def test_every_candidate_pair_that_had_to_be_reviewed_has_a_verdict(pairs):
    cfg = yaml.safe_load((CONFIGS / "data" / "dedup.yaml").read_text(encoding="utf-8"))
    cand = pd.read_csv(DATA / "near_duplicate_candidates.csv")
    must = cand.query(cfg["review_all"])
    have = set(zip(pairs["a"], pairs["b"], strict=True))
    missing = [(a, b) for a, b in zip(must["a"], must["b"], strict=True) if (a, b) not in have]
    assert not missing, missing[:5]


def test_no_unreviewed_near_duplicate_crosses_the_split(split, images, pairs):
    """Independent re-detection on the kept images: pHash (mirror-aware) <= 6, or DINOv2
    cosine >= 0.97 when the audit cache exists, across train/test or across folds of a repeat
    must carry the human verdict 'different'."""
    cfg = yaml.safe_load((CONFIGS / "data" / "dedup.yaml").read_text(encoding="utf-8"))
    kept = split["relpath"].tolist()
    key_of = images.set_index("relpath")["content_key"]
    verdict = {
        frozenset(p): v
        for p, v in zip(zip(pairs["a"], pairs["b"], strict=True), pairs["verdict"], strict=True)
    }
    hashes = [image_hashes(working_copy(load_rgb(RAW_IMAGES / r))) for r in kept]
    close = set()
    for i in range(len(kept)):
        for j in range(i + 1, len(kept)):
            if phash_distance(hashes[i], hashes[j]) <= cfg["recheck"]["phash_max"]:
                close.add((i, j))
    sig_path = INTERIM / "s1" / "signals.npz"
    if sig_path.exists():
        sig = np.load(sig_path)
        pos = {r: k for k, r in enumerate(sig["reps"].tolist())}
        g = sig["g"]
        for i in range(len(kept)):
            for j in range(i + 1, len(kept)):
                pi, pj = pos.get(key_of[kept[i]]), pos.get(key_of[kept[j]])
                if pi is not None and pj is not None and g[pi, pj] >= cfg["recheck"]["cos_min"]:
                    close.add((i, j))
    fold_cols = [c for c in split.columns if c.startswith("fold_")]
    rows = split.set_index("relpath")
    bad = []
    for i, j in sorted(close):
        a, b = rows.loc[kept[i]], rows.loc[kept[j]]
        apart = a["split"] != b["split"] or any(a[c] != b[c] for c in fold_cols)
        if apart and verdict.get(frozenset((key_of[kept[i]], key_of[kept[j]]))) != "different":
            bad.append((kept[i], kept[j]))
    assert not bad, bad[:5]


def test_every_kept_image_loads_as_8_bit_rgb(split):
    for r in split["relpath"]:
        img = load_rgb(RAW_IMAGES / r)
        assert img.mode == "RGB" and isinstance(img, Image.Image)
        assert np.asarray(img).dtype == np.uint8


def test_split_groups_join_only_reviewed_links(images, pairs):
    kept = images[images["status"] == "kept"]
    uf = UnionFind(images["content_key"].unique().tolist())
    for a, b, v in zip(pairs["a"], pairs["b"], pairs["verdict"], strict=True):
        if v != "different":
            uf.union(a, b)
    roots = kept["content_key"].map(uf.find)
    # same group id <=> same component of reviewed links
    assert (kept.groupby("group_id").apply(lambda g: roots.loc[g.index].nunique()) == 1).all()
    assert (kept.groupby(roots)["group_id"].nunique() == 1).all()


def test_frozen_split_fingerprint_matches():
    import json

    cfg = yaml.safe_load((CONFIGS / "data" / "split.yaml").read_text(encoding="utf-8"))
    info = json.loads((DATA / "split_info.json").read_text(encoding="utf-8"))
    assert cfg["frozen_fingerprint"], "freeze the split fingerprint in configs/data/split.yaml"
    assert info["fingerprint"] == cfg["frozen_fingerprint"]


@pytest.mark.slow
def test_prepare_data_reproduces_the_committed_files(tmp_path):
    out = tmp_path / "rebuild"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "solar_fault_classification.cli",
            "prepare-data",
            "--out",
            str(out),
            "--no-figures",
            "--no-shortcuts",
        ],
        check=True,
        cwd=PROJECT_ROOT,
        capture_output=True,
        timeout=900,
    )
    for name in (
        "images.csv",
        "split.csv",
        "inventory.csv",
        "class_stats.csv",
        "cleaning_summary.csv",
        "duplicate_groups.csv",
        "split_summary.csv",
    ):
        assert (out / "data" / name).read_bytes() == (DATA / name).read_bytes(), name
