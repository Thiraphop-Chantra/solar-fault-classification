"""Duplicate detection core: grouping, exact copies, perceptual hashes, geometric verification."""

import io

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageOps

from solar_fault_classification.data.duplicates import (
    UnionFind,
    exact_groups,
    image_hashes,
    phash_distance,
    sift_features,
    sift_match,
    synthetic_edits,
)


def _shapes(seed: int, size=(640, 420)) -> Image.Image:
    """A textured test picture: random filled shapes and lines (distinct per seed)."""
    rng = np.random.default_rng(seed)
    img = Image.new("RGB", size, tuple(int(v) for v in rng.integers(0, 255, 3)))
    d = ImageDraw.Draw(img)
    w, h = size
    for _ in range(120):
        x0, y0 = int(rng.integers(0, w)), int(rng.integers(0, h))
        x1, y1 = x0 + int(rng.integers(8, 90)), y0 + int(rng.integers(8, 90))
        colour = tuple(int(v) for v in rng.integers(0, 255, 3))
        kind = rng.integers(0, 3)
        if kind == 0:
            d.rectangle((x0, y0, x1, y1), fill=colour)
        elif kind == 1:
            d.ellipse((x0, y0, x1, y1), fill=colour)
        else:
            d.line((x0, y0, x1, y1), fill=colour, width=int(rng.integers(1, 6)))
    return img


def _jpeg(img: Image.Image, q: int) -> Image.Image:
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=q)
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


def test_union_find_joins_transitively_with_smallest_member_as_root():
    uf = UnionFind(["e", "a", "c", "b", "d", "f"])
    uf.union("b", "c")
    uf.union("c", "a")
    uf.union("e", "d")
    assert uf.groups() == [["a", "b", "c"], ["d", "e"], ["f"]]
    assert uf.find("c") == "a" and uf.find("e") == "d"


def test_exact_groups_join_byte_and_pixel_identical_files():
    inv = pd.DataFrame(
        {
            "relpath": ["X/a.jpg", "X/b.jpg", "Y/c.png", "Y/d.jpg"],
            "sha256": ["s1", "s1", "s2", "s3"],
            "pixel_sha256": ["p1", "p1", "p1", "p4"],
        }
    )
    groups = exact_groups(inv)
    assert groups == [["X/a.jpg", "X/b.jpg", "Y/c.png"], ["Y/d.jpg"]]


def test_phash_tolerates_resize_and_recompression_but_not_other_pictures():
    a = _shapes(1)
    ha = image_hashes(a)
    resized = a.resize((320, 210), Image.Resampling.LANCZOS)
    assert phash_distance(ha, image_hashes(resized)) <= 4
    assert phash_distance(ha, image_hashes(_jpeg(a, 40))) <= 4
    assert phash_distance(ha, image_hashes(_shapes(2))) >= 16


def test_phash_distance_also_matches_a_mirrored_copy():
    a = _shapes(3)
    assert phash_distance(image_hashes(a), image_hashes(ImageOps.mirror(a))) <= 2


def test_sift_verifies_an_off_centre_crop_and_rejects_another_picture():
    a = _shapes(4)
    crop = a.crop((90, 40, 90 + 448, 40 + 294)).resize((400, 262), Image.Resampling.BILINEAR)
    fa = sift_features(a)
    same = sift_match(fa, sift_features(crop))
    other = sift_match(fa, sift_features(_shapes(5)))
    assert same["inliers"] >= 60 and same["coverage"] >= 0.3
    assert other["inliers"] < 15


def test_synthetic_edits_cover_the_planned_transformations():
    a = _shapes(6)
    edits = synthetic_edits(a, np.random.default_rng(0))
    assert set(edits) == {
        "resize50",
        "jpeg_q40",
        "crop85_offcentre",
        "crop70_offcentre",
        "crop60_centre",
        "hflip",
        "rot5",
        "bright130",
        "text_overlay",
        "letterbox",
    }
    w, h = a.size
    cw, ch = edits["crop70_offcentre"].size
    assert abs(cw * ch / (w * h) - 0.49) < 0.02
    assert edits["resize50"].size == (w // 2, h // 2)
    lw, lh = edits["letterbox"].size
    assert abs(lw / lh - 16 / 9) < 0.01 and lw >= w and lh >= h
