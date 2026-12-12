"""Exact and near-duplicate detection.

Only byte-identical copies (SHA-256) and committed human verdicts feed the build. Everything
else here produces *candidates* for a person to review: perceptual hashes (pHash, dHash, with a
mirrored variant), embedding similarity (computed elsewhere) and SIFT geometric verification.
SIFT alone is not proof: repeated solar-cell grids give spurious matches, so a match also
reports how much of the image its inliers cover.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageEnhance, ImageFont, ImageOps
from scipy.fft import dct


class UnionFind:
    """Disjoint sets over hashable, orderable items; each set's root is its smallest member."""

    def __init__(self, items: Iterable) -> None:
        self.parent = {x: x for x in items}

    def find(self, x):
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a, b) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if rb < ra:
            ra, rb = rb, ra
        self.parent[rb] = ra

    def groups(self) -> list[list]:
        out: dict = {}
        for x in self.parent:
            out.setdefault(self.find(x), []).append(x)
        return sorted(sorted(g) for g in out.values())


def exact_groups(inv: pd.DataFrame) -> list[list[str]]:
    """Groups of files with identical bytes or identical decoded pixels (singletons included)."""
    uf = UnionFind(inv["relpath"])
    for key in ("sha256", "pixel_sha256"):
        if key not in inv:
            continue
        for _, members in inv[inv[key].astype(str).str.len() > 0].groupby(key)["relpath"]:
            first, *rest = list(members)
            for other in rest:
                uf.union(first, other)
    return uf.groups()


# ---- perceptual hashes -------------------------------------------------------------------------


def _bits_to_int(bits: np.ndarray) -> int:
    return int(np.packbits(bits.astype(np.uint8)).view(">u8")[0])


def _phash(img: Image.Image) -> int:
    grey = np.asarray(img.convert("L").resize((32, 32), Image.Resampling.LANCZOS), np.float64)
    low = np.asarray(dct(dct(grey, axis=0), axis=1))[:8, :8]
    return _bits_to_int(low > np.median(low))


def _dhash(img: Image.Image) -> int:
    grey = np.asarray(img.convert("L").resize((9, 8), Image.Resampling.LANCZOS), np.int16)
    return _bits_to_int(grey[:, 1:] > grey[:, :-1])


def image_hashes(img: Image.Image) -> dict[str, int]:
    """64-bit pHash of the image and of its mirror image, and a 64-bit dHash."""
    return {
        "phash": _phash(img),
        "phash_mirror": _phash(ImageOps.mirror(img)),
        "dhash": _dhash(img),
    }


def hamming(a: int, b: int) -> int:
    return int((a ^ b).bit_count())


def phash_distance(ha: dict[str, int], hb: dict[str, int]) -> int:
    """pHash bits that differ, allowing either picture to be mirrored."""
    return min(hamming(ha["phash"], hb["phash"]), hamming(ha["phash_mirror"], hb["phash"]))


def hamming_matrix(values: np.ndarray) -> np.ndarray:
    """All-pairs Hamming distances of 64-bit hashes (uint64 array) as a uint8 matrix."""
    v = values.astype(np.uint64)
    return np.bitwise_count(v[:, None] ^ v[None, :]).astype(np.uint8)


# ---- SIFT geometric verification ---------------------------------------------------------------


def sift_features(img: Image.Image, max_side: int = 1024, nfeatures: int = 2000) -> dict:
    """RootSIFT keypoints of a copy at most ``max_side`` px (descriptors stored as uint8)."""
    import cv2

    im = img.convert("RGB")
    if max(im.size) > max_side:
        im = im.copy()
        im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    grey = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2GRAY)
    sift = cv2.SIFT_create(nfeatures=nfeatures)  # pyright: ignore[reportAttributeAccessIssue]
    kps, desc = sift.detectAndCompute(grey, None)
    if desc is None or len(kps) == 0:
        return {
            "pts": np.zeros((0, 2), np.float32),
            "desc": np.zeros((0, 128), np.uint8),
            "size": im.size,
        }
    desc = np.sqrt(desc / (desc.sum(axis=1, keepdims=True) + 1e-7))  # RootSIFT, values 0..1
    return {
        "pts": np.array([k.pt for k in kps], dtype=np.float32),
        "desc": np.clip(desc * 255.0 + 0.5, 0, 255).astype(np.uint8),
        "size": im.size,
    }


def _hull_fraction(pts: np.ndarray, size: tuple[int, int]) -> float:
    import cv2

    if len(pts) < 3:
        return 0.0
    area = cv2.contourArea(cv2.convexHull(pts.reshape(-1, 1, 2)))
    return float(area / (size[0] * size[1]))


def sift_match(fa: dict, fb: dict, ratio: float = 0.75) -> dict:
    """Lowe ratio test + MAGSAC homography. Returns good matches, inliers, inlier ratio and the
    larger of the two images' inlier convex-hull area fractions (``coverage``)."""
    import cv2

    empty = {"good": 0, "inliers": 0, "ratio": 0.0, "coverage": 0.0}
    if len(fa["desc"]) < 8 or len(fb["desc"]) < 8:
        return empty
    da = fa["desc"].astype(np.float32) / 255.0
    db = fb["desc"].astype(np.float32) / 255.0
    knn = cv2.BFMatcher(cv2.NORM_L2).knnMatch(da, db, k=2)
    good = [p[0] for p in knn if len(p) == 2 and p[0].distance < ratio * p[1].distance]
    if len(good) < 8:
        return {**empty, "good": len(good)}
    pa = fa["pts"][[m.queryIdx for m in good]]
    pb = fb["pts"][[m.trainIdx for m in good]]
    _, mask = cv2.findHomography(pa, pb, cv2.USAC_MAGSAC, 5.0)
    if mask is None:
        return {**empty, "good": len(good)}
    inl = mask.ravel().astype(bool)
    n = int(inl.sum())
    coverage = max(_hull_fraction(pa[inl], fa["size"]), _hull_fraction(pb[inl], fb["size"]))
    return {
        "good": len(good),
        "inliers": n,
        "ratio": round(n / len(good), 4),
        "coverage": round(coverage, 4),
    }


# ---- synthetic edits for calibration -----------------------------------------------------------


def _jpeg(img: Image.Image, quality: int) -> Image.Image:
    import io

    buf = io.BytesIO()
    img.convert("RGB").save(buf, "JPEG", quality=quality)
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


def _text_overlay(img: Image.Image) -> Image.Image:
    w, h = img.size
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    font = ImageFont.load_default(size=max(12, h // 10))
    for k, y in enumerate(range(0, h, max(1, h // 4))):
        d.text(((k % 2) * w // 4, y), "SAMPLE (c) STOCK", fill=(255, 255, 255, 110), font=font)
    out = img.convert("RGBA")
    out.alpha_composite(layer)
    return out.convert("RGB")


def _letterbox(img: Image.Image, aspect: float = 16 / 9) -> Image.Image:
    w, h = img.size
    if w / h < aspect:
        size = (round(h * aspect), h)
    else:
        size = (w, round(w / aspect))
    out = Image.new("RGB", size, (0, 0, 0))
    out.paste(img.convert("RGB"), ((size[0] - w) // 2, (size[1] - h) // 2))
    return out


def synthetic_edits(img: Image.Image, rng: np.random.Generator) -> dict[str, Image.Image]:
    """Edited copies of one picture, as web re-posts typically make them."""
    img = img.convert("RGB")
    w, h = img.size

    def crop(frac: float, offcentre: bool) -> Image.Image:
        cw, ch = round(w * frac), round(h * frac)
        if offcentre:
            x0, y0 = int(rng.integers(0, w - cw + 1)), int(rng.integers(0, h - ch + 1))
        else:
            x0, y0 = (w - cw) // 2, (h - ch) // 2
        return img.crop((x0, y0, x0 + cw, y0 + ch))

    return {
        "resize50": img.resize((w // 2, h // 2), Image.Resampling.LANCZOS),
        "jpeg_q40": _jpeg(img, 40),
        "crop85_offcentre": crop(0.85, True),
        "crop70_offcentre": crop(0.70, True),
        "crop60_centre": crop(0.60, False),
        "hflip": ImageOps.mirror(img),
        "rot5": img.rotate(5, resample=Image.Resampling.BILINEAR, fillcolor=(0, 0, 0)),
        "bright130": ImageEnhance.Brightness(img).enhance(1.3),
        "text_overlay": _text_overlay(img),
        "letterbox": _letterbox(img),
    }
