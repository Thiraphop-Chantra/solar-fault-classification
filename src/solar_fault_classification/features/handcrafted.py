"""Hand-crafted image features and raw pixels (decision D21), computed per image (nothing is
fitted), on the whole picture squashed to a square so edge defects stay in frame.

* colour (160-d): HSV marginal histograms, Lab moments and the shares of near-white, brown and
  dark pixels, for the whole picture and its four quadrants;
* texture (96-d): uniform LBP histograms at three radii, GLCM properties at three distances and
  Gabor energies (Ojala et al. 2002; Haralick et al. 1973);
* edges (347-d): a coarse HOG grid (Dalal & Triggs 2005), Canny edge densities at three scales,
  and histograms of Sobel gradient magnitude and orientation;
* pixels: the RGB values of a small squashed copy (16 × 16 or 32 × 32).
"""

from __future__ import annotations

import numpy as np
from PIL import Image

WORK = 256  # side of the square working copy for colour and texture
EDGE_WORK = 128  # side for HOG
HOG_DIM = 324  # 3 × 3 blocks of 2 × 2 cells × 9 orientations at 32-px cells on 128 px
H_BINS, S_BINS, V_BINS = 12, 4, 4
LBP_SETTINGS = ((8, 1), (16, 2), (24, 3))
GLCM_DISTANCES = (1, 2, 4)
GLCM_ANGLES = (0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4)
GLCM_PROPS = ("contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM")
GABOR_FREQS = (0.1, 0.2, 0.4)
GABOR_THETAS = (0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4)
CANNY_SIGMAS = (1.0, 2.0, 3.0)


def _square(img: Image.Image, side: int) -> np.ndarray:
    return np.array(img.convert("RGB").resize((side, side), Image.Resampling.BICUBIC))


def _regions(a: np.ndarray) -> list[np.ndarray]:
    h, w = a.shape[:2]
    return [
        a,
        a[: h // 2, : w // 2],
        a[: h // 2, w // 2 :],
        a[h // 2 :, : w // 2],
        a[h // 2 :, w // 2 :],
    ]


def _fractions(hsv: np.ndarray) -> np.ndarray:
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    near_white = (v > 0.85) & (s < 0.15)
    brown = (h >= 0.04) & (h <= 0.17) & (s > 0.25) & (v > 0.2) & (v < 0.9)
    dark = v < 0.15
    return np.array([near_white.mean(), brown.mean(), dark.mean()])


def colour_fractions(img: Image.Image) -> dict[str, float]:
    """Shares of near-white (snow, bird droppings), brown/yellow (dust, burns) and dark pixels."""
    from skimage.color import rgb2hsv

    f = _fractions(rgb2hsv(_square(img, WORK)))
    return {"near_white": float(f[0]), "brown": float(f[1]), "dark": float(f[2])}


def colour_features(img: Image.Image) -> np.ndarray:
    from skimage.color import rgb2hsv, rgb2lab

    a = _square(img, WORK)
    hsv, lab = rgb2hsv(a), rgb2lab(a)
    out = []
    for rh, rl in zip(_regions(hsv), _regions(lab), strict=True):
        for c, bins in enumerate((H_BINS, S_BINS, V_BINS)):
            hist = np.histogram(rh[..., c], bins=bins, range=(0.0, 1.0))[0]
            out.append(hist / hist.sum())
        flat = rl.reshape(-1, 3)
        mean, std = flat.mean(axis=0), flat.std(axis=0)
        skew = ((flat - mean) ** 3).mean(axis=0) / np.where(std > 0, std**3, 1.0)
        out.extend([mean, std, skew, _fractions(rh)])
    return np.concatenate(out).astype(np.float32)


def texture_features(img: Image.Image) -> np.ndarray:
    from skimage.color import rgb2gray
    from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
    from skimage.filters import gabor

    grey = rgb2gray(_square(img, WORK))
    grey8 = (grey * 255).astype(np.uint8)
    out = []
    for p, r in LBP_SETTINGS:
        lbp = local_binary_pattern(grey8, P=p, R=r, method="uniform")
        hist = np.histogram(lbp, bins=p + 2, range=(0, p + 2))[0]
        out.append(hist / hist.sum())
    q = (grey8 // 4).astype(np.uint8)  # 64 grey levels
    glcm = graycomatrix(q, GLCM_DISTANCES, GLCM_ANGLES, levels=64, symmetric=True, normed=True)
    out.append(np.concatenate([graycoprops(glcm, k).mean(axis=1) for k in GLCM_PROPS]))
    small = grey[::2, ::2]
    for f in GABOR_FREQS:
        for t in GABOR_THETAS:
            re, im = gabor(small, frequency=f, theta=t)
            mag = np.hypot(re, im)
            out.append(np.array([mag.mean(), mag.std()]))
    return np.nan_to_num(np.concatenate(out)).astype(np.float32)


def edge_densities(img: Image.Image) -> np.ndarray:
    from skimage.color import rgb2gray
    from skimage.feature import canny

    grey = rgb2gray(_square(img, WORK))
    return np.array([canny(grey, sigma=s).mean() for s in CANNY_SIGMAS])


def edge_features(img: Image.Image) -> np.ndarray:
    from skimage.color import rgb2gray
    from skimage.feature import hog
    from skimage.filters import sobel_h, sobel_v

    grey_small = rgb2gray(_square(img, EDGE_WORK))
    h = hog(grey_small, orientations=9, pixels_per_cell=(32, 32), cells_per_block=(2, 2))
    grey = rgb2gray(_square(img, WORK))
    gy, gx = sobel_h(grey), sobel_v(grey)
    mag = np.hypot(gx, gy)
    mag_hist = np.histogram(mag, bins=8, range=(0.0, 1.0))[0] / mag.size
    ang = np.mod(np.arctan2(gy, gx), np.pi)
    total = mag.sum()
    ori_hist = np.histogram(ang, bins=12, range=(0.0, np.pi), weights=mag)[0]
    ori_hist = ori_hist / total if total > 0 else ori_hist
    return np.concatenate([h, edge_densities(img), mag_hist, ori_hist]).astype(np.float32)


def handcrafted_features(img: Image.Image) -> np.ndarray:
    return np.concatenate([colour_features(img), texture_features(img), edge_features(img)])


def pixel_features(img: Image.Image, size: int) -> np.ndarray:
    a = np.asarray(img.convert("RGB").resize((size, size), Image.Resampling.LANCZOS))
    return (a.astype(np.float32) / 255.0).reshape(-1)
