"""Inventory of the raw images: one row per file with format, size, colour and source metadata.

Besides the facts the report needs (class, size, colour mode, extension, file size), the inventory
records traces of where a file came from — the embedded ICC profile, the JPEG quantisation table
and estimated quality, EXIF camera and time — because files saved by the same tool or site form
"source clusters" that can be shortcuts or hide same-scene photos.
"""

from __future__ import annotations

import hashlib
import io
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageCms

from .image_io import inspect_image, safe_load_rgb
from .raw import class_of, list_images, sha256_file

# libjpeg's standard luminance table (natural order) that `quality` scales.
_IJG_LUMA = np.array(
    [
        [16, 11, 10, 16, 24, 40, 51, 61],
        [12, 12, 14, 19, 26, 58, 60, 55],
        [14, 13, 16, 24, 40, 57, 69, 56],
        [14, 17, 22, 29, 51, 87, 80, 62],
        [18, 22, 37, 56, 68, 109, 103, 77],
        [24, 35, 55, 64, 81, 104, 113, 92],
        [49, 64, 78, 87, 103, 121, 120, 101],
        [72, 92, 95, 98, 112, 100, 103, 99],
    ],
    dtype=np.float64,
).ravel()


def _ijg_table(quality: int) -> np.ndarray:
    scale = 5000 / quality if quality < 50 else 200 - 2 * quality
    return np.clip(np.floor((_IJG_LUMA * scale + 50) / 100), 1, 255)


_IJG_TABLES = {q: _ijg_table(q) for q in range(1, 101)}


def jpeg_quality_estimate(im: Image.Image) -> tuple[int | None, float | None]:
    """(quality, mean absolute table difference) of the closest libjpeg quality, or (None, None).

    A difference of 0 means the file was saved by libjpeg at exactly that quality; larger values
    mean a custom table (cameras, Photoshop, social-media pipelines), so the quality is approximate.
    """
    tables = getattr(im, "quantization", None)
    if not tables or 0 not in tables or len(tables[0]) != 64:
        return None, None
    obs = np.asarray(tables[0], dtype=np.float64)
    errs = {q: float(np.abs(t - obs).mean()) for q, t in _IJG_TABLES.items()}
    best = min(errs, key=lambda q: (errs[q], -q))
    return best, round(errs[best], 3)


def quantisation_signature(im: Image.Image) -> str:
    """Short hash of all JPEG quantisation tables ('' for non-JPEG): equal for files saved alike."""
    tables = getattr(im, "quantization", None)
    if not tables:
        return ""
    text = "|".join(f"{k}:" + ",".join(map(str, v)) for k, v in sorted(tables.items()))
    return hashlib.sha1(text.encode()).hexdigest()[:12]


def icc_description(im: Image.Image) -> str:
    icc = im.info.get("icc_profile")
    if not icc:
        return ""
    try:
        return ImageCms.getProfileDescription(ImageCms.ImageCmsProfile(io.BytesIO(icc))).strip()
    except Exception:  # noqa: BLE001 - a broken profile is itself a fact worth recording
        return "invalid"


def _exif_text(value: object) -> str:
    return str(value or "").replace("\x00", "").strip()


def exif_camera_and_time(im: Image.Image) -> tuple[str, str]:
    """('Make Model', 'YYYY:MM:DD hh:mm:ss') from EXIF, empty strings when absent."""
    exif = im.getexif()
    make, model = _exif_text(exif.get(0x010F)), _exif_text(exif.get(0x0110))
    camera = model if model.lower().startswith(make.lower()) else f"{make} {model}".strip()
    taken = _exif_text(exif.get_ifd(0x8769).get(0x9003)) or _exif_text(exif.get(0x0132))
    return camera, taken


def _small(rgb: np.ndarray, max_side: int = 256) -> np.ndarray:
    h, w = rgb.shape[:2]
    if max(h, w) <= max_side:
        return rgb
    img = Image.fromarray(rgb)
    img.thumbnail((max_side, max_side), Image.Resampling.BOX)
    return np.asarray(img)


def is_greyscale_content(rgb: np.ndarray, tol: int = 10) -> bool:
    """True when the picture has (almost) no colour, even if it is stored as RGB."""
    a = _small(rgb).astype(np.int16)
    return bool(np.percentile(a.max(axis=2) - a.min(axis=2), 99) <= tol)


def uniform_border_fraction(rgb: np.ndarray) -> float:
    """Share of the image area taken by flat single-colour margins (padding, letterbox bars)."""
    a = _small(rgb).astype(np.float32)
    h, w = a.shape[:2]

    def run(lines) -> int:
        ref = lines[0].reshape(-1, 3).mean(axis=0)
        n = 0
        for line in lines:
            px = line.reshape(-1, 3)
            if px.std() >= 4 or np.abs(px.mean(axis=0) - ref).max() >= 8:
                break
            n += 1
        return n

    t = run([a[i] for i in range(h // 2)])
    b = run([a[h - 1 - i] for i in range(h // 2)])
    left = run([a[:, j] for j in range(w // 2)])
    right = run([a[:, w - 1 - j] for j in range(w // 2)])
    if t == b == left == right == 0:
        return 0.0
    inner = max(0, h - t - b) * max(0, w - left - right)
    return round(1.0 - inner / (h * w), 4)


def pixel_sha256(img: Image.Image) -> str:
    """Hash of decoded pixels plus size (same definition as the S0 check)."""
    return hashlib.sha256(np.asarray(img).tobytes() + str(img.size).encode()).hexdigest()


_FORMAT_OF_EXT = {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG"}


def describe_image(path: Path, root: Path) -> dict:
    rel = path.relative_to(root)
    row: dict = {
        "relpath": rel.as_posix(),
        "folder_label": class_of(path, root),
        "subfolder": "/".join(rel.parts[1:-1]),
        "ext": path.suffix,
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }
    raw, err = safe_load_rgb(path, to_srgb=False)
    if err is not None or raw is None:
        row["load_error"] = err.reason if err else "unreadable"
        return row
    info = inspect_image(path, root)
    with Image.open(path) as im:
        quality, fit = jpeg_quality_estimate(im)
        camera, taken = exif_camera_and_time(im)
        row.update(
            real_format=info.real_format,
            ext_matches_content=_FORMAT_OF_EXT.get(path.suffix.lower()) == info.real_format,
            mode=info.mode,
            n_frames=info.n_frames,
            has_alpha=info.has_alpha_channel,
            alpha_used=info.alpha_used,
            exif_orientation=info.exif_orientation,
            icc_description=icc_description(im),
            jpeg_quality=quality,
            jpeg_quality_fit=fit,
            qtable_sig=quantisation_signature(im),
            exif_camera=camera,
            exif_time=taken,
            progressive=bool(im.info.get("progressive") or im.info.get("progression")),
        )
    rgb_img = raw if not row["icc_description"] else safe_load_rgb(path)[0] or raw
    rgb = np.asarray(rgb_img)
    row.update(
        width=raw.width,  # as displayed, after EXIF orientation
        height=raw.height,
        bytes_per_pixel=round(row["bytes"] / (raw.width * raw.height), 4),
        pixel_sha256=pixel_sha256(raw),
        greyscale=is_greyscale_content(rgb),
        border_fraction=uniform_border_fraction(rgb),
        load_error="",
    )
    return row


COLUMNS = [
    "relpath",
    "folder_label",
    "subfolder",
    "ext",
    "real_format",
    "ext_matches_content",
    "mode",
    "n_frames",
    "width",
    "height",
    "exif_orientation",
    "has_alpha",
    "alpha_used",
    "icc_description",
    "jpeg_quality",
    "jpeg_quality_fit",
    "qtable_sig",
    "progressive",
    "exif_camera",
    "exif_time",
    "bytes",
    "bytes_per_pixel",
    "greyscale",
    "border_fraction",
    "sha256",
    "pixel_sha256",
    "load_error",
]


def build_inventory(root: Path) -> pd.DataFrame:
    """One row per image under ``root``, in relative-path order."""
    rows = [describe_image(p, root) for p in list_images(root)]
    return pd.DataFrame(rows).reindex(columns=COLUMNS)
