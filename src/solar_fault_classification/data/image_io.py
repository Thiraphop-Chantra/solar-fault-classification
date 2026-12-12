"""The one image loader every stage uses (audit, training, features, prediction on new folders).

Policy (decision D12), independent of the file extension:
* the real format is detected from the content (some ``.jpg`` files are PNGs and vice versa);
* EXIF orientation is applied, so the pixels match what a viewer shows;
* an embedded ICC profile is converted to sRGB, as a colour-managed browser would show it
  (sRGB-like profiles are unchanged; wide-gamut and Apple-gamma profiles shift); an unusable
  profile is ignored with a warning;
* transparency is composited onto a fixed background (default white) instead of being dropped,
  palette images with transparency included;
* 16-bit, CMYK, greyscale and palette images become 8-bit RGB; multi-frame files give frame 0;
* files that cannot be decoded raise :class:`ImageLoadError` with a short reason code
  (``empty``, ``not_an_image``, ``truncated``, ``too_large``, ``unreadable``);
  :func:`safe_load_rgb` returns the error instead, for batch prediction.
"""

from __future__ import annotations

import io
import warnings
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageCms, ImageFile, ImageOps, UnidentifiedImageError

# Decompression-bomb guard: the largest dataset image is ~26 MP; allow generous headroom.
# Anything above this many pixels is refused as ``too_large``.
Image.MAX_IMAGE_PIXELS = 120_000_000

DEFAULT_BACKGROUND = (255, 255, 255)
_SRGB = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB"))


class ImageLoadError(Exception):
    """An image file that cannot be decoded. ``reason`` is a short code used in reports."""

    def __init__(self, path: Path | str, reason: str, detail: str = "") -> None:
        self.path = str(path)
        self.reason = reason
        self.detail = detail
        super().__init__(f"{path}: {reason}" + (f" ({detail})" if detail else ""))


@contextmanager
def _truncated_images_allowed():
    old = ImageFile.LOAD_TRUNCATED_IMAGES
    ImageFile.LOAD_TRUNCATED_IMAGES = True
    try:
        yield
    finally:
        ImageFile.LOAD_TRUNCATED_IMAGES = old


def _to_8bit_mode(img: Image.Image) -> Image.Image:
    """Bring any decoded mode to one of RGB, RGBA, L, LA or CMYK (8 bits per channel)."""
    if img.mode in ("I;16", "I;16B", "I;16L", "I"):
        arr = np.asarray(img, dtype=np.float64)
        hi = arr.max() if arr.size and arr.max() > 255 else 255.0
        return Image.fromarray(np.clip(arr * (255.0 / hi), 0, 255).astype(np.uint8))
    if img.mode == "F":
        arr = np.asarray(img, dtype=np.float64)
        return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    if img.mode == "P":
        return img.convert("RGBA" if "transparency" in img.info else "RGB")
    if img.mode == "PA":
        return img.convert("RGBA")
    if img.mode == "1":
        return img.convert("L")
    if img.mode in ("RGB", "RGBA", "L", "LA", "CMYK"):
        return img
    return img.convert("RGB")


def _icc_to_srgb(img: Image.Image, icc: bytes) -> Image.Image:
    """Convert the colour channels from the embedded profile to sRGB; alpha is kept as is."""
    src = ImageCms.ImageCmsProfile(io.BytesIO(icc))
    space = str(getattr(src.profile, "xcolor_space", "")).strip()  # 'RGB', 'CMYK' or 'GRAY'
    alpha = img.getchannel("A") if img.mode in ("RGBA", "LA") else None
    if space == "RGB":
        base = img.convert("RGB")
    elif space == "CMYK" and img.mode == "CMYK":
        base = img
    elif space == "GRAY" and img.mode in ("L", "LA"):
        base = img.convert("L")
    else:
        raise ValueError(f"profile colour space {space!r} does not match image mode {img.mode}")
    out = ImageCms.profileToProfile(
        base,
        src,
        _SRGB,
        renderingIntent=ImageCms.Intent.RELATIVE_COLORIMETRIC,
        outputMode="RGB",
    )
    if out is None:  # profileToProfile returns None only with inPlace=True
        raise ValueError("colour conversion returned no image")
    if alpha is not None:
        out.putalpha(alpha)
    return out


def _composite_rgb(img: Image.Image, background: tuple[int, int, int]) -> Image.Image:
    if img.mode == "LA":
        img = img.convert("RGBA")
    if img.mode == "RGBA":
        base = Image.new("RGB", img.size, background)
        base.paste(img, mask=img.getchannel("A"))
        return base
    return img.convert("RGB")


def _decode(path: Path, apply_exif: bool) -> tuple[Image.Image, bytes | None]:
    with warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        with Image.open(path) as im:
            im.load()
            icc = im.info.get("icc_profile")
            if apply_exif:
                im = ImageOps.exif_transpose(im)
            if getattr(im, "n_frames", 1) > 1:
                im.seek(0)
            return im.copy(), icc


def _reason(err: Exception) -> str:
    if isinstance(err, UnidentifiedImageError):
        return "not_an_image"
    if isinstance(err, (Image.DecompressionBombError, Image.DecompressionBombWarning)):
        return "too_large"
    if isinstance(err, EOFError) or "truncated" in str(err).lower():
        return "truncated"
    return "unreadable"


def load_rgb(
    path: Path | str,
    background: tuple[int, int, int] = DEFAULT_BACKGROUND,
    apply_exif: bool = True,
    to_srgb: bool = True,
    allow_truncated: bool = False,
) -> Image.Image:
    """Open, fully decode and normalise one image to 8-bit sRGB.

    ``allow_truncated`` (for prediction on new folders) decodes a cut-off file with the missing
    part filled in and warns; training data is always loaded strictly.
    """
    path = Path(path)
    try:
        size = path.stat().st_size
    except OSError as e:
        raise ImageLoadError(path, "unreadable", str(e)) from e
    if size == 0:
        raise ImageLoadError(path, "empty")
    try:
        img, icc = _decode(path, apply_exif)
    except Exception as e:  # noqa: BLE001 - every decoder failure becomes a typed error
        reason = _reason(e)
        if reason != "truncated" or not allow_truncated:
            raise ImageLoadError(path, reason, str(e)) from e
        with _truncated_images_allowed():
            img, icc = _decode(path, apply_exif)
        warnings.warn(f"{path}: image file is truncated; missing part filled", UserWarning, 2)
    img = _to_8bit_mode(img)
    if to_srgb and icc:
        try:
            img = _icc_to_srgb(img, icc)
        except Exception as e:  # noqa: BLE001 - a bad profile must not lose the image
            warnings.warn(f"{path}: ignoring unusable ICC profile ({e})", UserWarning, 2)
    return _composite_rgb(img, background)


def safe_load_rgb(path: Path | str, **kwargs) -> tuple[Image.Image | None, ImageLoadError | None]:
    """Like :func:`load_rgb`, but returns ``(None, error)`` instead of raising."""
    try:
        return load_rgb(path, **kwargs), None
    except ImageLoadError as e:
        return None, e


@dataclass
class ImageInfo:
    relpath: str
    ext: str
    real_format: str
    mode: str
    width: int
    height: int
    exif_orientation: int
    has_alpha_channel: bool
    alpha_used: bool
    icc_profile: bool
    n_frames: int
    bytes: int


def inspect_image(path: Path, root: Path) -> ImageInfo:
    """Metadata for the inventory (S0 reports it; S1 decides what to do with it)."""
    with Image.open(path) as im:
        im.verify()
    with Image.open(path) as im:
        im.load()
        orientation = int(im.getexif().get(0x0112, 1) or 1)
        palette_alpha = im.mode == "P" and "transparency" in im.info
        has_alpha = im.mode in ("RGBA", "LA", "PA") or palette_alpha
        alpha_used = False
        if has_alpha:
            rgba = im.convert("RGBA")
            alpha_used = bool(np.asarray(rgba.getchannel("A")).min() < 255)
        return ImageInfo(
            relpath=path.relative_to(root).as_posix(),
            ext=path.suffix,
            real_format=str(im.format),
            mode=im.mode,
            width=im.width,
            height=im.height,
            exif_orientation=orientation,
            has_alpha_channel=has_alpha,
            alpha_used=alpha_used,
            icc_profile="icc_profile" in im.info,
            n_frames=int(getattr(im, "n_frames", 1)),
            bytes=path.stat().st_size,
        )
