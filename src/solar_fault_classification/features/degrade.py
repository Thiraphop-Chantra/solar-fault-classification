"""The robustness ablation's degradation (decision D28): one resolution and one JPEG encoding
for every picture, so image size and compression can no longer tell the classes apart."""

from __future__ import annotations

import io

from PIL import Image


def degrade(img: Image.Image, short: int = 160, quality: int = 70) -> Image.Image:
    """Shrink so the shorter side is at most ``short`` px (never enlarge), then re-encode as
    baseline JPEG at ``quality`` with 4:2:0 chroma subsampling."""
    img = img.convert("RGB")
    w, h = img.size
    s = short / min(w, h)
    if s < 1:
        img = img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.Resampling.BICUBIC)
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality, subsampling=2, optimize=False, progressive=False)
    buf.seek(0)
    with Image.open(buf) as out:
        return out.convert("RGB")
