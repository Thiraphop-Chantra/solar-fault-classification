"""Human review helpers: stable ordering and IDs, and letterboxed contact sheets.

Every tile is drawn through ``load_rgb`` by the callers and letterboxed (never cropped), so the
whole picture — including edges where damage or a watermark may sit — is visible. Small images
are scaled up to fill their tile; the caption always shows the original size.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

BACKGROUND = (64, 64, 64)  # tile background: shows image borders and white padding clearly
CANVAS = (255, 255, 255)
CLASS_CODES = {
    "Bird-drop": "BD",
    "Clean": "CL",
    "Dusty": "DU",
    "Electrical-damage": "EL",
    "Physical-Damage": "PH",
    "Snow-Covered": "SN",
}


def natural_key(text: str) -> list:
    """Sort key that orders embedded numbers numerically: 'Bird (2)' before 'Bird (10)'."""
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", text)]


def content_ids(relpaths: Sequence[str]) -> dict[str, str]:
    """'BD-001'-style IDs, numbered per class (top folder) in natural filename order."""
    out: dict[str, str] = {}
    by_class: dict[str, list[str]] = {}
    for rel in relpaths:
        by_class.setdefault(rel.split("/")[0], []).append(rel)
    for cls, items in by_class.items():
        code = CLASS_CODES.get(cls, cls[:2].upper())
        for k, rel in enumerate(sorted(items, key=natural_key), start=1):
            out[rel] = f"{code}-{k:03d}"
    return out


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    return ImageFont.load_default(size=size)


def _fit(img: Image.Image, tile: int) -> Image.Image:
    w, h = img.size
    scale = tile / max(w, h)
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    return img.convert("RGB").resize(size, Image.Resampling.LANCZOS)


def contact_sheet(
    items: Sequence[tuple[Image.Image, str]],
    out: Path,
    cols: int,
    tile: int,
    caption_h: int = 40,
    pad: int = 4,
    font_size: int = 15,
) -> Path:
    """Draw ``(image, caption)`` tiles in a grid; captions may hold several lines."""
    rows = max(1, math.ceil(len(items) / cols))
    width = cols * tile + (cols + 1) * pad
    height = rows * (tile + caption_h) + (rows + 1) * pad
    sheet = Image.new("RGB", (width, height), CANVAS)
    draw = ImageDraw.Draw(sheet)
    font = _font(font_size)
    for k, (img, caption) in enumerate(items):
        r, c = divmod(k, cols)
        x0 = pad + c * (tile + pad)
        y0 = pad + r * (tile + caption_h + pad)
        draw.rectangle((x0, y0, x0 + tile - 1, y0 + tile - 1), fill=BACKGROUND)
        fitted = _fit(img, tile)
        sheet.paste(fitted, (x0 + (tile - fitted.width) // 2, y0 + (tile - fitted.height) // 2))
        draw.multiline_text((x0 + 2, y0 + tile + 2), caption, fill=(0, 0, 0), font=font, spacing=1)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    return out


def paginate(seq: Sequence, per_page: int) -> list[Sequence]:
    return [seq[i : i + per_page] for i in range(0, len(seq), per_page)]


# ---- compact record formats used while reviewing ---------------------------------------------
# One line per image:  "<ID> <framing> [flag ...] [ss=ID,ID] [| <decision> [label] <rule> <note>]"
# Pair verdicts:       "N:p[:edit] N:s N:u" — every other pair number in the batch is "different".

FRAMINGS = ("cell", "module", "array", "scene")
VIEWS = ("photo", "thermal", "el")
FLAGS = (
    "animal",
    "annotation",
    "composite",
    "multi",
    "people_tools",
    "screenshot",
    "snow_in_scene",
    "studio",
    "text",
    "watermark",
)
RULES_FOR = {
    "keep": ("R3", "R4", "R8"),
    "relabel": ("R5", "R8", "R9"),
    "exclude": ("R1", "R2", "R3", "R5", "R6"),
}
VERDICTS = {"p": "same_photo", "s": "same_scene", "u": "unsure", "d": "different"}
EDITS = ("resize", "crop", "recompress", "watermark", "flip", "colour", "border", "other")


def parse_image_lines(text: str) -> dict[str, dict[str, str]]:
    from ..paths import CLASSES

    out: dict[str, dict[str, str]] = {}
    for raw in text.strip().splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        head, _, tail = line.partition("|")
        words = head.split()
        if len(words) < 2 or words[1] not in FRAMINGS:
            raise ValueError(f"need '<ID> <framing>' with framing in {FRAMINGS}: {line!r}")
        row = {
            "framing": words[1],
            "view": "photo",
            "flags": "",
            "same_scene_with": "",
            "decision": "keep",
            "final_label": "",
            "rule": "R4",
            "note": "",
        }
        flags = []
        for w in words[2:]:
            if w in VIEWS:
                row["view"] = w
            elif w in FLAGS:
                flags.append(w)
            elif w.startswith("ss="):
                row["same_scene_with"] = ";".join(x for x in w[3:].split(",") if x)
            else:
                raise ValueError(f"unknown word {w!r} in {line!r}")
        row["flags"] = ";".join(sorted(set(flags)))
        if tail.strip():
            parts = tail.split()
            decision = parts[0]
            if decision not in RULES_FOR:
                raise ValueError(f"decision must be one of {tuple(RULES_FOR)}: {line!r}")
            rest = parts[1:]
            if decision == "relabel":
                if not rest or rest[0] not in CLASSES:
                    raise ValueError(f"relabel needs a class from {CLASSES}: {line!r}")
                row["final_label"], rest = rest[0], rest[1:]
            if rest and rest[0] in {r for rules in RULES_FOR.values() for r in rules}:
                rule, rest = rest[0], rest[1:]
            elif decision == "keep":
                rule = "R4"
            else:
                raise ValueError(f"{decision} needs a rule {RULES_FOR[decision]}: {line!r}")
            if rule not in RULES_FOR[decision]:
                raise ValueError(f"rule {rule} does not fit {decision}: {line!r}")
            row.update(decision=decision, rule=rule, note=" ".join(rest))
        out[words[0]] = row
    return out


def parse_pair_verdicts(text: str, numbers) -> dict[int, tuple[str, str]]:
    numbers = list(numbers)
    got = {n: ("different", "") for n in numbers}
    for token in text.split():
        num, _, rest = token.partition(":")
        code, _, edit = rest.partition(":")
        n = int(num)
        if n not in got or code not in VERDICTS:
            raise ValueError(f"bad verdict {token!r}")
        if edit and any(e not in EDITS for e in edit.split("+")):
            raise ValueError(f"edit must be from {EDITS}: {token!r}")
        got[n] = (VERDICTS[code], edit)
    return got
