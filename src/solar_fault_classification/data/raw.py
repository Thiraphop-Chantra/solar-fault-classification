"""Extract the dataset zip and list/fingerprint the raw images.

Images are identified by their path relative to the dataset root (e.g. ``Bird-drop/New/1.JPG``):
file stems are not unique (``Electrical (1).jpg`` and ``Electrical (1).png`` both exist), and one
class keeps part of its images in a nested folder. The class is always the top-level folder.
"""

from __future__ import annotations

import csv
import hashlib
import shutil
import zipfile
from pathlib import Path, PurePosixPath

# Extensions accepted as images (compared case-insensitively). Anything else is ignored.
IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".gif",
    ".tif",
    ".tiff",
    ".webp",
    ".avif",
    ".heic",
    ".heif",
}
# System junk never copied out of an archive (compared case-insensitively).
JUNK_NAMES = {".ds_store", "desktop.ini", "thumbs.db"}


def is_junk(member: str) -> bool:
    parts = PurePosixPath(member).parts
    if not parts:
        return True
    if parts[0] == "__MACOSX":
        return True
    name = parts[-1]
    return name.lower() in JUNK_NAMES or name.startswith("._")


def extract_raw(zip_path: Path, dest: Path) -> int:
    """Extract every non-junk file of ``zip_path`` into ``dest``; refuse unsafe member paths."""
    dest.mkdir(parents=True, exist_ok=True)
    n = 0
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            name = info.filename
            if info.is_dir() or is_junk(name):
                continue
            parts = PurePosixPath(name).parts
            if name.startswith(("/", "\\")) or ".." in parts or ":" in parts[0]:
                raise ValueError(f"unsafe path in archive: {name!r}")
            target = dest.joinpath(*parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            n += 1
    return n


def _hidden(path: Path, root: Path) -> bool:
    """True if any part of the path below ``root`` starts with a dot (``.cache/``, ``.x.jpg``)."""
    return any(part.startswith(".") for part in path.relative_to(root).parts)


def list_images(root: Path) -> list[Path]:
    """All image files under ``root`` (recursive), sorted by relative path for a stable order.

    Hidden folders and files (any path part starting with a dot) are never images of the dataset.
    """
    files = [
        p
        for p in root.rglob("*")
        if p.is_file()
        and p.suffix.lower() in IMAGE_EXTENSIONS
        and not is_junk(p.name)
        and not _hidden(p, root)
    ]
    return sorted(files, key=lambda p: p.relative_to(root).as_posix())


def list_junk(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*") if p.is_file() and is_junk(p.name))


def class_of(path: Path, root: Path) -> str:
    """The class of an image is the first folder under the dataset root."""
    return path.relative_to(root).parts[0]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_manifest(root: Path, out: Path) -> Path:
    """CSV with one row per image: relpath, class, bytes, sha256."""
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["relpath", "class", "bytes", "sha256"])
        for p in list_images(root):
            w.writerow(
                [
                    p.relative_to(root).as_posix(),
                    class_of(p, root),
                    p.stat().st_size,
                    sha256_file(p),
                ]
            )
    return out
