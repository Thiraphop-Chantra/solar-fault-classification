"""Pinned external assets (pretrained weights, report fonts): registry, download and verification.

The registry is configs/assets.yaml. Weights are fetched from the Hugging Face Hub at a fixed
commit and checked against the SHA-256 the Hub publishes for the file; fonts are fetched from
fixed URLs and checked against the hash recorded on first download.
"""

from __future__ import annotations

import hashlib
import shutil
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from .paths import CONFIGS, FONTS, PRETRAINED

ASSETS_YAML = CONFIGS / "assets.yaml"
USER_AGENT = "solar-fault-classification/0.1 (asset fetch)"


def sha256_of(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def load_registry(path: Path = ASSETS_YAML) -> dict[str, Any]:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


@dataclass(frozen=True)
class Backbone:
    key: str
    timm: str
    repo: str
    revision: str
    file: str
    sha256: str
    bytes: int
    license: str
    review: str | None = None  # e.g. "pending-licence": downloaded but not to be used yet

    @property
    def local_dir(self) -> Path:
        return PRETRAINED / self.repo.replace("/", "__")

    @property
    def local_file(self) -> Path:
        return self.local_dir / self.file


def backbones(registry: dict[str, Any] | None = None) -> dict[str, Backbone]:
    reg = registry or load_registry()
    return {b["key"]: Backbone(**b) for b in reg["backbones"]}


def fetch_backbone(b: Backbone, *, force: bool = False) -> tuple[Path, str]:
    """Download one weight file at its pinned revision; return (path, 'present'|'downloaded').

    Uses the Hub's plain `resolve` URL rather than huggingface_hub: its TLS stack verifies
    certificates through the macOS Security framework, which the sandbox blocks. Integrity is
    still guaranteed by the SHA-256 the Hub publishes for the file (stored in assets.yaml).
    """
    if b.local_file.exists() and not force and sha256_of(b.local_file) == b.sha256:
        return b.local_file, "present"
    url = f"https://huggingface.co/{b.repo}/resolve/{b.revision}/{b.file}"
    _download(url, b.local_file)
    got = sha256_of(b.local_file)
    if got != b.sha256:
        b.local_file.unlink()
        raise RuntimeError(f"{b.key}: SHA-256 mismatch ({got} != {b.sha256})")
    return b.local_file, "downloaded"


def _download(url: str, dest: Path, attempts: int = 6) -> None:
    """Download with resume: some servers (or the sandbox proxy) cut long responses short,
    so a short read is continued with an HTTP Range request until the full length arrives."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    tmp.unlink(missing_ok=True)
    total: int | None = None
    for _ in range(attempts):
        have = tmp.stat().st_size if tmp.exists() else 0
        headers = {"User-Agent": USER_AGENT}
        if have:
            headers["Range"] = f"bytes={have}-"
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                if have and r.status != 206:  # server ignored the range: start over
                    have = 0
                    tmp.unlink(missing_ok=True)
                if total is None:
                    length = r.headers.get("Content-Length")
                    total = (int(length) + have) if length is not None else None
                with tmp.open("ab") as f:
                    shutil.copyfileobj(r, f)
        except OSError, urllib.error.URLError:
            pass  # IncompleteRead/connection reset: resume on the next attempt
        if total is not None and tmp.exists() and tmp.stat().st_size >= total:
            break
    got = tmp.stat().st_size if tmp.exists() else 0
    if total is not None and got != total:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"incomplete download of {url}: {got} of {total} bytes")
    tmp.replace(dest)


def _safe_unzip(archive: Path, dest: Path) -> list[Path]:
    """Extract an archive, refusing absolute paths and '..' components."""
    out: list[Path] = []
    with zipfile.ZipFile(archive) as z:
        for info in z.infolist():
            name = info.filename
            parts = Path(name).parts
            if name.startswith("/") or ".." in parts or info.is_dir():
                continue
            if parts and parts[0] == "__MACOSX" or Path(name).name.startswith("._"):
                continue
            target = dest / Path(*parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            out.append(target)
    return out


def git_blob_sha1(path: Path) -> str:
    """The SHA-1 git uses for a file's content (what the GitHub contents API reports)."""
    data = path.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def _source_ok(item: dict, dest: Path) -> bool:
    """Size and git blob hash match what the source publishes (when the registry has them)."""
    if not dest.exists():
        return False
    if item.get("bytes") is not None and dest.stat().st_size != int(item["bytes"]):
        return False
    return not (item.get("git_sha1") and git_blob_sha1(dest) != item["git_sha1"])


def fetch_fonts(registry: dict[str, Any] | None = None, *, record: bool = False) -> list[dict]:
    """Download every font file; check size and source hash, then the recorded SHA-256."""
    reg = registry or load_registry()
    report: list[dict] = []
    changed = False
    for family in reg["fonts"]:
        fam_dir = FONTS / family["key"]
        for item in family["files"]:
            dest = fam_dir / item["name"]
            expected = item.get("sha256")
            status = "present"
            if not _source_ok(item, dest) or (expected and sha256_of(dest) != expected):
                _download(item["url"], dest)
                status = "downloaded"
            if not _source_ok(item, dest):
                raise RuntimeError(f"{dest.name}: size or source hash does not match the registry")
            got = sha256_of(dest)
            if expected and got != expected:
                raise RuntimeError(f"{dest.name}: SHA-256 mismatch ({got} != {expected})")
            if not expected:
                if not record:
                    raise RuntimeError(
                        f"{dest.name}: no recorded SHA-256; run `solar-fault fetch-assets --record`"
                    )
                item["sha256"] = got
                changed = True
            if item.get("unzip"):
                _safe_unzip(dest, fam_dir)
            report.append(
                {
                    "family": family["key"],
                    "file": item["name"],
                    "status": status,
                    "sha256": got,
                    "bytes": dest.stat().st_size,
                }
            )
    if changed:
        _write_registry(reg)
    return report


def _write_registry(reg: dict[str, Any]) -> None:
    """Rewrite the font hashes in place, keeping the file's comments and layout."""
    text = ASSETS_YAML.read_text(encoding="utf-8")
    for family in reg["fonts"]:
        for item in family["files"]:
            if item.get("sha256"):
                marker = f"name: {item['name']}\n"
                start = text.find(marker)
                if start == -1:
                    continue
                null_at = text.find("sha256: null", start)
                next_name = text.find("name: ", start + len(marker))
                if null_at != -1 and (next_name == -1 or null_at < next_name):
                    text = text[:null_at] + f"sha256: {item['sha256']}" + text[null_at + 12 :]
    ASSETS_YAML.write_text(text, encoding="utf-8")


def fetch_extras(registry: dict[str, Any] | None = None, *, record: bool = False) -> list[dict]:
    """Weights other libraries would download themselves, fetched with resume + hash checks."""
    from .paths import PROJECT_ROOT

    reg = registry or load_registry()
    rows: list[dict] = []
    text = ASSETS_YAML.read_text(encoding="utf-8")
    for item in reg.get("extras", []):
        dest = PROJECT_ROOT / item["dest"]
        expected = item.get("sha256")
        status = "present"
        if not dest.exists() or (expected and sha256_of(dest) != expected):
            _download(item["url"], dest)
            status = "downloaded"
        got = sha256_of(dest)
        if not got.startswith(item.get("sha256_prefix", "")) or (expected and got != expected):
            dest.unlink()
            raise RuntimeError(f"{item['key']}: hash check failed ({got})")
        if not expected:
            if not record:
                raise RuntimeError(f"{item['key']}: no recorded SHA-256; run with --record")
            start = text.find(f"key: {item['key']}\n")
            null_at = text.find("sha256: null", start)
            if start != -1 and null_at != -1:
                text = text[:null_at] + f"sha256: {got}" + text[null_at + 12 :]
                ASSETS_YAML.write_text(text, encoding="utf-8")
        rows.append(
            {
                "family": "extra",
                "file": item["key"],
                "status": status,
                "sha256": got,
                "bytes": dest.stat().st_size,
            }
        )
    return rows


def fetch_all(*, record: bool = False, only: str | None = None) -> list[dict]:
    """Fetch backbones, fonts and extras; `only` is 'backbones', 'fonts', 'extras' or a key."""
    reg = load_registry()
    rows: list[dict] = []
    if only in (None, "fonts"):
        rows += fetch_fonts(reg, record=record)
    if only in (None, "extras"):
        rows += fetch_extras(reg, record=record)
    if only in ("fonts", "extras"):
        return rows
    for key, b in backbones(reg).items():
        if only not in (None, "backbones", key):
            continue
        path, status = fetch_backbone(b)
        rows.append(
            {
                "family": "backbone",
                "file": key,
                "status": status,
                "sha256": b.sha256,
                "bytes": path.stat().st_size,
            }
        )
    return rows
