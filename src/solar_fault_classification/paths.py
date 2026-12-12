"""Standard project locations, resolved from the package's own position in the repository."""

from __future__ import annotations

from pathlib import Path

# src/solar_fault_classification/paths.py -> parents[2] is the project root.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

CONFIGS = PROJECT_ROOT / "configs"
DATA = PROJECT_ROOT / "data"
RAW = DATA / "raw"
RAW_ZIP = RAW / "solar-panel-images.zip"
RAW_IMAGES = RAW / "solar-panel-images" / "Faulty_solar_panel"
INTERIM = DATA / "interim"
PROCESSED = DATA / "processed"
MODELS = PROJECT_ROOT / "models"
PRETRAINED = MODELS / "pretrained"
TRAINED = MODELS / "trained"
RESULTS = PROJECT_ROOT / "results"
REPORT = PROJECT_ROOT / "report"
FONTS = REPORT / "fonts"
SCRATCH = PROJECT_ROOT / "scratch"
CACHE = PROJECT_ROOT / ".cache"
DOCS = PROJECT_ROOT / "docs"


def rel_to_root(path: Path | str) -> str:
    """``path`` relative to the project root (POSIX form) when it lies inside the project,
    otherwise as given. Results and records use it so they never carry this machine's home
    folder (S6)."""
    try:
        return Path(path).resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path)


# The six classes, in the fixed order used for label indices, colours and tables.
CLASSES: tuple[str, ...] = (
    "Bird-drop",
    "Clean",
    "Dusty",
    "Electrical-damage",
    "Physical-Damage",
    "Snow-Covered",
)
