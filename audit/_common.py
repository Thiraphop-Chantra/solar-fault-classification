"""Shared helpers for the S4 audit scripts.

The audit scripts are written independently of the project package: they never import
``solar_fault_classification`` (the rerun scripts are the one deliberate exception, because
they exist to show that the project's own code reproduces its results). Import this module
first: it pins the math libraries' thread pools before numpy is loaded, so results do not
depend on the machine's load.
"""

from __future__ import annotations

import os

for _var in (
    "VECLIB_MAXIMUM_THREADS",
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
):
    os.environ.setdefault(_var, "1")

import hashlib  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
AUDIT = RESULTS / "audit"
FIGURES = RESULTS / "figures" / "audit"
RAW = ROOT / "data" / "raw" / "solar-panel-images" / "Faulty_solar_panel"
SCRATCH = ROOT / "scratch" / "s4"

# The class order used by every saved table (written out here, not imported).
CLASSES = [
    "Bird-drop",
    "Clean",
    "Dusty",
    "Electrical-damage",
    "Physical-Damage",
    "Snow-Covered",
]
PROB_COLS = [f"p_{c}" for c in CLASSES]


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def read_csv(path: Path):
    import pandas as pd

    return pd.read_csv(path, dtype=str, keep_default_na=False)
