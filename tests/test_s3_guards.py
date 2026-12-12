"""S3 must not touch the test set outside the one-time evaluation, and must not disturb S2.

* No S3 module except ``holdout.py`` names the locked test API, the unlock variable or the
  split file (the S2 modules are guarded by ``test_s2_guards.py``).
* S2's ``read_frozen()`` loads every YAML in ``configs/models/frozen/``; S3 keeps its frozen
  CNN config and manifest elsewhere, so it still sees exactly the five S2 models.
"""

from pathlib import Path

from solar_fault_classification.classical.freeze import read_frozen
from solar_fault_classification.paths import PROJECT_ROOT

PKG = PROJECT_ROOT / "src" / "solar_fault_classification"
FORBIDDEN = ("test_table", "SOLAR_FAULT_TEST_UNLOCK", "split.csv", "UNLOCK_ENV")


def _s3_sources() -> list[Path]:
    files = [*(PKG / "cnn").glob("*.py")]
    for name in ("predict.py", "selection.py", "manifest.py"):
        files.append(PKG / name)
    files += [PKG / "viz" / "cnn_figures.py", PKG / "viz" / "compare_figures.py"]
    return [f for f in files if f.exists()]


def test_s3_modules_never_name_the_test_set_api():
    hits = []
    for path in _s3_sources():
        text = path.read_text(encoding="utf-8")
        hits += [f"{path.relative_to(PKG)}: {w}" for w in FORBIDDEN if w in text]
    assert hits == []


def test_the_scan_covers_the_cnn_package():
    assert {p.relative_to(PKG).parts[0] for p in _s3_sources()} >= {"cnn"}


def test_only_the_dataset_and_holdout_modules_name_test_table():
    names = {
        str(p.relative_to(PKG))
        for p in PKG.rglob("*.py")
        if "test_table" in p.read_text(encoding="utf-8")
    }
    assert names <= {"data/dataset.py", "holdout.py"}


def test_s2_still_reads_exactly_its_five_frozen_models():
    assert sorted(read_frozen()) == ["dtree", "knn", "logreg", "mlp", "svm"]
