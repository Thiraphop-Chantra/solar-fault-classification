"""S2 must not touch the test set: no S2 module names the locked test API or the split file."""

from pathlib import Path

from solar_fault_classification.paths import PROJECT_ROOT

PKG = PROJECT_ROOT / "src" / "solar_fault_classification"
S2_SOURCES = [
    *(PKG / "features").glob("*.py"),
    *(PKG / "evaluation").glob("*.py"),
    *(PKG / "classical").glob("*.py"),
    PKG / "viz" / "model_figures.py",
]
FORBIDDEN = ("test_table", "SOLAR_FAULT_TEST_UNLOCK", "split.csv", "UNLOCK_ENV")


def test_s2_modules_never_name_the_test_set_api():
    hits = []
    for path in S2_SOURCES:
        if not Path(path).exists():
            continue
        text = Path(path).read_text(encoding="utf-8")
        hits += [f"{Path(path).relative_to(PKG)}: {word}" for word in FORBIDDEN if word in text]
    assert hits == []


def test_the_scan_covers_the_s2_packages():
    names = {p.relative_to(PKG).parts[0] for p in S2_SOURCES if p.exists()}
    assert {"features", "evaluation", "classical"} <= names
