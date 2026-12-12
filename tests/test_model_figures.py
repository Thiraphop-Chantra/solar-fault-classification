"""The S2 figures for an output folder that holds validation tables but no search history, which
is what `solar-fault pipeline --out <dir>` writes without `--search` (skipped until S2's
validation tables and the raw images are present)."""

import json
import shutil

import pytest

from solar_fault_classification.paths import RAW_IMAGES, RESULTS

VAL = RESULTS / "validation"
pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(
        not (VAL / "metrics_summary.csv").exists() or not RAW_IMAGES.is_dir(),
        reason="needs results/validation and data/raw",
    ),
]
VALIDATION_FIGURES = {
    "model_comparison",
    "confusion_matrices",
    "per_class",
    "shortcut_links",
    "robustness",
    "error_gallery",
}
SEARCH_FIGURES = {"feature_screening", "feature_variants", "tuning_logreg", "tuning_mlp"}


def test_make_all_draws_validation_figures_without_search_history(tmp_path):
    from solar_fault_classification.viz import model_figures as mf

    (tmp_path / "validation").mkdir()
    for f in [*VAL.glob("*.csv"), VAL / "metrics.json"]:
        shutil.copy(f, tmp_path / "validation" / f.name)

    names = {p.stem for p in mf.make_all(tmp_path, RESULTS / "data")}

    assert names >= VALIDATION_FIGURES
    assert not names & SEARCH_FIGURES
    alt = json.loads((tmp_path / "validation" / "figure_alt_text.json").read_text("utf-8"))
    assert set(alt) >= VALIDATION_FIGURES
    assert not set(alt) & SEARCH_FIGURES
