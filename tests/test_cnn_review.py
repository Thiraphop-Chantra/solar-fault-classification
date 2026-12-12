"""The by-eye Grad-CAM review (D38) and the short TTA labels of the CNN figures."""

import pandas as pd
import pytest

from solar_fault_classification.cnn.export import GRADCAM_VERDICTS, gradcam_review

GALLERY = pd.DataFrame(
    {
        "relpath": ["a.jpg", "b.jpg"],
        "content_id": ["X-1", "X-2"],
        "label": ["Clean", "Dusty"],
        "groups": ["per_class", "per_class"],
    }
)


def _review(tmp_path, rows):
    path = tmp_path / "review.csv"
    pd.DataFrame(rows, columns=["content_id", "verdict", "note"]).to_csv(path, index=False)
    return path


def test_unknown_verdict_is_rejected(tmp_path):
    path = _review(tmp_path, [["X-1", "on_condition", ""], ["X-2", "made_up", ""]])
    with pytest.raises(ValueError, match="unknown"):
        gradcam_review(path, GALLERY, tmp_path, {}, None, tmp_path)


def test_every_gallery_image_needs_exactly_one_verdict(tmp_path):
    path = _review(tmp_path, [["X-1", "on_condition", ""]])
    with pytest.raises(ValueError, match="missing"):
        gradcam_review(path, GALLERY, tmp_path, {}, None, tmp_path)
    path = _review(tmp_path, [["X-1", "glare", ""], ["X-1", "glare", ""], ["X-2", "glare", ""]])
    with pytest.raises(ValueError, match="duplicated"):
        gradcam_review(path, GALLERY, tmp_path, {}, None, tmp_path)
    path = _review(tmp_path, [["X-1", "glare", ""], ["X-2", "glare", ""], ["X-3", "glare", ""]])
    with pytest.raises(ValueError, match="extra"):
        gradcam_review(path, GALLERY, tmp_path, {}, None, tmp_path)


def test_committed_review_covers_the_gallery():
    from solar_fault_classification.cnn.run import GALLERY_CSV, GRADCAM_REVIEW_CSV

    gallery = pd.read_csv(GALLERY_CSV, keep_default_na=False)
    review = pd.read_csv(GRADCAM_REVIEW_CSV, dtype=str, keep_default_na=False)
    assert sorted(review["content_id"]) == sorted(gallery["content_id"])
    assert set(review["verdict"]) <= set(GRADCAM_VERDICTS)


def test_short_tta_labels():
    from solar_fault_classification.viz.cnn_figures import _short_views

    assert _short_views("centre") == "centre"
    assert _short_views("centre-x1.15 + centre-flip-x1.15") == "centre ×1.15 + flip"
    assert _short_views("centre + centre-flip + squash + squash-flip") == "centre & squash + flip"
    assert _short_views(" + ".join(f"v{i}" for i in range(8))) == "all 8 views"
