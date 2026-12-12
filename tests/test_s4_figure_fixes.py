"""S4 audit: figure captions and marks that did not match the data they show."""

from __future__ import annotations

import pandas as pd
import pytest

from solar_fault_classification.paths import CONFIGS, RESULTS
from solar_fault_classification.viz import cnn_figures as CF
from solar_fault_classification.viz import data_figures as DF


def test_gradcam_caption_names_the_map_class_when_it_is_not_the_predicted_class():
    # the record keeps the map of the class the fold model predicted from its V3 views, which
    # can differ from the frozen V6 prediction the caption reports (5 of 128 gallery pictures)
    cap = CF.gradcam_caption("PH-001", "Physical-Damage", pred=4, p_pred=0.548, map_class=0)
    assert "pred Physical-Damage (0.55) right" in cap
    assert "map: Bird-drop" in cap
    same = CF.gradcam_caption("BD-001", "Bird-drop", pred=0, p_pred=0.873, map_class=0)
    assert "map:" not in same and "pred Bird-drop (0.87) right" in same


def test_masking_arrows_keep_their_direction_for_small_changes():
    # matplotlib shrinks an annotation arrow by 2 pt at both ends by default, which reverses or
    # hides arrows shorter than that (most rows of the overlay-masking figure)
    assert CF.MASK_ARROW["shrinkA"] == 0
    assert CF.MASK_ARROW["shrinkB"] == 0


@pytest.mark.skipif(not (RESULTS / "data" / "images.csv").exists(), reason="needs the S1 tables")
def test_problem_example_captions_match_the_files_they_show():
    images = pd.read_csv(RESULTS / "data" / "images.csv", keep_default_na=False)
    by_rel = images.set_index("relpath")
    pairs = pd.read_csv(CONFIGS / "data" / "pair_review.csv", keep_default_na=False)
    cells = DF.problem_cells(images)
    assert len(cells) == 8
    for rels, caption in cells:
        if "both kept" in caption or (": kept" in caption and len(rels) == 1):
            assert all(by_rel.loc[r, "status"] == "kept" for r in rels), (rels, caption)
        if caption.startswith("Near-duplicate"):
            a, b = rels
            verdict = pairs[((pairs.a == a) & (pairs.b == b)) | ((pairs.a == b) & (pairs.b == a))]
            assert list(verdict["verdict"]) == ["same_photo"], (a, b)
            assert by_rel.loc[a, "status"] == "kept" and by_rel.loc[b, "copy_of"] == a
