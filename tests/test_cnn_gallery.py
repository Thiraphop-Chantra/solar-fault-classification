"""The pre-registered Grad-CAM gallery (D30): fixed rules over S1 tags, development images only."""

import pytest

from solar_fault_classification.cnn import gallery as G
from solar_fault_classification.data import dataset
from solar_fault_classification.paths import RESULTS

pytestmark = pytest.mark.skipif(
    not (RESULTS / "data" / "images.csv").exists(), reason="run prepare-data first"
)


def test_the_gallery_follows_its_rules_on_development_images():
    g = G.build_gallery()
    dev = set(dataset.dev_table()["relpath"])
    assert set(g["relpath"]) <= dev and g["relpath"].is_unique
    groups = g["groups"].str.split(";").explode()
    counts = groups.value_counts().to_dict()
    assert counts["per_class"] == 36  # 6 untagged images per class
    assert counts["annotation"] == 4 and counts["text"] == 9 and counts["watermark"] == 29
    assert counts["closeup"] == 16 and counts["multi"] == 16 and counts["snow_scene"] == 1
    closeups = g[g["groups"].str.contains("closeup")]
    assert (closeups["label"] != "Electrical-damage").all()
    assert g.loc[g["groups"].str.contains("snow_scene"), "content_id"].tolist() == ["CL-181"]
    assert (g.loc[g["groups"].str.contains("source"), "label"] != "Dusty").all()


def test_every_annotation_and_text_image_has_overlay_boxes():
    g = G.build_gallery()
    overlay = g[g["groups"].str.contains("annotation|text")]
    assert len(overlay) == 13 and (overlay["boxes"] != "").all()
    for boxes in overlay["boxes"]:
        for box in boxes.split(";"):
            x0, y0, x1, y1 = (float(v) for v in box.split(","))
            assert 0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0
