"""Shortcut links: does a model lean on an attribute that S1 found tied to a class?"""

import numpy as np
import pandas as pd
import pytest

from solar_fault_classification.evaluation import shortcuts

CLASSES = ("other", "target")


def test_strong_links_keep_only_large_lifts_with_enough_images():
    lift = pd.DataFrame(
        {
            "attribute": ["framing", "framing", "flag_text"],
            "level": ["cell", "module", "True"],
            "label": ["target", "target", "other"],
            "count": [10, 20, 3],
            "share_of_class": [0.5, 0.5, 0.1],
            "lift": [3.0, 1.5, 2.5],
        }
    )
    links = shortcuts.strong_links(lift, min_lift=2.0, min_count=5)
    assert links[["attribute", "level", "label"]].values.tolist() == [["framing", "cell", "target"]]


def _toy():
    # images 0-3 have the level; class "target" (1) is images 0, 1, 4, 5
    attrs = pd.DataFrame({"framing": ["cell"] * 4 + ["module"] * 4})
    y = np.array([1, 1, 0, 0, 1, 1, 0, 0])
    pred = np.array([[1, 1, 1, 0, 0, 1, 0, 0]])
    links = pd.DataFrame({"attribute": ["framing"], "level": ["cell"], "label": ["target"]})
    relpaths = [f"img{i}.jpg" for i in range(8)]
    return pred, y, attrs, links, relpaths


def test_link_rates_split_by_level_inside_and_outside_the_class():
    pred, y, attrs, links, relpaths = _toy()
    table, _ = shortcuts.link_table(
        pred, y, attrs, links, CLASSES, groups=np.arange(8), relpaths=relpaths, min_cell=2
    )
    row = table.iloc[0]
    assert (row["n_recall_with"], row["recall_with"]) == (2, 1.0)  # images 0, 1 both "target"
    assert (row["n_recall_without"], row["recall_without"]) == (2, 0.5)  # 4 missed, 5 right
    assert (row["n_false_with"], row["false_with"]) == (2, 0.5)  # 2 wrongly "target", 3 not
    assert (row["n_false_without"], row["false_without"]) == (2, 0.0)
    assert row["recall_gap"] == pytest.approx(0.5)
    assert row["false_gap"] == pytest.approx(0.5)


def test_rates_are_averaged_over_repeats():
    pred, y, attrs, links, relpaths = _toy()
    pred2 = np.vstack([pred, [[0, 0, 0, 0, 0, 0, 0, 0]]])  # second repeat predicts "other" only
    table, _ = shortcuts.link_table(
        pred2, y, attrs, links, CLASSES, groups=np.arange(8), relpaths=relpaths, min_cell=2
    )
    assert table.iloc[0]["recall_with"] == pytest.approx(0.5)  # (1.0 + 0.0) / 2


def test_cells_below_the_minimum_are_listed_image_by_image_without_an_interval():
    pred, y, attrs, links, relpaths = _toy()
    table, small = shortcuts.link_table(
        pred, y, attrs, links, CLASSES, groups=np.arange(8), relpaths=relpaths, min_cell=5
    )
    assert np.isnan(table.iloc[0]["recall_with_lo"])
    assert sorted(small["relpath"]) == relpaths  # every cell has 2 images < 5
    img2 = small.set_index("relpath").loc["img2.jpg"]
    assert img2["cell"] == "false_with" and img2["rate"] == 1.0
