"""Review helpers: stable ordering and IDs, letterboxed contact sheets."""

import numpy as np
from PIL import Image

from solar_fault_classification.data.review import (
    BACKGROUND,
    contact_sheet,
    content_ids,
    natural_key,
)


def test_natural_order_sorts_numbers_numerically():
    names = ["Bird-drop/Bird (10).jpg", "Bird-drop/Bird (2).jpg", "Bird-drop/Bird (1).jpeg"]
    assert sorted(names, key=natural_key) == [
        "Bird-drop/Bird (1).jpeg",
        "Bird-drop/Bird (2).jpg",
        "Bird-drop/Bird (10).jpg",
    ]


def test_content_ids_number_each_class_in_natural_order():
    rel = [
        "Clean/Clean (10).jpg",
        "Bird-drop/New/3.JPG",
        "Clean/Clean (9).jpg",
        "Bird-drop/Bird (1).jpg",
    ]
    assert content_ids(rel) == {
        "Bird-drop/Bird (1).jpg": "BD-001",
        "Bird-drop/New/3.JPG": "BD-002",
        "Clean/Clean (9).jpg": "CL-001",
        "Clean/Clean (10).jpg": "CL-002",
    }


def test_contact_sheet_letterboxes_without_cropping(tmp_path):
    wide = Image.new("RGB", (400, 100), (255, 0, 0))
    tall = Image.new("RGB", (100, 400), (0, 0, 255))
    out = tmp_path / "sheet.png"
    contact_sheet([(wide, "A"), (tall, "B")], out, cols=2, tile=200, caption_h=30)
    sheet = np.asarray(Image.open(out).convert("RGB"))
    pad = 4
    assert sheet.shape[1] == 2 * 200 + 3 * pad
    tile_a = sheet[pad : pad + 200, pad : pad + 200]
    assert tile_a[100, 2].tolist() == [255, 0, 0]  # full width kept: left edge is image
    assert tile_a[100, 197].tolist() == [255, 0, 0]  # ... and right edge too
    assert tile_a[5, 100].tolist() == list(BACKGROUND)  # bars above and below


# ---- compact record formats used while reviewing ---------------------------------------------

import pytest  # noqa: E402

from solar_fault_classification.data.review import (  # noqa: E402
    parse_image_lines,
    parse_pair_verdicts,
)


def test_image_lines_parse_framing_flags_and_decisions():
    text = """
    BD-017 module
    BD-018 array watermark text
    BD-019 cell thermal annotation multi ss=BD-018,BD-020
    BD-020 scene | exclude R5 leaves and twigs only
    BD-021 module | relabel Dusty R5 dust film, no droppings
    """
    rows = parse_image_lines(text)
    assert rows["BD-017"] == {
        "framing": "module",
        "view": "photo",
        "flags": "",
        "same_scene_with": "",
        "decision": "keep",
        "final_label": "",
        "rule": "R4",
        "note": "",
    }
    assert rows["BD-018"]["flags"] == "text;watermark"
    assert rows["BD-019"]["view"] == "thermal"
    assert rows["BD-019"]["flags"] == "annotation;multi"
    assert rows["BD-019"]["same_scene_with"] == "BD-018;BD-020"
    assert rows["BD-020"]["decision"] == "exclude" and rows["BD-020"]["rule"] == "R5"
    assert rows["BD-020"]["note"] == "leaves and twigs only"
    assert rows["BD-021"]["decision"] == "relabel"
    assert rows["BD-021"]["final_label"] == "Dusty" and rows["BD-021"]["rule"] == "R5"


@pytest.mark.parametrize(
    "bad",
    [
        "BD-001 wide",
        "BD-001 module sparkly",
        "BD-001 module | relabel Dirty R5 x",
        "BD-001 module | keep R9",
    ],
)
def test_image_lines_reject_unknown_words(bad):
    with pytest.raises(ValueError):
        parse_image_lines(bad)


def test_pair_verdicts_default_the_rest_to_different():
    got = parse_pair_verdicts("3:p:crop 5:s 9:u", numbers=range(1, 11))
    assert got[3] == ("same_photo", "crop")
    assert got[5] == ("same_scene", "")
    assert got[9] == ("unsure", "")
    assert got[1] == ("different", "") and len(got) == 10
