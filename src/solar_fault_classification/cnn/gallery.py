"""The Grad-CAM gallery (decision D30), fixed before any CNN run from S1's tags only.

Groups (an image may be in several):
* ``per_class``: the first 6 development images of each class by content id among untagged ones
  (``snow_in_scene`` alone does not count: every Snow-Covered image has it by definition);
* ``annotation``, ``text``, ``watermark``, ``composite``, ``studio``, ``animal``, ``screenshot``:
  every development image with that S1 flag;
* ``closeup``: cell-level close-ups of classes other than Electrical-damage (shortcut, D27);
* ``snow_scene``: snow anywhere in the picture but not Snow-Covered (CL-181, D17);
* ``source``: non-Dusty images from the cleaning company's source (JPEG table d4df02 or ICC uRGB,
  D27);
* ``multi``: images that also show another class's condition.

Overlay boxes (``configs/models/cnn_overlay_boxes.csv``) were drawn by eye on the 13 annotation
and text images before any CNN run; masking them tests whether a prediction needs the overlay.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..data import dataset
from ..paths import CLASSES, CONFIGS

GALLERY_CSV = CONFIGS / "models" / "cnn_gallery.csv"
BOXES_CSV = CONFIGS / "models" / "cnn_overlay_boxes.csv"
FLAG_GROUPS = ("annotation", "text", "watermark", "composite", "studio", "animal", "screenshot")
PER_CLASS = 6
SOURCE_QTABLE, SOURCE_ICC = "d4df020e9dcf", "uRGB"


def build_gallery(data_dir: Path = dataset.DATA) -> pd.DataFrame:
    dev = dataset.dev_table(data_dir)
    images = dataset.images_table(data_dir).set_index("relpath")
    attrs = pd.read_csv(Path(data_dir) / "image_attributes.csv", keep_default_na=False)
    attrs = attrs.set_index("relpath")
    rows = []
    for r in dev.to_dict("records"):
        rel = r["relpath"]
        flags = [f for f in str(r["flags"]).split(";") if f]
        rows.append(
            {
                "relpath": rel,
                "content_id": images.at[rel, "content_id"],
                "label": r["label"],
                "flags": flags,
                "framing": r["framing"],
                "qtable": attrs.at[rel, "qtable_cluster"],
                "icc": attrs.at[rel, "icc_family"],
            }
        )
    groups: dict[str, list[str]] = {}

    def add(rel: str, group: str) -> None:
        groups.setdefault(rel, [])
        if group not in groups[rel]:
            groups[rel].append(group)

    for label in CLASSES:
        plain = sorted(
            (x for x in rows if x["label"] == label and set(x["flags"]) <= {"snow_in_scene"}),
            key=lambda x: x["content_id"],
        )
        for x in plain[:PER_CLASS]:
            add(x["relpath"], "per_class")
    for x in rows:
        for flag in FLAG_GROUPS:
            if flag in x["flags"]:
                add(x["relpath"], flag)
        if x["framing"] == "cell" and x["label"] != "Electrical-damage":
            add(x["relpath"], "closeup")
        if "snow_in_scene" in x["flags"] and x["label"] != "Snow-Covered":
            add(x["relpath"], "snow_scene")
        if (x["qtable"] == SOURCE_QTABLE or x["icc"] == SOURCE_ICC) and x["label"] != "Dusty":
            add(x["relpath"], "source")
        if "multi" in x["flags"]:
            add(x["relpath"], "multi")
    boxes = pd.read_csv(BOXES_CSV, keep_default_na=False).set_index("content_id")["boxes"]
    by_rel = {x["relpath"]: x for x in rows}
    out = pd.DataFrame(
        [
            {
                "relpath": rel,
                "content_id": by_rel[rel]["content_id"],
                "label": by_rel[rel]["label"],
                "groups": ";".join(g),
                "boxes": boxes.get(by_rel[rel]["content_id"], ""),
            }
            for rel, g in groups.items()
        ]
    )
    return out.sort_values("content_id").reset_index(drop=True)


def write_gallery(path: Path = GALLERY_CSV) -> Path:
    build_gallery().to_csv(path, index=False)
    return path
