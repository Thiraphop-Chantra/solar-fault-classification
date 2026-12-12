"""The development data every S2 step uses (decision D18), and nothing else.

Rows come from :func:`~solar_fault_classification.data.dataset.dev_table` (the training images
of the frozen split with their CV folds). Other tables that also list test images
(``images.csv``, ``image_attributes.csv``) are cut down to the development rows by
:func:`dev_rows`, which also puts them in the same order.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..data import dataset
from ..evaluation.cv import fold_matrix
from ..paths import CLASSES


def dev_rows(table: pd.DataFrame, dev_relpaths) -> pd.DataFrame:
    """The rows of ``table`` for the development images, in development order."""
    dev_relpaths = list(dev_relpaths)
    indexed = table.drop_duplicates("relpath").set_index("relpath")
    missing = [r for r in dev_relpaths if r not in indexed.index]
    if missing:
        raise ValueError(
            f"{len(missing)} development images missing from the table, e.g. {missing[0]}"
        )
    return indexed.loc[dev_relpaths].reset_index()


@dataclass
class DevData:
    relpaths: list[str]
    labels: np.ndarray  # class index (paths.CLASSES order)
    groups: np.ndarray  # split group (near-duplicates share one)
    folds: np.ndarray  # (repeats, images)
    items: pd.DataFrame  # relpath, path, sha256: what feature extraction needs
    attrs: pd.DataFrame  # S1 shortcut attributes of each image
    content_ids: list[str]  # S1 review ids (e.g. CL-181), for listing images

    @property
    def n(self) -> int:
        return len(self.relpaths)


def load_dev(data_dir: Path = dataset.DATA) -> DevData:
    dev = dataset.dev_table(data_dir)
    rel = dev["relpath"].tolist()
    images = dev_rows(dataset.images_table(data_dir), rel)
    attrs = dev_rows(
        pd.read_csv(Path(data_dir) / "image_attributes.csv", keep_default_na=False), rel
    )
    items = pd.DataFrame(
        {"relpath": rel, "path": dev["path"].tolist(), "sha256": images["sha256"].tolist()}
    )
    return DevData(
        relpaths=rel,
        labels=np.array([CLASSES.index(c) for c in dev["label"]]),
        groups=dev["group_id"].to_numpy(),
        folds=fold_matrix(dev),
        items=items,
        attrs=attrs,
        content_ids=images["content_id"].tolist(),
    )
