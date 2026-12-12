"""Reference points every model must clearly beat (decision D19), run through the same CV:

* ``majority``: always the most common training class (class shares as probabilities);
* ``attributes``: logistic regression on S1's file metadata and human tags only (image size,
  JPEG table, ICC profile, framing, watermark …), one-hot encoded inside each training fold.
  If an image model is not clearly better, it may be reading the source rather than the panel.
"""

from __future__ import annotations

import numpy as np

from ..data.shortcuts import METADATA_ATTRIBUTES, TAG_ATTRIBUTES

ATTRIBUTE_COLUMNS = METADATA_ATTRIBUTES + TAG_ATTRIBUTES


class BaselineTrainer:
    kind = "proba"

    def __init__(self, which: str) -> None:
        if which not in ("majority", "attributes"):
            raise ValueError(f"unknown baseline {which!r}")
        self.which = which

    def fit(self, X: np.ndarray, y: np.ndarray, groups: np.ndarray):
        if self.which == "majority":
            from sklearn.dummy import DummyClassifier

            return DummyClassifier(strategy="prior").fit(X, y)
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import OneHotEncoder

        model = make_pipeline(
            OneHotEncoder(handle_unknown="ignore"), LogisticRegression(C=1.0, max_iter=5000)
        )
        return model.fit(X, y)

    def scores(self, model, X: np.ndarray) -> np.ndarray:
        return model.predict_proba(X)
