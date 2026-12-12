"""S4 audit: the prediction command's test-set guard and its memory use."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from solar_fault_classification import predict as P


class _Boom(P.Predictor):
    """A predictor that must never be reached."""

    model_id = "boom"

    def files(self):
        return []

    def predict(self, items, images):
        raise AssertionError("a model ran on a locked folder")


class _Counting(P.Predictor):
    """Uniform probabilities; remembers how many pictures each call received."""

    model_id = "count"

    def __init__(self):
        self.calls: list[int] = []

    def files(self):
        return []

    def predict(self, items, images):
        self.calls.append(len(images))
        return np.full((len(images), 6), 1 / 6)


def _fake_project(tmp_path, monkeypatch):
    raw = tmp_path / "data" / "raw"
    interim = tmp_path / "data" / "interim"
    for folder in (raw / "Bird-drop", interim / "thumbs"):
        folder.mkdir(parents=True)
        Image.new("RGB", (16, 16), (90, 90, 90)).save(folder / "a.png")
    monkeypatch.setattr(P, "LOCKED", (raw, interim))
    return raw, interim


def test_folders_that_hold_or_sit_inside_the_locked_data_are_refused(tmp_path, monkeypatch):
    raw, interim = _fake_project(tmp_path, monkeypatch)
    for folder in (tmp_path, tmp_path / "data", raw, raw / "Bird-drop", interim / "thumbs"):
        with pytest.raises(SystemExit):
            P.predict_folder(folder, predictor=_Boom())


def test_a_symlink_into_the_locked_data_is_skipped_not_predicted(tmp_path, monkeypatch):
    raw, _ = _fake_project(tmp_path, monkeypatch)
    mine = tmp_path / "mine"
    mine.mkdir()
    Image.new("RGB", (16, 16), (10, 120, 30)).save(mine / "ok.png")
    (mine / "link.png").symlink_to(raw / "Bird-drop" / "a.png")
    pred = _Counting()
    rows = P.predict_folder(mine, predictor=pred).set_index("file")
    assert rows.loc["ok.png", "status"] == "ok"
    assert rows.loc["link.png", "status"] == "skipped:locked"
    assert sum(pred.calls) == 1


def test_pictures_are_predicted_in_chunks_not_all_held_at_once(tmp_path, monkeypatch):
    _fake_project(tmp_path, monkeypatch)
    folder = tmp_path / "many"
    folder.mkdir()
    n = 2 * P.CHUNK + 3
    for k in range(n):
        Image.new("RGB", (16, 16), (k, k, k)).save(folder / f"p{k:03d}.png")
    pred = _Counting()
    df = P.predict_folder(folder, predictor=pred)
    assert max(pred.calls) <= P.CHUNK and sum(pred.calls) == n
    assert (df["status"] == "ok").all() and df["pred"].notna().all()
