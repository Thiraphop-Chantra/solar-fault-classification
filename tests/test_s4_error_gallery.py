"""S4 audit: the test-error Grad-CAM maps belong over the centre square the CNN scored."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from solar_fault_classification import holdout as H
from solar_fault_classification.paths import CLASSES


def test_the_centre_view_box_is_the_centred_square_of_the_short_side():
    assert H.centre_square_box(400, 100) == (150, 0, 250, 100)
    assert H.centre_square_box(120, 300) == (0, 90, 120, 210)
    assert H.centre_square_box(50, 50) == (0, 0, 50, 50)


def test_the_redrawn_gallery_lays_each_map_over_the_centre_square_only(tmp_path):
    # a wide picture: blue thirds left and right, red in the centre square
    raw = tmp_path / "raw"
    (raw / "Dusty").mkdir(parents=True)
    img = np.zeros((100, 300, 3), np.uint8)
    img[:, :, 2] = 255
    img[:, 100:200] = (255, 0, 0)
    Image.fromarray(img).save(raw / "Dusty" / "wide.png")
    tdir = tmp_path / "test"
    tdir.mkdir()
    np.savez(
        tdir / "gradcam_errors.npz",
        relpaths=np.array(["Dusty/wide.png"]),
        maps=np.zeros((1, 2, 56, 56), np.float16),
        view="centre-x1.15",
    )
    row = {"relpath": "Dusty/wide.png", "content_id": "DU-999", "label": "Dusty"}
    for m in (*H.SINGLE, "ens-cnn-mlp"):
        row[f"{m}_pred"] = "Bird-drop" if m == "cnn" else "Dusty"
    pd.DataFrame([row]).to_csv(tdir / "errors.csv", index=False)
    paths = H.redraw_error_gallery(tdir, tmp_path / "figures", "ens-cnn-mlp", raw_dir=raw)
    assert len(paths) == 1
    sheet = np.asarray(Image.open(paths[0]).convert("RGB")).astype(int)
    # second panel of the first tile: the map layer is blended over the centre square, which is
    # red here, so the panel must contain no strongly blue pixel from the side thirds
    panel = sheet[44 + 10 : 44 + 210, 224 + 10 : 224 + 210]
    blue = (panel[..., 2] > panel[..., 0] + 60).mean()
    assert blue < 0.01
    assert "Dusty" in CLASSES


def test_the_cli_redraws_the_gallery_from_the_saved_maps_only(tmp_path, monkeypatch):
    from solar_fault_classification import cli
    from solar_fault_classification import predict as P

    seen = {}

    def fake_redraw(tdir, fig_dir, default_model, raw_dir=None, side=220):
        seen.update(tdir=tdir, fig_dir=fig_dir, default=default_model)
        return [fig_dir / "test_errors_1.png"]

    monkeypatch.setattr(H, "redraw_error_gallery", fake_redraw)
    monkeypatch.setattr(P, "default_model_id", lambda: "ens-cnn-mlp")
    monkeypatch.setattr(H, "error_causes", lambda *a, **k: pytest.fail("causes rejoined"))
    assert cli.main(["test-errors", "--out", str(tmp_path), "--gallery"]) == 0
    assert seen == {
        "tdir": tmp_path / "test",
        "fig_dir": tmp_path / "figures" / "test",
        "default": "ens-cnn-mlp",
    }
