"""Occlusion maps of the feature models (Task 5): the grid masks the right cells of the view."""

import numpy as np
from PIL import Image

from solar_fault_classification import occlusion as O
from solar_fault_classification.features.catalog import FeatureSpec


class TwoClass:
    """p(class 0) rises with the feature (top-left brightness)."""

    def predict_proba(self, f):
        z = 1 / (1 + np.exp(-4 * np.asarray(f)[:, 0]))
        return np.stack([z, 1 - z], axis=1)


def test_masking_a_cell_changes_the_score_only_where_the_model_looks(monkeypatch):
    def top_left_mean(backbone, spec, x):
        return np.array([[float(x[:, :32, :32].mean())]])

    monkeypatch.setattr(O, "_features", top_left_mean)
    spec = FeatureSpec(
        kind="backbone",
        backbone="dinov2_vits14",
        img_size=64,
        view="squash",
        pooling="cls",
        flip=False,
    )
    cfg = {"mean": (0.0, 0.0, 0.0), "std": (1.0, 1.0, 1.0), "interpolation": "bilinear"}
    img = Image.fromarray(np.full((64, 64, 3), 200, dtype=np.uint8))
    maps = O.occlusion_maps(TwoClass(), None, cfg, spec, img, [0, 1])
    assert maps.shape == (2, O.GRID, O.GRID)
    half = O.GRID // 2
    assert (maps[0, :half, :half] > 0).all()  # masking the bright top-left lowers p(class 0)
    assert np.allclose(maps[0, half:, :], 0) and np.allclose(maps[0, :, half:], 0)
    assert np.allclose(maps[1], -maps[0])


def test_occlusion_maps_share_one_scale_so_tiny_drops_stay_blank():
    from solar_fault_classification.viz.cnn_figures import occlusion_colour

    tiny = np.full((8, 8), 1e-4)  # a saturated MLP: no cell moves its probability
    tiny[3, 3] = 2e-4
    assert occlusion_colour(tiny).max() < 0.01  # not stretched to full colour
    big = np.zeros((8, 8))
    big[2, 2] = 0.5
    assert occlusion_colour(big).max() == 1.0 and occlusion_colour(big).min() == 0.0
    assert occlusion_colour(-big).max() == 0.0  # a cell that raises the probability is no drop


def test_the_occlusion_summary_counts_what_each_map_shows(tmp_path):
    import pandas as pd

    edir = tmp_path / "explain"
    edir.mkdir()
    maps = np.zeros((2, 2, 8, 8))
    maps[0, 0, 1, 1] = 0.5  # one cell matters a lot
    maps[0, 0, 2, 2] = 0.03
    maps[1, 0] = 0.001  # a saturated picture: nothing matters
    maps[1, 0, 0, 0] = -0.2  # masking this cell raises the probability
    np.savez(edir / "mlp_occlusion.npz", maps=maps, relpaths=np.array(["a.jpg", "b.jpg"]))
    pd.DataFrame({"relpath": ["a.jpg", "b.jpg"], "p_pred": [0.8, 1.0]}).to_csv(
        edir / "mlp_occlusion.csv", index=False
    )
    s = O.summarize(tmp_path)
    assert list(s["max_drop"]) == [0.5, 0.001]
    assert list(s["min_drop"]) == [0.0, -0.2]
    assert list(s["cells_ge_0.02"]) == [2, 0]
    assert (edir / "mlp_occlusion_summary.csv").exists()
