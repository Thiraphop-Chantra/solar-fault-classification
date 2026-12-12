"""Association between nuisance attributes and the class (shortcut checks)."""

import numpy as np
import pandas as pd

from solar_fault_classification.data.shortcuts import (
    association,
    attribute_table,
    cramers_v,
    level_lift,
)


def test_cramers_v_is_one_for_a_perfect_association_and_near_zero_for_independence():
    y = pd.Series(["a"] * 50 + ["b"] * 50)
    assert cramers_v(y, y) > 0.97
    rng = np.random.default_rng(0)
    x = pd.Series(rng.choice(["p", "q", "r"], size=3000))
    z = pd.Series(rng.choice(["a", "b"], size=3000))
    assert cramers_v(x, z) < 0.03


def test_cramers_v_corrects_the_small_sample_bias():
    # Two unrelated variables with few samples: the raw V is clearly positive by chance,
    # the bias-corrected one is not.
    rng = np.random.default_rng(1)
    x = pd.Series(rng.choice(list("abcdef"), size=40))
    z = pd.Series(rng.choice(list("pqrs"), size=40))
    assert cramers_v(x, z) < 0.15


def test_level_lift_points_at_the_overrepresented_class():
    df = pd.DataFrame({"label": ["A"] * 10 + ["B"] * 10, "wm": [True] * 8 + [False] * 12})
    lift = level_lift(df, "wm").set_index(["level", "label"])
    assert lift.loc[("True", "A"), "count"] == 8
    assert abs(lift.loc[("True", "A"), "lift"] - 2.0) < 1e-9  # 8/8 in A vs 10/20 overall


def test_association_reports_a_ci_and_permutation_p_value():
    rng = np.random.default_rng(2)
    label = np.repeat(["A", "B", "C"], 60)
    strong = np.where(label == "A", "x", rng.choice(["x", "y"], size=180))
    noise = rng.choice(["x", "y"], size=180)
    df = pd.DataFrame(
        {"label": label, "group": np.arange(180).astype(str), "strong": strong, "noise": noise}
    )
    out = association(df, ["strong", "noise"], n_boot=200, n_perm=200, seed=0)
    out = out.set_index("attribute")
    assert out.loc["strong", "cramers_v"] > out.loc["noise", "cramers_v"]
    assert out.loc["strong", "p_perm"] < 0.01 and out.loc["noise", "p_perm"] > 0.05
    assert (
        out.loc["strong", "v_ci_low"]
        <= out.loc["strong", "cramers_v"]
        <= out.loc["strong", "v_ci_high"]
    )


def test_attribute_table_bins_sizes_and_groups_icc_profiles():
    images = pd.DataFrame(
        {
            "width": [100, 700, 2000],
            "height": [80, 500, 1500],
            "icc_description": ["", "uRGB", "Display P3"],
            "real_format": ["JPEG", "PNG", "JPEG"],
            "jpeg_quality": [75.0, np.nan, 95.0],
            "bytes_per_pixel": [0.1, 0.5, 1.0],
            "exif_camera": ["", "", "Apple iPhone 11"],
            "qtable_sig": ["aa", "", "bb"],
            "border_fraction": [0.0, 0.2, 0.0],
            "framing": ["cell", "array", "scene"],
            "view": ["photo", "photo", "thermal"],
            "flags": ["watermark;text", "", "annotation"],
        }
    )
    t = attribute_table(images, bpp_edges=[0.0, 0.3, 0.7, np.inf], top_qtables=["aa"])
    assert t["short_side_bin"].tolist() == ["<300", "300-599", ">=1000"]
    assert t["icc_family"].tolist() == ["none", "uRGB", "wide-gamut"]
    assert t["qtable_cluster"].tolist() == ["aa", "none", "other"]
    assert t["flag_watermark"].tolist() == [True, False, False]
    assert t["exif_camera_present"].tolist() == [False, False, True]
