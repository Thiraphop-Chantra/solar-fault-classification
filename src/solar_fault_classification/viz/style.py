"""The one place where figure colours and marks are defined: each class and each model gets
one colour, defined once in code and used in every figure.

Class colours: hues from a reference palette, assigned by meaning (Clean blue,
Dusty sand yellow, Electrical-damage burn red, Snow-Covered ice aqua, Physical-Damage violet,
Bird-drop magenta). Validated with `validate_palette.js` on the white report page in
the fixed class order: adjacent pairs pass (worst CVD dE 13.0, normal-vision dE 20.8). Not every
pair passes (violet vs blue: dE 4.5 under deuteranopia), so plots where any two classes can sit
side by side (scatter, embeddings) must add the class marker shape and a legend; yellow, magenta
and aqua are below 3:1 contrast on white, so class names are always printed as text.
"""

from __future__ import annotations

import matplotlib as mpl

from ..paths import CLASSES

CLASS_COLORS: dict[str, str] = {
    "Bird-drop": "#e87ba4",
    "Clean": "#2a78d6",
    "Dusty": "#eda100",
    "Electrical-damage": "#e34948",
    "Physical-Damage": "#6250d6",
    "Snow-Covered": "#1baf7a",
}
CLASS_MARKERS: dict[str, str] = {
    "Bird-drop": "o",
    "Clean": "s",
    "Dusty": "^",
    "Electrical-damage": "D",
    "Physical-Damage": "v",
    "Snow-Covered": "P",
}
assert tuple(CLASS_COLORS) == CLASSES and tuple(CLASS_MARKERS) == CLASSES

# Model colours (S2). The six class hues take six of the reference palette's eight families,
# so the models get their own deeper tones from other hue families: every model colour is at
# least ΔE 12 (OKLab ×100) from every class colour, so a model never reads as a class. Searched
# over OKLCH lightness steps and validated with validate_palette.js on the
# white page in this order: adjacent pairs PASS (worst CVD ΔE 21.1, normal-vision 25.0), all 5 in
# the lightness band, chroma >= 0.10, contrast >= 3:1. Across all pairs the worst CVD ΔE is 7.7
# (the 6–8 band that needs secondary encoding) and normal-vision 14.1, so every figure that
# shows several models side by side also uses MODEL_MARKERS and names the models in text.
MODEL_COLORS: dict[str, str] = {
    "logreg": "#05893e",  # green
    "svm": "#2c529a",  # navy
    "knn": "#959609",  # olive
    "dtree": "#b654b0",  # plum
    "mlp": "#7e4401",  # brown
    "cnn": "#2b2a28",  # reserved for S3's fine-tuned network (near-black, outside every hue)
}
MODEL_MARKERS: dict[str, str] = {
    "logreg": "o",
    "svm": "s",
    "knn": "^",
    "dtree": "D",
    "mlp": "v",
    "cnn": "*",
}
MODEL_NAMES: dict[str, str] = {
    "logreg": "Logistic regression",
    "svm": "SVM",
    "knn": "k-NN",
    "dtree": "Decision tree",
    "mlp": "MLP",
    "cnn": "CNN",
}
BASELINE_COLORS: dict[str, str] = {"majority": "#93918a", "attributes": "#55544f"}
assert set(MODEL_COLORS) == set(MODEL_MARKERS) == set(MODEL_NAMES)

# Marker areas: a star, a tri or a line marker covers far less ink than a circle of the same
# ``s``, so they are drawn larger to read at the same size as the filled markers.
_MARKER_AREA = {"*": 2.4, "1": 1.8, "2": 1.8, "|": 1.5, "_": 1.5}


def marker_area(marker: str, s: float) -> float:
    """The scatter area ``s`` adjusted so ``marker`` looks as big as a filled circle of ``s``."""
    return s * _MARKER_AREA.get(marker, 1.0)


# Sequential ramp (one hue, light -> dark) for magnitudes such as accuracy heatmaps: the
# reference palette's blue steps 100-700.
SEQ_BLUE = (
    "#cde2fb",
    "#b7d3f6",
    "#9ec5f4",
    "#86b6ef",
    "#6da7ec",
    "#5598e7",
    "#3987e5",
    "#2a78d6",
    "#256abf",
    "#1c5cab",
    "#184f95",
    "#104281",
    "#0d366b",
)

SURFACE = "#ffffff"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
# de-emphasis neutrals, dark -> light, for "everything that is not the story"
NEUTRALS = ("#2b2a28", "#55544f", "#77766f", "#93918a")  # all >= 3:1 on white

WIDTH_IN = 6.3  # 16 cm: the report's text width
DPI = 300


def apply() -> None:
    mpl.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "axes.titlesize": 9,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.labelsize": 8,
            "axes.labelcolor": INK_2,
            "axes.edgecolor": AXIS,
            "axes.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "grid.color": GRID,
            "grid.linewidth": 0.5,
            "grid.linestyle": "-",
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.labelcolor": INK_2,
            "ytick.labelcolor": INK_2,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "legend.frameon": False,
            "legend.fontsize": 7.5,
            "text.color": INK,
            "svg.fonttype": "path",
            "savefig.dpi": DPI,
        }
    )
