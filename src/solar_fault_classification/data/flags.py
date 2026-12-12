"""Tool flags for the second look (pass 2 of the label review, decision D13).

Run only after pass 1 is committed. The flags never decide anything: they pick images for a
second, full-resolution look, mixed with an equal number of random unflagged images.

* cleanlab ``find_label_issues`` on out-of-fold logistic-regression probabilities from DINOv2
  features, with folds grouped by the duplicate groups known so far (ungrouped folds would let a
  copy vouch for its own label);
* cleanlab Datalab outliers on the same features;
* cleanvision image-quality issues on the raw files;
* CLIP ViT-B/16 zero-shot: strong disagreement with the folder label, or "not a solar panel".
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..paths import CLASSES, INTERIM, RAW_IMAGES, RESULTS
from ..runtime import MAIN_SEED, seed_everything, set_offline
from .image_io import load_rgb

CLIP_CLASS_PROMPTS = {
    "Bird-drop": "a photo of a solar panel with bird droppings on it",
    "Clean": "a photo of a clean solar panel",
    "Dusty": "a photo of a dusty solar panel covered in dust and dirt",
    "Electrical-damage": "a photo of a solar panel with burn marks and electrical damage",
    "Physical-Damage": "a photo of a solar panel with cracked and broken glass",
    "Snow-Covered": "a photo of a solar panel covered with snow",
}
CLIP_SCENE_PROMPTS = {
    "solar_panel": "a photo of solar panels",
    "roof": "a photo of a roof without solar panels",
    "chart": "a diagram, chart or infographic",
    "text": "a screenshot of text",
    "drawing": "a drawing or illustration",
}
CLIP_DISAGREE_MAX = 0.05  # folder-class probability below this and another class on top
CLIP_NOT_PV_MIN = 0.5  # probability of the non-solar-panel prompts above this


def _groups(review: pd.DataFrame, pairs: pd.DataFrame) -> np.ndarray:
    from .duplicates import UnionFind

    uf = UnionFind(review["relpath"].tolist())
    for a, b, v in zip(pairs["a"], pairs["b"], pairs["verdict"], strict=True):
        if v != "different":
            uf.union(a, b)
    return np.array([uf.find(r) for r in review["relpath"]])


def _clip_scores(relpaths: list[str]) -> tuple[np.ndarray, np.ndarray]:
    import open_clip
    import torch

    from ..assets import backbones
    from ..features.backbone import image_to_tensor

    set_offline()
    path = backbones()["clip_vitb16"].local_file
    model, _, _ = open_clip.create_model_and_transforms("ViT-B-16-quickgelu", pretrained=str(path))
    model.eval()
    tok = open_clip.get_tokenizer("ViT-B-16")
    cfg = {
        "input_size": (3, 224, 224),
        "mean": (0.48145466, 0.4578275, 0.40821073),
        "std": (0.26862954, 0.26130258, 0.27577711),
        "interpolation": "bicubic",
    }
    with torch.inference_mode():
        t_cls = model.encode_text(tok([CLIP_CLASS_PROMPTS[c] for c in CLASSES]))
        t_scene = model.encode_text(tok(list(CLIP_SCENE_PROMPTS.values())))
        t_cls = t_cls / t_cls.norm(dim=-1, keepdim=True)
        t_scene = t_scene / t_scene.norm(dim=-1, keepdim=True)
        p_cls, p_scene = [], []
        for i in range(0, len(relpaths), 32):
            batch = [
                image_to_tensor(load_rgb(RAW_IMAGES / r), cfg, "squash")
                for r in relpaths[i : i + 32]
            ]
            f = model.encode_image(torch.stack(batch))
            f = f / f.norm(dim=-1, keepdim=True)
            p_cls.append((100.0 * f @ t_cls.T).softmax(dim=-1).numpy())
            p_scene.append((100.0 * f @ t_scene.T).softmax(dim=-1).numpy())
    return np.concatenate(p_cls), np.concatenate(p_scene)


def _cleanvision(relpaths: list[str]) -> pd.DataFrame:
    from cleanvision import Imagelab

    lab = Imagelab(filepaths=[str(RAW_IMAGES / r) for r in relpaths])
    lab.find_issues(verbose=False)
    issues = lab.issues
    cols = [c for c in issues.columns if c.startswith("is_") and c.endswith("_issue")]
    out = issues[cols].copy()
    out.index = relpaths
    return out


def run_flags(review_csv: Path, pairs_csv: Path, out: Path = RESULTS) -> pd.DataFrame:
    from cleanlab import Datalab
    from cleanlab.filter import find_label_issues
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    seed_everything(MAIN_SEED)
    review = pd.read_csv(review_csv, dtype=str, keep_default_na=False)
    pairs = pd.read_csv(pairs_csv, dtype=str, keep_default_na=False)
    sig = np.load(INTERIM / "s1" / "signals.npz")
    index = {r: k for k, r in enumerate(sig["reps"].tolist())}
    rel = review["relpath"].tolist()
    X = sig["emb"][[index[r] for r in rel], 0, :]  # whole-image ("squash") view
    y = np.array([CLASSES.index(c) for c in review["folder_label"]])
    groups = _groups(review, pairs)

    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=MAIN_SEED)
    model = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000))
    probs = cross_val_predict(model, X, y, groups=groups, cv=cv, method="predict_proba")
    issues = find_label_issues(y, probs, return_indices_ranked_by="self_confidence")
    lab = Datalab(data={"label": y}, label_name="label", verbosity=0)
    lab.find_issues(features=X.astype(np.float64), pred_probs=probs, issue_types={"outlier": {}})
    outlier = lab.get_issues("outlier")["is_outlier_issue"].to_numpy()

    cvis = _cleanvision(rel)
    p_cls, p_scene = _clip_scores(rel)
    not_pv = 1.0 - p_scene[:, list(CLIP_SCENE_PROMPTS).index("solar_panel")]
    own = p_cls[np.arange(len(y)), y]
    top = p_cls.argmax(axis=1)

    df = pd.DataFrame(
        {
            "id": review["id"],
            "relpath": rel,
            "folder_label": review["folder_label"],
            "oof_pred": [CLASSES[k] for k in probs.argmax(axis=1)],
            "oof_p_label": np.round(probs[np.arange(len(y)), y], 4),
            "cleanlab_issue": np.isin(np.arange(len(y)), issues),
            "datalab_outlier": outlier,
            "clip_top": [CLASSES[k] for k in top],
            "clip_p_label": np.round(own, 4),
            "clip_not_pv": np.round(not_pv, 4),
        }
    )
    df["clip_disagree"] = (own < CLIP_DISAGREE_MAX) & (top != y)
    df["clip_not_pv_flag"] = not_pv > CLIP_NOT_PV_MIN
    cv_cols = list(cvis.columns)
    df = df.join(cvis.reset_index(drop=True))
    df["cleanvision_issue"] = df[cv_cols].any(axis=1)
    df["any_flag"] = df[
        [
            "cleanlab_issue",
            "datalab_outlier",
            "cleanvision_issue",
            "clip_disagree",
            "clip_not_pv_flag",
        ]
    ].any(axis=1)
    (out / "data").mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "data" / "review_flags.csv", index=False)
    return df
