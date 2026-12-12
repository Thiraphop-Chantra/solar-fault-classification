"""Where the feature models look (S3, Task 5): occlusion maps for S2's MLP on its DINOv3 features,
out of fold, so the feature models get the same shortcut check as the CNN's Grad-CAM.

For each picture the MLP refitted on the repeat-0 training fold that excludes it scores the
picture as the prediction path sees it (the frozen spec's view and flip averaging), then again
with each cell of an 8 × 8 grid filled with the normalised mean (0); the map is the drop in the
probability of the predicted class (and of the true class). Results go to
``<out>/explain/mlp_occlusion.npz`` and sheets to ``<out>/figures/explain/``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .paths import CLASSES

GRID = 8
GROUPS = ("closeup", "source", "annotation", "text", "snow_scene")


def fold_models(dev, repeat: int = 0, alg: str = "mlp") -> dict[int, object]:
    """The frozen S2 config refitted on each training fold of one repeat (cached features)."""
    from .classical import freeze as frz
    from .classical.factory import ClassicalTrainer
    from .classical.run import extract
    from .features.catalog import CACHE_DIR, FeatureSpec

    entry = frz.resolve(frz.read_frozen(), alg)
    spec = FeatureSpec.from_dict(entry["feature"])
    X = extract([spec], dev, CACHE_DIR)[spec.key]
    cfg = {k: v for k, v in entry["config"].items() if k != "feature"}
    out = {}
    for f in np.unique(dev.folds[repeat]):
        tr = np.flatnonzero(dev.folds[repeat] != f)
        out[int(f)] = ClassicalTrainer(cfg, 20261215).fit(X[tr], dev.labels[tr], dev.groups[tr])
    return out


def _features(backbone, spec, x):
    import torch

    from .features.backbone import embed_one, pool

    batch = torch.stack([x, torch.flip(x, dims=[2])]) if spec.flip else x[None]
    v = pool(embed_one(backbone, batch), spec.pooling)
    return (v.mean(axis=0) if spec.flip else v[0])[None]


def occlusion_maps(model, backbone, cfg, spec, img, targets) -> np.ndarray:
    """(targets × GRID × GRID) drops in probability when each grid cell is masked."""
    from .features.backbone import image_to_tensor

    cfg = dict(cfg, input_size=(3, spec.img_size, spec.img_size))
    x = image_to_tensor(img, cfg, spec.view)
    base = model.predict_proba(_features(backbone, spec, x))[0]
    side = spec.img_size // GRID
    out = np.zeros((len(targets), GRID, GRID))
    for i in range(GRID):
        for j in range(GRID):
            xm = x.clone()
            xm[:, i * side : (i + 1) * side, j * side : (j + 1) * side] = 0.0
            p = model.predict_proba(_features(backbone, spec, xm))[0]
            for t, c in enumerate(targets):
                out[t, i, j] = base[c] - p[c]
    return out


def run_occlusion(out: Path, data_dir: Path, per_class: int = 2) -> Path:
    import torch

    from .classical import freeze as frz
    from .classical.data import load_dev
    from .cnn.gallery import build_gallery
    from .data.image_io import load_rgb
    from .features.backbone import image_to_tensor, load_backbone
    from .features.catalog import FeatureSpec
    from .runtime import DEFAULT_THREADS

    torch.set_num_threads(DEFAULT_THREADS)
    dev = load_dev(Path(data_dir))
    gallery = build_gallery(Path(data_dir))
    pick = gallery[gallery["groups"].str.split(";").apply(lambda gs: any(g in GROUPS for g in gs))]
    extra = gallery[gallery["groups"].str.contains("per_class")].groupby("label").head(per_class)
    pick = pd.concat([pick, extra]).drop_duplicates("relpath")
    spec = FeatureSpec.from_dict(frz.resolve(frz.read_frozen(), "mlp")["feature"])
    backbone, cfg = load_backbone(spec.backbone, spec.img_size)
    models = fold_models(dev, 0)
    pos = {r: i for i, r in enumerate(dev.relpaths)}
    rows, maps = [], []
    for r in pick.itertuples():
        i = pos[r.relpath]
        model = models[int(dev.folds[0][i])]
        img = load_rgb(dev.items["path"].iloc[i])
        x = image_to_tensor(img, dict(cfg, input_size=(3, spec.img_size, spec.img_size)), spec.view)
        p = model.predict_proba(_features(backbone, spec, x))[0]
        pred, true = int(p.argmax()), int(dev.labels[i])
        maps.append(occlusion_maps(model, backbone, cfg, spec, img, [pred, true]))
        rows.append(
            {
                "relpath": r.relpath,
                "content_id": r.content_id,
                "groups": r.groups,
                "label": CLASSES[true],
                "pred": CLASSES[pred],
                "p_pred": float(p[pred]),
            }
        )
        print(f"occlusion {len(rows)}/{len(pick)} {r.content_id}", flush=True)
    edir = Path(out) / "explain"
    edir.mkdir(parents=True, exist_ok=True)
    np.savez(
        edir / "mlp_occlusion.npz",
        maps=np.stack(maps),
        relpaths=np.array([r["relpath"] for r in rows]),
    )
    pd.DataFrame(rows).to_csv(edir / "mlp_occlusion.csv", index=False)
    return edir


def summarize(out: Path) -> pd.DataFrame:
    """Per picture, from the saved maps: the largest and smallest drop of p(predicted class) over
    the grid and how many cells move it by 0.02 or more (D38). Written next to the maps."""
    edir = Path(out) / "explain"
    z = np.load(edir / "mlp_occlusion.npz")
    table = pd.read_csv(edir / "mlp_occlusion.csv", keep_default_na=False)
    if list(z["relpaths"]) != table["relpath"].tolist():
        raise ValueError("the occlusion maps and their table list different pictures")
    drops = np.asarray(z["maps"])[:, 0].reshape(len(table), -1)
    table = table.assign(
        max_drop=drops.max(axis=1),
        min_drop=drops.min(axis=1),
        **{"cells_ge_0.02": (drops >= 0.02).sum(axis=1)},
    )
    table.to_csv(edir / "mlp_occlusion_summary.csv", index=False)
    return table
