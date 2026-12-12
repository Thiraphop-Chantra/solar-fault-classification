"""Grad-CAM maps of the fine-tuned CNN (Selvaraju et al. 2017; decision D30).

The fold runner calls :func:`gradcam_maps` for the gallery images in each validation fold, so
every map comes from a model that never trained on that image. Maps are taken at the family's
last convolutional stage (``model.cam_layer``), normalised to [0, 1] per map by the library, and
stored at 56 × 56 (float16); figures resize them onto the picture.
"""

from __future__ import annotations

import numpy as np

from .model import cam_layer
from .transforms import eval_tensor

CAM_SIDE = 56


def _resize(m: np.ndarray, side: int) -> np.ndarray:
    import torch
    import torch.nn.functional as F

    t = torch.from_numpy(np.ascontiguousarray(m, dtype=np.float32))[None, None]
    out = F.interpolate(t, size=(side, side), mode="bilinear", align_corners=False)[0, 0]
    return np.clip(out.numpy(), 0.0, 1.0)


def gradcam_maps(
    model, backbone: str, img, size: int, data_cfg: dict, views, targets, side=CAM_SIDE
):
    """(views × targets × side × side) float16 Grad-CAM maps of one image."""
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

    model.eval()
    out = np.zeros((len(views), len(targets), side, side), dtype=np.float16)
    with GradCAM(model=model, target_layers=[cam_layer(model, backbone)]) as cam:
        for i, view in enumerate(views):
            x = eval_tensor(img, size, data_cfg, view)[None]
            for j, target in enumerate(targets):
                # the library annotates targets as Modules; its own target classes are callables
                tgt = [ClassifierOutputTarget(int(target))]
                grey = cam(input_tensor=x, targets=tgt)[0]  # pyright: ignore[reportArgumentType]
                out[i, j] = _resize(grey, side).astype(np.float16)
    model.zero_grad(set_to_none=True)
    return out


def randomised_copy(model, backbone: str, seed: int = 0):
    """A copy whose classifier and last stage are re-initialised (Adebayo et al. 2018)."""
    import copy

    import torch

    rnd = copy.deepcopy(model)
    gen = torch.Generator().manual_seed(seed)
    for module in (rnd.get_classifier(), cam_layer(rnd, backbone)):
        for p in module.parameters():
            with torch.no_grad():
                p.copy_(torch.randn(p.shape, generator=gen) * p.detach().std().clamp(min=1e-3))
    return rnd.eval()


def sanity_check(model, backbone: str, images, size: int, data_cfg: dict, view) -> list[float]:
    """Spearman correlation, per image, between the Grad-CAM map of the trained model and that of
    the randomised copy (for the trained model's predicted class). Low values mean the maps
    depend on what the model learned."""
    import torch
    from scipy.stats import spearmanr

    rnd = randomised_copy(model, backbone)
    out = []
    for img in images:
        with torch.inference_mode():
            pred = int(model(eval_tensor(img, size, data_cfg, view)[None]).argmax())
        a = gradcam_maps(model, backbone, img, size, data_cfg, [view], [pred])[0, 0].astype(float)
        b = gradcam_maps(rnd, backbone, img, size, data_cfg, [view], [pred])[0, 0].astype(float)
        rho = spearmanr(a.ravel(), b.ravel()).statistic
        out.append(float(0.0 if np.isnan(rho) else rho))
    return out
