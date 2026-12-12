"""S4: our own search for duplicate and near-duplicate pictures across the train/test split.

Independent of S1: none of S1's code or scores is used (S1 used DINOv2, pHash/dHash,
RootSIFT + MAGSAC and EXIF times). Pictures are decoded here with Pillow. Signals:

  clip   CLIP ViT-B/16 (OpenAI weights, the pinned file in models/pretrained): the largest
         cosine between one picture and the other one, its mirror, or one of its 3 x 3 tiles at
         half the side (a crop of the other picture), in both directions
  ncc    normalised cross-correlation of 32 x 32 grey thumbnails (largest with the mirror)
  whash  Hamming distance of 8 x 8 wavelet hashes (smallest with the mirror; lower = closer)
  orb    ORB keypoints + RANSAC homography: the inlier count when the homography is plausible
         (0.05 <= det <= 20) and the inliers cover >= 10 % of the smaller picture (largest with
         the mirror); 0 otherwise

Calibration (docs/audit.md section 4): S1's human `same_photo` verdicts (positives; only the
verdicts are used), our own synthetic edits of 60 development pictures, and S1's `different`
verdicts (negatives). The CLIP model sees every picture, test pictures included, only to find
similar pairs for a human to look at: no class is predicted and no label is used (allowed
on 2026-12-03).

    uv run python audit/duplicates_check.py features   # embeddings, hashes, keypoints
    uv run python audit/duplicates_check.py score      # pair scores: controls, synthetic, all
    uv run python audit/duplicates_check.py select     # calibration and the pairs to review
    uv run python audit/duplicates_check.py sheets     # blind review sheets
    uv run python audit/duplicates_check.py review     # join scratch/s4/dup/verdicts.csv
"""

# ruff: noqa: I001  (_common must be imported first: it pins the math thread pools)
from __future__ import annotations

import _common as C

import io
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageEnhance, ImageFont, ImageOps

os.environ.setdefault("HF_HUB_OFFLINE", "1")
Image.MAX_IMAGE_PIXELS = None  # the dataset's pictures are all small; nothing untrusted here

WORK = C.SCRATCH / "dup"
SEED = 20261215
CLIP_FILE = (
    C.ROOT / "models/pretrained/timm__vit_base_patch16_clip_224.openai/open_clip_model.safetensors"
)
ORB_LONG_SIDE = 640
ORB_FEATURES = 1000
SIGNALS = ["clip", "ncc", "whash", "orb"]
HIGHER_IS_CLOSER = {"clip": True, "ncc": True, "whash": False, "orb": True}
CAP_CROSS, CAP_DEV, STOP_RUN = 600, 150, 48
# Amendment (2026-12-03, after the calibration table and the pair counts, before any pair was
# looked at): rule (a) applies to a signal only when its 90 % threshold passes no more than
# CAP_CROSS cross pairs (only ORB does: 0 pairs; CLIP, NCC and whash pass 17,952-35,745), and
# every pair with at least ORB_LOW plausible ORB inliers is reviewed as well (98 % of S1's
# same_photo pairs; 89 cross and 107 development pairs). See docs/audit.md section 4.
ORB_LOW = 20
EDITS = ["crop40_50", "rotate10", "perspective", "colour", "small_jpeg_q30", "crop_colour"]


# ----------------------------------------------------------------------------- pictures


def load_picture(path: Path) -> Image.Image:
    """Our own decoding: first frame, EXIF orientation, transparency on white, RGB."""
    with Image.open(path) as im:
        im.seek(0)
        im = ImageOps.exif_transpose(im)
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
            im = im.convert("RGBA")
            bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
            im = Image.alpha_composite(bg, im)
        return im.convert("RGB")


def files_table() -> pd.DataFrame:
    """Every raw file with its side of the split: kept pictures by `split`, copies by the side
    of the picture they point to, excluded files on their own."""
    t = C.read_csv(C.RESULTS / "data/images.csv")
    kept = t[t.status == "kept"].set_index("relpath")
    copy_of = dict(zip(t.relpath, t.copy_of, strict=False))
    side, group, rep = [], [], []
    for rel, status, split, gid in zip(t.relpath, t.status, t.split, t.group_id, strict=False):
        if status == "kept":
            side.append(split), group.append(gid), rep.append(rel)
        elif status == "copy":
            target = copy_of[rel]
            while target not in kept.index:  # follow a chain of copies, if any
                target = copy_of[target]
            side.append(kept.loc[target, "split"]), group.append(kept.loc[target, "group_id"])
            rep.append(target)
        else:
            side.append("excluded"), group.append(""), rep.append("")
    t["side"], t["group"], t["rep"] = side, group, rep
    cols = ["relpath", "status", "content_id", "final_label", "side", "group", "rep", "sha256"]
    return pd.DataFrame(t[cols])


def short_id(relpath: str, table: pd.DataFrame | None = None) -> str:
    folder, name = relpath.split("/", 1)
    tag = {
        "Bird-drop": "BD",
        "Clean": "CL",
        "Dusty": "DU",
        "Electrical-damage": "EL",
        "Physical-Damage": "PH",
        "Snow-Covered": "SN",
    }[folder]
    return f"{tag}/{name}"


# ----------------------------------------------------------------------------- synthetic edits


def synthetic_edits(table: pd.DataFrame) -> list[tuple[str, str, Image.Image]]:
    """(original relpath, edit name, edited picture) for 10 development pictures per class."""
    import cv2

    rng = np.random.default_rng(SEED)
    dev = table[(table.status == "kept") & (table.side == "train")]
    out = []
    for cls in C.CLASSES:
        pool = sorted(dev[dev.final_label == cls].relpath)
        for rel in [str(x) for x in rng.choice(np.array(pool), size=10, replace=False)]:
            im = load_picture(C.RAW / rel)
            w, h = im.size

            def crop(frac_lo, frac_hi, src=im, w=w, h=h):
                s = float(np.sqrt(rng.uniform(frac_lo, frac_hi)))
                cw, ch = max(8, int(w * s)), max(8, int(h * s))
                x0 = int(rng.integers(0, w - cw + 1))
                y0 = int(rng.integers(0, h - ch + 1))
                return src.crop((x0, y0, x0 + cw, y0 + ch))

            def colour(src):
                arr = np.asarray(src, dtype=np.float32) * rng.uniform(0.75, 1.25, size=3)
                src = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
                src = ImageEnhance.Brightness(src).enhance(rng.uniform(0.8, 1.2))
                return ImageEnhance.Contrast(src).enhance(rng.uniform(0.8, 1.2))

            angle = float(rng.uniform(3, 10) * rng.choice([-1, 1]))
            rot = im.rotate(
                angle, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=(0, 0, 0)
            )
            d = np.array([[w, h]], np.float32) * rng.uniform(-0.1, 0.1, size=(4, 2)).astype(
                np.float32
            )
            src_pts = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
            dst_pts = np.clip(src_pts + d, 0, [w, h]).astype(np.float32)
            M = cv2.getPerspectiveTransform(src_pts, dst_pts)
            persp = Image.fromarray(cv2.warpPerspective(np.asarray(im), M, (w, h)))
            scale = 160 / min(w, h)
            small = im.resize(
                (max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.LANCZOS
            )
            buf = io.BytesIO()
            small.save(buf, format="JPEG", quality=30)
            jpeg = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
            edits = {
                "crop40_50": crop(0.40, 0.50),
                "rotate10": rot,
                "perspective": persp,
                "colour": colour(im),
                "small_jpeg_q30": jpeg,
                "crop_colour": colour(crop(0.60, 0.70)),
            }
            out += [(rel, name, edits[name]) for name in EDITS]
    return out


# ----------------------------------------------------------------------------- features


def clip_model():
    import timm
    import torch
    from timm.data import resolve_model_data_config

    torch.set_num_threads(2)
    model = timm.create_model(
        "vit_base_patch16_clip_224.openai",
        pretrained=True,
        num_classes=0,
        pretrained_cfg_overlay={"file": str(CLIP_FILE)},
    ).eval()
    cfg = resolve_model_data_config(model)
    return model, np.array(cfg["mean"], np.float32), np.array(cfg["std"], np.float32)


def clip_views(im: Image.Image) -> list[Image.Image]:
    """Whole picture, mirror, and 3 x 3 tiles at half the width and height."""
    w, h = im.size
    tw, th = max(1, w // 2), max(1, h // 2)
    views = [im, ImageOps.mirror(im)]
    for fy in (0.0, 0.25, 0.5):
        for fx in (0.0, 0.25, 0.5):
            x0, y0 = int(fx * w), int(fy * h)
            views.append(im.crop((x0, y0, x0 + tw, y0 + th)))
    return views


def embed(model, mean, std, pictures: list[Image.Image]) -> np.ndarray:
    """(n, 11, d) L2-normalised CLIP features of each picture's 11 views."""
    import torch

    out = []
    for k, im in enumerate(pictures):
        views = [v.resize((224, 224), Image.Resampling.BICUBIC) for v in clip_views(im)]
        x = np.stack([(np.asarray(v, np.float32) / 255.0 - mean) / std for v in views])
        with torch.inference_mode():
            f = model(torch.from_numpy(x).permute(0, 3, 1, 2).contiguous()).numpy()
        out.append(f / np.linalg.norm(f, axis=1, keepdims=True))
        if k % 100 == 0:
            print(f"  clip {k}/{len(pictures)}", flush=True)
    return np.stack(out).astype(np.float32)


def grey32(im: Image.Image) -> np.ndarray:
    """(2, 1024) z-scored 32 x 32 grey thumbnails of the picture and its mirror."""
    g = np.asarray(im.convert("L").resize((32, 32), Image.Resampling.BOX), np.float32)
    out = []
    for a in (g, g[:, ::-1]):
        v = a.ravel() - a.mean()
        out.append(v / (np.linalg.norm(v) + 1e-9))
    return np.stack(out)


def whash_bits(im: Image.Image) -> np.ndarray:
    import imagehash

    return np.stack([imagehash.whash(x).hash.ravel() for x in (im, ImageOps.mirror(im))]).astype(
        bool
    )


def orb_features(im: Image.Image) -> list[tuple]:
    """[(points, descriptors, (w, h)) for the picture and its mirror] at a long side of 640."""
    import cv2

    cv2.setNumThreads(1)
    w, h = im.size
    s = ORB_LONG_SIDE / max(w, h)
    g = im.convert("L").resize(
        (max(8, round(w * s)), max(8, round(h * s))), Image.Resampling.LANCZOS
    )
    orb = cv2.ORB_create(nfeatures=ORB_FEATURES)
    out = []
    for a in (np.asarray(g), np.asarray(ImageOps.mirror(g))):
        kp, desc = orb.detectAndCompute(np.ascontiguousarray(a), None)
        pts = np.float32([k.pt for k in kp]) if kp else np.zeros((0, 2), np.float32)
        out.append((pts, desc, (a.shape[1], a.shape[0])))
    return out


def cmd_features() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    table = files_table()
    table.to_csv(WORK / "files.csv", index=False)
    print(f"{len(table)} files; sides {table.side.value_counts().to_dict()}", flush=True)
    pictures = [load_picture(C.RAW / r) for r in table.relpath]
    synth = synthetic_edits(table)
    synth_pics = [s[2] for s in synth]
    pd.DataFrame([(s[0], s[1]) for s in synth], columns=["original", "edit"]).to_csv(
        WORK / "synthetic.csv", index=False
    )
    model, mean, std = clip_model()
    np.savez(
        WORK / "features.npz",
        clip=embed(model, mean, std, pictures),
        clip_synth=embed(model, mean, std, synth_pics),
        grey=np.stack([grey32(p) for p in pictures]),
        grey_synth=np.stack([grey32(p) for p in synth_pics]),
        whash=np.stack([whash_bits(p) for p in pictures]),
        whash_synth=np.stack([whash_bits(p) for p in synth_pics]),
    )
    orb = {
        "files": [orb_features(p) for p in pictures],
        "synth": [orb_features(p) for p in synth_pics],
    }
    with open(WORK / "orb.pkl", "wb") as f:
        pickle.dump(orb, f)
    print("features written", flush=True)


# ----------------------------------------------------------------------------- pair scores


def clip_pairs(E: np.ndarray, F: np.ndarray, ia: np.ndarray, ib: np.ndarray) -> np.ndarray:
    """CLIP score of pairs (E[ia], F[ib]); E, F are (n, 11, d) view features."""
    a, b = E[ia], F[ib]
    full = np.einsum("nd,nd->n", a[:, 0], b[:, 0])
    mirror = np.einsum("nd,nd->n", a[:, 0], b[:, 1])
    a_in_b = np.einsum("nd,ntd->nt", a[:, 0], b[:, 2:]).max(axis=1)  # a is a crop of b
    b_in_a = np.einsum("nd,ntd->nt", b[:, 0], a[:, 2:]).max(axis=1)
    return np.max(np.stack([full, mirror, a_in_b, b_in_a]), axis=0)


def ncc_pairs(G: np.ndarray, H: np.ndarray, ia, ib) -> np.ndarray:
    return np.maximum(
        np.einsum("nd,nd->n", G[ia, 0], H[ib, 0]), np.einsum("nd,nd->n", G[ia, 0], H[ib, 1])
    )


def whash_pairs(W: np.ndarray, V: np.ndarray, ia, ib) -> np.ndarray:
    return np.minimum(
        (W[ia, 0] != V[ib, 0]).sum(axis=1), (W[ia, 0] != V[ib, 1]).sum(axis=1)
    ).astype(np.int64)


_ORB = None


def _orb_init(path: str) -> None:
    global _ORB
    import cv2

    cv2.setNumThreads(1)
    with open(path, "rb") as f:
        _ORB = pickle.load(f)


def _orb_one(fa, fb) -> int:
    import cv2

    (pa, da, sa), (pb, db, sb) = fa, fb
    if da is None or db is None or len(da) < 8 or len(db) < 8:
        return 0
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    good = [
        p[0]
        for p in bf.knnMatch(da, db, k=2)
        if len(p) == 2 and p[0].distance < 0.8 * p[1].distance
    ]
    if len(good) < 8:
        return 0
    src = pa[[m.queryIdx for m in good]]
    dst = pb[[m.trainIdx for m in good]]
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
    if H is None or mask is None:
        return 0
    inl = mask.ravel().astype(bool)
    det = float(H[0, 0] * H[1, 1] - H[0, 1] * H[1, 0])
    if not 0.05 <= det <= 20 or inl.sum() < 4:
        return 0
    pts, (w, h) = (src[inl], sa) if sa[0] * sa[1] <= sb[0] * sb[1] else (dst[inl], sb)
    cover = cv2.contourArea(cv2.convexHull(pts.astype(np.float32))) / float(w * h)
    return int(inl.sum()) if cover >= 0.10 else 0


def _orb_chunk(job) -> np.ndarray:
    kind_a, kind_b, ia, ib = job
    A, B = _ORB[kind_a], _ORB[kind_b]
    return np.array(
        [
            max(_orb_one(A[i][0], B[j][0]), _orb_one(A[i][0], B[j][1]))
            for i, j in zip(ia, ib, strict=False)
        ],
        np.int64,
    )


def orb_pairs(
    kind_a: str, kind_b: str, ia: np.ndarray, ib: np.ndarray, workers: int = 3
) -> np.ndarray:
    import multiprocessing as mp

    if len(ia) == 0:
        return np.zeros(0, np.int64)
    n = max(1, len(ia) // 2000)
    jobs = [
        (kind_a, kind_b, a, b)
        for a, b in zip(np.array_split(ia, n), np.array_split(ib, n), strict=False)
    ]
    ctx = mp.get_context("spawn")
    out = []
    with ctx.Pool(workers, initializer=_orb_init, initargs=(str(WORK / "orb.pkl"),)) as pool:
        for k, r in enumerate(pool.imap(_orb_chunk, jobs)):
            out.append(r)
            if k % 10 == 0:
                print(f"  orb {kind_a}-{kind_b}: chunk {k + 1}/{len(jobs)}", flush=True)
    return np.concatenate(out)


def score_pairs(f, ia, ib, synth: bool = False, workers: int = 3) -> pd.DataFrame:
    """Scores of pairs of file indices (ia, ib); with ``synth`` ia indexes synthetic edits."""
    E = f["clip_synth"] if synth else f["clip"]
    G = f["grey_synth"] if synth else f["grey"]
    W = f["whash_synth"] if synth else f["whash"]
    return pd.DataFrame(
        {
            "clip": clip_pairs(E, f["clip"], ia, ib),
            "ncc": ncc_pairs(G, f["grey"], ia, ib),
            "whash": whash_pairs(W, f["whash"], ia, ib),
            "orb": orb_pairs("synth" if synth else "files", "files", ia, ib, workers),
        }
    )


def cmd_score() -> None:
    f = dict(np.load(WORK / "features.npz"))
    files = pd.read_csv(WORK / "files.csv", dtype=str, keep_default_na=False)
    idx = {r: k for k, r in enumerate(files.relpath)}
    # controls: every pair S1's reviewers judged (verdicts only)
    pr = C.read_csv(C.ROOT / "configs/data/pair_review.csv")
    pr = pr[pr.a.isin(idx) & pr.b.isin(idx)].reset_index(drop=True)
    ia = pr.a.map(idx).to_numpy()
    ib = pr.b.map(idx).to_numpy()
    ctrl = pd.concat([pr[["a", "b", "verdict"]], score_pairs(f, ia, ib)], axis=1)
    ctrl.to_csv(WORK / "scores_controls.csv", index=False)
    print(f"controls scored: {len(ctrl)}", flush=True)
    # synthetic edits against their own originals
    syn = pd.read_csv(WORK / "synthetic.csv", dtype=str)
    s_ia = np.arange(len(syn))
    s_ib = syn.original.map(idx).to_numpy()
    sscore = pd.concat([syn, score_pairs(f, s_ia, s_ib, synth=True)], axis=1)
    sscore.to_csv(WORK / "scores_synthetic.csv", index=False)
    print(f"synthetic scored: {len(sscore)}", flush=True)
    # every train-side x test-side pair, and every development pair across groups
    tr = np.flatnonzero(files.side == "train")
    te = np.flatnonzero(files.side == "test")
    a, b = np.meshgrid(tr, te, indexing="ij")
    cross = pd.DataFrame({"a": a.ravel(), "b": b.ravel()})
    cross = pd.concat([cross, score_pairs(f, cross.a.to_numpy(), cross.b.to_numpy())], axis=1)
    cross.to_parquet(WORK / "scores_cross.parquet")
    print(f"cross pairs scored: {len(cross)}", flush=True)
    dev = np.flatnonzero((files.side == "train") & (files.status == "kept"))
    i, j = np.triu_indices(len(dev), k=1)
    dd = pd.DataFrame({"a": dev[i], "b": dev[j]})
    grp = files.group.to_numpy()
    dd = dd[grp[dd.a] != grp[dd.b]].reset_index(drop=True)
    dd = pd.concat([dd, score_pairs(f, dd.a.to_numpy(), dd.b.to_numpy())], axis=1)
    dd.to_parquet(WORK / "scores_dev.parquet")
    print(f"development pairs across groups scored: {len(dd)}", flush=True)


# ----------------------------------------------------------------------------- selection


def passes(df: pd.DataFrame, sig: str, thr: float) -> pd.Series:
    return df[sig] >= thr if HIGHER_IS_CLOSER[sig] else df[sig] <= thr


def _rank_among_reps(score: np.ndarray, rep: np.ndarray, target: int, skip: set) -> int:
    """Rank (1 = nearest) of ``target`` among one picture per other representative."""
    d = pd.DataFrame({"rep": rep, "s": score})
    comp = d[~d.rep.isin(skip)].sort_values("s", ascending=False).drop_duplicates("rep")
    return 1 + int((comp.s > score[target]).sum())


def rule_recall(files, ctrl, syn, cross) -> pd.DataFrame:
    """Share of known positive pairs each review rule would put in front of the reviewer:
    ORB >= ORB_LOW, rule (c) (the pair is among the two nearest representatives by CLIP, in
    either direction) and the first STOP_RUN pairs of each signal's ranking of the cross pairs
    (the start of rule (b)); S1's positive pairs and our synthetic edits."""
    f = np.load(WORK / "features.npz")
    E, ES = f["clip"], f["clip_synth"]
    rep = files.rep.to_numpy()
    idx = {r: i for i, r in enumerate(files.relpath)}
    n = len(files)
    t48 = {
        s: cross[s].nlargest(STOP_RUN).min()
        if HIGHER_IS_CLOSER[s]
        else cross[s].nsmallest(STOP_RUN).max()
        for s in SIGNALS
    }

    def in_b(d):
        m = np.zeros(len(d), bool)
        for s in SIGNALS:
            m |= passes(d, s, t48[s]).to_numpy()
        return m

    def top2_pair(a, b):
        for x, y in ((a, b), (b, a)):
            i, j = idx[x], idx[y]
            score = clip_pairs(E, E, np.full(n, i), np.arange(n))
            if _rank_among_reps(score, rep, j, {rep[i], rep[j]}) <= 2:
                return True
        return False

    rows = []
    for verdict in ("same_photo", "same_scene", "unsure"):
        sub = ctrl[ctrl.verdict == verdict].reset_index(drop=True)
        orb = (sub.orb >= ORB_LOW).to_numpy()
        c2 = np.array([top2_pair(a, b) for a, b in zip(sub.a, sub.b, strict=True)])
        b = in_b(sub)
        rows.append(
            {
                "positives": f"S1 {verdict}",
                "n": len(sub),
                "orb_low": orb.mean(),
                "c_top2": c2.mean(),
                "b_first": b.mean(),
                "union": (orb | c2 | b).mean(),
            }
        )
    sub = syn.reset_index(drop=True)
    orb = (sub.orb >= ORB_LOW).to_numpy()
    b = in_b(sub)
    c2 = np.array(
        [
            _rank_among_reps(
                clip_pairs(ES, E, np.full(n, k), np.arange(n)), rep, idx[o], {rep[idx[o]]}
            )
            <= 2
            for k, o in enumerate(sub.original)
        ]
    )
    for name, m in [("synthetic, all", np.ones(len(sub), bool))] + [
        (f"synthetic, {e}", (sub.edit == e).to_numpy()) for e in EDITS
    ]:
        rows.append(
            {
                "positives": name,
                "n": int(m.sum()),
                "orb_low": orb[m].mean(),
                "c_top2": c2[m].mean(),
                "b_first": b[m].mean(),
                "union": (orb | c2 | b)[m].mean(),
            }
        )
    out = pd.DataFrame(rows)
    print(out.round(3).to_string())
    return out


def cmd_select() -> None:
    files = pd.read_csv(WORK / "files.csv", dtype=str, keep_default_na=False)
    ctrl = pd.read_csv(WORK / "scores_controls.csv", dtype={"a": str, "b": str})
    syn = pd.read_csv(WORK / "scores_synthetic.csv")
    cross = pd.read_parquet(WORK / "scores_cross.parquet")
    dd = pd.read_parquet(WORK / "scores_dev.parquet")
    pos = ctrl[ctrl.verdict == "same_photo"]
    neg = ctrl[ctrl.verdict == "different"]
    rows, thr = [], {}
    for sig in SIGNALS:
        q = pos[sig].quantile(0.10 if HIGHER_IS_CLOSER[sig] else 0.90, interpolation="lower")
        # a signal that cannot catch 90 % of S1's same_photo pairs with a non-trivial value has
        # no threshold: (a) does not apply to it (it still ranks pairs for (b))
        usable = bool(q > 0) if sig == "orb" else True
        thr[sig] = float(q) if usable else None
        row = {"signal": sig, "threshold_90pct_same_photo": q, "usable_for_a": usable}
        if usable:
            row["recall_same_photo"] = passes(pos, sig, q).mean()
            row["recall_same_scene"] = passes(ctrl[ctrl.verdict == "same_scene"], sig, q).mean()
            row["false_rate_s1_different"] = passes(neg, sig, q).mean()
            row["cross_pairs_passing"] = int(passes(cross, sig, q).sum())
            row["dev_pairs_passing"] = int(passes(dd, sig, q).sum())
            for e in EDITS:
                row[f"recall_{e}"] = passes(syn[syn.edit == e], sig, q).mean()
        rows.append(row)
    # (a) only where it can be reviewed in full (amendment, see ORB_LOW)
    for row in rows:
        sig = row["signal"]
        if thr[sig] is not None and row["cross_pairs_passing"] > CAP_CROSS:
            thr[sig] = None
            row["usable_for_a"] = False
    usable = [s for s in SIGNALS if thr[s] is not None]
    any_pos = np.zeros(len(pos), bool)
    any_syn = np.zeros(len(syn), bool)
    for s in usable:
        any_pos |= passes(pos, s, thr[s]).to_numpy()
        any_syn |= passes(syn, s, thr[s]).to_numpy()
    row = {"signal": "any", "recall_same_photo": any_pos.mean()}
    for e in EDITS:
        row[f"recall_{e}"] = any_syn[(syn.edit == e).to_numpy()].mean()
    rows.append(row)
    calib = pd.DataFrame(rows)
    C.AUDIT.mkdir(parents=True, exist_ok=True)
    rule_recall(files, ctrl, syn, cross).to_csv(
        C.AUDIT / "duplicate_rule_recall.csv", index=False, float_format="%.4g"
    )
    calib.to_csv(C.AUDIT / "duplicate_calibration.csv", index=False, float_format="%.6g")
    print(calib.to_string())

    # cross pairs: (a) thresholds, (c) two nearest train representatives of each test picture,
    # (b) the head of each signal's ranking (extended later while non-`different` verdicts appear)
    cross["reason"] = ""
    for s in usable:
        cross.loc[passes(cross, s, thr[s]), "reason"] += f"a:{s};"
    cross.loc[cross.orb >= ORB_LOW, "reason"] += "a2:orb;"
    kept_test = set(np.flatnonzero((files.side == "test") & (files.status == "kept")))
    rep = files.rep.to_numpy()
    c = cross[cross.b.isin(kept_test)].copy()
    c["rep_a"] = rep[c.a]
    best = c.sort_values("clip", ascending=False).drop_duplicates(["b", "rep_a"])
    top2 = best.groupby("b", sort=False).head(2)
    cross.loc[top2.index, "reason"] += "c:clip_top2;"
    extend = (
        json.loads((WORK / "extend.json").read_text()) if (WORK / "extend.json").exists() else {}
    )
    for s in SIGNALS:
        depth = int(extend.get(s, STOP_RUN))
        order = cross.sort_values(s, ascending=not HIGHER_IS_CLOSER[s]).head(depth)
        cross.loc[order.index, "reason"] += f"b:{s};"
        cross.loc[order.index, f"rank_{s}"] = np.arange(1, len(order) + 1)
    sel = cross[cross.reason != ""].copy()
    must = sel.reason.str.contains("a:|a2:|c:")
    n_must = int(must.sum())
    if len(sel) > CAP_CROSS:
        sel = pd.concat([sel[must], sel[~must].head(max(0, CAP_CROSS - n_must))])
    sel["set"] = "cross"
    # development pairs across groups: (a), then each picture's nearest neighbour by CLIP
    dd["reason"] = ""
    for s in usable:
        dd.loc[passes(dd, s, thr[s]), "reason"] += f"a:{s};"
    dd.loc[dd.orb >= ORB_LOW, "reason"] += "a2:orb;"
    long = pd.concat(
        [dd.rename(columns={"a": "x", "b": "y"}), dd.rename(columns={"b": "x", "a": "y"})]
    )
    nn = long.sort_values("clip", ascending=False).drop_duplicates("x")
    nn = nn.sort_values("clip", ascending=False)
    keyed = dd.set_index(["a", "b"])
    for x, y in zip(nn.x, nn.y, strict=False):
        k = (min(x, y), max(x, y))
        if k in keyed.index:
            keyed.loc[k, "reason"] += "nn;" if "nn;" not in keyed.loc[k, "reason"] else ""
    dd = keyed.reset_index()
    dsel = dd[dd.reason.str.contains("a:|a2:")]
    rest = dd[(dd.reason == "nn;")].sort_values("clip", ascending=False)
    dsel = pd.concat([dsel, rest.head(max(0, CAP_DEV - len(dsel)))])
    dsel["set"] = "dev"
    both = pd.concat([sel, dsel], ignore_index=True)
    both["file_a"] = files.relpath.to_numpy()[both.a]
    both["file_b"] = files.relpath.to_numpy()[both.b]
    both["side_a"] = files.side.to_numpy()[both.a]
    both["side_b"] = files.side.to_numpy()[both.b]
    # blind order: shuffled with a fixed seed so the place on a sheet does not reveal the rank
    rng = np.random.default_rng(SEED)
    both = both.iloc[rng.permutation(len(both))].reset_index(drop=True)
    both.insert(0, "pair_id", [f"P{k + 1:04d}" for k in range(len(both))])
    cols = ["pair_id", "set", "file_a", "file_b", "side_a", "side_b", "reason", *SIGNALS]
    cols += [f"rank_{s}" for s in SIGNALS]
    both[cols].to_csv(C.AUDIT / "duplicate_candidates.csv", index=False, float_format="%.6g")
    print(
        f"selected: cross {len(sel)} (must-review {n_must}), development {len(dsel)}; "
        f"written {C.AUDIT / 'duplicate_candidates.csv'}"
    )


# ----------------------------------------------------------------------------- sheets


def _font(size: int):
    for p in ("/System/Library/Fonts/Supplemental/Arial.ttf", "/Library/Fonts/Arial.ttf"):
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def cmd_sheets(
    ids: list[str] | None = None, box: int = 300, per_sheet: int = 12, tag: str = "dup_pairs"
) -> None:
    cand = pd.read_csv(C.AUDIT / "duplicate_candidates.csv", dtype=str, keep_default_na=False)
    if ids:
        cand = cand[cand.pair_id.isin(ids)]
    C.FIGURES.mkdir(parents=True, exist_ok=True)
    font = _font(15)
    cols, rows_per = 2, per_sheet // 2
    cell_w, cell_h = 2 * box + 30, box + 28
    pages = [cand.iloc[k : k + per_sheet] for k in range(0, len(cand), per_sheet)]
    for n, page in enumerate(pages, 1):
        sheet = Image.new("RGB", (cols * cell_w + 20, rows_per * cell_h + 10), "white")
        draw = ImageDraw.Draw(sheet)
        for k, r in enumerate(page.itertuples()):
            x0 = 10 + (k % cols) * cell_w
            y0 = 5 + (k // cols) * cell_h
            for m, rel in enumerate((r.file_a, r.file_b)):
                im = load_picture(C.RAW / rel)
                im.thumbnail((box, box), Image.Resampling.LANCZOS)
                sheet.paste(im, (x0 + m * (box + 10), y0 + 24))
            draw.text(
                (x0, y0 + 2),
                f"{r.pair_id}  {short_id(r.file_a)}  |  {short_id(r.file_b)}",
                fill="black",
                font=font,
            )
        path = C.FIGURES / f"{tag}_{n:02d}.png"
        sheet.save(path)
    print(f"{len(pages)} sheets of {len(cand)} pairs -> {C.FIGURES}/{tag}_*.png")


# ----------------------------------------------------------------------------- review


def cmd_review() -> None:
    """Join the verdicts (scratch/s4/dup/verdicts.csv: pair_id, verdict, note; every pair on the
    sheets was looked at, pairs not listed were judged `different`) and compare with S1."""
    cand = pd.read_csv(C.AUDIT / "duplicate_candidates.csv", dtype=str, keep_default_na=False)
    v = pd.read_csv(WORK / "verdicts.csv", dtype=str, keep_default_na=False)
    bad = set(v.verdict) - {"same_photo", "same_scene", "unsure", "different"}
    assert not bad, bad
    assert set(v.pair_id) <= set(cand.pair_id), set(v.pair_id) - set(cand.pair_id)
    out = cand.merge(v, on="pair_id", how="left")
    out["verdict"] = out.verdict.replace("", np.nan).fillna("different")
    out["note"] = out.note.fillna("")
    pr = C.read_csv(C.ROOT / "configs/data/pair_review.csv")
    s1 = {frozenset((a, b)): ver for a, b, ver in zip(pr.a, pr.b, pr.verdict, strict=False)}
    out["s1_verdict"] = [
        s1.get(frozenset((a, b)), "") for a, b in zip(out.file_a, out.file_b, strict=False)
    ]
    out.to_csv(C.AUDIT / "duplicate_review.csv", index=False)
    summ = out.groupby(["set", "verdict"]).size().rename("pairs").reset_index()
    seen = out[out.s1_verdict != ""]
    agree = (seen.verdict == seen.s1_verdict).mean() if len(seen) else float("nan")
    print(summ.to_string())
    print(f"pairs S1 also judged: {len(seen)}, agreement {agree:.3f}")
    print(out[(out.set == "cross") & (out.verdict != "different")].to_string())


if __name__ == "__main__":
    step = sys.argv[1]
    {"features": cmd_features, "score": cmd_score, "select": cmd_select, "review": cmd_review}.get(
        step, lambda: None
    )()
    if step == "sheets":
        cmd_sheets(sys.argv[2:] or None)
