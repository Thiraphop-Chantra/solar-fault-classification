"""S1 audit: inventory, exact copies, near-duplicate candidates and their calibration.

Run by ``solar-fault audit-data``. Writes small CSVs to ``<out>/data`` (committed) and caches
(thumbnails, embeddings, similarity matrices) to ``data/interim/s1``. Nothing here decides
anything: the outputs list what a person reviews (decision D13/D14).

Every signal is computed on the image as ``load_rgb`` returns it, downscaled to at most
1024 px ("working copy"); synthetic edits for calibration are made from the same working copy.
"""

from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from ..paths import INTERIM, RAW_IMAGES, RESULTS
from ..runtime import MAIN_SEED, seed_everything
from .duplicates import exact_groups, image_hashes, phash_distance, sift_features, sift_match
from .duplicates import synthetic_edits as make_edits
from .image_io import load_rgb
from .inventory import build_inventory

CACHE = INTERIM / "s1"
WORKING_SIDE = 1024
EMBED_KEY, EMBED_SIZE = "dinov2_vits14", 224
VIEW_NAMES = (
    "squash",
    "squash_m",
    "centre",
    "centre_m",
    "crop_tl",
    "crop_tr",
    "crop_bl",
    "crop_br",
    "crop_c",
)
CROP_FRACTION = 0.6
# Candidate rules (what gets a SIFT check and a place in the review lists)
K_GLOBAL, K_CROP, PHASH_MAX, GLOBAL_MIN, CAP_PER_IMAGE = 10, 5, 12, 0.90, 30
EXIF_WINDOW_S = 30 * 60


def working_copy(img: Image.Image) -> Image.Image:
    img = img.convert("RGB")
    if max(img.size) > WORKING_SIDE:
        img = img.copy()
        img.thumbnail((WORKING_SIDE, WORKING_SIDE), Image.Resampling.LANCZOS)
    return img


def view_images(img: Image.Image) -> list[tuple[Image.Image, str]]:
    """The nine views in VIEW_NAMES order: whole image and centre view, each also mirrored, and
    five crops covering 60 % of each side (four corners and centre)."""
    mirror = ImageOps.mirror(img)
    w, h = img.size
    cw, ch = max(1, round(w * CROP_FRACTION)), max(1, round(h * CROP_FRACTION))
    offsets = [(0, 0), (w - cw, 0), (0, h - ch), (w - cw, h - ch), ((w - cw) // 2, (h - ch) // 2)]
    crops = [img.crop((x, y, x + cw, y + ch)) for x, y in offsets]
    return [(img, "squash"), (mirror, "squash"), (img, "centre"), (mirror, "centre")] + [
        (c, "squash") for c in crops
    ]


class Embedder:
    """DINOv2 ViT-S/14 at 224 px on the nine views of each image."""

    def __init__(self) -> None:
        from ..features.backbone import load_backbone

        self.model, self.cfg = load_backbone(EMBED_KEY, EMBED_SIZE)

    def views(self, imgs: list[Image.Image]) -> np.ndarray:
        from ..features.backbone import embed_tensors, image_to_tensor

        tensors = [
            image_to_tensor(v, self.cfg, mode) for img in imgs for v, mode in view_images(img)
        ]
        return embed_tensors(self.model, tensors).reshape(len(imgs), len(VIEW_NAMES), -1)


def _v(name: str) -> int:
    return VIEW_NAMES.index(name)


def direct_sim(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Best cosine of the unmirrored whole-image and centre views."""
    sq, ce = _v("squash"), _v("centre")
    return np.maximum(a[:, sq] @ b[:, sq].T, a[:, ce] @ b[:, ce].T)


def mirror_sim(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Best cosine when one of the two pictures is mirrored."""
    sq, sqm, ce, cem = _v("squash"), _v("squash_m"), _v("centre"), _v("centre_m")
    return np.maximum.reduce(
        [
            a[:, sqm] @ b[:, sq].T,
            a[:, sq] @ b[:, sqm].T,
            a[:, cem] @ b[:, ce].T,
            a[:, ce] @ b[:, cem].T,
        ]
    )


def crop_sim(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Best cosine between a 60 % crop of one picture and the whole of the other (both ways)."""
    sq = _v("squash")
    crops = [_v(n) for n in VIEW_NAMES if n.startswith("crop")]
    ab = np.maximum.reduce([a[:, c] @ b[:, sq].T for c in crops])
    ba = np.maximum.reduce([b[:, c] @ a[:, sq].T for c in crops]).T
    return np.maximum(ab, ba)


def _phash_matrix(hashes: list[dict[str, int]]) -> np.ndarray:
    ph = np.array([h["phash"] for h in hashes], dtype=np.uint64)
    phm = np.array([h["phash_mirror"] for h in hashes], dtype=np.uint64)
    d = np.minimum(
        np.bitwise_count(ph[:, None] ^ ph[None, :]), np.bitwise_count(phm[:, None] ^ ph[None, :])
    )
    return np.minimum(d, d.T).astype(np.uint8)


def _dhash_matrix(hashes: list[dict[str, int]]) -> np.ndarray:
    dh = np.array([h["dhash"] for h in hashes], dtype=np.uint64)
    return np.bitwise_count(dh[:, None] ^ dh[None, :]).astype(np.uint8)


def _ranks(sim: np.ndarray) -> np.ndarray:
    """rank[i, j] = position of j among i's neighbours by similarity (1 = most similar)."""
    order = np.argsort(-sim, axis=1, kind="stable")
    rank = np.empty_like(order)
    rows = np.arange(sim.shape[0])[:, None]
    rank[rows, order] = np.arange(1, sim.shape[1] + 1)
    return rank


def _exif_seconds(text: str) -> float | None:
    try:
        return datetime.strptime(text.strip(), "%Y:%m:%d %H:%M:%S").timestamp()
    except ValueError, AttributeError:
        return None


def run_audit(out: Path = RESULTS, cache: Path = CACHE, n_calibration: int = 60) -> dict:
    """Inventory, exact groups, candidate pairs with all signals, calibration on synthetic edits."""
    seed_everything(MAIN_SEED)
    t0 = time.perf_counter()
    data_dir = out / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    (cache / "thumbs").mkdir(parents=True, exist_ok=True)

    # 1. inventory and exact copies (bytes or decoded pixels)
    inv = build_inventory(RAW_IMAGES)
    inv.to_csv(data_dir / "inventory.csv", index=False)
    groups = exact_groups(inv)
    key_of = {m: g[0] for g in groups for m in g}
    sha = dict(zip(inv["relpath"], inv["sha256"], strict=True))
    ex = inv[["relpath", "folder_label", "sha256", "pixel_sha256"]].copy()
    ex["exact_group"] = ex["relpath"].map(key_of)
    ex["group_size"] = ex["exact_group"].map(ex["exact_group"].value_counts())
    ex["same_bytes_as_key"] = [sha[r] == sha[key_of[r]] for r in ex["relpath"]]
    ex[ex["group_size"] > 1].sort_values(["exact_group", "relpath"]).to_csv(
        data_dir / "exact_duplicates.csv", index=False
    )
    reps = [g[0] for g in groups]
    n = len(reps)

    # 2. one pass over the unique contents: working copy, hashes, SIFT, embeddings
    embedder = Embedder()
    hashes, sift, thumbs, emb_chunks, batch = [], [], [], [], []
    for rel in reps:
        img = working_copy(load_rgb(RAW_IMAGES / rel))
        thumb = cache / "thumbs" / f"{sha[rel][:16]}.jpg"
        img.save(thumb, quality=95)
        thumbs.append(thumb)
        hashes.append(image_hashes(img))
        sift.append(sift_features(img))
        batch.append(img)
        if len(batch) == 16:
            emb_chunks.append(embedder.views(batch))
            batch = []
    if batch:
        emb_chunks.append(embedder.views(batch))
    emb = np.concatenate(emb_chunks)
    t_signals = time.perf_counter() - t0

    # 3. similarity matrices
    gd, gm = direct_sim(emb, emb), mirror_sim(emb, emb)
    g = np.maximum(gd, gm)
    c = crop_sim(emb, emb)
    for m in (gd, gm, g, c):
        np.fill_diagonal(m, -1.0)
    ph, dh = _phash_matrix(hashes), _dhash_matrix(hashes)
    rank_g, rank_c = _ranks(g), _ranks(c)
    np.savez_compressed(
        cache / "signals.npz",
        reps=np.array(reps),
        views=np.array(VIEW_NAMES),
        emb=emb.astype(np.float32),
        g=g.astype(np.float32),
        crop=c.astype(np.float32),
        phash=ph,
        dhash=dh,
    )

    # 4. candidate pairs
    pairs: set[tuple[int, int]] = set()
    for i in range(n):
        top = list(np.argsort(-g[i], kind="stable")[:K_GLOBAL])
        top += list(np.argsort(-c[i], kind="stable")[:K_CROP])
        high = np.where(g[i] >= GLOBAL_MIN)[0]
        top += list(high[np.argsort(-g[i, high], kind="stable")][:CAP_PER_IMAGE])
        pairs.update((min(i, int(j)), max(i, int(j))) for j in top if int(j) != i)
    ii, jj = np.where(np.triu(ph <= PHASH_MAX, 1))
    pairs.update(zip(ii.tolist(), jj.tolist(), strict=True))
    row_of = {r: k for k, r in enumerate(inv["relpath"])}
    camera_col = inv["exif_camera"].fillna("").astype(str)
    time_col = inv["exif_time"].fillna("").astype(str)
    cams = [camera_col.iat[row_of[r]] for r in reps]
    secs = [_exif_seconds(time_col.iat[row_of[r]]) for r in reps]
    exif_pairs = set()
    for i in range(n):
        for j in range(i + 1, n):
            si, sj = secs[i], secs[j]
            if cams[i] and cams[i] == cams[j] and si and sj and abs(si - sj) <= EXIF_WINDOW_S:
                exif_pairs.add((i, j))
    pairs |= exif_pairs

    cls = [r.split("/")[0] for r in reps]
    rows = []
    for i, j in sorted(pairs):
        mirrored = bool(gm[i, j] > gd[i, j])
        if mirrored:  # SIFT is not mirror-invariant: match against the mirrored picture
            flipped = ImageOps.mirror(Image.open(thumbs[j]).convert("RGB"))
            s = sift_match(sift[i], sift_features(flipped))
        else:
            s = sift_match(sift[i], sift[j])
        rows.append(
            {
                "a": reps[i],
                "b": reps[j],
                "class_a": cls[i],
                "class_b": cls[j],
                "cos_global": round(float(g[i, j]), 4),
                "cos_direct": round(float(gd[i, j]), 4),
                "cos_mirror": round(float(gm[i, j]), 4),
                "crop_score": round(float(c[i, j]), 4),
                "rank_ab": int(rank_g[i, j]),
                "rank_ba": int(rank_g[j, i]),
                "crop_rank": int(min(rank_c[i, j], rank_c[j, i])),
                "phash_d": int(ph[i, j]),
                "dhash_d": int(dh[i, j]),
                "sift_good": s["good"],
                "sift_inliers": s["inliers"],
                "sift_ratio": s["ratio"],
                "sift_coverage": s["coverage"],
                "sift_mirrored": mirrored,
                "exif_same_occasion": (i, j) in exif_pairs,
            }
        )
    cand = pd.DataFrame(rows).sort_values(["cos_global", "a", "b"], ascending=[False, True, True])
    cand.to_csv(data_dir / "near_duplicate_candidates.csv", index=False)

    # 5. score distribution over all pairs (context for thresholds and the report)
    iu = np.triu_indices(n, 1)
    qs = [0.5, 0.9, 0.99, 0.999, 0.9999, 1.0]
    pd.DataFrame(
        {
            "quantile": qs,
            "cos_global": np.round(np.quantile(g[iu], qs), 4),
            "crop_score": np.round(np.quantile(c[iu], qs), 4),
            "phash_d_lower_tail": np.quantile(ph[iu], [1 - q for q in qs]),
        }
    ).to_csv(data_dir / "dedup_score_distribution.csv", index=False)

    # 6. calibration: synthetic edits of real working copies, scored against all real contents
    rng = np.random.default_rng(MAIN_SEED)
    picks = sorted(rng.choice(n, size=min(n_calibration, n), replace=False).tolist())
    cal = []
    for i in picks:
        base = Image.open(thumbs[i]).convert("RGB")
        edits = make_edits(base, rng)
        names = list(edits)
        imgs = [working_copy(e) for e in edits.values()]
        ee = embedder.views(imgs)
        ged, gem = direct_sim(ee, emb), mirror_sim(ee, emb)
        ge, ce = np.maximum(ged, gem), crop_sim(ee, emb)
        for k, name in enumerate(names):
            he = image_hashes(imgs[k])
            mirrored = bool(gem[k, i] > ged[k, i])
            fe = sift_features(ImageOps.mirror(imgs[k]) if mirrored else imgs[k])
            s = sift_match(sift[i], fe)
            others = np.delete(np.arange(n), i)
            rk_g = 1 + int((ge[k, others] > ge[k, i]).sum())
            rk_c = 1 + int((ce[k, others] > ce[k, i]).sum())
            pdist = phash_distance(he, hashes[i])
            found = (
                rk_g <= K_GLOBAL or rk_c <= K_CROP or pdist <= PHASH_MAX or ge[k, i] >= GLOBAL_MIN
            )
            cal.append(
                {
                    "image": reps[i],
                    "edit": name,
                    "cos_global": round(float(ge[k, i]), 4),
                    "crop_score": round(float(ce[k, i]), 4),
                    "rank_global": rk_g,
                    "rank_crop": rk_c,
                    "phash_d": pdist,
                    "sift_inliers": s["inliers"],
                    "sift_ratio": s["ratio"],
                    "sift_coverage": s["coverage"],
                    "found_by_candidate_rules": found,
                }
            )
    cal_df = pd.DataFrame(cal)
    cal_df.to_csv(data_dir / "dedup_calibration.csv", index=False)
    summary = cal_df.groupby("edit", sort=False).agg(
        n=("image", "size"),
        recall_candidates=("found_by_candidate_rules", "mean"),
        top1_global=("rank_global", lambda s: float((s == 1).mean())),
        cos_p02=("cos_global", lambda s: float(s.quantile(0.02))),
        cos_median=("cos_global", "median"),
        crop_p02=("crop_score", lambda s: float(s.quantile(0.02))),
        phash_median=("phash_d", "median"),
        sift_inliers_p02=("sift_inliers", lambda s: float(s.quantile(0.02))),
        sift_coverage_median=("sift_coverage", "median"),
    )
    summary.round(4).to_csv(data_dir / "dedup_calibration_summary.csv")
    write_review_recall(data_dir)
    return {
        "images": len(inv),
        "unique_contents": n,
        "exact_groups": sum(len(gr) > 1 for gr in groups),
        "candidate_pairs": len(cand),
        "seconds_signals": round(t_signals, 1),
        "seconds_total": round(time.perf_counter() - t0, 1),
    }


def write_review_recall(data_dir: Path = RESULTS / "data", dedup_yaml: Path | None = None) -> Path:
    """Share of synthetic copies that the human-review rule (dedup.yaml `review_all`) would have
    put in front of a reviewer. The mutual-nearest-neighbour clause is approximated by "the source
    is the copy's nearest neighbour" (the copy is not part of the real pool)."""
    import yaml

    from ..paths import CONFIGS

    cfg = yaml.safe_load((dedup_yaml or CONFIGS / "data" / "dedup.yaml").read_text("utf-8"))
    cal = pd.read_csv(data_dir / "dedup_calibration.csv")
    cal = cal.assign(rank_ab=cal["rank_global"], rank_ba=cal["rank_global"])
    cal["in_review"] = cal.eval(cfg["review_all"])
    out = cal.groupby("edit", sort=False).agg(
        n=("image", "size"), review_recall=("in_review", "mean")
    )
    out.loc["all"] = [len(cal), cal["in_review"].mean()]
    path = data_dir / "dedup_review_recall.csv"
    out.round(4).to_csv(path, lineterminator="\n")
    return path
