"""Entry points of ``solar-fault train-cnn`` (S3): the search, pause/resume/status, the pilot,
freezing (with the TTA choice) and the final fits with their one-fold bit-identity check."""

from __future__ import annotations

import datetime as dt
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from ..paths import CLASSES, CONFIGS, RESULTS, SCRATCH, TRAINED, rel_to_root
from . import runner as R
from .freeze import FROZEN_CNN, frozen_config, read_frozen_cnn, write_frozen_cnn
from .search import Search, load_plan, r0_config, tasks_for
from .train import CNNConfig

STORE = R.STORE
GALLERY_CSV = CONFIGS / "models" / "cnn_gallery.csv"
GRADCAM_REVIEW_CSV = CONFIGS / "models" / "cnn_gradcam_review.csv"  # by-eye verdicts (S3)
MODELS_DIR = TRAINED / "cnn"


def log(msg: str) -> None:
    print(f"[{dt.datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def pause() -> Path:
    return R.pause(STORE)


def resume() -> None:
    R.resume(STORE)


def status() -> dict:
    from .search import used_hours

    records = list(Path(STORE).glob("*/s*/r*f*.json"))
    ckpts = sorted(p.name for p in (Path(STORE) / "ckpt").glob("*.pt"))
    return {
        "paused": R.is_paused(STORE),
        "records": len(records),
        "open_checkpoints": ckpts,
        "used_hours": used_hours(STORE) if records else 0.0,
    }


def load_gallery(relpaths) -> dict:
    """{relpath: overlay boxes or None} of the pre-registered gallery images among ``relpaths``
    (``boxes`` column: "x0,y0,x1,y1;x0,y0,x1,y1", fractions of width and height)."""
    if not GALLERY_CSV.exists():
        return {}
    g = pd.read_csv(GALLERY_CSV, keep_default_na=False)
    keep = set(relpaths)
    out = {}
    for row in g.to_dict("records"):
        if row["relpath"] not in keep:
            continue
        boxes = str(row["boxes"]).strip()
        parsed = tuple(tuple(float(v) for v in b.split(",")) for b in boxes.split(";") if b)
        out[row["relpath"]] = parsed or None
    return out


def run_search(stage: str, n_jobs: int, out: Path = RESULTS) -> str:
    from ..classical.data import load_dev

    R.resume(STORE)  # starting a search means it should run
    plan = load_plan()
    dev = load_dev(Path(out) / "data")
    search = Search(plan, dev, STORE, out, n_jobs, load_gallery(dev.relpaths), log)
    if stage == "C1":
        return "done" if search.c1() else "paused"
    if stage == "rest":
        if "C1" not in search.state.data:
            raise SystemExit("run --stage C1 first")
        search.c1()  # re-derives the C1 rows and decision from the records (no training)
        top = search.c2(search.state.data["C1"]["backbone"])
        if top is None:
            return "paused"
        c3 = search.c3(top)
        if c3 is None:
            return "paused"
        return "done" if search.seeds(c3["winner"]) else "paused"
    return search.all()


def _git_head() -> str:
    from ..classical.run import git_head

    return git_head()


def freeze_cnn(refreeze: bool, out: Path = RESULTS) -> Path:
    """Write ``cnn_frozen.yaml`` from the finished search (the C3 winner with its TTA chosen by
    D20), then export the frozen CNN's validation tables to ``<out>/cnn/``."""
    from ..classical.data import load_dev
    from .export import export_cnn, frozen_entry

    plan = load_plan()
    state = json.loads((Path(STORE) / "state.json").read_text("utf-8"))
    if "seeds" not in state:
        raise SystemExit("the search has not finished (no seeds stage yet)")
    dev = load_dev(Path(out) / "data")
    entry = frozen_entry(plan, STORE, dev, state, float(plan["test_train_ratio"]))
    entry["frozen"] = {"date": dt.date.today().isoformat(), "git_commit": _git_head()}
    path = write_frozen_cnn(entry, FROZEN_CNN, refreeze)
    export_cnn(plan, STORE, dev, entry, state, out)
    from ..viz.cnn_figures import make_cnn_figures

    gallery = pd.read_csv(GALLERY_CSV, keep_default_na=False) if GALLERY_CSV.exists() else None
    make_cnn_figures(out, STORE, entry, dev, gallery)
    return path


def redraw_cnn_figures(out: Path = RESULTS) -> list[Path]:
    """The CNN figures again, from the search records and the frozen config as written: no
    training, no change to ``cnn_frozen.yaml`` and no test data."""
    from ..classical.data import load_dev
    from ..viz.cnn_figures import make_cnn_figures

    dev = load_dev(Path(out) / "data")
    gallery = pd.read_csv(GALLERY_CSV, keep_default_na=False) if GALLERY_CSV.exists() else None
    return make_cnn_figures(Path(out), STORE, read_frozen_cnn(), dev, gallery)


def _final_one(
    cfg_dict: dict, seed: int, model_id: str, out_dir: str, dev, plan: dict, image_cache: str
) -> dict:
    from .model import save_cnn
    from .train import fit_cnn

    cfg = CNNConfig.from_dict(cfg_dict)
    short = int(round(float(plan.get("pre_resize", 2.0)) * cfg.img_size))
    images = R.train_images(dev.items, short, Path(image_cache))
    fit = fit_cnn(cfg, images, np.asarray(dev.labels), list(dev.relpaths), seed, log=None)
    entry = read_frozen_cnn()
    meta = {
        "backbone": cfg.backbone,
        "model_id": model_id,
        "config": cfg.to_dict(),
        "config_hash": cfg.hash(),
        "seed": seed,
        "classes": list(CLASSES),
        "img_size": cfg.img_size,
        "threads": cfg.threads,
        "eval_variant": entry["eval_variant"],
        "n_train": len(dev.relpaths),
        "train_relpaths_sha256": R.relpaths_hash(dev.relpaths),
        "epoch_loss": fit.epoch_loss,
        "code_stamp": R.code_stamp(),
    }
    sha = save_cnn(fit.model, Path(out_dir), meta)
    return {
        "model_id": model_id,
        "seed": seed,
        "sha256": sha,
        "seconds": fit.seconds,
        "img_per_s": fit.img_per_s,
        "epoch_loss": fit.epoch_loss,
    }


def _final_star(args):
    return _final_one(*args)


def fold_check(
    cfg: CNNConfig, dev, plan: dict, store: Path | None = None, image_cache: Path | None = None
) -> dict:
    """Recompute the frozen config's (repeat 0, fold 0) fold-run and require probabilities
    bit-identical to the search record (S2's train-classical does the same for its OOF)."""
    store = Path(store or STORE)
    check = SCRATCH / "s3-fold-check"
    shutil.rmtree(check, ignore_errors=True)
    gallery = load_gallery(dev.relpaths)
    task = [t for t in tasks_for(plan, cfg, [0], int(plan["seed"]), dev, gallery) if t.fold == 0]
    R.run_tasks(task, dev, check, 1, cache_dir=image_cache or R.S3_INTERIM / "imgcache")
    a = R.read_record(store, cfg.hash(), int(plan["seed"]), 0, 0)
    b = R.read_record(check, cfg.hash(), int(plan["seed"]), 0, 0)
    same = bool(np.array_equal(a.probs, b.probs)) and a.meta["epoch_loss"] == b.meta["epoch_loss"]
    if not same:
        raise RuntimeError("the recomputed fold-run differs from the search record")
    return {"fold": "r0f0", "identical": same}


def final_summary(results: list[dict], models_dir: Path) -> dict:
    """The record of the final fits; the models folder is named relative to the project (S6)."""
    return {"models": results, "models_dir": rel_to_root(models_dir)}


def train_final(
    out: Path,
    n_jobs: int,
    models_dir: Path | None = None,
    check: bool = True,
    image_cache: Path | None = None,
) -> dict:
    """Fit the frozen CNN on all development images, once per final seed, in parallel.
    ``image_cache`` holds the pre-resized training pictures (default: the S3 interim cache; the
    pipeline check gives its own folder so they are made again from ``data/raw``)."""
    import multiprocessing as mp

    from ..classical.data import load_dev

    out = Path(out)
    plan = load_plan()
    entry = read_frozen_cnn()
    cfg = frozen_config(entry)
    dev = load_dev(out / "data")
    if models_dir is None:
        models_dir = MODELS_DIR if out.resolve() == RESULTS.resolve() else out / "models" / "cnn"
    cache = Path(image_cache) if image_cache else R.S3_INTERIM / "imgcache"
    jobs = [
        (
            cfg.to_dict(),
            int(seed),
            model_id,
            str(Path(models_dir) / model_id),
            dev,
            plan,
            str(cache),
        )
        for model_id, seed in entry["final_seeds"].items()
    ]
    if n_jobs <= 1:
        results = [_final_one(*j) for j in jobs]
    else:
        with mp.get_context("spawn").Pool(min(n_jobs, len(jobs)), maxtasksperchild=1) as pool:
            results = list(pool.imap(_final_star, jobs, 1))
    summary = final_summary(results, models_dir)
    if check:
        summary["fold_check"] = fold_check(cfg, dev, plan, image_cache=cache)
    (out / "cnn").mkdir(parents=True, exist_ok=True)
    (out / "cnn" / "final_fit.json").write_text(json.dumps(summary, indent=1) + "\n", "utf-8")
    return {r["model_id"]: r["sha256"] for r in results}


def _pilot_one(cfg_dict: dict, n_images: int, dev) -> dict:
    from .train import fit_cnn

    cfg = CNNConfig.from_dict(cfg_dict)
    tr = np.flatnonzero(np.asarray(dev.folds[0]) != 0)[:n_images]
    images = R.train_images(dev.items.iloc[tr], 2 * cfg.img_size, R.S3_INTERIM / "imgcache")
    fit = fit_cnn(cfg, images, np.asarray(dev.labels)[tr], [dev.relpaths[i] for i in tr], 1)
    return {"img_per_s": fit.img_per_s, "peak_rss_mb": R._peak_rss_mb()}


def pilot(out: Path = RESULTS, scenarios=None) -> list[dict]:
    """Time and memory only (no validation scores): concurrent training workers per scenario."""
    import multiprocessing as mp

    from ..classical.data import load_dev

    plan = load_plan()
    dev = load_dev(Path(out) / "data")
    scenarios = scenarios or [
        ("convnext_tiny", 224, 3),
        ("resnet50", 224, 3),
        ("vgg16", 224, 2),
        ("vgg16", 224, 3),
        ("convnext_tiny", 288, 2),
        ("convnext_tiny", 288, 3),
    ]
    rows = []
    for backbone, size, workers in scenarios:
        cfg = r0_config(plan, backbone)
        cfg.img_size, cfg.epochs = size, 1
        with mp.get_context("spawn").Pool(workers, maxtasksperchild=1) as pool:
            res = pool.starmap(_pilot_one, [(cfg.to_dict(), 160, dev)] * workers)
        row = {
            "backbone": backbone,
            "img_size": size,
            "workers": workers,
            "img_per_s_each": [round(r["img_per_s"], 2) for r in res],
            "img_per_s_total": round(sum(r["img_per_s"] for r in res), 2),
            "peak_rss_mb_max": round(max(r["peak_rss_mb"] for r in res)),
        }
        log(json.dumps(row))
        rows.append(row)
    path = SCRATCH / "s3-pilot.json"
    old = json.loads(path.read_text("utf-8")) if path.exists() else []
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(old + rows, indent=1) + "\n", "utf-8")
    return rows


def run_explain(out: Path = RESULTS) -> dict:
    """After the final fits: the Grad-CAM sanity check of the final CNN on the per-class gallery
    images, then the MLP's out-of-fold occlusion maps and their sheets."""
    from ..classical.data import load_dev
    from ..data.image_io import load_rgb
    from ..occlusion import run_occlusion
    from ..occlusion import summarize as summarize_occlusion
    from ..predict import view_from_name
    from ..viz.cnn_figures import occlusion_sheets
    from .explain import sanity_check
    from .model import load_cnn

    out = Path(out)
    dev = load_dev(out / "data")
    model, meta, data_cfg = load_cnn(MODELS_DIR / "cnn")
    gallery = pd.read_csv(GALLERY_CSV, keep_default_na=False)
    pc = gallery[gallery["groups"].str.contains("per_class")]
    paths = {r: p for r, p in zip(dev.relpaths, dev.items["path"], strict=True)}
    images = [load_rgb(paths[r]) for r in pc["relpath"]]
    view = view_from_name(meta["eval_variant"]["views"][0])
    rho = sanity_check(model, meta["backbone"], images, int(meta["img_size"]), data_cfg, view)
    table = pc[["relpath", "content_id", "label"]].assign(spearman_trained_vs_randomised=rho)
    (out / "cnn").mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "cnn" / "gradcam_sanity.csv", index=False)
    run_occlusion(out, out / "data")
    occlusion_table = summarize_occlusion(out)
    sheets = occlusion_sheets(out, dev)
    review = write_gradcam_review(out, dev)
    return {
        "sanity_median_rho": float(np.median(rho)),
        "occlusion_maps": len(occlusion_table),
        "occlusion_no_cell_matters": int((occlusion_table["max_drop"] < 0.02).sum()),
        "occlusion_sheets": len(sheets),
        "gradcam_reviewed": len(review),
    }


def write_gradcam_review(out: Path, dev) -> pd.DataFrame:
    """The by-eye verdicts on the Grad-CAM gallery joined with the predictions behind each map."""
    from .export import gradcam_review
    from .freeze import read_frozen_cnn

    gallery = pd.read_csv(GALLERY_CSV, keep_default_na=False)
    return gradcam_review(GRADCAM_REVIEW_CSV, gallery, STORE, read_frozen_cnn(), dev, out)
