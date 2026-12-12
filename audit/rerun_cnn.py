"""S4 rerun of the CNN from data/raw (deliberately uses the project's own code).

    uv run python audit/rerun_cnn.py fit         # main-seed final fit -> X/models/cnn/cnn
    uv run python audit/rerun_cnn.py fold-check  # (repeat 0, fold 0) fold-run -> X/fold-store

X is scratch/s4-rerun. Both modes read the split that `prepare-data --out X` rebuilt
(X/data) and resize the training pictures again from data/raw into their own image cache,
so nothing is reused from the S3 caches. The fold-run writes its record and per-epoch
checkpoints into its own store (a stopped run resumes); the search store in
data/interim/s3/runs is only read later, by audit/compare_rerun.py. Each mode writes a JSON
report with the git state it ran on.
"""

from __future__ import annotations

from solar_fault_classification.runtime import pin_math_threads

pin_math_threads()  # before numpy, as cli.main does

import json  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
X = ROOT / "scratch" / "s4-rerun"


def git_state() -> dict:
    def run(*args):
        return subprocess.run(args, cwd=ROOT, capture_output=True, text=True).stdout.strip()

    return {
        "head": run("git", "rev-parse", "HEAD"),
        "src_diff_stat": run("git", "diff", "--stat", "HEAD", "--", "src"),
    }


def _setup():
    from solar_fault_classification.classical.data import load_dev
    from solar_fault_classification.cnn.freeze import frozen_config, read_frozen_cnn
    from solar_fault_classification.cnn.search import load_plan

    entry = read_frozen_cnn()
    return entry, frozen_config(entry), load_plan(), load_dev(X / "data")


def fit() -> dict:
    from solar_fault_classification.cnn.run import _final_one

    entry, cfg, plan, dev = _setup()
    assert len(dev.relpaths) == 521, len(dev.relpaths)
    seed = int(entry["final_seeds"]["cnn"])
    start = git_state()
    t0 = time.time()
    result = _final_one(
        cfg.to_dict(),
        seed,
        "cnn",
        str(X / "models" / "cnn" / "cnn"),
        dev,
        plan,
        str(X / "image-cache-fit"),
    )
    result |= {"wall_seconds": time.time() - t0, "git_start": start, "git_end": git_state()}
    return result


def fold_check() -> dict:
    from solar_fault_classification.cnn import runner as R
    from solar_fault_classification.cnn.run import load_gallery
    from solar_fault_classification.cnn.search import tasks_for

    _, cfg, plan, dev = _setup()
    gallery = load_gallery(dev.relpaths)
    tasks = [t for t in tasks_for(plan, cfg, [0], int(plan["seed"]), dev, gallery) if t.fold == 0]
    assert len(tasks) == 1, tasks
    store = X / "fold-store"
    assert store.resolve() != (ROOT / "data" / "interim" / "s3" / "runs").resolve()
    start = git_state()
    t0 = time.time()
    status = R.run_tasks(tasks, dev, store, 1, cache_dir=X / "image-cache-fold")
    return {
        "status": status,
        "config_hash": cfg.hash(),
        "base_seed": int(plan["seed"]),
        "record": str(R.record_path(store, cfg.hash(), int(plan["seed"]), 0, 0)),
        "wall_seconds": time.time() - t0,
        "git_start": start,
        "git_end": git_state(),
    }


if __name__ == "__main__":
    mode = sys.argv[1]
    out = X / "cnn"
    out.mkdir(parents=True, exist_ok=True)
    report = fit() if mode == "fit" else fold_check() if mode == "fold-check" else None
    if report is None:
        raise SystemExit(f"unknown mode {mode}")
    path = out / f"rerun_{mode}.json"
    path.write_text(json.dumps(report, indent=1, default=str) + "\n", "utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "epoch_loss"}, indent=1, default=str))
