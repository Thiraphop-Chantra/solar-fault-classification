# ruff: noqa: E501
"""S4 rerun steps that deliberately call the project's own code (scratch/s4-rerun = X).

    uv run python audit/rerun_check.py selection     # selection.run_selection(X, X/data, mlp_seeds=())
    uv run python audit/rerun_check.py fingerprints  # holdout.reproduction_check on the 8 retrained models

`selection` rebuilds the validation comparison, the ensemble temperatures and the choice of
the default model and main neural network from the rerun's out-of-fold predictions (the
`pipeline` command does not rebuild these). `fingerprints` scores the 521 development pictures
with every retrained model (features recomputed, no cache, no test picture) and compares the
probabilities' SHA-256 with configs/models/manifest.yaml; for the CNN it also compares the
weights' SHA-256. Each step writes a JSON report with the git state it ran on.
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
RETRAINED = ("logreg", "svm", "knn", "dtree", "mlp", "cnn", "ens-cnn-mlp", "ens-cnn-mlp-logreg")


def git_state() -> dict:
    def run(*args):
        return subprocess.run(args, cwd=ROOT, capture_output=True, text=True).stdout.strip()

    return {
        "head": run("git", "rev-parse", "HEAD"),
        "src_diff_stat": run("git", "diff", "--stat", "HEAD", "--", "src"),
    }


def selection() -> dict:
    from solar_fault_classification.selection import run_selection

    t0 = time.time()
    choice = run_selection(X, X / "data", mlp_seeds=())
    return {
        "default_model": choice.get("default_model"),
        "main_nn_model": choice.get("main_nn_model"),
        "seconds": time.time() - t0,
    }


def fingerprints() -> dict:
    import os

    import yaml

    from solar_fault_classification.holdout import reproduction_check

    assert os.environ.get("SOLAR_FAULT_TEST_UNLOCK") != "1", "the audit never unlocks the test set"
    manifest = yaml.safe_load((ROOT / "configs/models/manifest.yaml").read_text("utf-8"))
    reduced = dict(manifest, models={k: manifest["models"][k] for k in RETRAINED})
    t0 = time.time()
    problems = reproduction_check(reduced, X / "models")
    return {"models": list(RETRAINED), "problems": problems, "seconds": time.time() - t0}


if __name__ == "__main__":
    mode = sys.argv[1]
    start = git_state()
    report = {"selection": selection, "fingerprints": fingerprints}[mode]()
    report |= {
        "git_start": start,
        "git_end": git_state(),
        "project_modules_loaded": sorted(
            m for m in sys.modules if m.startswith("solar_fault_classification")
        ),
    }
    (X / "audit").mkdir(parents=True, exist_ok=True)
    (X / "audit" / f"rerun_{mode}.json").write_text(
        json.dumps(report, indent=1, default=str) + "\n", "utf-8"
    )
    print(json.dumps(report, indent=1, default=str))
