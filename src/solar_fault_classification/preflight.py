"""What ``solar-fault pipeline`` checks before it trains anything (S6).

The pipeline runs for hours; a missing input used to surface late (the CNN's fold check reads a
search record after about 2.5 h of fitting). So it first checks, in seconds:

* that ``--out`` is not ``results`` (that would overwrite the frozen models and tables);
* the raw pictures, file by file, against ``results/data/raw_manifest.csv``;
* the pretrained weights the frozen configs need, against the SHA-256 in ``configs/assets.yaml``;
* that the ``explain`` dependency group is installed (the CNN fits record grad-cam's version);
* with the strict checks on, the search record the CNN's one-fold bit-identity check compares
  against.

Every problem is listed at once, each with what to do about it.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

from .paths import RAW_IMAGES, RESULTS, rel_to_root

MODULES = ("pytorch_grad_cam",)  # from the explain group (grad-cam)


def needed_weights() -> list[tuple[str, Path, str]]:
    """(key, file, SHA-256) of every pretrained backbone the frozen configs train from."""
    from .assets import backbones
    from .classical.freeze import read_frozen
    from .cnn.freeze import read_frozen_cnn

    keys = {
        e["feature"]["backbone"]
        for e in read_frozen().values()
        if e["feature"].get("kind") == "backbone"
    }
    keys.add(read_frozen_cnn()["config"]["backbone"])
    reg = backbones()
    return [(k, reg[k].local_file, reg[k].sha256) for k in sorted(keys)]


def cnn_check_record() -> Path:
    """The search record (repeat 0, fold 0) that the CNN's strict fold check recomputes."""
    from .cnn import runner as R
    from .cnn.freeze import frozen_config, read_frozen_cnn
    from .cnn.search import load_plan

    cfg = frozen_config(read_frozen_cnn())
    return R.record_path(R.STORE, cfg.hash(), int(load_plan()["seed"]), 0, 0)


def pipeline_problems(
    out: Path,
    strict: bool = True,
    *,
    raw_root: Path | None = None,
    raw_manifest: Path | None = None,
    weights: list[tuple[str, Path, str]] | None = None,
    record: Path | None = None,
    modules: tuple[str, ...] = MODULES,
) -> list[str]:
    """Everything that would stop the pipeline later, found now; empty when it can start."""
    from .assets import sha256_of
    from .data.build import MANIFEST, verify_raw

    problems = []
    if Path(out).resolve() == RESULTS.resolve():
        problems.append(
            "--out results would overwrite the frozen models and result tables; "
            "give the rerun a folder of its own, e.g. --out runs/rerun"
        )
    raw_root = Path(raw_root) if raw_root is not None else RAW_IMAGES
    raw_manifest = Path(raw_manifest) if raw_manifest is not None else MANIFEST
    try:
        verify_raw(raw_root, raw_manifest)
    except (RuntimeError, OSError, KeyError, ValueError) as e:
        problems.append(
            f"raw pictures in {rel_to_root(raw_root)} do not match "
            f"{rel_to_root(raw_manifest)} ({e}); put the six class folders there"
        )
    for key, path, sha in needed_weights() if weights is None else weights:
        if not Path(path).is_file():
            problems.append(
                f"pretrained weights {key} missing at {rel_to_root(path)}: "
                f"uv run --no-sync solar-fault fetch-assets --only {key}"
            )
        elif sha256_of(Path(path)) != sha:
            problems.append(
                f"pretrained weights {key} at {rel_to_root(path)} differ from the SHA-256 in "
                "configs/assets.yaml"
            )
    for name in modules:
        if importlib.util.find_spec(name) is None:
            problems.append(
                f"Python module {name} is missing: install the explain group "
                "(uv sync --frozen --no-default-groups --group explain)"
            )
    if strict:
        rec = Path(record) if record is not None else cnn_check_record()
        if not (rec.is_file() and rec.with_suffix(".json").is_file()):
            problems.append(
                f"the CNN search record {rec.name} (and .json) is missing at {rel_to_root(rec)}: "
                "the strict one-fold check needs it (or run with --no-strict)"
            )
    return problems


def require_pipeline_ready(out: Path, strict: bool = True) -> None:
    problems = pipeline_problems(out, strict)
    if problems:
        raise SystemExit("the pipeline cannot start:\n- " + "\n- ".join(problems))
