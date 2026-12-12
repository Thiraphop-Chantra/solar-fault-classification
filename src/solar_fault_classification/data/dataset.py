"""The one way later sessions read the cleaned data and the split (decision D18).

* :func:`images_table` — all 885 files with original and final labels, status and tags.
* :func:`dev_table` — the development (training) images with their CV fold columns.
* :func:`cv_splits` — (train index, validation index) pairs of one CV repeat.
* :func:`test_table` — the test images. It works only when the environment variable
  ``SOLAR_FAULT_TEST_UNLOCK=1`` is set (S3's one-time evaluation does this), and every call is
  appended to ``results/test_access_log.csv`` so S4 can audit that the test set was used once.
"""

from __future__ import annotations

import csv
import datetime as dt
import inspect
import os
import subprocess
from pathlib import Path

import pandas as pd

from ..paths import PROJECT_ROOT, RAW_IMAGES, RESULTS

DATA = RESULTS / "data"
UNLOCK_ENV = "SOLAR_FAULT_TEST_UNLOCK"
ACCESS_LOG = RESULTS / "test_access_log.csv"


def _read(name: str, data_dir: Path = DATA) -> pd.DataFrame:
    path = data_dir / name
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; run `uv run solar-fault prepare-data`")
    return pd.read_csv(path, keep_default_na=False)


def images_table(data_dir: Path = DATA) -> pd.DataFrame:
    return _read("images.csv", data_dir)


def _split(data_dir: Path) -> pd.DataFrame:
    split = _read("split.csv", data_dir)
    split["path"] = [str(RAW_IMAGES / r) for r in split["relpath"]]
    tags = images_table(data_dir).set_index("relpath")[["framing", "view", "flags"]]
    return split.join(tags, on="relpath")


def dev_table(data_dir: Path = DATA) -> pd.DataFrame:
    split = _split(data_dir)
    return split[split["split"] == "train"].reset_index(drop=True)


def cv_splits(repeat: int = 0, data_dir: Path = DATA) -> list[tuple[list[int], list[int]]]:
    """(train positions, validation positions) into :func:`dev_table` for one repeat."""
    dev = dev_table(data_dir)
    col = f"fold_r{repeat}"
    return [
        (dev.index[dev[col] != f].tolist(), dev.index[dev[col] == f].tolist())
        for f in sorted(dev[col].unique())
    ]


def _git_head() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=10,
        )
        return out.stdout.strip()
    except OSError, subprocess.SubprocessError:
        return ""


def test_table(purpose: str, data_dir: Path = DATA, log: Path = ACCESS_LOG) -> pd.DataFrame:
    """The test images. Refused unless SOLAR_FAULT_TEST_UNLOCK=1; every access is logged."""
    if os.environ.get(UNLOCK_ENV) != "1":
        raise PermissionError(
            f"the test set is locked; only the one-time S3 evaluation sets {UNLOCK_ENV}=1"
        )
    if not purpose.strip():
        raise ValueError("say why the test set is read")
    caller = inspect.stack()[1]
    log.parent.mkdir(parents=True, exist_ok=True)
    new = not log.exists()
    with log.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        if new:
            w.writerow(["utc", "git_head", "purpose", "caller"])
        w.writerow(
            [
                dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
                _git_head(),
                purpose,
                f"{Path(caller.filename).name}:{caller.lineno}",
            ]
        )
    split = _split(data_dir)
    return split[split["split"] == "test"].reset_index(drop=True)
