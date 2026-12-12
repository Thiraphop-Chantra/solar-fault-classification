# ruff: noqa: I001, E501  (_common must be imported first; report strings are long)
"""S4: was the test set read before the models were frozen? Evidence from the access log, git
history, file times, the evaluation code at the freeze commit and the model hashes.
Writes results/audit/test_timeline.csv.

    uv run python audit/test_timeline.py
"""

from __future__ import annotations

import _common as C

import datetime as dt
import subprocess

import pandas as pd
import yaml

ROWS: list[dict] = []


def git(*args) -> str:
    return subprocess.run(["git", *args], cwd=C.ROOT, capture_output=True, text=True).stdout.strip()


def utc(ts: str) -> dt.datetime:
    return dt.datetime.fromisoformat(ts).astimezone(dt.UTC)


def add(item, finding, ok, evidence):
    ROWS.append({"item": item, "finding": finding, "pass": ok, "evidence": evidence})


def main() -> None:
    log = pd.read_csv(C.RESULTS / "test_access_log.csv")
    first = utc(log.utc.iloc[0])
    add(
        "test access log",
        f"{len(log)} reads",
        len(log) == 2,
        "; ".join(f"{r.utc} {r.git_head} {r.purpose[:60]}" for r in log.itertuples()),
    )
    frozen_commit = (
        git("log", "--diff-filter=A", "--format=%h %aI", "--", "docs/frozen.md")
        .splitlines()[-1]
        .split()
    )
    t_frozen = utc(frozen_commit[1])
    add(
        "docs/frozen.md first committed before the first test read",
        f"{frozen_commit[0]} at {t_frozen.isoformat()}",
        t_frozen < first,
        f"first read {first.isoformat()} ({(first - t_frozen).total_seconds() / 3600:.1f} h later)",
    )
    man = git("log", "--format=%h %aI", "--", "configs/models/manifest.yaml").splitlines()
    add(
        "manifest.yaml never changed after it was committed",
        f"{len(man)} commit(s): {man}",
        len(man) == 1,
        "",
    )
    add(
        "the first read ran at the freeze commit",
        log.git_head.iloc[0],
        log.git_head.iloc[0] == frozen_commit[0],
        "",
    )
    t_res = utc(
        git("log", "--diff-filter=A", "--format=%aI", "--", "results/test").splitlines()[-1]
    )
    add("results/test/ first committed after the first read", t_res.isoformat(), t_res > first, "")
    for search_path in (
        "results/tuning",
        "results/cnn",
        "results/selection",
        "configs/models/frozen",
        "configs/models/cnn_frozen.yaml",
    ):
        times = [utc(t) for t in git("log", "--format=%aI", "--", search_path).splitlines()]
        last = max(times)
        add(
            f"{search_path}: last change before the first read",
            last.isoformat(),
            last < first,
            f"{len(times)} commit(s)",
        )
    feats = sorted((C.ROOT / "data/processed/features-test").glob("*"))
    oldest = min(dt.datetime.fromtimestamp(p.stat().st_mtime, dt.UTC) for p in feats)
    add(
        "test feature cache written after the first read",
        oldest.isoformat(),
        oldest > first,
        f"{len(feats)} files",
    )
    src = git("show", f"{frozen_commit[0]}:src/solar_fault_classification/holdout.py")
    i_verify, i_read = (
        src.find("problems = verify_manifest("),
        src.find("table = dataset.test_table("),
    )
    stop = src[i_verify:i_read]
    add(
        "at the freeze commit, evaluate_test checks the manifest before it reads the test set",
        f"verify at char {i_verify}, read at char {i_read}",
        0 < i_verify < i_read and "raise SystemExit" in stop,
        "a failed check raises SystemExit before test_table, so a logged read implies a passed check",
    )
    manifest = yaml.safe_load((C.ROOT / "configs/models/manifest.yaml").read_text("utf-8"))
    bad = []
    for m in manifest["models"].values():
        for f in m["files"]:
            if C.sha256_file(C.ROOT / f["path"]) != f["sha256"]:
                bad.append(f["path"])
    add(
        "every model file on disk matches the manifest SHA-256",
        f"{len(bad)} mismatches",
        not bad,
        str(bad),
    )
    diff = git(
        "diff",
        "--stat",
        frozen_commit[0],
        "HEAD",
        "--",
        "src/solar_fault_classification/features",
        "src/solar_fault_classification/cnn/transforms.py",
        "src/solar_fault_classification/cnn/model.py",
        "src/solar_fault_classification/cnn/train.py",
        "src/solar_fault_classification/data/image_io.py",
        "src/solar_fault_classification/predict.py",
        "src/solar_fault_classification/selection.py",
        "uv.lock",
    )
    add(
        "prediction-path code unchanged since the freeze commit",
        diff or "no change",
        diff == "",
        "",
    )
    out = pd.DataFrame(ROWS)
    out.to_csv(C.AUDIT / "test_timeline.csv", index=False)
    print(out.to_string(max_colwidth=110))


if __name__ == "__main__":
    main()
