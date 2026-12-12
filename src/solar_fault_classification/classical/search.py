"""Hyperparameter searches and the selection rule (decisions D20, D22, D23).

* :func:`expand` turns a grid (a dict of axis → values, or a list of such dicts whose union is
  searched) into configs, in a fixed order. ``{"logspace": [a, b, n]}`` stands for n values
  from 10^a to 10^b, rounded to 6 significant digits.
* :class:`GridStudy` evaluates configs one by one and appends each finished record to a JSON
  Lines file (flushed and fsynced). A rerun skips configs already done, so a stopped search
  resumes where it stopped; a record cut off by a crash is dropped and evaluated again.
* :class:`TPEStudy` (the MLP's search) runs Optuna's TPE sampler with SQLite storage. The
  sampler (and its random state) is pickled atomically after each finished trial, and trials
  left RUNNING by a crash are marked FAIL on resume, so the resumed search proposes exactly what
  an uninterrupted one would (``constant_liar=False``: unfinished trials don't steer it).
* :func:`select` is the pre-registered selection rule; :func:`top_two` picks the two feature
  sets an algorithm is tuned on; :func:`edge_extension` adds two grid steps beyond an edge.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import os
import pickle
import re
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from ..evaluation import metrics


def _round(v: float) -> float:
    return float(f"{v:.6g}")


def _values(raw) -> list:
    """Axis values: a list (whose items may be ``{"logspace": …}`` blocks) or one block."""
    if isinstance(raw, dict) and "logspace" in raw:
        a, b, n = raw["logspace"]
        return [_round(v) for v in np.logspace(a, b, int(n))]
    out = []
    for item in raw:
        out.extend(_values(item) if isinstance(item, dict) else [item])
    return out


def expand(grid: dict | list[dict], algorithm: str, feature: str) -> list[dict]:
    """Configs of a grid (or of a union of grids), in listed order."""
    entries = grid if isinstance(grid, list) else [grid]
    out = []
    for entry in entries:
        axes = list(entry)
        for combo in itertools.product(*(_values(entry[a]) for a in axes)):
            out.append(
                {"algorithm": algorithm, "feature": feature, **dict(zip(axes, combo, strict=True))}
            )
    return out


def config_hash(config: dict) -> str:
    text = json.dumps(config, sort_keys=True, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def canonical(record: dict) -> str:
    """The fixed order used to break exact ties (independent of trial numbers)."""
    return json.dumps(record["config"], sort_keys=True, default=str)


class GridStudy:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    def _repair(self) -> list[dict]:
        if not self.path.exists():
            return []
        text = self.path.read_text(encoding="utf-8")
        good, records = [], []
        for line in text.splitlines(keepends=True):
            if not line.endswith("\n"):
                continue  # cut off by a crash
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
            good.append(line)
        if "".join(good) != text:
            tmp = self.path.with_name(self.path.name + ".tmp")
            tmp.write_text("".join(good), encoding="utf-8")
            os.replace(tmp, self.path)
        return records

    def records(self) -> list[dict]:
        return self._repair()

    def run(self, configs: list[dict], evaluate: Callable[[dict], dict]) -> list[dict]:
        """Records for ``configs`` (in their order), evaluating only those not on disk yet."""
        done = {r["hash"]: r for r in self._repair()}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        out = []
        for config in configs:
            h = config_hash(config)
            if h not in done:
                record = {"hash": h, "config": config, **evaluate(config)}
                with self.path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(record, sort_keys=True, default=_json_default) + "\n")
                    f.flush()
                    os.fsync(f.fileno())
                done[h] = record
            out.append(done[h])
        return out


def _json_default(o: Any):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"cannot serialise {type(o).__name__}")


class TPEStudy:
    def __init__(self, name: str, storage: Path, sampler_path: Path, seed: int) -> None:
        self.name = name
        self.storage = Path(storage)
        self.sampler_path = Path(sampler_path)
        self.seed = seed

    def _sampler(self):
        import optuna

        if self.sampler_path.exists():
            return pickle.loads(self.sampler_path.read_bytes())
        with warnings.catch_warnings():  # `multivariate` and `group` are marked experimental
            warnings.simplefilter("ignore", optuna.exceptions.ExperimentalWarning)
            return optuna.samplers.TPESampler(
                seed=self.seed, multivariate=True, group=True, constant_liar=False
            )

    def _save_sampler(self, sampler) -> None:
        self.sampler_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.sampler_path.with_name(self.sampler_path.name + ".tmp")
        tmp.write_bytes(pickle.dumps(sampler))
        os.replace(tmp, self.sampler_path)

    def run(self, space: Callable, evaluate: Callable[[dict], dict], n_trials: int) -> list[dict]:
        """Records of the first ``n_trials`` finished trials, in trial order."""
        import optuna
        from optuna.trial import TrialState

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        self.storage.parent.mkdir(parents=True, exist_ok=True)
        storage = optuna.storages.RDBStorage(f"sqlite:///{self.storage}")
        sampler = self._sampler()
        study = optuna.create_study(
            study_name=self.name,
            storage=storage,
            direction="maximize",
            sampler=sampler,
            load_if_exists=True,
        )
        for t in study.get_trials(deepcopy=False, states=(TrialState.RUNNING,)):
            storage.set_trial_state_values(t._trial_id, state=TrialState.FAIL)
        complete = lambda: study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,))  # noqa: E731
        while len(complete()) < n_trials:
            trial = study.ask()
            config = space(trial)
            result = evaluate(config)
            record = {"hash": config_hash(config), "config": config, **result}
            trial.set_user_attr("record", json.loads(json.dumps(record, default=_json_default)))
            study.tell(trial, float(result["acc_mean"]))
            self._save_sampler(sampler)
        trials = sorted(complete(), key=lambda t: t.number)[:n_trials]
        return [dict(t.user_attrs["record"], trial=t.number) for t in trials]


def select(records: list[dict], test_train_ratio: float) -> dict:
    """The selection rule (D20).

    1. The best record has the highest mean OOF accuracy (exact ties: canonical order).
    2. A record is tied with it when the mean of the paired fold-accuracy differences is at
       most their corrected standard error (Nadeau & Bengio), a one-SE window.
    3. Among tied records the highest mean balanced accuracy wins (exact ties: canonical order).
    """
    best = min(records, key=lambda r: (-r["acc_mean"], canonical(r)))
    fb = np.asarray(best["fold_acc"], dtype=np.float64)
    tied, windows = [], {}
    for r in records:
        d = fb - np.asarray(r["fold_acc"], dtype=np.float64)
        se = metrics.corrected_se(d, test_train_ratio)
        windows[r["hash"]] = (float(d.mean()), se)
        if d.mean() <= se:
            tied.append(r)
    chosen = min(tied, key=lambda r: (-r["bacc_mean"], canonical(r)))
    return {
        "best": best,
        "chosen": chosen,
        "tie_set": [r["hash"] for r in tied],
        "windows": windows,
    }


def top_two(
    feature_records: dict[str, dict], family: dict[str, str], test_train_ratio: float
) -> list[str]:
    """The best feature set, then the best one from another backbone (or feature family)."""
    cands = [dict(r, hash=k) for k, r in feature_records.items()]
    first = select(cands, test_train_ratio)["chosen"]["hash"]
    rest = [c for c in cands if family[c["hash"]] != family[first]]
    if not rest:
        return [first]
    return [first, select(rest, test_train_ratio)["chosen"]["hash"]]


def _is_number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _extend_axis(axis: str, values: list, v) -> list:
    if axis == "prep":
        if not isinstance(v, str) or not (m := re.search(r"pca(\d+)", v)):
            return []
        ks = sorted(
            {int(x) for p in values if isinstance(p, str) for x in re.findall(r"pca(\d+)", p)}
        )
        k = int(m.group(1))
        if len(ks) < 2:
            return []
        if k == ks[-1]:
            return [v.replace(f"pca{k}", f"pca{k * 2}"), v.replace(f"pca{k}", f"pca{k * 4}")]
        if k == ks[0] and k >= 4:
            return [v.replace(f"pca{k}", f"pca{k // 2}"), v.replace(f"pca{k}", f"pca{k // 4}")]
        return []
    nums = sorted(x for x in values if _is_number(x))
    if not _is_number(v) or len(nums) < 2 or v == 0:
        return []
    pos = [x for x in nums if x > 0]
    logs = np.log10(pos) if len(pos) >= 2 else np.array([])
    steps = np.diff(logs)
    log_uniform = len(steps) >= 1 and np.allclose(steps, steps[0], atol=1e-4) and steps[0] > 0
    if v not in (nums[0], nums[-1]):
        return []
    if log_uniform:
        step = (logs[-1] - logs[0]) / (len(logs) - 1)  # exact for logspace grids
        sign = 1 if v == nums[-1] else -1
        out = [10 ** (np.log10(v) + sign * k * step) for k in (1, 2)]
    elif v == nums[-1]:
        step = nums[-1] - nums[-2]
        out = [v + step, v + 2 * step]
    else:
        step = nums[1] - nums[0]
        out = [v - step, v - 2 * step]
        if min(out) <= 0:
            return []
    return [int(round(x)) if isinstance(v, int) else _round(x) for x in out]


def edge_extension(
    grid: dict | list[dict], chosen: dict, algorithm: str, feature: str
) -> list[dict]:
    """Configs two steps beyond each grid edge the chosen config sits on, crossed with the
    other axes of the grid entry it came from."""
    entries = grid if isinstance(grid, list) else [grid]
    params = {k: v for k, v in chosen.items() if k not in ("algorithm", "feature")}

    def matches(entry: dict) -> bool:
        if set(params) != set(entry):
            return False
        for a, raw in entry.items():
            vals = _values(raw)
            v = params[a]
            if not any(
                (v == x) or (_is_number(v) and _is_number(x) and np.isclose(v, x)) for x in vals
            ):
                return False
        return True

    entry = next((e for e in entries if matches(e)), None)
    if entry is None:
        return []
    out, seen = [], set()
    for axis in entry:
        new = _extend_axis(axis, _values(entry[axis]), params[axis])
        if not new:
            continue
        sub = {a: (new if a == axis else _values(entry[a])) for a in entry}
        for c in expand(sub, algorithm, feature):
            h = config_hash(c)
            if h not in seen:
                seen.add(h)
                out.append(c)
    return out
