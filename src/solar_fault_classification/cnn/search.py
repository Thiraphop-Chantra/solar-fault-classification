"""The pre-registered CNN search (decision D30), driven by ``configs/models/cnn.yaml``.

Stages, each deterministic given the records on disk (rerunning resumes where it stopped):

* **C1:** every backbone on the starting recipe R0, repeat 0. The winner by D20 goes on.
* **C2:** one factor at a time from R0 on the winner, repeat 0. Each factor's level is chosen by
  D20 against R0; an LR level on the edge of the grid gets one more step; then the *combined*
  config takes the chosen level of every factor.
* **C3:** the top two repeat-0 configs by D20 (*finalists*) run fresh repeats, as many as the
  budget rule allows; D20 on the fresh repeats only picks the winner, which then runs the
  remaining repeats the budget allows.
* **Seeds:** the winner with extra base seeds on repeat 0 (seed variance, report only).

The budget rule uses measured cost only, never results (as S2's D23): before C3 the seeds and the
final fits are reserved, and fresh repeats are added while they fit the compute cap and the
freeze date. Every decision, with its tie set and numbers, goes to ``results/cnn/selection.json``.
"""

from __future__ import annotations

import datetime as dt
import json
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from ..classical import search as s2search
from ..paths import CONFIGS
from . import runner as R
from .train import CNNConfig
from .transforms import View

PLAN_YAML = CONFIGS / "models" / "cnn.yaml"


def load_plan(path: Path = PLAN_YAML) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


# --- configs -------------------------------------------------------------------------------


def _round_lr(x: float) -> float:
    return float(f"{x:.6g}")


def make_config(plan: dict, backbone: str, **levels) -> CNNConfig:
    """R0 for ``backbone`` with the given factor levels (None = R0's level)."""
    rec = dict(plan["recipe"])
    lr_mult = 1.0
    for factor, level in levels.items():
        if level is None:
            continue
        if factor == "lr_mult":
            lr_mult = float(level)
        elif factor in rec:
            rec[factor] = level
        else:
            raise ValueError(f"unknown factor {factor!r}")
    aug = dict(plan["augmentations"][rec["aug"]])
    if rec.get("degrade"):
        aug["degrade"] = dict(plan["degrade_aug"])
    family = plan["backbones"][backbone]
    return CNNConfig(
        backbone=backbone,
        img_size=int(rec["img_size"]),
        epochs=int(rec["epochs"]),
        batch=int(rec["batch"]),
        lr=_round_lr(float(rec["lr"]) * lr_mult),
        head_lr_mult=float(rec["head_lr_mult"]),
        weight_decay=float(rec["weight_decay"]),
        warmup_epochs=int(rec["warmup_epochs"]),
        final_lr_frac=float(rec["final_lr_frac"]),
        label_smoothing=float(rec["label_smoothing"]),
        drop_path=family.get("drop_path"),
        drop_rate=family.get("drop_rate"),
        freeze=bool(rec["freeze"]),
        layer_decay=rec["layer_decay"],
        class_weight=rec["class_weight"],
        aug=aug,
        threads=int(plan["threads"]),
    )


def r0_config(plan: dict, backbone: str) -> CNNConfig:
    return make_config(plan, backbone)


def c1_configs(plan: dict) -> list[CNNConfig]:
    return [r0_config(plan, b) for b in plan["stages"]["C1"]["backbones"]]


@dataclass
class Variant:
    factor: str
    level: object
    config: CNNConfig


def c2_variants(plan: dict, backbone: str) -> list[Variant]:
    out = []
    for factor, levels in plan["stages"]["C2"]["factors"].items():
        for level in levels:
            out.append(Variant(factor, level, make_config(plan, backbone, **{factor: level})))
    return out


def lr_edge(plan: dict, chosen) -> float | None:
    """One more LR step when the chosen multiplier sits on an edge of the pre-registered grid."""
    levels = [float(x) for x in plan["stages"]["C2"]["factors"].get("lr_mult", [])]
    if chosen is None or not levels:
        return None
    lo, hi = min(levels), max(levels)
    if chosen == lo and lo < 1.0:
        return _round_lr(chosen * lo)
    if chosen == hi and hi > 1.0:
        return _round_lr(chosen * hi)
    return None


def combined_config(plan: dict, backbone: str, chosen: dict) -> CNNConfig:
    return make_config(plan, backbone, **chosen)


# --- the rule (D20) ------------------------------------------------------------------------


def choose(records: dict, ratio: float):
    """The key of the record D20 chooses among ``records`` ({level: record})."""
    keyed = {r["hash"]: level for level, r in records.items()}
    return keyed[s2search.select(list(records.values()), ratio)["chosen"]["hash"]]


def finalists(records: list[dict], ratio: float, n: int = 2) -> list[str]:
    """Hashes of the top ``n`` records: D20's choice, then D20's choice among the rest."""
    pool, out = list(records), []
    while pool and len(out) < n:
        h = s2search.select(pool, ratio)["chosen"]["hash"]
        out.append(h)
        pool = [r for r in pool if r["hash"] != h]
    return out


def decide_finalists(a: dict, b: dict, ratio: float) -> str:
    return s2search.select([a, b], ratio)["chosen"]["hash"]


def fresh_repeats_both(cost_a: float, cost_b: float, available: float, max_repeats: int) -> int:
    """Fresh repeats both finalists can run within ``available`` hours (cost per repeat each)."""
    if available <= 0:
        return 0
    return min(max_repeats, int(available // (cost_a + cost_b)))


def extra_repeats(cost: float, available: float, remaining: int) -> int:
    if available <= 0:
        return 0
    return min(remaining, int(available // cost))


# --- records and costs ---------------------------------------------------------------------


def views_of(plan: dict) -> list[View]:
    return [View(**v) for v in plan["views"]]


def tasks_for(plan: dict, cfg: CNNConfig, repeats, base_seed: int, dev, gallery) -> list:
    out = []
    for r in repeats:
        for f in np.unique(dev.folds[r]):
            out.append(
                R.FoldTask(
                    config=cfg.to_dict(),
                    base_seed=base_seed,
                    repeat=int(r),
                    fold=int(f),
                    views=views_of(plan),
                    gallery=gallery,
                    pretrained=bool(plan.get("pretrained", True)),
                    pre_resize=float(plan.get("pre_resize", 2.0)),
                )
            )
    return out


def workers_for(plan: dict, cfg: CNNConfig, n_jobs: int) -> int:
    w = plan.get("workers", {})
    rule = w.get(cfg.backbone, w.get("default", n_jobs))
    if cfg.img_size > 224:
        rule = min(rule, w.get("large_images", rule))
    return max(1, min(n_jobs, int(rule)))


def record_of(plan, store, cfg: CNNConfig, repeats, base_seed, dev, variant=None) -> dict:
    from ..classical.run import trial_record

    variant = variant or plan["compare_variant"]
    oof = R.load_oof(store, cfg.hash(), base_seed, repeats, dev, variant)
    with warnings.catch_warnings():  # one repeat has no spread: acc_sd is NaN by design
        warnings.simplefilter("ignore", RuntimeWarning)
        rec = trial_record(oof, np.asarray(dev.labels))
    metas = [
        R.read_record(store, cfg.hash(), base_seed, r, int(f)).meta
        for r in repeats
        for f in np.unique(dev.folds[r])
    ]
    rec |= {
        "hash": cfg.hash(),
        "config": cfg.to_dict(),
        "base_seed": base_seed,
        "repeats": [int(r) for r in repeats],
        "fold_seconds": float(np.mean([m["fit_seconds"] + m["eval_seconds"] for m in metas])),
        "img_per_s": float(np.mean([m["img_per_s"] for m in metas])),
        "peak_rss_mb": float(np.max([m["peak_rss_mb"] for m in metas])),
    }
    return rec


def repeat_cost_hours(plan: dict, rec: dict, n_jobs: int, n_folds: int = 5) -> float:
    """Wall-clock hours of one more repeat of a config, from its measured fold-run time."""
    cfg = CNNConfig.from_dict(rec["config"])
    return n_folds * rec["fold_seconds"] / workers_for(plan, cfg, n_jobs) / 3600.0


def used_hours(store: Path) -> float:
    """Compute time spent so far: each record's seconds over the workers it shared the CPU with."""
    total = 0.0
    for side in Path(store).glob("*/s*/r*f*.json"):
        m = json.loads(side.read_text("utf-8"))
        total += (m["fit_seconds"] + m["eval_seconds"]) / max(1, int(m.get("workers", 1)))
    return total / 3600.0


# --- orchestration -------------------------------------------------------------------------


class SearchState:
    """Decisions and exports of the search, kept in ``<store>/state.json`` (so a resumed run
    reuses the budget plan it made) and exported to ``<out>/cnn/``."""

    def __init__(self, store: Path, out: Path) -> None:
        self.path = Path(store) / "state.json"
        self.out = Path(out) / "cnn"
        self.data = json.loads(self.path.read_text("utf-8")) if self.path.exists() else {}
        self.rows: list[dict] = []

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, indent=1, sort_keys=True) + "\n", "utf-8")
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / "selection.json").write_text(
            json.dumps(self.data, indent=1, sort_keys=True) + "\n", "utf-8"
        )
        if self.rows:
            pd.DataFrame(self.rows).to_csv(self.out / "screening.csv", index=False)

    def add_row(self, stage: str, label: str, rec: dict, factor=None, level=None) -> None:
        cfg = rec["config"]
        key = (stage, rec["hash"], rec["base_seed"], json.dumps(rec["repeats"]))
        self.rows = [
            r
            for r in self.rows
            if (r["stage"], r["config_hash"], r["base_seed"], r["repeats"]) != key
        ]
        self.rows.append(
            {
                "stage": stage,
                "label": label,
                "factor": "" if factor is None else factor,
                "level": "" if level is None else str(level),
                "backbone": cfg["backbone"],
                "config_hash": rec["hash"],
                "base_seed": rec["base_seed"],
                "repeats": json.dumps(rec["repeats"]),
                "acc_mean": rec["acc_mean"],
                "acc_sd": rec["acc_sd"],
                "bacc_mean": rec["bacc_mean"],
                "f1_mean": rec["f1_mean"],
                "train_acc": rec["train_acc"],
                "fold_seconds": rec["fold_seconds"],
                "img_per_s": rec["img_per_s"],
                "peak_rss_mb": rec["peak_rss_mb"],
                "img_size": cfg["img_size"],
                "epochs": cfg["epochs"],
                "lr": cfg["lr"],
                "fold_acc": json.dumps([round(x, 6) for x in rec["fold_acc"]]),
            }
        )


def _decision(sel: dict) -> dict:
    return {
        "chosen": sel["chosen"]["hash"],
        "best": sel["best"]["hash"],
        "tie_set": sel["tie_set"],
        "windows": {k: [round(v[0], 6), round(v[1], 6)] for k, v in sel["windows"].items()},
    }


class Search:
    def __init__(self, plan, dev, store: Path, out: Path, n_jobs: int, gallery=None, log=print):
        self.plan, self.dev, self.store, self.n_jobs, self.log = plan, dev, Path(store), n_jobs, log
        self.gallery = gallery or {}
        self.ratio = float(plan["test_train_ratio"])
        self.state = SearchState(store, out)
        self.n_folds = len(np.unique(dev.folds[0]))

    # running -------------------------------------------------------------------------------
    def run(self, cfgs: list[CNNConfig], repeats, base_seed=None) -> bool:
        """Run the fold-runs of ``cfgs``; False when paused before they all finished."""
        base_seed = self.plan["seed"] if base_seed is None else base_seed
        groups: dict[int, list] = {}
        for cfg in cfgs:
            w = workers_for(self.plan, cfg, self.n_jobs)
            for t in tasks_for(self.plan, cfg, repeats, base_seed, self.dev, self.gallery):
                t.workers = w
                groups.setdefault(w, []).append(t)
        done = True
        for w, tasks in sorted(groups.items(), reverse=True):
            status = R.run_tasks(tasks, self.dev, self.store, w)
            done &= all(s in ("done", "skipped") for s in status.values())
            if R.is_paused(self.store):
                return False
        return done

    def record(self, cfg: CNNConfig, repeats, base_seed=None) -> dict:
        base_seed = self.plan["seed"] if base_seed is None else base_seed
        return record_of(self.plan, self.store, cfg, repeats, base_seed, self.dev)

    # stages --------------------------------------------------------------------------------
    def c1(self) -> str | None:
        cfgs = c1_configs(self.plan)
        reps = self.plan["stages"]["C1"]["repeats"]
        if not self.run(cfgs, reps):
            return None
        recs = [self.record(c, reps) for c in cfgs]
        for c, rec in zip(cfgs, recs, strict=True):
            self.state.add_row("C1", f"R0 {c.backbone}", rec)
        sel = s2search.select(recs, self.ratio)
        winner = CNNConfig.from_dict(sel["chosen"]["config"]).backbone
        self.state.data["C1"] = _decision(sel) | {"backbone": winner}
        self.state.save()
        self.log(f"C1: {winner} (acc {sel['chosen']['acc_mean']:.4f})")
        return winner

    def c2(self, backbone: str) -> list[str] | None:
        plan, reps = self.plan, self.plan["stages"]["C2"]["repeats"]
        r0 = r0_config(plan, backbone)
        variants = c2_variants(plan, backbone)
        if not self.run([r0] + [v.config for v in variants], reps):
            return None
        r0_rec = self.record(r0, reps)
        self.state.add_row("C2", f"R0 {backbone}", r0_rec)
        pool = {r0.hash(): (r0, r0_rec)}
        by_factor: dict[str, dict] = {}
        for v in variants:
            rec = self.record(v.config, reps)
            pool[v.config.hash()] = (v.config, rec)
            by_factor.setdefault(v.factor, {None: r0_rec})[v.level] = rec
            self.state.add_row("C2", f"{v.factor}={v.level}", rec, v.factor, v.level)
        chosen = {f: choose(recs, self.ratio) for f, recs in by_factor.items()}
        edge = lr_edge(plan, chosen.get("lr_mult"))
        if edge is not None:
            cfg = make_config(plan, backbone, lr_mult=edge)
            if not self.run([cfg], reps):
                return None
            rec = self.record(cfg, reps)
            pool[cfg.hash()] = (cfg, rec)
            by_factor["lr_mult"][edge] = rec
            self.state.add_row("C2", f"lr_mult={edge} (edge step)", rec, "lr_mult", edge)
            chosen["lr_mult"] = choose(by_factor["lr_mult"], self.ratio)
        comb = combined_config(plan, backbone, chosen)
        if comb.hash() not in pool:
            if not self.run([comb], reps):
                return None
            rec = self.record(comb, reps)
            pool[comb.hash()] = (comb, rec)
            self.state.add_row("C2", "combined", rec)
        recs = [rec for _, rec in pool.values()]
        n_final = int(plan["stages"]["C3"]["finalists"])
        top = finalists(recs, self.ratio, n_final)
        self.state.data["C2"] = {
            "backbone": backbone,
            "chosen_levels": {k: v for k, v in chosen.items()},
            "lr_edge": edge,
            "combined": comb.hash(),
            "finalists": top,
            "pool": sorted(pool),
        }
        self.state.save()
        self.log(f"C2: chosen levels {chosen}; finalists {top}")
        return top

    def budget(self, finalist_recs: list[dict]) -> dict:
        if "budget" in self.state.data:
            return self.state.data["budget"]
        plan = self.plan
        costs = [repeat_cost_hours(plan, r, self.n_jobs, self.n_folds) for r in finalist_recs]
        n_seeds = len(plan["stages"]["seeds"]["base_seeds"]) * len(
            plan["stages"]["seeds"]["repeats"]
        )
        final_seeds = len(plan["stages"].get("final", {}).get("seeds", [plan["seed"]]))
        reserve = 1.1 * (max(costs) * n_seeds + max(costs) / self.n_folds * final_seeds * 1.25)
        used = used_hours(self.store)
        available = float(plan["budget_hours"]) - used - reserve
        max_rep = len(plan["stages"]["C3"]["repeats"])
        both = fresh_repeats_both(costs[0], costs[1], available, max_rep) if len(costs) > 1 else 0
        self.state.data["budget"] = {
            "cost_hours_per_repeat": costs,
            "used_hours": used,
            "reserve_hours": reserve,
            "available_hours": available,
            "fresh_repeats_both": both,
            "planned_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        }
        self.state.save()
        return self.state.data["budget"]

    def _before_deadline(self, hours: float) -> bool:
        deadline = dt.datetime.fromisoformat(self.plan["freeze_date"])
        reserve = self.state.data["budget"]["reserve_hours"]
        return dt.datetime.now(dt.UTC) + dt.timedelta(hours=hours + reserve) <= deadline

    def c3(self, top: list[str]) -> dict | None:
        plan, reps0 = self.plan, self.plan["stages"]["C2"]["repeats"]
        fresh = [int(r) for r in plan["stages"]["C3"]["repeats"]]
        cfgs = {h: self._config(h) for h in top}
        recs0 = [self.record(cfgs[h], reps0) for h in top]
        budget = self.budget(recs0)
        costs = budget["cost_hours_per_repeat"]
        k = budget["fresh_repeats_both"] if len(top) > 1 else 0
        ran = self.state.data.get("C3", {}).get("pairs_run", [])
        for r in fresh[:k]:
            if r not in ran and not self._before_deadline(sum(costs)):
                break
            if not self.run(list(cfgs.values()), [r]):
                return None
            ran = sorted(set(ran) | {r})
            self.state.data.setdefault("C3", {})["pairs_run"] = ran
            self.state.save()
        if ran:
            fresh_recs = [self.record(cfgs[h], ran) for h in top]
            for h, rec in zip(top, fresh_recs, strict=True):
                self.state.add_row("C3", f"finalist {h} fresh", rec)
            winner = decide_finalists(fresh_recs[0], fresh_recs[1], self.ratio)
            sel = s2search.select(fresh_recs, self.ratio)
            decision = _decision(sel)
        else:
            winner, decision = (
                top[0],
                {"chosen": top[0], "note": "no fresh repeat fitted the budget"},
            )
        w_cost = costs[top.index(winner)]
        remaining = [r for r in fresh if r not in ran]
        avail = float(plan["budget_hours"]) - used_hours(self.store) - budget["reserve_hours"]
        extra = remaining[: extra_repeats(w_cost, avail, len(remaining))]
        done_extra = []
        for r in extra:
            if not self._before_deadline(w_cost):
                break
            if not self.run([cfgs[winner]], [r]):
                return None
            done_extra.append(r)
        repeats = sorted(set(reps0) | set(ran) | set(done_extra))
        rec = self.record(cfgs[winner], repeats)
        self.state.add_row("C3", "winner", rec)
        self.state.data["C3"] = {
            "finalists": top,
            "pairs_run": ran,
            "decision": decision,
            "winner": winner,
            "winner_repeats": repeats,
        }
        self.state.save()
        self.log(f"C3: winner {winner} on repeats {repeats} (acc {rec['acc_mean']:.4f})")
        return self.state.data["C3"]

    def seeds(self, winner: str) -> bool:
        st = self.plan["stages"]["seeds"]
        cfg = self._config(winner)
        for s in st["base_seeds"]:
            if not self.run([cfg], st["repeats"], base_seed=int(s)):
                return False
        rows = []
        for s in [self.plan["seed"], *st["base_seeds"]]:
            rec = self.record(cfg, st["repeats"], base_seed=int(s))
            self.state.add_row("seeds", f"seed {s}", rec)
            rows.append({"base_seed": int(s), "acc": rec["acc_mean"], "bacc": rec["bacc_mean"]})
        self.state.data["seeds"] = {"winner": winner, "repeats": st["repeats"], "per_seed": rows}
        self.state.save()
        return True

    def _config(self, h: str) -> CNNConfig:
        for side in self.store.glob(f"{h}/s*/r*f*.json"):
            return CNNConfig.from_dict(json.loads(side.read_text("utf-8"))["config"])
        raise KeyError(f"no record of config {h}")

    def all(self) -> str:
        backbone = self.c1()
        if backbone is None:
            return "paused"
        top = self.c2(backbone)
        if top is None:
            return "paused"
        c3 = self.c3(top)
        if c3 is None:
            return "paused"
        return "done" if self.seeds(c3["winner"]) else "paused"


def choose_tta(plan, store, cfg: CNNConfig, repeats, dev, ratio: float) -> dict:
    """D20 among the pre-listed TTA variants, on the frozen training config's repeats."""
    recs = []
    for name, views in plan["variants"].items():
        rec = record_of(plan, store, cfg, repeats, plan["seed"], dev, variant=views)
        rec = rec | {"hash": name, "config": {"variant": name, "views": views}}
        recs.append(rec)
    sel = s2search.select(recs, ratio)
    return {
        "chosen": sel["chosen"]["hash"],
        "views": plan["variants"][sel["chosen"]["hash"]],
        "decision": _decision(sel),
        "acc": {r["hash"]: r["acc_mean"] for r in recs},
        "bacc": {r["hash"]: r["bacc_mean"] for r in recs},
    }
