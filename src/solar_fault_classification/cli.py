"""Command-line entry point: `uv run --no-sync solar-fault <command>` in an installed copy (see the
README), or `uv run solar-fault <command>` in the full development environment."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .paths import (
    INTERIM,
    PROCESSED,
    RAW_IMAGES,
    RAW_ZIP,
    RESULTS,
)
from .runtime import pin_math_threads


def _fetch_assets(args: argparse.Namespace) -> int:
    from .assets import fetch_all

    rows = fetch_all(record=args.record, only=args.only)
    for r in rows:
        print(f"{r['status']:>10}  {r['family']:<14} {r['file']:<34} {r['bytes'] / 1e6:8.1f} MB")
    return 0


def _extract_raw(args: argparse.Namespace) -> int:
    from .data.raw import extract_raw

    n = extract_raw(Path(args.zip), Path(args.dest))
    print(f"extracted {n} files into {args.dest}")
    return 0


def _raw_manifest(args: argparse.Namespace) -> int:
    from .data.raw import write_manifest

    out = write_manifest(Path(args.root), Path(args.out))
    print(f"wrote {out}")
    return 0


def _audit_data(args: argparse.Namespace) -> int:
    from .data.audit import run_audit

    summary = run_audit(out=Path(args.out), cache=Path(args.cache))
    for k, v in summary.items():
        print(f"{k:>18}: {v}")
    return 0


def _review(args: argparse.Namespace) -> int:
    from .data import review_workflow as rw

    if args.action == "template":
        print(f"{len(rw.make_image_template())} contents in {rw.IMAGE_REVIEW}")
    elif args.action == "image-sheets":
        print(f"{len(rw.render_image_sheets())} sheets in {rw.SHEETS / 'images'}")
    elif args.action == "pair-sheets":
        index, paths = rw.render_pair_sheets(
            args.sort, args.asc, args.start, args.count, args.where, args.name
        )
        print(f"{index}\n" + "\n".join(str(x) for x in paths))
    elif args.action == "record-images":
        text = Path(args.file).read_text(encoding="utf-8") if args.file else args.text
        done = rw.record_images(text, args.pass_no, args.trigger)
        print(f"recorded {len(done)} images")
    elif args.action == "record-pairs":
        rng = tuple(int(x) for x in args.range.split("-")) if args.range else None
        new = rw.record_pairs(Path(args.batch), args.verdicts, args.note, rng)  # type: ignore[arg-type]
        print(new["verdict"].value_counts().to_string())
    elif args.action == "pass2-confirm":
        print(f"confirmed {rw.pass2_confirm(args.ids.split(','))} contents")
    elif args.action == "fullres":
        for path in rw.render_fullres(args.ids.split(","), args.name):
            print(path)
    return 0


def _audit_flags(args: argparse.Namespace) -> int:
    from .data.flags import run_flags
    from .data.review_workflow import IMAGE_REVIEW, PAIR_REVIEW

    df = run_flags(IMAGE_REVIEW, PAIR_REVIEW, out=Path(args.out))
    cols = [
        "cleanlab_issue",
        "datalab_outlier",
        "cleanvision_issue",
        "clip_disagree",
        "clip_not_pv_flag",
        "any_flag",
    ]
    print(df[cols].sum().to_string())
    return 0


def _prepare_data(args: argparse.Namespace) -> int:
    import json

    from .data.build import run_build

    result = run_build(
        out=Path(args.out),
        figures=not args.no_figures,
        shortcuts=not args.no_shortcuts,
        refreeze=args.refreeze,
    )
    print(json.dumps(result, indent=2, default=str))
    return 0


def _cache(arg: str) -> Path | None:
    return None if arg == "none" else Path(arg)


def _features(args: argparse.Namespace) -> int:
    from .classical.run import run_features

    keys = args.keys.split(",") if args.keys else None
    out = Path(args.out)
    table = run_features(out, out / "data", _cache(args.feature_cache), keys, args.stage)
    print(table[["feature", "dim"]].to_string(index=False))
    return 0


def _train_classical(args: argparse.Namespace) -> int:
    import json

    from .classical import run

    out = Path(args.out)
    if args.search:
        result = run.run_search(
            out, out / "data", _cache(args.feature_cache), args.stage, args.n_jobs
        )
        print(json.dumps(result, indent=2, default=str)[:4000])
        if args.freeze and args.stage != "screen":
            for path in run.run_freeze(out, args.refreeze):
                print(f"frozen {path}")
        return 0
    if args.freeze:
        for path in run.run_freeze(out, args.refreeze):
            print(f"frozen {path}")
        return 0
    accs = run.train_final(
        out,
        out / "data",
        _cache(args.feature_cache),
        not args.no_figures,
        args.n_jobs,
        strict=not args.no_strict,
    )
    print(json.dumps(accs, indent=2))
    return 0


def _train_cnn(args: argparse.Namespace) -> int:
    import json

    from .cnn import run

    out = Path(args.out)
    if args.pause:
        print(f"pause flag set: {run.pause()} (running fits stop after their current epoch)")
        return 0
    if args.resume:
        run.resume()
        print("pause flag cleared; rerun the search command to continue")
        return 0
    if args.status:
        print(json.dumps(run.status(), indent=2))
        return 0
    if args.pilot:
        run.pilot(out)
        return 0
    if args.search:
        result = run.run_search(args.stage, args.n_jobs, out)
        print(f"search: {result}")
        return 0
    if args.freeze:
        print(f"frozen {run.freeze_cnn(args.refreeze, out)}")
        return 0
    print(json.dumps(run.train_final(out, args.n_jobs, check=not args.no_check), indent=2))
    return 0


def _predict(args: argparse.Namespace) -> int:
    from .predict import predict_folder, write_predictions

    out = Path(args.out)
    if out.exists() and not args.overwrite:
        raise SystemExit(f"{out} exists; pass --overwrite to replace it")
    df = predict_folder(Path(args.folder), args.model, require_images=True)
    write_predictions(df, out)
    ok = df["status"].str.startswith("ok")
    print(
        f"{int(ok.sum())} images predicted with {df['model_id'].iloc[0]}, "
        f"{int((~ok).sum())} files skipped -> {out}"
    )
    if ok.any():
        print(df.loc[ok, "pred"].value_counts().to_string())
    return 0


def _explain(args: argparse.Namespace) -> int:
    import json

    from .cnn.run import run_explain

    print(json.dumps(run_explain(Path(args.out)), indent=2))
    return 0


def _select_models(args: argparse.Namespace) -> int:
    import json

    from .selection import run_selection

    out = Path(args.out)
    choice = run_selection(out, out / "data")
    print(json.dumps({k: choice[k] for k in ("default_model", "main_nn_model", "repeats")}))
    return 0


def _freeze_manifest(args: argparse.Namespace) -> int:
    import json

    import yaml

    from . import manifest as mf

    if args.verify or args.files_only:
        manifest = yaml.safe_load(mf.MANIFEST.read_text("utf-8"))
        problems = mf.verify_manifest(manifest, fingerprints=not args.files_only)
        what = "model files" if args.files_only else "manifest"
        print("\n".join(problems) if problems else f"{what} verified: 0 mismatches")
        return 1 if problems else 0
    existing = [str(p) for p in (mf.MANIFEST, mf.FROZEN_MD) if Path(p).exists()]
    if existing and not args.refreeze:
        raise SystemExit(
            f"the frozen record exists ({', '.join(existing)}); rewriting it needs --refreeze"
        )
    out = Path(args.out)
    choice = json.loads((out / "selection" / "choice.json").read_text("utf-8"))
    manifest = mf.build_manifest(choice, mf.model_ids())
    print(f"wrote {mf.write_manifest(manifest)}")
    print(f"wrote {mf.write_frozen_md(manifest, out / 'selection')}")
    return 0


def _evaluate_test(args: argparse.Namespace) -> int:
    import json

    from .holdout import evaluate_test

    out = Path(args.out)
    summary = evaluate_test(
        out,
        out / "data",
        fingerprints=not args.no_fingerprints,
        rerun_reason=args.rerun_reason,
        figures=not args.no_figures,
    )
    print(json.dumps(summary, indent=2))
    return 0


def _figures(args: argparse.Namespace) -> int:
    """Redraw the S3 figures from what is saved (records and tables): no training, no test read."""
    import json

    from .cnn import run as cnn_run
    from .viz import cnn_figures, compare_figures

    out, which, done = Path(args.out), args.set, {}
    if which in ("selection", "all") and (out / "selection" / "metrics_summary.csv").exists():
        done["selection"] = len(compare_figures.make_selection_figures(out))
    if which in ("test", "all") and (out / "test" / "metrics_summary.csv").exists():
        done["test"] = len(compare_figures.make_test_figures(out))
    if which in ("cnn", "all"):
        done["cnn"] = len(cnn_run.redraw_cnn_figures(out))
    if which in ("explain", "all"):
        from .classical import data as cdata

        done["explain"] = len(cnn_figures.occlusion_sheets(out, cdata.load_dev(out / "data")))
    print(json.dumps(done))
    return 0


def _test_errors(args: argparse.Namespace) -> int:
    from .holdout import ERROR_REVIEW_CSV, error_causes, error_review_sheets, redraw_error_gallery
    from .predict import default_model_id

    tdir = Path(args.out) / "test"
    if args.sheets:
        sheets = error_review_sheets(tdir, Path(args.sheets), default_model_id())
        print(f"{len(sheets)} review sheets in {args.sheets}")
        return 0
    if args.gallery:
        fig_dir = Path(args.out) / "figures" / "test"
        sheets = redraw_error_gallery(tdir, fig_dir, default_model_id())
        print(f"{len(sheets)} test_errors sheets in {fig_dir}")
        return 0
    out = error_causes(ERROR_REVIEW_CSV, tdir, default_model_id())
    print(out.groupby("cause").size().to_string())
    return 0


def _pipeline(args: argparse.Namespace) -> int:
    """data/raw -> S1 tables -> S2 models -> CNN final fits -> (unlocked) the test evaluation."""
    import json
    import os

    import yaml

    from . import preflight
    from .classical.run import train_final
    from .cnn import run as cnn_run
    from .data import dataset
    from .data.build import run_build

    out = Path(args.out)
    strict = not args.no_strict
    preflight.require_pipeline_ready(out, strict)  # seconds, not hours, to find a missing input
    run_build(out=out, figures=not args.no_figures, shortcuts=True, refreeze=False)
    accs = train_final(
        out,
        out / "data",
        _cache(args.feature_cache),
        not args.no_figures,
        args.n_jobs,
        strict=strict,
    )
    print(json.dumps(accs, indent=2))
    same = out.resolve() == RESULTS.resolve()
    models_root = None if same else out / "models"
    cache = None if same else out / "image-cache"  # the check resizes again from data/raw
    shas = cnn_run.train_final(out, args.n_jobs, image_cache=cache, check=strict)
    print(json.dumps(shas, indent=2))
    if os.environ.get(dataset.UNLOCK_ENV) != "1":
        print(f"stopping before the test set ({dataset.UNLOCK_ENV} is not set)")
        return 0
    from . import manifest as mf
    from .holdout import evaluate_test, reproduction_check

    manifest = yaml.safe_load(mf.MANIFEST.read_text("utf-8"))
    if models_root is not None:
        problems = reproduction_check(manifest, models_root)
        if problems:
            raise SystemExit("retrained models differ from the frozen ones: " + "; ".join(problems))
        purpose = (
            "S3 one-command pipeline check (D33): the frozen configs retrained from data/raw "
            "reproduce the official test numbers; no decision uses this read"
        )
        evaluate_test(
            out,
            out / "data",
            manifest=manifest,
            verify=False,
            purpose=purpose,
            models_root=models_root,
            figures=not args.no_figures,
            test_cache=out / "features-test",  # recomputed: not the official run's cache
        )
    else:
        evaluate_test(out, out / "data", figures=not args.no_figures)
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Every ``solar-fault`` command and option."""
    p = argparse.ArgumentParser(prog="solar-fault", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("fetch-assets", help="download pinned weights and fonts (verified)")
    s.add_argument("--record", action="store_true", help="record hashes of new font files")
    s.add_argument("--only", default=None, help="'fonts', 'backbones' or one backbone key")
    s.set_defaults(func=_fetch_assets)

    s = sub.add_parser("extract-raw", help="extract the dataset zip without system junk")
    s.add_argument("--zip", default=str(RAW_ZIP))
    s.add_argument("--dest", default=str(RAW_IMAGES.parent))
    s.set_defaults(func=_extract_raw)

    s = sub.add_parser("raw-manifest", help="write a per-file SHA-256 manifest of the raw images")
    s.add_argument("--root", default=str(RAW_IMAGES))
    s.add_argument("--out", default=str(RAW_IMAGES.parents[2] / "interim" / "raw_manifest.csv"))
    s.set_defaults(func=_raw_manifest)

    s = sub.add_parser(
        "audit-data",
        help="S1 audit: inventory, exact copies, near-duplicate candidates and calibration",
    )
    s.add_argument("--out", default=str(RESULTS), help="results folder (CSVs go to <out>/data)")
    s.add_argument("--cache", default=str(INTERIM / "s1"), help="thumbnails and embeddings")
    s.set_defaults(func=_audit_data)

    s = sub.add_parser(
        "prepare-data",
        help="S1 build: cleaned image list, train/test split, CV folds, tables and figures",
    )
    s.add_argument("--out", default=str(RESULTS), help="results folder (data/ and figures/)")
    s.add_argument("--no-figures", action="store_true")
    s.add_argument("--no-shortcuts", action="store_true", help="skip the shortcut statistics")
    s.add_argument("--refreeze", action="store_true", help="accept a changed split fingerprint")
    s.set_defaults(func=_prepare_data)

    s = sub.add_parser("audit-flags", help="S1 tool flags for the second look (after pass 1)")
    s.add_argument("--out", default=str(RESULTS))
    s.set_defaults(func=_audit_flags)

    s = sub.add_parser("review", help="S1 review: review files, contact sheets, verdicts")
    s.add_argument(
        "action",
        choices=[
            "template",
            "image-sheets",
            "pair-sheets",
            "record-images",
            "record-pairs",
            "fullres",
            "pass2-confirm",
        ],
    )
    s.add_argument("--sort", default="cos_global", help="pair-sheets: candidate column to sort")
    s.add_argument("--asc", action="store_true", help="pair-sheets: ascending (e.g. phash_d)")
    s.add_argument("--start", type=int, default=0)
    s.add_argument("--count", type=int, default=48)
    s.add_argument("--where", default=None, help="pair-sheets: pandas query on candidates")
    s.add_argument("--name", default=None, help="sheet folder name")
    s.add_argument("--file", default=None, help="record-images: text file of review lines")
    s.add_argument("--text", default="", help="record-images: review lines")
    s.add_argument("--pass-no", default="1")
    s.add_argument("--trigger", default="")
    s.add_argument("--batch", default=None, help="record-pairs: batch index CSV")
    s.add_argument("--verdicts", default="", help="record-pairs: e.g. '3:p:crop 5:s'")
    s.add_argument("--note", default="")
    s.add_argument("--range", default="", help="record-pairs: pair numbers on the sheet, e.g. 1-15")
    s.add_argument("--ids", default="", help="fullres: comma-separated content IDs")
    s.set_defaults(func=_review)

    s = sub.add_parser("features", help="S2: extract and cache features of the development images")
    s.add_argument("--out", default=str(RESULTS), help="results folder (reads <out>/data)")
    s.add_argument("--keys", default=None, help="comma-separated feature keys (default: all)")
    s.add_argument("--stage", default=None, help="only catalog entries of this stage, e.g. A1")
    s.add_argument("--feature-cache", default=str(PROCESSED / "features"), help="'none' = no cache")
    s.set_defaults(func=_features)

    s = sub.add_parser(
        "train-classical",
        help="S2: retrain the frozen LR/SVM/k-NN/DT/MLP configs and write validation results "
        "(searches only with --search)",
    )
    s.add_argument("--out", default=str(RESULTS), help="results folder (reads <out>/data)")
    s.add_argument("--search", action="store_true", help="run the (resumable) searches")
    s.add_argument("--stage", choices=["screen", "all"], default="all", help="with --search")
    s.add_argument("--freeze", action="store_true", help="freeze the selected configs")
    s.add_argument("--refreeze", action="store_true", help="allow replacing frozen configs")
    s.add_argument("--no-figures", action="store_true")
    s.add_argument("--n-jobs", type=int, default=4, help="worker processes (same results)")
    s.add_argument("--feature-cache", default=str(PROCESSED / "features"), help="'none' = no cache")
    s.add_argument(
        "--no-strict",
        action="store_true",
        help="log, do not stop on, an OOF accuracy that differs from the frozen evidence "
        "(other platforms)",
    )
    s.set_defaults(func=_train_classical)

    s = sub.add_parser(
        "train-cnn",
        help="S3: fit the frozen CNN (default), or --search / --pause / --resume / --status / "
        "--freeze / --pilot",
    )
    s.add_argument("--out", default=str(RESULTS), help="results folder (reads <out>/data)")
    s.add_argument("--search", action="store_true", help="run the pre-registered search")
    s.add_argument("--stage", choices=["C1", "rest", "all"], default="all", help="with --search")
    s.add_argument("--n-jobs", type=int, default=3, help="worker processes (same results)")
    s.add_argument("--pause", action="store_true", help="stop running fits after their epoch")
    s.add_argument("--resume", action="store_true", help="clear the pause flag")
    s.add_argument("--status", action="store_true", help="records, checkpoints, hours used")
    s.add_argument("--freeze", action="store_true", help="freeze the search winner (with TTA)")
    s.add_argument("--refreeze", action="store_true", help="allow replacing the frozen CNN")
    s.add_argument("--pilot", action="store_true", help="time and memory only (no scores)")
    s.add_argument("--no-check", action="store_true", help="skip the one-fold bit-identity check")
    s.set_defaults(func=_train_cnn)

    s = sub.add_parser(
        "predict", help="predict every image in a folder (any names, sizes and extensions)"
    )
    s.add_argument("folder", help="folder of images (searched recursively)")
    s.add_argument("--model", default="default", help="model id, or 'default' (the chosen one)")
    s.add_argument("--out", default="predictions.csv", help="CSV to write")
    s.add_argument("--overwrite", action="store_true", help="replace an existing --out file")
    s.set_defaults(func=_predict)

    s = sub.add_parser("explain", help="S3: Grad-CAM sanity check and MLP occlusion maps")
    s.add_argument("--out", default=str(RESULTS))
    s.set_defaults(func=_explain)

    s = sub.add_parser("select-models", help="S3: validation comparison; main NN and default model")
    s.add_argument("--out", default=str(RESULTS), help="results folder (reads <out>/data)")
    s.set_defaults(func=_select_models)

    s = sub.add_parser(
        "freeze-manifest", help="S3: write configs/models/manifest.yaml and docs/frozen.md"
    )
    s.add_argument("--out", default=str(RESULTS))
    s.add_argument("--verify", action="store_true", help="check every file hash and fingerprint")
    s.add_argument(
        "--files-only",
        action="store_true",
        help="with --verify: only the file hashes (models, weights, uv.lock, configs); needs no "
        "raw pictures",
    )
    s.add_argument(
        "--refreeze", action="store_true", help="allow replacing an existing manifest and frozen.md"
    )
    s.set_defaults(func=_freeze_manifest)

    s = sub.add_parser(
        "evaluate-test",
        help="S3: the one-time test evaluation of every frozen model (needs the unlock variable)",
    )
    s.add_argument("--out", default=str(RESULTS))
    s.add_argument("--rerun-reason", default=None, help="required for a second run; logged")
    s.add_argument("--no-fingerprints", action="store_true", help="check file hashes only")
    s.add_argument("--no-figures", action="store_true")
    s.set_defaults(func=_evaluate_test)

    s = sub.add_parser(
        "figures", help="S3: redraw the CNN, selection, test and occlusion figures (no test read)"
    )
    s.add_argument("--out", default=str(RESULTS))
    s.add_argument("--set", choices=["all", "cnn", "selection", "test", "explain"], default="all")
    s.set_defaults(func=_figures)

    s = sub.add_parser(
        "test-errors",
        help="S3: join configs/models/test_error_review.csv (one cause per wrong test image)",
    )
    s.add_argument("--out", default=str(RESULTS))
    s.add_argument(
        "--sheets", default=None, help="write the review sheets to this folder instead (D42)"
    )
    s.add_argument(
        "--gallery",
        action="store_true",
        help="redraw figures/test/test_errors_*.png from the saved maps (no model, no scoring)",
    )
    s.set_defaults(func=_test_errors)

    s = sub.add_parser(
        "pipeline",
        help="rebuild everything from data/raw: prepare-data, train-classical, train-cnn, and "
        "(with SOLAR_FAULT_TEST_UNLOCK=1) evaluate-test",
    )
    s.add_argument("--out", required=True, help="output folder, e.g. runs/rerun (not results)")
    s.add_argument("--no-figures", action="store_true")
    s.add_argument("--n-jobs", type=int, default=4)
    s.add_argument("--feature-cache", default=str(PROCESSED / "features"), help="'none' = no cache")
    s.add_argument(
        "--no-strict",
        action="store_true",
        help="skip the bit-identity checks against the frozen record (they hold on macOS arm64 "
        "with the locked versions); log OOF differences instead of stopping",
    )
    s.set_defaults(func=_pipeline)

    return p


def main(argv: list[str] | None = None) -> int:
    pin_math_threads()  # before numpy loads: results are bit-identical for any worker count
    args = build_parser().parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
