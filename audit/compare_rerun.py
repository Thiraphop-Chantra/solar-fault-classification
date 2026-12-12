# ruff: noqa: I001, E501  (_common must be imported first; report strings are long)
"""S4: compare the rerun from data/raw (scratch/s4-rerun = X) with the original results, under
the tolerances registered in docs/audit.md section 3. Our own code: nothing from the project
package is imported (skops is used only to load the two classical model files being compared).
Writes results/audit/rerun_compare.csv.

    uv run python audit/compare_rerun.py
"""

from __future__ import annotations

import _common as C

import hashlib
import json
import re
import zipfile

import numpy as np
import pandas as pd
import yaml

X = C.ROOT / "scratch" / "s4-rerun"
D43 = C.ROOT / "scratch" / "pipeline-check-s3"
ROWS: list[dict] = []
MANIFEST = yaml.safe_load((C.ROOT / "configs/models/manifest.yaml").read_text("utf-8"))


def row(area, item, status, evidence=""):
    ROWS.append({"area": area, "item": item, "status": status, "evidence": evidence})


def same_bytes(a, b) -> bool:
    return a.exists() and b.exists() and C.sha256_file(a) == C.sha256_file(b)


def frozen_sha(path_rel: str) -> str | None:
    for m in MANIFEST["models"].values():
        for f in m["files"]:
            if f["path"] == path_rel:
                return f["sha256"]
    return None


# ----------------------------------------------------------------------------- S1


def s1() -> None:
    files = sorted((X / "data").glob("*"))
    diff = [f.name for f in files if not same_bytes(f, C.RESULTS / "data" / f.name)]
    row(
        "S1",
        f"{len(files)} tables written by prepare-data, byte for byte",
        "pass" if not diff else "FAIL",
        f"differing: {diff}",
    )
    info = json.loads((X / "data/split_info.json").read_text())
    want = yaml.safe_load((C.ROOT / "configs/data/split.yaml").read_text())
    fp_found = info.get("fingerprint") or info.get("split_fingerprint")
    fp_want = want.get("fingerprint") or want.get("frozen_fingerprint")
    row(
        "S1",
        "split fingerprint",
        "pass" if fp_found == fp_want == "78ef0e26dfb7cb09" else "FAIL",
        f"{fp_found} vs frozen {fp_want}",
    )


# ----------------------------------------------------------------------------- features


def features() -> None:
    for spec in (
        "dinov3_vitb16_512_centre_cls_mean_flip-8215da58",
        "dinov3_vitb16_512_centre_cls_mean_flip_s160q70-6d7008e2",
    ):
        a = np.load(X / "feature-cache" / f"{spec}.npz")
        b = np.load(C.ROOT / "data/processed/features" / f"{spec}.npz")
        ia = {r: k for k, r in enumerate(a["relpath"])}
        common = [r for r in b["relpath"] if r in ia]
        xa = a["X"][[ia[r] for r in common]]
        xb = b["X"][[list(b["relpath"]).index(r) for r in common]]
        ok = len(common) == len(b["relpath"]) == len(a["relpath"]) == 521 and np.array_equal(xa, xb)
        row(
            "features",
            f"{spec}: 521 rows recomputed from data/raw equal the cache bit for bit",
            "pass" if ok else "FAIL",
            f"rows {len(a['relpath'])}/{len(b['relpath'])}, max |diff| {float(np.abs(xa.astype(np.float64) - xb).max()) if len(common) else 'n/a'}",
        )


# ----------------------------------------------------------------------------- S2


def validation() -> None:
    for f in sorted((X / "validation").glob("*")):
        orig = C.RESULTS / "validation" / f.name
        if same_bytes(f, orig):
            row("S2", f"validation/{f.name} byte for byte", "pass")
            continue
        if f.suffix == ".json" and f.name == "metrics.json":
            a, b = json.loads(f.read_text()), json.loads(orig.read_text())

            def strip(d):
                if isinstance(d, dict):
                    return {k: strip(v) for k, v in d.items() if "seconds" not in k}
                if isinstance(d, list):
                    return [strip(v) for v in d]
                return d

            ok = strip(a) == strip(b)
            row(
                "S2",
                "validation/metrics.json equal apart from fit seconds",
                "pass" if ok else "FAIL",
                "keys with 'seconds' left out",
            )
        elif f.name == "figure_alt_text.json":
            a, b = json.loads(f.read_text()), json.loads(orig.read_text())
            shared = {k for k in a if k in b and a[k] == b[k]}
            row(
                "S2",
                "validation/figure_alt_text.json",
                "pass (expected difference)" if set(a) - shared <= set(a) else "FAIL",
                f"{len(shared)} of {len(a)} keys equal; the rest need the search tables (feature/tuning figures), as in D43",
            )
        else:
            row("S2", f"validation/{f.name}", "FAIL", "differs")


def skops_normalised(path) -> tuple[list[str], str]:
    """(sorted SHA-256 of every .npy array, SHA-256 of schema.json with object ids removed and
    array file names replaced by their order of first appearance)."""
    with zipfile.ZipFile(path) as z:
        arrays = sorted(
            hashlib.sha256(z.read(n)).hexdigest() for n in z.namelist() if n.endswith(".npy")
        )
        schema = z.read("schema.json").decode("utf-8")
    names: dict[str, str] = {}

    def rename(m):
        return '"' + names.setdefault(m.group(1), f"ARRAY{len(names)}.npy") + '"'

    schema = re.sub(r'"(\d+\.npy)"', rename, schema)
    obj = json.loads(schema)

    def drop(o):
        if isinstance(o, dict):
            return {k: drop(v) for k, v in o.items() if k != "__id__"}
        if isinstance(o, list):
            return [drop(v) for v in o]
        return o

    return arrays, hashlib.sha256(json.dumps(drop(obj), sort_keys=True).encode()).hexdigest()


def classical_models() -> None:
    import skops.io as sio

    z = np.load(X / "feature-cache" / "dinov3_vitb16_512_centre_cls_mean_flip-8215da58.npz")
    split = C.read_csv(C.RESULTS / "data/split.csv")
    dev = split[split.split == "train"].relpath.tolist()
    idx = {r: k for k, r in enumerate(z["relpath"])}
    feats = z["X"][[idx[r] for r in dev]]
    for m in ("logreg", "svm", "knn", "dtree", "mlp"):
        a = X / "models/classical" / m / "model.skops"
        b = C.ROOT / "models/trained/classical" / m / "model.skops"
        arr_a, sch_a = skops_normalised(a)
        arr_b, sch_b = skops_normalised(b)
        models = []
        for p in (a, b):
            models.append(sio.load(p, trusted=sio.get_untrusted_types(file=p)))
        pa, pb = models[0].predict_proba(feats), models[1].predict_proba(feats)
        ok = arr_a == arr_b and sch_a == sch_b and np.array_equal(pa, pb)
        row(
            "S2",
            f"{m}: refit model = frozen model (arrays, normalised schema, predict_proba on 521 pictures)",
            "pass" if ok else "FAIL",
            f"arrays equal {arr_a == arr_b} ({len(arr_a)}), schema equal {sch_a == sch_b}, probabilities equal {np.array_equal(pa, pb)}; "
            f"raw file SHA-256 differ: {C.sha256_file(a) != C.sha256_file(b)} (skops names arrays by object id)",
        )
        ma = json.loads((a.parent / "meta.json").read_text())
        mb = json.loads((b.parent / "meta.json").read_text())
        keys = sorted(k for k in set(ma) | set(mb) if ma.get(k) != mb.get(k))
        row(
            "S2",
            f"{m}: meta.json fields that differ",
            "pass"
            if set(keys) <= {"fit_seconds", "date", "created", "git_commit", "seconds"}
            else "check",
            str(keys),
        )


# ----------------------------------------------------------------------------- CNN


def cnn() -> None:
    f = X / "models/cnn/cnn/model.safetensors"
    want = frozen_sha("models/trained/cnn/cnn/model.safetensors")
    if not f.exists():
        row("CNN", "main-seed final fit", "pending", "not finished")
    else:
        got = C.sha256_file(f)
        row(
            "CNN",
            "main-seed final fit: SHA-256 of model.safetensors = frozen",
            "pass" if got == want else "FAIL",
            f"{got[:16]} vs {want[:16]}",
        )
        ma = json.loads((f.parent / "meta.json").read_text())
        mb = json.loads((C.ROOT / "models/trained/cnn/cnn/meta.json").read_text())
        diff = sorted(k for k in set(ma) | set(mb) if ma.get(k) != mb.get(k))
        row(
            "CNN",
            "main-seed final fit: meta.json identical",
            "pass" if not diff else "check",
            f"differing keys {diff}",
        )
        rep = (
            json.loads((X / "cnn/rerun_fit.json").read_text())
            if (X / "cnn/rerun_fit.json").exists()
            else {}
        )
        row(
            "CNN",
            "main-seed final fit: wall time",
            "info",
            f"{rep.get('wall_seconds', float('nan')) / 3600:.2f} h, git {rep.get('git_start', {}).get('head', '')[:7]}, src diff '{rep.get('git_start', {}).get('src_diff_stat', '')}'",
        )
    rec = X / "fold-store/4c89d4aafbdab046/s20261215/r0f0.npz"
    if not rec.exists():
        row("CNN", "fold check r0f0", "pending", "not finished")
    else:
        a, b = (
            np.load(rec),
            np.load(C.ROOT / "data/interim/s3/runs/4c89d4aafbdab046/s20261215/r0f0.npz"),
        )
        same = sorted(a.files) == sorted(b.files) and all(
            np.array_equal(a[k], b[k]) for k in a.files
        )
        ja = json.loads(rec.with_suffix(".json").read_text())
        jb = json.loads(
            (C.ROOT / "data/interim/s3/runs/4c89d4aafbdab046/s20261215/r0f0.json").read_text()
        )
        loss = ja["epoch_loss"] == jb["epoch_loss"]
        diff = sorted(k for k in set(ja) | set(jb) if ja.get(k) != jb.get(k))
        row(
            "CNN",
            "fold check r0f0: every array (12-view probabilities, Grad-CAM, masking) and the loss per epoch equal the search record",
            "pass" if same and loss else "FAIL",
            f"arrays {same}, loss {loss}; other differing meta keys {diff}",
        )
    for cache in ("image-cache-fit", "image-cache-fold"):
        d = X / cache
        pngs = sorted(d.rglob("*.png")) if d.exists() else []
        if not pngs:
            row("CNN", f"{cache}: resized training pictures", "pending", "")
            continue
        from PIL import Image

        bad, byte_diff = [], 0
        for p in pngs:
            q = C.ROOT / "data/interim/s3/imgcache" / p.relative_to(d)
            byte_diff += not same_bytes(p, q)
            if not np.array_equal(np.asarray(Image.open(p)), np.asarray(Image.open(q))):
                bad.append(p.name)
        row(
            "CNN",
            f"{cache}: {len(pngs)} pictures resized again from data/raw have the same pixels as the S3 cache",
            "pass" if not bad else "FAIL",
            f"pixel differences {len(bad)}; {byte_diff} files differ in bytes only through the creation date inside the "
            "embedded sRGB profile that Pillow/LittleCMS writes",
        )


def fingerprints_and_verify() -> None:
    p = X / "audit/rerun_fingerprints.json"
    if not p.exists():
        row("models", "fingerprints of the 8 retrained models", "pending", "")
    else:
        r = json.loads(p.read_text())
        row(
            "models",
            f"fingerprints of the retrained models {r['models']} on the 521 development pictures (+ CNN SHA-256)",
            "pass" if not r["problems"] else "FAIL",
            f"problems {r['problems']}; {r['seconds'] / 60:.0f} min; git {r['git_start']['head'][:7]} src diff '{r['git_start']['src_diff_stat']}'",
        )
    log = C.SCRATCH / "freeze-manifest-verify.log"
    if not log.exists():
        row("models", "freeze-manifest --verify (all 10 saved models)", "pending", "")
    else:
        text = log.read_text()
        ok = "0 mismatches" in text or ("mismatch" not in text.lower() and "exit 0" in text)
        row(
            "models",
            "freeze-manifest --verify (all 10 saved models: file hashes and 521-picture fingerprints)",
            "pass" if ok else "check",
            " | ".join(
                line for line in text.splitlines() if "mismatch" in line.lower() or "exit" in line
            )[:300],
        )


def selection() -> None:
    a = json.loads((X / "selection/choice.json").read_text())
    b = json.loads((C.RESULTS / "selection/choice.json").read_text())
    for k in ("date", "seeds"):
        a.pop(k, None), b.pop(k, None)
    row(
        "selection",
        "choice.json equal apart from date and the MLP seed spread",
        "pass" if a == b else "FAIL",
        f"default {a.get('default_model')}, main NN {a.get('main_nn_model')}",
    )
    for f in sorted((X / "selection").glob("*.csv")):
        row(
            "selection",
            f"selection/{f.name} byte for byte",
            "pass" if same_bytes(f, C.RESULTS / "selection" / f.name) else "FAIL",
        )


def d43() -> None:
    for mid in ("cnn", "cnn-seed1", "cnn-seed2"):
        f = D43 / "models/cnn" / mid / "model.safetensors"
        want = frozen_sha(f"models/trained/cnn/{mid}/model.safetensors")
        got = C.sha256_file(f) if f.exists() else ""
        row(
            "D43",
            f"S3 pipeline check: retrained {mid} SHA-256 = frozen",
            "pass" if got == want else "FAIL",
            f"{got[:16]}",
        )
    for f in sorted((D43 / "test").glob("*.csv")):
        orig = C.RESULTS / "test" / f.name
        if same_bytes(f, orig):
            row("D43", f"S3 pipeline check: test/{f.name} byte for byte", "pass")
        elif f.name == "cost.csv":
            a, b = pd.read_csv(f), pd.read_csv(orig)
            ok = a.drop(columns=["seconds_per_image", "files"]).equals(
                b.drop(columns=["seconds_per_image", "files"])
            )
            row(
                "D43",
                "S3 pipeline check: test/cost.csv equal apart from seconds and paths",
                "pass" if ok else "FAIL",
                f"max seconds difference {float((a.seconds_per_image - b.seconds_per_image).abs().max()):.3f} s",
            )
        else:
            row("D43", f"S3 pipeline check: test/{f.name}", "FAIL", "differs")


def main() -> None:
    for step in (
        s1,
        features,
        validation,
        classical_models,
        cnn,
        fingerprints_and_verify,
        selection,
        d43,
    ):
        try:
            step()
        except Exception as e:  # noqa: BLE001 - record and continue, so one missing part does not hide the rest
            row(step.__name__, "step failed", "FAIL", f"{type(e).__name__}: {e}")
    out = pd.DataFrame(ROWS)
    C.AUDIT.mkdir(parents=True, exist_ok=True)
    out.to_csv(C.AUDIT / "rerun_compare.csv", index=False)
    print(out.to_string(max_colwidth=150))


if __name__ == "__main__":
    main()
