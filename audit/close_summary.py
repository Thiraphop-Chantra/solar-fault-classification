"""S4 close: one committed JSON with the evidence that otherwise lives in scratch/ (not in git):
the two `freeze-manifest --verify` runs, the protected-file comparison and the test access log.

    uv run python audit/close_summary.py   # -> results/audit/close_summary.json
"""

from __future__ import annotations

import json

import _common as C
import pandas as pd


def verify_run(name: str) -> dict:
    lines = (C.SCRATCH / name).read_text("utf-8").splitlines()
    keep = [s for s in lines if not s.startswith("OMP: Warning")]
    return {
        "log": f"scratch/s4/{name}",
        "start": keep[0],
        "result": next((s for s in keep if "mismatch" in s), "no result line"),
        "end": keep[-1],
    }


def main() -> None:
    before = pd.read_csv(C.SCRATCH / "protected_before.csv").set_index("path")
    after = pd.read_csv(C.SCRATCH / "protected_after.csv").set_index("path")
    common = before.index.intersection(after.index)
    changed = sorted(
        common[(before.loc[common, "sha256"] != after.loc[common, "sha256"]).to_numpy()]
    )
    log = pd.read_csv(C.RESULTS / "test_access_log.csv")
    out = {
        "freeze_manifest_verify": {
            "before_src_fixes": verify_run("freeze-manifest-verify.log"),
            "after_src_fixes": verify_run("freeze-manifest-verify-after.log"),
        },
        "protected_files": {
            "files_before": len(before),
            "files_after": len(after),
            "removed": sorted(set(before.index) - set(after.index)),
            "added": sorted(set(after.index) - set(before.index)),
            "changed": changed,
            "note": "configs/models/test_error_review.csv: two notes corrected on purpose (D42)",
        },
        "test_access_log_rows": len(log),
    }
    path = C.AUDIT / "close_summary.json"
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", "utf-8")
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
