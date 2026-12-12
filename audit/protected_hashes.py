"""Hash every file the audit must not change (git cannot see data/ and models/).

Usage: uv run python audit/protected_hashes.py OUT.csv
"""

from __future__ import annotations

import sys

import _common as C

ROOTS = [
    "models/trained",
    "models/pretrained",
    "data/processed/features",
    "data/processed/features-test",
    "data/interim/s2",
    "data/interim/s3/runs",
    "data/raw",
    "configs",
    "docs/frozen.md",
    "results/test_access_log.csv",
]


def main(out: str) -> None:
    rows = []
    for root in ROOTS:
        p = C.ROOT / root
        files = [p] if p.is_file() else sorted(q for q in p.rglob("*") if q.is_file())
        for f in files:
            rows.append((f.relative_to(C.ROOT).as_posix(), f.stat().st_size, C.sha256_file(f)))
    with open(out, "w", encoding="utf-8") as fh:
        fh.write("path,bytes,sha256\n")
        for r in rows:
            fh.write(f'"{r[0]}",{r[1]},{r[2]}\n')
    print(f"{len(rows)} files hashed -> {out}")


if __name__ == "__main__":
    main(sys.argv[1])
