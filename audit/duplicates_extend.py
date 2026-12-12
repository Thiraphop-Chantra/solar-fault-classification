"""S4: wider blind review after leakage was found (added 2026-12-03, after the pre-registered
review found four test pictures with a same-scene picture in train).

For every kept test picture, the train representatives ranked 3 to TOP by CLIP (rule (c) of the
pre-registered review looked at ranks 1-2), minus pairs already reviewed. Sheets show only the
pictures and file names, in a shuffled order.

    uv run python audit/duplicates_extend.py select
    uv run python audit/duplicates_extend.py sheets
    uv run python audit/duplicates_extend.py review   # reads scratch/s4/dup/verdicts_ext.csv
"""

from __future__ import annotations

import sys

import _common as C
import numpy as np
import pandas as pd
from duplicates_check import SEED, WORK, _font, load_picture, short_id
from PIL import Image, ImageDraw

TOP = 5
CSV = C.AUDIT / "duplicate_candidates_ext.csv"


def cmd_select() -> None:
    files = pd.read_csv(WORK / "files.csv", dtype=str, keep_default_na=False)
    cross = pd.read_parquet(WORK / "scores_cross.parquet")
    cand = C.read_csv(C.AUDIT / "duplicate_candidates.csv")
    seen = {frozenset((a, b)) for a, b in zip(cand.file_a, cand.file_b, strict=True)}
    rep = files.rep.to_numpy()
    kept_test = set(np.flatnonzero((files.side == "test") & (files.status == "kept")))
    c = cross[cross.b.isin(kept_test)].copy()
    c["rep_a"] = rep[c.a]
    best = c.sort_values("clip", ascending=False).drop_duplicates(["b", "rep_a"])
    best["rank_clip_nn"] = best.groupby("b", sort=False).cumcount() + 1
    top = best[best.rank_clip_nn.between(3, TOP)].copy()
    top["file_a"] = files.relpath.to_numpy()[top.a]
    top["file_b"] = files.relpath.to_numpy()[top.b]
    top = top[[frozenset((a, b)) not in seen for a, b in zip(top.file_a, top.file_b, strict=True)]]
    top["side_a"] = files.side.to_numpy()[top.a]
    top["side_b"] = files.side.to_numpy()[top.b]
    rng = np.random.default_rng(SEED + 1)
    top = top.iloc[rng.permutation(len(top))].reset_index(drop=True)
    top.insert(0, "pair_id", [f"E{k + 1:04d}" for k in range(len(top))])
    top["set"] = "cross_ext"
    cols = ["pair_id", "set", "file_a", "file_b", "side_a", "side_b", "rank_clip_nn", "clip"]
    top[cols].to_csv(CSV, index=False, float_format="%.6g")
    print(f"{len(top)} new pairs -> {CSV}")


def cmd_sheets(box: int = 300, per_sheet: int = 12) -> None:
    cand = C.read_csv(CSV)
    font = _font(15)
    cell_w, cell_h = 2 * box + 30, box + 28
    for n, k in enumerate(range(0, len(cand), per_sheet), 1):
        page = cand.iloc[k : k + per_sheet]
        sheet = Image.new("RGB", (2 * cell_w + 20, (per_sheet // 2) * cell_h + 10), "white")
        draw = ImageDraw.Draw(sheet)
        for j, r in enumerate(page.itertuples()):
            x0, y0 = 10 + (j % 2) * cell_w, 5 + (j // 2) * cell_h
            for m, rel in enumerate((r.file_a, r.file_b)):
                im = load_picture(C.RAW / rel)
                im.thumbnail((box, box), Image.Resampling.LANCZOS)
                sheet.paste(im, (x0 + m * (box + 10), y0 + 24))
            label = f"{r.pair_id}  {short_id(r.file_a)}  |  {short_id(r.file_b)}"
            draw.text((x0, y0 + 2), label, fill="black", font=font)
        sheet.save(C.FIGURES / f"dup_ext_{n:02d}.png")
    print(f"{(len(cand) + per_sheet - 1) // per_sheet} sheets -> {C.FIGURES}/dup_ext_*.png")


def cmd_review() -> None:
    cand = C.read_csv(CSV)
    v = pd.read_csv(WORK / "verdicts_ext.csv", dtype=str, keep_default_na=False)
    assert set(v.verdict) <= {"same_photo", "same_scene", "unsure", "different"}
    assert set(v.pair_id) <= set(cand.pair_id)
    out = cand.merge(v, on="pair_id", how="left")
    out["verdict"] = out.verdict.replace("", np.nan).fillna("different")
    out["note"] = out.note.fillna("")
    pr = C.read_csv(C.ROOT / "configs/data/pair_review.csv")
    s1 = {frozenset((a, b)): ver for a, b, ver in zip(pr.a, pr.b, pr.verdict, strict=True)}
    out["s1_verdict"] = [
        s1.get(frozenset((a, b)), "") for a, b in zip(out.file_a, out.file_b, strict=True)
    ]
    out.to_csv(C.AUDIT / "duplicate_review_ext.csv", index=False)
    print(out.verdict.value_counts().to_string())
    print(out[out.verdict != "different"].to_string())


if __name__ == "__main__":
    {"select": cmd_select, "sheets": cmd_sheets, "review": cmd_review}[sys.argv[1]]()
