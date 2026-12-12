"""Apply the committed review decisions (decisions D13–D16) to every raw file.

Inputs are the inventory (one row per file), ``configs/data/image_review.csv`` (one row per
unique content: an exact-copy group keyed by its smallest relpath) and
``configs/data/pair_review.csv`` (human verdicts on candidate pairs, keyed by content relpath).

Output: one row per file with its original label, final label, status (kept / copy / excluded),
the file it is a copy of, the rule, and the split group of kept files. Nothing is recomputed from
pixels or embeddings, so the result does not depend on the machine.
"""

from __future__ import annotations

import pandas as pd

from .duplicates import UnionFind

MARK_FLAGS = {"watermark", "text", "annotation"}
GROUP_VERDICTS = {"same_photo", "same_scene", "unsure"}


def _members(row) -> list[str]:
    return [row["relpath"]] + [m for m in str(row["group_members"]).split(";") if m]


def _check_inputs(inv: pd.DataFrame, review: pd.DataFrame, pairs: pd.DataFrame) -> None:
    sha = dict(zip(inv["relpath"], inv["sha256"], strict=True))
    stale = [r for r, s in zip(review["relpath"], review["sha256"], strict=True) if sha.get(r) != s]
    for col_r, col_s in (("a", "a_sha256"), ("b", "b_sha256")):
        stale += [
            r for r, s in zip(pairs[col_r], pairs[col_s], strict=True) if s and sha.get(r) != s
        ]
    if stale:
        raise ValueError(f"sha256 of reviewed files changed or missing: {sorted(set(stale))[:5]}")
    covered = [m for _, row in review.iterrows() for m in _members(row)]
    if sorted(covered) != sorted(inv["relpath"]):
        missing = sorted(set(inv["relpath"]) - set(covered))
        extra = sorted(set(covered) - set(inv["relpath"]))
        raise ValueError(
            f"review does not cover every file once: missing {missing[:5]}, "
            f"unknown {extra[:5]}, duplicated {len(covered) - len(set(covered))}"
        )
    group_of = {m: row["relpath"] for _, row in review.iterrows() for m in _members(row)}
    for _, files in inv.groupby("sha256")["relpath"]:
        keys = {group_of[f] for f in files}
        if len(keys) > 1:
            raise ValueError(f"byte-identical files are in different review groups: {list(files)}")
    keys = set(review["relpath"])
    unknown = sorted((set(pairs["a"]) | set(pairs["b"])) - keys)
    if unknown:
        raise ValueError(f"pair verdicts refer to files that are not review keys: {unknown[:5]}")


def resolve(inv: pd.DataFrame, review: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    _check_inputs(inv, review, pairs)
    attrs = inv.set_index("relpath")
    rows = review.set_index("relpath")
    decided = {
        k: (
            r["decision"],
            r["final_label"]
            if r["decision"] == "relabel"
            else ("" if r["decision"] == "exclude" else r["folder_label"]),
            r["rule"],
        )
        for k, r in rows.iterrows()
    }

    # 1. representative file of each exact-copy group: folder matching the label, then relpath
    exact_rep = {}
    for k, r in rows.iterrows():
        label = decided[k][1]
        files = _members({"relpath": k, "group_members": r["group_members"]})
        exact_rep[k] = sorted(files, key=lambda f: (attrs.at[f, "folder_label"] != label, f))[0]

    # 2. same-photo groups over contents must share one decision; pick their representative
    photo = UnionFind(rows.index.tolist())
    for a, b, v in zip(pairs["a"], pairs["b"], pairs["verdict"], strict=True):
        if v == "same_photo":
            photo.union(a, b)
    rep_content = {}
    for comp in photo.groups():
        outcomes = {(decided[k][0] == "exclude", decided[k][1]) for k in comp}
        if len(outcomes) > 1:
            detail = {rows.at[k, "id"]: decided[k][:2] for k in comp}
            raise ValueError(f"same_photo group with different decisions: {detail}")

        def rank(k: str) -> tuple:
            f = exact_rep[k]
            marked = bool(MARK_FLAGS & set(str(rows.at[k, "flags"]).split(";")))
            pixels = int(attrs.at[f, "width"]) * int(attrs.at[f, "height"])
            return (marked, -pixels, -int(attrs.at[f, "bytes"]), k)

        best = sorted(comp, key=rank)[0]
        for k in comp:
            rep_content[k] = best

    # 3. split groups: same_photo, same_scene and unsure links over all contents (excluded ones
    #    included, so a chain through an excluded photo still joins the kept ones)
    scene = UnionFind(rows.index.tolist())
    for a, b, v in zip(pairs["a"], pairs["b"], pairs["verdict"], strict=True):
        if v in GROUP_VERDICTS:
            scene.union(a, b)

    out = []
    for k, r in rows.iterrows():
        decision, label, rule = decided[k]
        best = rep_content[k]
        for f in _members({"relpath": k, "group_members": r["group_members"]}):
            row = {
                "relpath": f,
                "original_label": attrs.at[f, "folder_label"],
                "final_label": label,
                "content_id": r["id"],
                "content_key": k,
                "decision": decision,
                "rule": rule,
                "copy_of": "",
                "dup_type": "",
                "photo_rep": exact_rep[best],
            }
            if decision == "exclude":
                row["status"] = "excluded"
            elif k == best and f == exact_rep[k]:
                row["status"] = "kept"
            else:
                row["status"] = "copy"
                row["copy_of"] = exact_rep[best]
                row["dup_type"] = "exact" if k == best else "near"
            out.append(row)
    df = pd.DataFrame(out)

    kept = df[df["status"] == "kept"]
    root_of = {key: scene.find(key) for key in rows.index}
    first_kept: dict[str, str] = {}
    for f, key in sorted(zip(kept["relpath"], kept["content_key"], strict=True)):
        first_kept.setdefault(root_of[key], f)
    df["group_id"] = [
        first_kept[root_of[key]] if s == "kept" else ""
        for key, s in zip(df["content_key"], df["status"], strict=True)
    ]
    order = inv["relpath"].tolist()
    return df.set_index("relpath").loc[order].reset_index()
