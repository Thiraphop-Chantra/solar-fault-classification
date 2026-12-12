# ruff: noqa: I001, E501  (_common must be imported first; report strings are long)
"""S4: check that S1's cleaning followed its written rules (D13, D13a, D13b) for every image.

Code checks over every row of configs/data/image_review.csv (792 unique contents) and
results/data/images.csv (885 files), written independently of S1's code:
- every content has a decision and a rule, and the pair is allowed by the rules;
- copies point to kept files with the same final label; counts match D15;
- R8/R9 representatives re-derived (no watermark/text/annotation > more pixels > larger file >
  smallest relpath; exact copies: the file in the folder of the decided label, then the
  smallest relpath);
- split groups rebuilt with our own union-find from the human pair verdicts that are not
  `different` (unsure included), exact duplicates, the review's same-scene links and links
  through excluded files; no group may cross train/test or a CV fold;
- a Clean image must not carry the `multi` tag (R4's exception).
Sheets for the by-eye check are drawn with `sheets`.

    uv run python audit/label_rules_check.py check
    uv run python audit/label_rules_check.py sheets
"""

from __future__ import annotations

import _common as C

import sys

import pandas as pd
from PIL import Image, ImageDraw, ImageFont, ImageOps

Image.MAX_IMAGE_PIXELS = None
ALLOWED = {
    "keep": {"R3", "R4", "R8", "R9", "R10", "R11"},
    "relabel": {"R5", "R8", "R9"},
    "exclude": {"R1", "R2", "R3", "R5", "R6"},
}
ROWS: list[dict] = []


def check(item, expected, found, note=""):
    ROWS.append(
        {
            "item": item,
            "expected": str(expected),
            "found": str(found),
            "pass": expected == found,
            "note": note,
        }
    )


class UnionFind:
    def __init__(self, items):
        self.parent = {x: x for x in items}

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def marks(flags: str) -> bool:
    f = set(flags.split(";")) if flags else set()
    return bool(f & {"watermark", "text", "annotation"})


def cmd_check() -> None:
    rev = C.read_csv(C.ROOT / "configs/data/image_review.csv")
    img = C.read_csv(C.RESULTS / "data/images.csv")
    split = C.read_csv(C.RESULTS / "data/split.csv")
    pairs = C.read_csv(C.ROOT / "configs/data/pair_review.csv")

    # 1. decisions and rules
    check("review rows (unique contents)", 792, len(rev))
    bad_rule = rev[
        [r not in ALLOWED.get(d, set()) for d, r in zip(rev.decision, rev.rule, strict=True)]
    ]
    check(
        "decision/rule pairs outside the rules' allowed set",
        0,
        len(bad_rule),
        "; ".join(bad_rule.id),
    )
    rel = rev[rev.decision == "relabel"]
    check(
        "relabels whose final label equals the folder label or is empty",
        0,
        int(((rel.final_label == rel.folder_label) | (rel.final_label == "")).sum()),
    )
    check(
        "relabelled contents",
        5,
        len(rel),
        "; ".join(
            f"{a} {b}->{c}"
            for a, b, c in zip(rel.id, rel.folder_label, rel.final_label, strict=True)
        ),
    )
    check("excluded contents", 13, int((rev.decision == "exclude").sum()))
    # 2. files
    check(
        "file statuses kept/copy/excluded",
        "652/219/14",
        "/".join(str(int((img.status == s).sum())) for s in ("kept", "copy", "excluded")),
    )
    kept = img[img.status == "kept"].set_index("relpath")
    cop = img[img.status == "copy"]
    check("copies whose target is not a kept file", 0, int((~cop.copy_of.isin(kept.index)).sum()))
    check(
        "copies whose final label differs from their kept file",
        0,
        int((cop.final_label.to_numpy() != kept.loc[cop.copy_of, "final_label"].to_numpy()).sum()),
    )
    check(
        "kept files without split or group",
        0,
        int(((kept.split == "") | (kept.group_id == "")).sum()),
    )
    ex = img[img.status == "excluded"]
    check("excluded files with a split", 0, int((ex.split != "").sum()))
    # the review decision reaches every file of its content
    by_key = dict(zip(rev.relpath, rev.decision, strict=True))
    files_of = {}
    for r in rev.itertuples():
        members = [r.relpath] + [m for m in r.group_members.split(";") if m]
        for m in members:
            files_of[m] = r.id
    check("files covered by a review row (directly or as an exact duplicate)", 885, len(files_of))
    lab = dict(
        zip(
            rev.id,
            [
                fl if d == "relabel" else fo
                for d, fl, fo in zip(rev.decision, rev.final_label, rev.folder_label, strict=True)
            ],
            strict=True,
        )
    )
    for r in rev[rev.rule == "R8"].itertuples():  # group decisions on cross-class exact duplicates
        lab[r.id] = r.final_label or r.folder_label
    mism = [
        f
        for f in img.relpath
        if img.set_index("relpath").loc[f, "status"] != "excluded"
        and lab[files_of[f]] != img.set_index("relpath").loc[f, "final_label"]
    ]
    check(
        "files whose final label differs from their content's decided label",
        0,
        len(mism),
        "; ".join(mism[:10]),
    )
    excl_ids = set(rev[rev.decision == "exclude"].id)
    excl_files = {f for f, i in files_of.items() if i in excl_ids}
    check("files of excluded contents = excluded files", sorted(excl_files), sorted(ex.relpath))
    del by_key

    # 3. Clean must show nothing abnormal (R4's exception)
    kc = kept[(kept.final_label == "Clean") & kept["flags"].str.contains("multi")]
    check("kept Clean images tagged multi", 0, len(kc))

    # 4. representatives (R8 then R9)
    wrong = []
    for rep, g in img[img.status != "excluded"].groupby("photo_rep"):
        if len(g) == 1:
            continue
        contents = g.assign(cid=g.relpath.map(files_of))
        # R9 between contents of the same photo: no marks > pixels > bytes > relpath
        firsts = contents.sort_values("relpath").drop_duplicates("cid")
        firsts = firsts.assign(
            m=firsts["flags"].map(marks),
            px=-(firsts.width.astype(int) * firsts.height.astype(int)),
            b=-firsts.bytes.astype(int),
        )
        best_c = firsts.sort_values(["m", "px", "b", "relpath"]).iloc[0].cid
        same = contents[contents.cid == best_c]
        label = lab[best_c]
        same = same.assign(
            infolder=same.relpath.map(lambda p, label=label: 0 if p.split("/")[0] == label else 1)
        )
        want = same.sort_values(["infolder", "relpath"]).iloc[0].relpath
        have = g[g.status == "kept"].relpath.tolist()
        if have != [want]:
            wrong.append(f"{rep}: kept {have}, rule gives {want}")
    check(
        "photo groups whose kept file differs from the R8/R9 order",
        0,
        len(wrong),
        " | ".join(wrong[:8]),
    )

    # 5. split groups rebuilt with our own union-find
    uf = UnionFind(img.relpath)
    for f, cid in files_of.items():  # exact duplicates of one content
        uf.union(f, rev.set_index("id").loc[cid, "relpath"])
    for a, b, v in zip(pairs.a, pairs.b, pairs.verdict, strict=True):
        if v != "different":
            uf.union(a, b)
    rid = dict(zip(rev.id, rev.relpath, strict=True))
    for r in rev[rev.same_scene_with != ""].itertuples():
        for other in r.same_scene_with.split(";"):
            uf.union(r.relpath, rid[other])
    for f in cop.relpath:
        uf.union(f, img.set_index("relpath").loc[f, "copy_of"])
    comp = {f: uf.find(f) for f in img.relpath}
    sp = split.set_index("relpath")
    mine = pd.Series({f: comp[f] for f in sp.index})
    theirs = sp.group_id
    a = pd.crosstab(mine, theirs)
    split_mismatch = int(((a > 0).sum(axis=1) > 1).sum() + ((a > 0).sum(axis=0) > 1).sum())
    check(
        "our components vs split groups: groups split or merged differently",
        0,
        split_mismatch,
        f"{mine.nunique()} components vs {theirs.nunique()} groups over 652 kept files",
    )
    cross = [c for c, g in sp.groupby(mine) if g.split.nunique() > 1]
    check("our components spanning train and test", 0, len(cross))
    # components including copies and excluded files: any train/test bridge?
    side = {}
    for f in img.relpath:
        st = img.set_index("relpath").loc[f]
        side[f] = (
            st.split
            if st.status == "kept"
            else (sp.loc[st.copy_of, "split"] if st.status == "copy" else "excluded")
        )
    bridged = pd.DataFrame(
        {"comp": [comp[f] for f in img.relpath], "side": [side[f] for f in img.relpath]}
    )
    multi = bridged[bridged.side != "excluded"].groupby("comp").side.nunique()
    check(
        "components (with copies and excluded files) holding both train and test files",
        0,
        int((multi > 1).sum()),
    )
    folds_bad = 0
    for r in range(5):
        dev = sp[sp.split == "train"]
        folds_bad += int((dev.groupby(mine[dev.index])[f"fold_r{r}"].nunique() > 1).sum())
    check("our components split across CV folds (5 repeats)", 0, folds_bad)
    counts = sp.groupby(["label", "split"]).size().unstack()
    claim = {
        "Bird-drop": (85, 21),
        "Clean": (140, 35),
        "Dusty": (136, 34),
        "Electrical-damage": (57, 15),
        "Physical-Damage": (32, 8),
        "Snow-Covered": (71, 18),
    }
    check(
        "train/test counts per class (D18)",
        claim,
        {k: (int(counts.loc[k, "train"]), int(counts.loc[k, "test"])) for k in claim},
    )
    out = pd.DataFrame(ROWS)
    C.AUDIT.mkdir(parents=True, exist_ok=True)
    out.to_csv(C.AUDIT / "label_rules_check.csv", index=False)
    print(out.to_string(max_colwidth=110))


# ----------------------------------------------------------------------------- sheets


def _font(size):
    for p in ("/System/Library/Fonts/Supplemental/Arial.ttf", "/Library/Fonts/Arial.ttf"):
        try:
            return ImageFont.truetype(p, size)
        except OSError:
            continue
    return ImageFont.load_default()


def load(path):
    with Image.open(path) as im:
        im.seek(0)
        im = ImageOps.exif_transpose(im)
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
            im = im.convert("RGBA")
            bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
            im = Image.alpha_composite(bg, im)
        return im.convert("RGB")


def sheet(items: list[tuple[str, str]], path, box=220, cols=8):
    """items: (relpath, caption)."""
    font = _font(13)
    rows = (len(items) + cols - 1) // cols
    W, H = cols * (box + 8) + 8, rows * (box + 36) + 8
    canvas = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(canvas)
    for k, (rel, cap) in enumerate(items):
        x, y = 8 + (k % cols) * (box + 8), 8 + (k // cols) * (box + 36)
        im = load(C.RAW / rel)
        im.thumbnail((box, box), Image.Resampling.LANCZOS)
        canvas.paste(im, (x + (box - im.width) // 2, y))
        draw.text((x, y + box + 2), cap[:34], fill="black", font=font)
    canvas.save(path)


def cmd_sheets() -> None:
    rev = C.read_csv(C.ROOT / "configs/data/image_review.csv")
    img = C.read_csv(C.RESULTS / "data/images.csv")
    out = C.FIGURES
    out.mkdir(parents=True, exist_ok=True)
    kept = img[img.status == "kept"].copy()
    kept["cid"] = kept.relpath.map(dict(zip(rev.relpath, rev.id, strict=True)))
    # every kept image, by final class, 48 per sheet, in file order
    for cls in C.CLASSES:
        g = kept[kept.final_label == cls].sort_values("relpath")
        items = [
            (r, f"{c} {s[:2]} {fl.replace('watermark', 'wm')[:14]}")
            for r, c, s, fl in zip(g.relpath, g.cid, g.split, g["flags"], strict=True)
        ]
        for n, k in enumerate(range(0, len(items), 48), 1):
            sheet(items[k : k + 48], out / f"labels_{cls}_{n}.png")
    # special cases at a larger size
    special = rev[(rev.decision != "keep") | rev.rule.isin(["R3", "R8", "R9"])]
    flagged = kept[kept["flags"].str.contains("composite|multi")]
    ids = (
        list(special.id)
        + [i for i in flagged.cid if i not in set(special.id)]
        + ["EL-054", "DU-172", "BD-137"]
    )
    seen, items = set(), []
    for i in ids:
        if i in seen:
            continue
        seen.add(i)
        r = rev.set_index("id").loc[i]
        st = img.set_index("relpath").loc[r.relpath]
        items.append(
            (
                r.relpath,
                f"{i} {r.decision} {r.rule} {r.final_label or r.folder_label}"[:34]
                + f" {st.split[:2]}",
            )
        )
    for n, k in enumerate(range(0, len(items), 12), 1):
        sheet(items[k : k + 12], out / f"labels_special_{n}.png", box=420, cols=4)
    print(f"{len(items)} special cases; sheets in {out}")


CASES = [  # found by eye in S4 (report only: decided on 2026-12-03)
    (
        "EL-054",
        "breaks R3: a two-photo composite whose left photo shows no Electrical-damage sign; "
        "R3 keeps a composite only when every photo shows the class, so it should have been excluded",
    ),
    (
        "DU-172",
        "R4 tag only: round droppings-like spots besides the dust, kept as Dusty (correct) "
        "but without the multi tag",
    ),
    (
        "BD-137",
        "R4 tag only: dust film besides the droppings, kept as Bird-drop (correct) but "
        "without the multi tag",
    ),
]


def cmd_cases() -> None:
    """Report-only table of the S4 cases and the test accuracy with the rule-breaking picture
    left out (from the saved predictions; nothing is scored)."""
    rev = C.read_csv(C.ROOT / "configs/data/image_review.csv").set_index("id")
    img = C.read_csv(C.RESULTS / "data/images.csv").set_index("relpath")
    rows = []
    for cid, issue in CASES:
        rel = rev.loc[cid, "relpath"]
        rows.append(
            {
                "content_id": cid,
                "relpath": rel,
                "split": img.loc[rel, "split"],
                "label": img.loc[rel, "final_label"],
                "s1_rule": rev.loc[cid, "rule"],
                "s1_tags": img.loc[rel, "flags"],
                "issue": issue,
            }
        )
    out = pd.DataFrame(rows)
    C.AUDIT.mkdir(parents=True, exist_ok=True)
    out.to_csv(C.AUDIT / "label_cases.csv", index=False)
    pred = C.read_csv(C.RESULTS / "test/predictions.csv")
    drop = set(out.loc[out.content_id == "EL-054", "relpath"])
    sens = []
    for m, g in pred.groupby("model_id", sort=False):
        ok = g.pred == g.label
        keep = ~g.relpath.isin(drop)
        sens.append(
            {
                "model_id": m,
                "correct_131": int(ok.sum()),
                "accuracy_131": ok.mean(),
                "el054_correct": bool(ok[~keep].all()),
                "correct_130": int(ok[keep].sum()),
                "accuracy_without_el054": ok[keep].mean(),
            }
        )
    pd.DataFrame(sens).to_csv(
        C.AUDIT / "label_cases_sensitivity.csv", index=False, float_format="%.6f"
    )
    sheet(
        [
            (r, f"{c} {lab} ({sp})")
            for c, r, lab, sp in zip(out.content_id, out.relpath, out.label, out.split, strict=True)
        ],
        C.FIGURES / "label_cases.png",
        box=420,
        cols=3,
    )
    print(out.to_string(max_colwidth=80))
    print(pd.DataFrame(sens).to_string())


if __name__ == "__main__":
    {"check": cmd_check, "sheets": cmd_sheets, "cases": cmd_cases}[sys.argv[1]]()
