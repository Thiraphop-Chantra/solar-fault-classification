"""The S1 review workflow: build the review files, draw contact sheets, record verdicts.

Human decisions live in two committed files (decision D13):
* ``configs/data/image_review.csv`` — one row per unique content (exact copies share a row);
* ``configs/data/pair_review.csv`` — one row per candidate pair a person looked at.
Both are keyed by relpath plus SHA-256, so a changed file voids its decision.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from PIL import Image

from ..paths import CLASSES, CONFIGS, INTERIM, RAW_IMAGES, RESULTS, SCRATCH
from .image_io import load_rgb
from .review import (
    CLASS_CODES,
    contact_sheet,
    content_ids,
    paginate,
    parse_image_lines,
    parse_pair_verdicts,
)

REVIEW_DIR = CONFIGS / "data"
IMAGE_REVIEW = REVIEW_DIR / "image_review.csv"
PAIR_REVIEW = REVIEW_DIR / "pair_review.csv"
SHEETS = SCRATCH / "s1-review"
THUMBS = INTERIM / "s1" / "thumbs"
IMAGE_COLUMNS = [
    "id",
    "relpath",
    "sha256",
    "folder_label",
    "group_members",
    "group_labels",
    "framing",
    "view",
    "flags",
    "same_scene_with",
    "decision",
    "final_label",
    "rule",
    "pass",
    "trigger",
    "note",
]
PAIR_COLUMNS = ["a", "b", "a_sha256", "b_sha256", "verdict", "edit", "evidence", "note"]


def _read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def _write(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, lineterminator="\n")


def contents(results: Path = RESULTS) -> pd.DataFrame:
    """One row per unique content (exact group key = smallest relpath of the group)."""
    inv = _read(results / "data" / "inventory.csv")
    ex_path = results / "data" / "exact_duplicates.csv"
    key = dict(zip(inv["relpath"], inv["relpath"], strict=True))
    if ex_path.exists():
        ex = _read(ex_path)
        key.update(zip(ex["relpath"], ex["exact_group"], strict=True))
    inv["key"] = inv["relpath"].map(key)
    rows = []
    for k, grp in inv.groupby("key", sort=True):
        others = grp[grp["relpath"] != k]
        first = grp[grp["relpath"] == k].iloc[0]
        rows.append(
            {
                "relpath": k,
                "sha256": first["sha256"],
                "folder_label": first["folder_label"],
                "group_members": ";".join(others["relpath"]),
                "group_labels": ";".join(others["folder_label"]),
                "width": int(first["width"]),
                "height": int(first["height"]),
            }
        )
    df = pd.DataFrame(rows)
    ids = content_ids(df["relpath"].tolist())
    df.insert(0, "id", df["relpath"].map(ids))
    return df.sort_values("id").reset_index(drop=True)


def make_image_template(results: Path = RESULTS) -> pd.DataFrame:
    """Create ``image_review.csv`` with empty decisions (never overwrites existing decisions)."""
    df = contents(results)
    if IMAGE_REVIEW.exists():
        old = _read(IMAGE_REVIEW)
        missing = df[~df["relpath"].isin(old["relpath"])]
        if missing.empty:
            return old
        df = pd.concat([old, missing], ignore_index=True)
    for col in IMAGE_COLUMNS:
        if col not in df:
            df[col] = ""
    out = df.loc[:, IMAGE_COLUMNS].fillna("").astype(str).sort_values("id")
    _write(out, IMAGE_REVIEW)
    return out


def _thumb(sha: str) -> Image.Image:
    return Image.open(THUMBS / f"{sha[:16]}.jpg").convert("RGB")


def render_image_sheets(
    results: Path = RESULTS, per_sheet: int = 20, cols: int = 5, tile: int = 360
) -> list[Path]:
    """Pass-1 sheets: every unique content, class by class in natural filename order."""
    df = contents(results)
    out_dir = SHEETS / "images"
    paths, index = [], []
    for cls in CLASSES:
        sub = df[df["relpath"].str.split("/").str[0] == cls]
        for k, page in enumerate(paginate(sub.to_dict(orient="records"), per_sheet), start=1):
            items = []
            for pos, r in enumerate(page, start=1):
                cap = f"{r['id']}  {r['width']}x{r['height']}"
                if r["group_members"]:
                    labels = r["group_labels"].split(";")
                    codes = ",".join(CLASS_CODES.get(x, x) for x in labels)
                    cap += f"\n+{len(labels)} copies: {codes}"
                items.append((_thumb(r["sha256"]), cap))
                index.append({"sheet": f"{CLASS_CODES[cls]}_{k:02d}", "pos": pos, **r})
            path = out_dir / f"{CLASS_CODES[cls]}_{k:02d}.png"
            paths.append(contact_sheet(items, path, cols=cols, tile=tile))
    _write(pd.DataFrame(index), out_dir / "index.csv")
    return paths


def record_images(text: str, pass_no: str = "1", trigger: str = "") -> pd.DataFrame:
    """Write parsed review lines into ``image_review.csv`` (by ID)."""
    rows = parse_image_lines(text)
    df = _read(IMAGE_REVIEW)
    unknown = set(rows) - set(df["id"])
    if unknown:
        raise ValueError(f"unknown IDs: {sorted(unknown)}")
    ids = set(df["id"])
    for rid, row in rows.items():
        for other in filter(None, row["same_scene_with"].split(";")):
            if other not in ids:
                raise ValueError(f"{rid}: same_scene_with refers to unknown ID {other}")
        mask = df["id"] == rid
        for col, val in row.items():
            df.loc[mask, col] = val
        df.loc[mask, "pass"] = pass_no
        df.loc[mask, "trigger"] = trigger
    _write(df, IMAGE_REVIEW)
    return df.loc[df["id"].isin(list(rows))]


def _id_map() -> dict[str, str]:
    df = _read(IMAGE_REVIEW)
    return dict(zip(df["relpath"], df["id"], strict=True))


def current_groups() -> dict[str, str]:
    """Group of every reviewed content from the pair verdicts so far (all but 'different')."""
    from .duplicates import UnionFind

    items = _read(IMAGE_REVIEW)["relpath"].tolist()
    uf = UnionFind(items)
    done = _reviewed_pairs()
    for a, b, v in zip(done["a"], done["b"], done["verdict"], strict=True):
        if v != "different" and a in uf.parent and b in uf.parent:
            uf.union(a, b)
    return {x: uf.find(x) for x in items}


def _reviewed_pairs() -> pd.DataFrame:
    if PAIR_REVIEW.exists():
        return _read(PAIR_REVIEW)
    return pd.DataFrame(columns=PAIR_COLUMNS)


def render_pair_sheets(
    sort: str,
    ascending: bool = False,
    start: int = 0,
    count: int = 48,
    where: str | None = None,
    name: str | None = None,
    results: Path = RESULTS,
    tile: int = 300,
    pairs_per_row: int = 3,
    rows: int = 5,
) -> tuple[Path, list[Path]]:
    """Sheets of candidate pairs in score order; pairs already reviewed are listed, not drawn."""
    text_cols = {"a": str, "b": str, "class_a": str, "class_b": str}
    cand = pd.read_csv(results / "data" / "near_duplicate_candidates.csv", dtype=text_cols)
    if where:
        cand = cand.query(where)
    cand = cand.sort_values([sort, "a", "b"], ascending=[ascending, True, True])
    batch = cand.iloc[start : start + count].copy()
    batch.insert(0, "num", range(start + 1, start + 1 + len(batch)))
    done = _reviewed_pairs()
    verdict = {(a, b): v for a, b, v in zip(done["a"], done["b"], done["verdict"], strict=True)}
    pairs = list(zip(batch["a"], batch["b"], strict=True))
    batch["existing"] = [verdict.get((a, b), "") for a, b in pairs]
    groups = current_groups()
    batch["existing"] = [
        e or ("already_grouped" if groups.get(a, a) == groups.get(b, b) else "")
        for e, (a, b) in zip(batch["existing"], pairs, strict=True)
    ]
    ids = _id_map()
    batch["id_a"], batch["id_b"] = batch["a"].map(ids), batch["b"].map(ids)
    sha = dict(zip(_read(IMAGE_REVIEW)["relpath"], _read(IMAGE_REVIEW)["sha256"], strict=True))
    label = name or f"{sort}{'_asc' if ascending else ''}"
    out_dir = SHEETS / "pairs" / label
    todo = batch[batch["existing"] == ""].to_dict(orient="records")
    paths = []
    for k, page in enumerate(paginate(todo, pairs_per_row * rows), start=1):
        items = []
        for r in page:
            ia, ib = _thumb(sha[r["a"]]), _thumb(sha[r["b"]])
            mirror = " M" if str(r["sift_mirrored"]) == "True" else ""
            items.append(
                (
                    ia,
                    f"#{r['num']} {r['id_a']}  cos {float(r['cos_global']):.3f}\n"
                    f"crop {float(r['crop_score']):.3f}  pH {r['phash_d']}",
                )
            )
            items.append(
                (
                    ib,
                    f"#{r['num']} {r['id_b']}  sift {r['sift_inliers']}"
                    f"/{float(r['sift_coverage']):.2f}{mirror}\n"
                    f"rank {r['rank_ab']}/{r['rank_ba']}",
                )
            )
        sheet = out_dir / f"{start:04d}_{k:02d}.png"
        paths.append(contact_sheet(items, sheet, cols=2 * pairs_per_row, tile=tile, font_size=13))
    index = out_dir / f"batch_{start:04d}.csv"
    _write(batch, index)
    return index, paths


def record_pairs(
    index: Path, verdict_text: str, note: str = "", numbers: tuple[int, int] | None = None
) -> pd.DataFrame:
    """Store verdicts for drawn pairs of a batch (optionally only pair numbers lo..hi, i.e. the
    sheet just viewed); unmentioned pairs in that range are 'different'."""
    batch = _read(index)
    drawn = batch[batch["existing"] == ""]
    if numbers is not None:
        lo, hi = numbers
        nums = drawn["num"].astype(int)
        drawn = drawn[(nums >= lo) & (nums <= hi)]
    got = parse_pair_verdicts(verdict_text, numbers=[int(n) for n in drawn["num"]])
    sha = dict(zip(_read(IMAGE_REVIEW)["relpath"], _read(IMAGE_REVIEW)["sha256"], strict=True))
    new = [
        {
            "a": r["a"],
            "b": r["b"],
            "a_sha256": sha[r["a"]],
            "b_sha256": sha[r["b"]],
            "verdict": got[int(r["num"])][0],
            "edit": got[int(r["num"])][1],
            "evidence": f"{index.parent.name}#{r['num']}",
            "note": note if got[int(r["num"])][0] != "different" else "",
        }
        for r in drawn.to_dict(orient="records")
    ]
    df = pd.concat([_reviewed_pairs(), pd.DataFrame(new, columns=PAIR_COLUMNS)])
    df = df.drop_duplicates(["a", "b"], keep="last").sort_values(["a", "b"])
    _write(df.loc[:, PAIR_COLUMNS], PAIR_REVIEW)
    return pd.DataFrame(new)


def add_pair(a: str, b: str, verdict: str, edit: str, evidence: str, note: str = "") -> None:
    """Record one pair found outside the candidate lists (e.g. by eye on the image sheets)."""
    if b < a:
        a, b = b, a
    sha = dict(zip(_read(IMAGE_REVIEW)["relpath"], _read(IMAGE_REVIEW)["sha256"], strict=True))
    row = {
        "a": a,
        "b": b,
        "a_sha256": sha[a],
        "b_sha256": sha[b],
        "verdict": verdict,
        "edit": edit,
        "evidence": evidence,
        "note": note,
    }
    df = pd.concat([_reviewed_pairs(), pd.DataFrame([row], columns=PAIR_COLUMNS)])
    df = df.drop_duplicates(["a", "b"], keep="last").sort_values(["a", "b"])
    _write(df.loc[:, PAIR_COLUMNS], PAIR_REVIEW)


def render_fullres(ids: list[str], name: str, tile: int = 800, cols: int = 2) -> list[Path]:
    """Second-look sheets at high resolution, drawn from the raw files through ``load_rgb``."""
    df = _read(IMAGE_REVIEW).set_index("id")
    items = []
    for i in ids:
        img = load_rgb(RAW_IMAGES / df.at[i, "relpath"])
        items.append((img, f"{i}  {img.width}x{img.height}"))
    out_dir = SHEETS / "fullres" / name
    return [
        contact_sheet(page, out_dir / f"{k:02d}.png", cols=cols, tile=tile, caption_h=26)
        for k, page in enumerate(paginate(items, cols * 2), start=1)
    ]


def render_pass2_sheets(set_csv: Path, per_sheet: int = 9, cols: int = 3, tile: int = 560):
    """Second-look sheets in the seeded random order of ``set_csv``; captions show only the ID
    and size, so it is not visible which images a tool flagged."""
    order = _read(set_csv)
    df = _read(IMAGE_REVIEW).set_index("id")
    paths = []
    for k, page in enumerate(paginate(order["id"].tolist(), per_sheet), start=1):
        items = []
        for i in page:
            img = load_rgb(RAW_IMAGES / df.at[i, "relpath"])
            items.append((img, f"{i}  {img.width}x{img.height}"))
        out = SHEETS / "pass2" / f"P2_{k:02d}.png"
        paths.append(contact_sheet(items, out, cols=cols, tile=tile, caption_h=24, font_size=16))
    return paths


def pass2_confirm(ids: list[str]) -> int:
    """Mark contents seen in pass 2 whose pass-1 decision stands (pass = '2')."""
    df = _read(IMAGE_REVIEW)
    unknown = set(ids) - set(df["id"])
    if unknown:
        raise ValueError(f"unknown IDs: {sorted(unknown)}")
    mask = df["id"].isin(ids)
    df.loc[mask, "pass"] = "2"
    _write(df, IMAGE_REVIEW)
    return int(mask.sum())
