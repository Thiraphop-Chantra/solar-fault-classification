"""Turning review decisions and pair verdicts into one status per file and split groups."""

import pandas as pd
import pytest

from solar_fault_classification.data.cleaning import resolve


def _inventory(rows):
    return pd.DataFrame(
        rows, columns=["relpath", "folder_label", "sha256", "width", "height", "bytes"]
    )


def _review(rows):
    cols = [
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
    out = []
    for r in rows:
        base = dict.fromkeys(cols, "")
        base.update({"framing": "module", "view": "photo", "decision": "keep", "rule": "R4"})
        base.update(r)
        out.append(base)
    return pd.DataFrame(out, columns=cols)


def _pairs(rows):
    cols = ["a", "b", "a_sha256", "b_sha256", "verdict", "edit", "evidence", "note"]
    return pd.DataFrame([dict.fromkeys(cols, "") | r for r in rows], columns=cols)


INV = _inventory(
    [
        ("A/a1.jpg", "A", "s1", 100, 100, 1000),
        ("A/a2.jpg", "A", "s1", 100, 100, 1000),  # byte copy of a1
        ("B/b1.jpg", "B", "s1", 100, 100, 1000),  # byte copy in another class
        ("A/a3.jpg", "A", "s3", 400, 300, 9000),  # same photo as a4, bigger
        ("A/a4.jpg", "A", "s4", 200, 150, 3000),
        ("B/b2.jpg", "B", "s5", 300, 300, 5000),  # same scene as b3
        ("B/b3.jpg", "B", "s6", 300, 300, 5000),
        ("B/b4.jpg", "B", "s7", 300, 300, 5000),  # excluded
        ("C/c1.jpg", "C", "s8", 300, 300, 5000),  # relabelled to A
    ]
)


def _review_ok():
    return _review(
        [
            {
                "id": "A-1",
                "relpath": "A/a1.jpg",
                "sha256": "s1",
                "folder_label": "A",
                "group_members": "A/a2.jpg;B/b1.jpg",
                "group_labels": "A;B",
                "rule": "R8",
                "decision": "keep",
            },
            {"id": "A-2", "relpath": "A/a3.jpg", "sha256": "s3", "folder_label": "A"},
            {"id": "A-3", "relpath": "A/a4.jpg", "sha256": "s4", "folder_label": "A"},
            {"id": "B-1", "relpath": "B/b2.jpg", "sha256": "s5", "folder_label": "B"},
            {"id": "B-2", "relpath": "B/b3.jpg", "sha256": "s6", "folder_label": "B"},
            {
                "id": "B-3",
                "relpath": "B/b4.jpg",
                "sha256": "s7",
                "folder_label": "B",
                "decision": "exclude",
                "rule": "R5",
            },
            {
                "id": "C-1",
                "relpath": "C/c1.jpg",
                "sha256": "s8",
                "folder_label": "C",
                "decision": "relabel",
                "final_label": "A",
                "rule": "R5",
            },
        ]
    )


PAIRS_OK = _pairs(
    [
        {"a": "A/a3.jpg", "b": "A/a4.jpg", "verdict": "same_photo"},
        {"a": "B/b2.jpg", "b": "B/b3.jpg", "verdict": "same_scene"},
        {"a": "B/b3.jpg", "b": "B/b4.jpg", "verdict": "unsure"},
        {"a": "A/a1.jpg", "b": "C/c1.jpg", "verdict": "different"},
    ]
)


def test_every_file_gets_exactly_one_status_and_keeps_its_original_label():
    out = resolve(INV, _review_ok(), PAIRS_OK).set_index("relpath")
    assert len(out) == len(INV)
    assert out["original_label"].to_dict() == dict(zip(INV.relpath, INV.folder_label, strict=True))
    assert out.loc["A/a1.jpg", "status"] == "kept"
    assert out.loc["A/a2.jpg", "status"] == "copy" and out.loc["A/a2.jpg", "copy_of"] == "A/a1.jpg"
    assert out.loc["B/b1.jpg", "status"] == "copy" and out.loc["B/b1.jpg", "final_label"] == "A"


def test_same_photo_keeps_the_larger_unmarked_copy():
    out = resolve(INV, _review_ok(), PAIRS_OK).set_index("relpath")
    assert out.loc["A/a3.jpg", "status"] == "kept"
    assert out.loc["A/a4.jpg", "status"] == "copy"
    assert out.loc["A/a4.jpg", "copy_of"] == "A/a3.jpg"
    assert out.loc["A/a4.jpg", "dup_type"] == "near"


def test_a_watermark_loses_against_more_pixels():
    review = _review_ok()
    review.loc[review["id"] == "A-2", "flags"] = "watermark"
    out = resolve(INV, review, PAIRS_OK).set_index("relpath")
    assert out.loc["A/a4.jpg", "status"] == "kept"
    assert out.loc["A/a3.jpg", "copy_of"] == "A/a4.jpg"


def test_relabels_and_exclusions_are_applied():
    out = resolve(INV, _review_ok(), PAIRS_OK).set_index("relpath")
    assert out.loc["C/c1.jpg", "final_label"] == "A" and out.loc["C/c1.jpg", "status"] == "kept"
    assert out.loc["B/b4.jpg", "status"] == "excluded" and out.loc["B/b4.jpg", "rule"] == "R5"
    assert out.loc["B/b4.jpg", "final_label"] == ""


def test_groups_join_same_scene_and_unsure_even_through_an_excluded_image():
    out = resolve(INV, _review_ok(), PAIRS_OK).set_index("relpath")
    assert out.loc["B/b2.jpg", "group_id"] == out.loc["B/b3.jpg", "group_id"] == "B/b2.jpg"
    assert out.loc["A/a1.jpg", "group_id"] != out.loc["C/c1.jpg", "group_id"]
    assert out.loc["B/b4.jpg", "group_id"] == ""  # excluded files are in no split group


def test_conflicting_decisions_inside_a_same_photo_group_are_refused():
    review = _review_ok()
    review.loc[review["id"] == "A-3", ["decision", "rule"]] = ["exclude", "R5"]
    with pytest.raises(ValueError, match="same_photo"):
        resolve(INV, review, PAIRS_OK)


def test_a_changed_file_voids_its_decision():
    inv = INV.copy()
    inv.loc[inv["relpath"] == "B/b2.jpg", "sha256"] = "changed"
    with pytest.raises(ValueError, match="sha256"):
        resolve(inv, _review_ok(), PAIRS_OK)


def test_a_byte_identical_file_outside_its_review_group_is_refused():
    review = _review_ok()
    review.loc[review["id"] == "A-1", ["group_members", "group_labels"]] = ["A/a2.jpg", "A"]
    own_row = _review([{"id": "B-9", "relpath": "B/b1.jpg", "sha256": "s1", "folder_label": "B"}])
    review = pd.concat([review, own_row], ignore_index=True)
    with pytest.raises(ValueError, match="byte-identical"):
        resolve(INV, review, PAIRS_OK)


def test_relabel_and_keep_with_the_same_final_label_are_consistent():
    pairs = pd.concat(
        [PAIRS_OK, _pairs([{"a": "A/a3.jpg", "b": "C/c1.jpg", "verdict": "same_photo"}])],
        ignore_index=True,
    )
    pairs = pairs[~((pairs["a"] == "A/a1.jpg") & (pairs["b"] == "C/c1.jpg"))]
    out = resolve(INV, _review_ok(), pairs).set_index("relpath")
    assert out.loc["A/a3.jpg", "status"] == "kept"
    assert out.loc["C/c1.jpg", "status"] == "copy" and out.loc["C/c1.jpg", "final_label"] == "A"


def test_every_file_names_the_representative_of_its_photo_group():
    out = resolve(INV, _review_ok(), PAIRS_OK).set_index("relpath")
    assert out.loc["A/a4.jpg", "photo_rep"] == "A/a3.jpg"
    assert out.loc["B/b1.jpg", "photo_rep"] == "A/a1.jpg"
    assert out.loc["B/b4.jpg", "photo_rep"] == "B/b4.jpg"  # excluded contents too
