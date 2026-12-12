"""Feature specs, the catalog file, and the per-image feature cache."""

import hashlib
import json

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from solar_fault_classification.features import catalog
from solar_fault_classification.features.catalog import FeatureSpec

PIX = FeatureSpec(kind="pixels", pixels=4)
COLOUR = FeatureSpec(kind="colour")


def _items(tmp_path, n, seed=0):
    rows = []
    rng = np.random.default_rng(seed)
    for i in range(n):
        path = tmp_path / f"img{i}.png"
        Image.fromarray(rng.integers(0, 256, (40, 60, 3), dtype=np.uint8)).save(path)
        rows.append(
            {
                "relpath": f"C/img{i}.png",
                "path": str(path),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
    return pd.DataFrame(rows)


def test_spec_round_trip_and_distinct_keys():
    specs = [
        FeatureSpec(kind="backbone", backbone="dinov2_vits14", img_size=224, pooling="cls"),
        FeatureSpec(
            kind="backbone", backbone="dinov2_vits14", img_size=224, pooling="cls", flip=True
        ),
        FeatureSpec(kind="backbone", backbone="dinov2_vits14", img_size=448, pooling="cls"),
        FeatureSpec(kind="backbone", backbone="dinov2_vits14", img_size=224, pooling="cls+mean"),
        FeatureSpec(
            kind="backbone", backbone="dinov2_vits14", img_size=224, pooling="cls", view="centre"
        ),
        FeatureSpec(
            kind="backbone",
            backbone="dinov2_vits14",
            img_size=224,
            pooling="cls",
            degrade="s160q70",
        ),
        PIX,
        COLOUR,
        FeatureSpec(kind="concat", parts=(PIX, COLOUR)),
    ]
    assert len({s.key for s in specs}) == len(specs)
    assert len({s.spec_hash() for s in specs}) == len(specs)
    for s in specs:
        assert FeatureSpec.from_dict(s.to_dict()) == s


def test_catalog_resolves_concatenation_parts(tmp_path):
    path = tmp_path / "features.yaml"
    path.write_text(
        "specs:\n"
        "  - {kind: pixels, pixels: 4}\n"
        "  - {kind: colour}\n"
        "  - {kind: concat, parts: [pixels4, hand-colour]}\n",
        "utf-8",
    )
    cat = catalog.load_catalog(path)
    concat = cat["concat[pixels4 & hand-colour]"]
    assert concat.parts == (PIX, COLOUR)


def test_catalog_rejects_unknown_parts_and_duplicates(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("specs:\n  - {kind: concat, parts: [nope]}\n", "utf-8")
    with pytest.raises(ValueError):
        catalog.load_catalog(bad)
    dup = tmp_path / "dup.yaml"
    dup.write_text("specs:\n  - {kind: colour}\n  - {kind: colour}\n", "utf-8")
    with pytest.raises(ValueError):
        catalog.load_catalog(dup)


def test_cache_computes_only_missing_rows_and_keeps_order(tmp_path):
    items = _items(tmp_path, 3)
    cache = tmp_path / "cache"
    first = catalog.get_features([PIX], items.iloc[:2], cache)[PIX.key]
    assert first.shape == (2, 4 * 4 * 3)
    both = catalog.get_features([PIX], items.iloc[::-1], cache)[PIX.key]
    assert np.array_equal(both[1:][::-1], first)  # rows follow the order asked for
    with np.load(catalog.cache_file(PIX, cache), allow_pickle=False) as z:
        assert sorted(z["relpath"].tolist()) == sorted(items["relpath"])


def test_cache_recomputes_a_row_whose_file_changed(tmp_path):
    items = _items(tmp_path, 2)
    cache = tmp_path / "cache"
    before = catalog.get_features([PIX], items, cache)[PIX.key]
    Image.new("RGB", (60, 40), (255, 0, 0)).save(items.loc[0, "path"])
    items.loc[0, "sha256"] = hashlib.sha256(open(items.loc[0, "path"], "rb").read()).hexdigest()
    after = catalog.get_features([PIX], items, cache)[PIX.key]
    assert not np.array_equal(after[0], before[0]) and np.allclose(after[0][0::3], 1.0)
    assert np.array_equal(after[1], before[1])


def test_cache_with_a_different_spec_definition_is_not_reused(tmp_path):
    items = _items(tmp_path, 2)
    cache = tmp_path / "cache"
    catalog.get_features([PIX], items, cache)
    side = catalog.cache_file(PIX, cache).with_suffix(".json")
    meta = json.loads(side.read_text("utf-8"))
    meta["spec_hash"] = "something-else"
    side.write_text(json.dumps(meta), "utf-8")
    with np.load(catalog.cache_file(PIX, cache)) as z:
        poisoned = {k: z[k] for k in z.files}
    poisoned["X"] = np.zeros_like(poisoned["X"])
    np.savez(catalog.cache_file(PIX, cache), **poisoned)
    again = catalog.get_features([PIX], items, cache)[PIX.key]
    assert again.any()  # recomputed, not the zeroed cache


def test_concat_is_the_parts_side_by_side(tmp_path):
    items = _items(tmp_path, 2)
    both = FeatureSpec(kind="concat", parts=(PIX, COLOUR))
    got = catalog.get_features([both, PIX, COLOUR], items, tmp_path / "cache")
    assert np.array_equal(got[both.key], np.hstack([got[PIX.key], got[COLOUR.key]]))


def test_no_cache_dir_computes_without_writing(tmp_path):
    items = _items(tmp_path, 1)
    out = catalog.get_features([PIX], items, None)[PIX.key]
    assert out.shape == (1, 48)
    assert not list(tmp_path.glob("**/*.npz"))


needs_weights = pytest.mark.skipif(
    not catalog.weights_present("dinov2_vits14"), reason="needs the pinned DINOv2-S weights"
)


@needs_weights
def test_an_images_backbone_features_do_not_depend_on_the_other_images(tmp_path):
    items = _items(tmp_path, 3, seed=4)
    spec = FeatureSpec(kind="backbone", backbone="dinov2_vits14", img_size=224, pooling="cls")
    together = catalog.get_features([spec], items, tmp_path / "c1")[spec.key]
    alone = catalog.get_features([spec], items.iloc[[1]], tmp_path / "c2")[spec.key]
    assert np.array_equal(together[1], alone[0])


@needs_weights
def test_flip_features_average_the_picture_and_its_mirror(tmp_path):
    items = _items(tmp_path, 1, seed=5)
    plain = FeatureSpec(kind="backbone", backbone="dinov2_vits14", img_size=224, pooling="cls")
    flip = FeatureSpec(
        kind="backbone", backbone="dinov2_vits14", img_size=224, pooling="cls", flip=True
    )
    mirror_path = tmp_path / "mirror.png"
    Image.open(items.loc[0, "path"]).transpose(Image.Transpose.FLIP_LEFT_RIGHT).save(mirror_path)
    mirror = pd.DataFrame([{"relpath": "C/m.png", "path": str(mirror_path), "sha256": "m"}])
    f = catalog.get_features([plain, flip], items, None)
    m = catalog.get_features([plain], mirror, None)[plain.key]
    assert np.allclose(f[flip.key][0], (f[plain.key][0] + m[0]) / 2, atol=1e-5)
