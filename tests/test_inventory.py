"""Per-image metadata used for the inventory, source clusters and shortcut checks."""

import io

import numpy as np
from helpers_icc import make_rgb_profile
from PIL import Image

from solar_fault_classification.data.inventory import (
    build_inventory,
    exif_camera_and_time,
    icc_description,
    is_greyscale_content,
    jpeg_quality_estimate,
    quantisation_signature,
    uniform_border_fraction,
)

RNG = np.random.default_rng(0)


def _noise(h=64, w=64) -> Image.Image:
    return Image.fromarray(RNG.integers(0, 255, (h, w, 3), dtype=np.uint8))


def _reopen(img: Image.Image, fmt="JPEG", **kw) -> Image.Image:
    buf = io.BytesIO()
    img.save(buf, fmt, **kw)
    return Image.open(io.BytesIO(buf.getvalue()))


def test_jpeg_quality_estimate_recovers_the_saved_quality():
    for q in (40, 75, 92):
        est, err = jpeg_quality_estimate(_reopen(_noise(), quality=q))
        assert est == q and err == 0


def test_quality_estimate_is_empty_for_png():
    assert jpeg_quality_estimate(_reopen(_noise(), "PNG")) == (None, None)


def test_quantisation_signature_groups_files_saved_the_same_way():
    a = quantisation_signature(_reopen(_noise(), quality=75))
    b = quantisation_signature(_reopen(_noise(), quality=75))
    c = quantisation_signature(_reopen(_noise(), quality=60))
    assert a == b and a != c and len(a) == 12
    assert quantisation_signature(_reopen(_noise(), "PNG")) == ""


def test_icc_description_reads_the_profile_name():
    tagged = _reopen(_noise(), "PNG", icc_profile=make_rgb_profile(2.2, "Test gamma RGB"))
    assert icc_description(tagged) == "Test gamma RGB"
    assert icc_description(_reopen(_noise(), "PNG")) == ""


def test_exif_camera_and_time_are_read():
    exif = Image.Exif()
    exif[0x010F] = "Canon"
    exif[0x0110] = "EOS 5D"
    exif[0x0132] = "2020:01:02 03:04:05"
    img = _reopen(_noise(), quality=90, exif=exif.tobytes())
    assert exif_camera_and_time(img) == ("Canon EOS 5D", "2020:01:02 03:04:05")
    assert exif_camera_and_time(_reopen(_noise(), quality=90)) == ("", "")


def test_greyscale_content_survives_jpeg_chroma_noise():
    ramp = np.tile(np.linspace(0, 255, 64, dtype=np.uint8), (64, 1))
    grey = _reopen(Image.fromarray(np.stack([ramp] * 3, axis=2)), quality=85).convert("RGB")
    assert is_greyscale_content(np.asarray(grey))
    assert not is_greyscale_content(np.asarray(_noise()))


def test_uniform_border_fraction_measures_padding_area():
    padded = np.full((100, 100, 3), 255, dtype=np.uint8)
    padded[10:90, 10:90] = np.asarray(_noise(80, 80))  # inner 80 x 80 -> 36 % padding
    assert abs(uniform_border_fraction(padded) - 0.36) < 0.03
    letterbox = np.zeros((100, 100, 3), dtype=np.uint8)
    letterbox[20:80] = np.asarray(_noise(60, 100))  # black bars top and bottom -> 40 %
    assert abs(uniform_border_fraction(letterbox) - 0.40) < 0.03
    assert uniform_border_fraction(np.asarray(_noise(100, 100))) == 0.0


def test_inventory_lists_every_image_with_class_and_hashes(tmp_path):
    root = tmp_path / "Faulty_solar_panel"
    (root / "Clean").mkdir(parents=True)
    (root / "Dusty" / "New").mkdir(parents=True)
    img = _noise(20, 30)
    img.save(root / "Clean" / "a.jpg", quality=90)
    (root / "Dusty" / "New" / "b.JPG").write_bytes((root / "Clean" / "a.jpg").read_bytes())
    img.save(root / "Dusty" / "c.png")  # same pixels as nothing else (PNG is lossless)
    inv = build_inventory(root)
    assert inv["relpath"].tolist() == ["Clean/a.jpg", "Dusty/New/b.JPG", "Dusty/c.png"]
    assert inv["folder_label"].tolist() == ["Clean", "Dusty", "Dusty"]
    assert inv.loc[0, "sha256"] == inv.loc[1, "sha256"] != inv.loc[2, "sha256"]
    assert inv.loc[0, "pixel_sha256"] == inv.loc[1, "pixel_sha256"]
    assert inv.loc[2, "real_format"] == "PNG" and inv.loc[2, "width"] == 30
    assert inv.loc[0, "jpeg_quality"] == 90
