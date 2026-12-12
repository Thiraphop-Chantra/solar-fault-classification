"""The canonical loader returns 8-bit RGB for every format and applies EXIF orientation."""

import io

import numpy as np
from PIL import Image

from solar_fault_classification.data.image_io import load_rgb


def _save(img: Image.Image, path, **kw):
    img.save(path, **kw)
    return path


def test_rgba_is_composited_on_white(tmp_path):
    img = Image.new("RGBA", (4, 4), (255, 0, 0, 0))  # fully transparent red
    out = load_rgb(_save(img, tmp_path / "a.png"))
    assert out.mode == "RGB"
    assert np.asarray(out)[0, 0].tolist() == [255, 255, 255]


def test_palette_transparency_and_sixteen_bit(tmp_path):
    pal = Image.new("P", (4, 4), 0)
    pal.putpalette([0, 0, 0] * 256)
    pal.info["transparency"] = 0
    assert load_rgb(_save(pal, tmp_path / "p.png")).mode == "RGB"
    arr = np.arange(16, dtype=np.uint16).reshape(4, 4) * 4000
    out = load_rgb(_save(Image.fromarray(arr), tmp_path / "s.png"))
    assert out.mode == "RGB" and np.asarray(out).dtype == np.uint8


def test_exif_orientation_is_applied(tmp_path):
    img = Image.new("RGB", (6, 4), (0, 128, 0))
    exif = Image.Exif()
    exif[0x0112] = 6  # display rotated 90° clockwise
    buf = io.BytesIO()
    img.save(buf, "JPEG", exif=exif.tobytes())
    p = tmp_path / "r.jpg"
    p.write_bytes(buf.getvalue())
    assert load_rgb(p).size == (4, 6)
    assert load_rgb(p, apply_exif=False).size == (6, 4)


def test_extension_does_not_matter(tmp_path):
    p = tmp_path / "actually_png.jpg"
    Image.new("RGB", (3, 3), (1, 2, 3)).save(p, format="PNG")
    assert np.asarray(load_rgb(p))[1, 1].tolist() == [1, 2, 3]


# ---- S1 loader policy (decision D12) ----------------------------------------------------------

import pytest  # noqa: E402
from helpers_icc import make_rgb_profile  # noqa: E402
from PIL import ImageCms  # noqa: E402

from solar_fault_classification.data.image_io import ImageLoadError, safe_load_rgb  # noqa: E402


def _jpeg_bytes(img: Image.Image, **kw) -> bytes:
    buf = io.BytesIO()
    img.save(buf, "JPEG", **kw)
    return buf.getvalue()


def test_linear_light_profile_is_converted_to_srgb(tmp_path):
    # 128/255 = 50.2 % linear light; its sRGB encoding is 1.055 * 0.502 ** (1 / 2.4) - 0.055 ≈ 188.
    p = tmp_path / "linear.png"
    Image.new("RGB", (4, 4), (128, 128, 128)).save(
        p, icc_profile=make_rgb_profile(1.0, "Test linear RGB")
    )
    assert 183 <= np.asarray(load_rgb(p))[0, 0, 0] <= 193
    assert np.asarray(load_rgb(p, to_srgb=False))[0, 0, 0] == 128


def test_srgb_tagged_image_keeps_its_pixels(tmp_path):
    p = tmp_path / "srgb.png"
    srgb = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    Image.new("RGB", (4, 4), (10, 128, 250)).save(p, icc_profile=srgb)
    got = np.asarray(load_rgb(p), dtype=int)[0, 0]
    assert np.abs(got - np.array([10, 128, 250])).max() <= 1


def test_broken_profile_falls_back_to_raw_pixels_with_a_warning(tmp_path):
    p = tmp_path / "broken.png"
    Image.new("RGB", (4, 4), (10, 20, 30)).save(p, icc_profile=b"this is not an ICC profile")
    with pytest.warns(UserWarning, match="ICC"):
        out = load_rgb(p)
    assert np.asarray(out)[0, 0].tolist() == [10, 20, 30]


def test_empty_file_raises_load_error(tmp_path):
    p = tmp_path / "empty.jpg"
    p.write_bytes(b"")
    with pytest.raises(ImageLoadError) as e:
        load_rgb(p)
    assert e.value.reason == "empty"


def test_non_image_bytes_raise_load_error(tmp_path):
    p = tmp_path / "notes.jpg"
    p.write_bytes(b"these bytes are text, not an image " * 20)
    with pytest.raises(ImageLoadError) as e:
        load_rgb(p)
    assert e.value.reason == "not_an_image"


def test_truncated_jpeg_fails_unless_allowed(tmp_path):
    rng = np.random.default_rng(0)
    noise = Image.fromarray(rng.integers(0, 255, (64, 64, 3), dtype=np.uint8))
    data = _jpeg_bytes(noise, quality=90)
    p = tmp_path / "cut.jpg"
    p.write_bytes(data[: len(data) // 2])
    with pytest.raises(ImageLoadError) as e:
        load_rgb(p)
    assert e.value.reason == "truncated"
    with pytest.warns(UserWarning, match="truncated"):
        out = load_rgb(p, allow_truncated=True)
    assert out.size == (64, 64) and out.mode == "RGB"


def test_too_many_pixels_raise_load_error(tmp_path, monkeypatch):
    p = tmp_path / "big.png"
    Image.new("RGB", (100, 100)).save(p)
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 1_000)  # 10,000 px is over twice the limit
    with pytest.raises(ImageLoadError) as e:
        load_rgb(p)
    assert e.value.reason == "too_large"


def test_safe_load_reports_instead_of_raising(tmp_path):
    bad = tmp_path / "empty.png"
    bad.write_bytes(b"")
    img, err = safe_load_rgb(bad)
    assert img is None and err is not None and err.reason == "empty"
    good = tmp_path / "ok.png"
    Image.new("RGB", (3, 2), (5, 6, 7)).save(good)
    img, err = safe_load_rgb(good)
    assert err is None and img is not None and img.size == (3, 2)


def test_greyscale_gives_three_equal_channels(tmp_path):
    p = tmp_path / "grey.png"
    Image.new("L", (3, 3), 77).save(p)
    assert np.asarray(load_rgb(p))[1, 1].tolist() == [77, 77, 77]


def test_grey_with_alpha_is_composited_on_white(tmp_path):
    p = tmp_path / "la.png"
    Image.new("LA", (2, 2), (0, 0)).save(p)  # black, fully transparent
    assert np.asarray(load_rgb(p))[0, 0].tolist() == [255, 255, 255]


def test_cmyk_jpeg_white_stays_white(tmp_path):
    p = tmp_path / "cmyk.jpg"
    p.write_bytes(_jpeg_bytes(Image.new("CMYK", (8, 8), (0, 0, 0, 0)), quality=95))
    out = np.asarray(load_rgb(p))
    assert out.shape == (8, 8, 3) and out.min() >= 245


def test_multi_frame_file_returns_its_first_frame(tmp_path):
    p = tmp_path / "two.gif"
    red, blue = Image.new("RGB", (4, 4), (255, 0, 0)), Image.new("RGB", (4, 4), (0, 0, 255))
    red.save(p, save_all=True, append_images=[blue])
    assert np.asarray(load_rgb(p))[0, 0].tolist() == [255, 0, 0]
