"""Raw-data helpers: junk filtering, safe extraction, listing and class assignment."""

import zipfile

import pytest

from solar_fault_classification.data.raw import (
    class_of,
    extract_raw,
    is_junk,
    list_images,
    write_manifest,
)


@pytest.mark.parametrize(
    "name",
    [
        "__MACOSX/a/._b.jpg",
        "x/.DS_Store",
        "x/desktop.ini",
        "x/Desktop.INI",
        "x/Thumbs.db",
        "x/._photo.jpg",
    ],
)
def test_junk_is_recognised(name):
    assert is_junk(name)


def test_images_are_not_junk():
    assert not is_junk("Faulty_solar_panel/Clean/Clean (1).jpg")


def test_extract_skips_junk_and_keeps_bytes(tmp_path):
    z = tmp_path / "a.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("Faulty_solar_panel/Clean/a.jpg", b"\xff\xd8abc")
        f.writestr("Faulty_solar_panel/Bird-drop/New/b.JPG", b"\xff\xd8def")
        f.writestr("Faulty_solar_panel/Clean/desktop.ini", b"junk")
        f.writestr("__MACOSX/Faulty_solar_panel/._a.jpg", b"junk")
    out = tmp_path / "out"
    assert extract_raw(z, out) == 2
    assert (out / "Faulty_solar_panel/Clean/a.jpg").read_bytes() == b"\xff\xd8abc"
    assert not (out / "Faulty_solar_panel/Clean/desktop.ini").exists()


def test_extract_refuses_path_traversal(tmp_path):
    z = tmp_path / "evil.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("../escape.txt", b"x")
    with pytest.raises(ValueError):
        extract_raw(z, tmp_path / "out")
    assert not (tmp_path / "escape.txt").exists()


def test_listing_is_recursive_case_insensitive_and_classed_by_top_folder(tmp_path):
    root = tmp_path / "Faulty_solar_panel"
    (root / "Bird-drop" / "New").mkdir(parents=True)
    (root / "Clean").mkdir()
    (root / "Bird-drop" / "New" / "1.JPG").write_bytes(b"x")
    (root / "Clean" / "Clean (1).png").write_bytes(b"y")
    (root / "Clean" / "notes.txt").write_text("not an image")
    files = list_images(root)
    assert [p.name for p in files] == ["1.JPG", "Clean (1).png"]
    assert class_of(files[0], root) == "Bird-drop"
    out = write_manifest(root, tmp_path / "m.csv")
    assert out.read_text().count("\n") == 3  # header + 2 rows


def test_listing_skips_hidden_folders_and_files(tmp_path):
    root = tmp_path / "Faulty_solar_panel"
    (root / ".tool" / "cache").mkdir(parents=True)
    (root / "Clean").mkdir()
    (root / ".tool" / "cache" / "x.jpg").write_bytes(b"x")
    (root / "Clean" / ".hidden.jpg").write_bytes(b"x")
    (root / "Clean" / "Clean (1).jpg").write_bytes(b"x")
    assert [p.relative_to(root).as_posix() for p in list_images(root)] == ["Clean/Clean (1).jpg"]
