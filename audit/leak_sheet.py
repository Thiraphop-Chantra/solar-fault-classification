"""S4: contact sheet of the train-test links found by the duplicate review (leak_links.csv).

uv run python audit/leak_sheet.py
"""

from __future__ import annotations

import _common as C
from duplicates_check import load_picture
from PIL import Image, ImageDraw, ImageFont


def main(box: int = 520) -> None:
    links = C.read_csv(C.AUDIT / "leak_links.csv").drop_duplicates(
        ["test_relpath", "train_relpath"]
    )
    im = C.read_csv(C.RESULTS / "data" / "images.csv")
    label = dict(zip(im.relpath, im.final_label, strict=True))
    font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 20)
    rows = []
    for r in links.itertuples():
        tiles = []
        for rel, cid, side in (
            (r.train_relpath, r.train_id, "train"),
            (r.test_relpath, r.test_id, "test"),
        ):
            pic = load_picture(C.RAW / rel)
            pic.thumbnail((box, box), Image.Resampling.LANCZOS)
            t = Image.new("RGB", (box, box + 30), "white")
            t.paste(pic, ((box - pic.width) // 2, 30 + (box - pic.height) // 2))
            ImageDraw.Draw(t).text(
                (4, 4),
                f"{side}: {cid} {label[rel]} ({rel.split('/')[-1]})",
                fill="black",
                font=font,
            )
            tiles.append(t)
        row = Image.new("RGB", (2 * box + 20, box + 64), "white")
        ImageDraw.Draw(row).text((4, 4), f"{r.pair_id}: {r.verdict}", fill="black", font=font)
        for k, t in enumerate(tiles):
            row.paste(t, (k * (box + 20), 32))
        rows.append(row)
    sheet = Image.new("RGB", (rows[0].width, sum(r.height for r in rows)), "white")
    y = 0
    for r in rows:
        sheet.paste(r, (0, y))
        y += r.height
    C.FIGURES.mkdir(parents=True, exist_ok=True)
    sheet.save(C.FIGURES / "leak_pairs.png")
    print(C.FIGURES / "leak_pairs.png", sheet.size)


if __name__ == "__main__":
    main()
