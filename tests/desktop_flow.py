"""Exercise real Tk widget events and exported image I/O under a display."""

from math import ceil
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import tkinter as tk

from PIL import Image

from lensrail.desk import Desk
from lensrail.samples import DEMO_ANCHOR, DEMO_ORIGINS


def drag(desk, box):
    x, y, width, height, area = desk.viewport
    left, top, right, bottom = area

    def canvas_point(px, py):
        return (x + ceil((px - left) * width / (right - left)),
                y + ceil((py - top) * height / (bottom - top)))

    start = canvas_point(box[0], box[1])
    end = canvas_point(box[2] - 1, box[3] - 1)
    for event, point in (
        ("<ButtonPress-1>", start), ("<B1-Motion>", end), ("<ButtonRelease-1>", end),
    ):
        desk.canvas.event_generate(event, x=point[0], y=point[1])
        desk.root.update()


def main():
    with TemporaryDirectory() as directory:
        root = tk.Tk()
        try:
            desk = Desk(root)
            root.update()
            with patch("lensrail.desk.filedialog.askdirectory", return_value=directory):
                desk.open_sample()
            root.update()
            desk.clear_alignment()
            desk.set_mode("Align")
            drag(desk, DEMO_ANCHOR)
            assert desk.project.anchor == DEMO_ANCHOR, desk.project.anchor
            assert tuple((p.dx, p.dy) for p in desk.result.placements) == DEMO_ORIGINS
            desk.set_mode("Crop")
            drag(desk, (180, 90, 266, 163))
            assert desk.result.area == (180, 90, 266, 163), desk.result.area

            desk.layers.selection_clear(0, "end")
            desk.layers.selection_set(2)
            desk.set_mode("Override")
            drag(desk, (198, 107, 211, 122))
            assert desk.result.probe(202, 112)[1] == 2
            desk.set_mode("Erase")
            drag(desk, (199, 109, 205, 116))
            assert desk.result.probe(202, 112)[:2] == (1, 1)
            desk.undo_override()
            point = (202 - 180, 112 - 90)
            expected = desk.project.layers[2].image.getpixel((202 - 5, 112 + 3))
            target = Path(directory) / "slide.png"
            with patch("lensrail.desk.filedialog.asksaveasfilename", return_value=str(target)):
                desk.save_composite()
            with Image.open(target) as image:
                assert image.size == (86, 73)
                assert image.getpixel(point) == expected

            # Focus region: restrict automatic comparison inside an oval to the
            # near layer, then confirm the unchecked middle layer cannot win there.
            desk.set_mode("Region")
            for variable in desk.region_vars:
                variable.set(False)
            desk.region_vars[0].set(True)
            drag(desk, (196, 100, 214, 128))
            assert len(desk.project.regions) == 1
            region = desk.project.regions[0]
            assert region.layer_ids == (desk.project.layers[0].id,)
            # The surviving override points at the far layer, which the region does
            # not offer; the manual stroke still wins over the restricted automatic map.
            assert desk.result.probe(202, 112)[1] == 2
            assert desk.result.probe(202, 112)[0] == 0
            # Erase that stroke and the region-limited automatic choice appears.
            desk.set_mode("Erase")
            drag(desk, (198, 107, 211, 122))
            assert desk.result.probe(202, 112)[:2] == (0, 0)
            # Outside the oval automatic ownership is unchanged.
            assert desk.result.probe(240, 112)[:2] == (1, 1)
            # A later overlapping region that offers the far layer overrides the first.
            desk.set_mode("Region")
            desk.region_vars[2].set(True)
            drag(desk, (200, 104, 212, 122))
            assert len(desk.project.regions) == 2
            assert len(desk.project.regions[1].layer_ids) == 2
            automatic, final = desk.result.probe(205, 112)[:2]
            assert automatic != 1 and final != 1
            desk.undo_region()
            assert len(desk.project.regions) == 1
            # The focus map colors follow the same ownership as the composite.
            focus = desk.result.focus_image()
            from lensrail.render import COLORS
            owner = desk.result.owners.getpixel((202 - desk.result.area[0],
                                                  112 - desk.result.area[1]))
            assert focus.getpixel((202 - desk.result.area[0],
                                   112 - desk.result.area[1])) == COLORS[owner]
            print(f"Tk flow: registration {DEMO_ORIGINS}; crop {image.size}; "
                  f"override RGB {expected}; focus regions {len(desk.project.regions)}")
        finally:
            root.destroy()


if __name__ == "__main__":
    main()
