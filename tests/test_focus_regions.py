"""Focus regions: elliptical zones that limit which layers automatic comparison uses."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image, ImageDraw

from lensrail.composition.render import render_project, render_strokes
from lensrail.composition.scoring import region_mask, restricted_automatic_map
from lensrail.project import FocusRegion, Stroke, load_project, save_project
from lensrail.retouching.strokes import apply_strokes


def frame(patch_box, ground):
    image = Image.new("RGB", (80, 60), ground)
    draw = ImageDraw.Draw(image)
    x0, y0, x1, y1 = patch_box
    for row in range(y0, y1):
        for col in range(x0, x1):
            if (row + col) % 2 == 0:
                draw.point((col, row), fill=(255, 255, 255))
    return image


def stack_project(tmp):
    # Layer 0 is sharp on the left patch, layer 1 on the right patch.
    paths = []
    for index, (patch, ground) in enumerate((
        ((10, 10, 30, 30), (40, 40, 40)),
        ((50, 30, 70, 50), (60, 60, 60)),
    )):
        path = Path(tmp) / f"frame-{index}.png"
        frame(patch, ground).save(path)
        paths.append(path)
    from lensrail.project import import_frames
    return import_frames(paths)


class FocusRegionTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.project = stack_project(self.directory.name)
        self.ids = tuple(layer.id for layer in self.project.layers)
        self.area = (0, 0, 80, 60)

    def test_unrestricted_picks_the_sharp_layer_each_side(self):
        result = render_project(self.project)
        self.assertEqual(result.owners.getpixel((20, 20)), 0)
        self.assertEqual(result.owners.getpixel((60, 40)), 1)

    def test_region_limits_automatic_choice_but_leaves_outside_untouched(self):
        # Ellipse around the right-hand patch where layer 1 normally wins.
        region = FocusRegion((45, 25, 75, 55), (self.ids[0],))
        result = render_project(replace(self.project, regions=(region,)))
        # Inside the ellipse only layer 0 may be chosen, even though layer 1 is sharper.
        self.assertEqual(result.owners.getpixel((60, 40)), 0)
        # The left patch is outside every ellipse and keeps the normal result.
        self.assertEqual(result.owners.getpixel((20, 20)), 0)
        # A sharp layer-1 spot outside the ellipse is unrestricted and keeps its owner.
        self.assertEqual(result.owners.getpixel((48, 28)), 1)

    def test_pixels_outside_the_ellipse_are_not_restricted(self):
        # The enclosing rectangle reaches near the left patch, but the ellipse does not.
        region = FocusRegion((10, 25, 75, 55), (self.ids[0],))
        result = render_project(replace(self.project, regions=(region,)))
        self.assertEqual(result.owners.getpixel((20, 20)), 0)  # above the ellipse
        self.assertEqual(result.owners.getpixel((60, 40)), 0)  # inside the ellipse

    def test_manual_override_to_an_unchecked_layer_is_kept_inside_a_region(self):
        region = FocusRegion((45, 25, 75, 55), (self.ids[0],))
        override = Stroke((55, 35, 66, 46), self.ids[1])
        project = replace(self.project, regions=(region,), strokes=(override,))
        result = render_project(project)
        # The stroke points at a layer the region does not offer; the stroke still wins.
        self.assertEqual(result.owners.getpixel((60, 40)), 1)

    def test_erasing_the_override_reveals_the_restricted_automatic_result(self):
        region = FocusRegion((45, 25, 75, 55), (self.ids[0],))
        override = Stroke((55, 35, 66, 46), self.ids[1])
        erase = Stroke((58, 38, 63, 43), None)
        project = replace(self.project, regions=(region,), strokes=(override, erase))
        result = render_project(project)
        # Where the erase stroke applies, ownership falls back to the region-limited map.
        self.assertEqual(result.owners.getpixel((60, 40)), 0)
        # A pixel still covered only by the override keeps its manual layer.
        self.assertEqual(result.owners.getpixel((56, 36)), 1)

    def test_overlapping_regions_the_later_one_wins(self):
        first = FocusRegion((30, 20, 70, 50), (self.ids[0],))
        second = FocusRegion((50, 25, 75, 55), (self.ids[1],))
        result = render_project(replace(self.project, regions=(first, second)))
        # Inside the overlap the later region offers only layer 1.
        self.assertEqual(result.owners.getpixel((58, 40)), 1)
        # Inside only the first ellipse layer 0 is still the sole candidate.
        self.assertEqual(result.owners.getpixel((36, 30)), 0)

    def test_focus_map_and_composite_share_ownership_everywhere(self):
        region = FocusRegion((40, 20, 75, 55), (self.ids[0],))
        override = Stroke((12, 12, 24, 24), self.ids[1])
        result = render_project(replace(self.project, regions=(region,),
                                        strokes=(override,)))
        focus = result.focus_image()
        from lensrail.render import COLORS
        for x, y in ((60, 40), (20, 20), (15, 15), (72, 32)):
            owner = result.owners.getpixel((x, y))
            self.assertEqual(focus.getpixel((x, y)), COLORS[owner])
            self.assertEqual(result.composite.getpixel((x, y)),
                             result.aligned[owner].getpixel((x, y)))

    def test_project_round_trip_preserves_regions_and_pixels(self):
        region = FocusRegion((40, 20, 75, 55), (self.ids[0],))
        project = replace(self.project, regions=(region,))
        path = Path(self.directory.name) / "stack" / "project.json"
        path.parent.mkdir()
        save_project(project, path)
        restored = load_project(path)
        self.assertEqual(restored.regions, project.regions)
        replay = render_project(restored)
        expected = render_project(project)
        self.assertEqual(replay.owners.tobytes(), expected.owners.tobytes())
        self.assertEqual(replay.composite.tobytes(), expected.composite.tobytes())

    def test_project_without_regions_stays_loadable(self):
        path = Path(self.directory.name) / "legacy.json"
        save_project(self.project, path)
        import json
        payload = json.loads(path.read_text(encoding="utf-8"))
        del payload["regions"]
        path.write_text(json.dumps(payload), encoding="utf-8")
        restored = load_project(path)
        self.assertEqual(restored.regions, ())

    def test_render_strokes_recomputes_when_regions_change(self):
        base = render_project(self.project)
        self.assertEqual(base.owners.getpixel((60, 40)), 1)
        region = FocusRegion((45, 25, 75, 55), (self.ids[0],))
        updated = render_strokes(replace(self.project, regions=(region,)), base)
        self.assertEqual(updated.owners.getpixel((60, 40)), 0)
        self.assertEqual(updated.automatic.getpixel((60, 40)), 0)

    def test_region_mask_is_clipped_to_the_rendered_area(self):
        mask = region_mask((-10, -10, 40, 30), self.area, (80, 60))
        self.assertEqual(mask.size, (80, 60))
        self.assertEqual(mask.getbbox(), (0, 0, 40, 30))
        self.assertEqual(mask.getpixel((15, 10)), 255)
        # Region fully outside the area yields an empty mask.
        outside = region_mask((90, 70, 120, 100), self.area, (80, 60))
        self.assertIsNone(outside.getbbox())

    def test_restricted_map_matches_unrestricted_without_regions(self):
        from lensrail.composition.scoring import automatic_map
        aligned = tuple(layer.image for layer in self.project.layers)
        restricted = restricted_automatic_map(aligned, self.area, (), self.ids)
        self.assertEqual(restricted.tobytes(), automatic_map(aligned).tobytes())

    def test_apply_strokes_still_sits_on_top_of_a_restricted_map(self):
        region = FocusRegion((45, 25, 75, 55), (self.ids[0],))
        result = render_project(replace(self.project, regions=(region,)))
        override = Stroke((55, 35, 66, 46), self.ids[1])
        owners = apply_strokes(result.automatic, result.area, self.ids, (override,))
        self.assertEqual(owners.getpixel((60, 40)), 1)
        # Outside both the stroke and the ellipse the restricted automatic map survives.
        self.assertEqual(owners.getpixel((69, 28)), 1)

    def test_saved_project_rejects_a_region_without_layers_or_unknown_layer(self):
        path = Path(self.directory.name) / "bad.json"
        save_project(self.project, path)
        import json
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["regions"] = [{"box": [0, 0, 10, 10], "layer_ids": []}]
        path.write_text(json.dumps(payload), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "focus region"):
            load_project(path)
        payload["regions"] = [{"box": [0, 0, 10, 10], "layer_ids": ["missing"]}]
        path.write_text(json.dumps(payload), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "focus region"):
            load_project(path)


if __name__ == "__main__":
    unittest.main()
