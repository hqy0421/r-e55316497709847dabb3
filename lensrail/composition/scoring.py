"""Automatic focus scores and pixel selection."""

from PIL import Image, ImageChops, ImageDraw, ImageFilter

from lensrail.registration import intersect
from lensrail.stack.project import Box, FocusRegion

# Score difference from a smoothed luminance field in a local neighborhood.
def detail_score(image: Image.Image) -> Image.Image:
    gray = image.convert("L")
    return ImageChops.difference(gray, gray.filter(ImageFilter.GaussianBlur(1.1))).filter(
        ImageFilter.BoxBlur(2)
    )


_NONZERO = [0] + [255] * 255


def region_mask(box: Box, area: Box, size: tuple[int, int]) -> Image.Image:
    """Elliptical mask for a focus region, clipped to the rendered area."""
    visible = intersect(area, box)
    mask = Image.new("L", size)
    if visible is None:
        return mask
    x0, y0, x1, y1 = visible
    left = x0 - area[0]
    top = y0 - area[1]
    ImageDraw.Draw(mask).ellipse(
        (left, top, left + (x1 - x0) - 1, top + (y1 - y0) - 1), fill=255
    )
    return mask


def _select(scores: tuple[Image.Image, ...], allowed: tuple[int, ...],
            mask: Image.Image | None) -> Image.Image:
    first = allowed[0]
    owners = Image.new("L", scores[first].size, first)
    best = scores[first]
    for index in allowed[1:]:
        score = scores[index]
        stronger = ImageChops.subtract(score, best).point(_NONZERO)
        if mask is not None:
            stronger = ImageChops.multiply(stronger, mask)
        owners.paste(index, mask=stronger)
        best = ImageChops.lighter(best, score)
    return owners


def automatic_map(aligned: tuple[Image.Image, ...]) -> Image.Image:
    """Store the index of the highest-scoring source at each output pixel."""
    scores = tuple(detail_score(image) for image in aligned)
    return _select(scores, tuple(range(len(aligned))), None)


def restricted_automatic_map(aligned: tuple[Image.Image, ...], area: Box,
                             regions: tuple[FocusRegion, ...],
                             layer_ids: tuple[str, ...]) -> Image.Image:
    """Automatic ownership with elliptical focus regions limiting the compared
    layers. Outside every region all layers compete. Regions apply in storage
    order, so later regions own every pixel where their ellipses overlap."""
    scores = tuple(detail_score(image) for image in aligned)
    owners = _select(scores, tuple(range(len(aligned))), None)
    positions = {identity: index for index, identity in enumerate(layer_ids)}
    for region in regions:
        mask = region_mask(region.box, area, owners.size)
        if not mask.getbbox():
            continue
        allowed = tuple(positions[identity] for identity in region.layer_ids)
        limited = _select(scores, allowed, mask)
        owners.paste(limited, mask=mask)
    return owners


def compose(aligned: tuple[Image.Image, ...], owners: Image.Image) -> Image.Image:
    result = aligned[0].copy()
    for index, image in enumerate(aligned[1:], start=1):
        mask = owners.point([255 if slot == index else 0 for slot in range(256)])
        result.paste(image, mask=mask)
    return result
