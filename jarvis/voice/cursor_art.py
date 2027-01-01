"""
cursor_art.py: what Jarvis's cursor looks like: a rounded arrowhead of blue
light, used by both cursors so they are clearly the same hand:
  * the ghost cursor that flies to a spot (pointer.py)
  * your own mouse pointer while Jarvis drives it (jarvis_cursor.py)

Why an arrow and not the ring it replaced (2027-01-01): a ring covers what it
points at, and nobody reads a ring as "a cursor". An arrow touches the spot
with its tip and leaves the button readable. A short ripple on landing does what
the ring was good for: showing the exact spot.
"""

import functools

from PIL import Image, ImageChops, ImageDraw, ImageFilter

from jarvis.voice import style

# The outline in pixels of a 100% screen, tip at (0, 0). The same on both sides of
# its diagonal, without the classic stem: a calmer shape that still reads at once.
_SHAPE = ((0.0, 0.0), (5.9, 20.6), (9.6, 9.6), (20.6, 5.9))
_ROUND = (1.3, 2.2, 1.6, 2.2)  # how far before each corner the curve starts
LIGHT, DEEP = style.ORB[1], style.ORB[0]  # the orb's ring and core: lit at the tip, deep at the tail
SS = 4  # drawn 4x bigger, then shrunk: smooth edges


def outline(k: float, at: tuple[float, float] = (0.0, 0.0)) -> list[tuple[float, float]]:
    """The arrow with its corners rounded, as a polygon. k = drawing pixels per screen pixel."""
    points = []
    for i, (corner, reach) in enumerate(zip(_SHAPE, _ROUND, strict=True)):
        ends = []
        for other in (_SHAPE[i - 1], _SHAPE[(i + 1) % len(_SHAPE)]):
            dx, dy = other[0] - corner[0], other[1] - corner[1]
            far = reach / (dx * dx + dy * dy) ** 0.5
            ends.append((corner[0] + dx * far, corner[1] + dy * far))
        # A quadratic Bezier: from one end to the other, pulled towards the corner.
        for step in range(7):
            t = step / 6
            points.append(tuple(at[a] + k * ((1 - t) ** 2 * ends[0][a] + 2 * t * (1 - t) * corner[a] + t * t * ends[1][a])
                                for a in (0, 1)))
    return points


def _ramp(size: tuple[int, int], tip: tuple[float, float], k: float) -> Image.Image:
    """The light: LIGHT at the tip, DEEP at the far corners, along the arrow's diagonal."""
    # Made small and stretched: PIL has no diagonal gradient, and a loop over every pixel is slow.
    small = Image.new("RGB", (24, 24))
    small.putdata([tuple(round(a + (b - a) * min(1.0, (x + y) / 40)) for a, b in zip(LIGHT, DEEP, strict=True))
                   for y in range(24) for x in range(24)])
    out = Image.new("RGB", size, DEEP)
    side = round(24 * k)
    out.paste(small.resize((side, side), Image.Resampling.BILINEAR), (round(tip[0]), round(tip[1])))
    return out


@functools.lru_cache(maxsize=8)
def arrow(scale: float, pad: float = 9.0, glow: bool = True) -> Image.Image:
    """The arrow as an RGBA picture with its tip at (pad * scale, pad * scale). Kept, so it is drawn once per screen scale."""
    k = scale * SS
    side = round((21 + 2 * pad) * scale) * SS
    tip = (pad * k, pad * k)
    points = outline(k, tip)
    picture = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    # A dark shadow for white pages, a blue glow for dark ones. Under each other, both work on both.
    under = Image.new("RGBA", picture.size, (0, 0, 0, 0))
    ImageDraw.Draw(under).polygon([(x, y + 1.6 * k) for x, y in points], fill=(0, 0, 0, 120))
    picture.alpha_composite(under.filter(ImageFilter.GaussianBlur(1.7 * k)))
    if glow:
        light = Image.new("RGBA", picture.size, DEEP + (0,))
        ImageDraw.Draw(light).polygon(points, fill=DEEP + (150,))
        picture.alpha_composite(light.filter(ImageFilter.GaussianBlur(3.2 * k)))
    # White first, a little larger: the rim that holds the shape on any page.
    rim = ImageDraw.Draw(picture)
    rim.polygon(points, fill=(255, 255, 255, 255))
    rim.line([*points, points[0], points[1]], fill=(255, 255, 255, 255), width=round(2.6 * k), joint="curve")
    mask = Image.new("L", picture.size, 0)
    ImageDraw.Draw(mask).polygon(points, fill=255)
    picture.paste(_ramp(picture.size, tip, k), (0, 0), mask)
    # A faint highlight along the upper edge, as on glass lit from the tip.
    lit = ImageChops.subtract(mask, ImageChops.offset(mask, round(0.9 * k), round(0.9 * k)))
    picture.paste((255, 255, 255), (0, 0), lit.point(lambda v: v * 90 // 255))
    return picture.resize((side // SS, side // SS), Image.Resampling.LANCZOS)
