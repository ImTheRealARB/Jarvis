"""
pictures.py: the small drawings on an answer card (hud.py): the weather, and
the line that shows a trend.

Drawn here from circles and lines instead of using an icon font, because
Windows' own icon font has no weather, and emoji look like stickers on glass.
Each picture is drawn four times too large and shrunk, which smooths its edges,
and kept: the same card is shown for many frames.
"""

import functools
import math

from PIL import Image, ImageDraw

from jarvis.voice import style

_SUN, _MOON = (255, 205, 86), (246, 232, 184)
_CLOUD, _CLOUD_DARK = (240, 243, 249), (186, 193, 206)
_RAIN, _SNOW = (122, 176, 255), (225, 238, 255)
_LARGER = 4


@functools.lru_cache(maxsize=32)
def weather(name: str, size: int) -> Image.Image:
    """One of "sun", "moon", "cloud", "fog", "rain", "storm", "snow" as a size x size see-through picture."""
    n = size * _LARGER
    img = Image.new("RGBA", (n, n), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)

    def disc(x: float, y: float, r: float, colour) -> None:  # positions and sizes are fractions of the picture
        d.ellipse(((x - r) * n, (y - r) * n, (x + r) * n, (y + r) * n), fill=colour)

    def stroke(x0: float, y0: float, x1: float, y1: float, wide: float, colour) -> None:
        d.line((x0 * n, y0 * n, x1 * n, y1 * n), fill=colour, width=round(wide * n))
        disc(x0, y0, wide / 2, colour)  # PIL's lines end square; a disc rounds them off
        disc(x1, y1, wide / 2, colour)

    def cloud(y: float, colour) -> None:
        disc(0.30, y + 0.10, 0.17, colour)
        disc(0.50, y - 0.02, 0.24, colour)
        disc(0.72, y + 0.08, 0.19, colour)
        d.rounded_rectangle((0.13 * n, (y + 0.05) * n, 0.91 * n, (y + 0.27) * n), radius=0.11 * n, fill=colour)

    if name == "sun":
        disc(0.5, 0.5, 0.21, _SUN)
        for i in range(8):
            c, s = math.cos(i * math.pi / 4), math.sin(i * math.pi / 4)
            stroke(0.5 + c * 0.32, 0.5 + s * 0.32, 0.5 + c * 0.41, 0.5 + s * 0.41, 0.065, _SUN)
    elif name == "moon":
        disc(0.48, 0.52, 0.34, _MOON)
        disc(0.63, 0.40, 0.29, (0, 0, 0, 0))  # bite a piece out: this wipes the pixels, it doesn't paint them
    elif name == "cloud":
        cloud(0.46, _CLOUD)
    elif name == "fog":
        cloud(0.32, _CLOUD)
        stroke(0.20, 0.74, 0.80, 0.74, 0.06, _CLOUD_DARK)
        stroke(0.30, 0.89, 0.70, 0.89, 0.06, _CLOUD_DARK)
    elif name in ("rain", "storm", "snow"):
        cloud(0.32, _CLOUD if name != "storm" else _CLOUD_DARK)
        if name == "rain":
            for x in (0.32, 0.53, 0.74):
                stroke(x, 0.72, x - 0.07, 0.90, 0.065, _RAIN)
        elif name == "snow":
            for x, y in ((0.30, 0.74), (0.52, 0.74), (0.74, 0.74), (0.41, 0.90), (0.63, 0.90)):
                disc(x, y, 0.045, _SNOW)
        else:
            bolt = ((0.56, 0.52), (0.38, 0.78), (0.50, 0.78), (0.44, 0.98), (0.66, 0.69), (0.53, 0.69))
            d.polygon([(x * n, y * n) for x, y in bolt], fill=_SUN)
    else:
        raise ValueError(f"no such weather picture: {name}")
    return img.resize((size, size), Image.Resampling.LANCZOS)


WEATHER = ("sun", "moon", "cloud", "fog", "rain", "storm", "snow")


@functools.lru_cache(maxsize=16)
def trend(values: tuple[float, ...], w: int, h: int, stroke: float, colour: tuple[int, int, int]) -> Image.Image:
    """
    A small line through the values, oldest at the left, with a soft fill
    under it and a dot on the newest. No axis and no numbers: it only says
    "rising", "falling" or "jumpy"; the card's value says the rest.
    """
    n = 3
    line = Image.new("L", (w * n, h * n), 0)
    d = ImageDraw.Draw(line)
    low, high = min(values), max(values)
    span = (high - low) or 1.0  # a flat line is drawn in the middle
    pad = stroke * 2.2
    points = []
    for i, v in enumerate(values):
        up = (v - low) / span if high > low else 0.5
        points.append(((pad + (w - 2 * pad) * i / (len(values) - 1)) * n, (h - pad - (h - 2 * pad) * up) * n))
    d.line(points, fill=255, width=max(1, round(stroke * n)), joint="curve")
    x, y = points[-1]
    r = stroke * 1.9 * n
    d.ellipse((x - r, y - r, x + r, y + r), fill=255)

    under = Image.new("L", line.size, 0)
    ImageDraw.Draw(under).polygon([*points, (points[-1][0], h * n), (points[0][0], h * n)], fill=255)
    fade = Image.linear_gradient("L").resize(line.size).point(lambda v: (255 - v) * 70 // 255)  # strongest at the top
    from PIL import ImageChops

    alpha = ImageChops.lighter(line, ImageChops.multiply(under, fade)).resize((w, h), Image.Resampling.LANCZOS)
    out = Image.new("RGBA", (w, h), colour + (0,))
    out.putalpha(alpha)
    return out


def trend_colour(good: bool | None) -> tuple[int, int, int]:
    return style.ACCENT if good is None else style.GREEN if good else style.RED
