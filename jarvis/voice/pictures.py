"""
pictures.py: the small drawings on an answer card (hud.py): the weather, and
the line that shows a trend.

Drawn here from circles and lines instead of using an icon font, because
Windows' own icon font has no weather, and emoji look like stickers.
Each picture is drawn four times too large and shrunk, which smooths its edges,
and kept: the same card is shown for many frames.
"""

import functools
import math

from PIL import Image, ImageDraw

from jarvis.voice import style

# Each thing is lit from above: (its colour at the top, at the bottom).
_SUN, _MOON = ((255, 222, 120), (255, 176, 46)), ((255, 246, 214), (222, 206, 160))
_CLOUD, _CLOUD_DARK = ((255, 255, 255), (190, 204, 230)), ((196, 204, 220), (126, 136, 160))
_RAIN, _SNOW = ((150, 204, 255), (74, 140, 255)), ((255, 255, 255), (190, 218, 255))
_LARGER = 4


@functools.lru_cache(maxsize=32)
def weather(name: str, size: int) -> Image.Image:
    """One of "sun", "moon", "cloud", "fog", "rain", "storm", "snow" as a size x size see-through picture."""
    n = size * _LARGER
    img = Image.new("RGBA", (n, n), (0, 0, 0, 0))

    # Everything is first drawn as a white shape; paint() then lays it on the
    # picture in its two colours, one running into the other from top to bottom.
    shape = Image.new("L", (n, n), 0)
    d = ImageDraw.Draw(shape)

    def paint(colours, top: float, bottom: float) -> None:
        nonlocal img, shape, d
        band = Image.linear_gradient("L").resize((n, max(1, round((bottom - top) * n))))
        ramp = Image.new("L", (n, n), 255)
        ramp.paste(0, (0, 0, n, round(top * n)))
        ramp.paste(band, (0, round(top * n)))
        layer = Image.composite(Image.new("RGB", (n, n), colours[1]), Image.new("RGB", (n, n), colours[0]), ramp)
        layer.putalpha(shape)
        img = Image.alpha_composite(img, layer)
        shape = Image.new("L", (n, n), 0)
        d = ImageDraw.Draw(shape)

    def disc(x: float, y: float, r: float, ink: int = 255) -> None:  # positions and sizes are fractions of the picture
        d.ellipse(((x - r) * n, (y - r) * n, (x + r) * n, (y + r) * n), fill=ink)

    def stroke(x0: float, y0: float, x1: float, y1: float, wide: float) -> None:
        d.line((x0 * n, y0 * n, x1 * n, y1 * n), fill=255, width=round(wide * n))
        disc(x0, y0, wide / 2)  # PIL's lines end square; a disc rounds them off
        disc(x1, y1, wide / 2)

    def cloud(y: float, colours) -> None:
        disc(0.29, y + 0.09, 0.17)
        disc(0.50, y - 0.03, 0.24)
        disc(0.73, y + 0.07, 0.19)
        d.rounded_rectangle((0.12 * n, (y + 0.03) * n, 0.92 * n, (y + 0.26) * n), radius=0.115 * n, fill=255)
        paint(colours, y - 0.24, y + 0.26)

    if name == "sun":
        disc(0.5, 0.5, 0.22)
        for i in range(8):
            c, s = math.cos(i * math.pi / 4), math.sin(i * math.pi / 4)
            stroke(0.5 + c * 0.34, 0.5 + s * 0.34, 0.5 + c * 0.42, 0.5 + s * 0.42, 0.06)
        paint(_SUN, 0.08, 0.92)
    elif name == "moon":
        disc(0.48, 0.52, 0.36)
        disc(0.64, 0.38, 0.30, 0)  # bite a piece out
        paint(_MOON, 0.16, 0.88)
    elif name == "cloud":
        cloud(0.49, _CLOUD)
    elif name == "fog":
        cloud(0.33, _CLOUD)
        stroke(0.20, 0.74, 0.80, 0.74, 0.055)
        stroke(0.31, 0.88, 0.69, 0.88, 0.055)
        paint(_CLOUD_DARK, 0.4, 0.95)
    elif name in ("rain", "storm", "snow"):
        cloud(0.33, _CLOUD if name != "storm" else _CLOUD_DARK)
        if name == "rain":
            for x in (0.33, 0.54, 0.75):
                stroke(x, 0.72, x - 0.065, 0.89, 0.058)
            paint(_RAIN, 0.68, 0.93)
        elif name == "snow":
            for x, y in ((0.30, 0.74), (0.52, 0.74), (0.74, 0.74), (0.41, 0.89), (0.63, 0.89)):
                disc(x, y, 0.045)
            paint(_SNOW, 0.68, 0.94)
        else:
            bolt = ((0.56, 0.50), (0.38, 0.77), (0.50, 0.77), (0.44, 0.97), (0.67, 0.68), (0.54, 0.68))
            d.polygon([(x * n, y * n) for x, y in bolt], fill=255)
            paint(_SUN, 0.50, 0.97)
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
    points = _rounded(points)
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


def _rounded(points: list[tuple[float, float]], between: int = 8) -> list[tuple[float, float]]:
    """
    The same points joined by a curve instead of straight pieces. It never
    goes above or below the two values it joins ("monotone"), so the line shows
    no peak that wasn't there.
    """
    slopes = [(b[1] - a[1]) / (b[0] - a[0]) for a, b in zip(points, points[1:])]
    lean = [slopes[0], *((0.0 if a * b <= 0 else 2 * a * b / (a + b)) for a, b in zip(slopes, slopes[1:])), slopes[-1]]
    out = [points[0]]
    for (x0, y0), (x1, y1), m0, m1 in zip(points, points[1:], lean, lean[1:]):
        wide = x1 - x0
        for i in range(1, between + 1):
            t = i / between
            out.append((x0 + wide * t, (2 * t**3 - 3 * t**2 + 1) * y0 + (t**3 - 2 * t**2 + t) * wide * m0
                        + (3 * t**2 - 2 * t**3) * y1 + (t**3 - t**2) * wide * m1))
    return out


def trend_colour(good: bool | None) -> tuple[int, int, int]:
    return style.ACCENT if good is None else style.GREEN if good else style.RED
