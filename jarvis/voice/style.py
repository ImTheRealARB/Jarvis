"""
The one place Jarvis's on-screen look lives: colours, lettering, the label
chip and the app mark ("one quiet object" design, 2026-12-30; it replaced the
cyan "Reactor" instrument look).

The rules behind every colour here:
- The overlay is a notch: plain black, as if it were part of the screen's
  edge. Other surfaces are a near-black with NO tint (INK). On top, only white
  at different strengths.
- ONE accent (ACCENT), and only for state that matters: something is ready to
  send, selected, pointed at, or the safe next step. Never decoration.
- The colour lives in the orb (the ORB rows: its core, its ring, its spark),
  and it means something: your voice is cyan, work has a gold spark, Jarvis's own
  voice and a still orb are the accent.
- RED is for errors (and falling prices). GREY for stopped or off.
- Your voice is soft white (YOU); Jarvis's own voice is the accent.

Why the colours are named by role (ACCENT) and not by hue: the next restyle
changes the values here and nothing else has to be renamed.

Why one module: the overlay (hud.py), the pointer (pointer.py), the screen
marks (marks.py) and the tray (tray.py) all draw from here, so they cannot
drift apart.

The settings window (settings/window.html) is HTML, so it cannot import
this; its CSS repeats these values and the mark, and says so in a comment.
"""

import functools
import math
import os

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

# (red, green, blue). Add a 4th number for opacity where a drawing call needs it.
INK = (18, 18, 19)          # #121213: every Jarvis surface
TEXT = (245, 245, 247)      # #F5F5F7: titles and anything you read
MUTED = (152, 152, 158)     # #98989E: secondary text (timer, finished steps, your question)
YOU = (235, 235, 240)       # #EBEBF0: your voice and what you type
ACCENT = (112, 160, 255)    # #70A0FF: the one accent, a soft periwinkle blue
ACCENT_DIM = (62, 82, 136)  # #3E5288: the accent behind selected text
RED = (255, 105, 97)        # #FF6961: errors, and a price that fell
GREEN = (88, 214, 141)      # #58D68D: a price that rose
GREY = (118, 118, 126)      # #76767E: stopped / off
# The pointing cursor (cursor_art.py): deep at the tail, light at the tip.
ORB = ((40, 112, 255), (172, 214, 255), (236, 246, 255))
# The orb (orb.py): the body of the ball, its veins, their brightest part, the ring and sparks.
REACTOR = ((28, 58, 235), (84, 158, 255), (232, 243, 255), (255, 160, 52))
REACTOR_VOICE = ((0, 84, 240), (36, 192, 255), (226, 251, 255), (255, 160, 52))
REACTOR_WORK = ((40, 52, 220), (84, 146, 255), (236, 242, 255), (255, 150, 40))
REACTOR_LOW = ((92, 30, 240), (138, 96, 255), (240, 226, 255), (255, 160, 52))    # a low voice pulls it to violet...
REACTOR_HIGH = ((0, 130, 190), (70, 255, 214), (232, 255, 248), (255, 160, 52))   # ...and a high one to mint
REACTOR_WRONG = ((186, 0, 24), (255, 62, 58), (255, 214, 206), (255, 120, 60))
REACTOR_OFF = ((52, 52, 60), (124, 124, 134), (186, 186, 194), (140, 140, 150))
REACTOR_ARMOUR = ((190, 6, 14), (255, 138, 34), (255, 236, 180), (255, 196, 60))   # the "I am Iron Man" trick
# The colours round the ring of the app mark: the accent and its neighbours.
RIM_LIGHT = ((112, 160, 255), (140, 220, 255), (112, 160, 255), (164, 140, 255), (255, 158, 196), (164, 140, 255))


# --- lettering -------------------------------------------------------------
_FONTS = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")


@functools.lru_cache(maxsize=64)
def font(size: float, weight: int = 400, optical: float | None = None) -> ImageFont.FreeTypeFont:
    """
    Segoe UI Variable, the Windows 11 text face, at `size` pixels. optical: the
    size it will be READ at, when it is drawn larger first (hud.py does that).

    It is a "variable font": one file holds every weight AND an "optical
    size" axis, which changes the letter shapes to suit the size they are
    read at (small text gets wider and sturdier, large text finer). We dial
    both in. The optical size is counted in points (0.75 of a pixel).

    Windows 10 has no Segoe UI Variable, so it gets ordinary Segoe UI in the
    nearest weight it ships.
    """
    variable = os.path.join(_FONTS, "SegUIVar.ttf")
    if os.path.exists(variable):
        face = ImageFont.truetype(variable, size)
        face.set_variation_by_axes([weight, min(36.0, max(5.0, (optical or size) * 0.75))])
        return face
    return ImageFont.truetype(os.path.join(_FONTS, "seguisb.ttf" if weight >= 600 else "segoeui.ttf"), size)


# --- the label chip ----------------------------------------------------------
CHIP = (0, 0, 0)         # black like the notch, which it is a small piece of
CHIP_EDGE = (52, 52, 56)  # the hairline that keeps it visible on a black page


def chip(draw: ImageDraw.ImageDraw, box: tuple[float, float, float, float], k: float,
         corners: tuple[bool, bool, bool, bool] = (True, True, True, True)) -> None:
    """
    A label: a small black tag with a faint edge. The pointer, the marks and the
    guide steps all use it, so their labels match the overlay. `box` is in the
    drawing's own pixels; `k` is how many of those make one pixel at 100% scale.
    corners: which are round (top left, top right, bottom right, bottom left);
    the pointer's tag is square where it hangs on the arrow.

    The edge is a solid grey, not see-through white: PIL's drawing REPLACES
    pixels, so see-through white let the page shine through, and on a white page
    that made the bright outline that looked like a text box (until 2027-01-01).
    """
    draw.rounded_rectangle(box, radius=7 * k, fill=CHIP + (255,), outline=CHIP_EDGE + (255,), width=max(1, round(0.8 * k)),
                           corners=corners)


# --- the Jarvis mark (the app icon) ----------------------------------------
# A ring of light: a fine tail that swells into a round head as it runs
# clockwise: a light going round, caught for a moment. One shape with no
# letters or inner detail, so it still reads at 16 px.
#
# Everything is a fraction of the icon's width. The outer edge is a true circle
# and all the swelling goes inwards, which keeps it calm. The settings page
# draws the same shape as SVG (mark_path() below makes it).
MARK_R = 0.355                    # the outer edge's radius
MARK_START, MARK_SPAN = 0.115, 0.855  # where the tail begins and how far it runs, in turns (0 = 12 o'clock)
MARK_THIN, MARK_THICK = 0.022, 0.150  # the stroke at the tail and at the head


def mark_stroke(t: float, size: float = 64) -> float:
    """The stroke's width at t (0 = tail, 1 = head), as a fraction. Below 40 px the tail is thicker, or it vanishes."""
    thin = MARK_THIN + max(0.0, 40 - size) / 40 * 0.05
    return thin + (MARK_THICK - thin) * t ** 1.25


def _mark_edges(size: float, turn: float = 0.0, points: int = 96) -> list[tuple[tuple[float, float], tuple[float, float], float]]:
    """The ring as (outer point, inner point, t) pairs along it, in fractions of the icon."""
    out = []
    for i in range(points + 1):
        t = i / points
        angle = (MARK_START + turn + MARK_SPAN * t) * 2 * math.pi
        x, y, inner = math.sin(angle), -math.cos(angle), MARK_R - mark_stroke(t, size)
        out.append(((0.5 + x * MARK_R, 0.5 + y * MARK_R), (0.5 + x * inner, 0.5 + y * inner), t))
    return out


def rim_colour(t: float) -> tuple[int, int, int]:
    """The rim light's colour at t (0..1 along RIM_LIGHT)."""
    at = min(max(t, 0.0), 1.0) * (len(RIM_LIGHT) - 1)
    i = min(int(at), len(RIM_LIGHT) - 2)
    return tuple(round(a + (b - a) * (at - i)) for a, b in zip(RIM_LIGHT[i], RIM_LIGHT[i + 1]))


def _mark_colour(t: float) -> tuple[int, int, int]:
    """The app icon's ring: blue at the tail, through violet, to a head that is almost white with light."""
    lit = max(0.0, t - 0.35) / 0.65 * 0.62
    return tuple(round(c + (255 - c) * lit) for c in rim_colour(0.12 + t * 0.70))


def _draw_ring(size: int, real: float, turn: float = 0.0, colour=None) -> Image.Image:
    """The ring at size x size pixels. real: the size it will be seen at. colour: fn(t), or None for a coverage picture."""
    img = Image.new("RGBA" if colour else "L", (size, size), 0 if colour is None else (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    edges = _mark_edges(real, turn)

    def at(point):
        return point[0] * size, point[1] * size

    def ink(t: float):
        return 255 if colour is None else colour(t) + (255,)

    for outer, inner, t in (edges[0], edges[-1]):  # round ends, drawn first so the ring lies over their inner half
        x, y, r = (outer[0] + inner[0]) / 2 * size, (outer[1] + inner[1]) / 2 * size, mark_stroke(t, real) / 2 * size
        draw.ellipse((x - r, y - r, x + r, y + r), fill=ink(t))
    for (o0, i0, t0), (o1, i1, _) in zip(edges, edges[1:]):
        draw.polygon((at(o0), at(o1), at(i1), at(i0)), fill=ink(t0))
    return img


def mark_path(size: float = 100) -> str:
    """The mark as an SVG path (settings/window.html holds a copy; tests/test_style.py compares them)."""
    edges = _mark_edges(64, points=24)
    r0, r1 = mark_stroke(0) / 2 * size, mark_stroke(1) / 2 * size
    outer = " ".join(f"L{o[0] * size:.1f} {o[1] * size:.1f}" for o, _, _ in edges[1:])
    inner = " ".join(f"L{i[0] * size:.1f} {i[1] * size:.1f}" for _, i, _ in reversed(edges[:-1]))
    (sx, sy), (ex, ey), (tx, ty) = edges[0][0], edges[-1][1], edges[0][0]
    return (f"M{sx * size:.1f} {sy * size:.1f} {outer} A{r1:.1f} {r1:.1f} 0 0 1 {ex * size:.1f} {ey * size:.1f} "
            f"{inner} A{r0:.1f} {r0:.1f} 0 0 1 {tx * size:.1f} {ty * size:.1f}Z")


@functools.lru_cache(maxsize=32)
def _tile(size: int) -> Image.Image:
    """The dark squircle behind the ring, with a light edge along its top, at `size` pixels."""
    # A "superellipse" |x|^5 + |y|^5 <= 1 has corners that bend in gradually,
    # unlike a rounded rectangle, where the curve starts abruptly.
    points = []
    half = size / 2
    for i in range(200):
        angle = i / 200 * 2 * math.pi
        c, s = math.cos(angle), math.sin(angle)
        points.append((half + (half - 1) * math.copysign(abs(c) ** 0.4, c),
                       half + (half - 1) * math.copysign(abs(s) ** 0.4, s)))
    shape = Image.new("L", (size, size), 0)
    ImageDraw.Draw(shape).polygon(points, fill=255)
    # The body is a touch lighter at the top, as if lit from there.
    shade = Image.linear_gradient("L").resize((size, size))
    tile = Image.composite(Image.new("RGB", (size, size), INK), Image.new("RGB", (size, size), (44, 45, 52)), shade).convert("RGBA")
    tile.putalpha(shape)
    # The edge: white, strong at the top and fading out downwards.
    edge = Image.new("L", (size, size), 0)
    ImageDraw.Draw(edge).line(points + points[:1], fill=255, width=max(2, size // 48), joint="curve")
    fade = shade.point(lambda v: max(16, 80 - v // 2))
    light = Image.new("RGBA", (size, size), (255, 255, 255, 0))
    light.putalpha(ImageChops.multiply(edge, fade))
    # "atop": the light only shows where the tile is, so the outline stays crisp.
    return Image.alpha_composite(tile, Image.composite(light, Image.new("RGBA", tile.size), tile.getchannel("A")))


def glyph(size: int, *, turn: float = 0.0) -> Image.Image:
    """
    Just the ring, without its tile, as a size x size coverage picture (mode
    "L": 255 = ink). Drawn several times larger and shrunk (supersampling) for
    smooth edges. turn: how far it has gone round (1 = once).
    """
    ss = 8 if size < 48 else 4
    return _draw_ring(size * ss, size, turn).resize((size, size), Image.Resampling.LANCZOS)


def mark(size: int, colour: tuple[int, int, int] | None = None, *, dim: bool = False) -> Image.Image:
    """
    The Jarvis mark on its tile, as a size x size RGBA image, so it reads on
    light and dark taskbars alike.

    colour: one colour for the whole ring (the tray passes the state's
            colour); None = the ring in its own light, for the app icon.
    dim:    the ring at half strength (the tray's "paused" icon).
    """
    ss = 8 if size < 48 else 4
    big = _tile(size * ss).copy()
    ring = _draw_ring(size * ss, size, colour=_mark_colour if colour is None else lambda t: colour)
    if colour is None:  # the light it gives off, softly, on the tile around it
        glow = ring.resize((max(16, size), max(16, size)), Image.Resampling.BOX)
        glow = glow.filter(ImageFilter.GaussianBlur(glow.width * 0.055)).resize(big.size, Image.Resampling.BICUBIC)
        glow.putalpha(ImageChops.multiply(glow.getchannel("A").point(lambda v: v // 2), big.getchannel("A")))
        big = Image.alpha_composite(big, glow)
    if dim:
        ring.putalpha(ring.getchannel("A").point(lambda v: v // 2))
    return Image.alpha_composite(big, ring).resize((size, size), Image.Resampling.LANCZOS)


def to_hex(rgb: tuple[int, int, int]) -> str:
    """(15, 17, 21) -> "#0f1115": tkinter wants colours as text."""
    return "#{:02x}{:02x}{:02x}".format(*rgb)
