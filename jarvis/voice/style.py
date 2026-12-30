"""
The one place Jarvis's on-screen look lives: colours, lettering, the label
chip and the app mark ("one quiet object" design, 2026-12-30; it replaced the
cyan "Reactor" instrument look).

The rules behind every colour here:
- Surfaces are a near-black with NO tint (INK). On top of it, only white at
  different strengths.
- ONE accent (ACCENT), and only for state that matters: something is ready to
  send, selected, pointed at, or the safe next step. Never decoration.
- RED is for errors only. GREY for stopped or off.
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

from PIL import Image, ImageChops, ImageDraw, ImageFont

# (red, green, blue). Add a 4th number for opacity where a drawing call needs it.
INK = (18, 18, 19)          # #121213: every Jarvis surface
INK_2 = (44, 44, 46)        # #2C2C2E: a control sitting on ink (a button, a key cap)
INK_HOVER = (62, 62, 65)    # #3E3E41: that control under the mouse
TEXT = (245, 245, 247)      # #F5F5F7: titles and anything you read
MUTED = (152, 152, 158)     # #98989E: secondary text (timer, finished steps, your question)
YOU = (235, 235, 240)       # #EBEBF0: your voice and what you type
ACCENT = (112, 160, 255)    # #70A0FF: the one accent, a soft periwinkle blue
ACCENT_DIM = (62, 82, 136)  # #3E5288: the accent behind selected text
RED = (255, 105, 97)        # #FF6961: errors only
GREY = (118, 118, 126)      # #76767E: stopped / off


# --- lettering -------------------------------------------------------------
_FONTS = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")


@functools.lru_cache(maxsize=64)
def font(size: float, weight: int = 400) -> ImageFont.FreeTypeFont:
    """
    Segoe UI Variable, the Windows 11 text face, at `size` pixels.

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
        face.set_variation_by_axes([weight, min(36.0, max(5.0, size * 0.75))])
        return face
    return ImageFont.truetype(os.path.join(_FONTS, "seguisb.ttf" if weight >= 600 else "segoeui.ttf"), size)


# --- the label chip ----------------------------------------------------------
def chip(draw: ImageDraw.ImageDraw, box: tuple[float, float, float, float], k: float) -> None:
    """
    A label chip: a small ink capsule with a faint light edge. The pointer,
    the marks and the guide steps all use it, so their labels match the
    overlay. `box` is in the drawing's own pixels; `k` is how many of those
    make one pixel at 100% scale (it sets the edge's thickness).
    """
    left, top, right, bottom = box
    radius = (bottom - top) / 2  # a full capsule
    draw.rounded_rectangle(box, radius=radius, fill=INK + (245,))
    # The hairline: it keeps the chip visible on a black page.
    draw.rounded_rectangle(box, radius=radius, outline=(255, 255, 255, 46), width=max(1, round(k)))


# --- the Jarvis mark (the app icon) ----------------------------------------
# An original glyph: a lower-case "j" made of two shapes, a dot and a hook,
# on a near-black tile with continuous (squircle) corners. Two thick shapes is
# all that survives at 16 px. Positions are fractions of the icon's width, so
# every size draws the same thing. The settings page repeats it as SVG
# (window.html, the .mark svg): change one, change the other.
MARK_STROKE = 0.13                       # the hook's thickness
MARK_STEM_X, MARK_STEM_TOP = 0.62, 0.425  # where the upright starts
MARK_HOOK_CX, MARK_HOOK_CY, MARK_HOOK_R = 0.495, 0.625, 0.125  # the half circle under it
MARK_DOT_Y, MARK_DOT_R = 0.245, 0.078     # the dot, above the upright


@functools.lru_cache(maxsize=32)
def _tile(size: int) -> Image.Image:
    """The dark squircle behind the glyph, with a light edge along its top, at `size` pixels."""
    # A "superellipse" |x|^5 + |y|^5 <= 1 has corners that bend in gradually,
    # unlike a rounded rectangle, where the curve starts abruptly.
    points = []
    half = size / 2
    for i in range(200):
        angle = i / 200 * 2 * math.pi
        c, s = math.cos(angle), math.sin(angle)
        points.append((half + (half - 1) * math.copysign(abs(c) ** 0.4, c),
                       half + (half - 1) * math.copysign(abs(s) ** 0.4, s)))
    tile = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    ImageDraw.Draw(tile).polygon(points, fill=INK + (255,))
    # The edge: white, strong at the top and fading out downwards.
    edge = Image.new("L", (size, size), 0)
    ImageDraw.Draw(edge).line(points + points[:1], fill=255, width=max(2, size // 48), joint="curve")
    fade = Image.linear_gradient("L").resize((size, size)).point(lambda v: max(16, 80 - v // 2))
    light = Image.new("RGBA", (size, size), (255, 255, 255, 0))
    light.putalpha(ImageChops.multiply(edge, fade))
    # "atop": the light only shows where the tile is, so the outline stays crisp.
    return Image.alpha_composite(tile, Image.composite(light, Image.new("RGBA", tile.size), tile.getchannel("A")))


def glyph(size: int, *, core: bool = True) -> Image.Image:
    """
    Just the "j", without its tile, as a size x size coverage picture
    (mode "L": 255 = ink). The overlay uses it on its own; mark() puts it on
    the tile. Drawn several times larger and shrunk (supersampling) for
    smooth edges; small sizes need the most, so they get 8x.
    """
    s = size * (8 if size < 48 else 4)
    img = Image.new("L", (s, s), 0)
    d = ImageDraw.Draw(img)
    w = MARK_STROKE * s
    cx, cy, r = MARK_HOOK_CX * s, MARK_HOOK_CY * s, MARK_HOOK_R * s
    stem_x, top = MARK_STEM_X * s, MARK_STEM_TOP * s

    def round_end(x: float, y: float) -> None:  # PIL's lines end square; a disc rounds them off
        d.ellipse((x - w / 2, y - w / 2, x + w / 2, y + w / 2), fill=255)

    d.rectangle((stem_x - w / 2, top, stem_x + w / 2, cy), fill=255)  # the upright
    # The hook: the lower half of a circle. PIL draws an arc's thickness inwards
    # from the box, hence the box is half a stroke bigger than the radius.
    d.arc((cx - r - w / 2, cy - r - w / 2, cx + r + w / 2, cy + r + w / 2), 0, 180, fill=255, width=round(w))
    round_end(stem_x, top)
    round_end(cx - r, cy)
    if core:
        dot, y = MARK_DOT_R * s, MARK_DOT_Y * s
        d.ellipse((stem_x - dot, y - dot, stem_x + dot, y + dot), fill=255)
    return img.resize((size, size), Image.Resampling.LANCZOS)


def mark(size: int, colour: tuple[int, int, int] = TEXT, *, core: bool = True) -> Image.Image:
    """
    The Jarvis mark as a size x size RGBA image, so it reads on light and
    dark taskbars alike.

    colour: the glyph's colour (the tray passes the state's colour).
    core:   draw the dot (the tray's "paused" icon leaves it off).
    """
    ss = 4
    tile = _tile(size * ss).resize((size, size), Image.Resampling.LANCZOS)
    ink = Image.new("RGBA", (size, size), colour + (255,))
    ink.putalpha(glyph(size, core=core))
    return Image.alpha_composite(tile, ink)


def to_hex(rgb: tuple[int, int, int]) -> str:
    """(15, 17, 21) -> "#0f1115": tkinter wants colours as text."""
    return "#{:02x}{:02x}{:02x}".format(*rgb)
