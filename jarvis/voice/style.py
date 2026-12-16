"""
The one place Jarvis's on-screen colours live ("Reactor" design, 2026-12-16;
it replaced the amber "Amber hand" design of 2026-12-10).

The rule behind every colour here:
- YOUR voice is drawn neutral white (YOU).
- Everything JARVIS does (speaks, points, marks, guides) is ACCENT: a
  holographic cyan, in the spirit of a film-style AI heads-up display.
- Every surface is filled with INK (a blue-black); RED is for errors only;
  GREY for stopped/off.

Why the colours are named by role (ACCENT) and not by hue (the old AMBER):
the next restyle changes the values here and nothing else has to be renamed.

Why one module: the HUD (indicator.py), the pointer (pointer.py) and the
screen marks (marks.py) used to each define their own cyan, and a test had
to check they still matched. Importing from here makes drifting apart
impossible instead of merely detected.

The settings window (settings/window.html) is HTML, so it cannot import
this; its CSS variables repeat these values and say so in a comment.
"""

from PIL import Image, ImageDraw

# (red, green, blue). Add a 4th number for opacity where a drawing call needs it.
INK = (7, 14, 20)           # #070E14: every Jarvis surface
INK_2 = (14, 29, 38)        # #0E1D26: a control sitting on ink (stop button, mic button)
INK_HOVER = (20, 46, 60)    # #142E3C: that control under the mouse
RIM = (31, 84, 100)         # #1F5464: 1 px cyan-tinted edge, so ink still reads on a dark desktop
TEXT = (226, 246, 252)      # #E2F6FC: a faintly cyan white
MUTED = (122, 160, 174)     # #7AA0AE: secondary text (timer, "You: ...")
YOU = (232, 234, 237)       # #E8EAED: your voice
ACCENT = (63, 215, 255)     # #3FD7FF: Jarvis
ACCENT_DIM = (24, 98, 120)  # #186278: the accent at rest (thinking rings, typed box selection)
ACCENT_HOT = (196, 244, 255)  # #C4F4FF: the accent at full power (the reactor's core while speaking)
RED = (255, 90, 78)         # #FF5A4E: errors only
GREY = (84, 102, 112)       # #546670: stopped / off

CHIP_BAR = 3  # px (at 100% scale): the accent stripe down a label chip's left edge
CUT = 12      # px (at 100% scale): how much a Jarvis plate's corners are cut off (the HUD look)


def plate(draw: ImageDraw.ImageDraw, box: tuple[float, float, float, float], cut: float,
          fill: tuple, outline: tuple | None = None, width: int = 1) -> None:
    """
    Draw a Jarvis plate: a rectangle with its four corners cut off at 45
    degrees (an octagon). Every Reactor surface (HUD, pill, typed box) uses
    it instead of the old rounded capsule; the cut corners are what make it
    read as a heads-up display rather than a Windows control.
    `box` and `cut` are in the drawing's own pixels (already scaled).
    """
    left, top, right, bottom = box
    c = min(cut, (right - left) / 2, (bottom - top) / 2)
    points = [(left + c, top), (right - c, top), (right, top + c), (right, bottom - c),
              (right - c, bottom), (left + c, bottom), (left, bottom - c), (left, top + c)]
    draw.polygon(points, fill=fill, outline=outline, width=width)


def chip(draw: ImageDraw.ImageDraw, box: tuple[float, float, float, float], radius: float,
         bar: float, ink_alpha: int = 240) -> None:
    """
    Draw a label chip: an ink rectangle with an accent stripe down its left
    edge (the same chip on the pointer, marks and guide steps).

    How the stripe is made: paint the whole chip in the accent, then paint
    ink over it shifted right by `bar` pixels. Only a sliver of accent is
    left showing on the left, and it follows the corners for free.
    `box`, `radius` and `bar` are in the drawing's own pixels (already scaled).
    """
    left, top, right, bottom = box
    draw.rounded_rectangle(box, radius=radius, fill=ACCENT + (255,))
    draw.rounded_rectangle((left + bar, top, right, bottom), radius=radius, fill=INK + (ink_alpha,))


# --- the Jarvis mark (the app icon) ----------------------------------------
# An original glyph in the spirit of a film-style AI HUD: a dial of six arcs
# (a gap at 12 o'clock), a thin ring inside and outside it, and a lit core.
# Sizes are fractions of the icon's width, so every size draws the same shape.
# The settings page repeats it as SVG (window.html, the .brand svg): change
# one, change the other.
MARK_ARCS, MARK_ARC_SPAN = 6, 46        # six arcs of 46 degrees (gaps of 14)
MARK_ARC_R, MARK_ARC_W = 0.33, 0.07     # the arcs' centre radius and stroke width
MARK_INNER_R, MARK_OUTER_R, MARK_RING_W = 0.205, 0.43, 0.024  # the two thin rings
MARK_CORE_R = 0.11


def _mix(a: tuple[int, int, int], b: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    """The colour t of the way from a to b (t=0 is a, t=1 is b)."""
    return tuple(round(x + (y - x) * t) for x, y in zip(a, b))


def mark(size: int, colour: tuple[int, int, int] = ACCENT, *, core: bool = True) -> Image.Image:
    """
    The Jarvis mark as a size x size RGBA image: the glyph on an ink disc,
    so it reads on light and dark taskbars alike.

    colour: the glyph's colour (the tray passes the state's colour).
    core:   draw the lit centre (the tray's "paused" icon leaves it hollow).

    Drawn 4x larger and shrunk (supersampling) for smooth edges. Below 32 px
    the thin rings would be under one pixel and turn to mush, so small sizes
    leave them out; the arcs never go thinner than about 1.4 px.
    """
    k = 4
    s = size * k
    c = s / 2
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.ellipse((0, 0, s - 1, s - 1), fill=INK + (255,))
    ink = colour + (255,)
    # The thin rings are the colour mixed halfway into ink. (Drawing them with
    # transparency instead would punch a see-through ring in the disc: PIL
    # replaces pixels, it doesn't blend them.)
    dim = _mix(colour, INK, 0.55) + (255,)

    def ring(radius: float, width: float, **paint) -> None:
        r = radius * s + width / 2  # PIL draws the stroke inward from the box edge
        d.ellipse((c - r, c - r, c + r, c + r), width=round(width), **paint)

    if size >= 32:
        ring(MARK_OUTER_R, max(MARK_RING_W * s, k), outline=dim)
        ring(MARK_INNER_R, MARK_RING_W * s, outline=dim)
    # The dial. PIL measures angles clockwise from 3 o'clock, so starting the
    # first arc at -90 + half a gap centres a gap at 12 o'clock.
    step = 360 / MARK_ARCS
    gap = step - MARK_ARC_SPAN
    w = max(MARK_ARC_W * s, 1.4 * k)
    r = MARK_ARC_R * s + w / 2
    for i in range(MARK_ARCS):
        start = -90 + gap / 2 + i * step
        d.arc((c - r, c - r, c + r, c + r), start, start + MARK_ARC_SPAN, fill=ink, width=round(w))
    if core:
        rc = MARK_CORE_R * s
        d.ellipse((c - rc, c - rc, c + rc, c + rc), fill=ink)
    return img.resize((size, size), Image.Resampling.LANCZOS)


def to_hex(rgb: tuple[int, int, int]) -> str:
    """(15, 17, 21) -> "#0f1115": tkinter wants colours as text."""
    return "#{:02x}{:02x}{:02x}".format(*rgb)
