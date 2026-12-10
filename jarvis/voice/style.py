"""
The one place Jarvis's on-screen colours live ("Amber hand" design, 2026-12-10).

The rule behind every colour here:
- YOUR voice is drawn neutral white (YOU).
- Everything JARVIS does (speaks, points, marks, guides) is AMBER.
- Every surface is filled with INK; RED is for errors only; GREY for stopped/off.

Why one module: the HUD (indicator.py), the pointer (pointer.py) and the
screen marks (marks.py) used to each define their own cyan, and a test had
to check they still matched. Importing from here makes drifting apart
impossible instead of merely detected.

The settings window (settings/window.html) is HTML, so it cannot import
this; its CSS variables repeat these values and say so in a comment.
"""

from PIL import Image, ImageDraw

# (red, green, blue). Add a 4th number for opacity where a drawing call needs it.
INK = (15, 17, 21)          # #0F1115: every Jarvis surface
INK_2 = (26, 30, 37)        # #1A1E25: a control sitting on ink (stop button, mic button)
RIM = (43, 48, 56)          # #2B3038: 1 px edge so ink still reads on a dark desktop
TEXT = (236, 238, 241)      # #ECEEF1
MUTED = (154, 161, 172)     # #9AA1AC: secondary text (timer, "Thinking")
YOU = (232, 234, 237)       # #E8EAED: your voice
AMBER = (255, 176, 32)      # #FFB020: Jarvis
AMBER_DIM = (138, 100, 24)  # #8A6418: amber at rest (typed box rim)
RED = (255, 90, 78)         # #FF5A4E: errors only
GREY = (95, 102, 114)       # #5F6672: stopped / off

CHIP_BAR = 3  # px (at 100% scale): the amber stripe down a label chip's left edge


def chip(draw: ImageDraw.ImageDraw, box: tuple[float, float, float, float], radius: float,
         bar: float, ink_alpha: int = 240) -> None:
    """
    Draw a label chip: an ink rounded rectangle with an amber stripe down its
    left edge (the same chip on the pointer, marks and guide steps).

    How the stripe is made: paint the whole chip amber, then paint ink over
    it shifted right by `bar` pixels. Only a sliver of amber is left showing
    on the left, and it follows the rounded corners for free.
    `box`, `radius` and `bar` are in the drawing's own pixels (already scaled).
    """
    left, top, right, bottom = box
    draw.rounded_rectangle(box, radius=radius, fill=AMBER + (255,))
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


def mark(size: int, colour: tuple[int, int, int] = AMBER, *, core: bool = True) -> Image.Image:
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
