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

from PIL import ImageDraw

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


def to_hex(rgb: tuple[int, int, int]) -> str:
    """(15, 17, 21) -> "#0f1115": tkinter wants colours as text."""
    return "#{:02x}{:02x}{:02x}".format(*rgb)
