"""
marks.py: the pictures for on-screen marks ("circle the Insert tab", "show
me the three buttons in order"). This file only draws; pointer.py puts the
picture in a see-through window, and tools/marking.py decides what to mark.

Three kinds of mark:
  - highlight: a cyan outline (no fill) around a control whose edges we know (from the
    control list), or a ring around a spot found by looking at a screenshot
    (only its centre is known, so a box would pretend to know its edges).
  - arrow: a thick arrow coming in from the side toward the screen's
    middle, its tip just outside the thing.
  - step: a thinner box or ring with a numbered badge on its top-left
    corner, for "first this, then this".
Any mark can carry a short label in an ink chip with a cyan stripe, the
same look as the pointing cursor's label (style.chip).

How the picture is made: each mark becomes its own small picture (a
"sprite") placed at its spot on screen, then all sprites are pasted onto
one see-through canvas just big enough to hold them. Each sprite is drawn
twice as big and shrunk (supersampling), so lines and circles get smooth
edges. Twice, not the cursor's four times, because a highlight box can be
as big as a whole window and 4x of that is slow to draw.

Pure (no Windows calls): tested in tests/test_marking.py.
"""

import math
from dataclasses import dataclass

from PIL import Image, ImageDraw, ImageFont

from jarvis.voice import style

# Jarvis's marks are the accent cyan (style.py: "everything Jarvis does is ACCENT").
# Known trade-off (Reactor design, 2026-12-16): the Amber hand design chose amber
# because Windows and most apps use blue for their OWN selection and focus rings,
# and a blue mark on a blue ribbon was hard to tell from the app's state. Cyan is
# lighter and greener than Windows blue, and the dark casing below every line
# keeps marks apart from the app's own highlights.
ACCENT = style.ACCENT
DARK = style.INK  # the casing under the cyan, so marks read on white pages and dark ones
CASING_ALPHA = 220  # how solid that casing is; high enough to separate cyan from blue or teal content
SS = 2  # supersampling factor (see above)
KINDS = ("highlight", "arrow", "step")


@dataclass(frozen=True)
class Mark:
    kind: str  # one of KINDS
    box: tuple[int, int, int, int]  # left, top, right, bottom in real screen pixels
    exact: bool  # True: box is the control's real edge; False: a guess around a spot found by sight
    label: str = ""
    number: int | None = None  # steps only: 1, 2, 3...

    @property
    def centre(self) -> tuple[int, int]:
        left, top, right, bottom = self.box
        return (left + right) // 2, (top + bottom) // 2


@dataclass
class _Sprite:
    image: Image.Image
    left: int  # where its top-left corner goes on screen
    top: int


def _font(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype("bahnschrift.ttf", size)  # Bahnschrift, the HUD's font, ships with Windows 10 and 11


class _Pen:
    """
    A blank sprite covering the screen area `bounds`. Draw on it in screen
    pixels: p() turns a screen point into the sprite's (doubled) pixels.
    """

    def __init__(self, bounds: tuple[float, float, float, float]) -> None:
        self.left, self.top = math.floor(bounds[0]), math.floor(bounds[1])
        width, height = math.ceil(bounds[2]) - self.left, math.ceil(bounds[3]) - self.top
        self.image = Image.new("RGBA", (max(1, width) * SS, max(1, height) * SS), (0, 0, 0, 0))
        self.draw = ImageDraw.Draw(self.image)

    def p(self, x: float, y: float) -> tuple[float, float]:
        return (x - self.left) * SS, (y - self.top) * SS

    def rect(self, left: float, top: float, right: float, bottom: float) -> tuple[float, float, float, float]:
        return (*self.p(left, top), *self.p(right, bottom))

    def done(self) -> _Sprite:
        width, height = self.image.size
        return _Sprite(self.image.resize((width // SS, height // SS), Image.Resampling.LANCZOS), self.left, self.top)


# --- geometry (pure maths, tested) -------------------------------------------------
def outline_shape(mark: Mark, scale: float) -> tuple[str, tuple[float, float, float, float]]:
    """
    ("box", rect) for a known box, or ("ring", rect of the circle) for a
    spot found by sight. Either sits a few pixels outside the thing, so the
    line never covers its text.
    """
    left, top, right, bottom = mark.box
    if mark.exact:
        gap = 4 * scale
        return "box", (left - gap, top - gap, right + gap, bottom + gap)
    cx, cy = mark.centre
    radius = max(right - left, bottom - top) / 2 + 4 * scale
    return "ring", (cx - radius, cy - radius, cx + radius, cy + radius)


def arrow_direction(target: tuple[int, int], monitor: tuple[int, int, int, int]) -> tuple[float, float]:
    """
    Unit vector from the target toward where the arrow's tail goes: always
    toward the middle of the monitor (diagonally), where there is room.
    """
    cx, cy = target
    mid_x, mid_y = (monitor[0] + monitor[2]) / 2, (monitor[1] + monitor[3]) / 2
    dx = 1.0 if cx <= mid_x else -1.0
    dy = 0.75 if cy <= mid_y else -0.75
    length = math.hypot(dx, dy)
    return dx / length, dy / length


def arrow_ends(mark: Mark, monitor: tuple[int, int, int, int], scale: float) -> tuple[tuple[float, float], tuple[float, float]]:
    """(tip, tail): the tip just outside the thing's box, the tail 80 px (at 100%) further out."""
    dx, dy = arrow_direction(mark.centre, monitor)
    left, top, right, bottom = mark.box
    half_w, half_h = (right - left) / 2, (bottom - top) / 2
    # How far along the direction the ray from the centre leaves the box.
    leave = min(half_w / abs(dx) if dx else math.inf, half_h / abs(dy) if dy else math.inf)
    cx, cy = mark.centre
    tip_distance = leave + 6 * scale
    tail_distance = tip_distance + 80 * scale
    return (cx + dx * tip_distance, cy + dy * tip_distance), (cx + dx * tail_distance, cy + dy * tail_distance)


def keep_on(left: float, top: float, width: float, height: float,
            monitor: tuple[int, int, int, int]) -> tuple[float, float]:
    """Shift a rectangle's top-left so the whole rectangle stays on the monitor."""
    left = min(max(left, monitor[0]), monitor[2] - width)
    top = min(max(top, monitor[1]), monitor[3] - height)
    return left, top


# --- the pieces ---------------------------------------------------------------------
def _bubble(label: str, scale: float) -> Image.Image:
    """A label chip: ink with a cyan stripe on the left (the pointing cursor's look)."""
    k = scale * SS
    font = _font(round(13 * k))
    ascent_top, text_bottom = font.getbbox("Ag")[1], font.getbbox("Ag")[3]
    pad_x, pad_y = 9 * k, 5 * k
    width = math.ceil(font.getbbox(label)[2] + 2 * pad_x)
    height = math.ceil(text_bottom - ascent_top + 2 * pad_y)
    width, height = width + (-width) % SS, height + (-height) % SS  # whole pixels after shrinking
    image = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    style.chip(draw, (0, 0, width - 1, height - 1), radius=3 * k, bar=style.CHIP_BAR * k)
    # getbbox's top is the gap above the tallest letter; subtract it so the text sits centred.
    draw.text((pad_x, pad_y - ascent_top), label, font=font, fill=(240, 248, 255, 255))
    return image.resize((width // SS, height // SS), Image.Resampling.LANCZOS)


def _outline(mark: Mark, scale: float, thick: bool) -> tuple[_Sprite, tuple[float, float, float, float]]:
    """The box or ring around the thing, and its rectangle (for placing labels and badges)."""
    shape, rect = outline_shape(mark, scale)
    line = (3 if thick else 2) * scale
    under = line + 2.5 * scale  # the dark line underneath is wider, so a dark rim shows on both sides
    pen = _Pen((rect[0] - under, rect[1] - under, rect[2] + under, rect[3] + under))
    outer = pen.rect(rect[0] - 1.25 * scale, rect[1] - 1.25 * scale, rect[2] + 1.25 * scale, rect[3] + 1.25 * scale)
    inner = pen.rect(*rect)
    # No fill inside, on purpose: the old faint wash tinted the very control we were
    # pointing at. The outline alone says "this one"; the inside stays the app's own pixels.
    if shape == "box":
        radius = 6 * scale * SS
        pen.draw.rounded_rectangle(outer, radius=radius + 1.25 * scale * SS, outline=DARK + (CASING_ALPHA,),
                                   width=round(under * SS))
        pen.draw.rounded_rectangle(inner, radius=radius, outline=ACCENT + (255,), width=round(line * SS))
    else:
        pen.draw.ellipse(outer, outline=DARK + (CASING_ALPHA,), width=round(under * SS))
        pen.draw.ellipse(inner, outline=ACCENT + (255,), width=round(line * SS))
    return pen.done(), rect


def _label_above(label: str, rect, monitor, scale: float, indent: float = 0.0) -> _Sprite:
    """The label's bubble just above the shape (below it if there's no room above), kept on screen."""
    bubble = _bubble(label, scale)
    width, height = bubble.size
    left, top = rect[0] + indent, rect[1] - height - 6 * scale
    if top < monitor[1]:
        top = rect[3] + 6 * scale
    left, top = keep_on(left, top, width, height, monitor)
    return _Sprite(bubble, round(left), round(top))


def _badge(number: int, centre: tuple[float, float], monitor, scale: float) -> _Sprite:
    """A cyan disc with the step number in ink, kept fully on screen."""
    radius = 13 * scale
    left, top = keep_on(centre[0] - radius, centre[1] - radius, 2 * radius, 2 * radius, monitor)
    pen = _Pen((left - scale, top - scale, left + 2 * radius + scale, top + 2 * radius + scale))
    pen.draw.ellipse(pen.rect(left, top, left + 2 * radius, top + 2 * radius), fill=ACCENT + (255,),
                     outline=DARK + (CASING_ALPHA,), width=round(1.5 * scale * SS))
    font = _font(round(15 * scale * SS))
    cx, cy = pen.p(left + radius, top + radius)
    pen.draw.text((cx, cy), str(number), font=font, fill=DARK + (255,), anchor="mm")  # "mm": centred both ways
    return pen.done()


def _arrow(mark: Mark, monitor, scale: float) -> list[_Sprite]:
    (tip_x, tip_y), (tail_x, tail_y) = arrow_ends(mark, monitor, scale)
    dx, dy = arrow_direction(mark.centre, monitor)
    head_length, head_half = 20 * scale, 12 * scale
    base_x, base_y = tip_x + dx * head_length, tip_y + dy * head_length  # where the head meets the shaft
    nx, ny = -dy, dx  # at a right angle to the arrow
    head = [(tip_x, tip_y), (base_x + nx * head_half, base_y + ny * head_half),
            (base_x - nx * head_half, base_y - ny * head_half)]
    margin = 8 * scale
    xs, ys = [tail_x, *(x for x, _ in head)], [tail_y, *(y for _, y in head)]
    pen = _Pen((min(xs) - margin, min(ys) - margin, max(xs) + margin, max(ys) + margin))
    shaft = [pen.p(tail_x, tail_y), pen.p(base_x, base_y)]
    pen.draw.line(shaft, fill=DARK + (CASING_ALPHA,), width=round(11 * scale * SS))
    pen.draw.line(shaft, fill=ACCENT + (255,), width=round(6 * scale * SS))
    pen.draw.polygon([pen.p(x, y) for x, y in head], fill=ACCENT + (255,), outline=DARK + (CASING_ALPHA,),
                     width=round(1.5 * scale * SS))
    sprites = [pen.done()]
    if mark.label:
        bubble = _bubble(mark.label, scale)
        width, height = bubble.size
        # Beyond the tail, on the side the arrow comes from.
        left = tail_x + 4 * scale if dx > 0 else tail_x - 4 * scale - width
        left, top = keep_on(left, tail_y - height / 2, width, height, monitor)
        sprites.append(_Sprite(bubble, round(left), round(top)))
    return sprites


# --- the whole picture -------------------------------------------------------------------
def render(marks: list[Mark], places: list[tuple[tuple[int, int, int, int], float]]) -> tuple[Image.Image, tuple[int, int]]:
    """
    One see-through picture holding every mark, and the screen pixel where
    its top-left corner goes. `places` gives, for each mark, the box of the
    monitor it is on and that monitor's scale (1.0 at 100%, 1.5 at 150%).
    """
    if not marks:
        raise ValueError("render needs at least one mark")
    sprites: list[_Sprite] = []
    for mark, (monitor, scale) in zip(marks, places, strict=True):
        if mark.kind == "highlight":
            outline, rect = _outline(mark, scale, thick=True)
            sprites.append(outline)
            if mark.label:
                sprites.append(_label_above(mark.label, rect, monitor, scale))
        elif mark.kind == "step":
            if mark.number is None:
                raise ValueError("a step mark needs its number")
            outline, rect = _outline(mark, scale, thick=False)
            sprites.append(outline)
            # The badge sits on the top-left corner (for a ring: the point on it at 45 degrees).
            corner = (rect[0], rect[1]) if mark.exact else (
                (rect[0] + rect[2]) / 2 - (rect[2] - rect[0]) / 2 * 0.707,
                (rect[1] + rect[3]) / 2 - (rect[3] - rect[1]) / 2 * 0.707,
            )
            sprites.append(_badge(mark.number, corner, monitor, scale))
            if mark.label:
                sprites.append(_label_above(mark.label, rect, monitor, scale, indent=16 * scale))
        elif mark.kind == "arrow":
            sprites.extend(_arrow(mark, monitor, scale))
        else:
            raise ValueError(f"unknown mark kind {mark.kind!r}; use one of {KINDS}")

    left = min(s.left for s in sprites)
    top = min(s.top for s in sprites)
    right = max(s.left + s.image.width for s in sprites)
    bottom = max(s.top + s.image.height for s in sprites)
    canvas = Image.new("RGBA", (right - left, bottom - top), (0, 0, 0, 0))
    for sprite in sprites:
        canvas.alpha_composite(sprite.image, dest=(sprite.left - left, sprite.top - top))
    return canvas, (left, top)
