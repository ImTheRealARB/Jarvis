"""
hud.py: how Jarvis looks on screen. Pure drawing: no windows, no threads.
(indicator.py owns the window and calls this 60 times a second.)

The look ("Dial", 2026-12-25). Jarvis is an instrument, not a glowing blob:

      ( dial )=====================.      The DIAL is the app icon come alive.
        ( o )  Searching the web 1.4s |   Out of it slides a dark PLATE that
          '=========================='    carries the words.

Every light on the dial means something:
  - white bars round the middle: your voice, as the microphone hears it
  - six cyan arcs:               one lights up for each step Jarvis has finished
  - a light running round:       Jarvis is working right now
  - the outer ring filling up:   how far through a spoken sentence Jarvis is
  - the outer ring running down: the time left before a reply tucks away, or
                                 before the microphone closes after a reply
  - red: something went wrong; grey: stopped

Why one dark plate instead of the older frosted glass: glass had to copy and
blur the screen behind it about 7 times a second and switch between light and
dark lettering. A dark plate reads the same over every app and needs none of it.

Sizes here are in "logical" pixels: what they measure on a 100% screen. The
Renderer is told the screen's scale (1.5 on a 150% screen) and works each
pixel's position out in logical units, so everything grows with the scale and
no other line has to know about it.

How shapes are drawn: with "distance fields". For every pixel we work out how
far it is from the shape's edge (negative inside). Turning that distance into
coverage between 0 and 1 gives smooth edges for free, and two shapes can be
melted into each other (see _melt), which is how the plate grows out of the dial.
"""

import functools
import math
import os
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from jarvis.voice import style

TAU = 2 * math.pi

# --- geometry (logical pixels) ---------------------------------------------------
CW, CH = 700, 430            # the window; everything outside the dial and plate is see-through
CX, CY = CW / 2, 52.0        # where the dial sits when the plate is closed
R_IDLE, R_HOVER, R_ACTIVE = 15.0, 19.0, 29.0  # the dial's radius at rest / under the mouse / at work
ROW1 = 44.0                  # height of a plate with one line in it
PAD_X, PAD_Y = 16.0, 11.0    # from the plate's edge to its text
AFTER_DIAL = 13.0            # from the dial's edge to the text
CORNER = 17.0                # the plate's corner radius
TITLE_H, BODY_H, STEP_H = 22.0, 22.0, 20.0  # row heights
BUTTON_H, BUTTON_GAP = 28.0, 10.0           # the row of buttons (Yes, No, Try again...)
MAX_LINES = 10               # reply lines shown at once; the rest scrolls
MAX_STEPS = 4                # finished steps listed at once (the newest)
STOP_R, STOP_ROOM = 10.0, 36.0              # the round button at the right end, and the room it takes
WIDTHS = (250.0, 360.0, 470.0, 600.0)       # the plate only ever has one of these widths
INPUT_W = 560.0
SEND_R = 13.0
GLOW = 14.0                  # how far the dial's light spills past its edge
# The buttons shown when the mouse is on the resting dial: (name, words, width).
CONTROLS_LEFT, CONTROLS_RIGHT = 196.0, 232.0


# --- text ------------------------------------------------------------------------
_FONTS = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")


@functools.lru_cache(maxsize=None)
def font(kind: str, k: float = 1.0) -> ImageFont.FreeTypeFont:
    """
    Two voices. Bahnschrift, Windows' version of the lettering used on road
    signs and instrument panels, says what Jarvis is DOING (titles, times,
    buttons). Segoe UI Variable, the Windows 11 text font, carries what you
    READ. k is the screen scale.

    Both are "variable fonts": one file holds every weight, and we dial in the
    weight we want instead of loading a separate bold file. Windows 10 has no
    Segoe UI Variable or Fluent icons, so it gets their older versions.
    """
    def load(name: str, size: float, axes: list[float] | None = None):
        f = ImageFont.truetype(os.path.join(_FONTS, name), size * k)
        if axes:
            f.set_variation_by_axes(axes)
        return f

    if kind == "title":
        return load("bahnschrift.ttf", 15, [600, 100])
    if kind == "small":
        return load("bahnschrift.ttf", 13, [450, 100])
    if kind == "key":
        return load("bahnschrift.ttf", 11.5, [500, 100])
    if kind == "icon":
        new = "SegoeIcons.ttf"
        return load(new if os.path.exists(os.path.join(_FONTS, new)) else "segmdl2.ttf", 15)
    if kind == "body":
        if os.path.exists(os.path.join(_FONTS, "SegUIVar.ttf")):
            return load("SegUIVar.ttf", 15, [400, 15])  # weight, and the size its shapes are tuned for
        return load("segoeui.ttf", 15)
    raise ValueError(f"no such lettering: {kind}")


ICONS = {"mic": "\ue720", "keys": "\ue765", "gear": "\ue713", "send": "\ue74a", "copy": "\ue8c8", "done": "\ue73e"}


_measure_at = 1.0  # the screen scale text is measured at (set_scale)


def set_scale(k: float) -> None:
    """
    Measure text at the scale it will be drawn at. Letters are fitted to whole
    pixels, so a word is not exactly 1.5 times as wide on a 150% screen.
    """
    global _measure_at
    if k != _measure_at:
        _measure_at = k
        for cached in (width_of, wrap, wrap_spans, cut_short):
            cached.cache_clear()


@functools.lru_cache(maxsize=2048)
def width_of(text: str, kind: str) -> float:
    """How wide the text is, in logical pixels."""
    return font(kind, _measure_at).getlength(text) / _measure_at


@functools.lru_cache(maxsize=256)
def wrap(text: str, kind: str, max_w: float) -> tuple[str, ...]:
    """Split text into lines no wider than max_w. Line breaks in the text are kept."""
    return tuple(text[a:b].rstrip() for a, b in wrap_spans(text, kind, max_w))


@functools.lru_cache(maxsize=256)
def wrap_spans(text: str, kind: str, max_w: float) -> tuple[tuple[int, int], ...]:
    """
    The same, as (start, end) positions in the text. The typing box needs
    positions, not just the lines, to know which line the caret is on.
    A word longer than a whole line (a web address) is broken where it must be.
    """
    spans: list[tuple[int, int]] = []
    start = 0
    for paragraph in text.split("\n"):
        end = start + len(paragraph)
        line = start
        while line < end:
            cut = line
            # Take words until the next one no longer fits.
            while cut < end:
                space = text.find(" ", cut + 1, end)
                nxt = end if space == -1 else space
                if width_of(text[line:nxt], kind) > max_w:
                    break
                cut = nxt
            if cut == line:  # not even one word fits: break inside it
                cut = line + 1
                while cut < end and width_of(text[line:cut + 1], kind) <= max_w:
                    cut += 1
            elif cut < end:
                cut += 1  # the space belongs to the line it ends
            spans.append((line, cut))
            line = cut
        if start == end and len(text) > 0:
            spans.append((start, end))  # an empty line between paragraphs
        start = end + 1
    return tuple(spans)


@functools.lru_cache(maxsize=256)
def cut_short(text: str, kind: str, max_w: float) -> str:
    """Shorten text from the end until it fits, marking the cut with "..."."""
    if width_of(text, kind) <= max_w:
        return text
    while len(text) > 1 and width_of(text + "...", kind) > max_w:
        text = text[:-1]
    return text.rstrip() + "..."


# --- what the plate says ------------------------------------------------------------
@dataclass(frozen=True)
class Notice:
    """Something Jarvis must tell you outside a reply: an error, "listening is paused"..."""
    title: str
    why: str = ""
    bad: bool = True                  # red dial (an error) or a normal one
    buttons: tuple[str, ...] = ()     # "retry", "log", "settings", "resume"


@dataclass(frozen=True)
class Snapshot:
    """Everything the other threads told the overlay, read in one go."""
    state: str
    status: str = ""
    caption: str = ""
    reply: str = ""
    reply_until: float = 0.0
    thinking_started: float | None = None
    steps: tuple[tuple[str, float], ...] = ()  # finished steps: (what, seconds)
    notice: Notice | None = None
    notice_until: float = 0.0
    asking: bool = False                       # a yes/no question of Jarvis's is waiting for you


@dataclass(frozen=True)
class Card:
    """
    What the plate shows. kind:
      "status"   words: what Jarvis heard, is doing or answers
      "controls" the buttons of the resting dial: Talk, Type, Settings
      "input"    the typing box
    """
    kind: str = "status"
    title: str = ""
    timer: str = ""
    steps: tuple[tuple[str, float], ...] = ()
    lines: tuple[str, ...] = ()
    voice: str = "jarvis"             # whose words `lines` are: "jarvis", "you" or "muted"
    foot: str = ""                    # one quiet line under everything
    stop: bool = False                # the Stop button
    copy: bool = False                # the Copy button (same place; never both)
    copied: bool = False              # just copied: show a tick for a moment
    buttons: tuple[str, ...] = ()     # "yes", "no", "retry", "log", "settings"
    text: str = ""                    # input: what is typed...
    caret: int = 0                    # ...where the caret is...
    selected: tuple[int, int] | None = None  # ...and what is selected
    keys: tuple[str, str] = ("", "")  # controls: the names of the talk and type keys

    def key(self) -> tuple:
        """Everything but the ticking timer and the caret."""
        return (self.kind, self.title, self.steps, self.lines, self.voice, self.foot, self.stop, self.copy, self.copied,
                self.buttons, self.text, self.selected, self.keys)

    def fade_key(self) -> tuple:
        """
        What must change for old words to cross-fade into new ones. Not while
        you type (a fade per key ghosted old and new letters over each other),
        not while your own words are still coming in, and not when a reply
        merely gets longer: only how it starts counts.
        """
        if self.kind != "status" or self.voice == "you":
            return (self.kind, self.voice)
        start = self.lines[0][:12] if self.lines else ""
        return (self.kind, self.title, self.voice, start)


BUTTON_WORDS = {"yes": "Yes, do it", "no": "No", "retry": "Try again", "log": "Open log", "settings": "Open settings", "resume": "Resume listening"}
_PLACEHOLDERS = {"listening...", "listening", "listening for follow-up..."}
TEXT_MAX = WIDTHS[-1] - R_ACTIVE * 2 - AFTER_DIAL - STOP_ROOM - 4  # the widest a line can be


def layout_card(snap: Snapshot, now: float) -> Card | None:
    """
    The plate's content for this moment, or None for no plate (just the dial).
      listening  your own words, live. Before you speak: the word "Listening",
                 or Jarvis's last reply, still readable, during the follow-up.
      thinking   what Jarvis is doing now, with a clock, and the steps it has done
      speaking   the sentence being spoken
      replying   the answer, from its beginning
      stopped    that it stopped, and why
      idle       the answer or a notice until you have read it; otherwise nothing
    """
    caption = "" if snap.caption.lower() in _PLACEHOLDERS else snap.caption
    reply = wrap(snap.reply, "body", TEXT_MAX)
    ask = ("yes", "no") if snap.asking else ()
    st = snap.state

    if st == "listening":
        if caption:
            # The newest words matter most: the last lines of what you said.
            # Anything unusual ("Hands-free. Tap Right Alt to send") stands under them.
            foot = snap.status if snap.status.lower() not in ("", "listening") else ""
            return Card(lines=wrap(caption, "body", TEXT_MAX)[-4:], voice="you", foot=foot, stop=True)
        if reply:
            return Card(lines=reply, foot="Listening for more", stop=True, buttons=ask)
        return Card(title=snap.status or "Listening", stop=True)
    if st == "thinking":
        timer = f"{now - snap.thinking_started:.1f}s" if snap.thinking_started is not None else ""
        title = cut_short(snap.status or "Thinking", "title", TEXT_MAX - 60)
        done = tuple((cut_short(what, "small", TEXT_MAX - 60), secs) for what, secs in snap.steps[-MAX_STEPS:])
        if reply:
            return Card(title=title, timer=timer, steps=done, lines=reply, stop=True)
        # What you asked stands under the title until there are steps to show instead.
        you = wrap(caption, "body", TEXT_MAX)[:2] if caption and not done else ()
        return Card(title=title, timer=timer, steps=done, lines=you, voice="muted", stop=True)
    if st == "speaking":
        return Card(lines=wrap(caption or snap.reply, "body", TEXT_MAX), stop=True)
    if st == "replying":
        return Card(lines=reply, stop=True, buttons=ask)
    if st == "stopped":
        why = caption.removeprefix("Stopped: ")
        why = "" if why.lower() == "stopped" else why
        return Card(title="Stopped", lines=wrap(why, "body", TEXT_MAX)[:3], voice="muted")
    # At rest, or an error just happened: a notice comes before a reply.
    if snap.notice and now < snap.notice_until:
        n = snap.notice
        return Card(title=n.title, lines=wrap(n.why, "body", TEXT_MAX)[:5], voice="muted", buttons=n.buttons)
    if st == "idle" and reply and now < snap.reply_until:
        return Card(lines=reply, copy=True, buttons=ask)
    return None


def visible_lines(card: Card) -> int:
    return min(len(card.lines), MAX_LINES)


def max_scroll(card: Card | None) -> float:
    """How far a long reply can be scrolled (0 = it all fits)."""
    return max(0, len(card.lines) - MAX_LINES) * BODY_H if card is not None and card.kind == "status" else 0.0


def _button_width(name: str) -> float:
    return width_of(BUTTON_WORDS[name], "small") + 26


def content_height(card: Card) -> float:
    """The height of everything in the plate, without its padding."""
    h = TITLE_H if card.title else 0.0
    h += len(card.steps) * STEP_H + visible_lines(card) * BODY_H
    if card.foot:
        h += STEP_H
    if card.buttons:
        h += BUTTON_H + BUTTON_GAP
    return h


@dataclass(frozen=True)
class Shape:
    """Where the dial and the plate should be for a card, relative to the anchor (the resting dial)."""
    dial_x: float
    left: float
    right: float
    height: float


CLOSED = Shape(0.0, 0.0, 0.0, 24.0)


def shape_for(card: Card | None, at_least: float = 0.0) -> Shape:
    """
    The plate's shape for a card. The dial moves to the left end and the whole
    thing stays centred on the spot where the dial rests. Widths come from a
    short list (WIDTHS): a plate that hugged its text exactly would twitch with
    every word of a live reply. at_least: don't get narrower than this.
    """
    if card is None:
        return CLOSED
    if card.kind == "controls":  # the dial stays put; the buttons come out on both sides of it
        return Shape(0.0, -CONTROLS_LEFT, CONTROLS_RIGHT, ROW1)
    if card.kind == "input":
        rows = max(1, min(4, len(input_spans(card))))
        w = INPUT_W
        return Shape(R_ACTIVE - w / 2, 1 - w / 2, w / 2, ROW1 + (rows - 1) * BODY_H)
    title = width_of(card.title, "title") + (width_of(card.timer, "small") + 26 if card.timer else 0)
    steps = [width_of(what, "small") + 66 for what, _ in card.steps]
    lines = [width_of(line, "body") for line in card.lines]
    buttons = sum(_button_width(b) + 8 for b in card.buttons)
    widest = max([title, buttons, width_of(card.foot, "small"), *steps, *lines])
    need = R_ACTIVE * 2 + AFTER_DIAL + widest + (STOP_ROOM if card.stop or card.copy else PAD_X) + 3
    w = max(next((w for w in WIDTHS if w >= need), WIDTHS[-1]), at_least)
    return Shape(R_ACTIVE - w / 2, 1 - w / 2, w / 2, max(ROW1, content_height(card) + 2 * PAD_Y))


def input_spans(card: Card) -> tuple[tuple[int, int], ...]:
    """The typed text's lines, as positions in it."""
    room = INPUT_W - R_ACTIVE * 2 - AFTER_DIAL - 2 * SEND_R - 18
    return wrap_spans(card.text, "body", room) or ((0, 0),)


# --- one frame's settings ---------------------------------------------------------------
@dataclass
class Look:
    """Everything one frame shows, after the springs have moved. Positions are relative to the anchor."""
    radius: float = R_IDLE
    dial_x: float = 0.0
    left: float = 0.0
    right: float = 0.0
    height: float = 24.0
    appear: float = 0.0              # 0 = the words are hidden, 1 = shown
    card: Card | None = None
    old_card: Card | None = None     # the content it is fading from
    fade: float = 1.0                # 0..1 through that fade
    hover: str | None = None         # what the mouse is on (see element_at)
    caret_on: bool = True
    scroll: float = 0.0              # how far a long reply is scrolled down
    up: bool = False                 # the plate grows upwards (the dial was dragged to the lower half)
    tone: np.ndarray = field(default_factory=lambda: TONES["idle"])

    @property
    def cy(self) -> float:
        return CH - CY if self.up else CY


def plate_box(look: Look) -> tuple[float, float, float, float]:
    """The plate's (left, top, right, bottom) in the window, where it is now."""
    half = min(ROW1, look.height) / 2
    if look.up:
        bottom = look.cy + half
        return CX + look.left, bottom - look.height, CX + look.right, bottom
    top = look.cy - half
    return CX + look.left, top, CX + look.right, top + look.height


Region = tuple[str, float, float, float, float]  # name, left, top, right, bottom


def regions(look: Look, card: Card) -> list[Region]:
    """
    Every button of this card and where it is. Both the drawing and the mouse
    use this one list, so what you see and what you can click never disagree.
    """
    left, top, right, bottom = plate_box(look)
    mid = (top + bottom) / 2
    if card.kind == "controls":
        d = CX + look.dial_x
        return [("mic", left + 5, top + 5, d - R_HOVER - 5, bottom - 5),
                ("keys", d + R_HOVER + 5, top + 5, right - 48, bottom - 5),
                ("gear", right - 44, top + 5, right - 6, bottom - 5)]
    if card.kind == "input":
        if not card.text.strip():
            return []
        x, y = right - 9 - SEND_R, bottom - ROW1 / 2
        return [("send", x - SEND_R, y - SEND_R, x + SEND_R, y + SEND_R)]
    found: list[Region] = []
    if card.stop or card.copy:
        x, y = right - 9 - STOP_R, (top + ROW1 / 2)
        found.append(("stop" if card.stop else "copy", x - STOP_R, y - STOP_R, x + STOP_R, y + STOP_R))
    x = CX + look.dial_x + R_ACTIVE + AFTER_DIAL
    y = bottom - PAD_Y - BUTTON_H
    for name in card.buttons:
        w = _button_width(name)
        found.append((name, x, y, x + w, y + BUTTON_H))
        x += w + 8
    return found


def element_at(look: Look | None, x: float, y: float) -> str | None:
    """
    What is at this point of the window (logical pixels): a button's name,
    "orb" (the dial), "pill" (the rest of the plate) or None (see-through).
    """
    if look is None:
        return None
    if math.hypot(x - CX - look.dial_x, y - look.cy) <= max(look.radius, 12) + 2:
        return "orb"
    if look.card is None or look.appear < 0.5:
        return None
    for name, x0, y0, x1, y1 in regions(look, look.card):
        if x0 - 3 <= x <= x1 + 3 and y0 - 3 <= y <= y1 + 3:
            return name
    left, top, right, bottom = plate_box(look)
    return "pill" if left <= x <= right and top <= y <= bottom else None


# --- the dial --------------------------------------------------------------------------
# A state's look as one row of numbers, so it can be eased smoothly from state
# to state: light colour (3), arcs, core, voice bars, running light, glow.
def _tone(rgb, arcs, core, voice, runner, glow) -> np.ndarray:
    return np.array([*np.array(rgb) / 255, arcs, core, voice, runner, glow], np.float32)


TONES = {
    #                     colour          arcs core voice runner glow
    "idle":      _tone(style.ACCENT,      0.80, 0.90, 0.0, 0.0, 0.00),
    "listening": _tone(style.YOU,         0.00, 1.00, 1.0, 0.0, 0.35),
    "thinking":  _tone(style.ACCENT,      0.00, 0.85, 0.0, 1.0, 0.80),
    "speaking":  _tone(style.ACCENT,      0.85, 1.00, 0.0, 0.0, 0.90),
    "replying":  _tone(style.ACCENT,      0.85, 1.00, 0.0, 0.0, 0.55),
    "error":     _tone(style.RED,         0.85, 1.00, 0.0, 0.0, 0.60),
    "stopped":   _tone(style.GREY,        0.80, 0.00, 0.0, 0.0, 0.00),
}
BARS = 22  # voice bars on each side, from the top round to the bottom


@dataclass
class Dial:
    """The dial's moving parts, fed by indicator.py each frame."""
    level: float = 0.0                       # loudness now, smoothed (0..1)
    history: np.ndarray = field(default_factory=lambda: np.zeros(BARS, np.float32))  # newest first
    runner: float = 0.0                      # where the running light is (turns)
    breath: float = 0.0
    lit: np.ndarray = field(default_factory=lambda: np.zeros(6, np.float32))  # brightness of each arc
    _since_bar: float = 0.0

    def advance(self, dt: float, level: float, steps_done: int = 0, moving: bool = True) -> None:
        dt = min(dt, 0.25)  # after a stall, don't jump
        tau = 0.04 if level > self.level else 0.16  # rise fast, fall slower, like a meter needle
        self.level += (level - self.level) * (1 - math.exp(-dt / tau))
        # The bars are a short history: a new value enters at the top about 30
        # times a second and travels down both sides to the bottom.
        self._since_bar += dt
        while self._since_bar > 0.033:
            self._since_bar -= 0.033
            self.history = np.concatenate(([self.level], self.history[:-1])).astype(np.float32)
        if moving:
            self.runner = (self.runner + 0.62 * dt) % 1.0
            self.breath += dt
        # One arc per finished step. After six the round starts again.
        full = 6 if steps_done and steps_done % 6 == 0 else steps_done % 6
        target = (np.arange(6) < full).astype(np.float32)
        self.lit += (target - self.lit) * (1 - math.exp(-dt / 0.15))


class Grid:
    """
    For the small square the dial is drawn in: each pixel's distance from the
    centre and its direction (0 = 12 o'clock, clockwise, in turns). These never
    change, so they are worked out once per screen scale.
    """

    def __init__(self, k: float) -> None:
        self.k = k
        self.size = int(math.ceil(2 * (R_ACTIVE + GLOW + 2) * k)) // 2 * 2
        ax = (np.arange(self.size, dtype=np.float32) + 0.5 - self.size / 2) / k
        dx, dy = ax[None, :], ax[:, None]
        self.dist = np.hypot(dx, dy)
        self.turn = (np.arctan2(dx, -dy) / TAU) % 1.0
        sixth = (self.turn * 6) % 1.0
        self.sixth = np.minimum((self.turn * 6).astype(np.int32), 5)         # which arc a pixel belongs to
        self.off_arc = np.abs(sixth - 0.5) * (TAU / 6)                       # angle from that arc's middle
        side = np.minimum(self.turn, 1 - self.turn) * 2                      # 0 at the top, 1 at the bottom
        self.bar = np.minimum((side * BARS).astype(np.int32), BARS - 1)      # which voice bar
        self.off_bar = np.abs((side * BARS) % 1.0 - 0.5) * (math.pi / BARS)  # angle from its middle

    def band(self, radius: float, thick: float) -> np.ndarray:
        """Coverage of a full ring of this radius and thickness."""
        return np.clip((thick / 2 - np.abs(self.dist - radius)) * self.k + 0.5, 0.0, 1.0)


def paint_dial(grid: Grid, dial: Dial, radius: float, tone: np.ndarray, ring: float = 0.0,
               boot: float | None = None) -> np.ndarray:
    """
    The dial's lights as a premultiplied H x W x 4 picture (0..1). Its dark
    face is part of the plate (Renderer draws it), so this is only light.
    ring: how much of the outer ring is lit, 0..1. boot: 0..1 while starting up.
    """
    colour = tone[:3]
    arcs, core, voice, runner, glow = (float(v) for v in tone[3:8])
    dist, k = grid.dist, grid.k
    light = np.zeros_like(dist)

    # The outer ring: a dim track, the lit part of it, and the running light.
    ring_r, thick = radius * 0.86, max(1.0, radius * 0.055)
    band = grid.band(ring_r, thick)
    track = 0.24
    along = np.full_like(dist, track)
    if ring > 0.002:
        lit = np.clip((ring - grid.turn) * TAU * ring_r * k + 0.5, 0.0, 1.0)
        along = np.maximum(along, lit * 0.95)
    if runner > 0.01:
        behind = (dial.runner - grid.turn) % 1.0  # how far behind the light's head this pixel is
        along = np.maximum(along, np.exp(-behind * 5.5) * runner)
    light = np.maximum(light, band * along)

    # Six arcs: the Jarvis mark. While working, only the finished steps are bright.
    if boot is not None:
        shine = np.clip(boot * 6 - np.arange(6), 0.0, 1.0) * 0.9 + 0.14
    else:
        shine = np.maximum(np.full(6, arcs), (0.16 + 0.84 * dial.lit) * runner)
    if shine.max() > 0.01 and voice < 0.99:
        r, w = radius * 0.62, max(2.0, radius * 0.15)
        half = math.radians(23)
        cover = grid.band(r, w) * np.clip((half - grid.off_arc) * dist * k + 0.5, 0.0, 1.0)
        light = np.maximum(light, cover * shine[grid.sixth] * (1 - voice))

    # Your voice: bars standing out from the middle, their length the loudness.
    if voice > 0.01:
        r0, span = radius * 0.34, radius * 0.40
        outer = r0 + 1.5 + dial.history[grid.bar] * span
        cover = (np.clip((outer - dist) * k + 0.5, 0.0, 1.0) * np.clip((dist - r0) * k + 0.5, 0.0, 1.0)
                 * np.clip((math.pi / BARS * 0.27 - grid.off_bar) * dist * k + 0.5, 0.0, 1.0))
        light = np.maximum(light, cover * voice)

    # The core: steady at rest, swelling with a voice, breathing while Jarvis works.
    if core > 0.01:
        breath = 0.5 + 0.5 * math.sin(dial.breath * TAU / 1.8)
        r = radius * (0.19 + 0.09 * dial.level * (1 - voice) + 0.03 * breath * runner)
        body = np.clip((r - dist) * k + 0.5, 0.0, 1.0)
        haze = np.exp(-(np.maximum(dist - r, 0) / (radius * 0.16)) ** 2) * 0.35 * min(1.0, glow * 1.4)
        light = np.maximum(light, np.maximum(body, haze) * core)

    # The hottest parts go towards white, the way a bright lamp does.
    hot = np.clip(light - 0.75, 0, 0.25)[..., None] * 1.1
    rgb = colour + (1 - colour) * hot
    out = np.empty((*dist.shape, 4), np.float32)

    # Light spilling out past the dial's edge.
    if glow > 0.01:
        spill = np.exp(-(np.maximum(dist - radius, 0) / (GLOW * 0.45)) ** 2) * (dist > radius - 1) * 0.30 * glow
        spill *= 0.75 + 0.25 * max(dial.level, 0.5 + 0.5 * math.sin(dial.breath * TAU / 1.8) * runner)
        light = np.maximum(light, spill)
    out[..., :3] = rgb * light[..., None]
    out[..., 3] = light
    return out


# --- the plate ---------------------------------------------------------------------------
_INK = np.array(style.INK, np.float32) / 255
_INK2 = np.array(style.INK_2, np.float32) / 255
_HOVER = np.array(style.INK_HOVER, np.float32) / 255
_RIM = np.array(style.RIM, np.float32) / 255
_ACCENT = np.array(style.ACCENT, np.float32) / 255
_COLOURS = {"jarvis": style.TEXT, "you": style.YOU, "muted": style.MUTED, "accent": style.ACCENT, "ink": style.INK}
_COLOURS = {name: np.array(rgb, np.float32) / 255 for name, rgb in _COLOURS.items()}


def _melt(a: np.ndarray, b: np.ndarray, soft: float) -> np.ndarray:
    """
    Join two distance fields with a soft fillet where they meet, like two
    drops of liquid touching ("smooth minimum"). A plain np.minimum(a, b)
    would leave a hard corner between the dial and the plate.
    """
    h = np.clip(0.5 + 0.5 * (b - a) / soft, 0.0, 1.0)
    return b + (a - b) * h - soft * h * (1 - h)


def _box(xs, ys, x0: float, y0: float, x1: float, y1: float, r: float) -> np.ndarray:
    """Distance from the edge of a rounded rectangle (negative inside)."""
    hw, hh = max((x1 - x0) / 2, 0.01), max((y1 - y0) / 2, 0.01)
    r = min(r, hw, hh)
    qx = np.abs(xs - (x0 + x1) / 2) - (hw - r)
    qy = np.abs(ys - (y0 + y1) / 2) - (hh - r)
    return np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - r


class Renderer:
    """
    Builds frames as the bytes Windows draws: blue, green, red, alpha (uint8),
    each colour already multiplied by its opacity.

    Three layers, so little is redone per frame:
      surface  the plate's body. Redrawn only while its shape or light changes.
      base     surface + words. Redrawn when the words change (or the timer ticks).
      dial     moves every frame, but it is one small square laid on top.

    Why the surface is stored "squeezed": most columns of the plate are
    identical (the long straight middle), so only the columns near the dial and
    the two ends are worked out, plus one that stands for all the rest. Drawing
    every pixel took about 30 ms while the plate moved, too slow for 60 frames
    a second.
    """

    def __init__(self, k: float = 1.0) -> None:
        self.k = k
        set_scale(k)
        self.w, self.h = int(math.ceil(CW * k)), int(math.ceil(CH * k))
        self.grid = Grid(k)
        # Each pixel's position in logical pixels: this is where the scale goes in.
        self._xs = ((np.arange(self.w, dtype=np.float32) + 0.5) / k)[None, :]
        self._ys = ((np.arange(self.h, dtype=np.float32) + 0.5) / k)[:, None]
        self._surface = np.zeros((1, 1, 4), np.uint8)       # the squeezed surface...
        self._cover = np.zeros((1, 1), np.float32)          # ...how solid it is (words stay inside it)...
        self._column = np.zeros(1, np.intp)                 # ...and which stored column each real column shows
        self._surface_key: tuple | None = None
        self._area = (0, 0, 1, 1)
        self._base = np.zeros((self.h, self.w, 4), np.uint8)
        self._base_key: tuple | None = None
        self._base_area = (0, 0, 0, 0)
        self._out = np.zeros((self.h, self.w, 4), np.uint8)  # one buffer, reused: no new 1 MB array per frame
        self._masks: dict[tuple[str, str, float], np.ndarray] = {}

    # -- layers --
    def frame(self, dial: Dial, look: Look, ring: float = 0.0, boot: float | None = None) -> np.ndarray:
        """One frame, H x W x 4 uint8 BGRA. The array is reused: show or copy it before the next call."""
        surface_key = (round(look.radius, 1), round(look.dial_x, 1), round(look.left, 1), round(look.right, 1),
                       round(look.height, 1), look.up, round(float(look.tone[7]), 2),
                       tuple(np.round(look.tone[:3], 2).tolist()))
        if surface_key != self._surface_key:
            self._draw_surface(look)
            self._surface_key = surface_key
        live = (look.card.timer, look.card.caret, look.caret_on) if look.card else None
        base_key = (surface_key, look.card.key() if look.card else None, live,
                    look.old_card.key() if look.old_card else None, round(look.fade, 2), round(look.appear, 2),
                    look.hover, round(look.scroll, 1))
        if base_key != self._base_key:
            self._draw_base(look)
            self._base_key = base_key
        np.copyto(self._out, self._base)
        self._lay_dial(paint_dial(self.grid, dial, look.radius, look.tone, ring, boot), look)
        return self._out

    def _px(self, v: float) -> int:
        return int(round(v * self.k))

    def _draw_surface(self, look: Look) -> None:
        """The dark body: the dial's face and the plate, melted into one shape, with a shadow and a lit edge."""
        k = self.k
        left, top, right, bottom = plate_box(look)
        dx, dy, r = CX + look.dial_x, look.cy, look.radius
        x0 = max(0, self._px(min(left, dx - r) - 18))
        x1 = min(self.w, self._px(max(right, dx + r) + 18))
        y0 = max(0, self._px(min(top, dy - r) - 16))
        y1 = min(self.h, self._px(max(bottom, dy + r) + 24))
        xs, ys = self._xs[:, x0:x1], self._ys[y0:y1]

        # Keep the columns where something happens; all others look like the first of them.
        x = xs[0]
        busy = (np.abs(x - dx) < 135) | (x < left + CORNER + 2) | (x > right - CORNER - 2)
        plain = np.nonzero(~busy)[0]
        if len(plain):
            busy[plain[0]] = True
        self._column = np.cumsum(busy) - 1
        if len(plain):
            self._column[~busy] = self._column[plain[0]]
        xs = xs[:, busy]

        to_dial = np.hypot(xs - dx, ys - dy)
        d = to_dial - r
        if look.right - look.left > 2:
            d = _melt(d, _box(xs, ys, left, top, right, bottom, CORNER), 10.0)

        cover = np.clip(0.5 - d * k, 0.0, 1.0)
        glow, colour = float(look.tone[7]), look.tone[:3]
        # The dial is a lamp: the plate and its edge catch its light nearby.
        near = np.exp(-(to_dial / 68.0) ** 2) * glow
        down = np.clip((ys - top) / max(look.height, 1), 0, 1) * 0.55  # a touch lighter towards the bottom
        edge = np.clip(1.0 - np.abs(d + 0.6) * min(k, 1.6), 0.0, 1.0) * 0.85
        alpha = cover * 0.965
        # The shadow: the same shape, moved down 5 px, fading out over about 14 px.
        shift = self._px(5)
        lower = np.empty_like(d)
        lower[shift:] = d[:-shift]
        lower[:shift] = d[:1] + 5
        shade = np.exp(-(np.maximum(lower, 0) / 8.5) ** 2) * 0.30 * (1 - cover)

        out = np.empty((*d.shape, 4), np.uint8)
        for c in range(3):  # one colour channel at a time: numpy is much faster on plain 2-D arrays
            body = _INK[c] + (_INK2[c] - _INK[c]) * down
            body = body + (colour[c] - body) * (near * 0.12)
            rim = _RIM[c] + (colour[c] - _RIM[c]) * np.minimum(near * 1.1, 1.0)
            out[..., 2 - c] = (body + (rim - body) * edge) * alpha * 255 + 0.5  # 2 - c: Windows wants blue first
        out[..., 3] = (alpha + shade * (1 - alpha)) * 255 + 0.5
        self._surface, self._area, self._cover = out, (x0, y0, x1, y1), cover

    def _draw_base(self, look: Look) -> None:
        x0, y0, x1, y1 = self._area
        bx0, by0, bx1, by1 = self._base_area
        self._base[by0:by1, bx0:bx1] = 0  # wipe what the last base covered
        # Un-squeeze the surface. Seen as one 32-bit number, a pixel (4 bytes)
        # is copied in one go, which is about 5 times faster.
        whole = self._base.view(np.uint32)[..., 0]
        whole[y0:y1, x0:x1] = np.take(self._surface.view(np.uint32)[..., 0], self._column, axis=1)
        self._base_area = self._area
        words = min(1.0, max(0.0, (look.appear - 0.35) / 0.65))  # the plate opens first, then the words come
        if look.old_card is not None and look.fade < 1.0:
            # Old words out, then new words in, so two texts never lie on each other.
            pairs = ((look.old_card, max(0.0, 1 - 2 * look.fade)), (look.card, max(0.0, 2 * look.fade - 1)))
        else:
            pairs = ((look.card, 1.0),)
        for card, weight in pairs:
            if card is not None and weight * words > 0.01:
                self._words(card, look, weight * words)

    def _lay_dial(self, lights: np.ndarray, look: Look) -> None:
        n = self.grid.size
        x0, y0 = self._px(CX + look.dial_x) - n // 2, self._px(look.cy) - n // 2
        view = self._out[y0:y0 + n, x0:x0 + n]
        under = view.astype(np.float32) / 255
        merged = lights[..., [2, 1, 0, 3]] + under * (1 - lights[..., 3:4])
        view[...] = (np.clip(merged, 0, 1) * 255 + 0.5).astype(np.uint8)

    # -- words and buttons. Positions are logical, in window coordinates. --
    def _words(self, card: Card, look: Look, alpha: float) -> None:
        if card.kind == "controls":
            return self._controls(card, look, alpha)
        if card.kind == "input":
            return self._input(card, look, alpha)
        left, top, right, bottom = plate_box(look)
        x = CX + look.dial_x + R_ACTIVE + AFTER_DIAL
        room = right - (STOP_ROOM if card.stop or card.copy else PAD_X)
        y = top + max(PAD_Y, (min(look.height, ROW1) - content_height(card)) / 2 if look.height <= ROW1 else PAD_Y)
        if card.title:
            self._text(card.title, "title", x, y, _COLOURS["jarvis"], alpha, room)
            if card.timer:
                tx = x + width_of(card.title, "title") + 10
                self._text(card.timer, "small", tx, y + 1, _COLOURS["muted"], alpha, room)
            y += TITLE_H
        for what, seconds in card.steps:
            self._icon("done", x + 6, y + STEP_H / 2, _COLOURS["accent"], alpha * 0.9, scale=0.72)
            self._text(what, "small", x + 18, y, _COLOURS["muted"], alpha, room)
            took = f"{seconds:.1f}s"
            self._text(took, "small", x + 18 + width_of(what, "small") + 8, y, _COLOURS["muted"], alpha * 0.6, room)
            y += STEP_H
        if card.lines:
            self._lines(card, look, x, y, room, alpha)
            y += visible_lines(card) * BODY_H
        if card.foot:
            self._text(card.foot, "small", x, y + 1, _COLOURS["muted"], alpha, room)
        for name, bx0, by0, bx1, by1 in regions(look, card):
            hot = look.hover == name
            if name == "stop":  # a disc with a square in it
                cx, cy = (bx0 + bx1) / 2, (by0 + by1) / 2
                self._shape(bx0, by0, bx1, by1, STOP_R, _ACCENT if hot else _COLOURS["jarvis"], alpha)
                self._shape(cx - 3.5, cy - 3.5, cx + 3.5, cy + 3.5, 1.2, _INK, alpha)
            elif name == "copy":
                self._icon("done" if card.copied else "copy", (bx0 + bx1) / 2, (by0 + by1) / 2,
                           _COLOURS["accent" if hot else "muted"], alpha, scale=0.92)
            else:
                main = name in ("yes", "retry", "resume")  # the likely answer is filled, the other is quiet
                fill = (_ACCENT + (1 - _ACCENT) * 0.35 * hot) if main else (_HOVER if hot else _INK2 * 1.6)
                self._shape(bx0, by0, bx1, by1, 8, fill, alpha)
                self._text(BUTTON_WORDS[name], "small", bx0 + 13, by0 + 3.5,
                           _COLOURS["ink" if main else "jarvis"], alpha, bx1)

    def _lines(self, card: Card, look: Look, x, y, room, alpha) -> None:
        """The reply. A long one scrolls: lines fade out at an edge that hides more."""
        shown = visible_lines(card) * BODY_H
        limit = max_scroll(card)
        scroll = min(look.scroll, limit)
        colour = _COLOURS[card.voice]
        for i in range(int(scroll // BODY_H), len(card.lines)):
            ly = i * BODY_H - scroll  # where this line is, counted from the first visible one
            if ly >= shown:
                break
            keep = 1.0
            if limit:
                keep = min(1.0, max(0.0, 1 + ly / BODY_H), max(0.0, (shown - ly) / BODY_H))
                if scroll < limit - 1 and ly > shown - 1.6 * BODY_H:
                    keep = min(keep, 0.38)  # the last line is dimmed: there is more below
            self._text(card.lines[i], "body", x, y + ly, colour, alpha * keep, room)
        if limit:  # a thin bar that says how much there is and where you are
            total = len(card.lines) * BODY_H
            bar = shown * shown / total
            by = y + (shown - bar) * scroll / limit
            _, top, right, _ = plate_box(look)
            by = max(by, top + ROW1 if card.copy or card.stop else by)
            self._shape(right - 8, by, right - 5, by + bar, 1.5, _COLOURS["muted"], alpha * 0.55)

    def _controls(self, card: Card, look: Look, alpha: float) -> None:
        """The resting dial's buttons, each with the key that does the same thing."""
        for (name, x0, y0, x1, y1), word, cap in zip(regions(look, card), ("Talk", "Type", ""), (*card.keys, "")):
            hot = look.hover == name
            mid = (y0 + y1) / 2
            if hot:
                self._shape(x0, y0, x1, y1, 11, _HOVER, alpha)
            ink = _COLOURS["accent" if hot else "jarvis"]
            if not word:
                self._icon(name, (x0 + x1) / 2, mid, ink, alpha)
                continue
            self._icon(name, x0 + 18, mid, ink, alpha)
            self._text(word, "title", x0 + 32, mid - 11, _COLOURS["jarvis"], alpha, x1)
            if cap:
                cx = x0 + 32 + width_of(word, "title") + 9
                w = width_of(cap, "key") + 12
                self._shape(cx, mid - 9, cx + w, mid + 9, 5, _INK2 * 1.7, alpha)
                self._text(cap, "key", cx + 6, mid - 8.5, _COLOURS["muted"], alpha, x1)

    def _input(self, card: Card, look: Look, alpha: float) -> None:
        left, top, right, bottom = plate_box(look)
        x, y = CX + look.dial_x + R_ACTIVE + AFTER_DIAL, top + (ROW1 - BODY_H) / 2
        spans = input_spans(card)
        # Which line the caret is on: the last one that starts at or before it.
        at = max(i for i, (a, _) in enumerate(spans) if a <= card.caret or i == 0)
        first = max(0, min(at - 3, len(spans) - 4))  # show 4 lines at most, always with the caret's
        room = right - 2 * SEND_R - 14
        if not card.text:
            self._text("Ask Jarvis", "body", x + 3, y, _COLOURS["muted"], alpha, room)
        for row, (a, b) in enumerate(spans[first:first + 4]):
            ly = y + row * BODY_H
            if card.selected and card.selected[0] < b and card.selected[1] > a:
                s0, s1 = max(card.selected[0], a), min(card.selected[1], b)
                self._shape(x + width_of(card.text[a:s0], "body"), ly + 1,
                            x + width_of(card.text[a:s1], "body"), ly + BODY_H - 1, 3,
                            np.array(style.ACCENT_DIM, np.float32) / 255, alpha)
            self._text(card.text[a:b], "body", x, ly, _COLOURS["you"], alpha, room)
        if look.caret_on:
            a, _ = spans[at]
            cx, cy = x + width_of(card.text[a:card.caret], "body") + 0.5, y + (at - first) * BODY_H
            self._shape(cx, cy + 2, cx + 1.8, cy + BODY_H - 2, 0.8, _ACCENT, alpha)
        for name, x0, y0, x1, y1 in regions(look, card):
            hot = look.hover == name
            self._shape(x0, y0, x1, y1, SEND_R, _ACCENT + (1 - _ACCENT) * 0.35 * hot, alpha)
            self._icon("send", (x0 + x1) / 2, (y0 + y1) / 2, _COLOURS["ink"], alpha, scale=0.9)

    # -- drawing tools --
    def _over(self, colour, cover, px: int, py: int) -> None:
        """Lay a colour, at the opacity in `cover`, on the base at window pixel (px, py), inside the plate only."""
        ax0, ay0, ax1, ay1 = self._area
        h, w = cover.shape
        x0, y0, x1, y1 = max(px, ax0), max(py, ay0), min(px + w, ax1), min(py + h, ay1)
        if x1 <= x0 or y1 <= y0:
            return
        a = cover[y0 - py:y1 - py, x0 - px:x1 - px]
        inside = np.take(self._cover[y0 - ay0:y1 - ay0], self._column[x0 - ax0:x1 - ax0], axis=1)
        if inside.min() < 1:
            a = a * inside
        region = self._base[y0:y1, x0:x1]
        rows, cols = np.nonzero(a > 0.004)  # only the pixels the ink touches (a quarter of a line of text)
        a = a[rows, cols][:, None]
        paint = np.array((colour[2], colour[1], colour[0], 1.0), np.float32) * 255
        region[rows, cols] = (paint * a + region[rows, cols] * (1 - a) + 0.5).astype(np.uint8)

    def _shape(self, x0, y0, x1, y1, r, colour, alpha) -> None:
        """A filled rounded rectangle (a disc, when r is half its size)."""
        px0, py0 = int((x0 - 1) * self.k), int((y0 - 1) * self.k)
        px1, py1 = int((x1 + 1) * self.k) + 1, int((y1 + 1) * self.k) + 1
        d = _box(self._xs[:, px0:px1], self._ys[py0:py1], x0, y0, x1, y1, r)
        self._over(colour, np.clip(0.5 - d * self.k, 0, 1) * alpha, px0, py0)

    def _mask(self, text: str, kind: str, scale: float = 1.0) -> np.ndarray:
        """The text as a coverage picture (0..1), drawn once and kept: the same words show for many frames."""
        key = (text, kind, scale)
        mask = self._masks.get(key)
        if mask is None:
            if len(self._masks) > 400:
                self._masks.clear()
            f = font(kind, self.k * scale)
            up, down = f.getmetrics()
            img = Image.new("L", (int(math.ceil(f.getlength(text))) + 4, up + down + 2), 0)
            ImageDraw.Draw(img).text((1, 0), text, font=f, fill=255)
            mask = self._masks[key] = np.asarray(img, np.float32) / 255
        return mask

    def _text(self, text, kind, x, y, colour, alpha, clip_right) -> None:
        """One line of text in a row 22 px high whose top is y, cut off at clip_right."""
        if not text or alpha < 0.01:
            return
        mask = self._mask(text, kind)
        px, py = self._px(x) - 1, self._px(y + 11) - mask.shape[0] // 2
        room = self._px(clip_right) - px
        if room > 0:
            self._over(colour, mask[:, :room] * alpha, px, py)

    def _icon(self, name, cx, cy, colour, alpha, scale: float = 1.0) -> None:
        mask = self._mask(ICONS[name], "icon", scale)
        rows, cols = np.nonzero(mask.max(axis=1) > 0.1)[0], np.nonzero(mask.max(axis=0) > 0.1)[0]
        glyph = mask[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]  # the drawn part only, so it centres truly
        self._over(colour, glyph * alpha, self._px(cx) - glyph.shape[1] // 2, self._px(cy) - glyph.shape[0] // 2)


# --- pictures for tests and the README ------------------------------------------------------
def straight_rgba(frame: np.ndarray) -> Image.Image:
    """A frame (premultiplied BGRA) as an ordinary see-through picture."""
    bgra = frame.astype(np.float32)
    alpha = bgra[..., 3:4]
    rgb = np.where(alpha > 0, bgra[..., 2::-1] * 255 / np.maximum(alpha, 1), 0)
    return Image.fromarray(np.concatenate([np.clip(rgb + 0.5, 0, 255), alpha], axis=2).astype(np.uint8), "RGBA")


def look_for(card: Card | None, mode: str, **extra) -> Look:
    """The overlay at rest showing this card: every spring already at its target."""
    s = shape_for(card)
    radius = R_IDLE if card is None else R_HOVER if card.kind == "controls" else R_ACTIVE
    return Look(radius=radius, dial_x=s.dial_x, left=s.left, right=s.right, height=s.height,
                appear=1.0 if card else 0.0, card=card, tone=TONES[mode], **extra)


def render_preview(mode: str, card: Card | None, *, k: float = 1.0, level: float = 0.6, steps: int = 0,
                   ring: float = 0.0, boot: float | None = None, **extra) -> Image.Image:
    """One still picture of the overlay, with no window: for tests, the README and trying out changes."""
    dial = Dial()
    for i in range(60):  # let the bars and lights reach a typical moment
        wave = level * (0.45 + 0.55 * abs(math.sin(i * 0.9) * math.sin(i * 0.23 + 1)))
        dial.advance(1 / 30, wave, steps)
    return straight_rgba(Renderer(k).frame(dial, look_for(card, mode, **extra), ring, boot))
