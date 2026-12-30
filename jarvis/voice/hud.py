"""
hud.py: how Jarvis looks on screen. Pure drawing: no windows, no threads.
(indicator.py owns the window and calls this.)

The look ("one quiet object", 2026-12-30). One near-black capsule at the top
of the screen that changes shape to fit what it has to say:

         (  --  )                      at rest: very small
    ( Talk   j   Type   * )            under the mouse: its controls
    ( |||||  open spotify       [ ] )  listening: your voice, and your words
    ( o  Searching the web 1.4s [ ] )  working: one line, finished steps below
    ( j  It is 24 degrees...     [] )  speaking / reply: opens into a card

The small glyph at the left (the "lead") is the only thing that says which
state this is:
  white bars     your voice, as the microphone hears it
  accent bars    Jarvis's voice while it speaks
  a turning arc  Jarvis is working
  the "j" mark   a reply, a question, the typing box
  red "!"        something went wrong
  grey square    stopped (two grey bars on the small capsule: listening is paused)
A fine ring shows time: how far through a spoken sentence Jarvis is, or how
long before a reply tucks away or the microphone closes. It goes round the
Stop or Copy button, or round the glyph when the card has neither.

Sizes here are in "logical" pixels: what they measure on a 100% screen. The
Renderer is told the screen's scale (1.5 on a 150% screen) and works each
pixel's position out in logical units, so everything grows with the scale and
no other line has to know about it.

How shapes are drawn: with "distance fields". For every pixel we work out how
far it is from the shape's edge (negative inside). Turning that distance into
coverage between 0 and 1 gives smooth edges for free. The corners are
"continuous": they bend in gradually instead of starting abruptly the way a
circle's arc does (see _box).
"""

import functools
import math
import os
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageDraw

from jarvis.voice import style

TAU = 2 * math.pi

# --- geometry (logical pixels) ---------------------------------------------------
CW, CH = 640, 450            # the window; everything outside the capsule and its shadow is see-through
CX, CY = CW / 2, 56.0        # where the middle of the capsule's first row sits
ROW = 44.0                   # height of a capsule with one line in it
REST_W, REST_H = 44.0, 14.0  # the small capsule that waits
CORNER = 24.0                # the largest corner radius (a one-line capsule is simply round-ended)
LEAD_X = 24.0                # from the left edge to the middle of the lead glyph
TEXT_X = 48.0                # from the left edge to the words
RIGHT_ROOM = 44.0            # room at the right end for the round Stop / Copy button
PAD_R = 20.0                 # right padding when there is no button there
PAD_Y = 12.0                 # above the first row of words and below the last
INSET = 8.0                  # buttons sit this far inside the edge, so their curve matches the capsule's
TITLE_H, BODY_H, STEP_H = 20.0, 21.0, 19.0  # row heights
BUTTON_H, BUTTON_GAP = 32.0, 10.0           # the row of buttons (Yes, No, Try again...)
ACTION_R = 14.0              # the round button at the right end (Stop, Copy, Send)
MAX_LINES = 10               # reply lines shown at once; the rest scrolls
MAX_STEPS = 4                # finished steps listed at once (the newest)
WIDTHS = (220.0, 320.0, 440.0, 560.0)       # a capsule with words only ever has one of these widths
INPUT_W = 520.0
ORB_R = 17.0                 # how close to the lead glyph a click counts as "talk"
SHADOW_SIDE, SHADOW_TOP, SHADOW_BOTTOM = 30.0, 22.0, 40.0  # how far the shadow reaches past the capsule


# --- text ------------------------------------------------------------------------
# name: (size in logical pixels, weight). Three steps of hierarchy: title,
# body (what you read) and small (the quiet rest).
_TYPE = {"title": (14, 600), "body": (15, 400), "small": (12.5, 400), "timer": (12.5, 400),
         "button": (13, 600), "key": (12, 400)}


@functools.lru_cache(maxsize=None)
def font(kind: str, k: float = 1.0):
    """The lettering for one kind of text at screen scale k (see style.font)."""
    if kind == "icon":
        new = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts", "SegoeIcons.ttf")
        from PIL import ImageFont

        # Windows 10 has no Segoe Fluent Icons, so it gets the older set.
        return ImageFont.truetype(new if os.path.exists(new) else new.replace("SegoeIcons", "segmdl2"), 15 * k)
    if kind not in _TYPE:
        raise ValueError(f"no such lettering: {kind}")
    size, weight = _TYPE[kind]
    return style.font(size * k, weight)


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


def _digit_cell(f) -> float:
    return max(f.getlength(d) for d in "0123456789")


def _advance(f, char: str, cell: float) -> float:
    return cell if char.isdigit() else f.getlength(char)


@functools.lru_cache(maxsize=2048)
def width_of(text: str, kind: str) -> float:
    """How wide the text is, in logical pixels."""
    f = font(kind, _measure_at)
    if kind == "timer":  # "tabular figures": every digit takes the same room, so a ticking clock stays still
        cell = _digit_cell(f)
        return sum(_advance(f, c, cell) for c in text) / _measure_at
    return f.getlength(text) / _measure_at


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


# --- what the capsule says ----------------------------------------------------------
@dataclass(frozen=True)
class Notice:
    """Something Jarvis must tell you outside a reply: an error, "listening is paused"..."""
    title: str
    why: str = ""
    bad: bool = True                  # a red "!" (an error) or the normal mark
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
    What the capsule shows. kind:
      "status"   words: what Jarvis heard, is doing or answers
      "controls" the buttons of the resting capsule: Talk, Type, Settings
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
TEXT_MAX = WIDTHS[-1] - TEXT_X - RIGHT_ROOM - 4  # the widest a line can be (about 70 characters)


def layout_card(snap: Snapshot, now: float) -> Card | None:
    """
    The capsule's content for this moment, or None for none (the small capsule).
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
        why = "" if why.lower() == "stopped" else why[:1].upper() + why[1:]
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
    return max(72.0, width_of(BUTTON_WORDS[name], "button") + 32)


def content_height(card: Card) -> float:
    """The height of the words in the capsule (no padding, no buttons)."""
    h = TITLE_H if card.title else 0.0
    if card.title and (card.steps or card.lines):
        h += 2
    h += len(card.steps) * STEP_H + visible_lines(card) * BODY_H
    if card.foot:
        h += STEP_H + 2
    return h


def _card_height(card: Card) -> float:
    below = BUTTON_GAP + BUTTON_H + INSET if card.buttons else PAD_Y
    return max(ROW, PAD_Y + content_height(card) + below)


@dataclass(frozen=True)
class Shape:
    """Where the capsule should be for a card, relative to the anchor. lead: where its glyph sits."""
    lead: float
    left: float
    right: float
    height: float


CLOSED = Shape(0.0, -REST_W / 2, REST_W / 2, REST_H)


def _segment_width(word: str, key: str) -> float:
    """A Talk or Type button: icon, word and, quietly, the key that does the same."""
    return 14 + 8 + 8 + width_of(word, "title") + (8 + width_of(key, "key") if key else 0) + 14


def shape_for(card: Card | None, at_least: float = 0.0) -> Shape:
    """
    The capsule's shape for a card, centred on the spot where it rests. Widths
    come from a short list (WIDTHS): a capsule that hugged its text exactly
    would twitch with every word of a live reply. at_least: don't get narrower
    than this.
    """
    if card is None:
        return CLOSED
    if card.kind == "controls":  # the mark stays where the small capsule was; buttons come out on both sides
        return Shape(0.0, -(ORB_R + _segment_width("Talk", card.keys[0]) + 6),
                     ORB_R + _segment_width("Type", card.keys[1]) + 4 + 32 + 6, ROW)
    if card.kind == "input":
        rows = max(1, min(4, len(input_spans(card))))
        w = INPUT_W
        return Shape(LEAD_X - w / 2, -w / 2, w / 2, ROW + (rows - 1) * BODY_H)
    title = width_of(card.title, "title") + (width_of(card.timer, "timer") + 10 if card.timer else 0)
    steps = [width_of(what, "small") + 58 for what, _ in card.steps]
    lines = [width_of(line, "body") for line in card.lines]
    buttons = sum(_button_width(b) + 6 for b in card.buttons)
    widest = max([title, buttons, width_of(card.foot, "small"), *steps, *lines])
    need = TEXT_X + widest + (RIGHT_ROOM if card.stop or card.copy else PAD_R) + 2
    w = max(next((w for w in WIDTHS if w >= need), WIDTHS[-1]), at_least)
    return Shape(LEAD_X - w / 2, -w / 2, w / 2, _card_height(card))


def input_spans(card: Card) -> tuple[tuple[int, int], ...]:
    """The typed text's lines, as positions in it."""
    room = INPUT_W - TEXT_X - RIGHT_ROOM - 8
    return wrap_spans(card.text, "body", room) or ((0, 0),)


# --- one frame's settings ---------------------------------------------------------------
@dataclass
class Look:
    """Everything one frame shows, after the springs have moved. Positions are relative to the anchor."""
    lead: float = 0.0                # the lead glyph's middle
    left: float = -REST_W / 2
    right: float = REST_W / 2
    height: float = REST_H
    presence: float = 1.0            # 0 = nothing on screen at all, 1 = there
    appear: float = 0.0              # 0 = the words are hidden, 1 = shown
    card: Card | None = None
    old_card: Card | None = None     # the content it is fading from
    fade: float = 1.0                # 0..1 through that fade
    hover: str | None = None         # what the mouse is on (see element_at)
    pressed: str | None = None       # what the mouse button is held down on
    caret_on: bool = True
    scroll: float = 0.0              # how far a long reply is scrolled down
    up: bool = False                 # the capsule grows upwards (it was dragged to the lower half)
    tone: np.ndarray = field(default_factory=lambda: TONES["idle"])

    @property
    def cy(self) -> float:
        return CH - CY if self.up else CY


def plate_box(look: Look) -> tuple[float, float, float, float]:
    """The capsule's (left, top, right, bottom) in the window, where it is now."""
    if look.up:  # the bottom edge stays put and it grows upwards
        bottom = look.cy + ROW / 2
        return CX + look.left, bottom - look.height, CX + look.right, bottom
    top = look.cy - ROW / 2  # the top edge stays put and it grows downwards
    return CX + look.left, top, CX + look.right, top + look.height


def lead_point(look: Look) -> tuple[float, float]:
    """The middle of the lead glyph: in the first row, or the middle of the small capsule."""
    _, top, _, _ = plate_box(look)
    return CX + look.lead, top + min(look.height, ROW) / 2


Region = tuple[str, float, float, float, float]  # name, left, top, right, bottom


def regions(look: Look, card: Card) -> list[Region]:
    """
    Every button of this card and where it is. Both the drawing and the mouse
    use this one list, so what you see and what you can click never disagree.
    """
    left, top, right, bottom = plate_box(look)
    if card.kind == "controls":
        mid = CX + look.lead
        talk = mid - ORB_R - _segment_width("Talk", card.keys[0])
        type_end = mid + ORB_R + _segment_width("Type", card.keys[1])
        return [("mic", talk, top + 6, mid - ORB_R, bottom - 6),
                ("keys", mid + ORB_R, top + 6, type_end, bottom - 6),
                ("gear", type_end + 4, top + 6, type_end + 36, bottom - 6)]
    if card.kind == "input":
        if not card.text.strip():
            return []
        x, y = right - INSET - ACTION_R, bottom - ROW / 2
        return [("send", x - ACTION_R, y - ACTION_R, x + ACTION_R, y + ACTION_R)]
    found: list[Region] = []
    if card.stop or card.copy:
        x, y = right - INSET - ACTION_R, top + ROW / 2
        found.append(("stop" if card.stop else "copy", x - ACTION_R, y - ACTION_R, x + ACTION_R, y + ACTION_R))
    # Buttons line up from the right, the likely next step outermost.
    x = right - INSET - 2
    y = bottom - INSET - BUTTON_H
    for name in card.buttons:
        w = _button_width(name)
        found.append((name, x - w, y, x, y + BUTTON_H))
        x -= w + 6
    return found


def element_at(look: Look | None, x: float, y: float) -> str | None:
    """
    What is at this point of the window (logical pixels): a button's name,
    "orb" (the lead glyph, or the whole small capsule: clicking it talks),
    "pill" (the rest of the capsule) or None (see-through).
    """
    if look is None or look.presence < 0.5:
        return None
    left, top, right, bottom = plate_box(look)
    if look.card is None or look.appear < 0.5:
        # The small capsule is a small target, so the area that counts is a little bigger.
        return "orb" if left - 6 <= x <= right + 6 and top - 6 <= y <= bottom + 6 else None
    lx, ly = lead_point(look)
    if look.card.kind != "input" and math.hypot(x - lx, y - ly) <= ORB_R:
        return "orb"
    for name, x0, y0, x1, y1 in regions(look, look.card):
        if x0 - 2 <= x <= x1 + 2 and y0 - 2 <= y <= y1 + 2:
            return name
    return "pill" if left <= x <= right and top <= y <= bottom else None


# --- the lead glyph ----------------------------------------------------------------------
# A state's look as one row of numbers, so one glyph cross-fades into the next:
# colour (3), then how much of the mark, the bars, the arc, the "!", the square.
def _tone(rgb, mark=0.0, bars=0.0, spin=0.0, alert=0.0, halt=0.0) -> np.ndarray:
    return np.array([*np.array(rgb) / 255, mark, bars, spin, alert, halt], np.float32)


TONES = {
    "idle":      _tone(style.TEXT, mark=1),
    "listening": _tone(style.YOU, bars=1),
    "thinking":  _tone(style.ACCENT, spin=1),
    "speaking":  _tone(style.ACCENT, bars=1),
    "replying":  _tone(style.TEXT, mark=1),
    "error":     _tone(style.RED, alert=1),
    "stopped":   _tone(style.GREY, halt=1),
}
BARS = 7                                                             # voice bars, newest in the middle
_BAR_REACH = np.array([0.42, 0.68, 0.88, 1.0, 0.88, 0.68, 0.42], np.float32)  # the outer ones reach less far
_BAR_AGE = np.abs(np.arange(BARS) - BARS // 2)                       # how old a loudness each bar shows
_BAR_W, _BAR_PITCH, _BAR_MIN, _BAR_GROW = 2.5, 4.5, 3.0, 17.0
LEAD_W, LEAD_H = 36.0, 26.0  # the little patch the glyph is drawn in


@dataclass
class Meter:
    """The lead glyph's moving parts, fed by indicator.py each frame."""
    level: float = 0.0                       # loudness now, smoothed (0..1)
    history: np.ndarray = field(default_factory=lambda: np.zeros(BARS // 2 + 1, np.float32))  # newest first
    bars: np.ndarray = field(default_factory=lambda: np.zeros(BARS, np.float32))  # each bar's height now, 0..1
    turn: float = 0.0                        # where the working arc is (turns)
    _since_bar: float = 0.0

    def advance(self, dt: float, level: float, moving: bool = True) -> None:
        dt = min(dt, 0.25)  # after a stall, don't jump
        tau = 0.04 if level > self.level else 0.14  # rise fast, fall slower, like a meter needle
        self.level += (level - self.level) * (1 - math.exp(-dt / tau))
        # A short history of loudness: a new value about 30 times a second.
        # The middle bar shows it first and it travels outwards.
        self._since_bar += dt
        while self._since_bar > 0.033:
            self._since_bar -= 0.033
            self.history = np.concatenate(([self.level], self.history[:-1])).astype(np.float32)
        target = self.history[_BAR_AGE] * _BAR_REACH
        self.bars += (target - self.bars) * (1 - math.exp(-dt / 0.05))  # no bar ever jumps
        if moving:
            self.turn = (self.turn + 0.9 * dt) % 1.0

    def bar_heights(self) -> np.ndarray:
        return _BAR_MIN + self.bars * _BAR_GROW


@functools.lru_cache(maxsize=8)
def _glyph(k: float) -> np.ndarray:
    """The "j" at the size it has in the lead slot, as coverage 0..1."""
    return np.asarray(style.glyph(int(round(27 * k))), np.float32) / 255


def paint_lead(xs: np.ndarray, ys: np.ndarray, k: float, meter: Meter, tone: np.ndarray,
               opened: float = 1.0, boot: float | None = None) -> np.ndarray:
    """
    The glyph as a premultiplied H x W x 4 picture (0..1, red first).
    xs, ys: each pixel's offset from the glyph's middle, in logical pixels
    (xs is one row, ys one column). opened: 0 = the small capsule, which shows
    only a short line; 1 = an open one. boot: 0..1 while Jarvis starts up.
    """
    h, w = ys.shape[0], xs.shape[1]
    out = np.zeros((h, w, 4), np.float32)
    colour = tone[:3]
    mark, bars, spin, alert, halt = (float(v) for v in tone[3:8])

    def lay(cover: np.ndarray, rgb, alpha: float) -> None:
        if alpha <= 0.004:
            return
        a = (cover * alpha)[..., None]
        out[...] = out * (1 - a) + np.concatenate([np.asarray(rgb, np.float32), [1.0]]).astype(np.float32) * a

    def cover(distance: np.ndarray) -> np.ndarray:
        return np.clip(0.5 - distance * k, 0.0, 1.0)

    closed = 1 - opened
    if closed > 0.01:
        if boot is not None:  # starting up: a short line that fills
            lay(cover(_box(xs, ys, -14, -1.5, 14, 1.5, 1.5)), (1, 1, 1), 0.18 * closed)
            done = -14 + 28 * min(max(boot, 0.0), 1.0)
            lay(cover(_box(xs, ys, -14, -1.5, max(done, -11), 1.5, 1.5)), (1, 1, 1), 0.85 * closed)
        elif halt > 0.5:  # listening is paused: two short bars
            for x in (-3.0, 3.0):
                lay(cover(_box(xs, ys, x - 1.2, -3.5, x + 1.2, 3.5, 1.2)), colour, closed)
        else:
            lay(cover(_box(xs, ys, -8, -1.5, 8, 1.5, 1.5)), (1, 1, 1), 0.34 * closed)

    if mark * opened > 0.01:
        glyph = _glyph(k)
        # Put the glyph's picture in the middle of the patch.
        gx = int(round(-float(xs[0, 0]) * k - glyph.shape[1] / 2))
        gy = int(round(-float(ys[0, 0]) * k - glyph.shape[0] / 2))
        x0, y0, x1, y1 = max(gx, 0), max(gy, 0), min(gx + glyph.shape[1], w), min(gy + glyph.shape[0], h)
        placed = np.zeros((h, w), np.float32)
        if x1 > x0 and y1 > y0:
            placed[y0:y1, x0:x1] = glyph[y0 - gy:y1 - gy, x0 - gx:x1 - gx]
        lay(placed, _COLOURS["jarvis"] if mark > 0.99 else colour, mark * opened)

    if bars * opened > 0.01:
        total = np.zeros((h, w), np.float32)
        for i, height in enumerate(meter.bar_heights()):
            x = (i - BARS // 2) * _BAR_PITCH
            total = np.maximum(total, cover(_box(xs, ys, x - _BAR_W / 2, -height / 2, x + _BAR_W / 2, height / 2,
                                                 _BAR_W / 2)))
        lay(total, colour, bars * opened)

    if spin * opened > 0.01:  # a fine arc going round, over a faint full circle
        dist = np.hypot(xs, ys)
        ring = np.clip((1.1 - np.abs(dist - 8.5)) * k + 0.5, 0.0, 1.0)
        behind = (meter.turn - np.arctan2(xs, -ys) / TAU) % 1.0  # how far behind the arc's head a pixel is
        lay(ring, colour, 0.18 * spin * opened)
        lay(ring * np.clip(1.0 - behind * 1.5, 0.0, 1.0), colour, spin * opened)

    if alert * opened > 0.01:  # a red disc with a "!" cut out of it
        disc = cover(np.hypot(xs, ys) - 9.0)
        cut = np.maximum(cover(_box(xs, ys, -1.2, -5.2, 1.2, 1.4, 1.2)), cover(np.hypot(xs, ys - 4.6) - 1.4))
        lay(disc * (1 - cut), colour, alert * opened)

    if halt * opened > 0.01:  # stopped: a ring with a square in it
        lay(np.clip((0.9 - np.abs(np.hypot(xs, ys) - 9.0)) * k + 0.5, 0.0, 1.0), colour, halt * opened)
        lay(cover(_box(xs, ys, -3.5, -3.5, 3.5, 3.5, 1.5)), colour, halt * opened)
    return out


# --- the capsule ---------------------------------------------------------------------------
def _rgb(rgb) -> np.ndarray:
    return np.array(rgb, np.float32) / 255


_COLOURS = {"jarvis": _rgb(style.TEXT), "you": _rgb(style.YOU), "muted": _rgb(style.MUTED),
            "accent": _rgb(style.ACCENT), "ink": _rgb(style.INK), "raised": _rgb(style.INK_2),
            "hover": _rgb(style.INK_HOVER), "select": _rgb(style.ACCENT_DIM), "white": _rgb((255, 255, 255))}


def _corner(r: float, hw: float, hh: float) -> tuple[float, float]:
    """
    The "continuous" corner that looks like radius r: (how far from the edge
    it starts bending, the exponent of its curve). A circle has exponent 2 and
    starts bending abruptly at r. Starting 28% earlier with a slightly higher
    exponent removes that jolt while passing through the same diagonal point.
    A capsule has no room to start earlier, so it stays a circle.
    """
    reach = min(r * 1.28, hw, hh)
    r = min(r, reach)
    if r <= 0:
        return reach, 2.0
    return reach, -math.log(2) / math.log(1 - 0.2929 * r / reach)


def _box(xs, ys, x0: float, y0: float, x1: float, y1: float, r: float, smooth: bool = False) -> np.ndarray:
    """Distance from the edge of a rounded rectangle (negative inside). smooth: continuous corners."""
    hw, hh = max((x1 - x0) / 2, 0.01), max((y1 - y0) / 2, 0.01)
    reach, n = _corner(r, hw, hh) if smooth else (min(r, hw, hh), 2.0)
    qx = np.abs(xs - (x0 + x1) / 2) - (hw - reach)
    qy = np.abs(ys - (y0 + y1) / 2) - (hh - reach)
    px, py = np.maximum(qx, 0), np.maximum(qy, 0)
    out = np.hypot(px, py) if n < 2.001 else (px ** n + py ** n) ** (1 / n)
    return out + np.minimum(np.maximum(qx, qy), 0) - reach


def _union(a: tuple | None, b: tuple | None) -> tuple | None:
    """The smallest rectangle holding both (either may be None)."""
    if a is None or b is None:
        return a or b
    return min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])


class Renderer:
    """
    Builds frames as the bytes Windows draws: blue, green, red, alpha (uint8),
    each colour already multiplied by its opacity.

    Three layers, so little is redone per frame:
      surface  the capsule's body and shadow. Redrawn only while its shape changes.
      base     surface + words. Redrawn when the words change (or the timer ticks).
      moving   the lead glyph and the time ring, laid on top of the base.

    After each call, `dirty` is the rectangle of pixels (left, top, right,
    bottom) that changed, or None if the frame is identical to the last one.
    indicator.py hands only that rectangle to Windows, or nothing at all.

    Why the surface is stored "squeezed": everything about the capsule happens
    near its corners. Every column in the long straight middle is identical,
    and so is every row, so only the corner areas are worked out plus one
    column and one row that stand for all the rest. A tall card costs the same
    to draw as a small one.
    """

    def __init__(self, k: float = 1.0) -> None:
        self.k = k
        set_scale(k)
        self.w, self.h = round(CW * k), round(CH * k)
        # Each pixel's position in logical pixels: this is where the scale goes in.
        self._xs = ((np.arange(self.w, dtype=np.float32) + 0.5) / k)[None, :]
        self._ys = ((np.arange(self.h, dtype=np.float32) + 0.5) / k)[:, None]
        self._surface = np.zeros((1, 1, 4), np.uint8)       # the squeezed surface...
        self._cover = np.zeros((1, 1), np.float32)          # ...how solid it is (words stay inside it)...
        self._column = np.zeros(1, np.intp)                 # ...which stored column each real column shows...
        self._row = np.zeros(1, np.intp)                    # ...and which stored row each real row shows
        self._surface_key: tuple | None = None
        self._area = (0, 0, 1, 1)
        self._base = np.zeros((self.h, self.w, 4), np.uint8)
        self._base_key: tuple | None = None
        self._base_area: tuple | None = None
        self._out = np.zeros((self.h, self.w, 4), np.uint8)  # one buffer, reused: no new 1 MB array per frame
        self._moving_key: tuple | None = None
        self._moving_area: tuple | None = None
        self._masks: dict[tuple, np.ndarray] = {}
        self.dirty: tuple[int, int, int, int] | None = None

    # -- layers --
    def frame(self, meter: Meter, look: Look, ring: float = 0.0, boot: float | None = None) -> np.ndarray:
        """One frame, H x W x 4 uint8 BGRA. The array is reused: show or copy it before the next call."""
        left, top, right, bottom = plate_box(look)
        surface_key = (round(left * self.k * 2), round(top * self.k * 2), round(right * self.k * 2),
                       round(bottom * self.k * 2), round(look.presence, 2))
        if surface_key != self._surface_key:
            self._draw_surface(look)
            self._surface_key = surface_key
        live = (look.card.timer, look.card.caret, look.caret_on) if look.card else None
        base_key = (surface_key, look.card.key() if look.card else None, live,
                    look.old_card.key() if look.old_card else None, round(look.fade, 2), round(look.appear, 2),
                    look.hover, look.pressed, round(look.scroll, 1))
        changed = None
        if base_key != self._base_key:
            old = self._base_area
            self._draw_base(look)
            self._base_key = base_key
            changed = _union(old, self._base_area)
            self._copy(changed)
            self._moving_key = self._moving_area = None  # the copy wiped the moving parts

        # The moving parts: only redrawn if they would look different.
        lx, ly = lead_point(look)
        opened = min(1.0, max(0.0, (look.height - REST_H) / (ROW - REST_H)))
        clock = self._ring(look, ring) if opened > 0.95 and look.appear > 0.5 else None
        weights = tuple(np.round(look.tone, 2).tolist())
        moving_key = (round(lx * self.k * 2), round(ly * self.k * 2), round(opened, 2), weights,
                      tuple(np.round(meter.bar_heights() * self.k).tolist()) if weights[4] else None,
                      round(meter.turn, 3) if weights[5] else None,
                      None if clock is None else (round(clock[0] * self.k), round(clock[1] * self.k), clock[2],
                                                  round(clock[3] * TAU * clock[2] * self.k), clock[4]),
                      None if boot is None else round(boot, 2), round(look.presence, 2))
        if moving_key != self._moving_key:
            old = self._moving_area
            self._copy(old)  # take the old moving parts off again
            self._moving_area = self._lay_lead(meter, look, lx, ly, opened, boot)
            if clock is not None:
                self._moving_area = _union(self._moving_area, self._lay_ring(clock, look.presence))
            self._moving_key = moving_key
            changed = _union(changed, _union(old, self._moving_area))
        self.dirty = changed
        return self._out

    def _copy(self, area: tuple | None) -> None:
        if area is not None:
            x0, y0, x1, y1 = area
            self._out[y0:y1, x0:x1] = self._base[y0:y1, x0:x1]

    def _px(self, v: float) -> int:
        return int(round(v * self.k))

    def _draw_surface(self, look: Look) -> None:
        """The dark body: a capsule with a lit hairline edge over a soft two-layer shadow."""
        k = self.k
        left, top, right, bottom = plate_box(look)
        x0 = max(0, self._px(left - SHADOW_SIDE))
        x1 = min(self.w, self._px(right + SHADOW_SIDE))
        y0 = max(0, self._px(top - SHADOW_TOP))
        y1 = min(self.h, self._px(bottom + SHADOW_BOTTOM))
        xs, ys = self._xs[0, x0:x1], self._ys[y0:y1, 0]

        def squeeze(at: np.ndarray, start: float, end: float, before: float, after: float):
            """Keep the positions near the two ends; all between them look like the first of those."""
            busy = (at < start + before) | (at > end - after)
            plain = np.nonzero(~busy)[0]
            if len(plain):
                busy[plain[0]] = True
            index = np.cumsum(busy) - 1
            if len(plain):
                index[~busy] = index[plain[0]]
            return at[busy], index

        corner = CORNER * 1.28
        sx, self._column = squeeze(xs, left, right, corner + 3, corner + 3)
        # Downwards the shadow is shifted by up to 9 px, so the top band is deeper.
        sy, self._row = squeeze(ys, top, bottom, corner + 14, corner + 3)
        xs, ys = sx[None, :], sy[:, None]

        radius = min(CORNER, (bottom - top) / 2, (right - left) / 2)
        d = _box(xs, ys, left, top, right, bottom, radius, smooth=True)
        cover = np.clip(0.5 - d * k, 0.0, 1.0)
        # The hairline: a 1 px light inside the edge, brightest along the top,
        # as if lit from above. It is what separates the capsule from a black desktop.
        edge = np.clip(1.0 - np.abs(d + 0.55) * min(k, 1.6), 0.0, 1.0)
        light = edge * (0.075 + 0.125 * np.clip(1 - (ys - top) / 22.0, 0, 1))
        alpha = cover * 0.975
        # Two shadows: a tight one that defines the edge and a wide soft one
        # that lifts the capsule off the page. Smaller when the capsule is small.
        size = min(1.0, (bottom - top) / ROW)

        def shadow(shift: float, soft: float, strength: float) -> np.ndarray:
            far = _box(xs, ys, left, top + shift, right, bottom + shift, radius, smooth=True)
            return strength * np.exp(-(np.maximum(far + soft * 0.6, 0) / soft) ** 2)

        shade = 1 - (1 - shadow(1.5, 4.0, 0.20)) * (1 - shadow(3 + 6 * size, 7 + 9 * size, 0.24))
        shade = shade * (1 - cover)

        out = np.empty((*d.shape, 4), np.uint8)
        fade = look.presence
        for c in range(3):  # one colour channel at a time: numpy is much faster on plain 2-D arrays
            body = style.INK[c] / 255 + (1 - style.INK[c] / 255) * light
            out[..., 2 - c] = body * alpha * fade * 255 + 0.5  # 2 - c: Windows wants blue first
        out[..., 3] = (alpha + shade * (1 - alpha)) * fade * 255 + 0.5
        self._surface, self._area, self._cover = out, (x0, y0, x1, y1), cover

    def _draw_base(self, look: Look) -> None:
        x0, y0, x1, y1 = self._area
        if self._base_area is not None:
            bx0, by0, bx1, by1 = self._base_area
            self._base[by0:by1, bx0:bx1] = 0  # wipe what the last base covered
        # Un-squeeze the surface. Seen as one 32-bit number, a pixel (4 bytes)
        # is copied in one go, which is about 5 times faster.
        small = self._surface.view(np.uint32)[..., 0]
        self._base.view(np.uint32)[..., 0][y0:y1, x0:x1] = np.take(np.take(small, self._row, axis=0),
                                                                   self._column, axis=1)
        self._base_area = self._area
        words = min(1.0, max(0.0, (look.appear - 0.35) / 0.65)) * look.presence  # it opens first, then the words
        if look.old_card is not None and look.fade < 1.0:
            # Old words out, then new words in, so two texts never lie on each other.
            pairs = ((look.old_card, max(0.0, 1 - 2 * look.fade)), (look.card, max(0.0, 2 * look.fade - 1)))
        else:
            pairs = ((look.card, 1.0),)
        for card, weight in pairs:
            if card is not None and weight * words > 0.01:
                self._words(card, look, weight * words)

    def _lay_over(self, picture: np.ndarray, x0: int, y0: int) -> tuple | None:
        """Lay a premultiplied picture (0..1, red first) on the output at pixel (x0, y0)."""
        h, w = picture.shape[:2]
        ax0, ay0, ax1, ay1 = max(x0, 0), max(y0, 0), min(x0 + w, self.w), min(y0 + h, self.h)
        if ax1 <= ax0 or ay1 <= ay0:
            return None
        picture = picture[ay0 - y0:ay1 - y0, ax0 - x0:ax1 - x0]
        view = self._out[ay0:ay1, ax0:ax1]
        merged = picture[..., [2, 1, 0, 3]] * 255 + view * (1 - picture[..., 3:4])
        view[...] = np.clip(merged + 0.5, 0, 255).astype(np.uint8)
        return ax0, ay0, ax1, ay1

    def _lay_lead(self, meter: Meter, look: Look, lx: float, ly: float, opened: float, boot: float | None):
        x0, y0 = int((lx - LEAD_W / 2) * self.k), int((ly - LEAD_H / 2) * self.k)
        x1, y1 = int((lx + LEAD_W / 2) * self.k) + 1, int((ly + LEAD_H / 2) * self.k) + 1
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, self.w), min(y1, self.h)
        picture = paint_lead(self._xs[:, x0:x1] - lx, self._ys[y0:y1] - ly, self.k, meter, look.tone, opened, boot)
        return self._lay_over(picture * look.presence, x0, y0)

    def _ring(self, look: Look, ring: float) -> tuple[float, float, float, float, bool] | None:
        """(centre x, centre y, radius, how much is lit, is Jarvis speaking), or None for no ring."""
        card = look.card
        if not 0.004 < ring < 0.995 or card is None or card.kind != "status":
            return None
        speaking = bool(look.tone[4] > 0.5 and look.tone[0] < 0.6)  # accent bars: Jarvis's own voice
        for name, x0, y0, x1, y1 in regions(look, card):
            if name in ("stop", "copy"):
                return (x0 + x1) / 2, (y0 + y1) / 2, ACTION_R - 0.9, ring, speaking
        return (*lead_point(look), 13.0, ring, speaking)

    def _lay_ring(self, clock: tuple[float, float, float, float, bool], presence: float):
        cx, cy, radius, part, speaking = clock
        x0, y0 = int((cx - radius - 2) * self.k), int((cy - radius - 2) * self.k)
        x1, y1 = int((cx + radius + 2) * self.k) + 1, int((cy + radius + 2) * self.k) + 1
        dx, dy = self._xs[:, x0:x1] - cx, self._ys[y0:y1] - cy
        dist = np.hypot(dx, dy)
        turn = (np.arctan2(dx, -dy) / TAU) % 1.0  # 0 at 12 o'clock, going clockwise
        cover = (np.clip((0.85 - np.abs(dist - radius)) * self.k + 0.5, 0, 1)
                 * np.clip((part - turn) * TAU * radius * self.k + 0.5, 0, 1))
        a = cover * (1.0 if speaking else 0.6) * presence
        rgb = _COLOURS["accent" if speaking else "white"]
        picture = np.concatenate([rgb * a[..., None], a[..., None]], axis=2)
        return self._lay_over(picture, x0, y0)

    # -- words and buttons. Positions are logical, in window coordinates. --
    def _words(self, card: Card, look: Look, alpha: float) -> None:
        if card.kind == "controls":
            return self._controls(card, look, alpha)
        if card.kind == "input":
            return self._input(card, look, alpha)
        left, top, right, _ = plate_box(look)
        x = left + TEXT_X
        room = right - (RIGHT_ROOM if card.stop or card.copy else PAD_R - 4)
        # One line of words sits exactly in the middle of the row.
        alone = content_height(card) <= BODY_H and not card.buttons
        y = top + ((ROW - content_height(card)) / 2 if alone else PAD_Y)
        if card.title:
            self._text(card.title, "title", x, y + TITLE_H / 2, _COLOURS["jarvis"], alpha, room)
            if card.timer:
                tx = x + width_of(card.title, "title") + 10
                self._text(card.timer, "timer", tx, y + TITLE_H / 2 + 0.5, _COLOURS["muted"], alpha, room)
            y += TITLE_H + (2 if card.steps or card.lines else 0)
        for what, seconds in card.steps:
            mid = y + STEP_H / 2
            self._icon("done", x + 5, mid, _COLOURS["muted"], alpha * 0.9, scale=0.66)
            self._text(what, "small", x + 16, mid, _COLOURS["muted"], alpha, room)
            took = f"{seconds:.1f}s"
            self._text(took, "timer", x + 16 + width_of(what, "small") + 8, mid, _COLOURS["muted"], alpha * 0.55, room)
            y += STEP_H
        if card.lines:
            self._lines(card, look, x, y, room, alpha)
            y += visible_lines(card) * BODY_H
        if card.foot:
            self._text(card.foot, "small", x, y + 2 + STEP_H / 2, _COLOURS["muted"], alpha, room)
        for name, bx0, by0, bx1, by1 in regions(look, card):
            hot, down = look.hover == name, look.pressed == name
            cx, cy = (bx0 + bx1) / 2, (by0 + by1) / 2
            if name == "stop":  # a quiet disc with a square in it
                fill = self._fill("raised", hot, down)
                self._shape(bx0, by0, bx1, by1, ACTION_R, fill, alpha)
                self._shape(cx - 4.5, cy - 4.5, cx + 4.5, cy + 4.5, 2.2, _COLOURS["jarvis"], alpha)
            elif name == "copy":
                if hot or down:
                    self._shape(bx0, by0, bx1, by1, ACTION_R, self._fill("raised", False, down), alpha)
                self._icon("done" if card.copied else "copy", cx, cy,
                           _COLOURS["jarvis" if hot or card.copied else "muted"], alpha, scale=0.95)
            else:
                # Filled with the accent only where pressing is always safe.
                # "Yes" may send or delete something, so it is only named in the
                # accent: easy to tell from "No", not inviting a careless click.
                safe = name in ("retry", "resume")
                fill = _COLOURS["accent"] if safe else self._fill("raised", hot, down)
                if safe and (hot or down):
                    fill = fill + (1 - fill) * (0.35 if down else 0.18)
                self._shape(bx0, by0, bx1, by1, BUTTON_H / 2, fill, alpha)
                ink = _COLOURS["ink" if safe else "accent" if name == "yes" else "jarvis"]
                self._text(BUTTON_WORDS[name], "button", cx - width_of(BUTTON_WORDS[name], "button") / 2, cy,
                           ink, alpha, bx1)

    def _fill(self, base: str, hot: bool, down: bool) -> np.ndarray:
        """A control's colour: at rest, under the mouse, and pressed (which answers at once, on the way down)."""
        if down:
            return _COLOURS["hover"] * 1.3
        return _COLOURS["hover" if hot else base]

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
            self._text(card.lines[i], "body", x, y + ly + BODY_H / 2, colour, alpha * keep, room)
        if limit:  # a thin bar that says how much there is and where you are
            _, top, right, bottom = plate_box(look)
            track_top, track_bottom = max(y, top + ROW), min(y + shown, bottom - 14)
            bar = max(24.0, (track_bottom - track_top) * shown / (len(card.lines) * BODY_H))
            by = track_top + (track_bottom - track_top - bar) * scroll / limit
            self._shape(right - 9, by, right - 6, by + bar, 1.5, _COLOURS["muted"], alpha * 0.45)

    def _controls(self, card: Card, look: Look, alpha: float) -> None:
        """The resting capsule's buttons, each with the key that does the same thing."""
        for (name, x0, y0, x1, y1), word, key in zip(regions(look, card), ("Talk", "Type", ""), (*card.keys, "")):
            hot, down = look.hover == name, look.pressed == name
            mid = (y0 + y1) / 2
            if hot or down:
                self._shape(x0, y0, x1, y1, (y1 - y0) / 2, self._fill("raised", False, down), alpha)
            if not word:
                self._icon(name, (x0 + x1) / 2, mid, _COLOURS["jarvis"], alpha)
                continue
            self._icon(name, x0 + 18, mid, _COLOURS["jarvis"], alpha)
            self._text(word, "title", x0 + 30, mid, _COLOURS["jarvis"], alpha, x1)
            if key:
                self._text(key, "key", x0 + 38 + width_of(word, "title"), mid + 0.5, _COLOURS["muted"], alpha, x1 + 4)

    def _input(self, card: Card, look: Look, alpha: float) -> None:
        left, top, right, _ = plate_box(look)
        x, y = left + TEXT_X, top + (ROW - BODY_H) / 2
        spans = input_spans(card)
        # Which line the caret is on: the last one that starts at or before it.
        at = max(i for i, (a, _) in enumerate(spans) if a <= card.caret or i == 0)
        first = max(0, min(at - 3, len(spans) - 4))  # show 4 lines at most, always with the caret's
        room = right - RIGHT_ROOM + 2
        if not card.text:
            self._text("Ask Jarvis", "body", x + 3, y + BODY_H / 2, _COLOURS["muted"], alpha, room)
        for row, (a, b) in enumerate(spans[first:first + 4]):
            ly = y + row * BODY_H
            if card.selected and card.selected[0] < b and card.selected[1] > a:
                s0, s1 = max(card.selected[0], a), min(card.selected[1], b)
                self._shape(x + width_of(card.text[a:s0], "body"), ly + 1,
                            x + width_of(card.text[a:s1], "body"), ly + BODY_H - 1, 4, _COLOURS["select"], alpha)
            self._text(card.text[a:b], "body", x, ly + BODY_H / 2, _COLOURS["you"], alpha, room)
        if look.caret_on:
            a, _ = spans[at]
            cx, cy = x + width_of(card.text[a:card.caret], "body") + 0.5, y + (at - first) * BODY_H
            self._shape(cx, cy + 2, cx + 1.8, cy + BODY_H - 2, 0.9, _COLOURS["accent"], alpha)
        for name, x0, y0, x1, y1 in regions(look, card):
            fill = _COLOURS["accent"]
            if look.hover == name or look.pressed == name:
                fill = fill + (1 - fill) * (0.35 if look.pressed == name else 0.18)
            self._shape(x0, y0, x1, y1, ACTION_R, fill, alpha)
            self._icon("send", (x0 + x1) / 2, (y0 + y1) / 2, _COLOURS["ink"], alpha, scale=0.9)

    # -- drawing tools --
    def _over(self, colour, cover, px: int, py: int) -> None:
        """Lay a colour, at the opacity in `cover`, on the base at window pixel (px, py), inside the capsule only."""
        ax0, ay0, ax1, ay1 = self._area
        h, w = cover.shape
        x0, y0, x1, y1 = max(px, ax0), max(py, ay0), min(px + w, ax1), min(py + h, ay1)
        if x1 <= x0 or y1 <= y0:
            return
        a = cover[y0 - py:y1 - py, x0 - px:x1 - px]
        inside = np.take(np.take(self._cover, self._row[y0 - ay0:y1 - ay0], axis=0),
                         self._column[x0 - ax0:x1 - ax0], axis=1)
        if inside.min() < 1:
            a = a * inside
        region = self._base[y0:y1, x0:x1]
        rows, cols = np.nonzero(a > 0.004)  # only the pixels the ink touches (a quarter of a line of text)
        a = a[rows, cols][:, None]
        paint = np.array((colour[2], colour[1], colour[0], 1.0), np.float32)
        paint = np.clip(paint, 0, 1) * 255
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
            f = font(kind, self.k)
            if kind == "icon" and scale != 1.0:
                f = f.font_variant(size=15 * self.k * scale)
            up, down = f.getmetrics()
            cell = _digit_cell(f) if kind == "timer" else 0
            wide = sum(_advance(f, c, cell) for c in text) if kind == "timer" else f.getlength(text)
            img = Image.new("L", (int(math.ceil(wide)) + 4, up + down + 2), 0)
            draw = ImageDraw.Draw(img)
            if kind == "timer":  # each digit in the middle of its own equal cell
                x = 1.0
                for c in text:
                    step = _advance(f, c, cell)
                    draw.text((x + (step - f.getlength(c)) / 2, 0), c, font=f, fill=255)
                    x += step
            else:
                draw.text((1, 0), text, font=f, fill=255)
            mask = self._masks[key] = np.asarray(img, np.float32) / 255
        return mask

    def _text(self, text, kind, x, middle, colour, alpha, clip_right) -> None:
        """One line of text whose row is centred on `middle`, cut off at clip_right."""
        if not text or alpha < 0.01:
            return
        mask = self._mask(text, kind)
        px, py = self._px(x) - 1, self._px(middle) - mask.shape[0] // 2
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
    return Look(lead=s.lead, left=s.left, right=s.right, height=s.height,
                appear=1.0 if card else 0.0, card=card, tone=TONES[mode], **extra)


def render_preview(mode: str, card: Card | None, *, k: float = 1.0, level: float = 0.6,
                   ring: float = 0.0, boot: float | None = None, **extra) -> Image.Image:
    """One still picture of the overlay, with no window: for tests, the README and trying out changes."""
    meter = Meter()
    for i in range(60):  # let the bars reach a typical moment
        wave = level * (0.45 + 0.55 * abs(math.sin(i * 0.9) * math.sin(i * 0.23 + 1)))
        meter.advance(1 / 30, wave)
    return straight_rgba(Renderer(k).frame(meter, look_for(card, mode, **extra), ring, boot))
