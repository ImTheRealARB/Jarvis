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
  the mark       a reply, a question, the typing box
  the mark turning, in the accent: Jarvis is working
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
from PIL import Image, ImageChops, ImageDraw

from jarvis.glance import Glance
from jarvis.voice import glass, pictures, style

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
INPUT_W = 560.0              # the command bar...
FIELD_H, FIELD_LINE = 52.0, 24.0  # ...its text row, and each further line of a long text
RESULT_H, ANSWER_H = 42.0, 66.0   # ...and what it found: a row, and a row with an answer in it
LIVE_H = 26.0                # the small capsule while a timer runs
LEVEL_W = 300.0              # the capsule that shows a level (volume, brightness)
HERO_X = 24.0                # an answer card: from the left edge to its words...
HERO_LABEL, HERO_VALUE, HERO_DETAIL = 19.0, 46.0, 19.0  # ...and its three rows
TREND_W, TREND_H = 132.0, 44.0
ORB_R = 17.0                 # how close to the lead glyph a click counts as "talk"
SHADOW_SIDE, SHADOW_TOP, SHADOW_BOTTOM = 34.0, 24.0, 46.0  # how far the shadow reaches past the capsule
RIM = 15.0                   # how deep the bent edge of the glass goes
GLOW_IN, GLOW_OUT = 9.0, 13.0  # how far the light on the rim reaches inwards and outwards


# --- text ------------------------------------------------------------------------
# name: (size in logical pixels, weight). Three steps of hierarchy: title,
# body (what you read) and small (the quiet rest).
_TYPE = {"title": (14, 600), "body": (15, 400), "small": (12.5, 400), "timer": (12.5, 400),
         "button": (13, 600), "key": (12, 400), "field": (18, 400), "live": (12.5, 600),
         "hero": (40, 350), "big": (24, 500), "delta": (15, 600)}
# Large letters look too far apart at their normal spacing, so they are pulled
# together a little (a fraction of the size). Small ones are left alone.
_TIGHTER = {"hero": -0.028, "big": -0.014, "field": -0.004}
_TABULAR = ("timer", "live")  # "tabular figures": every digit takes the same room, so a ticking clock stays still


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


ICONS = {"mic": "\ue720", "keys": "\ue765", "gear": "\ue713", "send": "\ue74a", "copy": "\ue8c8", "done": "\ue73e",
         "volume": "\ue767", "mute": "\ue74f", "bright": "\ue706", "enter": "\ue751",
         "app": "\ue737", "command": "\ue945", "routine": "\ue768", "recent": "\ue81c", "ask": "\ue8bd"}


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
    if kind in _TABULAR:
        cell = _digit_cell(f)
        return sum(_advance(f, c, cell) for c in text) / _measure_at
    return f.getlength(text) / _measure_at + _TIGHTER.get(kind, 0.0) * _TYPE[kind][0] * len(text)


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
    glance: Glance | None = None               # the answer as a picture (jarvis/glance.py)
    glance_alone: bool = False                 # it says everything: don't write the sentence under it


@dataclass(frozen=True)
class Result:
    """One row under the typing box (jarvis/suggest.py finds them)."""
    kind: str                    # "answer", "app", "command", "routine" or "recent": its picture
    title: str
    run: str                     # the request that choosing it sends to Jarvis
    detail: str = ""             # a few quiet words at the right
    glance: Glance | None = None  # an answer: shown large, right in the list
    sure: bool = False           # most likely what you mean: chosen from the start, so Enter takes it


@dataclass(frozen=True)
class Card:
    """
    What the capsule shows. kind:
      "status"   words: what Jarvis heard, is doing or answers
      "controls" the buttons of the resting capsule: Talk, Type, Settings
      "input"    the command bar: what you type and what it finds
      "live"     the small capsule while a timer runs: a ring and the time left
    A status card with a `glance` shows that answer large (or, if it is a
    level, as one bar), and its words under it.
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
    results: tuple[Result, ...] = ()  # input: what was found...
    pick: int = -1                    # ...and which one Enter takes (-1 = send the text as it is)
    glance: Glance | None = None
    part: float = 0.0                 # live: how much of the time is left, 0..1

    def key(self) -> tuple:
        """Everything but the ticking timer and the caret."""
        return (self.kind, self.title, self.steps, self.lines, self.voice, self.foot, self.stop, self.copy, self.copied,
                self.buttons, self.text, self.selected, self.keys, self.results, self.pick, self.glance)

    def fade_key(self) -> tuple:
        """
        What must change for old words to cross-fade into new ones. Not while
        you type (a fade per key ghosted old and new letters over each other),
        not while your own words are still coming in, and not when a reply
        merely gets longer: only how it starts counts.
        """
        if self.kind != "status" or self.voice == "you":
            return (self.kind, self.voice)
        if self.glance is not None:  # "Volume 30%" to "Volume 40%" is the same card with another value
            return (self.kind, self.glance.label)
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
    glance = snap.glance
    if glance is not None:
        shown = () if snap.glance_alone else reply

    if st == "listening":
        if caption:
            # The newest words matter most: the last lines of what you said.
            # Anything unusual ("Hands-free. Tap Right Alt to send") stands under them.
            foot = snap.status if snap.status.lower() not in ("", "listening") else ""
            return Card(lines=wrap(caption, "body", TEXT_MAX)[-4:], voice="you", foot=foot, stop=True)
        if glance is not None and reply:
            return Card(glance=glance, lines=shown, stop=True, buttons=ask)
        if reply:
            return Card(lines=reply, foot="Listening for more", stop=True, buttons=ask)
        return Card(title=snap.status or "Listening", stop=True)
    if st == "thinking":
        # Whole seconds, from the first one on. Tenths made it a stopwatch that
        # asks to be watched, and redrew the words ten times a second.
        waited = int(now - snap.thinking_started) if snap.thinking_started is not None else 0
        timer = f"{waited}s" if waited else ""
        title = cut_short(snap.status or "Thinking", "title", TEXT_MAX - 60)
        done = tuple((cut_short(what, "small", TEXT_MAX - 60), secs) for what, secs in snap.steps[-MAX_STEPS:])
        if reply:
            return Card(title=title, timer=timer, steps=done, lines=reply, stop=True)
        # What you asked stands under the title until there are steps to show instead.
        you = wrap(caption, "body", TEXT_MAX)[:2] if caption and not done else ()
        return Card(title=title, timer=timer, steps=done, lines=you, voice="muted", stop=True)
    if glance is not None and st in ("speaking", "replying"):
        return Card(glance=glance, lines=shown, stop=True, buttons=ask)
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
        if glance is not None:
            return Card(glance=glance, lines=shown, copy=glance.level is None, buttons=ask)
        return Card(lines=reply, copy=True, buttons=ask)
    return None


def visible_lines(card: Card) -> int:
    return min(len(card.lines), MAX_LINES)


def max_scroll(card: Card | None) -> float:
    """How far a long reply can be scrolled (0 = it all fits)."""
    return max(0, len(card.lines) - MAX_LINES) * BODY_H if card is not None and card.kind == "status" else 0.0


def _button_width(name: str) -> float:
    return max(72.0, width_of(BUTTON_WORDS[name], "button") + 32)


def is_level(card: Card | None) -> bool:
    """Volume or brightness: one row with a bar, not an answer card."""
    return card is not None and card.glance is not None and card.glance.level is not None


def has_lead(card: Card | None) -> bool:
    """Does the glyph at the left show? Not next to a large answer, which has the place to itself."""
    return card is None or card.glance is None


def hero_width(g: Glance) -> float:
    """The room a large answer needs, from its left edge to the end of its trend line."""
    value = width_of(g.value, "hero") + (HERO_VALUE if g.icon in pictures.WEATHER else 0)
    value += width_of(g.delta, "delta") + 12 if g.delta else 0
    words = max(width_of(g.label, "small") + RIGHT_ROOM, width_of(g.detail, "small"), value)
    return words + (TREND_W + 28 if len(g.trend) > 1 else 0)


def content_height(card: Card) -> float:
    """The height of the words in the capsule (no padding, no buttons)."""
    if is_level(card):
        return BODY_H
    if card.glance is not None:
        g = card.glance
        h = 4 + (HERO_LABEL if g.label else 0) + HERO_VALUE + (HERO_DETAIL if g.detail else 0) + 2
        return h + (8 + visible_lines(card) * BODY_H if card.lines else 0)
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
        w = INPUT_W
        h = field_height(card) + (sum(result_heights(card)) + INSET if card.results else 0)
        return Shape(LEAD_X + 1 - w / 2, -w / 2, w / 2, h)
    if card.kind == "live":
        w = 12 + 12 + 7 + width_of(card.title, "live") + (6 + width_of(card.timer, "key") if card.timer else 0) + 13
        return Shape(18 - w / 2, -w / 2, w / 2, LIVE_H)
    if is_level(card):
        return Shape(LEAD_X - LEVEL_W / 2, -LEVEL_W / 2, LEVEL_W / 2, ROW)
    if card.glance is not None:
        lines = max((width_of(line, "body") for line in card.lines), default=0) + RIGHT_ROOM
        buttons = sum(_button_width(b) + 6 for b in card.buttons)
        need = 2 * HERO_X + max(hero_width(card.glance), lines, buttons)
        w = max(next((w for w in WIDTHS[1:] if w >= need), WIDTHS[-1]), at_least)
        return Shape(LEAD_X - w / 2, -w / 2, w / 2, _card_height(card))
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
    room = INPUT_W - TEXT_X - RIGHT_ROOM - 12
    return wrap_spans(card.text, "field", room) or ((0, 0),)


def field_height(card: Card) -> float:
    """The command bar without its results: one row, or up to four lines of a long text."""
    return FIELD_H + (max(1, min(4, len(input_spans(card)))) - 1) * FIELD_LINE


def result_heights(card: Card) -> list[float]:
    return [ANSWER_H if r.glance is not None else RESULT_H for r in card.results]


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
    reveal: float = math.inf         # how many letters of the reply have come in: new words fade in, they don't pop
    level: float | None = None       # where a level bar is on its way to its value (None = there)
    up: bool = False                 # the capsule grows upwards (it was dragged to the lower half)
    pane: glass.Pane | None = None   # what is behind the capsule, as glass; None = solid
    glassy: float = 1.0              # 0 = solid ink, 1 = glass (it turns into glass as the first picture arrives)
    at: tuple[int, int] = (0, 0)     # where the window is on the screen, to find the right part of that picture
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
    row = FIELD_H if look.card is not None and look.card.kind == "input" else ROW
    return CX + look.lead, top + min(look.height, row) / 2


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
    if card.kind == "live":
        return []
    if card.kind == "input":
        found = []
        if card.text.strip():
            x, y = right - 12 - ACTION_R, top + field_height(card) - FIELD_H / 2
            found.append(("send", x - ACTION_R, y - ACTION_R, x + ACTION_R, y + ACTION_R))
        y = top + field_height(card)
        for i, h in enumerate(result_heights(card)):
            found.append((f"pick{i}", left + INSET, y, right - INSET, y + h))
            y += h
        return found
    found: list[Region] = []
    if (card.stop or card.copy) and not is_level(card):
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
    if look.card.kind == "live":  # the small capsule with a timer in it is still the small capsule
        return "orb" if left - 4 <= x <= right + 4 and top - 4 <= y <= bottom + 4 else None
    lx, ly = lead_point(look)
    if look.card.kind != "input" and has_lead(look.card) and math.hypot(x - lx, y - ly) <= ORB_R:
        return "orb"
    for name, x0, y0, x1, y1 in regions(look, look.card):
        near = 0 if name.startswith("pick") else 2  # rows touch each other; a round button gets a little extra
        if x0 - near <= x <= x1 + near and y0 - near <= y <= y1 + near:
            return name
    return "pill" if left <= x <= right and top <= y <= bottom else None


# --- the lead glyph ----------------------------------------------------------------------
# A state's look as one row of numbers, so one glyph cross-fades into the next:
# colour (3), then how much of the mark, the bars, the turning mark, the "!",
# the square, the timer's ring.
def _tone(rgb, mark=0.0, bars=0.0, spin=0.0, alert=0.0, halt=0.0, clock=0.0) -> np.ndarray:
    return np.array([*np.array(rgb) / 255, mark, bars, spin, alert, halt, clock], np.float32)


TONES = {
    "idle":      _tone(style.TEXT, mark=1),
    "listening": _tone(style.YOU, bars=1),
    "thinking":  _tone(style.ACCENT, spin=1),
    "speaking":  _tone(style.ACCENT, bars=1),
    "replying":  _tone(style.TEXT, mark=1),
    "error":     _tone(style.RED, alert=1),
    "stopped":   _tone(style.GREY, halt=1),
    "live":      _tone(style.ACCENT, clock=1),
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
    turn: float = 0.0                        # how far the working mark has turned
    part: float = 0.0                        # how much of a running timer is left (0..1)
    flow: float = 0.0                        # where the light on the rim is (turns, slower)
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
            self.flow = (self.flow + 0.17 * dt) % 1.0

    def bar_heights(self) -> np.ndarray:
        return _BAR_MIN + self.bars * _BAR_GROW


MARK_R = 10.2  # the ring's outer edge, in the lead slot


def _ring_of_light(xs: np.ndarray, ys: np.ndarray, turn: float) -> np.ndarray:
    """
    Distance from the Jarvis mark (style.glyph's shape), turned by `turn`.
    Worked out here instead of using style's picture, because this one turns:
    a turned picture would be blurred again in every frame.
    """
    scale = MARK_R / style.MARK_R
    span, r = style.MARK_SPAN, np.hypot(xs, ys)
    along = (np.arctan2(xs, -ys) / TAU - style.MARK_START - turn) % 1.0
    t = np.clip(along / span, 0, 1)
    thin = style.mark_stroke(0, 27) * scale
    thick = style.mark_stroke(1, 27) * scale
    stroke = thin + (thick - thin) * t ** 1.25
    d = np.where(along <= span, np.abs(r - (MARK_R - stroke / 2)) - stroke / 2, 99.0)
    for end, wide in ((0.0, thin), (span, thick)):  # the round ends
        angle = (style.MARK_START + turn + end) * TAU
        middle = MARK_R - wide / 2
        d = np.minimum(d, np.hypot(xs - middle * math.sin(angle), ys + middle * math.cos(angle)) - wide / 2)
    return d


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
    mark, bars, spin, alert, halt, clock = (float(v) for v in tone[3:9])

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

    if (mark + spin) * opened > 0.01:  # the mark; while Jarvis works it turns
        # Starting from a standstill and coming back to it: `spin` fades in and
        # out with the state, and the mark ends upright because the turn is
        # scaled down with it by the shortest way.
        turn = (meter.turn if meter.turn < 0.5 else meter.turn - 1) * min(1.0, spin * 1.0) if spin < 0.99 else meter.turn
        lay(cover(_ring_of_light(xs, ys, turn)), colour, min(1.0, mark + spin) * opened)

    if bars * opened > 0.01:
        total = np.zeros((h, w), np.float32)
        for i, height in enumerate(meter.bar_heights()):
            x = (i - BARS // 2) * _BAR_PITCH
            total = np.maximum(total, cover(_box(xs, ys, x - _BAR_W / 2, -height / 2, x + _BAR_W / 2, height / 2,
                                                 _BAR_W / 2)))
        lay(total, colour, bars * opened)

    if alert * opened > 0.01:  # a red disc with a "!" cut out of it
        disc = cover(np.hypot(xs, ys) - 9.0)
        cut = np.maximum(cover(_box(xs, ys, -1.2, -5.2, 1.2, 1.4, 1.2)), cover(np.hypot(xs, ys - 4.6) - 1.4))
        lay(disc * (1 - cut), colour, alert * opened)

    if clock * opened > 0.01:  # a timer: what is left of its ring
        ring = np.clip((1.15 - np.abs(np.hypot(xs, ys) - 5.2)) * k + 0.5, 0.0, 1.0)
        turn = (np.arctan2(xs, -ys) / TAU) % 1.0
        lay(ring, (1, 1, 1), 0.18 * clock * opened)
        lay(ring * np.clip((meter.part - turn) * TAU * 5.2 * k + 0.5, 0, 1), colour, clock * opened)

    if halt * opened > 0.01:  # stopped: a ring with a square in it
        lay(np.clip((0.9 - np.abs(np.hypot(xs, ys) - 9.0)) * k + 0.5, 0.0, 1.0), colour, halt * opened)
        lay(cover(_box(xs, ys, -3.5, -3.5, 3.5, 3.5, 1.5)), colour, halt * opened)
    return out


# --- the capsule ---------------------------------------------------------------------------
def _rgb(rgb) -> np.ndarray:
    return np.array(rgb, np.float32) / 255


_COLOURS = {"jarvis": _rgb(style.TEXT), "you": _rgb(style.YOU), "muted": _rgb(style.MUTED),
            "accent": _rgb(style.ACCENT), "ink": _rgb(style.INK), "select": _rgb(style.ACCENT_DIM),
            "white": _rgb((255, 255, 255)), "good": _rgb(style.GREEN), "bad": _rgb(style.RED)}
# A control on the capsule is white light laid over it, not a colour of its
# own, so it stands out on ink and on glass alike: at rest, under the mouse, pressed.
_RAISED, _HOVER, _DOWN = 0.13, 0.22, 0.32

# The light that runs along the rim, as a circle of 512 colours: the accent and
# its neighbours, the way a glass edge splits white light.
def _spectrum() -> np.ndarray:
    stops = np.array([*style.RIM_LIGHT, style.RIM_LIGHT[0]], np.float32) / 255
    at = np.linspace(0, len(stops) - 1, 512, endpoint=False)
    i = at.astype(int)
    part = (at - i)[:, None]
    part = part * part * (3 - 2 * part)  # ease between the stops, so no colour shows a seam
    return stops[i] * (1 - part) + stops[i + 1] * part


_SPECTRUM = _spectrum()


_LAMP = (-0.42, -0.91)  # where the light comes from: up, and a little left (length 1)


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


def _facing(xs, ys, x0: float, y0: float, x1: float, y1: float, r: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Which way the capsule's edge faces near each point: (right, down), of length 1.
    Light and the bend of the glass both need it. (0, 0) deep inside, where
    neither is drawn.
    """
    hw, hh = (x1 - x0) / 2, (y1 - y0) / 2
    reach, n = _corner(r, hw, hh)
    dx, dy = xs - (x0 + x1) / 2, ys - (y0 + y1) / 2
    px, py = np.maximum(np.abs(dx) - (hw - reach), 0), np.maximum(np.abs(dy) - (hh - reach), 0)
    nx, ny = px ** (n - 1), py ** (n - 1)
    size = np.maximum(np.hypot(nx, ny), 1e-6)
    return nx / size * np.sign(dx), ny / size * np.sign(dy)


def _union(a: tuple | None, b: tuple | None) -> tuple | None:
    """The smallest rectangle holding both (either may be None)."""
    if a is None or b is None:
        return a or b
    return min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])


class _Grid:
    """
    Points at which a capsule is worked out, "squeezed": everything about a
    capsule happens near its corners. Every column in the long straight middle
    is identical, and so is every row. So only the corner areas are kept, plus
    one column and one row that stand for all the rest; spread() puts the
    repeats back.
    """

    def __init__(self, xs: np.ndarray, ys: np.ndarray, box: tuple[float, float, float, float], near: float) -> None:
        """xs, ys: the full grid's positions. near: how far from the box's edges things still change."""
        left, top, right, bottom = box
        keep_x, self.column = self._squeeze(xs, left + near, right - near)
        keep_y, self.row = self._squeeze(ys, top + near, bottom - near)
        self.xs, self.ys = keep_x[None, :], keep_y[:, None]

    @staticmethod
    def _squeeze(at: np.ndarray, start: float, end: float) -> tuple[np.ndarray, np.ndarray]:
        busy = (at < start) | (at > end)
        plain = np.nonzero(~busy)[0]
        if len(plain):
            busy[plain[0]] = True  # this one stands for all of them
        index = np.cumsum(busy) - 1
        if len(plain):
            index[~busy] = index[plain[0]]
        return at[busy], index

    def spread(self, squeezed: np.ndarray, rows: slice = slice(None), cols: slice = slice(None)) -> np.ndarray:
        """A squeezed picture at full size, or the given part of it."""
        return np.take(np.take(squeezed, self.row[rows], axis=0), self.column[cols], axis=1)


class Renderer:
    """
    Builds frames as the bytes Windows draws: blue, green, red, alpha (uint8),
    each colour already multiplied by its opacity.

    Three layers, so little is redone per frame:
      surface  the capsule's body and shadow. Redrawn only while its shape changes.
      base     surface + glass + words. Redrawn when the words change (or the
               timer ticks, or the page behind the glass does).
      moving   the light on the rim, the lead glyph and the time ring, laid on top.

    After each call, `dirty` is the rectangle of pixels (left, top, right,
    bottom) that changed, or None if the frame is identical to the last one.
    indicator.py hands only that rectangle to Windows, or nothing at all.

    What makes this fast enough at 225% scale, where a tall card is close to a
    million pixels (numpy alone would need 100 ms a frame):
      * Everything soft (the shadow, the glass, the glow) is worked out on a
        small picture, one point per `step` screen pixels, and enlarged by PIL,
        whose loops are written in C. Soft things lose nothing by that.
      * Only what is sharp is done at full size: the 2-3 pixels of the outline.
      * Shapes are worked out "squeezed" (see _Grid): the long straight middle
        of a capsule is one column repeated, so a tall card costs the same as
        a small one.
    """

    def __init__(self, k: float = 1.0) -> None:
        self.k = k
        set_scale(k)
        self.w, self.h = round(CW * k), round(CH * k)
        # Each pixel's position in logical pixels: this is where the scale goes in.
        self._xs = ((np.arange(self.w, dtype=np.float32) + 0.5) / k)[None, :]
        self._ys = ((np.arange(self.h, dtype=np.float32) + 0.5) / k)[:, None]
        self.step = glass.step_for(k)                       # screen pixels per point of the small pictures
        self._surface_key: tuple | None = None
        self._area = (0, 0, 1, 1)
        self._base = np.zeros((self.h, self.w, 4), np.uint8)
        self._base_key: tuple | None = None
        self._body_key = None  # what the bare capsule in _bare (no words) was drawn for
        self._bare: np.ndarray | None = None
        self._base_area: tuple | None = None
        self._out = np.zeros((self.h, self.w, 4), np.uint8)  # one buffer, reused: no new 1 MB array per frame
        self._moving_key: tuple | None = None
        self._moving_area: tuple | None = None
        self._masks: dict[tuple, np.ndarray] = {}
        self._glow: tuple | None = None                      # the lit rim, once it has been needed (see _glow_band)
        self._quiet = _COLOURS["muted"]                      # secondary text: a little lighter on glass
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
            self._glow = None  # it belonged to the old shape
        live = (look.card.timer, look.card.caret, look.caret_on) if look.card else None
        pane = look.pane if look.glassy > 0.01 and look.presence > 0.99 else None
        see_through = (pane.serial, round(look.glassy, 2), look.at[0] - pane.x, look.at[1] - pane.y) if pane else None
        base_key = (surface_key, see_through, look.card.key() if look.card else None, live,
                    look.old_card.key() if look.old_card else None, round(look.fade, 2), round(look.appear, 2),
                    look.hover, look.pressed, round(look.scroll, 1),
                    None if look.reveal == math.inf else round(look.reveal, 1),
                    None if look.level is None else round(look.level, 3))
        changed = None
        if base_key != self._base_key:
            old = self._base_area
            self._draw_base(look, pane)
            self._base_key = base_key
            changed = _union(old, self._base_area)
            self._copy(changed)
            self._moving_key = self._moving_area = None  # the copy wiped the moving parts

        # The moving parts: only redrawn if they would look different.
        lx, ly = lead_point(look)
        opened = min(1.0, max(0.0, (look.height - REST_H) / (ROW - REST_H)))
        if look.card is not None and look.card.kind == "live":
            opened = max(opened, look.appear)  # low, but it does show its glyph
        # The glyph makes room for a large answer, and fades as that comes and goes.
        shown = has_lead(look.card) * look.fade + has_lead(look.old_card or look.card) * (1 - look.fade)
        clock = self._ring(look, ring) if opened > 0.95 and look.appear > 0.5 else None
        weights = tuple(np.round(look.tone, 2).tolist())
        moving_key = (round(lx * self.k * 2), round(ly * self.k * 2), round(opened, 2), weights,
                      tuple(np.round(meter.bar_heights() * self.k).tolist()) if weights[4] else None,
                      round(meter.turn, 3) if weights[5] else None,
                      None if clock is None else (round(clock[0] * self.k), round(clock[1] * self.k), clock[2],
                                                  round(clock[3] * TAU * clock[2] * self.k), clock[4]),
                      None if boot is None else round(boot, 2), round(look.presence, 2), round(shown, 2),
                      round(meter.part, 3) if weights[8] else None,
                      (round(meter.flow, 3), round(meter.level, 2)) if self._lit(look, opened) else None)
        if moving_key != self._moving_key:
            old = self._moving_area
            self._copy(old)  # take the old moving parts off again
            self._moving_area = self._lay_glow(meter, look, opened) if self._lit(look, opened) else None
            self._moving_area = _union(self._moving_area, self._lay_lead(meter, look, lx, ly, opened, boot, shown))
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
        """Work out the capsule's shape: its sharp outline at full size, its shadow and rim on the small grid."""
        k, n = self.k, self.step
        box = left, top, right, bottom = plate_box(look)
        radius = min(CORNER, (bottom - top) / 2, (right - left) / 2)
        reach = CORNER * 1.28 + 2  # how far the corners' influence goes

        # The small grid covers the shadow too. Its corner is a multiple of n,
        # so it lines up with the small pictures of the screen (glass.py).
        x0 = max(0, self._px(left - SHADOW_SIDE)) // n * n
        y0 = max(0, self._px(top - SHADOW_TOP)) // n * n
        cols = -(-(min(self.w, self._px(right + SHADOW_SIDE)) - x0) // n)
        rows = -(-(min(self.h, self._px(bottom + SHADOW_BOTTOM)) - y0) // n)
        small = _Grid((x0 + (np.arange(cols, dtype=np.float32) + 0.5) * n) / k,
                      (y0 + (np.arange(rows, dtype=np.float32) + 0.5) * n) / k, box, max(reach, RIM) + 14)
        d = _box(small.xs, small.ys, *box, radius, smooth=True)
        nx, ny = _facing(small.xs, small.ys, *box, radius)
        toward = nx * _LAMP[0] + ny * _LAMP[1]
        sheen = 0.05 * np.clip(toward, 0, 1) * np.exp(-np.square(np.minimum(d, 0) / 9.0))
        self._small, self._soft = small, (d, nx, ny, sheen)

        # Two shadows: a tight one that defines the edge and a wide soft one
        # that lifts the capsule off the page. A bigger surface floats higher:
        # its shadow is softer and falls further.
        size = min(1.0, (bottom - top) / ROW)
        tall = min(1.0, max(0.0, (bottom - top - ROW) / 160))

        def shadow(shift: float, soft: float, strength: float) -> np.ndarray:
            far = _box(small.xs, small.ys, left, top + shift, right, bottom + shift, radius, smooth=True)
            return strength * np.exp(-np.square(np.maximum(far + soft * 0.6, 0) / soft))

        shade = 1 - (1 - shadow(1.5, 4.0, 0.20)) * (1 - shadow(3 + 6 * size + 4 * tall, 7 + 9 * size + 5 * tall, 0.26))
        shade = Image.fromarray((small.spread(shade) * 255 + 0.5).astype(np.uint8))
        x1, y1 = min(x0 + cols * n, self.w), min(y0 + rows * n, self.h)
        self._area = (x0, y0, x1, y1)
        self._shade = np.asarray(shade.resize((cols * n, rows * n), Image.Resampling.BILINEAR))[:y1 - y0, :x1 - x0]

        # The outline at full size.
        px0, py0 = max(0, int(left * k)), max(0, int(top * k))
        px1, py1 = min(self.w, int(right * k) + 1), min(self.h, int(bottom * k) + 1)
        self._plate = (px0, py0, px1, py1)
        fine = _Grid(self._xs[0, px0:px1], self._ys[py0:py1, 0], box, reach)
        d = _box(fine.xs, fine.ys, *box, radius, smooth=True)
        cover = np.clip(0.5 - d * k, 0.0, 1.0)
        # The light on the edge, as if from a lamp above and a little to the
        # left: a crisp line where the edge faces it, and a weaker one on the
        # opposite side (light that went through and hit the far edge).
        nx, ny = _facing(fine.xs, fine.ys, *box, radius)
        toward = nx * _LAMP[0] + ny * _LAMP[1]
        line = np.clip(1.0 - np.abs(d + 0.6) * min(k, 1.7), 0.0, 1.0)
        line = line * (0.10 + 0.42 * np.clip(toward, 0, 1) ** 2 + 0.20 * np.clip(-toward, 0, 1) ** 3)
        self._fine, self._cover = fine, cover
        # Pixels that are a mix of things, as a list: where, how solid, how lit.
        ys, xs = np.nonzero(fine.spread(((cover > 0) & (cover < 1)) | (line > 0.004)))
        r, c = fine.row[ys], fine.column[xs]
        cover, line = cover[r, c], line[r, c]
        shade = self._shade[np.minimum(ys + py0 - y0, y1 - y0 - 1), np.minimum(xs + px0 - x0, x1 - x0 - 1)] / 255
        self._edge = ((ys + py0) * self.w + xs + px0, cover[:, None], line[:, None], (cover + shade * (1 - cover)) * 255, d[r, c])
        # Which pixels are the body: everything in the straight middle, and in
        # the corner rows the ones inside the curve.
        self._bend_rows = min(int(reach * k) + 1, (py1 - py0 + 1) // 2)
        self._inside = (fine.spread(self._cover > 0, slice(0, self._bend_rows)),
                        fine.spread(self._cover > 0, slice(py1 - py0 - self._bend_rows, None)))

    # -- glass --
    def _body(self, look: Look, pane: glass.Pane | None) -> np.ndarray:
        """
        The capsule's body as a small picture (blue first): plain ink, or what
        is behind it. Near the rim the glass bends: the edge shows what lies
        further out, more so the closer to the edge, like the thick border of
        a magnifying glass.
        """
        d, nx, ny, sheen = self._soft
        grid, n = self._small, self.step
        rows, cols = len(grid.row), len(grid.column)
        ink = np.array(style.INK, np.float32)
        if pane is None:
            rgb = np.broadcast_to(ink, (rows, cols, 3))
        else:
            # Which part of the picture lies under the capsule. A capsule being
            # dragged is a few pixels ahead of its picture: slide, don't fail.
            x = min(max((look.at[0] + self._area[0] - pane.x) / n, 0.0), max(pane.soft.width - cols, 0))
            y = min(max((look.at[1] + self._area[1] - pane.y) / n, 0.0), max(pane.soft.height - rows, 0))
            box = (x, y, min(x + cols, pane.soft.width), min(y + rows, pane.soft.height))
            soft, clear = (np.asarray(p.resize((cols, rows), Image.Resampling.BILINEAR, box=box), np.float32)
                           for p in (pane.soft, pane.clear))
            ys, xs = np.nonzero(grid.spread(d > -RIM))
            r, c = grid.row[ys], grid.column[xs]
            depth = np.clip(1 + d[r, c] / RIM, 0, 1)
            bend = depth * depth * 20.0 * self.k / n
            fx = np.clip(xs + nx[r, c] * bend, 0, cols - 1.001)
            fy = np.clip(ys + ny[r, c] * bend, 0, rows - 1.001)
            ix, iy = fx.astype(np.intp), fy.astype(np.intp)
            tx, ty = (fx - ix)[:, None], (fy - iy)[:, None]
            # The bent spot falls between four points: mix them by closeness.
            near = ((clear[iy, ix] * (1 - tx) + clear[iy, ix + 1] * tx) * (1 - ty)
                    + (clear[iy + 1, ix] * (1 - tx) + clear[iy + 1, ix + 1] * tx) * ty)
            blend = (depth * depth * (3 - 2 * depth))[:, None]
            rgb = soft
            rgb[ys, xs] += (near - rgb[ys, xs]) * blend
            if look.glassy < 0.99:  # still turning from ink into glass
                rgb = ink + (rgb - ink) * look.glassy
        rgb = rgb + (255 - rgb) * grid.spread(sheen)[..., None]
        out = np.full((rows, cols, 4), 255, np.uint8)
        out[..., :3] = rgb[..., ::-1] + 0.5
        return out

    def _lay_body(self, look: Look, pane: glass.Pane | None) -> None:
        """Shadow, body and outline onto the base."""
        x0, y0, x1, y1 = self._area
        px0, py0, px1, py1 = self._plate
        whole = self._base.view(np.uint32)[..., 0]  # a pixel is 4 bytes; seen as one number it moves in one go
        np.left_shift(self._shade, 24, out=whole[y0:y1, x0:x1], dtype=np.uint32, casting="unsafe")
        n = self.step
        box = ((px0 - x0) / n, (py0 - y0) / n, (px1 - x0) / n, (py1 - y0) / n)
        body = Image.fromarray(self._body(look, pane), "RGBA").resize((px1 - px0, py1 - py0), Image.Resampling.BILINEAR, box=box)
        body = np.asarray(body).view(np.uint32)[..., 0]
        plate, c = whole[py0:py1, px0:px1], self._bend_rows
        h = py1 - py0
        np.copyto(plate[:c], body[:c], where=self._inside[0])
        np.copyto(plate[h - c:], body[h - c:], where=self._inside[1])
        plate[c:h - c] = body[c:h - c]
        # The outline: body and its line of light, over the shadow.
        at, cover, line, solid, _ = self._edge
        rgb = body.reshape(-1).view(np.uint8).reshape(-1, 4)[(at // self.w - py0) * (px1 - px0) + at % self.w - px0, :3].astype(np.float32)
        out = np.empty((len(at), 4), np.uint8)
        out[:, :3] = (rgb + (255 - rgb) * line) * cover + 0.5
        out[:, 3] = solid + 0.5
        self._base.reshape(-1, 4)[at] = out
        if look.presence < 0.995:
            area = self._base[y0:y1, x0:x1]
            area[...] = area * look.presence + 0.5

    # -- the light on the rim --
    @staticmethod
    def _lit(look: Look, opened: float) -> bool:
        """Listening, working, speaking and errors light the rim; a finished answer does not."""
        return opened > 0.5 and float(look.tone[4] + look.tone[5] + look.tone[6]) > 0.02

    def _along(self, look: Look, px: np.ndarray, py: np.ndarray) -> np.ndarray:
        """
        How far along the capsule's outline each point is, 0..511, clockwise
        from the top left corner. Straight pieces go by distance and corners by
        angle, so light travels at the same speed everywhere.
        """
        left, top, right, bottom = plate_box(look)
        r = min(CORNER, (bottom - top) / 2, (right - left) / 2)
        cx, cy = np.clip(px, left + r, right - r), np.clip(py, top + r, bottom - r)
        flat, side, bow = right - left - 2 * r, bottom - top - 2 * r, math.pi / 2 * r
        across, down = cx - (left + r), cy - (top + r)
        quarter = np.arctan2(py - cy, px - cx) / (math.pi / 2) + 1  # 0 = top, 1 = right, 2 = bottom, 3 = left
        whole = 2 * flat + 2 * side + 4 * bow
        along = np.where(quarter < 0, whole + bow * quarter,
                np.where(quarter <= 1, across + down + bow * quarter,
                np.where(quarter <= 2, flat + down + (flat - across) + bow * quarter,
                         2 * flat + side + (side - down) + bow * quarter)))
        return (along / whole * 512).astype(np.intp) % 512

    def _glow_band(self, look: Look) -> tuple:
        """What the light on the rim needs to know about this shape: its soft part on the small grid, its line at full size."""
        x0, y0, _, _ = self._area
        grid, d = self._small, self._soft[0]
        ys, xs = np.nonzero(grid.spread((d > -GLOW_IN) & (d < GLOW_OUT)))
        r, c = grid.row[ys], grid.column[xs]
        far = d[r, c]
        soft = np.where(far < 0, np.exp(-np.square(far / 4.4)), np.exp(-np.square(far / 6.4))) * 0.50
        where = self._along(look, (x0 + (xs + 0.5) * self.step) / self.k, (y0 + (ys + 0.5) * self.step) / self.k)
        # Only strips along the four sides hold any light; the middle is skipped.
        n, rows, cols = self.step, len(grid.row), len(grid.column)
        t, b, l, rt = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
        deep = int((GLOW_IN + GLOW_OUT + CORNER * 0.4) * self.k / n) + 2
        if b - t <= 2 * deep + 2:
            strips = [(l, t, rt, b)]
        else:
            strips = [(l, t, rt, t + deep), (l, b - deep, rt, b), (l, t + deep, l + deep, b - deep), (rt - deep, t + deep, rt, b - deep)]
        at, cover, _, _, edge = self._edge
        crisp = np.clip(1 - np.abs(edge + 0.7) * self.k * 0.7, 0, 1) * cover[:, 0] * 0.55
        keep = crisp > 0.01
        at, crisp = at[keep], crisp[keep]
        along = self._along(look, self._xs[0, at % self.w], self._ys[at // self.w, 0])
        area = (x0 + l * n, y0 + t * n, min(x0 + rt * n, self.w), min(y0 + b * n, self.h))
        return (ys, xs, where, soft.astype(np.float32), (rows, cols), strips, at, along, crisp[:, None].astype(np.float32), area)

    def _lay_glow(self, meter: Meter, look: Look, opened: float) -> tuple:
        """
        Light along the rim says what state this is, readable from the corner of
        your eye: it breathes with a voice (yours or Jarvis's), runs round
        while Jarvis works, and is red when something went wrong.
        """
        if self._glow is None:
            self._glow = self._glow_band(look)
        ys, xs, where, soft, (rows, cols), strips, at, along, crisp, area = self._glow
        voice, work, wrong = (float(v) for v in look.tone[4:7])
        turn = np.arange(512, dtype=np.float32) / 512
        # Two slow waves in opposite directions, so the light never looks like a pattern going round.
        waves = 0.62 + 0.24 * np.sin(TAU * (turn * 2 + meter.flow)) + 0.14 * np.sin(TAU * (turn * 3 - meter.flow * 2))
        behind = (meter.flow * 3 - turn) % 1.0              # how far behind the running light's head
        comet = np.exp(-np.square(behind / 0.20)) + np.exp(-np.square((1 - behind) / 0.02))
        amount = voice * waves * (0.22 + 0.95 * min(1.0, meter.level * 1.25)) + work * (0.10 + 0.95 * comet) + wrong * 0.55
        shine = (np.clip(amount, 0, 1) * look.presence * min(1.0, (opened - 0.5) * 2)).astype(np.float32)
        colour = np.roll(_SPECTRUM, -int(meter.flow * 512), axis=0)
        colour = (colour * (1 - wrong) + _COLOURS["bad"] * wrong) * 255
        paint = np.concatenate([colour[:, ::-1], np.full((512, 1), 255)], axis=1).astype(np.float32)  # blue first, solid

        # The soft part: colours and their strength on the small grid, enlarged
        # and laid on by PIL. The colours are spread a little past where they
        # are needed, or enlarging would mix black into the outer edge.
        colours = np.empty((rows, cols, 4), np.uint8)
        colours[...] = paint[int(meter.flow * 512) % 512]
        colours[ys, xs] = paint[where]
        mask = np.zeros((rows, cols), np.uint8)
        mask[ys, xs] = soft * shine[where] * 255
        colours, mask = Image.fromarray(colours, "RGBA"), Image.fromarray(mask)
        x0, y0, _, _ = self._area
        n = self.step
        for l, t, r, b in strips:
            view = self._out[y0 + t * n:y0 + b * n, x0 + l * n:x0 + r * n]
            size = ((r - l) * n, (b - t) * n)
            lit = Image.fromarray(view, "RGBA")
            sheet = colours.crop((l, t, r, b)).resize(size, Image.Resampling.NEAREST).crop((0, 0, *lit.size))
            lit.paste(sheet, (0, 0), mask.resize(size, Image.Resampling.BILINEAR, box=(l, t, r, b)).crop((0, 0, *lit.size)))
            view[...] = np.asarray(lit)
        # The crisp line on the very edge, at full size.
        a = crisp * shine[along][:, None]
        flat = self._out.reshape(-1, 4)
        flat[at] = (paint[along] * a + flat[at] * (1 - a) + 0.5).astype(np.uint8)
        return area

    def _draw_base(self, look: Look, pane: glass.Pane | None = None) -> None:
        if self._base_area is not None:
            bx0, by0, bx1, by1 = self._base_area
            self._base[by0:by1, bx0:bx1] = 0  # wipe what the last base covered
        self._base_area = self._area
        x0, y0, x1, y1 = self._area
        body_key = (self._surface_key, (pane.serial, round(look.glassy, 2), look.at[0] - pane.x, look.at[1] - pane.y) if pane else None,
                    round(look.glassy, 2))
        if body_key == self._body_key:  # only the words changed (typing, a reply coming in): the glass is still good
            self._base[y0:y1, x0:x1] = self._bare
        else:
            self._lay_body(look, pane)
            self._bare, self._body_key = self._base[y0:y1, x0:x1].copy(), body_key
        self._quiet = _COLOURS["muted"] + (_rgb(style.MUTED_ON_GLASS) - _COLOURS["muted"]) * (look.glassy if pane else 0.0)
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

    def _lay_lead(self, meter: Meter, look: Look, lx: float, ly: float, opened: float, boot: float | None,
                  shown: float = 1.0):
        x0, y0 = int((lx - LEAD_W / 2) * self.k), int((ly - LEAD_H / 2) * self.k)
        x1, y1 = int((lx + LEAD_W / 2) * self.k) + 1, int((ly + LEAD_H / 2) * self.k) + 1
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, self.w), min(y1, self.h)
        picture = paint_lead(self._xs[:, x0:x1] - lx, self._ys[y0:y1] - ly, self.k, meter, look.tone, opened, boot)
        return self._lay_over(picture * (look.presence * shown), x0, y0)

    def _ring(self, look: Look, ring: float) -> tuple[float, float, float, float, bool] | None:
        """(centre x, centre y, radius, how much is lit, is Jarvis speaking), or None for no ring."""
        card = look.card
        if not 0.004 < ring < 0.995 or card is None or card.kind != "status" or is_level(card):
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
        if card.kind == "live":
            mid = top + LIVE_H / 2
            self._text(card.title, "live", left + 31, mid, _COLOURS["jarvis"], alpha, right)
            if card.timer:
                self._text(card.timer, "key", left + 37 + width_of(card.title, "live"), mid, self._quiet, alpha, right)
            return
        if is_level(card):
            return self._level(card.glance, look, alpha)
        if card.glance is not None:
            self._hero(card, look, alpha)
            return self._buttons(card, look, alpha)
        x = left + TEXT_X
        room = right - (RIGHT_ROOM if card.stop or card.copy else PAD_R - 4)
        # One line of words sits exactly in the middle of the row.
        alone = content_height(card) <= BODY_H and not card.buttons
        y = top + ((ROW - content_height(card)) / 2 if alone else PAD_Y)
        if card.title:
            self._text(card.title, "title", x, y + TITLE_H / 2, _COLOURS["jarvis"], alpha, room)
            if card.timer:
                tx = x + width_of(card.title, "title") + 10
                self._text(card.timer, "timer", tx, y + TITLE_H / 2 + 0.5, self._quiet, alpha, room)
            y += TITLE_H + (2 if card.steps or card.lines else 0)
        for what, seconds in card.steps:
            mid = y + STEP_H / 2
            self._icon("done", x + 5, mid, self._quiet, alpha * 0.9, scale=0.66)
            self._text(what, "small", x + 16, mid, self._quiet, alpha, room)
            took = f"{seconds:.1f}s"
            self._text(took, "timer", x + 16 + width_of(what, "small") + 8, mid, self._quiet, alpha * 0.55, room)
            y += STEP_H
        if card.lines:
            self._lines(card, look, x, y, room, alpha)
            y += visible_lines(card) * BODY_H
        if card.foot:
            self._text(card.foot, "small", x, y + 2 + STEP_H / 2, self._quiet, alpha, room)
        self._buttons(card, look, alpha)

    def _hero(self, card: Card, look: Look, alpha: float) -> None:
        """An answer you can read without reading: what it is, the value, one quiet line, and the trend."""
        g = card.glance
        left, top, right, _ = plate_box(look)
        x, y, room = left + HERO_X, top + PAD_Y + 4, right - HERO_X
        if g.label:
            self._text(g.label, "small", x, y + HERO_LABEL / 2, self._quiet, alpha, right - RIGHT_ROOM)
            y += HERO_LABEL
        mid = y + HERO_VALUE / 2
        end = x + width_of(g.value, "hero")
        self._text(g.value, "hero", x - 1.5, mid - 1, _COLOURS["jarvis"], alpha, room)  # large letters start a little inside their box
        if g.icon in pictures.WEATHER:
            self._picture(pictures.weather(g.icon, self._px(36)), end + 12, mid - 17, alpha)
        elif g.delta:
            colour = _COLOURS["jarvis"] if g.good is None else _COLOURS["good" if g.good else "bad"]
            self._text(g.delta, "delta", end + 12, mid + 7, colour, alpha, room)  # stands on the value's baseline
        if len(g.trend) > 1:
            w, h = self._px(TREND_W), self._px(TREND_H)
            line = pictures.trend(tuple(g.trend), w, h, 1.8 * self.k, pictures.trend_colour(g.good))
            self._picture(line, right - HERO_X - TREND_W + 4, mid - TREND_H / 2 + 5, alpha)
        y += HERO_VALUE
        if g.detail:
            self._text(g.detail, "small", x, y + HERO_DETAIL / 2, self._quiet, alpha, room)
            y += HERO_DETAIL
        if card.lines:
            self._lines(card, look, x, y + 10, room, alpha)

    def _level(self, g: Glance, look: Look, alpha: float) -> None:
        """Volume or brightness: its picture, a bar and the number."""
        left, top, right, _ = plate_box(look)
        mid = top + ROW / 2
        self._icon(g.icon or "volume", left + LEAD_X, mid, _COLOURS["jarvis"], alpha, scale=1.05)
        x0, x1 = left + TEXT_X, right - 62
        level = min(max(g.level if look.level is None else look.level, 0.0), 1.0)
        self._shape(x0, mid - 3, x1, mid + 3, 3, _COLOURS["white"], alpha * 0.20)
        if level > 0.004:
            self._shape(x0, mid - 3, x0 + max(6.0, (x1 - x0) * level), mid + 3, 3, _COLOURS["jarvis"], alpha)
        self._text(g.value, "title", right - 18 - width_of(g.value, "title"), mid, _COLOURS["jarvis"], alpha, right)

    def _buttons(self, card: Card, look: Look, alpha: float) -> None:
        for name, bx0, by0, bx1, by1 in regions(look, card):
            hot, down = look.hover == name, look.pressed == name
            cx, cy = (bx0 + bx1) / 2, (by0 + by1) / 2
            if name == "stop":  # a quiet disc with a square in it
                self._light(bx0, by0, bx1, by1, ACTION_R, hot, down, alpha)
                self._shape(cx - 4.5, cy - 4.5, cx + 4.5, cy + 4.5, 2.2, _COLOURS["jarvis"], alpha)
            elif name == "copy":
                if hot or down:
                    self._light(bx0, by0, bx1, by1, ACTION_R, False, down, alpha)
                self._icon("done" if card.copied else "copy", cx, cy,
                           _COLOURS["jarvis"] if hot or card.copied else self._quiet, alpha, scale=0.95)
            else:
                # Filled with the accent only where pressing is always safe.
                # "Yes" may send or delete something, so it is only named in the
                # accent: easy to tell from "No", not inviting a careless click.
                safe = name in ("retry", "resume")
                if safe:
                    fill = _COLOURS["accent"]
                    if hot or down:
                        fill = fill + (1 - fill) * (0.35 if down else 0.18)
                    self._shape(bx0, by0, bx1, by1, BUTTON_H / 2, fill, alpha)
                else:
                    self._light(bx0, by0, bx1, by1, BUTTON_H / 2, hot, down, alpha)
                ink = _COLOURS["ink" if safe else "accent" if name == "yes" else "jarvis"]
                self._text(BUTTON_WORDS[name], "button", cx - width_of(BUTTON_WORDS[name], "button") / 2, cy,
                           ink, alpha, bx1)

    def _light(self, x0, y0, x1, y1, r, hot: bool, down: bool, alpha: float) -> None:
        """The body of a control: at rest, under the mouse, and pressed (which answers at once, on the way down)."""
        self._shape(x0, y0, x1, y1, r, _COLOURS["white"], alpha * (_DOWN if down else _HOVER if hot else _RAISED))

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
            before = sum(len(line) + 1 for line in card.lines[:i]) if look.reveal != math.inf else 0
            came = look.reveal - before  # letters of this line that have come in
            if came <= 0:
                break
            edge = None if came >= len(card.lines[i]) + 24 else x + width_of(card.lines[i][:int(came)], "body")
            self._text(card.lines[i], "body", x, y + ly + BODY_H / 2, colour, alpha * keep, room, edge)
        if limit:  # a thin bar that says how much there is and where you are
            _, top, right, bottom = plate_box(look)
            track_top, track_bottom = max(y, top + ROW), min(y + shown, bottom - 14)
            bar = max(24.0, (track_bottom - track_top) * shown / (len(card.lines) * BODY_H))
            by = track_top + (track_bottom - track_top - bar) * scroll / limit
            self._shape(right - 9, by, right - 6, by + bar, 1.5, self._quiet, alpha * 0.45)

    def _controls(self, card: Card, look: Look, alpha: float) -> None:
        """The resting capsule's buttons, each with the key that does the same thing."""
        for (name, x0, y0, x1, y1), word, key in zip(regions(look, card), ("Talk", "Type", ""), (*card.keys, "")):
            hot, down = look.hover == name, look.pressed == name
            mid = (y0 + y1) / 2
            if hot or down:
                self._light(x0, y0, x1, y1, (y1 - y0) / 2, False, down, alpha)
            if not word:
                self._icon(name, (x0 + x1) / 2, mid, _COLOURS["jarvis"], alpha)
                continue
            self._icon(name, x0 + 18, mid, _COLOURS["jarvis"], alpha)
            self._text(word, "title", x0 + 30, mid, _COLOURS["jarvis"], alpha, x1)
            if key:
                self._text(key, "key", x0 + 38 + width_of(word, "title"), mid + 0.5, self._quiet, alpha, x1 + 4)

    def _input(self, card: Card, look: Look, alpha: float) -> None:
        """The command bar: what you type, and under it what that already finds."""
        left, top, right, bottom = plate_box(look)
        x, y = left + TEXT_X + 2, top + (FIELD_H - FIELD_LINE) / 2
        spans = input_spans(card)
        # Which line the caret is on: the last one that starts at or before it.
        at = max(i for i, (a, _) in enumerate(spans) if a <= card.caret or i == 0)
        first = max(0, min(at - 3, len(spans) - 4))  # show 4 lines at most, always with the caret's
        room = right - RIGHT_ROOM - 4
        if not card.text:
            self._text("Ask, open or calculate", "field", x + 3, y + FIELD_LINE / 2, self._quiet, alpha, room)
        for row, (a, b) in enumerate(spans[first:first + 4]):
            ly = y + row * FIELD_LINE
            if card.selected and card.selected[0] < b and card.selected[1] > a:
                s0, s1 = max(card.selected[0], a), min(card.selected[1], b)
                self._shape(x + width_of(card.text[a:s0], "field"), ly,
                            x + width_of(card.text[a:s1], "field"), ly + FIELD_LINE, 4, _COLOURS["select"], alpha)
            self._text(card.text[a:b], "field", x, ly + FIELD_LINE / 2, _COLOURS["you"], alpha, room)
        if look.caret_on:
            a, _ = spans[at]
            cx, cy = x + width_of(card.text[a:card.caret], "field") + 0.5, y + (at - first) * FIELD_LINE
            self._shape(cx, cy + 1.5, cx + 2, cy + FIELD_LINE - 1.5, 1, _COLOURS["accent"], alpha)
        if card.results:
            line = top + field_height(card) - 0.5
            self._shape(left + 16, line - 4, right - 16, line - 3.4, 0.3, _COLOURS["white"], alpha * 0.11)
        for name, x0, y0, x1, y1 in regions(look, card):
            if name == "send":
                # Lit only while Enter sends the text itself; with a row chosen, that row is the lit one.
                hot, down = look.hover == name, look.pressed == name
                if card.pick >= 0:
                    self._light(x0, y0, x1, y1, ACTION_R, hot, down, alpha)
                else:
                    fill = _COLOURS["accent"]
                    if hot or down:
                        fill = fill + (1 - fill) * (0.35 if down else 0.18)
                    self._shape(x0, y0, x1, y1, ACTION_R, fill, alpha)
                self._icon("send", (x0 + x1) / 2, (y0 + y1) / 2, _COLOURS["jarvis" if card.pick >= 0 else "ink"], alpha, scale=0.9)
                continue
            if y0 > bottom - 6:
                break  # the bar is still opening: rows appear as it reaches them
            shown = alpha * min(1.0, max(0.0, (bottom - y0) / (y1 - y0)))
            self._result(card.results[int(name[4:])], int(name[4:]) == card.pick, look.pressed == name, (x0, y0, x1, y1), shown)

    def _result(self, r: Result, chosen: bool, down: bool, box: tuple[float, float, float, float], alpha: float) -> None:
        """One row of the command bar."""
        x0, y0, x1, y1 = box
        mid = (y0 + y1) / 2
        if chosen or down:
            self._shape(x0, y0 + 1, x1, y1 - 1, 14, _COLOURS["white"], alpha * (0.24 if down else 0.13))
        x, room = x0 - INSET + TEXT_X + 2, x1 - 14
        if chosen:
            self._icon("enter", x1 - 18, mid, self._quiet, alpha, scale=0.85)
            room -= 24
        if r.glance is not None:
            g = r.glance
            self._text(g.label, "small", x, y0 + 17, self._quiet, alpha, room)
            self._text(g.value, "big", x - 1, y0 + 42, _COLOURS["jarvis"], alpha, room)
            if g.detail:
                self._text(g.detail, "small", x + width_of(g.value, "big") + 12, y0 + 44, self._quiet, alpha, room)
            if g.icon in pictures.WEATHER:
                self._picture(pictures.weather(g.icon, self._px(24)), x0 + 5, mid - 12, alpha)
            return
        self._icon(r.kind, x0 - INSET + LEAD_X + 1, mid, _COLOURS["jarvis"] if chosen else self._quiet, alpha)
        detail = width_of(r.detail, "small") if r.detail else 0
        if r.detail:
            self._text(r.detail, "small", room - detail, mid, self._quiet, alpha, room + 2)
        self._text(cut_short(r.title, "body", room - detail - 16 - x), "body", x, mid, _COLOURS["jarvis"], alpha, room)

    # -- drawing tools --
    def _over(self, colour, cover, px: int, py: int) -> None:
        """Lay a colour, at the opacity in `cover`, on the base at window pixel (px, py), inside the capsule only."""
        ax0, ay0, ax1, ay1 = self._plate
        h, w = cover.shape
        x0, y0, x1, y1 = max(px, ax0), max(py, ay0), min(px + w, ax1), min(py + h, ay1)
        if x1 <= x0 or y1 <= y0:
            return
        a = cover[y0 - py:y1 - py, x0 - px:x1 - px]
        inside = self._fine.spread(self._cover, slice(y0 - ay0, y1 - ay0), slice(x0 - ax0, x1 - ax0))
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
            cell = _digit_cell(f) if kind in _TABULAR else 0
            wide = sum(_advance(f, c, cell) for c in text) if kind in _TABULAR else f.getlength(text)
            img = Image.new("L", (int(math.ceil(wide)) + 4, up + down + 2), 0)
            draw = ImageDraw.Draw(img)
            if kind in _TIGHTER:  # letter by letter, each a little closer to the last
                pull = _TIGHTER[kind] * _TYPE[kind][0] * self.k
                for i, c in enumerate(text):
                    one = Image.new("L", img.size, 0)
                    ImageDraw.Draw(one).text((1 + f.getlength(text[:i]) + i * pull, 0), c, font=f, fill=255)
                    img = ImageChops.lighter(img, one)  # neighbours may touch: keep the stronger ink, don't add it up
            elif kind in _TABULAR:  # each digit in the middle of its own equal cell
                x = 1.0
                for c in text:
                    step = _advance(f, c, cell)
                    draw.text((x + (step - f.getlength(c)) / 2, 0), c, font=f, fill=255)
                    x += step
            else:
                draw.text((1, 0), text, font=f, fill=255)
            mask = self._masks[key] = np.asarray(img, np.float32) / 255
        return mask

    def _text(self, text, kind, x, middle, colour, alpha, clip_right, edge: float | None = None) -> None:
        """
        One line of text whose row is centred on `middle`, cut off at
        clip_right. edge: only the words left of here have come in; the last
        ones before it are still fading in.
        """
        if not text or alpha < 0.01:
            return
        mask = self._mask(text, kind)
        px, py = self._px(x) - 1, self._px(middle) - mask.shape[0] // 2
        room = self._px(clip_right) - px
        if room > 0:
            mask = mask[:, :room]
            if edge is not None:
                soft = 46 * self.k  # how wide the fade is
                mask = mask * np.clip((edge * self.k - px - np.arange(mask.shape[1], dtype=np.float32)) / soft, 0, 1)
            self._over(colour, mask * alpha, px, py)

    def _picture(self, picture: Image.Image, x: float, y: float, alpha: float) -> None:
        """A small see-through picture in its own colours, its top-left corner at (x, y)."""
        rgba = np.asarray(picture, np.float32) / 255
        px, py = self._px(x), self._px(y)
        ax0, ay0, ax1, ay1 = self._plate
        x0, y0, x1, y1 = max(px, ax0), max(py, ay0), min(px + rgba.shape[1], ax1), min(py + rgba.shape[0], ay1)
        if x1 <= x0 or y1 <= y0:
            return
        rgba = rgba[y0 - py:y1 - py, x0 - px:x1 - px]
        a = rgba[..., 3:] * alpha * self._fine.spread(self._cover, slice(y0 - ay0, y1 - ay0), slice(x0 - ax0, x1 - ax0))[..., None]
        view = self._base[y0:y1, x0:x1]
        paint = np.concatenate([rgba[..., 2::-1], np.ones_like(a)], axis=2) * 255
        view[...] = paint * a + view * (1 - a) + 0.5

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
    extra.setdefault("tone", TONES[mode])
    return Look(lead=s.lead, left=s.left, right=s.right, height=s.height,
                appear=1.0 if card else 0.0, card=card, **extra)


def render_preview(mode: str, card: Card | None, *, k: float = 1.0, level: float = 0.6,
                   ring: float = 0.0, boot: float | None = None, **extra) -> Image.Image:
    """One still picture of the overlay, with no window: for tests, the README and trying out changes."""
    meter = Meter()
    for i in range(60):  # let the bars reach a typical moment
        wave = level * (0.45 + 0.55 * abs(math.sin(i * 0.9) * math.sin(i * 0.23 + 1)))
        meter.advance(1 / 30, wave)
    meter.part = card.part if card else 0.0
    return straight_rgba(Renderer(k).frame(meter, look_for(card, mode, **extra), ring, boot))
