"""
hud.py: how Jarvis looks on screen. Pure drawing: no windows, no threads.
(indicator.py owns the window and calls this.)

The look ("the notch", 2026-12-31). One black shape that belongs to the top
edge of the screen, like the camera notch of a laptop. It grows down out of the
edge to say something and goes back into it:

    ----[____________]----               at rest: a thin sliver
    ----[ Talk (o) Type * ]----          under the mouse: its controls
    ----[ (o) open spotify  [] ]----     listening: your voice, and your words
    ----[ (o) Searching 1s  [] ]----     working: one line, finished steps below
    ----[ (o) It is 24 degrees ]----     speaking / reply: opens into a card

The orb at the left (the "lead") is the only thing that says which state this
is. It is a ball made of small lights, and it is alive:
  your voice     rings of light run outwards from its middle, as loud as you are
  working        bands of light wind round it, as if it turned
  Jarvis speaks  a wave runs through it
  at rest        a still ball: a reply, a question, the typing box
  red, "!"       something went wrong
  grey square    stopped (two grey bars on the sliver: listening is paused)
A fine ring shows time: how far through a spoken sentence Jarvis is, or how
long before a reply tucks away or the microphone closes. It goes round the
Stop or Copy button, or round the orb when the card has neither.

The idea of showing a voice as a field of small lights, and of letting its
history travel outwards from the middle, comes from Hex's "dot scope"
(github.com/anomalyco/hex, MIT). The ball and its drawing are Jarvis's own.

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
from jarvis.voice import app_icons, pictures, style

TAU = 2 * math.pi

# --- geometry (logical pixels) ---------------------------------------------------
CW, CH = 640, 450            # the window; everything outside the notch and its shadow is see-through
CX = CW / 2                  # the middle of the notch at rest; its top is the window's top, the screen's edge
ROW = 44.0                   # height of a notch with one line in it
REST_W, REST_H = 72.0, 7.0   # the sliver that waits
CORNER = 20.0                # the largest radius of the two lower corners
FLARE = 11.0                 # the curve at the top, where the notch runs into the edge of the screen
LEAD_X = 26.0                # from the left edge to the middle of the orb
TEXT_X = 51.0                # from the left edge to the words
RIGHT_ROOM = 44.0            # room at the right end for the round Stop / Copy button
PAD_R = 20.0                 # right padding when there is no button there
PAD_Y = 12.0                 # above the first row of words and below the last
INSET = 8.0                  # buttons sit this far inside the edge, so their curve matches the notch's
TITLE_H, BODY_H, STEP_H = 20.0, 21.0, 19.0  # row heights
BUTTON_H, BUTTON_GAP = 32.0, 10.0           # the row of buttons (Yes, No, Try again...)
APP_ICON = 22.0              # an app's own icon in a row of the command bar
ACTION_R = 14.0              # the round button at the right end (Stop, Copy, Send)
MAX_LINES = 10               # reply lines shown at once; the rest scrolls
MAX_STEPS = 4                # finished steps listed at once (the newest)
WIDTHS = (220.0, 320.0, 440.0, 560.0)       # a notch with words only ever has one of these widths
INPUT_W = 560.0              # the command bar...
FIELD_H, FIELD_LINE = 52.0, 24.0  # ...its text row, and each further line of a long text
RESULT_H, ANSWER_H = 42.0, 66.0   # ...and what it found: a row, and a row with an answer in it
LIVE_H = 26.0                # the sliver while a timer runs
LEVEL_W = 300.0              # the notch that shows a level (volume, brightness)
HERO_X = 24.0                # an answer card: from the left edge to its words...
HERO_LABEL, HERO_VALUE, HERO_DETAIL = 19.0, 46.0, 19.0  # ...and its three rows
TREND_W, TREND_H = 132.0, 44.0
ORB_R = 20.0                 # how close to the middle of the orb a click counts as "talk"
SHADOW_SIDE, SHADOW_BOTTOM = 34.0, 40.0  # how far the shadow reaches past the notch


# --- text ------------------------------------------------------------------------
# name: (size in logical pixels, weight). Three steps of hierarchy: title,
# body (what you read) and small (the quiet rest).
_TYPE = {"title": (14, 600), "body": (15, 400), "small": (12.5, 400),
         "button": (13, 600), "key": (12, 400), "field": (18, 400), "live": (12.5, 600),
         "hero": (40, 350), "big": (24, 500), "delta": (15, 600)}
# Large letters look too far apart at their normal spacing, so they are pulled
# together a little (a fraction of the size). Small ones are left alone.
_TIGHTER = {"hero": -0.028, "big": -0.014, "field": -0.004}
_TABULAR = ("live",)  # "tabular figures": every digit takes the same room, so a ticking clock stays still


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


# --- what the notch says ----------------------------------------------------------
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
    steps: tuple[str, ...] = ()  # what is finished already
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
    run: str                     # the request that choosing it sends to Jarvis ("" = it only fills in, see below)
    detail: str = ""             # a few quiet words at the right
    glance: Glance | None = None  # an answer: shown large, right in the list
    sure: bool = False           # most likely what you mean: chosen from the start, so Enter takes it
    fill: str = ""               # what Tab puts in the box instead of `run` ("@Spotify ")...
    caret: int = -1              # ...and where the caret goes then (-1 = the end)


@dataclass(frozen=True)
class Card:
    """
    What the notch shows. kind:
      "status"   words: what Jarvis heard, is doing or answers
      "controls" the buttons of the resting notch: Talk, Type, Settings
      "input"    the command bar: what you type and what it finds
      "live"     the sliver while a timer runs: a ring and the time left
    A status card with a `glance` shows that answer large (or, if it is a
    level, as one bar), and its words under it.
    """
    kind: str = "status"
    title: str = ""
    timer: str = ""                   # live: how many more timers run ("+2")
    steps: tuple[str, ...] = ()       # what is finished already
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
    tags: tuple = ()                  # the apps tagged in the text (jarvis.tags.Tag: start, end, name)
    glance: Glance | None = None
    part: float = 0.0                 # live: how much of the time is left, 0..1

    def key(self) -> tuple:
        """Everything but the running timers and the caret."""
        return (self.kind, self.title, self.steps, self.lines, self.voice, self.foot, self.stop, self.copy, self.copied,
                self.buttons, self.text, self.selected, self.keys, self.results, self.pick, self.tags,
                self.glance)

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
    The notch's content for this moment, or None for none (the sliver).
      listening  your own words, live. Before you speak: the word "Listening",
                 or Jarvis's last reply, still readable, during the follow-up.
      thinking   what Jarvis is doing now, and the steps it has done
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
        # No seconds here, nor beside the steps (the owner's choice, 2026-12-31):
        # they are in the log ([timing] lines), and the orb shows it is busy.
        title = cut_short(snap.status or "Thinking", "title", TEXT_MAX - 60)
        done = tuple(cut_short(what, "small", TEXT_MAX - 60) for what in snap.steps[-MAX_STEPS:])
        if reply:
            return Card(title=title, steps=done, lines=reply, stop=True)
        # What you asked stands under the title until there are steps to show instead.
        you = wrap(caption, "body", TEXT_MAX)[:2] if caption and not done else ()
        return Card(title=title, steps=done, lines=you, voice="muted", stop=True)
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
    """The height of the words in the notch (no padding, no buttons)."""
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
    """Where the notch should be for a card, relative to the anchor. lead: where its orb sits."""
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
    The notch's shape for a card, centred on the spot where it rests. Widths
    come from a short list (WIDTHS): a notch that hugged its text exactly
    would twitch with every word of a live reply. at_least: don't get narrower
    than this.
    """
    if card is None:
        return CLOSED
    if card.kind == "controls":  # the orb stays where the sliver was; buttons come out on both sides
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
    title = width_of(card.title, "title")
    steps = [width_of(what, "small") + 16 for what in card.steps]  # 16: the tick before it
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
    lead: float = 0.0                # the orb's middle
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
    tone: np.ndarray = field(default_factory=lambda: TONES["idle"])


def plate_box(look: Look) -> tuple[float, float, float, float]:
    """The notch's (left, top, right, bottom) in the window, where it is now, without the curves beside its top."""
    return CX + look.left, 0.0, CX + look.right, look.height


def lead_point(look: Look) -> tuple[float, float]:
    """The middle of the orb: in the first row, or the middle of the sliver."""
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
    "orb" (the orb, or the whole sliver: clicking it talks),
    "pill" (the rest of the notch) or None (see-through).
    """
    if look is None or look.presence < 0.5:
        return None
    left, top, right, bottom = plate_box(look)
    if look.card is None or look.appear < 0.5:
        # The sliver is a small target, so the area that counts is a little bigger.
        return "orb" if left - 6 <= x <= right + 6 and top - 6 <= y <= bottom + 6 else None
    if look.card.kind == "live":  # the sliver with a timer in it is still the sliver
        return "orb" if left - 4 <= x <= right + 4 and top - 4 <= y <= bottom + 4 else None
    lx, ly = lead_point(look)
    if look.card.kind != "input" and has_lead(look.card) and math.hypot(x - lx, y - ly) <= ORB_R:
        return "orb"
    for name, x0, y0, x1, y1 in regions(look, look.card):
        near = 0 if name.startswith("pick") else 2  # rows touch each other; a round button gets a little extra
        if x0 - near <= x <= x1 + near and y0 - near <= y <= y1 + near:
            return name
    return "pill" if left <= x <= right and top <= y <= bottom else None


# --- the orb -----------------------------------------------------------------------------
# A state's look as one row of numbers, so one state cross-fades into the next:
# two colours (3 + 3: the lights' dim and bright ones), then how much of each
# pattern there is: your voice, working, Jarvis's voice, still, "!", the square,
# the timer's ring.
LISTEN, WORK, SPEAK, CALM, ALERT, HALT, CLOCK = range(6, 13)


def _tone(rgb: tuple, *parts: int) -> np.ndarray:
    tone = np.zeros(13, np.float32)
    tone[:6] = np.array(rgb, np.float32).reshape(-1) / 255
    tone[list(parts)] = 1
    return tone


TONES = {
    "idle":      _tone(style.ORB, CALM),
    "listening": _tone(style.ORB_VOICE, LISTEN),
    "thinking":  _tone(style.ORB_WORK, WORK),
    "speaking":  _tone(style.ORB, SPEAK),
    "replying":  _tone(style.ORB, CALM),
    "error":     _tone(style.ORB_WRONG, ALERT),
    "stopped":   _tone(style.ORB_OFF, HALT),
    "live":      _tone(style.ORB, CLOCK),
}
LIGHT_R = 13.0               # the ball's radius (it swells a little with a voice)
LEAD_W, LEAD_H = 56.0, 44.0  # the patch it is drawn in, with room for its glow
_TRAVEL = 16                 # sixtieths of a second a sound takes from the middle of the ball to its edge


@dataclass
class Meter:
    """The orb's moving parts, fed by indicator.py each frame."""
    level: float = 0.0                       # loudness now, smoothed (0..1)
    history: np.ndarray = field(default_factory=lambda: np.zeros(_TRAVEL + 1, np.float32))  # newest first
    time: float = 0.0                        # seconds the patterns have been moving
    part: float = 0.0                        # how much of a running timer is left (0..1)
    _since: float = 0.0

    def advance(self, dt: float, level: float, moving: bool = True) -> None:
        dt = min(dt, 0.25)  # after a stall, don't jump
        tau = 0.04 if level > self.level else 0.14  # rise fast, fall slower, like a meter needle
        self.level += (level - self.level) * (1 - math.exp(-dt / tau))
        if not moving:  # reduced motion: the ball gets brighter with the voice, and nothing travels
            self.history[:] = self.level
            return
        self.time += dt
        # A short history of loudness, always 60 values a second, so every
        # frame rate draws the same rings.
        self._since += dt
        steps = int(self._since * 60)
        if steps:
            self._since -= steps / 60
            self.history = np.concatenate((np.full(steps, self.level, np.float32), self.history))[:_TRAVEL + 1]


@functools.lru_cache(maxsize=4)
def _lights(k: float) -> tuple:
    """
    Where the lights are, at screen scale k. They stand a whole number of
    screen pixels apart: otherwise some would be sharp and their neighbours
    smeared over two pixels.
    Returns (columns' and rows' distance from the middle, in ball radii when
    divided by LIGHT_R; for every pixel of the patch which light is nearest
    and how far off its middle it is; each pixel's distance from the ball's middle).
    """
    pitch = max(3, round(2.75 * k))
    w, h = round(LEAD_W * k / 2), round(LEAD_H * k / 2)  # half the patch
    many = math.ceil((LIGHT_R + 3) * k / pitch)
    ax, ay = np.arange(-w, w + 1), np.arange(-h, h + 1)
    ix, iy = np.rint(ax / pitch), np.rint(ay / pitch)
    off = np.hypot((ax - ix * pitch)[None, :], (ay - iy * pitch)[:, None]).astype(np.float32)
    off[np.abs(iy) > many] = 99  # outside the ball: never lit
    off[:, np.abs(ix) > many] = 99
    side = 2 * many + 1
    nearest = ((np.clip(iy, -many, many) + many)[:, None] * side + np.clip(ix, -many, many) + many).astype(np.intp)
    at = (np.arange(-many, many + 1) * pitch / k).astype(np.float32)
    far = (np.hypot(ax[None, :], ay[:, None]) / k).astype(np.float32)
    return at, pitch, nearest, off, far


# The signs drawn in lights, as (column, row) from the middle.
_EXCLAMATION = ((0, -2), (0, -1), (0, 0), (0, 2))
_SQUARE = tuple((x, y) for x in (-1, 0, 1) for y in (-1, 0, 1))


def _shine(at: np.ndarray, radius: float, meter: Meter, tone: np.ndarray) -> np.ndarray:
    """How bright each light is (0..1), a square of numbers: every pattern in use, by its weight."""
    u, v = np.clip(at / radius, -1, 1)[None, :], np.clip(at / radius, -1, 1)[:, None]
    r = np.minimum(np.hypot(u, v), 1.0)
    z = np.sqrt(1 - r * r)  # how far this spot of the ball comes towards you: 1 in the middle, 0 at the edge
    t, total = meter.time, np.zeros((len(at), len(at)), np.float32)
    listen, work, speak, calm, alert, halt = (float(w) for w in tone[LISTEN:CLOCK])
    if listen > 0.01:
        # What the middle shows now, the edge shows a quarter of a second later.
        heard = np.interp(r, np.linspace(0, 1, _TRAVEL + 1), meter.history)
        # Rings that run outwards, a little uneven, like a drop falling into water.
        bent = r + 0.05 * np.sin(2 * np.arctan2(v, u) + 1.9 * t)
        rings = (0.5 + 0.5 * np.cos(TAU * (1.25 * bent - 1.9 * t))) ** 1.6
        breath = 0.10 * (0.5 + 0.5 * np.sin(2.6 * t - 3.5 * r))  # so it is clearly awake while you are silent
        total += listen * (0.10 + 0.14 * z + breath + heard * (0.14 + 1.05 * rings))
    if work > 0.01:
        # Two bands that wind round the ball from top to bottom, like a barber's pole.
        turned = np.arctan2(u, z + 0.05) + 1.3 * np.arcsin(np.broadcast_to(v, r.shape)) - 3.4 * t
        total += work * (0.10 + 0.08 * z + 0.95 * np.clip(np.sin(turned * 2), 0, 1) ** 1.8 * (0.30 + 0.70 * z))
    if speak > 0.01:
        wave = 0.62 * meter.level * np.sin(4.6 * u - 8.0 * t) * (1 - u * u)
        total += speak * (0.13 + 0.10 * z + 0.92 * np.exp(-np.square((v - wave) / (0.17 + 0.16 * meter.level))))
    if calm + alert + halt > 0.01:
        lit = np.clip(0.46 - 0.30 * u - 0.46 * v, 0, 1) * (0.45 + 0.55 * z)  # a lamp above and to the left
        total += calm * (0.14 + 1.15 * lit) + (alert + halt) * (0.05 + 0.24 * lit)
        middle = len(at) // 2
        for sign, amount in ((_EXCLAMATION, alert), (_SQUARE, halt)):
            for x, y in sign:
                total[middle + y, middle + x] += amount
    return np.clip(total, 0, 1)


def paint_orb(k: float, meter: Meter, tone: np.ndarray, opened: float = 1.0) -> np.ndarray:
    """
    The orb as a premultiplied H x W x 4 picture (0..1, red first), its middle
    in the picture's middle pixel. opened: 0..1, how far the notch has opened:
    the lights come on from the middle outwards.
    """
    at, pitch, nearest, off, far = _lights(k)
    voice = float(tone[LISTEN] + tone[SPEAK])
    radius = max(0.5, (LIGHT_R + 1.8 * meter.level * voice) * opened)
    there = min(1.0, float(tone[LISTEN:CLOCK].sum()))  # 0 while a timer's ring stands here instead
    power = _shine(at, radius, meter, tone)
    r = np.hypot(at[None, :], at[:, None])
    inside = np.clip((radius - r) * k / pitch + 0.5, 0, 1) * there
    dim, bright = tone[:3], tone[3:6]
    # Dim lights have the deep colour, stronger ones the bright one, and the strongest turn white.
    colour = dim + (bright - dim) * np.clip(power * 1.7, 0, 1)[..., None]
    colour = colour + (1 - colour) * (np.clip((power - 0.55) / 0.45, 0, 1) ** 1.4)[..., None]
    # A light is smaller towards the edge of the ball, where it faces away from you.
    size = (0.27 + 0.23 * power ** 0.6) * (1 - 0.22 * np.square(np.minimum(r / radius, 1))) * pitch
    solid = inside * (0.34 + 0.66 * power ** 0.7)
    cover = np.clip(0.5 + size.reshape(-1)[nearest] - off, 0, 1) * solid.reshape(-1)[nearest]
    # The glow on the black round it: faint, and stronger with a voice.
    work = float(tone[WORK] + tone[ALERT])
    glow = np.exp(-np.square(np.maximum(far - radius * 0.7, 0) / 5.0)) * there * opened ** 3
    glow = glow * (0.05 + 0.10 * work + voice * (0.09 + 0.26 * meter.level))
    out = np.empty((*far.shape, 4), np.float32)
    haze = dim * 0.5 + bright * 0.5
    out[..., :3] = haze * (glow * (1 - cover))[..., None] + colour.reshape(-1, 3)[nearest] * cover[..., None]
    out[..., 3] = glow * (1 - cover) + cover
    return out


def paint_sliver(xs: np.ndarray, ys: np.ndarray, k: float, tone: np.ndarray, boot: float | None) -> np.ndarray | None:
    """What the closed notch shows, as a premultiplied picture: how far the start-up is, or that listening is paused."""
    def cover(x0: float, y0: float, x1: float, y1: float, strength: float) -> np.ndarray:
        return np.clip(0.5 - _box(xs, ys, x0, y0, x1, y1, 1.0) * k, 0, 1) * strength

    if boot is not None:  # a short line that fills
        light = np.maximum(cover(-20, -1, 20, 1, 0.22), cover(-20, -1, -20 + 40 * min(max(boot, 0.05), 1.0), 1, 0.95))
    elif tone[HALT] > 0.5:
        light = np.maximum(cover(-3.5, -2, -1.5, 2, 0.75), cover(1.5, -2, 3.5, 2, 0.75))
    else:
        return None
    return np.repeat(light[..., None], 4, axis=2)


def _rgb(rgb) -> np.ndarray:
    return np.array(rgb, np.float32) / 255


_COLOURS = {"jarvis": _rgb(style.TEXT), "you": _rgb(style.YOU), "muted": _rgb(style.MUTED),
            "accent": _rgb(style.ACCENT), "ink": _rgb(style.INK), "select": _rgb(style.ACCENT_DIM),
            "white": _rgb((255, 255, 255)), "good": _rgb(style.GREEN), "bad": _rgb(style.RED)}
# A control on the notch is white light laid over it, not a colour of its
# own: at rest, under the mouse, pressed.
_RAISED, _HOVER, _DOWN = 0.13, 0.22, 0.32

def _corner(r: float, hw: float, hh: float) -> tuple[float, float]:
    """
    The "continuous" corner that looks like radius r: (how far from the edge
    it starts bending, the exponent of its curve). A circle has exponent 2 and
    starts bending abruptly at r. Starting 28% earlier with a slightly higher
    exponent removes that jolt while passing through the same diagonal point.
    A shape with no room to start earlier keeps a circle.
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


def _notch(xs, ys, left: float, right: float, bottom: float) -> np.ndarray:
    """
    Distance from the edge of the notch (negative inside). It is a rounded
    rectangle whose upper corners lie far above the screen, plus on each side
    a small curve that leads its wall into the edge of the screen.
    """
    d = _box(xs, ys, left, -200.0, right, bottom, _lower_corner(right - left, bottom), smooth=True)
    f = _flare(bottom)
    # Each curve is the space between the wall, the screen's edge and a circle
    # of radius f. Lower down there is only the wall, so it stops there.
    out = np.minimum(np.maximum(left - xs, xs - right), f)  # how far to the side of the wall
    curve = f - np.hypot(out - f, ys - f)
    return np.minimum(d, np.where((out > -2) & (ys < f), curve, 99.0))


def _lower_corner(width: float, height: float) -> float:
    """The lower corners' radius: they start bending 28% earlier than that (see _corner), below the upper curves."""
    return min(CORNER, (height - _flare(height)) / 1.28, width / 2)


def _flare(height: float) -> float:
    return min(FLARE, height * 0.36)


def _union(a: tuple | None, b: tuple | None) -> tuple | None:
    """The smallest rectangle holding both (either may be None)."""
    if a is None or b is None:
        return a or b
    return min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])


class _Grid:
    """
    Points at which a notch is worked out, "squeezed": everything about a
    notch happens near its corners. Every column in the long straight middle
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
      surface  the notch's outline and shadow. Redrawn only while its shape changes.
      base     surface + words. Redrawn when the words change (or the timer ticks).
      moving   the orb and the time ring, laid on top.

    After each call, `dirty` is the rectangle of pixels (left, top, right,
    bottom) that changed, or None if the frame is identical to the last one.
    indicator.py hands only that rectangle to Windows, or nothing at all.

    What keeps it fast on a high-resolution screen, where a tall card is close
    to a million pixels (numpy alone would need 100 ms a frame):
      * The shadow is worked out on a small picture, one point per `step`
        screen pixels, and enlarged by PIL, whose loops are written in C. Soft
        things lose nothing by that.
      * The notch is plain black, so inside it there is nothing to work out.
        Only the 2-3 pixels of its outline are mixed.
      * Shapes are worked out "squeezed" (see _Grid): the long straight middle
        of a notch is one column repeated, so a tall card costs the same as
        a small one.
    """

    def __init__(self, k: float = 1.0) -> None:
        self.k = k
        set_scale(k)
        self.w, self.h = round(CW * k), round(CH * k)
        # Each pixel's position in logical pixels: this is where the scale goes in.
        self._xs = ((np.arange(self.w, dtype=np.float32) + 0.5) / k)[None, :]
        self._ys = ((np.arange(self.h, dtype=np.float32) + 0.5) / k)[:, None]
        self.step = max(2, round(2.67 * k))                 # screen pixels per point of the small shadow picture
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
                    look.hover, look.pressed, round(look.scroll, 1),
                    None if look.reveal == math.inf else round(look.reveal, 1),
                    None if look.level is None else round(look.level, 3))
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
        if look.card is not None and look.card.kind == "live":
            opened = max(opened, look.appear)  # low, but it does show its ring
        # The orb makes room for a large answer, and fades as that comes and goes.
        shown = has_lead(look.card) * look.fade + has_lead(look.old_card or look.card) * (1 - look.fade)
        clock = self._ring(look, ring) if opened > 0.95 and look.appear > 0.5 else None
        weights = tuple(np.round(look.tone, 2).tolist())
        alive = weights[LISTEN] or weights[WORK] or weights[SPEAK]
        moving_key = (round(lx * self.k), round(ly * self.k), round(opened, 2), weights,
                      (round(meter.time, 3), round(float(meter.history.sum()), 2)) if alive else None,
                      None if clock is None else (round(clock[0] * self.k), round(clock[1] * self.k), clock[2],
                                                  round(clock[3] * TAU * clock[2] * self.k), clock[4]),
                      None if boot is None else round(boot, 2), round(look.presence, 2), round(shown, 2),
                      round(meter.part, 3) if weights[CLOCK] else None)
        if moving_key != self._moving_key:
            old = self._moving_area
            self._copy(old)  # take the old moving parts off again
            self._moving_area = self._lay_lead(meter, look, lx, ly, opened, boot, shown)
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
        """Work out the notch's shape: its sharp outline at full size, its shadow on the small grid."""
        k, n = self.k, self.step
        left, top, right, bottom = box = plate_box(look)
        flare = _flare(bottom)
        reach = CORNER * 1.28 + 2  # how far the corners' influence goes

        # The shadow lifts an open notch off the page. The thin sliver has
        # hardly any, and a bigger surface floats higher: its shadow is softer
        # and falls further.
        x0 = max(0, self._px(left - SHADOW_SIDE)) // n * n
        cols = -(-(min(self.w, self._px(right + SHADOW_SIDE)) - x0) // n)
        rows = -(-min(self.h, self._px(bottom + SHADOW_BOTTOM)) // n)
        small = _Grid((x0 + (np.arange(cols, dtype=np.float32) + 0.5) * n) / k,
                      (np.arange(rows, dtype=np.float32) + 0.5) * n / k, box, reach + 14)
        size = min(1.0, bottom / ROW)
        tall = min(1.0, max(0.0, (bottom - ROW) / 160))

        def shadow(shift: float, soft: float, strength: float) -> np.ndarray:
            far = _box(small.xs, small.ys, left, -200.0, right, bottom + shift, _lower_corner(right - left, bottom), smooth=True)
            return strength * np.exp(-np.square(np.maximum(far + soft * 0.6, 0) / soft))

        shade = 1 - (1 - shadow(1.0, 4.0, 0.22 * size)) * (1 - shadow(2 + 5 * size + 3 * tall, 7 + 9 * size + 5 * tall, 0.28 * size))
        shade = Image.fromarray((small.spread(shade) * 255 + 0.5).astype(np.uint8))
        x1, y1 = min(x0 + cols * n, self.w), min(rows * n, self.h)
        self._area = (x0, 0, x1, y1)
        self._shade = np.asarray(shade.resize((cols * n, rows * n), Image.Resampling.BILINEAR))[:y1, :x1 - x0]

        # The outline at full size.
        px0, px1 = max(0, int((left - flare) * k)), min(self.w, int((right + flare) * k) + 1)
        py1 = min(self.h, int(bottom * k) + 1)
        self._plate = (px0, 0, px1, py1)
        fine = _Grid(self._xs[0, px0:px1], self._ys[:py1, 0], box, reach)
        d = _notch(fine.xs, fine.ys, left, right, bottom)
        cover = np.clip(0.5 - d * k, 0.0, 1.0)
        # A hairline of light just inside the edge, so black on a black page still has a shape.
        line = np.clip(1.0 - np.abs(d + 0.6) * min(k, 1.7), 0.0, 1.0) * 0.13
        # Pixels that are a mix of things, as a list: where, how solid, how lit.
        ys, xs = np.nonzero(fine.spread(((cover > 0) & (cover < 1)) | (line > 0.004)))
        r, c = fine.row[ys], fine.column[xs]
        cover, line = cover[r, c], line[r, c]
        shade = self._shade[np.minimum(ys, y1 - 1), np.minimum(xs + px0 - x0, x1 - x0 - 1)] / 255
        lit = line * cover * 255
        self._edge = (ys * self.w + xs + px0,
                      np.stack([lit, lit, lit, (cover + shade * (1 - cover)) * 255], axis=1).astype(np.float32) + 0.5)
        # Which pixels are the body: everything in the straight middle rows,
        # and in the rows with a curve the ones inside it.
        self._fine, self._cover = fine, np.clip(0.5 - d * k, 0.0, 1.0)  # words and buttons stay inside it (_over)
        self._bends = [(0, min(int((flare + 1) * k) + 1, py1)), (max(0, py1 - int(reach * k) - 1), py1)]
        self._inside = [fine.spread(d < 0, slice(a, b)) for a, b in self._bends]
        self._walls = max(0, round((left * k) - px0)), min(px1, round(right * k)) - px0

    def _lay_body(self, look: Look) -> None:
        """Shadow, body and outline onto the base."""
        x0, y0, x1, y1 = self._area
        px0, _, px1, py1 = self._plate
        whole = self._base.view(np.uint32)[..., 0]  # a pixel is 4 bytes; seen as one number it moves in one go
        np.left_shift(self._shade, 24, out=whole[y0:y1, x0:x1], dtype=np.uint32, casting="unsafe")
        black, plate = np.uint32(0xFF000000), whole[:py1, px0:px1]
        (_, upper), (lower, _) = self._bends
        if upper < lower:
            plate[upper:lower, self._walls[0]:self._walls[1]] = black
        for (a, b), inside in zip(self._bends, self._inside):
            np.copyto(plate[a:b], black, where=inside)
        at, pixels = self._edge
        self._base.reshape(-1, 4)[at] = pixels
        if look.presence < 0.995:
            area = self._base[y0:y1, x0:x1]
            area[...] = area * look.presence + 0.5

    def _draw_base(self, look: Look) -> None:
        if self._base_area is not None:
            bx0, by0, bx1, by1 = self._base_area
            self._base[by0:by1, bx0:bx1] = 0  # wipe what the last base covered
        self._base_area = self._area
        self._lay_body(look)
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
                  shown: float = 1.0) -> tuple | None:
        """The orb, a timer's ring, or what the sliver has to say."""
        # The middle is a whole pixel, so the lights stay sharp (see _lights).
        mx, my = round(lx * self.k - 0.5), round(ly * self.k - 0.5)
        half_w, half_h = round(LEAD_W * self.k / 2), round(LEAD_H * self.k / 2)
        x0, y0 = mx - half_w, my - half_h
        area = None
        if opened > 0.02 and look.tone[LISTEN:CLOCK].max() > 0.01:
            area = self._lay_over(paint_orb(self.k, meter, look.tone, opened) * (look.presence * shown), x0, y0)
        xs = ((np.arange(2 * half_w + 1, dtype=np.float32) + x0 + 0.5) / self.k - lx)[None, :]
        ys = ((np.arange(2 * half_h + 1, dtype=np.float32) + y0 + 0.5) / self.k - ly)[:, None]
        if opened < 0.99 and (closed := paint_sliver(xs, ys, self.k, look.tone, boot)) is not None:
            area = _union(area, self._lay_over(closed * ((1 - opened) * look.presence), x0, y0))
        if look.tone[CLOCK] * opened > 0.01:  # a timer: what is left of its ring
            band = np.clip((1.15 - np.abs(np.hypot(xs, ys) - 5.2)) * self.k + 0.5, 0.0, 1.0)
            turn = (np.arctan2(xs, -ys) / TAU) % 1.0
            left = np.clip((meter.part - turn) * TAU * 5.2 * self.k + 0.5, 0, 1)
            a = (band * (0.18 + 0.82 * left) * look.tone[CLOCK] * opened * look.presence)[..., None]
            colour = 1 + (look.tone[3:6] - 1) * left[..., None]
            area = _union(area, self._lay_over(np.concatenate([colour * a, a], axis=2).astype(np.float32), x0, y0))
        return area

    def _ring(self, look: Look, ring: float) -> tuple[float, float, float, float, bool] | None:
        """(centre x, centre y, radius, how much is lit, is Jarvis speaking), or None for no ring."""
        card = look.card
        if not 0.004 < ring < 0.995 or card is None or card.kind != "status" or is_level(card):
            return None
        speaking = bool(look.tone[SPEAK] > 0.5)
        for name, x0, y0, x1, y1 in regions(look, card):
            if name in ("stop", "copy"):
                return (x0 + x1) / 2, (y0 + y1) / 2, ACTION_R - 0.9, ring, speaking
        return (*lead_point(look), 17.5, ring, speaking)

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
                self._text(card.timer, "key", left + 37 + width_of(card.title, "live"), mid, _COLOURS["muted"], alpha, right)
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
            y += TITLE_H + (2 if card.steps or card.lines else 0)
        for what in card.steps:
            mid = y + STEP_H / 2
            self._icon("done", x + 5, mid, _COLOURS["muted"], alpha * 0.9, scale=0.66)
            self._text(what, "small", x + 16, mid, _COLOURS["muted"], alpha, room)
            y += STEP_H
        if card.lines:
            self._lines(card, look, x, y, room, alpha)
            y += visible_lines(card) * BODY_H
        if card.foot:
            self._text(card.foot, "small", x, y + 2 + STEP_H / 2, _COLOURS["muted"], alpha, room)
        self._buttons(card, look, alpha)

    def _hero(self, card: Card, look: Look, alpha: float) -> None:
        """An answer you can read without reading: what it is, the value, one quiet line, and the trend."""
        g = card.glance
        left, top, right, _ = plate_box(look)
        x, y, room = left + HERO_X, top + PAD_Y + 4, right - HERO_X
        if g.label:
            self._text(g.label, "small", x, y + HERO_LABEL / 2, _COLOURS["muted"], alpha, right - RIGHT_ROOM)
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
            self._text(g.detail, "small", x, y + HERO_DETAIL / 2, _COLOURS["muted"], alpha, room)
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
                           _COLOURS["jarvis"] if hot or card.copied else _COLOURS["muted"], alpha, scale=0.95)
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
            self._shape(right - 9, by, right - 6, by + bar, 1.5, _COLOURS["muted"], alpha * 0.45)

    def _controls(self, card: Card, look: Look, alpha: float) -> None:
        """The resting notch's buttons, each with the key that does the same thing."""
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
                self._text(key, "key", x0 + 38 + width_of(word, "title"), mid + 0.5, _COLOURS["muted"], alpha, x1 + 4)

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
            self._text("Ask, open or @ an app", "field", x + 3, y + FIELD_LINE / 2, _COLOURS["muted"], alpha, room)
        for row, (a, b) in enumerate(spans[first:first + 4]):
            ly = y + row * FIELD_LINE
            if card.selected and card.selected[0] < b and card.selected[1] > a:
                s0, s1 = max(card.selected[0], a), min(card.selected[1], b)
                self._shape(x + width_of(card.text[a:s0], "field"), ly,
                            x + width_of(card.text[a:s1], "field"), ly + FIELD_LINE, 4, _COLOURS["select"], alpha)
            # The words in white and each tag in Jarvis's colour. Drawn piece by
            # piece where they stand anyway, so the caret and the mouse still fit.
            at_x = a
            for tag in (*(t for t in card.tags if t.start < b and t.end > a), None):
                start, end = (b, b) if tag is None else (max(tag.start, a), min(tag.end, b))
                for part, end_part, colour in ((at_x, start, "you"), (start, end, "accent")):
                    px = x + width_of(card.text[a:part], "field")
                    if tag is not None and colour == "accent" and part == tag.start:
                        # The @ is exactly as wide as a small icon: the app's own takes its place.
                        side = width_of("@", "field")
                        if (icon := app_icons.get(tag.name, self._px(side - 1))) is not None:
                            self._picture(icon, px, ly + (FIELD_LINE - side + 1) / 2 + 1, alpha)
                            part, px = part + 1, px + side + 1
                    self._text(card.text[part:end_part], "field", px, ly + FIELD_LINE / 2, _COLOURS[colour], alpha, room)
                at_x = end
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
            self._icon("enter", x1 - 18, mid, _COLOURS["muted"], alpha, scale=0.85)
            room -= 24
        if r.glance is not None:
            g = r.glance
            self._text(g.label, "small", x, y0 + 17, _COLOURS["muted"], alpha, room)
            self._text(g.value, "big", x - 1, y0 + 42, _COLOURS["jarvis"], alpha, room)
            if g.detail:
                self._text(g.detail, "small", x + width_of(g.value, "big") + 12, y0 + 44, _COLOURS["muted"], alpha, room)
            if g.icon in pictures.WEATHER:
                self._picture(pictures.weather(g.icon, self._px(24)), x0 + 5, mid - 12, alpha)
            return
        icon = app_icons.get(r.title, self._px(APP_ICON)) if r.kind == "app" else None
        if icon is not None:
            self._picture(icon, x0 - INSET + LEAD_X + 1 - APP_ICON / 2, mid - APP_ICON / 2, alpha)
        else:
            self._icon(r.kind, x0 - INSET + LEAD_X + 1, mid, _COLOURS["jarvis"] if chosen else _COLOURS["muted"], alpha)
        detail = width_of(r.detail, "small") if r.detail else 0
        if r.detail:
            self._text(r.detail, "small", room - detail, mid, _COLOURS["muted"], alpha, room + 2)
        self._text(cut_short(r.title, "body", room - detail - 16 - x), "body", x, mid, _COLOURS["jarvis"], alpha, room)

    # -- drawing tools --
    def _over(self, colour, cover, px: int, py: int) -> None:
        """Lay a colour, at the opacity in `cover`, on the base at window pixel (px, py), inside the notch only."""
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
    for i in range(75):  # let the orb reach a typical moment
        meter.advance(1 / 60, level * (0.45 + 0.55 * abs(math.sin(i * 0.45) * math.sin(i * 0.115 + 1))))
    meter.part = card.part if card else 0.0
    return straight_rgba(Renderer(k).frame(meter, look_for(card, mode, **extra), ring, boot))
