"""
indicator.py: Jarvis's on-screen overlay. ONE element, top centre of the screen.

The look (Orb design, 2026-12-16, modelled on how OpenAI's Skydive overlay
behaves; watched 2026-12-16. Nothing of OpenAI's is copied: the mark in the
orb is Jarvis's own dial, the colours are Jarvis's cyan):

                 ( glowing orb )          <- a soft, rippling blob of light
         [ Opening excalidraw.com  (■) ]  <- a frosted pill: what Jarvis is doing
         [ Excalidraw's open.           ]    and, below it, Jarvis's text reply

- The ORB carries the state without words: small and pale at rest; pale and
  rippling with your voice while listening (it lights up as you speak);
  vivid cyan, swirling, glowing and glimmering while Jarvis thinks or acts;
  red on an error, grey when stopped.
- The PILL carries the words: a short task title (the tool label, with its
  target: "Opening excalidraw.com"), a timer, and Jarvis's reply as text.
  Replies stay on screen long enough to read, then the pill tucks back into
  the orb. Click a reply to dismiss it.
- At rest only the small orb shows. Hover it and the pill offers three
  buttons: talk (mic), type (keyboard) and Settings (gear). Typing happens
  inside the same pill: no separate box. Click the orb itself to talk (or to
  stop Jarvis while it is busy). Drag the orb to move it; the place is saved
  in data/orb.json (Settings > "Overlay position" resets it).

Why it looks like glass: the window is drawn with per-pixel transparency
(UpdateLayeredWindow), and the pill's glass is a blurred copy of the screen
behind it (captured a few times a second), tinted light or dark to match what
is behind (light glass over light pages, dark glass over dark apps), so it
reads like frosted glass instead of a flat sticker.
Why it moves smoothly: every size and fade is a spring (see Spring), so a
change mid-animation bends the motion instead of jumping.

The window is non-activating (never steals focus from your work) and hidden
from screenshots (WDA_EXCLUDEFROMCAPTURE), so look_at_screen and the glass
capture never see it. Typing needs keyboard focus, so a tiny, invisible text
field window takes the keys while the pill is in typing mode, and the pill
draws what is in it.
"""

import ctypes
from ctypes import wintypes
import functools
import json
import math
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from jarvis import stop
from jarvis.voice.glitches import GlitchLog

TAU = 2 * math.pi
# Drawing refused by Windows skips a frame; this logs that at most once a
# minute instead of 60 times a second (see glitches.py and tick() in _run).
_glitches = GlitchLog("hud")

# --- shared state written by voice/brain threads, read by the overlay thread ---
_state_lock = threading.Lock()
state = "idle"  # idle | listening | thinking | speaking | replying | stopped | error
_status_text = ""  # the task title, e.g. "Opening excalidraw.com"
_caption_text = ""  # your live words while listening / the request while thinking / the spoken sentence
_reply_text = ""  # Jarvis's text reply (text mode), kept on screen until read
_reply_until = 0.0  # monotonic time until which an idle overlay keeps showing the reply
_thinking_started: float | None = None
mic_rms = 0.0  # loudness of the latest microphone chunk, 0..1 of full scale
_speech: tuple[float, np.ndarray, float] | None = None
_talk_handler = None  # what clicking the orb or mic does (set by main.py)
_type_handler = None  # what pressing Enter in the typing pill does with the text (set by main.py)


def set_talk_handler(fn) -> None:
    """Register the function the orb and the mic button call."""
    global _talk_handler
    _talk_handler = fn


_typing_requested = threading.Event()  # the type key was tapped (hotkey.py's thread)


def request_typing() -> None:
    """Open the typing box (the type key, Right Ctrl). Safe from any thread:
    the overlay's own thread picks it up on its next frame (<= 50 ms)."""
    _typing_requested.set()


def set_type_handler(fn) -> None:
    """Register the function that gets the text typed into the pill (fn(text))."""
    global _type_handler
    _type_handler = fn


def set_state(new_state: str) -> None:
    """Switch the overlay's mode and track when thinking started (for the timer)."""
    global state, _thinking_started
    with _state_lock:
        if new_state == "thinking" and state != "thinking":
            _thinking_started = time.monotonic()
        elif new_state in ("idle", "listening", "stopped", "error"):
            _thinking_started = None
        state = new_state


def get_state() -> str:
    with _state_lock:
        return state


def set_status(label: str) -> None:
    """Set the pill's title: what Jarvis is doing ("Opening excalidraw.com")."""
    global _status_text
    with _state_lock:
        _status_text = (label or "").strip()


def set_caption(text: str) -> None:
    """Set the secondary line: your words while listening/thinking, the sentence being spoken."""
    global _caption_text
    with _state_lock:
        _caption_text = " ".join((text or "").split())


def reading_seconds(text: str) -> float:
    """
    How long to leave a text reply on screen: a moment to notice it plus
    about 220 words a minute (a comfortable reading pace).
    """
    return 1.0 + 0.27 * len(text.split())


def set_reply(text: str) -> None:
    """
    Show Jarvis's text reply (text mode). It stays after the conversation
    ends for its reading time. An empty text clears it at once.
    """
    global _reply_text, _reply_until
    text = " ".join((text or "").split())
    with _state_lock:
        _reply_text = text
        _reply_until = time.monotonic() + reading_seconds(text) + 0.6 if text else 0.0


def set_speech(samples: np.ndarray, rate: int) -> None:
    """Precompute a 30 ms loudness envelope just before audio playback begins (voice mode)."""
    global _speech
    if samples.ndim > 1:
        samples = samples.mean(axis=1)
    frame = max(1, int(rate * 0.03))
    usable = len(samples) // frame * frame
    if usable == 0:
        return
    rms = np.sqrt((samples[:usable].reshape(-1, frame) ** 2).mean(axis=1))
    peak = float(rms.max()) or 1.0
    _speech = (time.monotonic(), rms / peak, 0.03)


def clear_speech() -> None:
    global _speech
    _speech = None


def _speech_level() -> float:
    snap = _speech
    if snap is None:
        return 0.0
    start, env, step = snap
    i = int((time.monotonic() - start) / step)
    return float(env[i]) if 0 <= i < len(env) else 0.0


def _speech_progress() -> float | None:
    """How far through the clip being spoken Jarvis is (0..1), or None if not speaking."""
    snap = _speech
    if snap is None:
        return None
    start, env, step = snap
    return min(max((time.monotonic() - start) / (len(env) * step), 0.0), 1.0)


@dataclass(frozen=True)
class Snapshot:
    """Everything the other threads told the overlay, read in one go."""
    state: str
    status: str
    caption: str
    reply: str
    reply_until: float
    thinking_started: float | None


def _snapshot() -> Snapshot:
    with _state_lock:
        return Snapshot(state, _status_text, _caption_text, _reply_text, _reply_until, _thinking_started)


# --- motion: springs ------------------------------------------------------------
class Spring:
    """
    A value that follows its target like a damped spring (Apple's fluid-
    interface model, WWDC 2018). Two knobs instead of physics constants:
      response: roughly how many seconds it takes to get there (lower = snappier);
      damping:  1.0 = arrives without overshooting (the calm default),
                below 1 = overshoots a little and settles.
    Why not a fixed-length tween: a tween restarts from its start when the
    target changes mid-way, which shows as a jump. A spring keeps its current
    position and speed and simply heads somewhere new, so motion never breaks.
    """

    def __init__(self, value: float, response: float, damping: float = 1.0) -> None:
        self.value = self.target = float(value)
        self.velocity = 0.0
        self.response, self.damping = response, damping

    def step(self, dt: float) -> float:
        if self.response <= 0:  # animations off: be there at once
            self.value, self.velocity = self.target, 0.0
            return self.value
        stiffness = (TAU / self.response) ** 2
        friction = 4 * math.pi * self.damping / self.response
        # Small fixed steps keep a stiff spring stable even after a slow frame.
        steps = max(1, math.ceil(min(dt, 0.1) / (1 / 240)))
        h = min(dt, 0.1) / steps
        for _ in range(steps):
            self.velocity += (-stiffness * (self.value - self.target) - friction * self.velocity) * h
            self.value += self.velocity * h
        return self.value

    def settled(self, tolerance: float = 0.01) -> bool:
        return abs(self.value - self.target) < tolerance and abs(self.velocity) < tolerance * 4


def _animations_on() -> bool:
    """Windows' own "Animation effects" switch (Settings > Accessibility > Visual effects)."""
    on = ctypes.c_int(1)
    ctypes.windll.user32.SystemParametersInfoW(0x1042, 0, ctypes.byref(on), 0)  # SPI_GETCLIENTAREAANIMATION
    return bool(on.value)


# --- geometry -------------------------------------------------------------------
_CW, _CH = 640, 214          # the window; everything outside the orb and pill is see-through
_ORB_CX, _ORB_CY = _CW / 2, 50.0  # the orb's centre in the window
# The window sits a little above the top of the work area, so the orb's centre
# lands this far below it: just under the title bars, like Skydive's.
_ORB_SCREEN_Y = 30
_PATCH = 100                 # the square the orb, its glow and its sparkles are drawn in
_R_IDLE, _R_HOVER, _R_LISTEN, _R_ACTIVE = 11.0, 13.0, 20.0, 22.0  # orb radius per situation (px)
_PILL_TOP = _ORB_CY + 18     # the pill's top edge: tucked under the orb's lower half
_PILL_H1 = 32                # a one-row pill
_PAD_X = 16                  # text inset from the pill's ends
_TITLE_H, _BODY_H = 18, 19   # row heights: the title row, each body line
_PAD_Y = 8                   # space above the first row and below the last
_TEXT_W = 460                # most text per line (px)
_MAX_BODY = 4                # most reply lines shown at once
_STOP_R = 9                  # the round Stop button
_PILL_MIN, _PILL_MAX = 30, _CW - 40
_INPUT_W = 420               # the typing pill's width
_SEND_R = 11                 # its send button
_BUTTON_GAP = 34             # distance between the idle controls (mic, keyboard, gear)
_FPS = 60
_ORB_POS = Path(__file__).resolve().parents[2] / "data" / "orb.json"


# --- text -----------------------------------------------------------------------------
@functools.lru_cache(maxsize=None)
def _font(kind: str) -> ImageFont.FreeTypeFont:
    """
    Segoe UI, the Windows system font, at 13 px: semibold for the title,
    regular for the reply (Apple's advice: hierarchy from weight, not size or
    capitals; start from the platform font, tuned for reading at small sizes).
    The icons come from Segoe Fluent Icons, Windows 11's own icon font, so
    they match the rest of the system.
    """
    files = {"title": "seguisb.ttf", "body": "segoeui.ttf", "icon": "SegoeIcons.ttf"}
    sizes = {"title": 13, "body": 13, "icon": 15}
    return ImageFont.truetype(files[kind], sizes[kind])


_ICONS = {"mic": "", "keys": "", "gear": "", "send": ""}


def wrap_lines(text: str, font: ImageFont.FreeTypeFont, max_w: int) -> list[str]:
    """Split text into lines no wider than max_w px, breaking between words."""
    return list(_wrap_cached(text, font, max_w))


# The overlay lays its text out 60 times a second but the text changes only a
# few times a second, so measuring is cached.
@functools.lru_cache(maxsize=256)
def _wrap_cached(text: str, font: ImageFont.FreeTypeFont, max_w: int) -> tuple[str, ...]:
    lines: list[str] = []
    line = ""
    for word in text.split():
        candidate = f"{line} {word}" if line else word
        if font.getlength(candidate) <= max_w:
            line = candidate
            continue
        if line:
            lines.append(line)
        line = word if font.getlength(word) <= max_w else _cut(word, font, max_w)
    if line:
        lines.append(line)
    return tuple(lines)


@functools.lru_cache(maxsize=256)
def _cut(text: str, font: ImageFont.FreeTypeFont, max_w: int) -> str:
    """Shorten text from the end until text + "..." fits max_w pixels."""
    if font.getlength(text) <= max_w:
        return text
    while len(text) > 1 and font.getlength(text + "...") > max_w:
        text = text[:-1]
    return text.rstrip() + "..."


@dataclass(frozen=True)
class Card:
    """
    What the pill shows. kind:
      "status"   a title row (task + timer) and/or body lines (reply, your words)
      "controls" the idle buttons: mic, keyboard, gear
      "input"    the typing field
    """
    kind: str = "status"
    title: str = ""
    timer: str = ""
    body: tuple[str, ...] = ()
    body_muted: bool = False  # your words are muted; Jarvis's reply is not
    stop: bool = False        # show the Stop button
    text: str = ""            # input: what is typed
    caret: int = 0            # input: where the caret is

    def key(self) -> tuple:
        """The content minus the ticking timer and the caret: a change here cross-fades the text."""
        return (self.kind, self.title, self.body, self.body_muted, self.stop, self.text)

    def fade_key(self) -> tuple:
        """What must change for the pill to cross-fade old text into new.
        Typing is the exception: each key you press changes the text, and a
        0.16 s cross-fade per key left the old and new text ghosting over each
        other, which flickered while you typed. The typed text just redraws."""
        return (self.kind,) if self.kind == "input" else self.key()


_PLACEHOLDERS = {"listening...", "listening", "listening for follow-up..."}


def layout_card(snap: Snapshot, now: float, progress: float | None = None) -> Card | None:
    """
    The pill's content for this moment, or None for no pill (just the orb).
    One fact per row, most important first (Apple's hierarchy rule):
      listening  "Listening" + your live words (or the last reply, still readable)
      thinking   the task ("Searching the web") + timer + Jarvis's reply so far,
                 or your request, muted
      speaking   the sentence being spoken (voice mode)
      replying   Jarvis's text reply
      stopped / error: what happened, and why
      idle       the reply, while it is still being read; otherwise no pill
    """
    title_font, body_font = _font("title"), _font("body")
    st = snap.state
    caption = "" if snap.caption.lower() in _PLACEHOLDERS else snap.caption
    reply_lines = tuple(wrap_lines(snap.reply, body_font, _TEXT_W))
    if len(reply_lines) > _MAX_BODY:  # a long reply: the last lines, so the newest words show
        reply_lines = reply_lines[-_MAX_BODY:]
    busy = st in ("listening", "thinking", "speaking", "replying")

    if st == "listening":
        if caption:
            words = tuple(wrap_lines(caption, body_font, _TEXT_W))[-2:]
            return Card(title="Listening", body=words, body_muted=False, stop=True)
        return Card(title="Listening", body=reply_lines, stop=True)
    if st == "thinking":
        timer = f"{now - snap.thinking_started:.1f}s" if snap.thinking_started is not None else ""
        title = _cut(snap.status or "Thinking", title_font, _TEXT_W - 60)
        if snap.reply:
            return Card(title=title, timer=timer, body=reply_lines, stop=True)
        you = (_cut(caption, body_font, _TEXT_W),) if caption else ()
        return Card(title=title, timer=timer, body=you, body_muted=True, stop=True)
    if st == "speaking":
        lines = tuple(wrap_lines(caption or snap.reply, body_font, _TEXT_W))
        if len(lines) > 3:  # page a long sentence by how far through the audio Jarvis is
            pages = [lines[i:i + 3] for i in range(0, len(lines), 3)]
            lines = pages[min(int((progress or 0.0) * len(pages)), len(pages) - 1)]
        return Card(body=lines, stop=busy)
    if st == "replying":
        return Card(body=reply_lines, stop=busy)
    if st in ("stopped", "error"):
        title = "Stopped" if st == "stopped" else "Something went wrong"
        why = (_cut(caption, body_font, _TEXT_W),) if caption and caption.lower() != "stopped" else ()
        return Card(title=title, body=why, body_muted=st == "stopped")
    # idle: keep the reply up until it has been read
    if snap.reply and now < snap.reply_until:
        return Card(body=reply_lines)
    return None


def card_size(card: Card) -> tuple[float, float]:
    """How big the pill is for this card: it hugs its text."""
    if card.kind == "controls":
        return 3 * _BUTTON_GAP + 10, _PILL_H1
    if card.kind == "input":
        return _INPUT_W, _PILL_H1 + 4
    title_w = _font("title").getlength(card.title) if card.title else 0.0
    if card.timer:
        title_w += _font("body").getlength("  " + card.timer)
    body_w = max([_font("body").getlength(line) for line in card.body] or [0.0])
    end = 10 + 2 * _STOP_R + 9 if card.stop else _PAD_X
    width = min(max(_PAD_X + max(title_w, body_w) + end, 88), _PILL_MAX)
    rows = (1 if card.title else 0)
    if not card.body:
        return width, _PILL_H1
    height = 2 * _PAD_Y + rows * _TITLE_H + len(card.body) * _BODY_H
    return width, float(max(height, _PILL_H1))


# --- the orb --------------------------------------------------------------------------
# A soft blob of light with a gently rippling edge (seven lobes that drift
# round it), a bright rim, a glass highlight, Jarvis's dial in the middle,
# a cyan bloom around it, and, while Jarvis works, a shimmer that runs round
# the rim and a few sparkles that twinkle near it ("glimmering").
#
# Drawn with numpy: each pixel's distance from the centre and its angle are
# worked out once; a frame is a few dozen array operations on 100 x 100
# pixels (about a millisecond), and every edge comes out soft for free
# because coverage is computed per pixel.
_py, _px = np.mgrid[0:_PATCH, 0:_PATCH].astype(np.float32) + 0.5
_DX, _DY = _px - _PATCH / 2, _py - _PATCH / 2
_DIST = np.hypot(_DX, _DY)
_ANG = np.arctan2(_DY, _DX) % TAU  # 0 = 3 o'clock, clockwise on screen
# The edge's ripples are sin(3a + phase) and sin(4a + phase). Written as
# sin(k*a)*cos(phase) + cos(k*a)*sin(phase), the per-pixel sines and cosines
# never change, so they are worked out once here instead of every frame.
_SIN3, _COS3 = np.sin(3 * _ANG), np.cos(3 * _ANG)
_SIN4, _COS4 = np.sin(4 * _ANG), np.cos(4 * _ANG)


def _wrap(x: np.ndarray, period: float) -> np.ndarray:
    """x % period, for arrays. Same result, but numpy's % on floats is ~20x
    slower than this floor-based form (137 us against ~6 us on the orb's patch)."""
    return x - period * np.floor(x / period)


def _slots(angle: np.ndarray, radius: np.ndarray, turn: float, count: int, fill: float) -> np.ndarray:
    """How much of each pixel falls inside one of `count` equal slices of the circle, turned by `turn`."""
    slot = TAU / count
    a = _wrap(angle - turn, slot)
    span = slot * fill
    inside = np.minimum(a, span - a)
    outside = -np.minimum(a - span, slot - a)
    return np.clip(np.where(a <= span, inside, outside) * radius + 0.5, 0.0, 1.0)


# Each state's look, as one vector so it can be eased smoothly between states:
# rim colour (3), core colour (3), opacity, dial strength, glow, glimmer.
def _look(edge, inner, opacity, dial, glow, glimmer) -> np.ndarray:
    return np.array([*np.array(edge) / 255, *np.array(inner) / 255, opacity, dial, glow, glimmer], np.float32)


_CYAN = _look((128, 230, 255), (14, 126, 236), 0.97, 0.85, 0.75, 1.0)  # Jarvis at work
ORB_LOOKS = {
    "idle": _look((214, 232, 242), (150, 192, 222), 0.80, 0.45, 0.0, 0.0),
    "listening": _look((206, 232, 246), (124, 184, 228), 0.88, 0.55, 0.22, 0.0),
    "thinking": _CYAN,
    "speaking": _look((128, 230, 255), (20, 140, 240), 0.96, 0.80, 0.55, 0.35),
    "replying": _look((128, 230, 255), (20, 140, 240), 0.96, 0.80, 0.50, 0.25),
    "error": _look((255, 176, 166), (214, 52, 42), 0.95, 0.80, 0.40, 0.0),
    "stopped": _look((214, 218, 224), (138, 146, 156), 0.90, 0.60, 0.0, 0.0),
}
# How fast the edge's ripples drift (radians a second) and the dial turns (turns a second), per state.
_SWIRL = {"idle": 0.25, "listening": 0.6, "thinking": 1.9, "speaking": 0.9, "replying": 0.7, "error": 0.0, "stopped": 0.0}
_SPIN = {"idle": 0.0, "listening": 0.08, "thinking": 0.45, "speaking": 0.15, "replying": 0.12, "error": 0.0, "stopped": 0.0}
_NAVY = np.array([8, 44, 96], np.float32) / 255  # the dial's ink: deep blue
_SPARKLE_ANGLES = (0.6, 2.7, 4.6)


class Orb:
    """The orb's motion: feed it loudness with advance(), draw it with paint_orb()."""

    def __init__(self) -> None:
        self.level = 0.0       # loudness, smoothed (0..1)
        self.swirl = 0.0       # how fast the ripples drift now, easing toward _SWIRL[state]
        self.spin = 0.0        # how fast the dial turns now
        self.ripple = 0.0      # the ripples' phase
        self.dial = 0.0        # the dial's angle
        self.time = 0.0

    def advance(self, dt: float, level: float, mode: str, moving: bool = True) -> None:
        dt = min(dt, 0.25)  # after a stall, don't jump
        tau = 0.05 if level > self.level else 0.18  # rise fast, fall slower
        self.level += (level - self.level) * (1 - math.exp(-dt / tau))
        ease = 1 - math.exp(-dt / 0.35)
        self.swirl += (_SWIRL.get(mode, 0.0) * (1 if moving else 0) - self.swirl) * ease
        self.spin += (_SPIN.get(mode, 0.0) * (1 if moving else 0) - self.spin) * ease
        self.ripple += self.swirl * dt * (1 + 1.5 * self.level)
        self.dial = (self.dial + TAU * self.spin * dt) % TAU
        self.time += dt


@functools.lru_cache(maxsize=8)
def _shine(radius: float) -> np.ndarray:
    """The glass highlight. It depends only on the orb's size, which is
    still for most frames, so it is drawn once per size and kept."""
    return np.exp(-(((_DX) / (radius * 0.55)) ** 2 + ((_DY + radius * 0.42) / (radius * 0.3)) ** 2)) * 0.28


def paint_orb(orb: Orb, radius: float, look: np.ndarray, moving: bool = True) -> np.ndarray:
    """
    The orb as a _PATCH x _PATCH premultiplied RGBA image (float32, 0..1).
    radius: its size now (a spring); look: the eased ORB_LOOKS vector.

    Colours are worked on "channel first" (3 x H x W) and only turned into
    H x W x 4 at the end: numpy mixes long rows of one channel far faster
    than rows of 3 (r, g, b) values. Measured 2.7 ms -> about 1 ms a frame.
    """
    edge, inner = look[0:3, None, None], look[3:6, None, None]  # (3, 1, 1): one value per channel
    opacity, dial_k, glow_k, glimmer = (float(v) for v in look[6:10])
    t, lv = orb.time, orb.level

    # The rippling edge: seven slow lobes plus five faster ones, louder voice = deeper ripples.
    # Few, broad lobes (three and four round the edge) read as a soft blob of
    # light; many narrow ones read as a gear.
    depth = (0.035 + 0.07 * lv) if moving else 0.0
    # = 0.55 sin(3a + p3) + 0.45 sin(4a + p4), with the pixel parts precomputed (see _SIN3).
    p3, p4 = orb.ripple, -1.3 * orb.ripple + 1.1
    wobble = (_SIN3 * (0.55 * math.cos(p3)) + _COS3 * (0.55 * math.sin(p3))
              + _SIN4 * (0.45 * math.cos(p4)) + _COS4 * (0.45 * math.sin(p4)))
    r_edge = radius * (1 + depth * wobble + 0.06 * lv)
    inside = r_edge - _DIST                                   # px inside the edge (negative outside)
    cover = np.clip(inside / 2.4 + 0.5, 0.0, 1.0)             # a soft, slightly frosted edge

    # Body: deep in the middle, bright towards the rim, like light in a glass bead.
    depth01 = np.clip(_DIST / np.maximum(r_edge, 1.0), 0.0, 1.0) ** 1.6
    rgb = inner + (edge - inner) * depth01                    # (3, H, W)
    rim = np.exp(-((inside - 1.5) / 2.4) ** 2) * 0.35
    rgb = rgb + (1 - rgb) * (rim + _shine(radius))

    # The glimmer: a band of light that runs round just inside the rim.
    if glimmer > 0.01:
        sweep = orb.time * 2.2
        gap = np.abs(_wrap((_ANG - sweep) + math.pi, TAU) - math.pi)
        streak = np.exp(-(gap / 0.45) ** 2) * np.exp(-((inside - 3.0) / 2.6) ** 2) * 0.55 * glimmer
        rgb = rgb + (1 - rgb) * streak

    # Jarvis's dial: five arcs round a lit core, in deep navy, turning slowly.
    arc_r, arc_w = radius * 0.44, max(1.4, radius * 0.11)
    arcs = np.clip(np.minimum(_DIST - (arc_r - arc_w / 2), (arc_r + arc_w / 2) - _DIST) + 0.5, 0.0, 1.0)
    arcs = arcs * _slots(_ANG, _DIST, orb.dial, 5, 0.72)
    core_r = radius * 0.13 * (1 + 0.25 * lv)
    core = np.clip(core_r + 0.5 - _DIST, 0.0, 1.0)
    dial = np.maximum(arcs, core) * dial_k * 0.75  # sunk into the light, not stamped on it
    rgb = rgb + (_NAVY[:, None, None] - rgb) * dial

    alpha = cover * opacity
    out_rgb = rgb * alpha
    out_a = alpha

    # The bloom: cyan light spilling round the orb, stronger with your voice or Jarvis's work.
    breath = 0.5 + 0.5 * math.sin(t * TAU / 1.6) if moving else 0.5
    glow = glow_k * (0.75 + 0.25 * breath) * (0.6 + 0.4 * lv)
    if glow > 0.01:
        halo = np.exp(-((_DIST - r_edge) / (5.0 + radius * 0.25)) ** 2) * (_DIST > r_edge - 1.5) * 0.5 * glow
        out_rgb = out_rgb + edge * halo * (1 - alpha)
        out_a = alpha + halo * (1 - alpha)

    # Sparkles: three points of light near the rim that twinkle in turn.
    if glimmer > 0.01 and moving:
        for i, base in enumerate(_SPARKLE_ANGLES):
            a = base + t * 0.35
            sx, sy = math.cos(a) * radius * 1.32, math.sin(a) * radius * 1.32
            twinkle = max(0.0, math.sin(t * 2.6 + i * 2.1)) ** 6 * glimmer
            if twinkle > 0.01:
                spot = np.exp(-(((_DX - sx) ** 2 + (_DY - sy) ** 2) / 1.6)) * twinkle
                out_rgb = np.minimum(out_rgb + spot * 0.95, 1.0)
                out_a = np.minimum(out_a + spot * 0.95, 1.0)

    out = np.empty((_PATCH, _PATCH, 4), np.float32)
    out[..., :3] = out_rgb.transpose(1, 2, 0)  # back to H x W x channel for the compositor
    out[..., 3] = out_a
    return out


class _AutoLevel:
    """Adapts mic loudness between the room's noise floor and your peak speech (0..1)."""

    def __init__(self):
        self.peak, self.room = -30.0, -60.0

    def step(self, db: float, dt: float) -> float:
        self.peak = db if db > self.peak else self.peak + (db - self.peak) * (1 - math.exp(-dt / 3.0))
        tau = 0.3 if db < self.room else 6.0
        self.room += (db - self.room) * (1 - math.exp(-dt / tau))
        top = max(self.peak, self.room + 16, -50.0)
        return float(np.clip((db - self.room - 3) / (top - self.room - 3), 0, 1))


# --- the glass ------------------------------------------------------------------------
# Light glass over light content, dark glass over dark content, eased between
# them so a change of page behind it fades rather than flips (Apple: avoid
# abrupt brightness jumps). Text and the Stop button flip with it.
_LIGHT_TINT = np.array([250, 251, 253], np.float32) / 255
_DARK_TINT = np.array([28, 31, 36], np.float32) / 255
_TINT_AMOUNT = 0.66  # how much tint over the blurred backdrop: frosted, still legible over busy pages
_INK_ON_LIGHT = {"title": (22, 24, 28), "body": (36, 40, 46), "muted": (104, 110, 118)}
_INK_ON_DARK = {"title": (243, 246, 249), "body": (226, 231, 236), "muted": (150, 158, 166)}
_ACCENT = np.array([63, 215, 255], np.float32) / 255


def _ink(role: str, dark: float) -> np.ndarray:
    light, darkc = np.array(_INK_ON_LIGHT[role], np.float32), np.array(_INK_ON_DARK[role], np.float32)
    return (light + (darkc - light) * dark) / 255


def blur_backdrop(rgb: np.ndarray) -> np.ndarray:
    """
    Frost a captured backdrop (H x W x 3 uint8): shrink it 4x, blur, grow it
    back. Shrinking first makes a wide blur cheap (about 1 ms for the window).
    """
    h, w = rgb.shape[:2]
    small = Image.fromarray(rgb).resize((max(1, w // 4), max(1, h // 4)), Image.Resampling.BILINEAR)
    small = small.filter(ImageFilter.GaussianBlur(3))
    return np.asarray(small.resize((w, h), Image.Resampling.BILINEAR), np.float32) / 255


def luminance(rgb: np.ndarray) -> float:
    """Average perceived brightness (0..1) of a float RGB image."""
    return float((rgb[..., 0] * 0.2126 + rgb[..., 1] * 0.7152 + rgb[..., 2] * 0.0722).mean())


# --- drawing --------------------------------------------------------------------------
# All drawing is numpy maths on premultiplied colour (each colour already
# multiplied by its opacity: Windows wants it that way). Shapes come from
# distance fields: for each pixel, how far it is from the shape's edge.
# Coverage is "0.5 - distance" clipped to 0..1, which anti-aliases every edge.
_YS = np.arange(_CH, dtype=np.float32)[:, None] + 0.5
_XS = np.arange(_CW, dtype=np.float32)[None, :] + 0.5
_WHITE = np.ones(3, np.float32)
_BLACK = np.zeros(3, np.float32)


def _round_box_distance(xs, ys, cx: float, cy: float, hw: float, hh: float, r: float) -> np.ndarray:
    """Signed distance from a rounded rectangle's edge: negative inside, positive outside (px)."""
    qx = np.abs(xs - cx) - (hw - r)
    qy = np.abs(ys - cy) - (hh - r)
    return np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - r


def _over(canvas: np.ndarray, rgb, alpha: np.ndarray, y0: int, x0: int) -> None:
    """Lay colour `rgb` (straight, 0..1) at opacity `alpha` (h x w) over the premultiplied canvas at (x0, y0)."""
    h, w = alpha.shape
    region = canvas[y0:y0 + h, x0:x0 + w]
    a = alpha[..., None]
    region[..., :3] = rgb * a + region[..., :3] * (1 - a)
    region[..., 3:] = a + region[..., 3:] * (1 - a)


@functools.lru_cache(maxsize=512)
def _text_mask(text: str, kind: str) -> np.ndarray:
    """The text as a coverage mask (h x w, 0..1), drawn once and cached by its content."""
    font = _font(kind)
    width = int(math.ceil(font.getlength(text))) + 2
    img = Image.new("L", (max(width, 1), 22), 0)
    ImageDraw.Draw(img).text((0, 0), text, font=font, fill=255)
    return np.asarray(img, np.float32) / 255


@dataclass
class Look:
    """Everything one frame shows, after the springs have moved."""
    orb_r: float                    # the orb's radius now
    orb_look: np.ndarray            # its eased colours etc. (ORB_LOOKS vector)
    appear: float                   # 0 = no pill, 1 = pill fully out
    pill_w: float
    pill_h: float
    card: Card | None               # the content now
    old_card: Card | None = None    # the content it is fading from
    fade: float = 1.0               # 0..1 through that cross-fade
    stop: float = 0.0               # 0..1 how shown the Stop button is
    hover: str | None = None        # what the mouse is on: orb, stop, mic, keys, gear, send, pill
    dark: float = 0.0               # 0 = light glass, 1 = dark glass
    caret_on: bool = True           # typing caret blink
    slide: float = 10.0             # px the pill travels out from under the orb (0 with animations off)
    moving: bool = True             # animations on (Windows setting)
    extra: dict = field(default_factory=dict)


def pill_box(look: Look) -> tuple[float, float, float, float]:
    """The pill's (left, top, right, bottom) in window pixels, where it is now."""
    top = _PILL_TOP - look.slide * (1 - look.appear)
    hw = look.pill_w / 2
    return _CW / 2 - hw, top, _CW / 2 + hw, top + look.pill_h


def element_at(look: Look | None, px: float, py: float) -> str | None:
    """
    What is at window point (px, py): "orb", "stop", "mic", "keys", "gear",
    "send", "pill" (the rest of the pill) or None (see-through).
    """
    if look is None:
        return None
    if math.hypot(px - _ORB_CX, py - _ORB_CY) <= max(look.orb_r, 12) + 3:
        return "orb"
    card = look.card
    if card is None or look.appear < 0.5:
        return None
    left, top, right, bottom = pill_box(look)
    if not (left <= px <= right and top <= py <= bottom):
        return None
    cy = (top + bottom) / 2
    if card.kind == "controls":
        for i, name in enumerate(("mic", "keys", "gear")):
            if math.hypot(px - (_CW / 2 + (i - 1) * _BUTTON_GAP), py - cy) <= 15:
                return name
        return "pill"
    if card.kind == "input":
        if card.text.strip() and math.hypot(px - (right - 6 - _SEND_R), py - cy) <= _SEND_R + 3:
            return "send"
        return "pill"
    if look.stop > 0.5 and math.hypot(px - (right - 9 - _STOP_R), py - (top + _PILL_H1 / 2)) <= _STOP_R + 4:
        return "stop"
    return "pill"


class _Renderer:
    """
    Builds frames as the bytes Windows draws: premultiplied blue, green, red,
    alpha (uint8). The pill layer is cached and redrawn only when it changes;
    the orb, which moves every frame, is drawn on top of a copy.
    """

    def __init__(self) -> None:
        self._base_key: tuple | None = None
        self._base: np.ndarray | None = None
        self.backdrop: np.ndarray | None = None  # frosted screen behind the window (H x W x 3, 0..1)
        self.backdrop_version = 0
        # Every frame is built in this one buffer. A fresh 548 KB array per
        # frame (60 a second) made Windows hand over new memory pages each time.
        self._out = np.empty((_CH, _CW, 4), np.uint8)

    def frame(self, orb_patch: np.ndarray, look: Look) -> np.ndarray:
        """One frame: H x W x 4 uint8, premultiplied BGRA. The array is reused
        by the next call, so show or copy it before asking for another."""
        card_key = look.card.key() if look.card else None
        old_key = look.old_card.key() if look.old_card else None
        live = (look.card.timer, look.card.caret, look.caret_on) if look.card else None
        key = (round(look.pill_w * 2), round(look.pill_h * 2), round(look.appear, 3), card_key, live, old_key,
               round(look.fade, 2), round(look.stop, 2), look.hover, round(look.dark, 2), self.backdrop_version)
        if key != self._base_key:
            canvas = np.zeros((_CH, _CW, 4), np.float32)
            pill_alpha = min(1.0, max(0.0, (look.appear - 0.1) / 0.9))
            if look.card is not None and pill_alpha > 0.003:
                self._pill(canvas, look, pill_alpha)
            self._base = (np.clip(canvas[..., [2, 1, 0, 3]], 0, 1) * 255 + 0.5).astype(np.uint8)
            self._base_key = key
        out = self._out
        np.copyto(out, self._base)
        # The orb goes on top of the pill, on its own small patch of the frame only.
        x0, y0 = int(_ORB_CX - _PATCH / 2), int(_ORB_CY - _PATCH / 2)
        view = out[y0:y0 + _PATCH, x0:x0 + _PATCH]
        under = view[..., [2, 1, 0, 3]].astype(np.float32) / 255
        a = orb_patch[..., 3:4]
        merged = orb_patch + under * (1 - a)
        view[...] = (np.clip(merged[..., [2, 1, 0, 3]], 0, 1) * 255 + 0.5).astype(np.uint8)
        return out

    def _pill(self, canvas: np.ndarray, look: Look, pill_alpha: float) -> None:
        left, top, right, bottom = pill_box(look)
        hw, hh = look.pill_w / 2, look.pill_h / 2
        cx, cy = _CW / 2, top + hh
        radius = min(hh, 17.0)
        x0, x1 = max(0, int(left - 14)), min(_CW, int(math.ceil(right + 14)))
        y0, y1 = max(0, int(top - 4)), min(_CH, int(math.ceil(bottom + 16)))
        xs, ys = _XS[:, x0:x1], _YS[y0:y1]

        # A soft shadow below lifts the glass off the page (heavier over dark content).
        shadow_d = _round_box_distance(xs, ys, cx, cy + 3, hw, hh, radius)
        _over(canvas, _BLACK, (0.16 + 0.14 * look.dark) * pill_alpha * np.exp(-np.maximum(shadow_d, 0) ** 2 / 50),
              y0, x0)

        # The glass: the frosted screen behind it, tinted light or dark, with a
        # bright hairline along its top edge (light catching the material) and
        # a faint edge all round, so it holds its shape on any background.
        d = _round_box_distance(xs, ys, cx, cy, hw, hh, radius)
        cover = np.clip(0.5 - d, 0.0, 1.0)
        tint = _LIGHT_TINT + (_DARK_TINT - _LIGHT_TINT) * look.dark
        if self.backdrop is not None:
            behind = self.backdrop[y0:y1, x0:x1]
            rgb = behind + (tint - behind) * _TINT_AMOUNT
        else:
            rgb = np.broadcast_to(tint, (y1 - y0, x1 - x0, 3)).copy()
        from_top = np.clip((ys - top) / max(look.pill_h, 1), 0.0, 1.0)
        edge = np.clip(1 - np.abs(d + 0.7), 0.0, 1.0)
        highlight = edge * (1 - from_top) * (0.55 - 0.35 * look.dark)
        rgb = rgb + (1 - rgb) * highlight[..., None]
        outline = edge * (0.07 + 0.05 * look.dark)
        line_colour = _BLACK if look.dark < 0.5 else _WHITE
        rgb = rgb + (line_colour - rgb) * outline[..., None]
        _over(canvas, rgb, cover * pill_alpha, y0, x0)

        # The content, clipped to the glass. New content replaces old in two
        # halves (old out, then new in), so two texts never sit on top of each other.
        if look.old_card is not None:
            old_w, new_w = max(0.0, 1 - 2 * look.fade), max(0.0, 2 * look.fade - 1)
        else:
            old_w, new_w = 0.0, 1.0
        for card, weight in ((look.old_card, old_w), (look.card, new_w)):
            if card is not None and weight > 0.01:
                self._content(canvas, card, look, weight * pill_alpha, cover, x0, y0)

    def _content(self, canvas, card: Card, look: Look, alpha: float, cover, cx0: int, cy0: int) -> None:
        left, top, right, bottom = pill_box(look)
        mid_y = (top + bottom) / 2
        if card.kind == "controls":
            for i, name in enumerate(("mic", "keys", "gear")):
                bx = _CW / 2 + (i - 1) * _BUTTON_GAP
                if look.hover == name:  # a soft disc under the hovered button
                    self._disc(canvas, bx, mid_y, 13, _ink("muted", look.dark), 0.22 * alpha)
                self._icon(canvas, name, bx, mid_y, _ink("title" if look.hover == name else "body", look.dark),
                           alpha, cover, cx0, cy0)
            return
        if card.kind == "input":
            self._input(canvas, card, look, alpha, cover, cx0, cy0)
            return
        y = top + (_PAD_Y if card.body else (_PILL_H1 - 18) / 2)
        x = left + _PAD_X
        room = right - (10 + 2 * _STOP_R + 9 if card.stop else _PAD_X)
        if card.title:
            ty = top + (_PILL_H1 - 18) / 2 if not card.body else y
            self._text(canvas, card.title, "title", x, ty, _ink("title", look.dark), alpha, cover, cx0, cy0, room)
            if card.timer:
                tx = x + _font("title").getlength(card.title) + _font("body").getlength("  ")
                self._text(canvas, card.timer, "body", tx, ty, _ink("muted", look.dark), alpha, cover, cx0, cy0, room)
            y = ty + _TITLE_H
        role = "muted" if card.body_muted else "body"
        for line in card.body:
            self._text(canvas, line, "body", x, y, _ink(role, look.dark), alpha, cover, cx0, cy0, room)
            y += _BODY_H
        if card.stop and look.stop > 0.01:
            self._stop(canvas, right - 9 - _STOP_R, top + _PILL_H1 / 2, look.stop * alpha,
                       look.hover == "stop", look.dark)

    def _text(self, canvas, text, kind, x, y, colour, alpha, cover, cx0, cy0, clip_right) -> None:
        mask = _text_mask(text, kind)
        h, w = mask.shape
        xi, yi = int(round(x)), int(round(y))
        x_end = min(xi + w, int(clip_right), cx0 + cover.shape[1])
        y_end = min(yi + h, cy0 + cover.shape[0])
        xl, yt = max(xi, cx0), max(yi, cy0)
        if x_end <= xl or y_end <= yt:
            return
        part = mask[yt - yi:y_end - yi, xl - xi:x_end - xi]
        clip = cover[yt - cy0:y_end - cy0, xl - cx0:x_end - cx0]
        _over(canvas, colour, part * clip * alpha, yt, xl)

    def _icon(self, canvas, name, cx, cy, colour, alpha, cover, cx0, cy0) -> None:
        glyph = _ICONS[name]
        font = _font("icon")
        box = font.getbbox(glyph)
        x = cx - (box[0] + box[2]) / 2
        y = cy - (box[1] + box[3]) / 2
        self._text(canvas, glyph, "icon", x, y, colour, alpha, cover, cx0, cy0, _CW)

    def _disc(self, canvas, cx, cy, r, colour, alpha) -> None:
        size = int(2 * r + 4)
        x0, y0 = int(cx - size / 2), int(cy - size / 2)
        xs, ys = _XS[:, x0:x0 + size], _YS[y0:y0 + size]
        disc = np.clip(r + 0.5 - np.hypot(xs - cx, ys - cy), 0.0, 1.0)
        _over(canvas, colour, disc * alpha, y0, x0)

    def _stop(self, canvas, cx, cy, alpha, hover, dark) -> None:
        """Stop: a solid disc with a square in it: black on light glass, white on dark, cyan under the mouse."""
        disc_rgb = _ACCENT if hover else (_BLACK + (_WHITE - _BLACK) * dark)
        self._disc(canvas, cx, cy, _STOP_R, disc_rgb, alpha)
        size = 2 * _STOP_R + 4
        x0, y0 = int(cx - size / 2), int(cy - size / 2)
        xs, ys = _XS[:, x0:x0 + size], _YS[y0:y0 + size]
        square = np.clip(3.6 - np.abs(xs - cx), 0.0, 1.0) * np.clip(3.6 - np.abs(ys - cy), 0.0, 1.0)
        mark = _BLACK if (hover or dark > 0.5) else _WHITE
        _over(canvas, mark, square * alpha, y0, x0)

    def _input(self, canvas, card: Card, look: Look, alpha, cover, cx0, cy0) -> None:
        left, top, right, bottom = pill_box(look)
        mid_y = (top + bottom) / 2
        x = left + _PAD_X
        field_right = right - 6 - 2 * _SEND_R - 8
        ty = mid_y - 9
        font = _font("body")
        if not card.text:
            self._text(canvas, "Ask Jarvis", "body", x, ty, _ink("muted", look.dark), alpha, cover, cx0, cy0,
                       field_right)
            shown, caret_x = "", x
        else:
            # Keep the caret in view: if the text is wider than the field, show its end.
            shown = card.text
            room = field_right - x
            start = 0
            while font.getlength(shown[start:card.caret]) > room and start < card.caret:
                start += 1
            shown = shown[start:]
            self._text(canvas, shown, "body", x, ty, _ink("title", look.dark), alpha, cover, cx0, cy0, field_right)
            caret_x = x + font.getlength(card.text[start:card.caret])
        if look.caret_on:  # a cyan caret: Jarvis is listening to your keys
            xs, ys = _XS[:, int(caret_x):int(caret_x) + 3], _YS[int(mid_y - 9):int(mid_y + 9)]
            bar = np.clip(1.0 - np.abs(xs - (caret_x + 0.75)), 0.0, 1.0) * np.ones_like(ys)
            _over(canvas, _ACCENT, bar * alpha, int(mid_y - 9), int(caret_x))
        if card.text.strip():  # send: a cyan disc with an arrow, only once there is something to send
            sx = right - 6 - _SEND_R
            self._disc(canvas, sx, mid_y, _SEND_R, _ACCENT, alpha * (1.0 if look.hover != "send" else 0.85))
            self._icon(canvas, "send", sx, mid_y, np.array([6, 30, 62], np.float32) / 255, alpha, cover, cx0, cy0)


def straight_rgba(frame: np.ndarray) -> Image.Image:
    """A frame (premultiplied BGRA) as an ordinary see-through PIL image, for tests and screenshots."""
    bgra = frame.astype(np.float32)
    alpha = bgra[..., 3:4]
    rgb = np.where(alpha > 0, bgra[..., 2::-1] * 255 / np.maximum(alpha, 1), 0)
    return Image.fromarray(np.concatenate([np.clip(rgb + 0.5, 0, 255), alpha], axis=2).astype(np.uint8), "RGBA")


def render_preview_image(
    hud_state: str = "thinking",
    status: str = "Opening excalidraw.com",
    caption: str = "",
    reply: str = "",
    level: float = 0.5,
    hover: str | None = None,
    backdrop: Image.Image | None = None,
    card: Card | None = None,
) -> Image.Image:
    """
    Pure, headless renderer for tests and screenshots: the overlay at rest
    over `backdrop` (an image the window's size; plain light grey if None),
    as an RGBA image of the whole window.
    """
    snap = Snapshot(hud_state, status, caption, reply, time.monotonic() + 10, time.monotonic() - 1.4)
    card = card if card is not None else layout_card(snap, time.monotonic())
    renderer = _Renderer()
    back = backdrop.convert("RGB").resize((_CW, _CH)) if backdrop is not None else Image.new("RGB", (_CW, _CH),
                                                                                             (236, 238, 242))
    back_arr = np.asarray(back, np.uint8)
    renderer.backdrop = blur_backdrop(back_arr)
    dark = 1.0 if luminance(renderer.backdrop) < 0.45 else 0.0
    orb = Orb()
    mode = hud_state if hud_state in ORB_LOOKS else "idle"
    for _ in range(30):
        orb.advance(1 / 30, level, mode)
    if hud_state == "idle":
        radius = _R_HOVER if card is not None else _R_IDLE
    else:
        radius = _R_LISTEN if hud_state == "listening" else _R_ACTIVE
    look_vec = ORB_LOOKS[mode]
    if hud_state == "listening":
        look_vec = look_vec + (_CYAN - look_vec) * min(1.0, level * 1.2)
    w, h = card_size(card) if card else (_PILL_MIN, _PILL_H1)
    look = Look(orb_r=radius, orb_look=look_vec, appear=1.0 if card else 0.0, pill_w=w, pill_h=h, card=card,
                stop=1.0 if (card and card.stop) else 0.0, hover=hover, dark=dark)
    frame = renderer.frame(paint_orb(orb, radius, look_vec), look)
    return straight_rgba(frame)


# --- Win32 helpers ------------------------------------------------------------------------
class _RECT(ctypes.Structure):
    _fields_ = [("left", ctypes.c_long), ("top", ctypes.c_long), ("right", ctypes.c_long), ("bottom", ctypes.c_long)]


class _MONITORINFO(ctypes.Structure):
    _fields_ = [("cbSize", ctypes.c_uint32), ("rcMonitor", _RECT), ("rcWork", _RECT), ("dwFlags", ctypes.c_uint32)]


class _BLENDFUNCTION(ctypes.Structure):
    _fields_ = [("BlendOp", ctypes.c_ubyte), ("BlendFlags", ctypes.c_ubyte),
                ("SourceConstantAlpha", ctypes.c_ubyte), ("AlphaFormat", ctypes.c_ubyte)]


class _BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", wintypes.DWORD), ("biWidth", wintypes.LONG), ("biHeight", wintypes.LONG),
        ("biPlanes", wintypes.WORD), ("biBitCount", wintypes.WORD), ("biCompression", wintypes.DWORD),
        ("biSizeImage", wintypes.DWORD), ("biXPelsPerMeter", wintypes.LONG), ("biYPelsPerMeter", wintypes.LONG),
        ("biClrUsed", wintypes.DWORD), ("biClrImportant", wintypes.DWORD),
    ]


# Our own handles to the Windows libraries (the CLAUDE.md "ctypes rule"):
# argtypes set on the shared ctypes.windll objects apply to the whole process.
_u32 = ctypes.WinDLL("user32", use_last_error=True)
_g32 = ctypes.WinDLL("gdi32", use_last_error=True)
_u32.GetDC.argtypes = [wintypes.HWND]
_u32.GetDC.restype = wintypes.HDC
_u32.UpdateLayeredWindow.argtypes = [
    wintypes.HWND, wintypes.HDC, ctypes.POINTER(wintypes.POINT), ctypes.POINTER(wintypes.SIZE), wintypes.HDC,
    ctypes.POINTER(wintypes.POINT), wintypes.COLORREF, ctypes.POINTER(_BLENDFUNCTION), wintypes.DWORD,
]
_u32.UpdateLayeredWindow.restype = wintypes.BOOL
_u32.GetForegroundWindow.restype = wintypes.HWND
_u32.GetAncestor.argtypes = [ctypes.c_void_p, ctypes.c_uint]
_u32.GetAncestor.restype = ctypes.c_void_p
_u32.GetWindowLongPtrW.argtypes = [ctypes.c_void_p, ctypes.c_int]
_u32.GetWindowLongPtrW.restype = ctypes.c_ssize_t
_u32.SetWindowLongPtrW.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_ssize_t]
_u32.SetWindowLongPtrW.restype = ctypes.c_ssize_t
_u32.SetWindowDisplayAffinity.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
_u32.SetWindowDisplayAffinity.restype = ctypes.c_bool
_u32.SetForegroundWindow.argtypes = [ctypes.c_void_p]
_u32.SetWindowPos.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                                ctypes.c_int, ctypes.c_int, ctypes.c_uint]
_u32.keybd_event.argtypes = [ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint32, ctypes.c_size_t]
_u32.keybd_event.restype = None
_u32.MonitorFromWindow.argtypes = [wintypes.HWND, wintypes.DWORD]
_u32.MonitorFromWindow.restype = wintypes.HANDLE
_u32.GetMonitorInfoW.argtypes = [wintypes.HANDLE, ctypes.c_void_p]
_g32.CreateCompatibleDC.argtypes = [wintypes.HDC]
_g32.CreateCompatibleDC.restype = wintypes.HDC
_g32.CreateDIBSection.argtypes = [wintypes.HDC, ctypes.c_void_p, wintypes.UINT, ctypes.POINTER(ctypes.c_void_p),
                                  wintypes.HANDLE, wintypes.DWORD]
_g32.CreateDIBSection.restype = wintypes.HBITMAP
_g32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
_g32.SelectObject.restype = wintypes.HGDIOBJ
_g32.BitBlt.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, wintypes.HDC,
                        ctypes.c_int, ctypes.c_int, wintypes.DWORD]
_g32.BitBlt.restype = wintypes.BOOL


def _active_work_area() -> tuple[int, int, int, int]:
    """(left, top, right, bottom) of the work area on the monitor you're working on."""
    mon = _u32.MonitorFromWindow(_u32.GetForegroundWindow(), 2)  # MONITOR_DEFAULTTONEAREST
    info = _MONITORINFO(cbSize=ctypes.sizeof(_MONITORINFO))
    if not _u32.GetMonitorInfoW(mon, ctypes.byref(info)):
        raise ctypes.WinError(ctypes.get_last_error())
    r = info.rcWork
    return r.left, r.top, r.right, r.bottom


class _Bitmap:
    """A _CW x _CH 32-bit bitmap in memory that Windows can draw from or into."""

    def __init__(self, screen_dc) -> None:
        self.dc = _g32.CreateCompatibleDC(screen_dc)
        header = _BITMAPINFOHEADER(biSize=ctypes.sizeof(_BITMAPINFOHEADER), biWidth=_CW,
                                   biHeight=-_CH, biPlanes=1, biBitCount=32)  # negative height: rows top-down
        self.bits = ctypes.c_void_p()
        bitmap = _g32.CreateDIBSection(screen_dc, ctypes.byref(header), 0, ctypes.byref(self.bits), None, 0)
        if not bitmap:
            raise ctypes.WinError(ctypes.get_last_error())
        _g32.SelectObject(self.dc, bitmap)  # kept for the overlay's whole life

    def array(self) -> np.ndarray:
        """A copy of the bitmap's pixels as H x W x 4 (BGRA) uint8."""
        buf = (ctypes.c_ubyte * (_CW * _CH * 4)).from_address(self.bits.value)
        return np.frombuffer(buf, np.uint8).reshape(_CH, _CW, 4).copy()


class _LayeredSurface:
    """
    Draws whole frames, with per-pixel transparency, onto a window
    (UpdateLayeredWindow). Windows blends each pixel with what is behind it,
    and a click on a fully see-through pixel goes to the window underneath.
    Also captures the screen behind the window, for the frosted glass: the
    window is excluded from capture, so the capture shows what is under it.
    """

    def __init__(self, hwnd: int) -> None:
        self.hwnd = hwnd
        self._screen_dc = _u32.GetDC(None)
        self._out = _Bitmap(self._screen_dc)
        self._grab = _Bitmap(self._screen_dc)

    def show(self, frame: np.ndarray, x: int, y: int) -> None:
        """Put `frame` (H x W x 4 premultiplied BGRA, uint8) on screen with its top-left at (x, y)."""
        frame = np.ascontiguousarray(frame)  # (already is; this only guards the raw copy below)
        ctypes.memmove(self._out.bits, frame.ctypes.data, frame.nbytes)  # straight into the window's bitmap
        blend = _BLENDFUNCTION(0, 0, 255, 1)  # AC_SRC_OVER, use the pixels' own alpha
        if not _u32.UpdateLayeredWindow(self.hwnd, self._screen_dc, ctypes.byref(wintypes.POINT(x, y)),
                                        ctypes.byref(wintypes.SIZE(_CW, _CH)), self._out.dc,
                                        ctypes.byref(wintypes.POINT(0, 0)), 0, ctypes.byref(blend), 2):  # ULW_ALPHA
            raise ctypes.WinError(ctypes.get_last_error())

    def capture_behind(self, x: int, y: int) -> np.ndarray:
        """What the screen shows under the window at (x, y), as H x W x 3 RGB uint8."""
        if not _g32.BitBlt(self._grab.dc, 0, 0, _CW, _CH, self._screen_dc, x, y, 0x00CC0020):  # SRCCOPY
            raise ctypes.WinError(ctypes.get_last_error())
        return self._grab.array()[..., 2::-1]


def _load_orb_pos() -> tuple[int, int] | None:
    """The orb's saved screen position (its centre), or None if it was never moved."""
    try:
        data = json.loads(_ORB_POS.read_text(encoding="utf-8"))
        return int(data["x"]), int(data["y"])
    except FileNotFoundError:
        return None
    except (ValueError, KeyError, TypeError) as e:
        # A damaged file must not kill the overlay thread: the position is only a convenience.
        print(f"[hud] ignoring damaged {_ORB_POS.name} ({e}); using the default position")
        return None


def _save_orb_pos(x: int, y: int) -> None:
    _ORB_POS.write_text(json.dumps({"x": x, "y": y}), encoding="utf-8")


# --- the window ------------------------------------------------------------------------
def _run(show_hud: bool, show_idle_orb: bool) -> None:
    import tkinter as tk

    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except (AttributeError, OSError):
        pass  # already set by another part of Jarvis

    root = tk.Tk()
    root.overrideredirect(True)
    root.attributes("-topmost", True)
    root.attributes("-alpha", 0.0)  # invisible until the first frame is drawn

    def default_centre() -> tuple[int, int]:
        """Top centre of the screen you're working on, like Skydive: where the eye goes for status."""
        wl, wt, wr, _ = _active_work_area()
        return wl + (wr - wl) // 2, wt + _ORB_SCREEN_Y

    saved = _load_orb_pos()
    centre = saved or default_centre()  # the orb's centre on screen
    custom = saved is not None

    def window_xy() -> tuple[int, int]:
        return int(centre[0] - _ORB_CX), int(centre[1] - _ORB_CY)

    wx, wy = window_xy()
    root.geometry(f"{_CW}x{_CH}+{wx}+{wy}")
    root.update_idletasks()

    # Non-activating (never steals focus), not in Alt+Tab, hidden from screenshots.
    hwnd = _u32.GetAncestor(ctypes.c_void_p(root.winfo_id()), 2) or ctypes.c_void_p(root.winfo_id())
    GWL_EXSTYLE = -20
    WS_EX_TOOLWINDOW, WS_EX_NOACTIVATE, WS_EX_LAYERED = 0x80, 0x08000000, 0x00080000
    exstyle = _u32.GetWindowLongPtrW(hwnd, GWL_EXSTYLE) | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE
    # Per-pixel transparency refuses a window whose transparency was set the
    # simple way ("-alpha" above). Switching the layered style off and on resets that.
    _u32.SetWindowLongPtrW(hwnd, GWL_EXSTYLE, exstyle & ~WS_EX_LAYERED)
    _u32.SetWindowLongPtrW(hwnd, GWL_EXSTYLE, exstyle | WS_EX_LAYERED)
    _u32.SetWindowDisplayAffinity(hwnd, 0x00000011)  # WDA_EXCLUDEFROMCAPTURE
    surface = _LayeredSurface(hwnd)
    blank = np.zeros((_CH, _CW, 4), np.uint8)
    surface.show(blank, wx, wy)

    # --- the invisible text field that takes the keys while typing ----------------
    # The overlay window never takes focus, so typing goes to a separate,
    # fully transparent window holding a tkinter Entry; the pill draws its text.
    keys_win = tk.Toplevel(root)
    keys_win.overrideredirect(True)
    keys_win.attributes("-alpha", 0.0)
    keys_win.attributes("-topmost", True)
    keys_win.geometry("1x1+0+0")
    entry = tk.Entry(keys_win)
    entry.pack()
    keys_win.withdraw()
    keys_win.update_idletasks()
    keys_hwnd = _u32.GetAncestor(ctypes.c_void_p(keys_win.winfo_id()), 2) or ctypes.c_void_p(keys_win.winfo_id())
    _u32.SetWindowDisplayAffinity(keys_hwnd, 0x00000011)
    typing: dict = {"open": False, "previous": None}

    def open_typing() -> None:
        # The overlay never takes focus, so the window in front is still yours; remember it.
        typing["previous"] = _u32.GetForegroundWindow()
        keys_win.geometry(f"1x1+{centre[0]}+{centre[1]}")
        keys_win.deiconify()
        # Windows lets a program take the keyboard only if it got the last
        # input. After a click on the overlay it did; after the type key it
        # did NOT (a keyboard hook only watches keys). Sending one key that
        # means nothing (0xE8, the same "mask key" hotkey.py uses against
        # Alt's menu bar) makes us the last input, so the box gets the keys.
        _u32.keybd_event(0xE8, 0, 0, 0)
        _u32.keybd_event(0xE8, 0, 2, 0)  # 2 = key up
        keys_win.focus_force()
        entry.focus_set()
        typing["open"] = True

    def close_typing(give_back: bool = True) -> None:
        if not typing["open"]:
            return
        typing["open"] = False
        entry.delete(0, "end")
        keys_win.withdraw()
        # Hand the keyboard back to the window you were in, so "type my email
        # here" acts on it and your next keys land there.
        if give_back and typing["previous"]:
            _u32.SetForegroundWindow(typing["previous"])

    def send_typing(_event=None) -> None:
        text = entry.get().strip()
        close_typing()
        if text and _type_handler is not None:
            threading.Thread(target=_type_handler, args=(text,), daemon=True, name="overlay-type").start()

    def typing_focus_out(_event) -> None:
        # Clicking anywhere else closes it; checked a moment later, because
        # focus moves briefly while the field opens.
        keys_win.after(150, lambda: typing["open"] and keys_win.focus_get() is None and close_typing(False))

    entry.bind("<Return>", send_typing)
    entry.bind("<Escape>", lambda _e: close_typing())
    entry.bind("<FocusOut>", typing_focus_out)

    def open_settings() -> None:
        from jarvis.settings.launch import open_settings as launch  # here, so the overlay loads without it

        threading.Thread(target=launch, daemon=True, name="overlay-settings").start()

    def talk() -> None:
        if _talk_handler is not None:
            threading.Thread(target=_talk_handler, daemon=True, name="overlay-talk").start()

    # --- motion ---------------------------------------------------------------------
    # Responses follow Apple's defaults (WWDC 2018): about a third of a second,
    # critically damped for changes Jarvis causes. The orb's size gets a
    # little bounce: it answers your own press, like a button giving under a finger.
    # With Windows' animation effects off, sizes change at once and the orb's
    # ripples, glimmer and sparkles stop; only fades remain.
    moving = _animations_on()
    orb_r = Spring(_R_IDLE, 0.32 if moving else 0, 0.78)
    appear = Spring(0.0, 0.30 if moving else 0.12)
    pill_w = Spring(_PILL_MIN, 0.34 if moving else 0)
    pill_h = Spring(_PILL_H1, 0.28 if moving else 0)
    stop_shown = Spring(0.0, 0.20)
    dark = Spring(0.0, 0.45)
    orb, auto = Orb(), _AutoLevel()
    look_vec = ORB_LOOKS["idle"].copy()
    renderer = _Renderer()
    card_now: Card | None = None
    card_old: Card | None = None
    fade = 1.0
    hover: str | None = None
    hover_left_at = 0.0       # when the mouse left the orb/pill (the controls stay a moment)
    press: dict = {"element": None, "x": 0, "y": 0, "dragging": False, "grab": (0, 0)}
    shown: dict = {"look": None}
    last = time.monotonic()
    last_grab = 0.0
    fast = False              # 1 ms timer resolution on (only while animating)
    winmm = ctypes.windll.winmm
    last_frame_key = None
    was_busy = False

    def set_fast(on: bool) -> None:
        # Windows' timer normally ticks every 15.6 ms, so after(16) really
        # waits 31 ms (32 fps). 1 ms ticks give 60 fps, but cost a little
        # battery, so only while something moves.
        nonlocal fast
        if on and not fast:
            winmm.timeBeginPeriod(1)
        elif fast and not on:
            winmm.timeEndPeriod(1)
        fast = on

    # --- the mouse ---------------------------------------------------------------------
    def on_motion(event) -> None:
        nonlocal hover, centre, custom
        if press["element"] is not None:
            moved = math.hypot(event.x_root - press["x"], event.y_root - press["y"])
            if press["element"] in ("orb", "pill") and (press["dragging"] or moved > 4):
                press["dragging"] = True
                centre = (event.x_root - press["grab"][0], event.y_root - press["grab"][1])
                custom = True
            return
        hover = element_at(shown["look"], event.x, event.y)

    def on_leave(_event) -> None:
        nonlocal hover, hover_left_at
        if press["element"] is None:
            hover, hover_left_at = None, time.monotonic()

    def on_press(event) -> None:
        element = element_at(shown["look"], event.x, event.y)
        press.update(element=element, x=event.x_root, y=event.y_root, dragging=False,
                     grab=(event.x_root - centre[0], event.y_root - centre[1]))

    def on_release(event) -> None:
        element, dragged = press["element"], press["dragging"]
        press.update(element=None, dragging=False)
        if dragged:
            _save_orb_pos(*centre)
            return
        # Act on release, and only if the mouse is still on what was pressed
        # (Apple's tap rule: you can cancel by sliding off).
        if element is None or element != element_at(shown["look"], event.x, event.y):
            return
        card = shown["look"].card if shown["look"] else None
        if element in ("orb", "mic"):
            close_typing(give_back=False)
            talk()
        elif element == "stop":
            threading.Thread(target=stop.stop_everything, daemon=True).start()
        elif element == "keys":
            open_typing()
        elif element == "gear":
            open_settings()
        elif element == "send":
            send_typing()
        elif element == "pill" and card is not None and card.kind == "status" and get_state() == "idle":
            set_reply("")  # click a lingering reply to dismiss it

    root.bind("<Motion>", on_motion)
    root.bind("<B1-Motion>", on_motion)
    root.bind("<Leave>", on_leave)
    root.bind("<ButtonPress-1>", on_press)
    root.bind("<ButtonRelease-1>", on_release)

    def draw() -> int:
        """Work out and draw one frame; returns how many ms to wait before the next."""
        nonlocal last, card_now, card_old, fade, centre, look_vec, last_grab, last_frame_key, was_busy
        now = time.monotonic()
        dt, last = min(now - last, 0.1), now
        snap = _snapshot()
        busy = snap.state != "idle"
        if not show_hud:
            busy = False  # JARVIS_INDICATOR=false: the idle orb only
        if _typing_requested.is_set():
            _typing_requested.clear()
            if not busy and not typing["open"]:
                open_typing()
        if busy and not was_busy:
            close_typing()  # a voice request started: typing gives way
            if not custom:
                centre = default_centre()  # follow you to the monitor you're on
            _u32.SetWindowPos(hwnd, ctypes.c_void_p(-1), 0, 0, 0, 0, 0x0002 | 0x0001 | 0x0010)  # back on top
        was_busy = busy

        # What to show.
        if typing["open"]:
            card = Card(kind="input", text=entry.get(), caret=entry.index("insert"))
        elif busy or (snap.reply and now < snap.reply_until):
            card = layout_card(snap, now, _speech_progress())
        elif hover is not None or now - hover_left_at < 0.5:
            card = Card(kind="controls") if show_idle_orb else None
        else:
            card = None
        if (card.fade_key() if card else None) != (card_now.fade_key() if card_now else None):
            card_old = card_now if (card_now is not None and fade > 0.5) else card_old
            fade = 0.0 if card_now is not None else 1.0
        if card is not None:
            card_now = card
        fade = min(1.0, fade + dt / 0.16)

        mode = snap.state if busy else ("idle" if snap.state == "idle" else snap.state)
        if not busy and card is not None and card.kind == "status":
            mode = "replying"  # a lingering reply keeps the orb lit
        if busy:
            target_r = _R_LISTEN if snap.state == "listening" else _R_ACTIVE
        elif card is not None or hover == "orb":
            target_r = _R_HOVER if card is None or card.kind != "status" else _R_ACTIVE * 0.85
        else:
            target_r = _R_IDLE
        orb_r.target = target_r if (show_idle_orb or busy or card is not None) else 0.0
        appear.target = 1.0 if card is not None else 0.0
        if card is not None:
            w, h = card_size(card)
            pill_w.target, pill_h.target = w, h
        else:
            pill_w.target = _PILL_MIN  # tuck back into the orb along the path it came out on
        stop_shown.target = 1.0 if (card is not None and card.stop) else 0.0

        # Loudness drives the orb: your voice while listening, Jarvis's while speaking.
        if snap.state == "listening":
            level = auto.step(20 * math.log10(max(mic_rms, 1e-6)), dt)
        elif snap.state == "speaking":
            level = _speech_level()
        else:
            level = 0.0
        target_look = ORB_LOOKS.get(mode, ORB_LOOKS["idle"])
        if snap.state == "listening":  # the orb lights up as you speak
            target_look = target_look + (_CYAN - target_look) * min(1.0, orb.level * 1.2)
        look_vec = look_vec + (target_look - look_vec) * min(1.0, dt / 0.22)
        orb.advance(dt, level, mode, moving)

        # The glass follows what is behind it, a few times a second while the pill is out.
        if appear.value > 0.01 or appear.target > 0:
            if now - last_grab > 0.15:
                last_grab = now
                x, y = window_xy()
                renderer.backdrop = blur_backdrop(surface.capture_behind(x, y))
                renderer.backdrop_version += 1
                left, top, right, bottom = pill_box(shown["look"]) if shown["look"] else (0, 0, _CW, _CH)
                region = renderer.backdrop[max(0, int(top)):max(1, int(bottom)), max(0, int(left)):max(1, int(right))]
                lum = luminance(region) if region.size else 1.0
                # Hysteresis: switch to dark glass below 0.42, back to light above 0.52.
                if lum < 0.42:
                    dark.target = 1.0
                elif lum > 0.52:
                    dark.target = 0.0

        for spring in (orb_r, appear, pill_w, pill_h, stop_shown, dark):
            spring.step(dt)

        look = Look(orb_r=max(0.0, orb_r.value), orb_look=look_vec, appear=min(1.0, max(0.0, appear.value)),
                    pill_w=pill_w.value, pill_h=pill_h.value, card=card_now if appear.value > 0.01 else None,
                    old_card=card_old if fade < 1.0 else None, fade=fade,
                    stop=min(1.0, max(0.0, stop_shown.value)), hover=hover, dark=min(1.0, max(0.0, dark.value)),
                    caret_on=(now % 1.06) < 0.62, slide=10.0 if moving else 0.0, moving=moving)
        if appear.value <= 0.01 and appear.target == 0:
            card_now, card_old = None, None

        animating = busy or card is not None or not all(
            s.settled() for s in (orb_r, appear, pill_w, pill_h, stop_shown, dark)) or fade < 1.0 or (
            np.abs(target_look - look_vec).max() > 0.003)
        set_fast(animating)
        wx_, wy_ = window_xy()
        frame_key = (round(look.orb_r, 2), look.card.key() if look.card else None, look.hover, wx_, wy_,
                     round(look.appear, 3))
        if animating or frame_key != last_frame_key:
            if look.orb_r < 0.5 and look.card is None:
                surface.show(blank, wx_, wy_)
            else:
                surface.show(renderer.frame(paint_orb(orb, look.orb_r, look_vec, moving), look), wx_, wy_)
            last_frame_key = frame_key
        shown["look"] = look
        if animating:
            return max(1, int(1000 / _FPS - (time.monotonic() - now) * 1000))
        return 50  # at rest: nothing moves, so nothing is drawn; just check for news

    def tick() -> None:
        """
        One frame, then book the next one, whatever happened in between.

        Windows refuses the drawing calls now and then (UpdateLayeredWindow,
        or BitBlt for the glass) while the screen is locked, during a UAC
        prompt, sleep/resume or a display change: they raise OSError. Before
        2026-12-17 that error left tick() before it booked the next frame,
        so the overlay froze for good until Jarvis restarted
        (AUDIT-2026-12-17 H4). Now that frame is skipped and the next one,
        50 ms later, tries again. Other errors are real bugs: they still
        stop the overlay loudly (tkinter prints the traceback to the log).
        """
        try:
            delay = draw()
        except OSError as e:
            _glitches.report("frame skipped", e)
            delay = 50
        root.after(delay, tick)

    tick()
    root.mainloop()


def start(show_hud: bool = True, show_pill: bool = True) -> None:
    """Open the overlay window in its own background thread. show_pill: the small orb while idle."""
    threading.Thread(target=_run, args=(show_hud, show_pill), daemon=True, name="indicator").start()
