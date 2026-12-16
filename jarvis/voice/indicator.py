"""
indicator.py: Jarvis's on-screen HUD plate, the idle pill and the typed-input box.

The HUD (Reactor design, 2026-12-16, which replaced the Amber hand design of
2026-12-10; colours in style.py):
- A 536 px ink plate with cut corners above the taskbar while Jarvis is busy:
  the reactor, a small cluster of turning rings (white = your voice,
  cyan = Jarvis), and at most two lines of text that say the one thing that
  matters in that state (see layout_text).
- Drawn with Pillow and numpy: the plate, Stop button and text are drawn
  once and cached; each frame paints only the 56 px reactor, then shows it via
  ImageTk.PhotoImage on a borderless tkinter window with colour-key
  transparency (#010203).
- Hidden from screenshots (WDA_EXCLUDEFROMCAPTURE) and non-activating
  (WS_EX_NOACTIVATE), so it never steals focus or photobombs look_at_screen.
- Interactive: click the diamond Stop button to halt Jarvis, drag anywhere else
  to reposition, double-click to re-center above the active monitor's taskbar.

The pill: while Jarvis is idle (and the HUD is hidden) a small plate sits
near the taskbar. Click its mic to talk (or to stop Jarvis if it is busy),
its keyboard to type a request, its gear for Settings; drag its grip
(or anywhere that is not a button) to move it. Its position is saved in data/pill.json.
It lives in this same window thread as a second (Toplevel) window.
JARVIS_PILL=false turns it off (the hotkey, wake word and tray still work).

The text box (phase 7): the keyboard button opens a one-line ink plate
just above the pill (render_box). Unlike the pill and the HUD it must take
keyboard focus (you type into it), so it is a normal activating window; it
is still hidden from screenshots. Enter or the send button sends, Esc or
clicking elsewhere closes it. The talk hotkey keeps meaning voice: if a
voice request starts, the box closes.
"""

import ctypes
from ctypes import wintypes
import functools
import json
import math
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from jarvis import stop
from jarvis.voice import style

TAU = 2 * math.pi

# --- shared state written by voice/brain threads, read by the HUD thread ---
_state_lock = threading.Lock()
state = "idle"  # idle | listening | thinking | speaking | stopped | error
_status_text = ""  # e.g. "Searching Google", "Building sheet"
_caption_text = ""  # live user transcript or Jarvis sentence
_thinking_started: float | None = None
mic_rms = 0.0  # loudness of the latest microphone chunk, 0..1 of full scale
_speech: tuple[float, np.ndarray, float] | None = None
# What clicking the pill's mic does (set by main.py; the listener decides
# whether that means "listen" or "stop").
_talk_handler = None
# What pressing Enter in the pill's text box does with the text (set by main.py).
_type_handler = None


def set_talk_handler(fn) -> None:
    """Register the function the pill's mic button calls."""
    global _talk_handler
    _talk_handler = fn


def set_type_handler(fn) -> None:
    """Register the function that gets the text typed into the pill's box (fn(text))."""
    global _type_handler
    _type_handler = fn


def set_state(new_state: str) -> None:
    """Switch the HUD's visual mode and track when thinking/tools started."""
    global state, _thinking_started
    with _state_lock:
        if new_state == "thinking" and state != "thinking":
            _thinking_started = time.monotonic()
        elif new_state in ("idle", "listening", "stopped", "error"):
            _thinking_started = None
        state = new_state


def get_state() -> str:
    """Return the current HUD state string."""
    with _state_lock:
        return state


def set_status(label: str) -> None:
    """Set the short uppercase HUD telemetry label (e.g. 'Searching Google')."""
    global _status_text
    with _state_lock:
        _status_text = (label or "").strip()


def set_caption(text: str) -> None:
    """Set the live caption: your words while listening, the sentence while speaking."""
    global _caption_text
    with _state_lock:
        _caption_text = " ".join((text or "").split())


def set_speech(samples: np.ndarray, rate: int) -> None:
    """Precompute a 30 ms loudness envelope just before audio playback begins."""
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
    """Clear active speech envelope when playback ends or is stopped."""
    global _speech
    _speech = None


def _speech_level() -> float:
    snap = _speech
    if snap is None:
        return 0.0
    start, env, step = snap
    i = int((time.monotonic() - start) / step)
    return float(env[i]) if 0 <= i < len(env) else 0.0


def _snapshot_hud() -> tuple[str, str, str, float | None]:
    with _state_lock:
        return state, _status_text, _caption_text, _thinking_started


# --- the live element: the reactor (Reactor design, 2026-12-16) --------------
# A small ring cluster in the spirit of a film-style AI heads-up display. It
# replaced Hex's braided dot scope (2026-12-08 to 2026-12-16; MIT, Christopher
# Langton, still credited in the README). Four parts, from the outside in:
#   1. a ring of fine ticks turning slowly: the "Jarvis is on" sign;
#   2. a ring of five arc segments spinning the other way. Its speed is the
#      state: slow while listening, fast while thinking, still when stopped;
#   3. a ring of short bars that grow with loudness (your voice while
#      listening, Jarvis's while speaking). This is what the waveform did;
#   4. a core that swells and brightens with loudness and breathes while thinking.
#
# Why numpy instead of PIL drawing: each pixel's distance from the centre and
# its angle are worked out once, at import. A frame is then about a dozen array
# operations on 56 x 56 pixels (well under a millisecond), and every edge comes
# out soft (anti-aliased) for free, because coverage is computed per pixel.
REACTOR = 56                 # px: the reactor's square field
_TICK_R = (24.6, 27.2)       # the outer tick ring: inner and outer radius (px)
_TICKS, _TICK_FILL = 60, 0.34  # 60 ticks, each a third of its slot
_ARC_R = (17.6, 21.2)        # the arc ring
_ARCS, _ARC_FILL = 5, 0.8    # five segments, each 80% of its slot
_RING_R = (14.4, 15.2)       # a thin fixed ring between the arcs and the bars
_BAR_R0, _BAR_MAX = 9.0, 4.6  # loudness bars start at 9 px and grow up to 4.6 px longer
_BARS, _BAR_FILL = 28, 0.5
_CORE_R = 4.6                # the core's radius at rest
# How fast the arc ring turns in each state (turns a second). A quick glance
# tells listening (slow) from thinking (fast) without reading the text.
SPIN = {"listening": 0.18, "thinking": 0.85, "speaking": 0.3, "error": 0.0, "stopped": 0.0}
ENTER = 0.35                 # seconds the rings take to open out from the core when the HUD appears

_yy, _xx = np.mgrid[0:REACTOR, 0:REACTOR].astype(np.float32) + 0.5
_DX, _DY = _xx - REACTOR / 2, _yy - REACTOR / 2
_RADIUS = np.hypot(_DX, _DY)                  # each pixel's distance from the centre
_ANGLE = np.arctan2(_DY, _DX) % TAU           # and its angle (0 = 3 o'clock, clockwise on screen)


def _band(r0: float, r1: float, radius=_RADIUS) -> np.ndarray:
    """How much of each pixel lies between radius r0 and r1 (0..1, soft at the edges)."""
    return np.clip(np.minimum(radius - r0, r1 - radius) + 0.5, 0.0, 1.0)


def _slots(turn: float, count: int, fill: float) -> np.ndarray:
    """
    How much of each pixel falls inside one of `count` equal slices of the
    circle, each filled `fill` of the way, the whole pattern turned by `turn`
    radians. The distance to the slice's edge is measured along the circle in
    pixels (angle x radius), so edges are equally soft near and far from the centre.
    """
    slot = TAU / count
    a = (_ANGLE - turn) % slot
    span = slot * fill
    inside = np.minimum(a, span - a)          # positive inside the slice
    outside = -np.minimum(a - span, slot - a)  # negative in the gap after it
    return np.clip(np.where(a <= span, inside, outside) * _RADIUS + 0.5, 0.0, 1.0)


# The parts that never move, computed once.
_TICK_BAND = _band(*_TICK_R)
_ARC_BAND = _band(*_ARC_R)
_RING = _band(*_RING_R)
_BAR_SLOTS = _slots(0.0, _BARS, _BAR_FILL)
_BAR_INDEX = (_ANGLE // (TAU / _BARS)).astype(int) % _BARS  # which bar's slice each pixel is in


class Reactor:
    """The reactor's motion: feed it loudness with advance(), draw it with paint_reactor()."""

    def __init__(self) -> None:
        rng = np.random.default_rng(7)
        self.level = 0.0               # loudness, smoothed (0..1)
        self.bars = np.zeros(_BARS)    # each bar's length (0..1)
        self.spin = 0.0                # the arc ring's speed now, easing toward SPIN[state]
        self.arc_turn = self.tick_turn = 0.0
        self.time = self.shown_for = 0.0
        # Each bar wobbles at its own speed, so loud speech ripples round the
        # ring instead of every bar jumping together.
        self._phase = rng.uniform(0, TAU, _BARS)
        self._speed = rng.uniform(2.2, 5.5, _BARS)

    def advance(self, dt: float, level: float, hud_state: str) -> None:
        """Move dt seconds forward with loudness `level` (0..1) in `hud_state`."""
        dt = min(dt, 0.25)  # after a stall, don't jump
        tau = 0.04 if level > self.level else 0.14  # rise fast, fall slower
        self.level += (level - self.level) * (1 - math.exp(-dt / tau))
        self.spin += (SPIN.get(hud_state, 0.0) - self.spin) * (1 - math.exp(-dt / 0.3))
        self.arc_turn = (self.arc_turn - TAU * self.spin * dt) % TAU   # anticlockwise
        self.tick_turn = (self.tick_turn + TAU * 0.035 * dt) % TAU     # slowly clockwise
        self.time += dt
        self.shown_for += dt
        wobble = 0.5 + 0.5 * np.sin(self._phase + self.time * self._speed)
        target = self.level * (0.35 + 0.65 * wobble)
        rate = np.where(target > self.bars, 1 - math.exp(-dt / 0.05), 1 - math.exp(-dt / 0.2))
        self.bars += (target - self.bars) * rate


class _AutoLevel:
    """Adapts mic loudness dynamically between room noise floor and peak speech."""

    def __init__(self):
        self.peak, self.room = -30.0, -60.0

    def step(self, db: float, dt: float) -> float:
        self.peak = db if db > self.peak else self.peak + (db - self.peak) * (1 - math.exp(-dt / 3.0))
        tau = 0.3 if db < self.room else 6.0
        self.room += (db - self.room) * (1 - math.exp(-dt / tau))
        top = max(self.peak, self.room + 16, -50.0)
        return float(np.clip((db - self.room - 3) / (top - self.room - 3), 0, 1))


# --- the HUD look (Orb design, 2026-12-16) ----------------------------------
# Layout and feel follow the qualities of OpenAI's Skydive overlay (watched
# 2026-12-16): small, top centre, out of the way, a soft floating mark with a
# glass caption under it and a round stop button. The mark itself stays
# Jarvis's own reactor, in Jarvis's cyan; nothing of OpenAI's is copied.
#
#            ( reactor orb )           <- floats, soft shadow and cyan glow
#     [ Searching Google  1.4s    (■) ] <- glass pill grows out from under it
#
# The reactor's colour and motion carry the state; the pill carries the words:
#   listening  white bars and core driven by your mic     "Listening..." / your words
#   thinking   cyan, arc ring spinning fast, core breathes  "Searching Google  1.4s" / "You: ..."
#   speaking   cyan bars and core driven by Jarvis's audio  the sentence being spoken
#   error      red, still                                  the reason
#   stopped    grey, still                                 "Stopped"
#
# Why it looks smoother than the old plate: the window is drawn with per-pixel
# alpha (UpdateLayeredWindow), so edges are anti-aliased against whatever is
# behind, shadows are soft and the glass is see-through. The old colour-key
# window could only make each pixel fully drawn or fully invisible.
# Why it moves smoothly: every size and fade is a spring (see Spring), so a
# change mid-animation (a new caption, Jarvis stopping) bends the motion from
# wherever it is instead of jumping.

_CW, _CH = 600, 150          # the window; everything outside the orb and pill is see-through
_ORB_CX, _ORB_CY = _CW / 2, 44.0   # the orb's centre: its 88 px patch (glow, shadow) starts at the window top
_ORB_R = 29.5                # the orb's glass disc, just outside the reactor's tick ring
_ORB_PATCH = 88              # the square patch the orb, glow and shadow are drawn in
_PILL_TOP = _ORB_CY + 19     # the pill's top edge tucks under the orb's lower half
_H1, _H2 = 40, 60            # pill height with one line of text, with two
_PAD_L = 18                  # text inset from the pill's left end
_STOP_R = 11                 # the round Stop button's radius
_STOP_GAP = 12               # space between the text and the Stop button
_TEXT_W = 440                # most text per line (px)
_LINE_H = 20                 # px between text baselines
_PILL_MIN = round(2 * _ORB_R)  # collapsed pill: as wide as the orb, so it grows out of it
_PILL_MAX = _CW - 40
_GLASS = 0.92                # the pill's opacity: a hint of what's behind, text still crisp over busy pages
_FPS = 60
_KEY = (1, 2, 3)             # colour-key transparency, still used by the idle pill and the text box


def _rgb01(rgb: tuple[int, int, int]) -> np.ndarray:
    """(63, 215, 255) -> array([0.25, 0.84, 1.0]): numpy maths works in 0..1."""
    return np.array(rgb, np.float32) / 255.0


# Each state's (rings, hot) colours: "rings" for the tick and arc rings,
# "hot" for the loudness bars and the core. Your voice is white, Jarvis is
# the accent (the style.py rule), so while listening the rings stay Jarvis's
# but the parts that move with sound are yours.
_PALETTE = {
    "listening": (_rgb01(style.ACCENT_DIM), _rgb01(style.YOU)),
    "thinking": (_rgb01(style.ACCENT), _rgb01(style.ACCENT)),
    "speaking": (_rgb01(style.ACCENT), _rgb01(style.ACCENT_HOT)),
    "error": (_rgb01((150, 50, 44)), _rgb01(style.RED)),
    "stopped": (_rgb01((40, 54, 62)), _rgb01(style.GREY)),
}
_PLATE = _rgb01(style.INK)  # the orb's glass: the reactor is painted onto this colour
_BUSY = ("listening", "thinking", "speaking")  # the states that show a Stop button


def paint_reactor(reactor: Reactor, rings: np.ndarray, hot: np.ndarray, pulse: bool) -> np.ndarray:
    """
    Draw the reactor as a REACTOR x REACTOR RGB image (uint8) on the orb's ink glass.
    rings / hot: the state's two colours (0..1 arrays, eased by the caller).
    pulse: thinking, so the core breathes even with no sound.
    """
    lv = reactor.level
    # Open out from the core when the HUD appears: nothing beyond `reach` px yet.
    reach = (REACTOR / 2 + 1) * min(1.0, reactor.shown_for / ENTER) ** 0.6
    shown = np.clip(reach - _RADIUS + 0.5, 0.0, 1.0)

    ticks = _TICK_BAND * _slots(reactor.tick_turn, _TICKS, _TICK_FILL)
    arcs = _ARC_BAND * _slots(reactor.arc_turn, _ARCS, _ARC_FILL)
    ring_light = np.maximum(np.maximum(ticks * 0.45, arcs * 0.95), _RING * 0.35)

    bar_tip = _BAR_R0 + 1.0 + reactor.bars[_BAR_INDEX] * _BAR_MAX
    bars = _BAR_SLOTS * np.clip(np.minimum(_RADIUS - _BAR_R0, bar_tip - _RADIUS) + 0.5, 0.0, 1.0)
    breath = 0.5 + 0.5 * math.sin(reactor.time * TAU / 1.4) if pulse else 0.0
    core_r = _CORE_R + 2.2 * lv + 0.9 * breath
    core = np.clip(core_r + 0.5 - _RADIUS, 0.0, 1.0) * (0.75 + 0.25 * max(lv, breath))
    halo = np.exp(-((_RADIUS / (core_r + 4.5)) ** 2)) * (0.18 + 0.3 * max(lv, breath)) * (1 - core)
    hot_light = np.minimum(np.maximum(bars * (0.55 + 0.45 * lv), core) + halo, 1.0)

    out = _PLATE + (rings - _PLATE) * (ring_light * shown)[..., None]
    out = out + (hot - out) * (hot_light * shown)[..., None]
    return (np.clip(out, 0.0, 1.0) * 255.0).astype(np.uint8)


# --- motion: springs ------------------------------------------------------------
class Spring:
    """
    A value that follows its target like a damped spring (Apple's fluid-
    interface model, WWDC 2018). Two knobs instead of physics constants:
      response: roughly how many seconds it takes to get there (lower = snappier);
      damping:  1.0 = arrives without overshooting (the calm default),
                below 1 = overshoots and settles (only for momentum-driven motion).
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

    def settled(self, tolerance: float = 0.5) -> bool:
        return abs(self.value - self.target) < tolerance and abs(self.velocity) < tolerance * 4


def _animations_on() -> bool:
    """Windows' own "Animation effects" switch (Settings > Accessibility > Visual effects)."""
    on = ctypes.c_int(1)
    ctypes.windll.user32.SystemParametersInfoW(0x1042, 0, ctypes.byref(on), 0)  # SPI_GETCLIENTAREAANIMATION
    return bool(on.value)


# --- text ------------------------------------------------------------------------
_FONT: ImageFont.FreeTypeFont | None = None  # loaded on first use by _fonts()
_FONT_STRONG: ImageFont.FreeTypeFont | None = None


def _fonts() -> ImageFont.FreeTypeFont:
    """
    The HUD's text font: Segoe UI, 14 px, the Windows system font (Apple's
    advice: start from the platform's own font; it is tuned for reading at
    small sizes, and it is what the rest of the screen uses).
    """
    global _FONT
    if _FONT is None:
        _FONT = ImageFont.truetype("segoeui.ttf", 14)
    return _FONT


def _strong_font() -> ImageFont.FreeTypeFont:
    """Segoe UI Semibold, for what Jarvis is doing: weight, not size or capitals, makes it stand out."""
    global _FONT_STRONG
    if _FONT_STRONG is None:
        _FONT_STRONG = ImageFont.truetype("seguisb.ttf", 14)
    return _FONT_STRONG


def _font_for(colour: tuple[int, int, int]) -> ImageFont.FreeTypeFont:
    """Accent-coloured spans are Jarvis's status line, set in the semibold face."""
    return _strong_font() if colour == style.ACCENT else _fonts()


def wrap_lines(text: str, font: ImageFont.FreeTypeFont, max_w: int) -> list[str]:
    """
    Split text into lines no wider than max_w pixels, breaking between words.
    A single word wider than a whole line gets a line of its own, cut with "...".
    """
    return list(_wrap_cached(text, font, max_w))


# Why the caches: the HUD lays its text out 60 times a second, but the text
# changes only a few times a second. Measuring every word with the font each
# frame cost up to 5 ms (more than drawing the frame); remembering the answer
# for the last few hundred texts makes a repeat free.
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


# A span is (text, colour): one line of the HUD is a list of spans side by side.
Span = tuple[str, tuple[int, int, int]]


def layout_text(hud_state: str, status: str, caption: str, timer: str,
                progress: float | None = None) -> list[list[Span]]:
    """
    The HUD's text: at most two lines, each a list of coloured spans.

    - thinking: what it is doing, in the accent and semibold ("Searching
      Google", the brain sets it to the tool's label), plus a muted timer, and
      below it, muted, what it heard ("You: ..."). Two different facts, so no
      repetition.
    - everything else: the caption (the sentence, the error, "Listening..."),
      wrapped to two lines. A longer spoken sentence is shown two lines at a
      time, paged by how far through the audio Jarvis is (progress, 0..1).
    """
    font = _fonts()
    if hud_state == "thinking":
        head = status or "Thinking"
        room = _TEXT_W - (font.getlength("  " + timer) if timer else 0)
        first: list[Span] = [(_cut(head, _strong_font(), room), style.ACCENT)]
        if timer:
            first.append(("  " + timer, style.MUTED))
        out = [first]
        if caption:
            out.append([(_cut(caption, font, _TEXT_W), style.MUTED)])
        return out

    text = caption or status or hud_state.capitalize()
    lines = wrap_lines(text, font, _TEXT_W)
    if len(lines) > 2:
        if progress is not None:
            pages = [lines[i:i + 2] for i in range(0, len(lines), 2)]
            lines = pages[min(int(progress * len(pages)), len(pages) - 1)]
        else:
            lines = [lines[0], _cut(lines[1] + " " + lines[2], font, _TEXT_W)]
    colour = style.MUTED if hud_state == "stopped" else style.TEXT
    return [[(line, colour)] for line in lines]


def caption_pieces(text: str) -> list[str]:
    """
    Split text into pieces that each fit the HUD's two text lines whole. A
    silent (typed) reply shows them one after another instead of cutting a
    sentence off with "...". A single word too long for a line is cut.
    """
    font = _fonts()
    lines = wrap_lines(text, font, _TEXT_W)
    return [" ".join(lines[i:i + 2]) for i in range(0, len(lines), 2)]


def content_key(lines: list[list[Span]]) -> tuple:
    """
    The words, minus the thinking timer. The text cross-fades when this
    changes; the timer ticks ten times a second and must not trigger a fade.
    """
    return tuple(tuple(s for s in line if not _TIMER.match(s[0])) for line in lines)


_TIMER = re.compile(r"^\s+\d+(\.\d)?s$")


# --- drawing -------------------------------------------------------------------
# All drawing is numpy maths on premultiplied colour (each colour already
# multiplied by its opacity: Windows wants it that way, and layering two
# see-through things is then one multiply-add). Shapes come from distance
# fields: for each pixel, how far it is from the shape's edge. Coverage is
# "0.5 - distance" clipped to 0..1, which anti-aliases every edge for free,
# and a shadow is a soft fall-off of the same distance.
_YS = np.arange(_CH, dtype=np.float32)[:, None] + 0.5  # each row's centre
_XS = np.arange(_CW, dtype=np.float32)[None, :] + 0.5  # each column's centre
_py, _px = np.mgrid[0:_ORB_PATCH, 0:_ORB_PATCH].astype(np.float32) + 0.5
_ORB_DIST = np.hypot(_px - _ORB_PATCH / 2, _py - _ORB_PATCH / 2)               # from the orb's centre
_ORB_DIST_LOW = np.hypot(_px - _ORB_PATCH / 2, _py - _ORB_PATCH / 2 - 3)       # from 3 px lower: its shadow
_ORB_DISC = np.clip(_ORB_R + 0.5 - _ORB_DIST, 0.0, 1.0)
_ORB_SHADOW = 0.38 * np.exp(-np.maximum(_ORB_DIST_LOW - _ORB_R + 2, 0) ** 2 / 40)
_ORB_RIM = np.clip(1 - np.abs(_ORB_DIST - _ORB_R + 0.8), 0.0, 1.0) * np.clip((_ORB_PATCH / 2 - _py) / _ORB_R, 0.0, 1.0)
_ORB_GLOW = np.exp(-((_ORB_DIST - _ORB_R) / 7.0) ** 2) * (_ORB_DIST > _ORB_R - 1)
_WHITE = np.ones(3, np.float32)
_BLACK = np.zeros(3, np.float32)


def _round_box_distance(xs, ys, cx: float, cy: float, hw: float, hh: float, r: float) -> np.ndarray:
    """Signed distance from a rounded rectangle's edge: negative inside, positive outside (px)."""
    qx = np.abs(xs - cx) - (hw - r)
    qy = np.abs(ys - cy) - (hh - r)
    return np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - r


def _over(canvas: np.ndarray, rgb, alpha: np.ndarray, y0: int, x0: int) -> None:
    """Lay colour `rgb` (straight, 0..1) at opacity `alpha` (h x w) over the canvas at (x0, y0)."""
    h, w = alpha.shape
    region = canvas[y0:y0 + h, x0:x0 + w]
    a = alpha[..., None]
    region[..., :3] = rgb * a + region[..., :3] * (1 - a)
    region[..., 3:] = a + region[..., 3:] * (1 - a)


@dataclass
class Look:
    """Everything one frame shows, after the springs have moved."""
    appear: float           # 0 = gone, 1 = fully shown (drives fades and the pill's slide)
    pill_w: float
    pill_h: float
    lines: list             # the text now
    old_lines: list         # the text it is fading from (empty when not fading)
    fade: float             # 0..1 through that cross-fade
    stop: float             # 0..1 how shown the Stop button is
    hover_stop: bool
    glow: float             # 0..1 how bright the orb's outer glow is
    slide: float = 12.0     # px the pill travels out from under the orb (0 with animations off)


class _Renderer:
    """
    Builds HUD frames as the bytes Windows draws: premultiplied blue, green,
    red, alpha (uint8). The pill layer is cached and redrawn only when the
    pill itself changes (size, fade, text, Stop); the orb, which moves every
    frame, is drawn on top of a copy. At rest a frame costs about 1 ms
    instead of about 10 ms for drawing everything every time.
    """

    def __init__(self) -> None:
        self._texts: dict = {}
        self._base_key: tuple | None = None
        self._base: np.ndarray | None = None

    def text_image(self, lines: list[list[Span]]) -> np.ndarray:
        """The lines drawn once as straight RGBA (0..1), cached by their content."""
        key = tuple(tuple(line) for line in lines)
        if key not in self._texts:
            if len(self._texts) > 64:  # captions change all the time; keep the cache small
                self._texts.clear()
            width = max([sum(_font_for(c).getlength(t) for t, c in line) for line in lines] or [0])
            img = Image.new("RGBA", (int(math.ceil(width)) + 2, _LINE_H * 2 + 6), (0, 0, 0, 0))
            d = ImageDraw.Draw(img)
            for row, line in enumerate(lines):
                x = 0.0
                for text, colour in line:
                    font = _font_for(colour)
                    d.text((x, row * _LINE_H), text, font=font, fill=colour + (255,))
                    x += font.getlength(text)
            self._texts[key] = np.asarray(img, np.float32) / 255.0
        return self._texts[key]

    def pill_width(self, lines: list[list[Span]], stop_shown: bool) -> float:
        """How wide the pill should be for these lines: it hugs its text."""
        text_w = self.text_image(lines).shape[1] - 2 if lines else 0
        end = _STOP_GAP + 2 * _STOP_R + 9 if stop_shown else _PAD_L
        return float(min(max(_PAD_L + text_w + end, 120), _PILL_MAX))

    def frame(self, field: np.ndarray, look: Look) -> np.ndarray:
        """One frame: H x W x 4 uint8, premultiplied BGRA. field: paint_reactor()'s image."""
        # Rounded so a spring creeping its last fraction of a pixel doesn't redraw the pill.
        key = (round(look.pill_w * 2), round(look.pill_h * 2), round(look.appear, 3), content_key(look.lines),
               tuple(tuple(line) for line in look.lines), content_key(look.old_lines), round(look.fade, 2),
               round(look.stop, 2), look.hover_stop)
        if key != self._base_key:
            canvas = np.zeros((_CH, _CW, 4), np.float32)
            pill_alpha = min(1.0, max(0.0, (look.appear - 0.1) / 0.9))
            if pill_alpha > 0.003:
                self._pill(canvas, look, pill_alpha)
            self._base = (np.clip(canvas[..., [2, 1, 0, 3]], 0, 1) * 255 + 0.5).astype(np.uint8)
            self._base_key = key
        out = self._base.copy()
        # The orb, composed onto its own small patch of the frame only.
        x0, y0 = int(_ORB_CX - _ORB_PATCH / 2), int(_ORB_CY - _ORB_PATCH / 2)
        view = out[y0:y0 + _ORB_PATCH, x0:x0 + _ORB_PATCH]
        patch = view[..., [2, 1, 0, 3]].astype(np.float32) / 255.0
        self._orb(patch, field, look)
        view[...] = (np.clip(patch[..., [2, 1, 0, 3]], 0, 1) * 255 + 0.5).astype(np.uint8)
        return out

    def _pill(self, canvas: np.ndarray, look: Look, pill_alpha: float) -> None:
        # The pill slides out from under the orb as it appears and back under
        # it as it goes: the same path both ways (spatial consistency).
        top = _PILL_TOP - look.slide * (1 - look.appear)
        hw, hh = look.pill_w / 2, look.pill_h / 2
        cx, cy = _CW / 2, top + hh
        radius = min(hh, 20.0)
        x0, x1 = max(0, int(cx - hw - 16)), min(_CW, int(math.ceil(cx + hw + 16)))
        y0, y1 = max(0, int(top - 6)), min(_CH, int(math.ceil(top + look.pill_h + 18)))
        xs, ys = _XS[:, x0:x1], _YS[y0:y1]

        # A soft shadow 4 px below: lifts the glass off whatever is behind it.
        shadow_d = _round_box_distance(xs, ys, cx, cy + 4, hw, hh, radius)
        _over(canvas, _BLACK, 0.30 * pill_alpha * np.exp(-np.maximum(shadow_d, 0) ** 2 / 60), y0, x0)

        # The glass: ink, a touch lighter towards the top, with a hairline of
        # light on its upper edge (light catching the material).
        d = _round_box_distance(xs, ys, cx, cy, hw, hh, radius)
        cover = np.clip(0.5 - d, 0.0, 1.0)
        from_top = np.clip((ys - top) / look.pill_h, 0.0, 1.0)
        rgb = _PLATE + 0.05 * (1 - from_top)[..., None]
        rim = np.clip(1 - np.abs(d + 0.8), 0.0, 1.0) * (0.22 * (1 - from_top) + 0.05)
        rgb = rgb + (1 - rgb) * rim[..., None]
        _over(canvas, rgb, cover * pill_alpha * (_GLASS + (1 - _GLASS) * rim), y0, x0)

        # The text, clipped to the glass and kept clear of the Stop button (it
        # is revealed as the pill widens). New words replace old ones in two
        # halves, old out then new in, so two sentences never sit on top of
        # each other half-faded.
        text_x = int(round(cx - hw + _PAD_L))
        block_h = _LINE_H * (max(len(look.lines), 1) - 1) + 18
        text_y = int(round(cy - block_h / 2 - 3))
        stop_left = cx + hw - 9 - 2 * _STOP_R - _STOP_GAP / 2
        room = cover * np.clip(stop_left - xs, 0.0, 1.0) if look.stop > 0.01 else cover
        if look.old_lines:
            old_w, new_w = max(0.0, 1 - 2 * look.fade), max(0.0, 2 * look.fade - 1)
        else:
            old_w, new_w = 0.0, 1.0
        for lines, weight in ((look.old_lines, old_w), (look.lines, new_w)):
            if lines and weight > 0.01:
                self._text(canvas, lines, text_x, text_y, weight * pill_alpha, room, x0, y0)

        if look.stop > 0.01:
            self._stop(canvas, cx + hw - 9 - _STOP_R, cy, look.stop * pill_alpha, look.hover_stop)

    def _text(self, canvas, lines, x, y, alpha, cover, cover_x0, cover_y0) -> None:
        img = self.text_image(lines)
        h, w = img.shape[:2]
        # Only the part that lies on the glass and inside the window.
        left, top = max(x, cover_x0), max(y, cover_y0)
        right = min(x + w, cover_x0 + cover.shape[1])
        bottom = min(y + h, cover_y0 + cover.shape[0])
        if right <= left or bottom <= top:
            return
        part = img[top - y:bottom - y, left - x:right - x]
        clip = cover[top - cover_y0:bottom - cover_y0, left - cover_x0:right - cover_x0]
        _over(canvas, part[..., :3], part[..., 3] * clip * alpha, top, left)

    def _stop(self, canvas, cx: float, cy: float, alpha: float, hover: bool) -> None:
        """Stop: a light round button with a dark square, the accent when the mouse is on it."""
        size = 2 * _STOP_R + 4
        x0, y0 = int(cx - size / 2), int(cy - size / 2)
        xs, ys = _XS[:, x0:x0 + size], _YS[y0:y0 + size]
        disc = np.clip(_STOP_R + 0.5 - np.hypot(xs - cx, ys - cy), 0.0, 1.0)
        _over(canvas, _rgb01(style.ACCENT if hover else (226, 236, 241)), disc * alpha, y0, x0)
        square = np.clip(4.5 - np.abs(xs - cx), 0.0, 1.0) * np.clip(4.5 - np.abs(ys - cy), 0.0, 1.0)
        _over(canvas, _PLATE, square * alpha, y0, x0)

    def _orb(self, canvas: np.ndarray, field: np.ndarray, look: Look) -> None:
        """The reactor on a disc of ink glass, with a soft shadow and a cyan glow round it."""
        x0 = y0 = 0  # `canvas` is the orb's own patch of the frame
        a = min(1.0, look.appear * 1.6)  # the orb arrives first, then the pill grows out of it
        _over(canvas, _BLACK, _ORB_SHADOW * a, y0, x0)
        _over(canvas, _rgb01(style.ACCENT), _ORB_GLOW * (0.10 + 0.22 * look.glow) * a, y0, x0)
        disc_rgb = np.broadcast_to(_PLATE, (_ORB_PATCH, _ORB_PATCH, 3)).copy()
        o = (_ORB_PATCH - REACTOR) // 2
        disc_rgb[o:o + REACTOR, o:o + REACTOR] = field.astype(np.float32) / 255.0
        disc_rgb = disc_rgb + (1 - disc_rgb) * (_ORB_RIM * 0.25)[..., None]
        _over(canvas, disc_rgb, _ORB_DISC * 0.96 * a, y0, x0)


def _straight_rgba(frame: np.ndarray) -> Image.Image:
    """A frame (premultiplied BGRA) as an ordinary see-through PIL image, for tests and screenshots."""
    bgra = frame.astype(np.float32)
    alpha = bgra[..., 3:4]
    rgb = np.where(alpha > 0, bgra[..., 2::-1] * 255 / np.maximum(alpha, 1), 0)
    return Image.fromarray(np.concatenate([np.clip(rgb + 0.5, 0, 255), alpha], axis=2).astype(np.uint8), "RGBA")


def stop_hit(look: Look, px: float, py: float) -> bool:
    """Is window point (px, py) on the Stop button (with a little slack)?"""
    cx = _CW / 2 + look.pill_w / 2 - 9 - _STOP_R
    cy = _PILL_TOP + look.pill_h / 2
    return look.stop > 0.5 and math.hypot(px - cx, py - cy) <= _STOP_R + 4


def _speech_progress() -> float | None:
    """How far through the clip being spoken Jarvis is (0..1), or None if not speaking."""
    snap = _speech
    if snap is None:
        return None
    start, env, step = snap
    return min(max((time.monotonic() - start) / (len(env) * step), 0.0), 1.0)


def settled_look(hud_state: str, lines: list[list[Span]], hover_stop: bool = False,
                 level: float = 0.0, renderer: "_Renderer | None" = None) -> Look:
    """What the HUD looks like once every spring has come to rest."""
    renderer = renderer or _Renderer()
    busy = hud_state in _BUSY
    return Look(appear=1.0, pill_w=renderer.pill_width(lines, busy), pill_h=_H2 if len(lines) > 1 else _H1,
                lines=lines, old_lines=[], fade=1.0, stop=1.0 if busy else 0.0, hover_stop=hover_stop,
                glow=level)


def render_preview_image(
    hud_state: str = "listening",
    status: str | None = None,
    caption: str = "Jarvis, check Bengaluru weather and Nifty",
    level: float = 0.65,
    hover_stop: bool = False,
) -> Image.Image:
    """
    Pure, headless renderer for tests and screenshots: the HUD at rest, as an
    RGBA image of the whole window (see-through outside the orb and pill).
    """
    reactor = Reactor()
    for _ in range(18):
        reactor.advance(0.03, level, hud_state)
    rings, hot = _PALETTE.get(hud_state, _PALETTE["listening"])
    field = paint_reactor(reactor, rings, hot, pulse=(hud_state == "thinking"))
    timer = "1.4s" if hud_state == "thinking" else ""
    lines = layout_text(hud_state, status or "", caption, timer)
    renderer = _Renderer()
    return _straight_rgba(renderer.frame(field, settled_look(hud_state, lines, hover_stop, level, renderer)))


# --- Win32 monitor & window helpers ------------------------------------------
class _RECT(ctypes.Structure):
    _fields_ = [("left", ctypes.c_long), ("top", ctypes.c_long), ("right", ctypes.c_long), ("bottom", ctypes.c_long)]


class _MONITORINFO(ctypes.Structure):
    _fields_ = [("cbSize", ctypes.c_uint32), ("rcMonitor", _RECT), ("rcWork", _RECT), ("dwFlags", ctypes.c_uint32)]


def _active_work_area(user32) -> tuple[int, int, int, int]:
    """Return (left, top, right, bottom) of the work area on the active monitor."""
    fg = user32.GetForegroundWindow()
    mon = user32.MonitorFromWindow(fg, 2)
    info = _MONITORINFO(cbSize=ctypes.sizeof(_MONITORINFO))
    if user32.GetMonitorInfoW(mon, ctypes.byref(info)):
        r = info.rcWork
        return r.left, r.top, r.right, r.bottom
    return 0, 0, user32.GetSystemMetrics(0), user32.GetSystemMetrics(1)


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
_g32.CreateCompatibleDC.argtypes = [wintypes.HDC]
_g32.CreateCompatibleDC.restype = wintypes.HDC
_g32.CreateDIBSection.argtypes = [wintypes.HDC, ctypes.c_void_p, wintypes.UINT, ctypes.POINTER(ctypes.c_void_p),
                                  wintypes.HANDLE, wintypes.DWORD]
_g32.CreateDIBSection.restype = wintypes.HBITMAP
_g32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
_g32.SelectObject.restype = wintypes.HGDIOBJ


class _LayeredSurface:
    """
    Draws whole frames, with per-pixel transparency, onto a window
    (UpdateLayeredWindow). Windows blends each pixel with what is behind it,
    and a click on a fully see-through pixel goes to the window underneath.
    Measured 2026-12-16: one update takes about 0.25 ms.
    """

    def __init__(self, hwnd: int) -> None:
        self.hwnd = hwnd
        self._screen_dc = _u32.GetDC(None)
        self._dc = _g32.CreateCompatibleDC(self._screen_dc)
        header = _BITMAPINFOHEADER(biSize=ctypes.sizeof(_BITMAPINFOHEADER), biWidth=_CW,
                                   biHeight=-_CH, biPlanes=1, biBitCount=32)  # negative height: rows top-down
        self._bits = ctypes.c_void_p()
        bitmap = _g32.CreateDIBSection(self._screen_dc, ctypes.byref(header), 0, ctypes.byref(self._bits), None, 0)
        if not bitmap:
            raise ctypes.WinError(ctypes.get_last_error())
        _g32.SelectObject(self._dc, bitmap)  # kept for the HUD's whole life

    def show(self, frame: np.ndarray, x: int, y: int) -> None:
        """Put `frame` (H x W x 4 premultiplied BGRA, uint8) on screen with its top-left at (x, y)."""
        data = frame.tobytes()
        ctypes.memmove(self._bits, data, len(data))
        blend = _BLENDFUNCTION(0, 0, 255, 1)  # AC_SRC_OVER, use the pixels' own alpha
        if not _u32.UpdateLayeredWindow(self.hwnd, self._screen_dc, ctypes.byref(wintypes.POINT(x, y)),
                                        ctypes.byref(wintypes.SIZE(_CW, _CH)), self._dc,
                                        ctypes.byref(wintypes.POINT(0, 0)), 0, ctypes.byref(blend), 2):  # ULW_ALPHA
            raise ctypes.WinError(ctypes.get_last_error())


# --- the pill -------------------------------------------------------------
# Amber hand design (2026-12-10), Reactor plate since 2026-12-16: a grip you can see is a grip, then the
# buttons in rising order of use: settings, keyboard, and the mic as the main
# control (the only one on a raised disc). The gear was briefly a right-click
# menu; a visible button is easier to find and doesn't pop a plain Windows menu.
_PW, _PH = 130, 34         # pill size in pixels
_GRIP_X = 13               # centre of the 2x3 grip dots (the drag area)
_MIC_X = _PW - 20          # centre of the mic button
_KEYS_X = _PW - 51         # centre of the keyboard (type) button
_GEAR_X = _PW - 82         # centre of the settings (gear) button
_BUTTONS = (("mic", _MIC_X, 15), ("keys", _KEYS_X, 14), ("gear", _GEAR_X, 14))  # (name, centre x, hit radius)
_BOX_W, _BOX_H = 440, 50   # the text box opened by the keyboard button
_PILL_POS = Path(__file__).resolve().parents[2] / "data" / "pill.json"


def pill_button_at(px: float, py: float) -> str | None:
    """Which pill button is at pill point (px, py): "mic", "keys", "gear", or None (the drag area)."""
    for name, cx, radius in _BUTTONS:
        if math.hypot(px - cx, py - _PH / 2) <= radius:
            return name
    return None


def _draw_gear(d: ImageDraw.ImageDraw, cx: float, cy: float, k: int, ink: tuple[int, int, int],
               hole: tuple[int, int, int]) -> None:
    """
    A settings cog at (cx, cy), drawn at scale k: eight square teeth around a
    ring, with a hole in the middle (painted `hole`, the colour behind it).
    Each tooth is a small square turned to face outwards (rotated with
    cos/sin), so the outline stays even.
    """
    teeth, r_out, r_in, half_w = 8, 7.6 * k, 5.2 * k, 1.5 * k
    for i in range(teeth):
        a = TAU * i / teeth
        ca, sa = math.cos(a), math.sin(a)
        # The tooth's four corners: from the ring (r_in) out to r_out, half_w either side.
        corners = [(cx + ca * r - sa * s, cy + sa * r + ca * s) for r, s in
                   ((r_in, -half_w), (r_out, -half_w), (r_out, half_w), (r_in, half_w))]
        d.polygon(corners, fill=ink)
    d.ellipse((cx - 5.6 * k, cy - 5.6 * k, cx + 5.6 * k, cy + 5.6 * k), fill=ink)       # the ring's body
    d.ellipse((cx - 2.4 * k, cy - 2.4 * k, cx + 2.4 * k, cy + 2.4 * k), fill=hole)  # the hole


def _render_pill(hover: str | None) -> Image.Image:
    """
    Draw the pill at 3x size and shrink it, for smooth (anti-aliased) edges.
    hover: "mic", "keys", "gear" or None, for which button lights up under the mouse.
    """
    k = 3
    w, h = _PW * k, _PH * k
    cy = h // 2
    img = Image.new("RGB", (w, h), _KEY)
    d = ImageDraw.Draw(img)
    # Ink plate with cut corners and a 1 px rim, the same as every other Jarvis surface (style.py).
    style.plate(d, (0, 0, w - 1, h - 1), 8 * k, fill=style.INK, outline=style.RIM, width=k)
    # Left: six grip dots (two columns of three), the universal "drag me" sign.
    for col in (-1, 1):
        for row in (-1, 0, 1):
            x, y = _GRIP_X * k + col * 2.5 * k, cy + row * 5 * k
            d.ellipse((x - 1.3 * k, y - 1.3 * k, x + 1.3 * k, y + 1.3 * k), fill=style.RIM)
    # The gear: like the keyboard, no background until hovered.
    gx = _GEAR_X * k
    if hover == "gear":
        d.ellipse((gx - 13 * k, cy - 13 * k, gx + 13 * k, cy + 13 * k), fill=style.INK_2)
    on = hover == "gear"
    _draw_gear(d, gx, cy, k, style.TEXT if on else style.MUTED, style.INK_2 if on else style.INK)
    # Middle: the keyboard button. No background until hovered: it is the secondary action.
    kx = _KEYS_X * k
    if hover == "keys":
        d.ellipse((kx - 13 * k, cy - 13 * k, kx + 13 * k, cy + 13 * k), fill=style.INK_2)
    keys_ink = style.TEXT if hover == "keys" else style.MUTED
    d.rounded_rectangle((kx - 8.5 * k, cy - 5.5 * k, kx + 8.5 * k, cy + 5.5 * k), radius=2 * k,
                        outline=keys_ink, width=int(1.5 * k))
    for row, y in enumerate((cy - 2.5 * k, cy + 0.2 * k)):
        for i in range(4):
            x = kx - 5.4 * k + i * 3.6 * k + (0.9 * k if row else 0)
            d.rectangle((x - 0.8 * k, y - 0.7 * k, x + 0.8 * k, y + 0.7 * k), fill=keys_ink)
    d.line((kx - 3.5 * k, cy + 3 * k, kx + 3.5 * k, cy + 3 * k), fill=keys_ink, width=int(1.4 * k))  # space bar
    # Right: the mic, the main control, so it always sits on a raised disc.
    mx, br = _MIC_X * k, 13 * k
    d.ellipse((mx - br, cy - br, mx + br, cy + br), fill=style.INK_HOVER if hover == "mic" else style.INK_2,
              outline=style.ACCENT_DIM, width=k)
    ink = style.TEXT
    d.rounded_rectangle((mx - 3 * k, cy - 8 * k, mx + 3 * k, cy + 2 * k), radius=3 * k, fill=ink)  # mic head
    d.arc((mx - 6 * k, cy - 6 * k, mx + 6 * k, cy + 5 * k), start=10, end=170, fill=ink, width=int(1.5 * k))
    d.line((mx, cy + 5 * k, mx, cy + 8 * k), fill=ink, width=int(1.5 * k))  # stand
    d.line((mx - 3 * k, cy + 8 * k, mx + 3 * k, cy + 8 * k), fill=ink, width=int(1.5 * k))
    return img.resize((_PW, _PH), Image.Resampling.LANCZOS)


# The typed box (Amber hand 2026-12-10, Reactor plate 2026-12-16): the same
# ink plate as the HUD and pill, so it reads as part of Jarvis rather than a
# stray Windows field. Left, the Jarvis mark says who you are talking to;
# right, a send button that turns cyan once there is something to send.
_BOX_MARK = 22                       # the mark's size (px)
_BOX_TEXT_X = 14 + _BOX_MARK + 12    # where typing starts
_SEND_R = 15                         # the send button's radius
_SEND_CX = _BOX_W - 9 - _SEND_R      # its centre


def render_box(ready: bool) -> Image.Image:
    """
    The typed box's background (the text field sits on top of it), drawn 3x
    and shrunk for smooth edges, on the colour-key colour so its corners are
    see-through. ready: is there text to send (the send button lights up)?
    """
    k = 3
    w, h = _BOX_W * k, _BOX_H * k
    cy = h // 2
    img = Image.new("RGB", (w, h), _KEY)
    d = ImageDraw.Draw(img)
    style.plate(d, (0, 0, w - 1, h - 1), 10 * k, fill=style.INK, outline=style.RIM, width=k)
    # Send: an up arrow on a disc. Grey and quiet when empty, cyan when ready.
    sx, r = _SEND_CX * k, _SEND_R * k
    d.ellipse((sx - r, cy - r, sx + r, cy + r), fill=style.ACCENT if ready else style.INK_2)
    ink = style.INK if ready else style.GREY
    lw = int(2 * k)
    d.line((sx, cy + 6 * k, sx, cy - 6 * k), fill=ink, width=lw)                             # shaft
    d.line((sx - 5 * k, cy - 1 * k, sx, cy - 6 * k, sx + 5 * k, cy - 1 * k), fill=ink, width=lw,
           joint="curve")                                                                   # head
    img = img.resize((_BOX_W, _BOX_H), Image.Resampling.LANCZOS)
    m = style.mark(_BOX_MARK)
    img.paste(m, (14, (_BOX_H - _BOX_MARK) // 2), m)
    return img


def box_position(pill: tuple[int, int], work_area: tuple[int, int, int, int]) -> tuple[int, int]:
    """
    Top-left corner for the text box: centred on the pill, 8 px above it,
    or below it if there is no room above; always inside the work area
    (the screen minus the taskbar).
    """
    px, py = pill
    left, top, right, bottom = work_area
    x = px + _PW // 2 - _BOX_W // 2
    y = py - _BOX_H - 8
    if y < top:
        y = py + _PH + 8
    x = min(max(x, left), right - _BOX_W)
    y = min(max(y, top), bottom - _BOX_H)
    return x, y


def _load_pill_pos() -> tuple[int, int] | None:
    try:
        data = json.loads(_PILL_POS.read_text(encoding="utf-8"))
        return int(data["x"]), int(data["y"])
    except FileNotFoundError:
        return None  # never dragged: use the default spot above the taskbar
    except (ValueError, KeyError, TypeError) as e:
        # A damaged file (half-written, edited by hand) used to kill the whole
        # HUD thread at startup: no HUD, no pill. A saved position is only a
        # convenience, so say so in the log and use the default spot; the
        # next drag writes a good file over it.
        print(f"[hud] ignoring damaged {_PILL_POS.name} ({e}); using the default pill position")
        return None


def _save_pill_pos(x: int, y: int) -> None:
    _PILL_POS.write_text(json.dumps({"x": x, "y": y}), encoding="utf-8")


def _run(show_hud: bool, show_pill: bool) -> None:
    import tkinter as tk
    from PIL import ImageTk

    user32 = ctypes.windll.user32
    user32.GetAncestor.argtypes = [ctypes.c_void_p, ctypes.c_uint]
    user32.GetAncestor.restype = ctypes.c_void_p
    user32.GetWindowLongPtrW.argtypes = [ctypes.c_void_p, ctypes.c_int]
    user32.GetWindowLongPtrW.restype = ctypes.c_ssize_t
    user32.SetWindowLongPtrW.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_ssize_t]
    user32.SetWindowLongPtrW.restype = ctypes.c_ssize_t
    user32.SetWindowDisplayAffinity.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    user32.SetWindowDisplayAffinity.restype = ctypes.c_bool
    user32.GetForegroundWindow.restype = ctypes.c_void_p
    user32.MonitorFromWindow.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    user32.MonitorFromWindow.restype = ctypes.c_void_p
    user32.GetMonitorInfoW.argtypes = [ctypes.c_void_p, ctypes.c_void_p]

    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except (AttributeError, OSError):
        pass

    root = tk.Tk()
    root.overrideredirect(True)
    root.attributes("-topmost", True)
    key = "#%02x%02x%02x" % _KEY  # the idle pill and text box still use colour-key transparency
    root.configure(bg=key)
    root.attributes("-alpha", 0.0)  # invisible until the first frame is drawn

    def _default_pos() -> tuple[int, int]:
        # Top centre of the screen you're working on, like Skydive: out of the
        # way of the taskbar and of most content, and where the eye goes for status.
        wl, wt, wr, wb = _active_work_area(user32)
        return wl + ((wr - wl) - _CW) // 2, wt + 2

    anchor_x, anchor_y = _default_pos()
    root.geometry(f"{_CW}x{_CH}+{anchor_x}+{anchor_y}")
    root.update_idletasks()

    # Make the HUD non-activating (never steals focus) and hidden from screenshots.
    hwnd = user32.GetAncestor(ctypes.c_void_p(root.winfo_id()), 2) or ctypes.c_void_p(root.winfo_id())
    GWL_EXSTYLE = -20
    WS_EX_TOOLWINDOW = 0x00000080
    WS_EX_NOACTIVATE = 0x08000000
    WS_EX_LAYERED = 0x00080000
    exstyle = user32.GetWindowLongPtrW(hwnd, GWL_EXSTYLE) | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE
    # Per-pixel transparency (UpdateLayeredWindow) refuses a window whose
    # transparency was set the simple way ("-alpha" above, used only to keep
    # it invisible while starting). Switching the layered style off and on
    # again resets that, so _LayeredSurface can draw it.
    user32.SetWindowLongPtrW(hwnd, GWL_EXSTYLE, exstyle & ~WS_EX_LAYERED)
    user32.SetWindowLongPtrW(hwnd, GWL_EXSTYLE, exstyle | WS_EX_LAYERED)
    user32.SetWindowDisplayAffinity(hwnd, 0x00000011)
    surface = _LayeredSurface(hwnd)
    _blank = np.zeros((_CH, _CW, 4), np.uint8)
    surface.show(_blank, anchor_x, anchor_y)

    renderer = _Renderer()
    reactor, auto = Reactor(), _AutoLevel()
    rings, hot = _PALETTE["listening"]  # the reactor's colours, eased toward the state's colours
    # The motion. Responses follow Apple's defaults (WWDC 2018): about a third
    # of a second, critically damped (no bounce), because these changes are
    # caused by Jarvis, not flung by your hand. With Windows' animation effects
    # off, sizes change at once and only the fades remain.
    moving = _animations_on()
    appear = Spring(0.0, 0.30)
    pill_w = Spring(_PILL_MIN, 0.34 if moving else 0)
    pill_h = Spring(_H1, 0.28 if moving else 0)
    stop_shown = Spring(0.0, 0.20)
    lines_now: list = []    # the text on the pill
    lines_old: list = []    # the text it is cross-fading away from
    fade = 1.0              # 0..1 through that cross-fade (0.14 s)
    last = time.monotonic()
    was_active = False
    hidden = True  # parked: fully see-through and ticking slowly while Jarvis is idle
    custom_pos: tuple[int, int] | None = None
    hover_stop = False
    drag_state: dict = {"active": False, "dx": 0, "dy": 0}
    # What the last frame showed, so a click is tested against what you saw.
    shown: dict = {"look": None}
    # Windows' timer normally ticks every 15.6 ms, so tkinter's after(14)
    # really waits 31 ms: the HUD ran at 32 fps (measured 2026-12-16). Asking
    # for 1 ms ticks gives 62 fps. Only while the HUD is on screen: finer
    # ticks cost a little battery, and an idle Jarvis needs none.
    winmm = ctypes.windll.winmm

    def _in_stop_target(px: int, py: int) -> bool:
        return shown["look"] is not None and stop_hit(shown["look"], px, py)

    def _on_motion(event) -> None:
        nonlocal hover_stop
        hover_stop = _in_stop_target(event.x, event.y)

    def _on_leave(_event) -> None:
        nonlocal hover_stop
        hover_stop = False

    def _on_press(event) -> None:
        if _in_stop_target(event.x, event.y):
            drag_state["active"] = False
            threading.Thread(target=stop.stop_everything, daemon=True).start()
            return
        drag_state["active"] = True
        drag_state["dx"] = event.x_root - anchor_x
        drag_state["dy"] = event.y_root - anchor_y

    def _on_drag(event) -> None:
        nonlocal anchor_x, anchor_y, custom_pos
        if not drag_state["active"]:
            return
        anchor_x = event.x_root - drag_state["dx"]
        anchor_y = event.y_root - drag_state["dy"]
        custom_pos = (anchor_x, anchor_y)
        root.geometry(f"{_CW}x{_CH}+{anchor_x}+{anchor_y}")

    def _on_release(_event) -> None:
        drag_state["active"] = False

    def _on_double_click(event) -> None:
        nonlocal custom_pos, anchor_x, anchor_y
        if not _in_stop_target(event.x, event.y):
            custom_pos = None
            anchor_x, anchor_y = _default_pos()
            root.geometry(f"{_CW}x{_CH}+{anchor_x}+{anchor_y}")

    # --- the pill window ---------------------------------------------------
    pill = None
    if show_pill:
        pill = tk.Toplevel(root)
        pill.overrideredirect(True)
        pill.configure(bg=key)
        pill.attributes("-transparentcolor", key)
        pill.attributes("-topmost", True)
        saved = _load_pill_pos()
        if saved is None:  # first run: centred just above the taskbar
            wl, wt, wr, wb = _active_work_area(user32)
            saved = (wl + ((wr - wl) - _PW) // 2, wb - _PH - 14)
        pill_x, pill_y = saved
        pill.geometry(f"{_PW}x{_PH}+{pill_x}+{pill_y}")
        pill.update_idletasks()
        pill_hwnd = user32.GetAncestor(ctypes.c_void_p(pill.winfo_id()), 2) or ctypes.c_void_p(pill.winfo_id())
        pill_ex = user32.GetWindowLongPtrW(pill_hwnd, GWL_EXSTYLE)
        user32.SetWindowLongPtrW(pill_hwnd, GWL_EXSTYLE, pill_ex | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE)
        user32.SetWindowDisplayAffinity(pill_hwnd, 0x00000011)  # hidden from screenshots
        pill_images = {hover: ImageTk.PhotoImage(_render_pill(hover)) for hover in (None, "mic", "keys", "gear")}
        pill_label = tk.Label(pill, image=pill_images[None], bd=0, bg=key)
        pill_label.pack()
        pill_drag: dict = {"active": False, "dx": 0, "dy": 0, "moved": False}

        # --- the text box (keyboard button) ---------------------------------
        # A normal window (it must take keyboard focus), borderless, on top,
        # hidden from screenshots. Made once, then shown and hidden.
        # Built in layers: a picture of the plate (render_box) fills the
        # window, the text field sits on top of its middle, and a grey
        # "Ask Jarvis anything" label sits on the field while it is empty
        # (tkinter's Entry has no placeholder text of its own).
        box = tk.Toplevel(root)
        box.withdraw()
        box.overrideredirect(True)
        box.attributes("-topmost", True)
        box.configure(bg=key)
        box.attributes("-transparentcolor", key)  # the plate's cut corners are see-through
        box.geometry(f"{_BOX_W}x{_BOX_H}")
        box_images = {ready: ImageTk.PhotoImage(render_box(ready)) for ready in (False, True)}
        box_back = tk.Label(box, image=box_images[False], bd=0, bg=key)
        box_back.place(x=0, y=0, width=_BOX_W, height=_BOX_H)
        # Colours from style.py, written as "#rrggbb" because tkinter wants text.
        ink, field_font = style.to_hex(style.INK), ("Segoe UI", 12)
        box_entry = tk.Entry(
            box, font=field_font, bd=0, relief="flat", bg=ink, fg=style.to_hex(style.TEXT),
            insertbackground=style.to_hex(style.ACCENT), insertwidth=2,  # a cyan caret: Jarvis is listening to your keys
            selectbackground=style.to_hex(style.ACCENT_DIM), selectforeground=style.to_hex(style.TEXT),
            highlightthickness=0,
        )
        field_w = _SEND_CX - _SEND_R - 10 - _BOX_TEXT_X
        box_entry.place(x=_BOX_TEXT_X, rely=0.5, anchor="w", width=field_w)
        box_hint = tk.Label(box, text="Ask Jarvis anything", font=field_font, bd=0, padx=0,
                            bg=ink, fg=style.to_hex(style.MUTED), cursor="xterm")
        box_hint.place(x=_BOX_TEXT_X, rely=0.5, anchor="w")

        def _box_changed(_event=None) -> None:
            """Show the placeholder only when empty; light the send button only when not."""
            has_text = bool(box_entry.get().strip())
            if box_entry.get():
                box_hint.place_forget()
            else:
                box_hint.place(x=_BOX_TEXT_X, rely=0.5, anchor="w")
            box_back.configure(image=box_images[has_text])

        def _box_click(event) -> None:
            """A click on the plate: the send button sends, anywhere else puts the caret in the field."""
            if math.hypot(event.x - _SEND_CX, event.y - _BOX_H / 2) <= _SEND_R + 2:
                _send_box()
            else:
                box_entry.focus_set()

        box_back.bind("<Button-1>", _box_click)
        box_hint.bind("<Button-1>", lambda _e: box_entry.focus_set())
        box_entry.bind("<KeyRelease>", _box_changed)
        box.update_idletasks()
        box_hwnd = user32.GetAncestor(ctypes.c_void_p(box.winfo_id()), 2) or ctypes.c_void_p(box.winfo_id())
        user32.SetWindowDisplayAffinity(box_hwnd, 0x00000011)  # hidden from screenshots
        user32.SetForegroundWindow.argtypes = [ctypes.c_void_p]
        # "previous": the window you were in before the box took the keyboard.
        box_state: dict = {"open": False, "previous": None}

        def _close_box(_event=None, give_back: bool = True) -> None:
            """give_back=False when you closed it by clicking another window: that one keeps the keyboard."""
            if box_state["open"]:
                box_state["open"] = False
                box_entry.delete(0, "end")
                _box_changed()  # empty again: placeholder back, send button grey
                box.withdraw()
                # Hand the keyboard back to the window you were in, so a typed
                # "type my email here" acts on it, and your next keys land there
                # (without this, focus stayed on the hidden box). Allowed: our
                # process holds the foreground right now.
                if give_back and box_state["previous"]:
                    user32.SetForegroundWindow(box_state["previous"])

        def _open_box() -> None:
            # The pill never takes focus, so the window in front is still yours.
            box_state["previous"] = user32.GetForegroundWindow()
            x, y = box_position((pill_x, pill_y), _active_work_area(user32))
            box.geometry(f"{_BOX_W}x{_BOX_H}+{x}+{y}")
            box.deiconify()
            box.lift()
            # Windows lets a program take the keyboard only if it got the last
            # input; it did (your click on the pill), so this focus succeeds.
            box.focus_force()
            box_entry.focus_set()
            box_state["open"] = True

        def _send_box(_event=None) -> None:
            text = box_entry.get().strip()
            _close_box()
            if text and _type_handler is not None:
                # Off the window thread: the handler hands the text to the listener.
                threading.Thread(target=_type_handler, args=(text,), daemon=True, name="pill-type").start()

        def _box_focus_out(_event) -> None:
            # Clicking anywhere else closes the box. Checked a moment later,
            # because focus briefly moves between the box and its entry.
            box.after(150, lambda: box_state["open"] and box.focus_get() is None and _close_box(give_back=False))

        box_entry.bind("<Return>", _send_box)
        box_entry.bind("<Escape>", _close_box)
        box_entry.bind("<FocusOut>", _box_focus_out)

        def _open_settings() -> None:
            from jarvis.settings.launch import open_settings  # here, so the HUD loads without it

            threading.Thread(target=open_settings, daemon=True, name="pill-settings").start()

        def _pill_motion(event) -> None:
            pill_label.configure(image=pill_images[pill_button_at(event.x, event.y)])

        def _pill_leave(_event) -> None:
            pill_label.configure(image=pill_images[None])

        def _pill_press(event) -> None:
            button = pill_button_at(event.x, event.y)
            if button == "gear":
                pill_drag["active"] = False
                _open_settings()
                return
            if button == "mic":
                pill_drag["active"] = False
                if _talk_handler is not None:
                    threading.Thread(target=_talk_handler, daemon=True, name="pill-talk").start()
                return
            if button == "keys":
                pill_drag["active"] = False
                if box_state["open"]:  # the button toggles the box
                    _close_box()
                else:
                    _open_box()
                return
            pill_drag.update(active=True, moved=False, dx=event.x_root - pill_x, dy=event.y_root - pill_y)

        def _pill_drag(event) -> None:
            nonlocal pill_x, pill_y
            if pill_drag["active"]:
                pill_x, pill_y = event.x_root - pill_drag["dx"], event.y_root - pill_drag["dy"]
                pill_drag["moved"] = True
                pill.geometry(f"{_PW}x{_PH}+{pill_x}+{pill_y}")

        def _pill_release(_event) -> None:
            if pill_drag["active"] and pill_drag["moved"]:
                _save_pill_pos(pill_x, pill_y)
            pill_drag["active"] = False

        pill_label.bind("<Motion>", _pill_motion)
        pill_label.bind("<Leave>", _pill_leave)
        pill_label.bind("<ButtonPress-1>", _pill_press)
        pill_label.bind("<B1-Motion>", _pill_drag)
        pill_label.bind("<ButtonRelease-1>", _pill_release)

    user32.SetWindowPos.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                                    ctypes.c_int, ctypes.c_int, ctypes.c_uint]
    pill_shown = True
    last_raise = 0.0

    def _update_pill(active: bool, now: float) -> None:
        """Show the pill only while Jarvis is idle; keep it above the taskbar."""
        nonlocal pill_shown, last_raise
        if pill is None:
            return
        want = not active
        if active:
            _close_box()  # a voice request (the hotkey) started: the box goes with the pill
        if want != pill_shown:
            pill.attributes("-alpha", 1.0 if want else 0.0)
            pill_shown = want
        if want and now - last_raise > 2.0:
            # Clicking the taskbar can cover it; push it back on top without
            # taking focus (HWND_TOPMOST=-1, flags NOMOVE|NOSIZE|NOACTIVATE).
            user32.SetWindowPos(pill_hwnd, ctypes.c_void_p(-1), 0, 0, 0, 0, 0x0002 | 0x0001 | 0x0010)
            last_raise = now

    root.bind("<Motion>", _on_motion)
    root.bind("<Leave>", _on_leave)
    root.bind("<ButtonPress-1>", _on_press)
    root.bind("<B1-Motion>", _on_drag)
    root.bind("<ButtonRelease-1>", _on_release)
    root.bind("<Double-Button-1>", _on_double_click)

    def tick() -> None:
        nonlocal rings, hot, last, was_active, anchor_x, anchor_y, reactor, hidden, lines_now, lines_old, fade
        now = time.monotonic()
        dt, last = min(now - last, 0.1), now
        cur_state, status_txt, caption_txt, think_t0 = _snapshot_hud()
        active = cur_state != "idle"
        _update_pill(active, now)
        if not show_hud:
            active = False  # JARVIS_INDICATOR=false: the pill only, no HUD

        if active and not was_active:
            if hidden:  # coming back from parked: grow out of the orb again
                winmm.timeBeginPeriod(1)
                reactor = Reactor()
                pill_w.value, pill_w.velocity, appear.velocity = _PILL_MIN, 0.0, 0.0
                anchor_x, anchor_y = custom_pos if custom_pos is not None else _default_pos()
                root.geometry(f"{_CW}x{_CH}+{anchor_x}+{anchor_y}")
            root.attributes("-topmost", True)
        was_active = active

        if not active and hidden:
            # Parked. This branch runs 10 times a second all day, so it does
            # nothing else: no drawing, no Windows calls.
            root.after(100, tick)
            return

        if active:
            timer = f"{now - think_t0:.1f}s" if (cur_state == "thinking" and think_t0 is not None) else ""
            new_lines = layout_text(cur_state, status_txt, caption_txt, timer, _speech_progress())
            if content_key(new_lines) != content_key(lines_now):
                # New words: fade from what's showing (unless it is barely shown yet).
                lines_old = lines_now if fade > 0.5 else lines_old
                fade = 0.0 if lines_now else 1.0
            lines_now = new_lines
            busy = cur_state in _BUSY
            appear.target = 1.0
            pill_w.target = renderer.pill_width(lines_now, busy)
            pill_h.target = _H2 if len(lines_now) > 1 else _H1
            stop_shown.target = 1.0 if busy else 0.0
        else:
            # Going: the pill shrinks back into the orb along the path it came out on.
            appear.target, pill_w.target, stop_shown.target = 0.0, _PILL_MIN, 0.0
        fade = min(1.0, fade + dt / 0.14)
        for spring in (appear, pill_w, pill_h, stop_shown):
            spring.step(dt)

        if not active and appear.value < 0.01:
            surface.show(_blank, anchor_x, anchor_y)  # park: fully see-through, clicks pass through
            winmm.timeEndPeriod(1)
            hidden, lines_now, lines_old = True, [], []
            root.after(100, tick)
            return
        hidden = False

        # Ease the reactor's colours toward the state's colours over about 0.2 s,
        # so white (you) melts into cyan (Jarvis) instead of snapping.
        target_rings, target_hot = _PALETTE.get(cur_state, _PALETTE["listening"])
        k = min(1.0, dt / 0.20)
        rings = rings + (target_rings - rings) * k
        hot = hot + (target_hot - hot) * k

        if cur_state == "listening":
            level = auto.step(20 * math.log10(max(mic_rms, 1e-6)), dt)
        elif cur_state == "speaking":
            level = _speech_level()
        else:
            level = 0.0
        reactor.advance(dt, level, cur_state)
        field = paint_reactor(reactor, rings, hot, pulse=(cur_state == "thinking"))

        look = Look(appear=max(0.0, min(1.0, appear.value)), pill_w=pill_w.value, pill_h=pill_h.value,
                    lines=lines_now, old_lines=lines_old if fade < 1.0 else [], fade=fade,
                    stop=max(0.0, min(1.0, stop_shown.value)), hover_stop=hover_stop, glow=reactor.level,
                    slide=12.0 if moving else 0.0)
        shown["look"] = look
        surface.show(renderer.frame(field, look), anchor_x, anchor_y)
        root.after(max(1, int(1000 / _FPS - (time.monotonic() - now) * 1000)), tick)

    tick()
    root.mainloop()


def start(show_hud: bool = True, show_pill: bool = True) -> None:
    """Open the HUD window (and the pill) in their own background thread."""
    threading.Thread(target=_run, args=(show_hud, show_pill), daemon=True, name="indicator").start()
