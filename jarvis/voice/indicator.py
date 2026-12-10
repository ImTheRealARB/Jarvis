"""
indicator.py: Jarvis's on-screen HUD capsule, the idle pill and the typed-input box.

The HUD (Amber hand design, 2026-12-10; colours in style.py):
- A 536 px ink capsule above the taskbar while Jarvis is busy: Hex's braided
  dot-scope waveform (white = your voice, amber = Jarvis) and at most two
  lines of text that say the one thing that matters in that state (see layout_text).
- Drawn with Pillow and numpy: the capsule, Stop button and text are drawn
  once and cached; each frame paints only the dot field, then shows it via
  ImageTk.PhotoImage on a borderless tkinter window with colour-key
  transparency (#010203).
- Hidden from screenshots (WDA_EXCLUDEFROMCAPTURE) and non-activating
  (WS_EX_NOACTIVATE), so it never steals focus or photobombs look_at_screen.
- Interactive: click the round Stop button to halt Jarvis, drag anywhere else
  to reposition, double-click to re-center above the active monitor's taskbar.

The pill: while Jarvis is idle (and the HUD is hidden) a small capsule sits
near the taskbar. Click its mic to talk (or to stop Jarvis if it is busy),
its keyboard to type a request, its gear for Settings; drag its grip
(or anywhere that is not a button) to move it. Its position is saved in data/pill.json.
It lives in this same window thread as a second (Toplevel) window.
JARVIS_PILL=false turns it off (the hotkey, wake word and tray still work).

The text box (phase 7): the keyboard button opens a one-line ink capsule
just above the pill (render_box). Unlike the pill and the HUD it must take
keyboard focus (you type into it), so it is a normal activating window; it
is still hidden from screenshots. Enter or the send button sends, Esc or
clicking elsewhere closes it. The talk hotkey keeps meaning voice: if a
voice request starts, the box closes.
"""

import ctypes
import functools
import json
import math
import threading
import time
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
    """Set the single-line live caption shown at the bottom of the capsule."""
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


# --- the waveform: Hex's "dot scope" -----------------------------------------
# Everything from here to _AutoLevel is a port of Hex's dot scope
# (github.com/anomalyco/hex, src/rune_hud/dot_scope/scope.rs, MIT licence,
# Copyright (c) 2026 Christopher Langton; the licence allows copying with this
# notice). It was swapped for a single line on 2026-12-10 and brought back the
# same day at the owner's request: only the grid size changed (32x9 dots
# instead of 55x11, so it fits the Amber hand capsule).
#
# How it works, in plain words: two "traces" (lines) braid around each other
# like a helix. Each frame, every dot in a small grid lights up by how close
# a trace passes to it, and stays lit for a moment afterwards like the
# phosphor on an old oscilloscope screen. Loudness makes the traces swing
# wider; the middle of the grid reacts first and the ends a moment later.
STEP = 1 / 240          # the simulation moves in steps of 1/240 s, whatever the frame rate
HISTORY = 512           # how many past steps of loudness each trace remembers
SUB = 3                 # samples per column along each trace (smoother curves)
SPEEDS = np.array([0.8, 1.25, 1.85, 2.6])    # four ripples per trace, each at its own speed...
BASE = np.array([0.55, 0.42, 0.3, 0.2])      # ...and strength...
SPATIAL = np.array([1.4, 2.4, 3.8, 5.6])     # ...and length across the grid
COLUMNS, ROWS = 32, 9   # the dot grid
SPACING = 2.6           # distance between columns in simulation units
HELIX_CYCLES = 1.6      # how many twists of the helix fit across the grid
RESPONSE, RELEASE = 6.5, 0.15  # how springy the swing is; how fast it settles
HISTORY_SPEED = 150.0   # how fast loudness travels from the middle to the ends
PHOSPHOR_HEAD, PHOSPHOR_TAIL = 0.15, 0.6  # seconds a lit dot takes to fade (fast and slow part)
ENTER = 0.40            # seconds the grid takes to unfold from the middle when the HUD opens


def _smoothstep(a, b, x):
    """0 below a, 1 above b, an S-shaped ramp in between."""
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


class _Voice:
    """Smooths raw loudness; 'energy' builds up while you keep talking."""

    def __init__(self):
        self.level = self.reservoir = self.energy = 0.0

    def step(self, raw: float, h: float) -> None:
        tau = 0.035 if raw > self.level else 0.095  # rise fast, fall slower
        self.level += (raw - self.level) * (1 - math.exp(-h / tau))
        self.reservoir += (1.75 * self.level**2 - self.reservoir / 1.8) * h
        self.energy = 1 - math.exp(-self.reservoir * 1.45)


class _Trace:
    """One of the two braided traces, with a memory of past loudness."""

    def __init__(self, phases):
        self.envelope = self.amplitude = self.velocity = 0.0
        self.phases = np.array(phases, dtype=float)
        self.history = np.zeros((HISTORY, 5))  # a ring buffer: [amplitude, 4 ripple strengths]
        self.head = 0

    def tick(self, voice: _Voice, live: float, h: float) -> None:
        tau = 0.022 if voice.level > self.envelope else RELEASE
        self.envelope += (voice.level - self.envelope) * (1 - math.exp(-h / tau))
        # A damped spring pulls the amplitude toward the envelope: it overshoots
        # a little, which is what makes the motion feel alive rather than robotic.
        w, z = TAU * RESPONSE, 0.52
        self.velocity += (-w * w * (self.amplitude - self.envelope) - 2 * z * w * self.velocity) * h
        self.amplitude += self.velocity * h
        go = 0.6 + 1.1 * min(self.envelope * 1.6, 1.0)
        self.phases = (self.phases + h * TAU * SPEEDS * go) % TAU
        amp = max(self.amplitude, 0.0) * live
        emphasis = 0.35 + 0.65 * min(voice.level / (voice.level + 0.06), 2.0)
        self.history[self.head, 0] = amp
        self.history[self.head, 1:] = amp * BASE * emphasis
        self.head = (self.head + 1) % HISTORY

    def past(self, delays: np.ndarray) -> np.ndarray:
        """The remembered values `delays` seconds ago (blended between steps)."""
        d = np.minimum(delays / STEP, HISTORY - 2)
        i = np.floor(d).astype(int)
        k = (d - i)[:, None]
        a = (self.head - 1 - i) % HISTORY
        b = (a - 1) % HISTORY
        return self.history[a] * (1 - k) + self.history[b] * k


class Scope:
    """The whole simulation: feed it loudness with advance(), read the grid with dots()."""

    def __init__(self):
        self.voices = [_Voice(), _Voice()]
        self.traces = [_Trace([0.0, 1.3, 2.1, 4.0]), _Trace([3.1, 0.4, 5.0, 1.7])]
        self.carrier = self.time = 0.0
        self.live = 0.0       # 0 -> 1 over the first half second, so it fades in
        self.shown_for = 0.0
        samples = (COLUMNS - 1) * SUB + 1
        self.x = (np.arange(samples) / SUB - (COLUMNS - 1) / 2) * SPACING
        self.width = (COLUMNS - 1) * SPACING + 6
        self.head = np.zeros((2, ROWS, COLUMNS))   # phosphor: fast-fading part
        self.tail = np.zeros((2, ROWS, COLUMNS))   # phosphor: slow-fading part
        # Precomputed once: for each column, which trace samples are near it.
        cols = np.arange(COLUMNS)
        offsets = np.arange(-3 * SUB, 3 * SUB + 1)
        self.window = np.clip(cols[:, None] * SUB + offsets[None, :], 0, samples - 1)
        self._dxs = cols[:, None] - self.window / SUB
        self._rows = np.arange(ROWS)[:, None, None]
        self._win_rows = self.window[None].repeat(ROWS, 0)

    def advance(self, dt: float, level: float) -> None:
        """Move the simulation forward dt seconds with loudness `level` (0..1)."""
        for _ in range(max(1, round(min(dt, 0.25) / STEP))):
            self.voices[0].step(level, STEP)
            self.voices[1].step(level * 0.85, STEP)
            self.live += (1 - self.live) * (1 - math.exp(-STEP / 0.55))
            for trace, voice in zip(self.traces, self.voices):
                trace.tick(voice, self.live, STEP)
            energy = max(v.energy for v in self.voices)
            self.carrier = (self.carrier + STEP * TAU * (0.14 + 0.22 * energy)) % TAU
            self.time += STEP
        self.shown_for += dt

    def dots(self, dt: float, pulse: bool) -> tuple[np.ndarray, np.ndarray]:
        """
        (power, fresh), each ROWS x COLUMNS in 0..1: how lit each dot is, and
        how much of that light is new this frame (new light is drawn hotter).
        pulse=True (thinking) sends waves out from the middle with no voice.
        """
        x, hw = self.x, self.width / 2
        mid = (ROWS - 1) / 2
        half = mid - 0.55
        xn = (x + hw) / self.width
        ends = np.minimum(_smoothstep(-hw + 3, -hw + 17, x), _smoothstep(-hw + 3, -hw + 17, -x))
        reach = 1 - 0.8 * _smoothstep(14, hw, np.abs(x))
        unfold = _smoothstep(0, 1, self.shown_for / ENTER)
        open_mask = (np.abs(x) <= hw * unfold + 1e-6).astype(float)
        breath = 0.5 + 0.5 * math.sin(self.time * TAU / 5.5)
        rest = (0.55 + 0.35 * breath) * (0.4 + 0.6 * self.live)

        work = np.zeros_like(x)
        if pulse:
            period, speed = 0.9, hw / 0.8
            age = self.time % period
            while age * speed < hw + 12:
                fade = 1 - 0.6 * _smoothstep(0.3 * hw, hw, age * speed)
                work += np.exp(-(((np.abs(x) - age * speed) / 6) ** 2)) * fade
                age += period
            work = np.minimum(work, 1.0)

        ys, bright = [], []
        for k, trace in enumerate(self.traces):
            sign = 1 if k == 0 else -1
            past = trace.past(np.abs(x) / HISTORY_SPEED)
            a = past[:, 0]
            spread = (past[:, 1:] * np.sin(TAU * SPATIAL[None, :] * xn[:, None] - trace.phases[None, :])).sum(1)
            swell = 1.3 + 1.6 * work if pulse else 0.0
            helix = (rest + swell + half * 0.8 * a * reach) * np.sin(TAU * HELIX_CYCLES * xn - self.carrier)
            y = half * np.tanh((helix + half * 0.9 * spread * reach) / half) * ends * open_mask
            b = (0.3 + 0.7 * np.minimum(a * 1.8, 1)) * (0.45 + 0.55 * ends) * open_mask
            if pulse:
                b = np.maximum(b, (0.45 + 0.6 * work) * open_mask)
            slope = np.gradient(mid - sign * y) * SUB
            b = b * (0.45 + 0.55 / np.sqrt(1 + 0.22 * slope * slope))  # steep parts dimmer, like a real beam
            ys.append(mid - sign * y)
            bright.append(b)

        head_keep = math.exp(-dt / PHOSPHOR_HEAD)
        tail_keep = math.exp(-dt / PHOSPHOR_TAIL)
        lit, now, total = [], 0.0, 0.0
        for k in range(2):
            sy = ys[k][self.window]
            d2 = self._dxs[None] ** 2 + (self._rows - sy[None]) ** 2  # squared distance dot -> trace
            nearest = d2.argmin(axis=2)
            best = np.take_along_axis(d2, nearest[..., None], 2)[..., 0]
            brightness = bright[k][np.take_along_axis(self._win_rows, nearest[..., None], 2)[..., 0]]
            on_beam = np.exp(-best / 0.25)
            instant = np.minimum(on_beam + 0.5 * np.exp(-np.sqrt(best) / 0.8), 1.2) * brightness
            core = on_beam * brightness
            self.head[k] = np.maximum(self.head[k] * head_keep, core)
            self.tail[k] = np.maximum(self.tail[k] * tail_keep, core)
            light = np.maximum(np.maximum(instant, self.head[k]), 0.55 * self.tail[k])
            lit.append(light)
            now = now + instant
            total = total + light
        power = 1 - (1 - np.minimum(lit[0], 1)) * (1 - np.minimum(lit[1], 1))
        return np.clip(power, 0, 1), np.minimum(now / np.maximum(total, 1e-4), 1)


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


# --- the HUD look (Amber hand design, 2026-12-10) ----------------------------
# One live element (Hex's dot scope, above) and at most two lines of text.
# The dots' colour and motion carry the state; the text carries the content:
#   listening  white dots driven by your mic        "Listening..."
#   thinking   amber pulses ripple out, no voice     "Searching Google  1.4s" / "You: ..."
#   speaking   amber dots driven by Jarvis's audio  the sentence being spoken
#   error      red, resting                          the reason
#   stopped    grey, resting                         "Stopped"
# Colours come from style.py, shared with the pill, pointer and marks.
#
# Why it is drawn the way it is: the HUD window uses colour-key transparency
# (every pixel is either fully drawn or fully see-through), so there is no
# soft shadow or blur at the edge. A dark capsule hides that limit well.
# The first dot-scope HUD composed the whole 640x126 window in numpy every
# frame (about 7.5 ms, 30% of a core at 40 FPS, measured in AUDIT.md). Now
# the capsule, Stop button and text are drawn once and cached, and each frame
# paints only the 192x45 px dot field and pastes it in.

_CW, _CH = 536, 88          # window size; the capsule sits at its bottom edge
_H1, _H2 = 64, 86           # capsule height with one line of text, with two
_KEY = (1, 2, 3)            # colour Windows makes transparent outside the capsule
_PITCH_X, _PITCH_Y = 6, 5   # px between dot centres, across and down
_DOT_R, _GLOW_R = 1.55, 2.8  # a dot's radius and its soft glow's radius (px)
_FIELD_W, _FIELD_H = COLUMNS * _PITCH_X, ROWS * _PITCH_Y  # 192 x 45 px
_FIELD_X = 20               # where the dot field starts inside the capsule
_TEXT_X = _FIELD_X + _FIELD_W + 18
_STOP_R = 17                # the round stop button's radius
_STOP_CX = _CW - 12 - _STOP_R
_TEXT_W = _STOP_CX - _STOP_R - 12 - _TEXT_X  # 248 px of text per line
_LINE_H = 20                # px between text baselines
_FPS = 40
_SS = 3                     # supersampling for the static parts (draw 3x, shrink)
_GRID = 0.07                # how visible an unlit dot is (0 = invisible)


def _rgb01(rgb: tuple[int, int, int]) -> np.ndarray:
    """(255, 176, 32) -> array([1.0, 0.69, 0.125]): numpy maths works in 0..1."""
    return np.array(rgb, np.float32) / 255.0


# Each state's dots as (base, core): base for fading light, core for fresh,
# hot light. Your voice is white, Jarvis is amber (the style.py rule).
_PALETTE = {
    "listening": (_rgb01((150, 156, 166)), _rgb01(style.YOU)),
    "thinking": (_rgb01(style.AMBER_DIM), _rgb01(style.AMBER)),
    "speaking": (_rgb01(style.AMBER), _rgb01((255, 222, 150))),
    "error": (_rgb01((150, 50, 44)), _rgb01(style.RED)),
    "stopped": (_rgb01((60, 65, 74)), _rgb01(style.GREY)),
}
_PLATE = _rgb01(style.INK)  # the capsule's fill: dots fade into this
_BUSY = ("listening", "thinking", "speaking")  # the states that show a Stop button


def _dot_tiles() -> tuple[np.ndarray, np.ndarray]:
    """
    One dot and its glow drawn in a _PITCH_X x _PITCH_Y cell, repeated across
    the whole field. Computed once; each frame only multiplies colours in.
    The dot's edge gets partial coverage (anti-aliasing) so it looks round.
    """
    cy, cx = np.mgrid[0:_PITCH_Y, 0:_PITCH_X].astype(np.float32) + 0.5
    d = np.sqrt((cx - _PITCH_X / 2) ** 2 + (cy - _PITCH_Y / 2) ** 2)
    cover = np.clip(_DOT_R + 0.5 - d, 0.0, 1.0)
    glow = np.exp(-((d / _GLOW_R) ** 2)) * (1.0 - cover) * 0.62
    return (np.tile(cover, (ROWS, COLUMNS))[..., None].astype(np.float32),
            np.tile(glow, (ROWS, COLUMNS))[..., None].astype(np.float32))


_COVER, _GLOW = _dot_tiles()


def paint_field(power: np.ndarray, fresh: np.ndarray, base: np.ndarray, core: np.ndarray) -> np.ndarray:
    """
    Turn the scope's (power, fresh) grids into a _FIELD_H x _FIELD_W RGB image
    (uint8) on the ink plate. np.repeat blows each dot's colour up to its
    whole cell; the tiles then keep only the round dot and its glow.
    """
    colour = base + (core - base) * fresh[..., None]          # fresh light is hotter
    light = np.maximum(power, _GRID)[..., None]               # unlit dots stay faintly visible
    dot = (colour - _PLATE) * light
    glow = colour * power[..., None]
    dots = np.repeat(np.repeat(dot, _PITCH_Y, 0), _PITCH_X, 1)
    glows = np.repeat(np.repeat(glow, _PITCH_Y, 0), _PITCH_X, 1)
    out = _PLATE + dots * _COVER + glows * _GLOW
    return (np.clip(out, 0.0, 1.0) * 255.0).astype(np.uint8)


_FONT: ImageFont.FreeTypeFont | None = None  # loaded on first use by _fonts()


def _fonts() -> ImageFont.FreeTypeFont:
    """The HUD's one text font (Segoe UI, 14 px), loaded once."""
    global _FONT
    if _FONT is None:
        _FONT = ImageFont.truetype("segoeui.ttf", 14)  # ships with Windows 10 and 11
    return _FONT


def wrap_lines(text: str, font: ImageFont.FreeTypeFont, max_w: int) -> list[str]:
    """
    Split text into lines no wider than max_w pixels, breaking between words.
    A single word wider than a whole line gets a line of its own, cut with "...".
    """
    return list(_wrap_cached(text, font, max_w))


# Why the caches: the HUD lays its text out 40 times a second, but the text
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

    - thinking: what it is doing (the brain sets status to the tool's label,
      e.g. "Searching Google") plus a muted timer, and below it, muted, what
      it heard ("You: ..."). Two different facts, so no repetition.
    - everything else: the caption (the sentence, the error, "Listening..."),
      wrapped to two lines. A longer spoken sentence is shown two lines at a
      time, paged by how far through the audio Jarvis is (progress, 0..1).
    """
    font = _fonts()
    if hud_state == "thinking":
        head = status or "Thinking"
        first: list[Span] = [(_cut(head, font, _TEXT_W - (font.getlength("  " + timer) if timer else 0)), style.TEXT)]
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


class _Renderer:
    """
    Builds HUD frames. The capsule, the Stop button and the text are drawn
    once (supersampled for smooth edges) and cached; a frame is a copy of
    that plus the freshly painted dot field.
    """

    def __init__(self) -> None:
        self._backs: dict = {}
        self._texts: dict = {}

    def capsule_height(self, lines: list[list[Span]]) -> int:
        return _H2 if len(lines) > 1 else _H1

    def _back(self, height: int, stop_shown: bool, hover_stop: bool) -> Image.Image:
        key = (height, stop_shown, hover_stop)
        if key not in self._backs:
            k = _SS
            img = Image.new("RGBA", (_CW * k, _CH * k), (0, 0, 0, 0))
            d = ImageDraw.Draw(img)
            top = (_CH - height) * k
            # The capsule: ink fill, 1 px rim. Fully round ends at one line,
            # a softer 24 px radius when it grows to two lines.
            radius = height * k // 2 if height == _H1 else 24 * k
            d.rounded_rectangle((0, top, _CW * k - 1, _CH * k - 1), radius=radius, fill=style.INK + (255,),
                                outline=style.RIM + (255,), width=k)
            if stop_shown:
                cx, cy, r = _STOP_CX * k, top + height * k // 2, _STOP_R * k
                d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=((38, 43, 52) if hover_stop else style.INK_2) + (255,),
                          outline=style.RIM + (255,), width=k)
                s = 5 * k  # the stop square, 10 px across
                d.rounded_rectangle((cx - s, cy - s, cx + s, cy + s), radius=2 * k, fill=style.TEXT + (255,))
            small = img.resize((_CW, _CH), Image.Resampling.LANCZOS)
            # Colour key: a pixel is either drawn or see-through. Mostly-covered
            # edge pixels are blended onto the key colour, which is near-black like
            # the ink, so the rounded edge still looks smooth; the rest become key.
            back = Image.new("RGB", (_CW, _CH), _KEY)
            back.paste(small, (0, 0), small)
            alpha = small.getchannel("A").point(lambda a: 255 if a >= 128 else 0)
            key_img = Image.new("RGB", (_CW, _CH), _KEY)
            self._backs[key] = Image.composite(back, key_img, alpha)
        return self._backs[key]

    def _text(self, lines: list[list[Span]]) -> Image.Image:
        key = tuple(tuple(line) for line in lines)
        if key not in self._texts:
            if len(self._texts) > 64:  # captions change all the time; keep the cache small
                self._texts.clear()
            font = _fonts()
            img = Image.new("RGBA", (_TEXT_W + 4, _LINE_H * 2 + 6), (0, 0, 0, 0))
            d = ImageDraw.Draw(img)
            for row, line in enumerate(lines):
                x = 0.0
                for text, colour in line:
                    d.text((x, row * _LINE_H), text, font=font, fill=colour + (255,))
                    x += font.getlength(text)
            self._texts[key] = img
        return self._texts[key]

    def frame(self, hud_state: str, field: np.ndarray, lines: list[list[Span]], hover_stop: bool) -> Image.Image:
        """One RGB frame, _KEY outside the capsule. field: paint_field()'s image."""
        height = self.capsule_height(lines)
        top = _CH - height
        out = self._back(height, hud_state in _BUSY, hover_stop).copy()
        # Text, vertically centred in the capsule (17 px is about one line's ink height).
        text = self._text(lines)
        block_h = _LINE_H * (len(lines) - 1) + 17
        out.paste(text, (_TEXT_X, top + (height - block_h) // 2 - 2), text)
        # The dot field, vertically centred. It is painted on the ink plate
        # already, so it pastes straight in with no transparency to work out.
        out.paste(Image.fromarray(field, "RGB"), (_FIELD_X, top + (height - _FIELD_H) // 2))
        return out

    def stop_hit(self, lines: list[list[Span]], px: int, py: int) -> bool:
        """Is the window point (px, py) on the Stop button (with a little slack)?"""
        height = self.capsule_height(lines)
        cy = _CH - height + height / 2
        return math.hypot(px - _STOP_CX, py - cy) <= _STOP_R + 4


def _speech_progress() -> float | None:
    """How far through the clip being spoken Jarvis is (0..1), or None if not speaking."""
    snap = _speech
    if snap is None:
        return None
    start, env, step = snap
    return min(max((time.monotonic() - start) / (len(env) * step), 0.0), 1.0)


def render_preview_image(
    hud_state: str = "listening",
    status: str | None = None,
    caption: str = "Jarvis, check Bengaluru weather and Nifty",
    level: float = 0.65,
    hover_stop: bool = False,
) -> Image.Image:
    """
    Pure, headless renderer for tests and visual checks. Returns an RGBA
    image of the HUD window, fully see-through outside the capsule.
    """
    scope = Scope()
    for _ in range(18):
        scope.advance(0.03, level)
    power, fresh = scope.dots(0.03, pulse=(hud_state == "thinking"))
    base, core = _PALETTE.get(hud_state, _PALETTE["listening"])
    timer = "1.4s" if hud_state == "thinking" else ""
    lines = layout_text(hud_state, status or "", caption, timer)
    rgb = _Renderer().frame(hud_state, paint_field(power, fresh, base, core), lines, hover_stop)
    rgba = rgb.convert("RGBA")
    # Pixels that are exactly the key colour are the ones Windows will hide.
    see_through = np.all(np.asarray(rgb) == np.array(_KEY, np.uint8), axis=2)
    rgba.putalpha(Image.fromarray(np.where(see_through, 0, 255).astype(np.uint8), "L"))
    return rgba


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


# --- the pill -------------------------------------------------------------
# Amber hand design (2026-12-10): a grip you can see is a grip, then the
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
    # Ink capsule with a 1 px rim, the same as every other Jarvis surface (style.py).
    d.rounded_rectangle((0, 0, w - 1, h - 1), radius=h // 2, fill=style.INK, outline=style.RIM, width=k)
    # Left: six grip dots (two columns of three), the universal "drag me" sign.
    for col in (-1, 1):
        for row in (-1, 0, 1):
            x, y = _GRIP_X * k + col * 2.5 * k, cy + row * 5 * k
            d.ellipse((x - 1.3 * k, y - 1.3 * k, x + 1.3 * k, y + 1.3 * k), fill=(74, 80, 91))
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
    d.ellipse((mx - br, cy - br, mx + br, cy + br), fill=(38, 43, 52) if hover == "mic" else style.INK_2)
    ink = style.TEXT
    d.rounded_rectangle((mx - 3 * k, cy - 8 * k, mx + 3 * k, cy + 2 * k), radius=3 * k, fill=ink)  # mic head
    d.arc((mx - 6 * k, cy - 6 * k, mx + 6 * k, cy + 5 * k), start=10, end=170, fill=ink, width=int(1.5 * k))
    d.line((mx, cy + 5 * k, mx, cy + 8 * k), fill=ink, width=int(1.5 * k))  # stand
    d.line((mx - 3 * k, cy + 8 * k, mx + 3 * k, cy + 8 * k), fill=ink, width=int(1.5 * k))
    return img.resize((_PW, _PH), Image.Resampling.LANCZOS)


# The typed box (Amber hand, revised 2026-12-10): the same ink capsule as the
# HUD and pill, so it reads as part of Jarvis rather than a stray Windows
# field. Left, the Jarvis mark says who you are talking to; right, a send
# button that turns amber once there is something to send.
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
    d.rounded_rectangle((0, 0, w - 1, h - 1), radius=h // 2, fill=style.INK, outline=style.RIM, width=k)
    # Send: an up arrow on a disc. Grey and quiet when empty, amber when ready.
    sx, r = _SEND_CX * k, _SEND_R * k
    d.ellipse((sx - r, cy - r, sx + r, cy + r), fill=style.AMBER if ready else style.INK_2)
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
    key = "#%02x%02x%02x" % _KEY
    root.configure(bg=key)
    root.attributes("-transparentcolor", key)
    root.attributes("-alpha", 0.0)

    def _default_pos() -> tuple[int, int]:
        wl, wt, wr, wb = _active_work_area(user32)
        return wl + ((wr - wl) - _CW) // 2, wb - _CH - 24

    anchor_x, anchor_y = _default_pos()
    root.geometry(f"{_CW}x{_CH}+{anchor_x}+{anchor_y}")
    root.update_idletasks()

    # Make the HUD non-activating (never steals focus) and hidden from screenshots.
    hwnd = user32.GetAncestor(ctypes.c_void_p(root.winfo_id()), 2) or ctypes.c_void_p(root.winfo_id())
    GWL_EXSTYLE = -20
    WS_EX_TOOLWINDOW = 0x00000080
    WS_EX_NOACTIVATE = 0x08000000
    exstyle = user32.GetWindowLongPtrW(hwnd, GWL_EXSTYLE)
    user32.SetWindowLongPtrW(hwnd, GWL_EXSTYLE, exstyle | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE)
    user32.SetWindowDisplayAffinity(hwnd, 0x00000011)

    renderer = _Renderer()
    photo = ImageTk.PhotoImage(Image.new("RGB", (_CW, _CH), _KEY))
    label_w = tk.Label(root, image=photo, bd=0, bg=key)
    label_w.pack()

    scope, auto = Scope(), _AutoLevel()
    base, core = _PALETTE["listening"]  # the dots' colours, eased toward the state's colours
    alpha = 0.0
    last = time.monotonic()
    was_active = False
    hidden = False  # True once the HUD has faded out and been parked (idle)
    custom_pos: tuple[int, int] | None = None
    hover_stop = False
    drag_state: dict = {"active": False, "dx": 0, "dy": 0}
    # What the last frame showed, so a click can be tested against the same layout.
    shown: dict = {"lines": [], "state": "idle"}

    def _in_stop_target(px: int, py: int) -> bool:
        return shown["state"] in _BUSY and renderer.stop_hit(shown["lines"], px, py)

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
        # Built in layers: a picture of the capsule (render_box) fills the
        # window, the text field sits on top of its middle, and a grey
        # "Ask Jarvis anything" label sits on the field while it is empty
        # (tkinter's Entry has no placeholder text of its own).
        box = tk.Toplevel(root)
        box.withdraw()
        box.overrideredirect(True)
        box.attributes("-topmost", True)
        box.configure(bg=key)
        box.attributes("-transparentcolor", key)  # the capsule's corners are see-through
        box.geometry(f"{_BOX_W}x{_BOX_H}")
        box_images = {ready: ImageTk.PhotoImage(render_box(ready)) for ready in (False, True)}
        box_back = tk.Label(box, image=box_images[False], bd=0, bg=key)
        box_back.place(x=0, y=0, width=_BOX_W, height=_BOX_H)
        # Colours from style.py, written as "#rrggbb" because tkinter wants text.
        ink, field_font = style.to_hex(style.INK), ("Segoe UI", 12)
        box_entry = tk.Entry(
            box, font=field_font, bd=0, relief="flat", bg=ink, fg=style.to_hex(style.TEXT),
            insertbackground=style.to_hex(style.AMBER), insertwidth=2,  # an amber caret: Jarvis is listening to your keys
            selectbackground=style.to_hex(style.AMBER_DIM), selectforeground=style.to_hex(style.TEXT),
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
            """A click on the capsule: the send button sends, anywhere else puts the caret in the field."""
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

    label_w.bind("<Motion>", _on_motion)
    label_w.bind("<Leave>", _on_leave)
    label_w.bind("<ButtonPress-1>", _on_press)
    label_w.bind("<B1-Motion>", _on_drag)
    label_w.bind("<ButtonRelease-1>", _on_release)
    label_w.bind("<Double-Button-1>", _on_double_click)

    def tick() -> None:
        nonlocal base, core, alpha, last, was_active, anchor_x, anchor_y, scope, hidden
        now = time.monotonic()
        dt, last = now - last, now
        cur_state, status_txt, caption_txt, think_t0 = _snapshot_hud()
        active = cur_state != "idle"
        _update_pill(active, now)
        if not show_hud:
            active = False  # JARVIS_INDICATOR=false: the pill only, no HUD capsule

        if active and not was_active:
            anchor_x, anchor_y = custom_pos if custom_pos is not None else _default_pos()
            root.geometry(f"{_CW}x{_CH}+{anchor_x}+{anchor_y}")
            root.attributes("-topmost", True)
        was_active = active

        target_alpha = 1.0 if active else 0.0
        alpha += (target_alpha - alpha) * min(1.0, dt / 0.14)
        if not active and alpha < 0.02:
            # Park the HUD ONCE when it finishes fading out. This idle branch
            # runs 10 times a second all day, so it does nothing else: setting
            # the window alpha and building a new Scope every tick was the only
            # Python work Jarvis did while idle.
            if not hidden:
                root.attributes("-alpha", 0.0)
                scope = Scope()  # next time the grid unfolds from the middle again
                hidden = True
            root.after(100, tick)
            return
        hidden = False
        root.attributes("-alpha", alpha)

        # Ease the dots' colours toward the state's colours over about 0.2 s,
        # so white (you) melts into amber (Jarvis) instead of snapping.
        target_base, target_core = _PALETTE.get(cur_state, _PALETTE["listening"])
        k = min(1.0, dt / 0.20)
        base = base + (target_base - base) * k
        core = core + (target_core - core) * k

        if cur_state == "listening":
            level = auto.step(20 * math.log10(max(mic_rms, 1e-6)), dt)
        elif cur_state == "speaking":
            level = _speech_level()
        else:
            level = 0.0
        scope.advance(dt, level)
        power, fresh = scope.dots(dt, pulse=(cur_state == "thinking"))

        timer = f"{now - think_t0:.1f}s" if (cur_state == "thinking" and think_t0 is not None) else ""
        lines = layout_text(cur_state, status_txt, caption_txt, timer, _speech_progress())
        shown.update(lines=lines, state=cur_state)
        photo.paste(renderer.frame(cur_state, paint_field(power, fresh, base, core), lines, hover_stop))
        root.after(max(1, int(1000 / _FPS - (time.monotonic() - now) * 1000)), tick)

    tick()
    root.mainloop()


def start(show_hud: bool = True, show_pill: bool = True) -> None:
    """Open the HUD window (and the pill) in their own background thread."""
    threading.Thread(target=_run, args=(show_hud, show_pill), daemon=True, name="indicator").start()
