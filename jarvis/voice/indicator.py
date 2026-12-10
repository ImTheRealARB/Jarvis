"""
indicator.py: Jarvis's flagship on-screen HUD capsule with a live waveform.

The waveform simulation is a port of Hex's "dot scope"
(github.com/anomalyco/hex, src/rune_hud/dot_scope/scope.rs, MIT licence,
Copyright (c) 2026 Christopher Langton; the licence allows copying with this
notice).

How it renders cleanly on Windows:
- Each frame is composed in numpy as a smooth 640x126 anti-aliased image
  (smoked obsidian glass capsule, dual-ring Arc Reactor, 55x11 phosphor
  dot-scope, live telemetry header + elapsed timer, interactive STOP pill,
  and live caption bar), then displayed via PIL ImageTk.PhotoImage on a
  borderless tkinter window with colour-key transparency (#010203).
- Hidden from screenshots (WDA_EXCLUDEFROMCAPTURE) and non-activating
  (WS_EX_NOACTIVATE), so it never steals focus or photobombs look_at_screen.
- Interactive: click STOP or the reactor to halt Jarvis, drag anywhere else
  to reposition, double-click to re-center above the active monitor's taskbar.

The pill: while Jarvis is idle (and the HUD is hidden) a small capsule sits
near the taskbar. Click its mic to talk (or to stop Jarvis if it is busy),
its keyboard to type a request, its gear to open Settings; drag the rest of
it to move it. Its position is saved in data/pill.json.
It lives in this same window thread as a second (Toplevel) window.

The text box (phase 7): the keyboard button opens a one-line box just above
the pill. Unlike the pill and the HUD it must take keyboard focus (you type
into it), so it is a normal activating window; it is still hidden from
screenshots. Enter sends, Esc or clicking elsewhere closes it. The talk
hotkey keeps meaning voice: if a voice request starts, the box closes.
"""

import ctypes
import json
import math
import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from jarvis import stop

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


_CAPTION_FONT = None  # loaded on first use by caption_pieces


def caption_pieces(text: str) -> list[str]:
    """
    Split text into pieces that each fit the HUD's one-line caption whole,
    measured in pixels with the caption's own font. A silent (typed) reply
    shows them one after another instead of cutting a sentence off with "...".
    A single word too long for the line becomes its own piece (and is cut).
    """
    global _CAPTION_FONT
    if _CAPTION_FONT is None:
        _CAPTION_FONT = _load_fonts()[2]
    max_w = _CW - 210  # the same width _TextCache gives the caption
    pieces: list[str] = []
    line = ""
    for word in text.split():
        candidate = f"{line} {word}" if line else word
        if line and _CAPTION_FONT.getlength(candidate) > max_w:
            pieces.append(line)
            line = word
        else:
            line = candidate
    if line:
        pieces.append(line)
    return pieces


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


# --- the simulation (ported from Hex's scope.rs) -----------------------------
STEP = 1 / 240  # simulation sub-step (s)
HISTORY = 512
SUB = 3
SPEEDS = np.array([0.8, 1.25, 1.85, 2.6])
BASE = np.array([0.55, 0.42, 0.3, 0.2])
SPATIAL = np.array([1.4, 2.4, 3.8, 5.6])
COLUMNS, ROWS = 55, 11
SPACING = 2.6
HELIX_CYCLES = 1.6
RESPONSE, RELEASE = 6.5, 0.15
HISTORY_SPEED = 150.0
PHOSPHOR_HEAD, PHOSPHOR_TAIL = 0.15, 0.6
ENTER = 0.40

# Colours as (base, core): base for the fading tail/aura, core for hot highlights.
_PALETTE = {
    "listening": (np.array([0.10, 0.78, 0.98], np.float32), np.array([0.58, 0.95, 1.00], np.float32)),
    "thinking": (np.array([0.52, 0.40, 1.00], np.float32), np.array([0.82, 0.74, 1.00], np.float32)),
    "speaking": (np.array([1.00, 0.62, 0.12], np.float32), np.array([1.00, 0.87, 0.50], np.float32)),
    "stopped": (np.array([0.94, 0.24, 0.30], np.float32), np.array([1.00, 0.62, 0.65], np.float32)),
    "error": (np.array([0.95, 0.32, 0.18], np.float32), np.array([1.00, 0.68, 0.50], np.float32)),
}
_PLATE_TOP = np.array([16, 20, 30], np.float32) / 255.0
_PLATE_BOT = np.array([9, 11, 17], np.float32) / 255.0
_GRID = 0.065


def _smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


class _Voice:
    """Smooths raw loudness; 'energy' builds up while you keep talking."""

    def __init__(self):
        self.level = self.reservoir = self.energy = 0.0

    def step(self, raw: float, h: float) -> None:
        tau = 0.035 if raw > self.level else 0.095
        self.level += (raw - self.level) * (1 - math.exp(-h / tau))
        self.reservoir += (1.75 * self.level**2 - self.reservoir / 1.8) * h
        self.energy = 1 - math.exp(-self.reservoir * 1.45)


class _Trace:
    """One of the two braided traces, with a memory of past loudness."""

    def __init__(self, phases):
        self.envelope = self.amplitude = self.velocity = 0.0
        self.phases = np.array(phases, dtype=float)
        self.history = np.zeros((HISTORY, 5))
        self.head = 0

    def tick(self, voice: _Voice, live: float, h: float) -> None:
        tau = 0.022 if voice.level > self.envelope else RELEASE
        self.envelope += (voice.level - self.envelope) * (1 - math.exp(-h / tau))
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
        d = np.minimum(delays / STEP, HISTORY - 2)
        i = np.floor(d).astype(int)
        k = (d - i)[:, None]
        a = (self.head - 1 - i) % HISTORY
        b = (a - 1) % HISTORY
        return self.history[a] * (1 - k) + self.history[b] * k


class Scope:
    def __init__(self):
        self.voices = [_Voice(), _Voice()]
        self.traces = [_Trace([0.0, 1.3, 2.1, 4.0]), _Trace([3.1, 0.4, 5.0, 1.7])]
        self.carrier = self.time = 0.0
        self.live = 0.0
        self.shown_for = 0.0
        samples = (COLUMNS - 1) * SUB + 1
        self.x = (np.arange(samples) / SUB - (COLUMNS - 1) / 2) * SPACING
        self.width = (COLUMNS - 1) * SPACING + 6
        self.head = np.zeros((2, ROWS, COLUMNS))
        self.tail = np.zeros((2, ROWS, COLUMNS))
        cols = np.arange(COLUMNS)
        offsets = np.arange(-3 * SUB, 3 * SUB + 1)
        self.window = np.clip(cols[:, None] * SUB + offsets[None, :], 0, samples - 1)
        self._sx = self.window / SUB
        self._dxs = cols[:, None] - self._sx
        self._rows = np.arange(ROWS)[:, None, None]
        self._win_rows = self.window[None].repeat(ROWS, 0)

    def advance(self, dt: float, level: float) -> None:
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
            b = b * (0.45 + 0.55 / np.sqrt(1 + 0.22 * slope * slope))
            ys.append(mid - sign * y)
            bright.append(b)

        head_keep = math.exp(-dt / PHOSPHOR_HEAD)
        tail_keep = math.exp(-dt / PHOSPHOR_TAIL)
        lit, now, total = [], 0.0, 0.0
        for k in range(2):
            sy = ys[k][self.window]
            d2 = self._dxs[None] ** 2 + (self._rows - sy[None]) ** 2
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


# --- HUD Geometry & Visual Composition --------------------------------------
_CW, _CH = 640, 126  # glass capsule size in pixels
_KEY = (1, 2, 3)      # colour Windows makes transparent outside the capsule

_PITCH_X, _PITCH_Y = 8, 6  # 55*8 = 440 px wide x 11*6 = 66 px tall
_DOT_R = 2.05
_GLOW_R = 3.7
_FIELD_X = 158
_FIELD_Y = 33
_RX, _RY = 64.0, _CH / 2  # Dual-ring Arc Reactor centre
_DIV_X = 132

# Interactive STOP pill rectangle (aligned flush with right edge of dot scope)
_STOP_RECT = (_CW - 112, 11, _CW - 42, 32)
_FPS = 40


class _Canvas:
    """Precomputed static geometry masks for the glass capsule, dots, and reactor."""

    def __init__(self):
        y, x = np.mgrid[0:_CH, 0:_CW].astype(np.float32) + 0.5

        r = _CH / 2.0
        cx = np.clip(x, r, _CW - r)
        edge = np.sqrt((x - cx) ** 2 + (y - r) ** 2) - (r - 0.5)
        self.inside = np.clip(0.5 - edge, 0.0, 1.0)
        self.outside = self.inside < 0.5
        self.edge_mask = (self.inside >= 0.5) & (self.inside < 1.0)
        self.edge_keep = self.inside[self.edge_mask][:, None]
        self.key_rgb = np.array(_KEY, np.float32)

        # Crisp 1 px glass rim + brighter top specular edge highlight.
        top_bias = np.clip(1.0 - y / (_CH * 0.65), 0.18, 1.0)
        self.rim = (np.clip(1.0 - np.abs(edge + 0.8), 0.0, 1.0) * top_bias).astype(np.float32)
        self.inner_glow_3 = (
            np.clip(1.0 - np.abs(edge + 2.0) / 2.5, 0.0, 1.0) * self.inside
        )[..., None].astype(np.float32)

        # Subtle vertical glass divider between reactor and telemetry/scope zone.
        div_mask = (np.abs(x - _DIV_X) < 0.75) & (y >= 18) & (y <= _CH - 18)
        divider = np.where(div_mask, 0.14, 0.0).astype(np.float32)

        # Smoked obsidian vertical gradient inside the capsule.
        t_y = np.clip(y / _CH, 0.0, 1.0)[..., None]
        plate_grad = _PLATE_TOP * (1.0 - t_y) + _PLATE_BOT * t_y
        self.plate_rgb = (
            plate_grad + (0.14 * self.rim)[..., None] + (0.28 * divider)[..., None]
        ).astype(np.float32)
        self.plate_mid = ((_PLATE_TOP + _PLATE_BOT) * 0.5).astype(np.float32)

        # Dot field sprite (8x6 cell, circular dot & soft radial glow).
        cy_d, cx_d = np.mgrid[0:_PITCH_Y, 0:_PITCH_X].astype(np.float32) + 0.5
        d = np.sqrt((cx_d - _PITCH_X / 2.0) ** 2 + (cy_d - _PITCH_Y / 2.0) ** 2)
        cover = np.clip(_DOT_R + 0.5 - d, 0.0, 1.0)
        glow = np.exp(-((d / _GLOW_R) ** 2)) * (1.0 - cover) * 0.62
        self.cover_tile = np.tile(cover, (ROWS, COLUMNS))[..., None].astype(np.float32)
        self.glow_tile = np.tile(glow, (ROWS, COLUMNS))[..., None].astype(np.float32)
        self.field = (
            slice(_FIELD_Y, _FIELD_Y + ROWS * _PITCH_Y),
            slice(_FIELD_X, _FIELD_X + COLUMNS * _PITCH_X),
        )

        # Dual-ring Arc Reactor polar coordinates (96x96 corner slice).
        box = (slice(int(_RY - 48), int(_RY + 48)), slice(int(_RX - 48), int(_RX + 48)))
        self.box = box
        bx, by = x[box] - _RX, y[box] - _RY
        self.rr = np.sqrt(bx ** 2 + by ** 2).astype(np.float32)
        self.angle = ((np.degrees(np.arctan2(by, bx)) + 360.0) % 360.0).astype(np.float32)
        self.ring = np.clip(2.2 - np.abs(self.rr - 27.0), 0.0, 1.0).astype(np.float32)
        self.track = np.clip(1.0 - np.abs(self.rr - 27.0), 0.0, 1.0).astype(np.float32)
        self.inner_ring = np.clip(1.1 - np.abs(self.rr - 17.5), 0.0, 1.0).astype(np.float32)
        self.halo = np.exp(-(((self.rr - 14.5) / 1.7) ** 2)).astype(np.float32)
        self.bloom = np.exp(-((self.rr / 22.0) ** 2)).astype(np.float32)

        self._cap_buf = np.empty((_CH, _CW, 3), dtype=np.float32)
        self._frame_u8 = np.empty((_CH, _CW, 3), dtype=np.uint8)


def _load_fonts():
    """Load crisp Windows TrueType fonts, falling back only if missing."""
    fonts_dir = Path("C:/Windows/Fonts")

    def _pick(names: tuple[str, ...], size: int):
        for name in names:
            p = fonts_dir / name
            if p.exists():
                return ImageFont.truetype(str(p), size=size)
        return ImageFont.load_default()

    return (
        _pick(("segoeuib.ttf", "arialbd.ttf"), 11),
        _pick(("CascadiaMono.ttf", "consola.ttf"), 11),
        _pick(("segoeui.ttf", "arial.ttf"), 13),
    )


class _TextCache:
    """
    Renders the HUD telemetry header, elapsed timer, STOP pill button, and
    bottom caption to an RGB+alpha overlay ONLY when text/state/hover changes.
    """

    def __init__(self):
        self.font_label, self.font_mono, self.font_caption = _load_fonts()
        self._key = None
        self._pm_rgb = np.zeros((_CH, _CW, 3), np.float32)
        self._one_minus_a = np.ones((_CH, _CW, 1), np.float32)

    def get(
        self, label: str, timer_str: str, caption: str, accent_rgb: tuple[int, int, int], hover_stop: bool
    ) -> tuple[np.ndarray, np.ndarray]:
        key = (label, timer_str, caption, accent_rgb, hover_stop)
        if key == self._key:
            return self._pm_rgb, self._one_minus_a

        img = Image.new("RGBA", (_CW, _CH), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)

        # 1. Pulsing status dot + uppercase status micro-label
        dot_x, dot_y = 158, 20
        draw.ellipse((dot_x - 4, dot_y - 4, dot_x + 4, dot_y + 4), fill=(*accent_rgb, 245))
        draw.text((dot_x + 12, 13), label.upper(), font=self.font_label, fill=(235, 242, 250, 235))

        # 2. Live elapsed timer (shown during thinking / tool execution)
        if timer_str:
            bbox = draw.textbbox((dot_x + 12, 13), label.upper(), font=self.font_label)
            draw.text((bbox[2] + 10, 14), timer_str, font=self.font_mono, fill=(*accent_rgb, 215))

        # 3. Interactive STOP pill button (top-right inside capsule)
        sx1, sy1, sx2, sy2 = _STOP_RECT
        if hover_stop:
            pill_fill = (229, 57, 69, 235)
            pill_border = (255, 130, 140, 255)
            text_fill = (255, 255, 255, 255)
        else:
            pill_fill = (28, 33, 48, 200)
            pill_border = (90, 102, 128, 165)
            text_fill = (210, 220, 232, 220)
        draw.rounded_rectangle((sx1, sy1, sx2, sy2), radius=10, fill=pill_fill, outline=pill_border, width=1)
        draw.rectangle((sx1 + 11, sy1 + 7, sx1 + 17, sy1 + 13), fill=text_fill)
        draw.text((sx1 + 23, sy1 + 4), "STOP", font=self.font_label, fill=text_fill)

        # 4. Single-line auto-ellipsized live caption below the dot scope
        if caption:
            max_w = _CW - 210
            shown = caption
            if draw.textlength(shown, font=self.font_caption) > max_w:
                while len(shown) > 3 and draw.textlength(shown + "...", font=self.font_caption) > max_w:
                    shown = shown[:-1]
                shown = shown.rstrip() + "..."
            draw.text((158, 101), shown, font=self.font_caption, fill=(215, 225, 238, 225))

        arr = np.asarray(img, dtype=np.float32) / 255.0
        a = arr[..., 3:4]
        self._one_minus_a = 1.0 - a
        self._pm_rgb = arr[..., :3] * a
        self._key = key
        return self._pm_rgb, self._one_minus_a


def _compose_frame(
    c: _Canvas,
    text_cache: _TextCache,
    dot_rgb: np.ndarray,
    dot_light: np.ndarray,
    glow_rgb: np.ndarray,
    base: np.ndarray,
    core_c: np.ndarray,
    energy: float,
    spin: float,
    now: float,
    label: str,
    timer_str: str,
    caption: str,
    hover_stop: bool,
) -> np.ndarray:
    """Compose one (_CH, _CW, 3) uint8 RGB frame with #010203 outside the capsule."""
    cap_rgb = c._cap_buf
    np.copyto(cap_rgb, c.plate_rgb)
    cap_rgb += c.inner_glow_3 * (base * (0.12 + 0.14 * energy))

    # Dot field
    dots = np.repeat(np.repeat((dot_rgb - c.plate_mid).astype(np.float32), _PITCH_Y, 0), _PITCH_X, 1)
    glows = np.repeat(np.repeat((glow_rgb * dot_light[..., None]).astype(np.float32), _PITCH_Y, 0), _PITCH_X, 1)
    cap_rgb[c.field] += dots * c.cover_tile + glows * c.glow_tile

    # Dual-ring Arc Reactor
    b = c.box
    rr, ang = c.rr, c.angle
    seg = (ang - spin) % 120.0
    arc = np.clip(np.minimum(seg, 80.0 - seg) * (np.pi / 180.0) * rr + 0.5, 0.0, 1.0) * c.ring
    ticks = (ang + spin * 0.45) % 30.0
    reticle = np.clip(np.minimum(ticks, 12.0 - ticks) * (np.pi / 180.0) * rr + 0.5, 0.0, 1.0) * c.inner_ring

    ring_rgb = base * (0.65 + 0.45 * energy)
    part = cap_rgb[b]
    part += (ring_rgb - part) * (0.20 * c.track)[..., None]
    part += (ring_rgb - part) * arc[..., None]
    part += (core_c - part) * (0.55 * reticle)[..., None]

    glow_r = 8.2 + 3.4 * energy + 0.7 * math.sin(now * 3.2)
    core = np.clip(glow_r + 0.5 - rr, 0.0, 1.0)
    part += (c.plate_mid + (base - c.plate_mid) * (0.35 + 0.5 * energy) - part) * (0.85 * c.halo)[..., None]
    part += (core_c * (0.80 + 0.20 * energy) - part) * core[..., None]
    part += core_c * (c.bloom * (0.28 + 0.38 * energy))[..., None]
    cap_rgb[b] = part

    # Composite cached text/button overlay
    accent_u8 = tuple(int(np.clip(v * 255, 0, 255)) for v in core_c)
    txt_pm_rgb, txt_1ma = text_cache.get(label, timer_str, caption, accent_u8, hover_stop)
    cap_rgb *= txt_1ma
    cap_rgb += txt_pm_rgb

    cap_rgb *= 255.0
    np.clip(cap_rgb, 0.0, 255.0, out=cap_rgb)
    frame = c._frame_u8
    np.copyto(frame, cap_rgb, casting="unsafe")
    frame[c.outside] = _KEY
    frame[c.edge_mask] = (cap_rgb[c.edge_mask] * c.edge_keep + c.key_rgb * (1.0 - c.edge_keep)).astype(np.uint8)
    return frame


def render_preview_image(
    hud_state: str = "listening",
    status: str | None = None,
    caption: str = "Jarvis, check Bengaluru weather and Nifty",
    level: float = 0.65,
    hover_stop: bool = False,
) -> Image.Image:
    """
    Pure, headless renderer for testing and visual inspection.
    Returns an RGBA PIL Image of the 640x126 HUD capsule.
    """
    canvas = _Canvas()
    text_cache = _TextCache()
    scope = Scope()
    for _ in range(18):
        scope.advance(0.03, level)
    power, fresh = scope.dots(0.03, pulse=(hud_state == "thinking"))
    base, core_c = _PALETTE.get(hud_state, _PALETTE["listening"])
    light = np.maximum(power, _GRID)[..., None]
    colour = base + (core_c - base) * fresh[..., None]
    dot_rgb = canvas.plate_mid + (colour - canvas.plate_mid) * light
    label = status or hud_state.capitalize()
    timer_str = "1.4s" if hud_state == "thinking" else ""
    rgb = _compose_frame(
        canvas, text_cache, dot_rgb, power, colour, base, core_c,
        max(level, 0.5), 42.0, 1.0, label, timer_str, caption, hover_stop,
    )
    rgba = np.empty((_CH, _CW, 4), dtype=np.uint8)
    rgba[..., :3] = rgb
    rgba[..., 3] = (canvas.inside * 255.0).astype(np.uint8)
    return Image.fromarray(rgba, "RGBA")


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
_PW, _PH = 134, 34         # pill size in pixels
_MIC_X = _PW - 21          # centre of the mic button
_KEYS_X = _PW - 52         # centre of the keyboard (type) button
_GEAR_X = _PW - 83         # centre of the settings (gear) button
_BOX_W, _BOX_H = 380, 40   # the text box opened by the keyboard button
_PILL_POS = Path(__file__).resolve().parents[2] / "data" / "pill.json"


def _render_pill(hover: str | None) -> Image.Image:
    """Draw the pill at 3x size and shrink it, for smooth (anti-aliased) edges."""
    k = 3
    w, h = _PW * k, _PH * k
    img = Image.new("RGB", (w, h), _KEY)
    d = ImageDraw.Draw(img)
    # Glass capsule with a faint cyan rim, like the HUD.
    d.rounded_rectangle((0, 0, w - 1, h - 1), radius=h // 2, fill=(13, 16, 24), outline=(38, 92, 120), width=k)
    # Left: a small reactor ring (the drag handle).
    cx, cy, r = 17 * k, h // 2, 6 * k
    d.ellipse((cx - r, cy - r, cx + r, cy + r), outline=(40, 200, 245), width=2 * k)
    d.ellipse((cx - 2 * k, cy - 2 * k, cx + 2 * k, cy + 2 * k), fill=(140, 235, 255))
    # Middle: the settings gear (eight teeth around a ring).
    gx = _GEAR_X * k
    if hover == "gear":
        d.ellipse((gx - 12 * k, cy - 12 * k, gx + 12 * k, cy + 12 * k), fill=(24, 74, 98))
    gear_ink = (190, 240, 255) if hover == "gear" else (120, 205, 235)
    for i in range(8):
        a = i * math.pi / 4
        d.line((gx + 4 * k * math.cos(a), cy + 4 * k * math.sin(a), gx + 7.5 * k * math.cos(a), cy + 7.5 * k * math.sin(a)),
               fill=gear_ink, width=int(2.4 * k))
    d.ellipse((gx - 5.5 * k, cy - 5.5 * k, gx + 5.5 * k, cy + 5.5 * k), fill=gear_ink)
    hole_bg = (24, 74, 98) if hover == "gear" else (13, 16, 24)
    d.ellipse((gx - 2.2 * k, cy - 2.2 * k, gx + 2.2 * k, cy + 2.2 * k), fill=hole_bg)
    # Middle right: the keyboard button (a key outline, two rows of keys, a space bar).
    kx = _KEYS_X * k
    if hover == "keys":
        d.ellipse((kx - 12 * k, cy - 12 * k, kx + 12 * k, cy + 12 * k), fill=(24, 74, 98))
    keys_ink = (190, 240, 255) if hover == "keys" else (120, 205, 235)
    d.rounded_rectangle((kx - 8.5 * k, cy - 5.5 * k, kx + 8.5 * k, cy + 5.5 * k), radius=2 * k,
                        outline=keys_ink, width=int(1.5 * k))
    for row, y in enumerate((cy - 2.5 * k, cy + 0.2 * k)):
        for i in range(4):
            x = kx - 5.4 * k + i * 3.6 * k + (0.9 * k if row else 0)
            d.rectangle((x - 0.8 * k, y - 0.7 * k, x + 0.8 * k, y + 0.7 * k), fill=keys_ink)
    d.line((kx - 3.5 * k, cy + 3 * k, kx + 3.5 * k, cy + 3 * k), fill=keys_ink, width=int(1.4 * k))  # space bar
    # Right: the mic button.
    hover_mic = hover == "mic"
    mx, br = _MIC_X * k, 13 * k
    d.ellipse((mx - br, cy - br, mx + br, cy + br), fill=(24, 74, 98) if hover_mic else (20, 30, 44))
    ink = (190, 240, 255) if hover_mic else (120, 205, 235)
    d.rounded_rectangle((mx - 3 * k, cy - 8 * k, mx + 3 * k, cy + 2 * k), radius=3 * k, fill=ink)  # mic head
    d.arc((mx - 6 * k, cy - 6 * k, mx + 6 * k, cy + 5 * k), start=10, end=170, fill=ink, width=int(1.5 * k))
    d.line((mx, cy + 5 * k, mx, cy + 8 * k), fill=ink, width=int(1.5 * k))  # stand
    d.line((mx - 3 * k, cy + 8 * k, mx + 3 * k, cy + 8 * k), fill=ink, width=int(1.5 * k))
    return img.resize((_PW, _PH), Image.Resampling.LANCZOS)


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

    canvas = _Canvas()
    text_cache = _TextCache()
    photo = ImageTk.PhotoImage(Image.new("RGB", (_CW, _CH), _KEY))
    label_w = tk.Label(root, image=photo, bd=0, bg=key)
    label_w.pack()

    scope, auto = Scope(), _AutoLevel()
    base, core_c = _PALETTE["listening"]
    alpha, spin = 0.0, 0.0
    last = time.monotonic()
    was_active = False
    custom_pos: tuple[int, int] | None = None
    hover_stop = False
    drag_state: dict = {"active": False, "dx": 0, "dy": 0}

    def _in_stop_target(px: int, py: int) -> bool:
        sx1, sy1, sx2, sy2 = _STOP_RECT
        if sx1 - 6 <= px <= sx2 + 6 and sy1 - 6 <= py <= sy2 + 6:
            return True
        return math.hypot(px - _RX, py - _RY) <= 36.0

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
        box = tk.Toplevel(root)
        box.withdraw()
        box.overrideredirect(True)
        box.attributes("-topmost", True)
        box.configure(bg="#265c78")  # the 1 px frame colour: the pill's cyan rim
        box_entry = tk.Entry(
            box, font=("Segoe UI", 12), bd=0, relief="flat", bg="#0d1018", fg="#e6f0ff",
            insertbackground="#1ac7fa", selectbackground="#185068", highlightthickness=0,
        )
        box_entry.pack(fill="both", expand=True, padx=1, pady=1, ipadx=10)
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

        def _button_at(px: int, py: int) -> str | None:
            """Which pill button is under the mouse: "mic", "keys", "gear" or None (the drag area)."""
            if math.hypot(px - _MIC_X, py - _PH / 2) <= 15:
                return "mic"
            if math.hypot(px - _KEYS_X, py - _PH / 2) <= 13:
                return "keys"
            if math.hypot(px - _GEAR_X, py - _PH / 2) <= 13:
                return "gear"
            return None

        def _pill_motion(event) -> None:
            pill_label.configure(image=pill_images[_button_at(event.x, event.y)])

        def _pill_leave(_event) -> None:
            pill_label.configure(image=pill_images[None])

        def _pill_press(event) -> None:
            button = _button_at(event.x, event.y)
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
            if button == "gear":
                pill_drag["active"] = False
                from jarvis.settings.launch import open_settings  # here, so the HUD loads without it

                threading.Thread(target=open_settings, daemon=True, name="pill-settings").start()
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
        nonlocal base, core_c, alpha, spin, last, scope, was_active, anchor_x, anchor_y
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
            root.attributes("-alpha", 0.0)
            scope = Scope()
            root.after(100, tick)
            return
        root.attributes("-alpha", alpha)

        if cur_state in _PALETTE:
            tb, tc = _PALETTE[cur_state]
            k = min(1.0, dt / 0.20)
            base = base + (tb - base) * k
            core_c = core_c + (tc - core_c) * k

        if cur_state == "listening":
            db = 20 * math.log10(max(mic_rms, 1e-6))
            level = auto.step(db, dt)
        elif cur_state == "speaking":
            level = _speech_level()
        else:
            level = 0.0

        scope.advance(dt, level)
        power, fresh = scope.dots(dt, pulse=(cur_state == "thinking"))

        light = np.maximum(power, _GRID)[..., None]
        colour = base + (core_c - base) * fresh[..., None]
        dot_rgb = canvas.plate_mid + (colour - canvas.plate_mid) * light

        energy = max(scope.voices[0].level, 0.55 if cur_state == "thinking" else 0.0)
        spin = (spin + dt * (65.0 + 270.0 * energy)) % 360.0

        label = status_txt or cur_state.capitalize()
        timer_str = f"{now - think_t0:.1f}s" if (cur_state == "thinking" and think_t0 is not None) else ""
        frame = _compose_frame(
            canvas, text_cache, dot_rgb, power, colour, base, core_c,
            energy, spin, now, label, timer_str, caption_txt, hover_stop,
        )
        photo.paste(Image.fromarray(frame, "RGB"))
        root.after(max(1, int(1000 / _FPS - (time.monotonic() - now) * 1000)), tick)

    tick()
    root.mainloop()


def start(show_hud: bool = True, show_pill: bool = True) -> None:
    """Open the HUD window (and the pill) in their own background thread."""
    threading.Thread(target=_run, args=(show_hud, show_pill), daemon=True, name="indicator").start()
