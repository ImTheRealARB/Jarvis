"""
indicator.py: Jarvis's on-screen HUD capsule, the idle pill and the typed-input box.

The HUD (Amber hand design, 2026-12-10; colours in style.py):
- A 440 px ink capsule above the taskbar while Jarvis is busy: one live
  waveform line (white = your voice, amber = Jarvis) and at most two lines
  of text that say the one thing that matters in that state (see layout_text).
- Drawn with Pillow: the capsule, Stop button and text are drawn once and
  cached; each frame redraws only the line, then shows it via
  ImageTk.PhotoImage on a borderless tkinter window with colour-key
  transparency (#010203).
- Hidden from screenshots (WDA_EXCLUDEFROMCAPTURE) and non-activating
  (WS_EX_NOACTIVATE), so it never steals focus or photobombs look_at_screen.
- Interactive: click the round Stop button to halt Jarvis, drag anywhere else
  to reposition, double-click to re-center above the active monitor's taskbar.

The pill: while Jarvis is idle (and the HUD is hidden) a small capsule sits
near the taskbar. Click its mic to talk (or to stop Jarvis if it is busy),
its keyboard to type a request; right-click it for Settings; drag its grip
(or anywhere that is not a button) to move it. Its position is saved in data/pill.json.
It lives in this same window thread as a second (Toplevel) window.

The text box (phase 7): the keyboard button opens a one-line box just above
the pill. Unlike the pill and the HUD it must take keyboard focus (you type
into it), so it is a normal activating window; it is still hidden from
screenshots. Enter sends, Esc or clicking elsewhere closes it. The talk
hotkey keeps meaning voice: if a voice request starts, the box closes.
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


# --- mic loudness -> 0..1 -----------------------------------------------
# _AutoLevel comes from the port of Hex's "dot scope"
# (github.com/anomalyco/hex, src/rune_hud/dot_scope/scope.rs, MIT licence,
# Copyright (c) 2026 Christopher Langton; the licence allows copying with this
# notice). The rest of that port (the dot grid) was replaced on 2026-12-10.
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
# One live element (a single waveform line) and at most two lines of text.
# The line's colour and motion carry the state; the text carries the content:
#   listening  white line driven by your mic       "Listening..."
#   thinking   an amber bump travels the line       "Searching Google  1.4s" / "You: ..."
#   speaking   amber line driven by Jarvis's audio  the sentence being spoken
#   error      flat red line                        the reason
#   stopped    flat grey line                       "Stopped"
# Colours come from style.py, shared with the pill, pointer and marks.
#
# Why it is drawn the way it is: the HUD window uses colour-key transparency
# (every pixel is either fully drawn or fully see-through), so there is no
# soft shadow or blur at the edge. A dark capsule hides that limit well.
# It used to compose a 640x126 numpy dot grid every frame (about 7.5 ms, 30%
# of a core at 40 FPS, measured in AUDIT.md); now the static parts are drawn
# once and cached, and each frame only redraws one small line.

_CW, _CH = 440, 88          # window size; the capsule sits at its bottom edge
_H1, _H2 = 64, 86           # capsule height with one line of text, with two
_KEY = (1, 2, 3)            # colour Windows makes transparent outside the capsule
_WAVE_X, _WAVE_W, _WAVE_H = 18, 96, 32   # where the line lives inside the capsule
_WAVE_POINTS = 48
_TEXT_X = _WAVE_X + _WAVE_W + 14
_STOP_R = 17                # the round stop button's radius
_STOP_CX = _CW - 12 - _STOP_R
_TEXT_W = _STOP_CX - _STOP_R - 12 - _TEXT_X  # 254 px of text per line
_LINE_H = 20                # px between text baselines
_FPS = 40
_SS = 3                     # supersampling for the static parts (draw 3x, shrink)

_STATE_COLOURS = {
    "listening": style.YOU,
    "thinking": style.AMBER,
    "speaking": style.AMBER,
    "error": style.RED,
    "stopped": style.GREY,
}
_BUSY = ("listening", "thinking", "speaking")  # the states that show a Stop button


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


class _Wave:
    """
    The HUD's one live element: a line of _WAVE_POINTS points whose height
    follows a smoothed loudness (your mic while listening, Jarvis's audio
    while speaking), or a bump that travels along it while thinking.
    """

    def __init__(self) -> None:
        self.level = 0.0   # smoothed loudness, 0..1
        self.phase = 0.0   # how far the ripples have travelled
        self.time = 0.0

    def advance(self, dt: float, level: float, hud_state: str) -> None:
        # Rise fast, fall slowly, so the line doesn't flicker between syllables.
        tau = 0.035 if level > self.level else 0.12
        self.level += (level - self.level) * (1 - math.exp(-dt / tau))
        self.phase = (self.phase + dt * (9.0 if hud_state == "speaking" else 12.0)) % TAU
        self.time += dt

    def offsets(self, hud_state: str) -> list[float]:
        """Vertical offset (px, + is down) of each point from the line's middle."""
        out = []
        for i in range(_WAVE_POINTS):
            u = i / (_WAVE_POINTS - 1)
            taper = math.sin(math.pi * u)  # both ends stay pinned to the middle
            if hud_state in ("listening", "speaking"):
                amp = self.level * 12.0
                y = (math.sin(u * 18 + self.phase) + 0.25 * math.sin(u * 41 - self.phase * 0.8)) * amp * taper
            elif hud_state == "thinking":
                pos = (self.time * 0.6) % 1.4 - 0.2  # the bump enters left and leaves right
                y = -math.exp(-((u - pos) ** 2) / 0.006) * 7.0
            else:
                y = 0.0  # error / stopped: a flat line
            out.append(y)
        return out


class _Renderer:
    """
    Builds HUD frames. The capsule, the Stop button and the text are drawn
    once (supersampled for smooth edges) and cached; a frame is a copy of
    that plus the freshly drawn wave line.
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

    def frame(self, hud_state: str, colour: tuple[int, int, int], offsets: list[float],
              lines: list[list[Span]], hover_stop: bool) -> Image.Image:
        """One RGB frame, _KEY outside the capsule."""
        height = self.capsule_height(lines)
        top = _CH - height
        out = self._back(height, hud_state in _BUSY, hover_stop).copy()
        # Text, vertically centred in the capsule (17 px is about one line's ink height).
        text = self._text(lines)
        block_h = _LINE_H * (len(lines) - 1) + 17
        out.paste(text, (_TEXT_X, top + (height - block_h) // 2 - 2), text)
        # The wave: drawn at 2x on a small transparent strip, shrunk, pasted.
        k = 2
        strip = Image.new("RGBA", (_WAVE_W * k, _WAVE_H * k), (0, 0, 0, 0))
        mid = _WAVE_H * k / 2
        step = (_WAVE_W - 4) * k / (_WAVE_POINTS - 1)
        points = [(2 * k + i * step, mid + y * k) for i, y in enumerate(offsets)]
        ImageDraw.Draw(strip).line(points, fill=colour + (255,), width=2 * k, joint="curve")
        strip = strip.reduce(k)
        out.paste(strip, (_WAVE_X, top + (height - _WAVE_H) // 2), strip)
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
    wave = _Wave()
    for _ in range(18):
        wave.advance(0.03, level, hud_state)
    timer = "1.4s" if hud_state == "thinking" else ""
    lines = layout_text(hud_state, status or "", caption, timer)
    rgb = _Renderer().frame(hud_state, _STATE_COLOURS.get(hud_state, style.YOU), wave.offsets(hud_state),
                            lines, hover_stop)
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
# keyboard, then the mic as the main control. The gear moved to right-click
# (and stays in the tray menu): settings is opened rarely, talking constantly.
_PW, _PH = 100, 34         # pill size in pixels
_GRIP_X = 13               # centre of the 2x3 grip dots (the drag area)
_MIC_X = _PW - 20          # centre of the mic button
_KEYS_X = _PW - 51         # centre of the keyboard (type) button
_BOX_W, _BOX_H = 380, 40   # the text box opened by the keyboard button
_PILL_POS = Path(__file__).resolve().parents[2] / "data" / "pill.json"


def _render_pill(hover: str | None) -> Image.Image:
    """
    Draw the pill at 3x size and shrink it, for smooth (anti-aliased) edges.
    hover: "mic", "keys" or None, for which button lights up under the mouse.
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

    renderer = _Renderer()
    photo = ImageTk.PhotoImage(Image.new("RGB", (_CW, _CH), _KEY))
    label_w = tk.Label(root, image=photo, bd=0, bg=key)
    label_w.pack()

    wave, auto = _Wave(), _AutoLevel()
    colour = style.YOU            # the line's colour, eased toward the state's colour
    alpha = 0.0
    last = time.monotonic()
    was_active = False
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
        pill_images = {hover: ImageTk.PhotoImage(_render_pill(hover)) for hover in (None, "mic", "keys")}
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
        # Colours from style.py, written as "#rrggbb" because tkinter wants text.
        # The 1 px frame is dim amber: "Jarvis is waiting for you to type".
        box.configure(bg=style.to_hex(style.AMBER_DIM))
        box_entry = tk.Entry(
            box, font=("Segoe UI", 12), bd=0, relief="flat", bg=style.to_hex(style.INK), fg=style.to_hex(style.TEXT),
            insertbackground=style.to_hex(style.AMBER), selectbackground=style.to_hex(style.AMBER_DIM),
            selectforeground=style.to_hex(style.TEXT), highlightthickness=0,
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
            """Which pill button is under the mouse: "mic", "keys" or None (the drag area)."""
            if math.hypot(px - _MIC_X, py - _PH / 2) <= 15:
                return "mic"
            if math.hypot(px - _KEYS_X, py - _PH / 2) <= 14:
                return "keys"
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

        # Right-click: the rarely used things (they used to be a gear button on the pill).
        def _open_settings() -> None:
            from jarvis.settings.launch import open_settings  # here, so the HUD loads without it

            threading.Thread(target=open_settings, daemon=True, name="pill-settings").start()

        pill_menu = tk.Menu(pill, tearoff=0)
        pill_menu.add_command(label="Settings...", command=_open_settings)
        pill_label.bind("<Button-3>", lambda e: pill_menu.tk_popup(e.x_root, e.y_root))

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
        nonlocal colour, alpha, last, was_active, anchor_x, anchor_y, wave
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
            wave = _Wave()  # start flat next time
            root.after(100, tick)
            return
        root.attributes("-alpha", alpha)

        # Ease the line's colour toward the state's colour over about 0.2 s.
        target = _STATE_COLOURS.get(cur_state, style.YOU)
        k = min(1.0, dt / 0.20)
        colour = tuple(round(c + (t - c) * k) for c, t in zip(colour, target))

        if cur_state == "listening":
            level = auto.step(20 * math.log10(max(mic_rms, 1e-6)), dt)
        elif cur_state == "speaking":
            level = _speech_level()
        else:
            level = 0.0
        wave.advance(dt, level, cur_state)

        timer = f"{now - think_t0:.1f}s" if (cur_state == "thinking" and think_t0 is not None) else ""
        lines = layout_text(cur_state, status_txt, caption_txt, timer, _speech_progress())
        shown.update(lines=lines, state=cur_state)
        photo.paste(renderer.frame(cur_state, colour, wave.offsets(cur_state), lines, hover_stop))
        root.after(max(1, int(1000 / _FPS - (time.monotonic() - now) * 1000)), tick)

    tick()
    root.mainloop()


def start(show_hud: bool = True, show_pill: bool = True) -> None:
    """Open the HUD window (and the pill) in their own background thread."""
    threading.Thread(target=_run, args=(show_hud, show_pill), daemon=True, name="indicator").start()
