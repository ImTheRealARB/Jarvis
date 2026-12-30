"""
pointing.py: the point_at tool. "Where's the save button?" makes a blue
cursor fly to it (jarvis/voice/pointer.py) while Jarvis answers.

How it finds the thing, cheapest first:
  1. The control list (jarvis/tools/uia.py): every button, tab, link and
     text box in the window in front, with its exact box, read in ~0.1 s.
     The brain's own text model reads that numbered list and replies with
     one number (~1 s, no image). The pointer goes to that control's centre.
  2. If the list is empty (some apps describe nothing, and windows run as
     administrator refuse to) or nothing on it matches, a screenshot of the
     front monitor goes to the image model (config.POINT_MODEL) with a
     light grid drawn on it, labelled every 100 pixels. The model answers
     with pixel coordinates in that image, which are scaled back to screen
     pixels. The grid gives it rulers to read, so its numbers land closer.

Idea credit: answering in the screenshot's own pixel coordinates comes
from Clicky by Farza (MIT, https://github.com/farzaa/clicky). The prompts
and code here are written for Jarvis.
"""

import base64
import io
import re
import time
import uuid
from dataclasses import dataclass

from _ctypes import COMError
from PIL import Image, ImageDraw, ImageFont, ImageGrab

from jarvis import config, llm, privacy, stop
from jarvis.tools import uia
from jarvis.tools.schema import tool
from jarvis.tools.screen import front_monitor_box
from jarvis.voice import pointer

_SESSION = str(uuid.uuid4())  # OpenCode Go rejects requests without a session header
_SIGHT_SIDE = 1280  # longest side of the screenshot sent: image models place points best near this size
_GRID = 100  # grid spacing in the sent image's pixels
_LABEL_CHARS = 28


# --- pure helpers (tested in tests/test_pointing.py) --------------------------
def parse_choice(reply: str, count: int) -> int | None:
    """The control number in the text model's reply: 1..count, or None for 0 ('none of them')."""
    match = re.search(r"-?\d+", reply or "")
    if match is None:
        raise RuntimeError(f"the model didn't answer with a number: {reply!r}")
    number = int(match.group())
    if number == 0:
        return None
    if not 1 <= number <= count:
        raise RuntimeError(f"the model picked control {number}, but the list has {count}")
    return number


def parse_point(reply: str) -> tuple[float, float] | None:
    """(x, y) from the image model's JSON reply, or None when it says it isn't visible."""
    data = llm.json_with(reply, "x")
    if data is None:
        raise RuntimeError(f"the image model didn't answer with coordinates: {reply!r}")
    x, y = data["x"], data.get("y")
    if x is None and y is None:
        return None
    if not isinstance(x, (int, float)) or not isinstance(y, (int, float)):
        raise RuntimeError(f"the image model gave unusable coordinates: {reply!r}")
    return float(x), float(y)


def image_to_screen(x: float, y: float, image_size: tuple[int, int], monitor: tuple[int, int, int, int]) -> tuple[int, int]:
    """A point in the (shrunk) screenshot to a real screen pixel, kept on that monitor."""
    left, top, right, bottom = monitor
    width, height = image_size
    sx = left + x * (right - left) / width
    sy = top + y * (bottom - top) / height
    return round(min(max(sx, left), right - 1)), round(min(max(sy, top), bottom - 1))


def short_label(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    return text if len(text) <= _LABEL_CHARS else text[: _LABEL_CHARS - 3].rstrip() + "..."


def draw_grid(image: Image.Image) -> Image.Image:
    """Faint lines every 100 px, numbered along the top and the left edge."""
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    font = ImageFont.truetype("seguisb.ttf", 11)
    width, height = image.size
    for x in range(_GRID, width, _GRID):
        draw.line((x, 0, x, height), fill=(255, 0, 170, 90), width=1)
        draw.rectangle((x + 1, 0, x + 26, 13), fill=(0, 0, 0, 170))
        draw.text((x + 3, 0), str(x), font=font, fill=(255, 255, 255, 255))
    for y in range(_GRID, height, _GRID):
        draw.line((0, y, width, y), fill=(255, 0, 170, 90), width=1)
        draw.rectangle((0, y + 1, 25, y + 14), fill=(0, 0, 0, 170))
        draw.text((2, y + 1), str(y), font=font, fill=(255, 255, 255, 255))
    return Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB")


# --- the two ways of finding it ----------------------------------------------
def _pick(target: str, window: uia.Window) -> uia.Control | None:
    """Which control on the list the user means: the one with exactly that name, else the brain's text model says."""
    # No need to ask when one control is called just that. The question took over
    # a second of a click (2026-12-31, "Audio is muted" on Instagram).
    named = [c for c in window.controls if c.name.strip().casefold() == target.strip().casefold()]
    if len(named) == 1:
        return named[0]
    prompt = (
        "Which on-screen control does the user mean? Reply with only its number, "
        "or 0 if none of them is it.\n"
        f"The user means: {target}\n"
        f"Window: {window.title}\n"
        f"Controls (number. name [kind] where in the window):\n{uia.format_list(window)}"
    )
    # Same reasoning setting as the brain, so a model that needs it still works;
    # 300 tokens leaves room for any thinking before the number.
    extra = {"reasoning_effort": config.REASONING_EFFORT} if config.REASONING_EFFORT else {}
    reply = llm.complete(
        _SESSION,
        model=config.JARVIS_MODEL,
        max_tokens=300,
        messages=[{"role": "user", "content": prompt}],
        **extra,
    )
    number = parse_choice(reply, len(window.controls))
    return None if number is None else window.controls[number - 1]


def find_by_sight(target: str) -> tuple[int, int] | None:
    """Ask the image model where it is on a gridded screenshot of the front monitor."""
    monitor = front_monitor_box()
    # The pointer and HUD are hidden from this, and password managers are black (privacy.py).
    image = privacy.hide(ImageGrab.grab(bbox=monitor, all_screens=True), monitor[:2])
    image.thumbnail((_SIGHT_SIDE, _SIGHT_SIDE), Image.Resampling.LANCZOS)
    width, height = image.size
    buffer = io.BytesIO()
    draw_grid(image).save(buffer, "JPEG", quality=85, subsampling=0)
    picture = base64.b64encode(buffer.getvalue()).decode()
    reply = llm.complete(
        _SESSION,
        model=config.POINT_MODEL,  # placing a point, not describing: see config.POINT_MODEL
        # The model thinks before it answers (~60-100 hidden tokens), and that
        # counts against this cap: 100 once left no room for the answer.
        max_tokens=1000,
        # Same reasoning level as the brain, so the thinking stays short.
        **({"reasoning_effort": config.REASONING_EFFORT} if config.REASONING_EFFORT else {}),
        messages=[{
            "role": "user",
            "content": [
                {"type": "text", "text": (
                    f"This screenshot of a Windows screen is {width} x {height} pixels. Faint lines are drawn "
                    f"every {_GRID} pixels, labelled with their x along the top and their y down the left. "
                    f"Find: {target}\n"
                    'Reply with only JSON: {"x": X, "y": Y}, the centre of it in this image\'s pixels, '
                    'or {"x": null, "y": null} if it is not visible.'
                )},
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + picture}},
            ],
        }],
    )
    found = parse_point(reply)
    return None if found is None else image_to_screen(*found, (width, height), monitor)


# --- finding it, for point_at here and click in clicking.py --------------------
@dataclass
class Found:
    x: int
    y: int
    label: str  # short text for the cursor's bubble
    description: str  # for the model: what it is and where
    control: uia.Control | None  # None when found by sight (no control to act on)
    hwnd: int = 0  # the window the control is in (0 when found by sight)


def found_control(control: uia.Control, window: uia.Window) -> Found:
    """A control from the window's list, as a Found."""
    x, y = control.centre
    return Found(x, y, short_label(control.name),
                 f"'{control.name}' ({control.kind}), {uia.where((x, y), window.box)} of '{window.title}'", control, window.hwnd)


def read_window() -> uia.Window | None:
    """The front window's control list, or None when that window can't be read."""
    try:
        return uia.read_front_window()
    except (COMError, OSError, RuntimeError, TimeoutError) as e:
        # Expected for some windows (admin apps refuse UIA): say so, then look instead.
        print(f"[point] couldn't read the window's controls ({e}); looking at the screen instead")
        return None


def find(target: str) -> Found | None:
    """Where `target` is on screen: the control list first, then the screenshot. None = not there."""
    return find_in(read_window(), target)


def find_in(window: uia.Window | None, target: str) -> Found | None:
    """find(), with the control list already read (mark_screen reads it once for all its targets)."""
    control = _pick(target, window) if window and window.controls else None
    if control is not None:
        return found_control(control, window)
    if stop.requested():  # nobody is waiting for the answer any more: skip the screenshot and its model call
        return None
    spot = find_by_sight(target)
    if spot is None:
        return None
    return Found(*spot, short_label(target), f"'{target}', found by looking at the screen", None)


# --- the tool ----------------------------------------------------------------
def point_at(target: str) -> str:
    started = time.monotonic()
    found = find(target)
    if found is None:
        print(f"[point] {target!r}: not found ({time.monotonic() - started:.1f}s)")
        return f"Couldn't find '{target}' on the screen. Tell the user plainly; don't guess where it is."
    pointer.point(found.x, found.y, found.label)
    print(f"[point] {target!r} -> {found.description} at ({found.x}, {found.y}) in {time.monotonic() - started:.1f}s")
    return (
        f"The blue cursor is now on {found.description}. Answer in a few words "
        "(like 'Top left, there.'); never read out coordinates."
    )


TOOLS = [
    (
        tool(
            "point_at",
            "Show the user where something is on their screen: a blue cursor flies to it and stays "
            "while you answer. Use it for 'where is...', 'show me...', 'point to...', 'which one is...'. "
            "Call it straight away: it reads the screen itself, so never call look_at_screen first. "
            "It only points; it never clicks.",
            {
                "target": {
                    "type": "string",
                    "description": "What to find, in plain words, e.g. 'the Save button', 'Insert tab', 'the search box'",
                },
            },
            ["target"],
        ),
        point_at,
    ),
]
