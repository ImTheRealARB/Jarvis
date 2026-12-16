"""
marking.py: the mark_screen tool. "Circle the Insert tab", "which buttons
do I need?", "show me the steps to add a table" put cyan marks on your
screen: a highlight box (or a ring), an arrow, or numbered steps. They stay
while Jarvis answers and fade when you click anywhere, or after 8 seconds.

How it works:
  1. Each target ("the Insert tab") is found the same way point_at finds
     one (pointing.find_in: the control list first, else a screenshot). All
     targets are looked for at the same time, in parallel threads, so three
     marks take about as long as one (~1-2 s, mostly the model's reply).
  2. A control from the list has a known box, so it gets a box. A spot
     found by sight has only a centre, so it gets a ring around it.
  3. pointer.show_marks draws them all in one see-through window
     (pictures from voice/marks.py). The tool returns at once, so Jarvis
     speaks while the marks are up.
  4. A small background thread watches for your next mouse press (the
     guide's low-level mouse hook) or 8 s, whichever comes first, then
     fades them out.
"""

import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from jarvis import stop
from jarvis.tools import pointing
from jarvis.tools.guiding import mouse_clicks
from jarvis.tools.schema import tool
from jarvis.voice import pointer
from jarvis.voice.marks import KINDS, Mark

MARK_SECONDS = 8.0  # the marks fade after this long if you don't click
MAX_MARKS = 6  # more than this is clutter, not help
SIGHT_HALF = 30  # half-size of the box assumed around a spot found by sight (a ring is drawn around it)


# --- pure helpers (tested in tests/test_marking.py) ---------------------------------
def parse_marks(raw) -> list[tuple[str, str, str]]:
    """
    The model's marks argument as (kind, target, label) triples, checked.
    A bad argument raises ValueError with a message the model can act on.
    """
    if not isinstance(raw, list) or not raw:
        raise ValueError("marks must be a non-empty list of {target, kind, label} objects")
    if len(raw) > MAX_MARKS:
        raise ValueError(f"at most {MAX_MARKS} marks at once; pick the ones that matter")
    specs = []
    for i, item in enumerate(raw, 1):
        if not isinstance(item, dict):
            raise ValueError(f"mark {i} must be an object like {{\"target\": \"the Save button\", \"kind\": \"highlight\"}}")
        target = str(item.get("target") or "").strip()
        kind = str(item.get("kind") or "highlight").strip().lower()
        label = str(item.get("label") or "").strip()
        if not target:
            raise ValueError(f"mark {i} has no target")
        if kind not in KINDS:
            raise ValueError(f"mark {i} has kind {kind!r}; use one of {', '.join(KINDS)}")
        specs.append((kind, target, pointing.short_label(label) if label else ""))
    return specs


def build_marks(specs: list[tuple[str, str, str]], found: list) -> tuple[list[Mark], list[str], list[str]]:
    """
    Marks for the targets that were found, numbering steps 1, 2, 3 in the
    order asked (a missing step is skipped, not left as a gap). Also returns
    what was marked (for the model) and the targets not found.
    """
    marks, marked, missing = [], [], []
    step = 0
    for (kind, target, label), spot in zip(specs, found, strict=True):
        if spot is None:
            missing.append(target)
            continue
        if spot.control is not None:
            box, exact = spot.control.box, True
        else:
            box, exact = (spot.x - SIGHT_HALF, spot.y - SIGHT_HALF, spot.x + SIGHT_HALF, spot.y + SIGHT_HALF), False
        number = None
        if kind == "step":
            step += 1
            number = step
        marks.append(Mark(kind, box, exact, label, number))
        prefix = f"step {number}: " if number else f"{kind}: "
        marked.append(prefix + spot.description)
    return marks, marked, missing


# --- fading them out ----------------------------------------------------------------
def _fade_later(token: int) -> None:
    """Background thread: wait for a mouse press, 8 s, or stop; then fade these marks."""
    deadline = time.monotonic() + MARK_SECONDS
    try:
        with mouse_clicks() as clicks:
            while time.monotonic() < deadline and not stop.requested():
                try:
                    kind, _ = clicks.get(timeout=0.05)
                except queue.Empty:
                    continue
                if kind == "down":  # fade as you press, not when you let go
                    break
    except OSError as e:
        # The hook couldn't start: say so, and still keep the 8 s promise.
        print(f"[marks] couldn't watch for clicks ({e}); fading after {MARK_SECONDS:.0f} s instead")
        time.sleep(max(0.0, deadline - time.monotonic()))
    finally:
        pointer.clear_marks(token)


# --- the tool ------------------------------------------------------------------------
def mark_screen(marks: list) -> str:
    specs = parse_marks(marks)
    started = time.monotonic()
    window = pointing.read_window()  # once for all targets: it is the same window
    # Look for every target at once: each search is mostly waiting for a model's reply.
    with ThreadPoolExecutor(max_workers=len(specs), thread_name_prefix="mark-find") as pool:
        found = list(pool.map(lambda target: pointing.find_in(window, target), [target for _, target, _ in specs]))
    mark_list, marked, missing = build_marks(specs, found)
    seconds = time.monotonic() - started
    if not mark_list:
        print(f"[marks] none found: {missing} ({seconds:.1f}s)")
        return "Couldn't find any of them on the screen: " + ", ".join(missing) + ". Tell the user plainly; don't guess."

    token = pointer.show_marks(mark_list)
    threading.Thread(target=_fade_later, args=(token,), daemon=True, name="marks-fade").start()
    print(f"[marks] {len(mark_list)} shown in {seconds:.1f}s: {marked}" + (f"; not found: {missing}" if missing else ""))
    reply = "Marked on the user's screen: " + "; ".join(marked) + ". They fade when the user clicks or after 8 s."
    if missing:
        reply += " Couldn't find: " + ", ".join(missing) + " (say so; don't guess where)."
    return reply + " Answer in a few words; never read out coordinates."


TOOLS = [
    (
        tool(
            "mark_screen",
            "Draw cyan marks on the user's screen: 'highlight' (a box or ring around it), 'arrow' "
            "(an arrow pointing at it) or 'step' (numbered 1, 2, 3 in the order given). Use it to "
            "show several things at once, an order of steps, or when the user says highlight, circle, "
            "mark or 'which ones'. For one thing ('where is X') use point_at. Call it straight away: "
            "it finds things itself, so never call look_at_screen first. The marks fade when the user "
            "clicks or after 8 seconds. It only draws; it never clicks.",
            {
                "marks": {
                    "type": "array",
                    "description": f"1 to {MAX_MARKS} things to mark, in order",
                    "items": {
                        "type": "object",
                        "properties": {
                            "target": {
                                "type": "string",
                                "description": "What to mark, in plain words, e.g. 'the Insert tab', 'Table button'",
                            },
                            "kind": {"type": "string", "enum": list(KINDS)},
                            "label": {
                                "type": "string",
                                "description": "Optional 1-4 words shown beside it, only when they add something "
                                               "the mark doesn't (e.g. 'type here', 'then this'). Never just the "
                                               "thing's own name: the user can already see it.",
                            },
                        },
                        "required": ["target", "kind"],
                    },
                },
            },
            ["marks"],
        ),
        mark_screen,
    ),
]
