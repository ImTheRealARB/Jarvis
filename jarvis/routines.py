"""
routines.py: one phrase that does several things.

    "work mode"  ->  open vs code / open spotify / volume 20

A routine is a name, other phrases that also start it, and a list of steps.
Each step is an ordinary request in plain words, exactly what you would say to
Jarvis. That is the whole trick: there is no second language to learn, nothing
a routine can do that you could not ask for, and every safety rule (a yes
before sending, deleting or buying) works as it always does.

How it runs (brain.py): steps with one fixed meaning (instant.py) run at once
with no model call, one after another. If any step needs thinking, the whole
list goes to the model as one request.

Made in the Jarvis window (Routines), or by voice: "make a routine called work
mode that opens VS Code and sets the volume to 20" (tools/routine_tools.py).
Idea from Freefall's routines (walidboulanouar/freefall, MIT), which replays
recorded clicks; ours stores requests, so a moved button doesn't break it.

Kept in data/routines.json. Must not import jarvis.config (see history.py).
"""

import json
import os
import re
import threading
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

FILE = Path(__file__).resolve().parent.parent / "data" / "routines.json"
MAX_STEPS = 12

_lock = threading.Lock()
_cached: tuple[float, list] | None = None  # (the file's change time, what was in it)


@dataclass(frozen=True)
class Routine:
    name: str
    steps: tuple[str, ...]
    phrases: tuple[str, ...] = ()  # other ways to start it, besides its name
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])


def tidy(text: str) -> str:
    """How phrases are compared: lower case, no punctuation, no "Jarvis" and no "please"."""
    t = re.sub(r"[^\w\s'&+-]", " ", text.lower())
    t = re.sub(r"\b(hey|ok|okay)?\s*jarvis\b|\bplease\b", " ", t)
    return " ".join(t.split())


def load() -> list[Routine]:
    """Every routine. Read again only when the file changed (the window is another process and edits it)."""
    global _cached
    with _lock:
        try:
            changed = FILE.stat().st_mtime
        except FileNotFoundError:
            return []
        if _cached is None or _cached[0] != changed:
            raw = json.loads(FILE.read_text(encoding="utf-8"))
            _cached = (changed, [Routine(r["name"], tuple(r["steps"]), tuple(r.get("phrases", ())), r["id"]) for r in raw])
        return list(_cached[1])


def _store(routines: list[Routine]) -> None:
    global _cached
    with _lock:
        FILE.parent.mkdir(parents=True, exist_ok=True)
        tmp = FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps([asdict(r) for r in routines], indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, FILE)
        _cached = None


def save(name: str, steps: list[str], phrases: list[str] | None = None, id: str | None = None) -> Routine:
    """
    Add a routine, or change the one with this id. Raises ValueError with a
    message for people when it can't work: no name, no steps, or a phrase that
    another routine already answers to.
    """
    name = " ".join(name.split())
    steps = [" ".join(s.split()) for s in steps if s.strip()]
    phrases = [" ".join(p.split()) for p in (phrases or []) if tidy(p)]
    if not tidy(name):
        raise ValueError("Give the routine a name.")
    if not steps:
        raise ValueError("A routine needs at least one step.")
    if len(steps) > MAX_STEPS:
        raise ValueError(f"A routine can have at most {MAX_STEPS} steps.")
    routine = Routine(name, tuple(steps), tuple(phrases), id or uuid.uuid4().hex[:12])
    others = [r for r in load() if r.id != routine.id]
    mine = {tidy(p) for p in (name, *phrases)}
    for other in others:
        if taken := mine & {tidy(p) for p in (other.name, *other.phrases)}:
            raise ValueError(f"\"{min(taken)}\" already starts {other.name}.")
    if any(tidy(s) in mine for s in steps):
        raise ValueError("A routine can't be one of its own steps.")
    _store([*others, routine])
    return routine


def remove(id: str) -> None:
    _store([r for r in load() if r.id != id])


# "Work mode", "start work mode", "run my work mode routine"
_STARTERS = re.compile(r"^(?:(?:start|run|do|begin|activate|turn on|switch to) )?(?:my |the )?(.+?)(?: routine)?$")


def match(text: str) -> Routine | None:
    """The routine this request starts, or None. The whole request must be its name or one of its phrases."""
    said = tidy(text)
    if not said:
        return None
    bare = _STARTERS.match(said).group(1)
    try:
        known = load()
    except (ValueError, KeyError, TypeError) as e:
        # A damaged file must not take every other request down with it. The
        # Routines page says what is wrong; the file itself is left as it is.
        print(f"[routines] can't read {FILE.name}: {type(e).__name__}: {e}")
        return None
    for routine in known:
        names = {tidy(p) for p in (routine.name, *routine.phrases)}
        if said in names or bare in names:
            return routine
    return None
