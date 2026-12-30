"""
routine_tools.py: make a routine by voice, and hear which ones there are.

"Make a routine called work mode that opens VS Code and sets the volume to 20"
-> save_routine(name="work mode", steps=["open vs code", "volume 20"]).
Running one needs no tool: brain.py sees the name and runs the steps.

Why saving is guarded twice: a routine's steps later run as YOUR OWN words, so
text from a web page must never be able to plant one. brain.py only lets this
run when you said the word "routine" yourself, and approval.py asks you first
when Jarvis has read a page or an email in this conversation.
"""

from jarvis import routines
from jarvis.tools.schema import tool


def save_routine(name: str, steps: list[str]) -> str:
    """Add a routine, or replace the one with this name."""
    same = next((r for r in routines.load() if routines.tidy(r.name) == routines.tidy(name)), None)
    try:
        # A replaced routine keeps its id and its other phrases.
        saved = routines.save(name, steps, list(same.phrases) if same else None, same.id if same else None)
    except ValueError as e:  # worded for people: no steps, a phrase already taken...
        return f"Couldn't save it: {e}"
    return f"Saved. Say \"{saved.name}\" to run it: {', '.join(saved.steps)}."


def list_routines() -> str:
    names = [r.name for r in routines.load()]
    if not names:
        return "No routines yet. Say \"make a routine called work mode that opens Spotify\"."
    return f"Routines: {', '.join(names)}."


TOOLS = [
    (
        tool(
            "save_routine",
            "Save a routine: one phrase that runs several requests. Only when the user asks for a routine.",
            {
                "name": {"type": "string", "description": "What the user will say to run it"},
                "steps": {"type": "array", "items": {"type": "string"},
                          "description": "Short plain requests in order, e.g. 'open spotify', 'volume 20'"},
            },
            ["name", "steps"],
        ),
        save_routine,
    ),
]
# Reached by a fixed phrase only, so the model is not told about it.
EXTRA = {"list_routines": list_routines}
