"""
narrate.py: lets a tool speak while it is still running.

Normally Jarvis speaks only what the model writes. The guide tool
(tools/guiding.py) is different: it runs for minutes, one step at a time,
and has to say "Click Insert, top left" after each of your clicks, long
before it hands a result back to the model.

So brain.ask() lends this module its sentence speaker for the length of
one request (`use(fn)` at the start, `use(None)` at the end), and a tool
calls `say(line)`. Why a separate module: tools can't import brain.py
(brain imports the tools, so that would be a circular import). Both sides
import this small module instead, the same trick stop.py uses.
"""

_speaker = None  # function(line) lent by brain.ask(); None outside a voice request


def use(speaker) -> None:
    """brain.ask() hands over its speaker here (and None when it finishes)."""
    global _speaker
    _speaker = speaker


def say(line: str) -> None:
    """Speak one line now. Without a speaker (text chat in chat.py) it is only printed."""
    print(f"[say] {line}")
    if _speaker is not None:
        _speaker(line)
