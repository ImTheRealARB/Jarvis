"""
tricks.py: the orb_trick tool, Jarvis's party pieces. Nothing but fun: it
moves the orb on the screen (voice/orb.py) and touches nothing else.

Said word for word ("do a barrel roll", "I am Iron Man") no model is asked:
see the phrases in instant.py. The command bar doesn't list them, because a
surprise you are told about is none.
"""

from jarvis.tools.schema import tool
from jarvis.voice import indicator

# What Jarvis says with each (the names are orb.TRICKS).
LINES = {"barrel_roll": "Wheee.", "black_hole": "Mind the event horizon.", "party": "Party mode.",
         "iron_man": "And I am Jarvis.", "self_destruct": "Self destruct in three, two, one."}


def orb_trick(trick: str) -> str:
    if trick not in LINES:
        return f"No such trick. There are: {', '.join(LINES)}."
    if not indicator.play(trick):
        return "The orb holds still: Animation effects are switched off in Windows' accessibility settings."
    return LINES[trick]


TOOLS = [
    (tool("orb_trick", "Let your orb on the screen do a trick, only when the user asks for something playful: a barrel roll, a black hole, "
          "a party, Iron Man or self destruct (a harmless animation).",
          {"trick": {"type": "string", "enum": list(LINES)}}, ["trick"]), orb_trick),
]
