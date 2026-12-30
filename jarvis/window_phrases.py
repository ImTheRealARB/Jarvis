"""
window_phrases.py: the sentences about windows that need no language model.

match() takes a request already cleaned up by instant._normalise (lower case,
no punctuation, no "please" or "jarvis") and names the tool to call, or
returns None so the model handles it.

Pure text matching: no Windows calls, and it must not import jarvis.instant
(instant imports this file, and two files that import each other can't load).

The rules that keep it safe:
  * the WHOLE sentence has to match;
  * nothing here closes a window;
  * when a sentence could mean something else, return None.
"""

import re

# "this window", "it", "this": all mean the window in front.
_THIS = r"(?:this window|the window|that window|the current window|current window|this app|this one|this|it|that|window)"
_SCREEN_END = r"(?: of (?:the |my )?screen)?"

# The places, longest first so "top left" wins over "top" and "left two thirds" over "left".
_POSITIONS = {
    "left two thirds": "left_two_thirds", "right two thirds": "right_two_thirds",
    "left third": "left_third", "middle third": "middle_third", "center third": "middle_third",
    "centre third": "middle_third", "right third": "right_third",
    "top left": "top_left", "upper left": "top_left", "top right": "top_right", "upper right": "top_right",
    "bottom left": "bottom_left", "lower left": "bottom_left", "bottom right": "bottom_right",
    "lower right": "bottom_right",
    "left": "left", "right": "right", "top": "top", "bottom": "bottom",
}
_POS = "|".join(sorted(_POSITIONS, key=len, reverse=True))
# "to the left", "on the right half of the screen", "in the top right corner", "left"
_PLACE = rf"(?:(?:to|on|in|into|onto) )?(?:the )?(?P<pos>{_POS})(?P<noun> half| side| hand side| corner)?{_SCREEN_END}"

_SNAP = re.compile(rf"^(?:snap|dock|tile) (?:{_THIS} )?{_PLACE}$")
# "move"/"put" must say WHAT, or "move left" (a cursor, a game) would snap a window.
_MOVE = re.compile(rf"^(?:move|put|send|push|throw|shift) {_THIS} {_PLACE}$")
# No verb at all: "left half", "top right corner", "left third".
_BARE = re.compile(rf"^(?:the )?(?P<pos>{_POS})(?P<noun> half| corner)?$")

_CENTRE = re.compile(
    rf"^(?:cent(?:er|re) {_THIS}|(?:move|put) {_THIS} (?:to|in|into) the (?:cent(?:er|re)|middle){_SCREEN_END})$")
_OTHER_SCREEN = re.compile(
    rf"^(?:move|send|put|throw|shift|push) (?:{_THIS} )?(?:over )?(?:to|on|onto) (?:the |my )?"
    r"(?:other|next|second) (?:screen|monitor|display)$")
_FULL_HEIGHT = re.compile(rf"^(?:(?:make )?(?:{_THIS} )?full height)$")

_ALL = r"(?:everything|all|all windows|all the windows|all my windows|all of my windows|every window)"
_SHOW_DESKTOP = re.compile(
    rf"^(?:minimi[sz]e {_ALL}|hide (?:everything|all windows|all the windows|all my windows)"
    r"|(?:show|show me|go to) (?:the |my )?desktop)$")
_BRING_BACK = re.compile(
    r"^(?:bring (?:them|everything|(?:my |the )?windows) back|bring back (?:everything|(?:my |the |all )?windows)"
    r"|restore (?:all |all the |all my |my |the )?windows|restore everything)$")
_UNDO = re.compile(
    r"^(?:(?:put|move) (?:it|that|this|the window|that window) back(?: where it was)?"
    r"|undo (?:that|the|the last) (?:move|snap))$")

# "maximise", "minimise this", "restore the window", "maximize spotify"
_SIZE = re.compile(r"^(?P<verb>maximi[sz]e|minimi[sz]e|restore)(?: (?P<what>.+))?$")

# "put brave on the left and spotify on the right"
_PAIR = re.compile(
    r"^(?:put|snap|move) (?P<a>.+?) (?:(?:to|on) )?(?:the )?(?P<side>left|right)(?: side| half)?"
    r" and (?P<b>.+?) (?:(?:to|on) )?(?:the )?(?P<other>left|right)(?: side| half)?$")
_SIDE_BY_SIDE = re.compile(r"^(?:(?:put|snap|show|place) )?(?P<a>.+?) and (?P<b>.+?) side by side$")
# "put brave on the left": one named app.
_NAMED = re.compile(rf"^(?:put|snap|move|dock) (?P<app>.+?) {_PLACE}$")

_SWITCH = re.compile(r"^(?:switch (?:over |back )?to (?P<a>.+)|bring (?P<b>.+?) (?:to the front|forward))$")

# Words that mean the sentence is NOT about an app's window: settings, media,
# devices, languages, pronouns and joining words. "switch to light mode",
# "switch to hindi" and "move to the next song" must reach the model.
_NOT_AN_APP = frozenset(
    """mode theme tab tabs account user song track video page next previous last other another first second
    language hindi english kannada tamil telugu malayalam marathi bengali punjabi gujarati urdu french spanish
    german japanese chinese korean arabic light dark night day wifi wi-fi bluetooth airplane aeroplane
    speaker speakers headphone headphones headset earbuds mic microphone camera audio sound output input device
    model voice desktop screen monitor display channel chat workspace branch keyboard layout profile
    performance battery saver power sleep silent mute incognito private full fullscreen split view list grid
    metric celsius fahrenheit playlist album station file line sheet slide cursor mouse pointer volume brightness
    text size font everything all window windows it this that them these those one a an the my your me
    and then to in on for with from of at into onto back left right top bottom up down""".split())


def _app(words: str | None) -> str | None:
    """A short app name ("brave", "vs code"), or None if these words aren't one."""
    if not words:
        return None
    name = words.strip().removeprefix("the ").removeprefix("my ").removesuffix(" window")
    parts = name.split()
    if not 1 <= len(parts) <= 3 or any(p in _NOT_AN_APP or not re.fullmatch(r"[a-z0-9][a-z0-9+#&'-]*", p) for p in parts):
        return None
    return name


def _arrange(where: str, **more: str) -> tuple[str, dict]:
    return "arrange_window", {"where": where, **more}


def match(t: str) -> tuple[str, dict] | None:
    """(tool name, arguments) for a window request, or None for everything else."""
    if _SHOW_DESKTOP.match(t):
        return "show_desktop", {}
    if _BRING_BACK.match(t):
        return "restore_windows", {}
    if _UNDO.match(t):
        return "undo_arrange", {}
    if _OTHER_SCREEN.match(t):
        return _arrange("next_screen")
    if _CENTRE.match(t):
        return _arrange("centre")
    if _FULL_HEIGHT.match(t):
        return _arrange("full_height")

    if m := _SIZE.match(t):
        verb = m["verb"]
        where = "restore" if verb == "restore" else ("maximise" if verb.startswith("max") else "minimise")
        what = m["what"]
        if what is None:  # a bare "restore" could mean a file or a tab
            return None if where == "restore" else _arrange(where)
        if re.fullmatch(_THIS, what):
            return _arrange(where)
        app = _app(what)
        # "restore <name>" is more often about data than a window, so the model decides.
        return _arrange(where, app=app) if app and where != "restore" else None

    for pattern in (_SNAP, _MOVE, _BARE):
        if m := pattern.match(t):
            where = _POSITIONS[m["pos"]]
            # "left" or "top" alone is too vague without a verb; "move this to the
            # top" may mean a list item, so top and bottom need "half" there.
            if pattern is _BARE and not (m["noun"] or " " in m["pos"]):
                return None
            if pattern is _MOVE and where in ("top", "bottom") and not m["noun"]:
                return None
            return _arrange(where)

    if m := _PAIR.match(t):
        a, b = _app(m["a"]), _app(m["b"])
        if a and b and m["side"] != m["other"]:
            return _arrange(m["side"], app=a, second_app=b)
        return None
    if m := _SIDE_BY_SIDE.match(t):
        a, b = _app(m["a"]), _app(m["b"])
        return _arrange("left", app=a, second_app=b) if a and b else None
    if (m := _NAMED.match(t)) and (app := _app(m["app"])):
        where = _POSITIONS[m["pos"]]
        if where in ("top", "bottom") and not m["noun"]:
            return None
        return _arrange(where, app=app)
    if (m := _SWITCH.match(t)) and (app := _app(m["a"] or m["b"])):
        return "switch_to", {"app": app}
    return None
