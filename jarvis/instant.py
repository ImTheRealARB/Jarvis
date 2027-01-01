"""
instant.py: requests that never need the language model.

"Volume up", "pause", "next tab", "set a timer for 5 minutes" have exactly one
meaning, so asking a model to work that out costs 1-2 seconds for nothing.
This file recognises those requests by their wording and names the tool call
to make. brain.ask() then runs that call as if the model had asked for it
(the same path a spoken "yes" to a saved question takes), so Stop, the
take-over guard, the HUD and the conversation record all work unchanged.

Idea from Freefall's "instant commands" (walidboulanouar/freefall, MIT): its
"scroll down" runs in about 23 ms because no model is involved.

Rules that keep this safe:
  * The WHOLE request must match. "open notepad and write a poem" does not
    match "open <app>", so it goes to the model like before.
  * Only harmless, easy-to-undo actions are listed (volume, brightness, media
    keys, lock, timers, browser tab and zoom keys, opening an app, opening
    Instagram Reels, playing a YouTube video). Nothing that sends, deletes,
    pays or closes anything.
  * New phrases come from the timing log (python -m jarvis.timing): add one
    when real requests show the model being asked for a fixed-meaning job.
  * If the tool's result is not the expected success message, nothing is
    announced here: the result goes into the conversation and the model takes
    over, exactly like a failed quick command today.

This module is pure logic (no Windows calls), so tests can run it anywhere.
"""

import json
import re
from dataclasses import dataclass
from typing import Callable

from jarvis import info_phrases, window_phrases


# With JARVIS_DRY_RUN on, click, type_text and press_keys change nothing and
# return a line starting with this ("Dry run: would press ctrl+tab ...").
# It lives here because this file must recognise it and must not import the
# Windows tools; clicking.py and desktop.py import it from here.
DRY_RUN_PREFIX = "Dry run: "


@dataclass(frozen=True)
class Instant:
    """One matched request: which tool to call, with what, and what counts as success."""

    tool: str
    arguments: dict
    ok_prefixes: tuple[str, ...]  # a result starting with one of these means it worked
    say: Callable[[str], str] | None = None  # turns the result into the spoken line; None = say it as is

    def confirmation(self, result: str) -> str | None:
        """The line to say if the tool succeeded, else None (the model takes over)."""
        if result.startswith(DRY_RUN_PREFIX):
            return result  # a dry run says what it would have done, word for word
        if not result.startswith(self.ok_prefixes):
            return None
        return self.say(result) if self.say else result


@dataclass(frozen=True)
class _Checked(Instant):
    """An Instant whose success can't be read from the first word of the result."""

    worked: Callable[[str], bool] | None = None

    def confirmation(self, result: str) -> str | None:
        return self.say(result) if self.worked(result) else None


# --- small helpers --------------------------------------------------------------
# Whisper usually writes digits ("5 minutes") but sometimes words ("five minutes").
_WORDS = {
    "a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "fifteen": 15, "twenty": 20,
    "thirty": 30, "forty five": 45, "forty-five": 45, "sixty": 60,
}
_NUM = r"(\d+|" + "|".join(sorted(map(re.escape, _WORDS), key=len, reverse=True)) + r")"


def _number(token: str) -> int:
    return int(token) if token.isdigit() else _WORDS[token]


def _normalise(text: str) -> str:
    """Lower-case, drop punctuation and politeness so "Jarvis, volume up please." == "volume up"."""
    t = text.lower().strip()
    t = re.sub(r"[.!?,;:\"“”]", " ", t)
    t = re.sub(r"\b(hey |ok |okay )?jarvis\b", " ", t)
    t = re.sub(r"\b(could you|can you|would you|will you|please|just|for me|now)\b", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    # "Hey, go to Instagram": the "hey" is calling, not asking. "Actually changed
    # my mind, open Twitter and scroll" (2026-12-30) went to the model for its
    # first four words, and took 61 s on a bad connection.
    return _LEAD_IN.sub("", t).removesuffix(" instead")


# Words people say before the request itself. Only at the start, and only when a
# request follows (the \s+), so "never mind" on its own is left as it is.
_LEAD_IN = re.compile(
    r"^(?:(?:hey|um|uh|oh|so|no|wait|hold on|sorry|actually|never ?mind|scratch that|on second thoughts?"
    r"|(?:i |i've |i have )?changed my mind)\s+)+")


# --- the grammar -----------------------------------------------------------------
# Wording that is kept as plain tables is easy to extend: one line per phrase.
_STEP = 10  # "volume up" moves 10 points, like pressing the volume key five times


def _volume(level=None, change=None, mute=None) -> Instant:
    args = {k: v for k, v in (("level", level), ("change", change), ("mute", mute)) if v is not None}
    # "Volume is 30% on Speakers (Realtek)." -> "Volume is 30%."
    return Instant("set_volume", args, ("Volume is ",), lambda r: r.split(" on ")[0].rstrip(".") + ".")


def _brightness(level=None, change=None) -> Instant:
    args = {k: v for k, v in (("level", level), ("change", change)) if v is not None}
    return Instant("set_brightness", args, ("Laptop screen brightness is",),
                   lambda r: r.replace("Laptop screen brightness", "Brightness"))


def _media(action: str) -> Instant:
    return Instant("media", {"action": action}, ("Pressed ",), lambda r: "Done.")


def _scroll(direction: str, little: bool = False) -> Instant:
    args = {"direction": direction} | ({"little": True} if little else {})
    return Instant("scroll", args, ("Scrolled ",), lambda r: "Done.")


# get_time answers "Wednesday 30 December 2026, 04:24 PM IST (Asia/Kolkata)".
# Read out as it is, that is a lot of words for "what's the time".
def _trick(name: str) -> Instant:
    return Instant("orb_trick", {"trick": name}, ("Wheee", "Mind the", "Party mode", "And I am Jarvis", "Self destruct in", "The orb holds still"))


def _clock() -> Instant:
    return Instant("get_time", {}, _DAYS, lambda r: "It's " + r.split(", ")[1].split(" (")[0].rsplit(" ", 1)[0].lstrip("0") + ".")


def _date() -> Instant:
    return Instant("get_date", {}, _DAYS, lambda r: f"It's {r}.")


_DAYS = ("Monday ", "Tuesday ", "Wednesday ", "Thursday ", "Friday ", "Saturday ", "Sunday ")


def _keys(combo: str) -> Instant:
    return Instant("press_keys", {"keys": combo}, ("Pressed ",), lambda r: "Done.")


_TIME_LEFT = ("No timer", "1 ", "2 ", "3 ", "4 ", "5 ", "6 ", "7 ", "8 ", "9 ")  # "4 minutes 10 seconds left."
# How a window tool says it worked (tools/windows.py).
_WINDOW_OK = ("Moved ", "Maximised ", "Minimised ", "Restored ", "Switched to ", "Showing the desktop", "Brought back ")
# answer_now and convert_currency start their results with this, so an error can never pass for an answer.
ANSWER = "Answer: "
# App names as the Start menu has them, in lower case (desktop.py fills this in
# once it has read them). "Open <exactly one of these>" needs no guessing, so it
# may be any length, unlike the names the _OPEN pattern below accepts.
known_apps: set[str] = set()

# Exact phrases (after _normalise) -> the request they mean.
_EXACT: dict[str, Callable[[], Instant]] = {
    "volume up": lambda: _volume(change=_STEP),
    "turn the volume up": lambda: _volume(change=_STEP),
    "turn it up": lambda: _volume(change=_STEP),
    "louder": lambda: _volume(change=_STEP),
    "volume down": lambda: _volume(change=-_STEP),
    "turn the volume down": lambda: _volume(change=-_STEP),
    "turn it down": lambda: _volume(change=-_STEP),
    "quieter": lambda: _volume(change=-_STEP),
    "mute": lambda: _volume(mute=True),
    "unmute": lambda: _volume(mute=False),
    "brightness up": lambda: _brightness(change=_STEP),
    "brighter": lambda: _brightness(change=_STEP),
    "brightness down": lambda: _brightness(change=-_STEP),
    "dimmer": lambda: _brightness(change=-_STEP),
    "pause": lambda: _media("play_pause"),
    "play": lambda: _media("play_pause"),
    "resume": lambda: _media("play_pause"),
    "play pause": lambda: _media("play_pause"),
    "next": lambda: _media("next"),
    "next song": lambda: _media("next"),
    "next track": lambda: _media("next"),
    "skip": lambda: _media("next"),
    "skip this song": lambda: _media("next"),
    "previous": lambda: _media("previous"),
    "previous song": lambda: _media("previous"),
    "previous track": lambda: _media("previous"),
    "go back a song": lambda: _media("previous"),
    # Browser and window keys. Only ones that lose nothing if pressed by mistake.
    "next tab": lambda: _keys("ctrl+tab"),
    "previous tab": lambda: _keys("ctrl+shift+tab"),
    "new tab": lambda: _keys("ctrl+t"),
    "zoom in": lambda: _keys("ctrl+="),
    "zoom out": lambda: _keys("ctrl+-"),
    "refresh": lambda: _keys("f5"),
    "reload": lambda: _keys("f5"),
    "refresh the page": lambda: _keys("f5"),
    "reload the page": lambda: _keys("f5"),
    "scroll down": lambda: _scroll("down"),
    "page down": lambda: _scroll("down"),
    "scroll down a little": lambda: _scroll("down", little=True),
    "scroll down a bit": lambda: _scroll("down", little=True),
    "scroll up": lambda: _scroll("up"),
    "page up": lambda: _scroll("up"),
    "scroll up a little": lambda: _scroll("up", little=True),
    "scroll up a bit": lambda: _scroll("up", little=True),
    # The scrolling Jarvis itself started. When nothing scrolls the result is
    # another sentence, so the model takes over ("stop" may mean the music).
    "stop": lambda: Instant("stop_autoscroll", {}, ("Stopped scrolling",)),
    "stop scrolling": lambda: Instant("stop_autoscroll", {}, ("Stopped scrolling",)),
    # Questions the laptop answers by itself (2026-12-30). Read-only, and a
    # whole model call (about 1.5 s) saved each time.
    "what time is it": _clock,
    "what's the time": _clock,
    "what is the time": _clock,
    "what's the date": _date,
    "what is the date": _date,
    "what's today's date": _date,
    "what day is it": _date,
    "battery": lambda: Instant("battery", {}, ("Battery ",)),
    "how much battery": lambda: Instant("battery", {}, ("Battery ",)),
    "how much battery is left": lambda: Instant("battery", {}, ("Battery ",)),
    "battery level": lambda: Instant("battery", {}, ("Battery ",)),
    # What learn.py picked up from you by itself.
    "what have you learned": lambda: Instant("learned_shortcuts", {}, ("Learned", "Nothing learned", "Learning is off")),
    "what shortcuts have you learned": lambda: Instant("learned_shortcuts", {}, ("Learned", "Nothing learned", "Learning is off")),
    "what routines do i have": lambda: Instant("list_routines", {}, ("Routines: ", "No routines yet")),
    "my routines": lambda: Instant("list_routines", {}, ("Routines: ", "No routines yet")),
    "how long is left": lambda: Instant("time_left", {}, _TIME_LEFT),
    "how much time is left": lambda: Instant("time_left", {}, _TIME_LEFT),
    "how long is left on the timer": lambda: Instant("time_left", {}, _TIME_LEFT),
    "how much time is left on the timer": lambda: Instant("time_left", {}, _TIME_LEFT),
    "forget that shortcut": lambda: Instant("forget_shortcut", {}, ("Forgotten", "No learned shortcut")),
    "lock": lambda: Instant("lock_screen", {}, ("Locked",)),
    "lock the screen": lambda: Instant("lock_screen", {}, ("Locked",)),
    "lock my screen": lambda: Instant("lock_screen", {}, ("Locked",)),
    "lock the laptop": lambda: Instant("lock_screen", {}, ("Locked",)),
    "lock the computer": lambda: Instant("lock_screen", {}, ("Locked",)),
    "lock the pc": lambda: Instant("lock_screen", {}, ("Locked",)),
    # Surprises (tools/tricks.py). They only move the orb.
    "do a barrel roll": lambda: _trick("barrel_roll"),
    "barrel roll": lambda: _trick("barrel_roll"),
    "become a black hole": lambda: _trick("black_hole"),
    "party mode": lambda: _trick("party"),
    "let's party": lambda: _trick("party"),
    "i am iron man": lambda: _trick("iron_man"),
    "i'm iron man": lambda: _trick("iron_man"),
    "self destruct": lambda: _trick("self_destruct"),
}

_VOLUME_TO = re.compile(r"^(?:set |turn )?(?:the )?volume (?:to |at )?(\d{1,3})(?: ?%| percent)?$")
_BRIGHTNESS_TO = re.compile(r"^(?:set |turn )?(?:the )?brightness (?:to |at )?(\d{1,3})(?: ?%| percent)?$")
_TIMER = re.compile(rf"^(?:set |start )?(?:a |an )?timer (?:for |of )?{_NUM} (second|minute|hour)s?$")
_OPEN = re.compile(r"^(?:open|launch) (?:the )?([a-z0-9][a-z0-9 +#&'-]{0,30})$")

# Added 2026-12-17 from the log, not guessed: of 49 logged requests, 8 were
# Instagram Reels (mostly "and scroll for me"), each taking two model rounds
# and 5.2 s to the first word; 2 were "play X on YouTube" (one model round).
#   "open instagram reels on my brave browser and auto scroll" -> open + autoscroll
_REELS_URL = "https://www.instagram.com/reels/"
_REELS = re.compile(
    r"^(?:open|go to) (?:(?:instagram|insta|ig) )?reels"
    r"(?: (?:on|in) (?:my )?brave(?: browser)?)?"  # Brave is the default browser anyway
    r"( and (?:keep )?(?:auto ?)?scroll(?:ing)?)?$"  # group 1: also scroll through them
)
# "open twitter and scroll": added 2026-12-25 from the log (2.4 s through the
# model). Only feeds whose address is always the same.
_FEEDS = {"twitter": "https://x.com/home", "x": "https://x.com/home", "linkedin": "https://www.linkedin.com/feed/",
          "reddit": "https://www.reddit.com/", "instagram": "https://www.instagram.com/"}
# Names that mean a website to Jarvis, also when an app of that name is installed (see tags.mention).
SITES = frozenset(_FEEDS) | {"youtube", "gmail", "google"}
_FEED = re.compile(rf"^(?:open|go to) ({'|'.join(_FEEDS)}) and (?:keep )?(?:auto ?)?scroll(?:ing)?$")
#   "hey go to instagram": no "and scroll", just the page. "Go to" only, never
#   "open": "open instagram" may mean an installed app, which open_app finds.
_GOTO = re.compile(rf"^go to ({'|'.join(_FEEDS)}|youtube)$")
#   "play i wonder by kanye on youtube" / "go to youtube and play i wonder by kanye west"
_YOUTUBE = re.compile(r"^(?:(?:go to|open) youtube and )?play (.+?) on youtube$"
                      r"|^(?:go to|open) youtube and play (.+)$")
# "play X then pause it after a minute" is a plan, not a song name: the model handles it.
_YOUTUBE_NOT_A_QUERY = re.compile(r"\bthen\b")

# "open <something>" is only an app request when the something is a short name.
# These are words that mean it is NOT a plain app name; the model handles them.
_NOT_AN_APP = {"it", "that", "this", "them", "settings", "my settings", "jarvis settings",
               "a timer", "timer", "the app", "an app", "app", "website", "a website", "a new tab",
               "tab", "new tab"}
_JOINERS = re.compile(r"\b(and|then|to|in|on|for|with|from|about|so)\b")


# --- "again" and "a little more" (2026-12-25, idea from Freefall) ------------------
_AGAIN = {"again", "do it again", "do that again", "once more", "one more time", "same again"}
_LITTLE_MORE = {"a little more", "a little bit more", "a bit more", "little more", "slightly more"}
_LITTLE_STEP = 5  # half a normal step. Fixed, so saying it five times doesn't fade to nothing
_ZOOM = {"ctrl+=", "ctrl+-"}
_TABS = {"ctrl+tab", "ctrl+shift+tab"}
_PAGES = {"pagedown": "down", "pgdn": "down", "pageup": "up", "pgup": "up"}  # how the model scrolls a page


def _repeated(tool: str, args: dict, little: bool) -> Instant | None:
    """The same small adjustment once more, or None when this action isn't one."""
    if tool in ("set_volume", "set_brightness"):
        change = args.get("change")
        # "Volume to 30" or "mute" has no "more": the model works out what was meant.
        if not change or args.get("level") is not None or args.get("mute") is not None:
            return None
        if little:
            change = _LITTLE_STEP if change > 0 else -_LITTLE_STEP
        return (_volume if tool == "set_volume" else _brightness)(change=change)
    if tool == "scroll":
        return _scroll(args["direction"], little or args.get("little", False))
    if tool == "press_keys":
        combo = str(args.get("keys", "")).lower().replace(" ", "")
        if combo in _PAGES:
            return _scroll(_PAGES[combo], little)
        # One zoom step is already little. "A little more" of a tab means nothing.
        return _keys(combo) if combo in _ZOOM or (combo in _TABS and not little) else None
    if tool == "media" and args.get("action") in ("next", "previous") and not little:
        return _media(args["action"])
    return None


def repeat(text: str, earlier: list[dict], available: set[str] | frozenset[str] | dict) -> Instant | None:
    """
    "Again" / "a little more": your last request once more, if that request was
    exactly one small adjustment that worked. `earlier` is the conversation
    before this message. Read from there and not kept in a variable, so
    anything you asked in between makes it a question for the model again.
    """
    t = _normalise(text)
    if t not in _AGAIN and t not in _LITTLE_MORE:
        return None
    start = max((i for i, m in enumerate(earlier) if m["role"] == "user"), default=len(earlier))
    turn = earlier[start:]
    calls = [c["function"] for m in turn for c in m.get("tool_calls", ())]
    results = [m["content"] for m in turn if m["role"] == "tool"]
    if len(calls) != 1 or len(results) != 1:
        return None
    try:
        arguments = json.loads(calls[0]["arguments"] or "{}")
    except ValueError:  # the model sent something broken, so nothing was done either
        return None
    found = _repeated(calls[0]["name"], arguments, t in _LITTLE_MORE)
    if found is None or found.tool not in available:
        return None
    # A page the model scrolled reports "Pressed ...", the scroll tool "Scrolled ...".
    worked = results[0].startswith(("Pressed ", *found.ok_prefixes, DRY_RUN_PREFIX))
    return found if worked else None


def _plain_app(name: str) -> bool:
    """Is this short enough and plain enough to be just the name of an app?"""
    return name not in _NOT_AN_APP and not _JOINERS.search(name) and len(name.split()) <= 3


def _open_app(name: str) -> Instant:
    return Instant("open_app", {"name": name}, ("Opened ",),
                   lambda r: "Opened " + r.removeprefix("Opened ").split(";")[0] + ".")


def is_whole(text: str) -> bool:
    """
    Is this a fixed phrase that nothing can follow ("volume up", "next song")?
    The listener then stops waiting for more. "Open Spotify" is not one: "and
    play something" may still come.
    """
    return _normalise(text) in _EXACT


def commands(available: set[str] | frozenset[str] | dict) -> list[str]:
    """One phrase for each different thing the fixed phrases can do, for the command bar (suggest.py)."""
    first: dict[str, str] = {}
    for phrase, make in _EXACT.items():
        found = make()
        if found.tool in available and found.tool != "orb_trick":  # a surprise isn't offered
            first.setdefault(json.dumps([found.tool, found.arguments]), phrase)
    return [*first.values(), *(p for p in _MORE_COMMANDS if match(p, available) is not None)]


# Offered by the command bar, understood by the patterns and by window_phrases / info_phrases.
_MORE_COMMANDS = ("left half", "right half", "maximise", "minimise", "centre this window", "full height",
                  "show desktop", "bring my windows back", "weather", "weather tomorrow", "nifty", "sensex",
                  "timer for 5 minutes", "timer for 10 minutes", "timer for 25 minutes")


def match(text: str, available: set[str] | frozenset[str] | dict) -> Instant | None:
    """
    The Instant for this request, or None when the model should handle it.
    `available` is the tools that are actually switched on (Settings > Permissions
    can turn groups off); a match whose tool is missing returns None.
    """
    t = _normalise(text)
    if not t:
        return None

    found: Instant | None = None
    raw = " ".join(text.lower().split()).rstrip(".!?")
    if raw.startswith("open ") and raw[5:] in known_apps:
        found = _open_app(raw[5:])
    elif t in _EXACT:
        found = _EXACT[t]()
    elif m := _VOLUME_TO.match(t):
        found = _volume(level=min(100, int(m.group(1))))
    elif m := _BRIGHTNESS_TO.match(t):
        found = _brightness(level=min(100, int(m.group(1))))
    elif m := _TIMER.match(t):
        seconds = _number(m.group(1)) * {"second": 1, "minute": 60, "hour": 3600}[m.group(2)]
        found = Instant("set_timer", {"seconds": seconds}, ("Timer ",))
    elif m := _REELS.match(t):
        # Checked before _OPEN: "open reels" must not become an app called "reels".
        if m.group(1):  # "... and scroll": open_website starts the scrolling itself
            found = Instant("open_website", {"url": _REELS_URL, "keep_scrolling": True},
                            (f"Opened {_REELS_URL} in front. Scrolling",),
                            # The second one is the pace when the page can't be reached (desktop.open_website).
                            lambda r: "Opened Reels. " + ("Next one when each ends." if "when each one ends" in r
                                                          else r.split(" in front. ", 1)[1].split(" while ")[0] + "."))
        else:
            found = Instant("open_website", {"url": _REELS_URL}, (f"Opened {_REELS_URL};",),
                            lambda r: "Opened Reels.")
    elif m := _FEED.match(t):
        url, name = _FEEDS[m.group(1)], m.group(1).capitalize()
        found = Instant("open_website", {"url": url, "keep_scrolling": True}, (f"Opened {url} in front. Scrolling",),
                        lambda r: f"Opened {name}, and scrolling.")
    elif m := _GOTO.match(t):
        name = m.group(1)
        url = _FEEDS.get(name, "https://www.youtube.com/")
        found = Instant("open_website", {"url": url}, (f"Opened {url};",), lambda r: f"Opened {name.capitalize()}.")
    elif (m := _YOUTUBE.match(t)) and not _YOUTUBE_NOT_A_QUERY.search(query := (m.group(1) or m.group(2))):
        found = Instant("play_youtube", {"query": query}, ("Playing on YouTube: ",))
    elif (m := _OPEN.match(t)) and not re.search(r"\w\.\w", text) and _plain_app(m.group(1).strip()):  # "open github.com" is a website, not an app (checked before _normalise removes the dot)
        found = _open_app(m.group(1).strip())
    # After the phrases above, so an exact command always wins.
    elif window := window_phrases.match(t):
        found = Instant(*window, _WINDOW_OK)
    elif question := info_phrases.match(t):
        tool = question[0]
        found = Instant(*question, ("",), lambda r: info_phrases.say(tool, r))
        # These tools have no fixed first word, so info_phrases judges the whole result.
        if tool in available:
            return _Checked(found.tool, found.arguments, ("",), found.say, lambda r: info_phrases.worked(tool, r))
    else:
        # Imported here, not at the top: its patterns take about 40 ms to
        # prepare, which the start shouldn't wait for. main.py loads it right
        # after "ready".
        from jarvis import answers

        # From the text as it was: _normalise takes out the % and the decimal point.
        if answers.answer(text) is not None:
            found = Instant("answer_now", {"question": text}, (ANSWER,), lambda r: r.removeprefix(ANSWER))
        elif answers.needs_rates(text):
            found = Instant("convert_currency", {"question": text}, (ANSWER,), lambda r: r.removeprefix(ANSWER))

    if found is None or found.tool not in available:
        return None
    return found
