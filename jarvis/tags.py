"""
tags.py: which app a request is about.

You can point Jarvis at an app in two ways:
  * a TAG, typed: "@Spotify create a playlist". The command bar offers the apps
    while you type the name, and shows the finished tag with the app's icon.
  * a MENTION, spoken or typed: "Spotify, create a playlist", "in Spotify,
    create a playlist", "create a playlist in Spotify".

A tag can only mean the app. A mention is ordinary speech, and many apps are
called after ordinary words (Word, Paint, Photos, Clock), so it counts only in
the few places where an app's name is clearly meant, and never in "not in Spotify".

What Jarvis does with it is in brain.py: it brings the app to the front BEFORE
asking the model, so the model's first look already shows that app's buttons.
Without it the model has to spend one round (1 to 2 s) on getting there.

Pure text matching: no Windows calls, and quick enough to run on every key.
"""

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Tag:
    start: int  # where the @ is in the text...
    end: int    # ...and where the name ends
    name: str   # the app as Windows writes it: "Spotify"


@dataclass(frozen=True)
class Mention:
    name: str
    sure: bool  # True: the request is addressed to the app ("Spotify, ..."), so open it if it is closed


_AT = re.compile(r"(?<!\S)@")  # only at the start of a word: "me@gmail.com" is no tag


def _name_at(low: str, start: int, apps: dict[str, str]) -> str | None:
    """The longest app name that starts here and ends where a word ends ("notepad++" before "notepad")."""
    best = ""
    for name in apps:
        if len(name) > len(best) and low.startswith(name, start):
            after = low[start + len(name):start + len(name) + 1]
            if not (after.isalnum() or after == "_"):
                best = name
    return best or None


def find(text: str, apps: dict[str, str]) -> tuple[Tag, ...]:
    """Every finished tag in the text. `apps`: {lower-case name: name as Windows shows it}."""
    if "@" not in text:
        return ()
    low, found = text.lower(), []
    for at in _AT.finditer(text):
        if (name := _name_at(low, at.end(), apps)) is not None:
            found.append(Tag(at.start(), at.end() + len(name), apps[name]))
    return tuple(found)


def being_typed(text: str, caret: int, apps: dict[str, str]) -> tuple[int, str] | None:
    """
    The tag you are in the middle of typing: (where its @ is, the letters after
    it so far). None when the caret isn't in one, or it is finished.
    """
    starts = [m.start() for m in _AT.finditer(text, 0, caret)]
    if not starts:
        return None
    start = starts[-1]
    if any(t.start == start and caret > t.end for t in find(text, apps)):
        return None  # you are past it, typing the request itself
    typed = text[start + 1:caret]
    return None if typed.startswith(" ") else (start, typed)


def without_marks(text: str, tags: tuple[Tag, ...]) -> str:
    """The request as a plain sentence: "put @Brave on the left" -> "put Brave on the left"."""
    for tag in reversed(tags):  # from the end, so the earlier positions stay right
        text = text[:tag.start] + tag.name + text[tag.end:]
    return " ".join(text.split())


# --- mentions: an app named in ordinary words ------------------------------------------
_CALLING = re.compile(r"^\s*(?:(?:hey|ok|okay|hi)[\s,]+)?(?:jarvis\b[\s,.!]*)?(?:(?:please|now|so)\b[\s,]*)?", re.I)
# "Not in Spotify", "anything but Word": the name is there, the wish is the opposite.
_NOT = re.compile(r"\b(?:not|don'?t|do not|never|without|instead of|except|anything but|rather than)\b", re.I)
_QUESTION = re.compile(r"^(?:what|how|why|who|when|where|which|is|are|was|does|do|did|can|could|should|would|will|explain|tell me)\b", re.I)
_IN = r"(?:in|on|using|inside)"
_IN_FIRST = re.compile(rf"{_IN}\s+(?:the\s+|my\s+)?", re.I)
# Without the comma ("Spotify create a playlist") the next word must be something
# to DO, or "Word count of this page" and "Weather in London" would open an app.
_DO = frozenset(
    "add archive call change clear close copy create delete download draw edit export find go import insert join "
    "make message mute open paste pause play post read rename reply resume run save search select send share show "
    "skip sort start stop switch turn type unmute update upload write".split()
)


def mention(text: str, apps: dict[str, str], never: frozenset[str] | set[str] = frozenset()) -> Mention | None:
    """
    The app this request names, or None. `never`: names (lower case) that are
    not taken from ordinary words, because they are websites to Jarvis as well.
    """
    said = text[_CALLING.match(text).end():].strip().rstrip(".!? ")
    if not said or _NOT.search(said):
        return None
    low = said.lower()

    # "Spotify, create a playlist" / "Spotify create a playlist"
    name = _name_at(low, 0, apps)
    if name and name not in never:
        rest = low[len(name):].removeprefix(" app")
        words = re.findall(r"[a-z']+", rest)
        if words and (rest.lstrip().startswith((",", ":")) or words[0] in _DO):
            return Mention(apps[name], sure=True)

    if _QUESTION.match(low):  # "how many rows fit in Excel" asks something: nothing has to come to the front
        return None
    # "In Spotify, create a playlist"
    if m := _IN_FIRST.match(low):
        name = _name_at(low, m.end(), apps)
        if name and name not in never and low[m.end() + len(name):].strip(" ,:"):
            return Mention(apps[name], sure=False)
    # "Create a playlist in Spotify"
    for m in reversed(list(re.finditer(rf"\s{_IN}\s+(?:the\s+|my\s+)?", low))):
        name = low[m.end():].removesuffix(" app").strip()
        if name in apps and name not in never:
            return Mention(apps[name], sure=False)
    return None
