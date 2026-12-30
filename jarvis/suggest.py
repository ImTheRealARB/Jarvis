"""
suggest.py: what the command bar offers while you type.

Order, most certain first:
  1. an answer worked out on the spot ("18% of 4500", "5 miles in km")
  2. routines, commands ("Volume up", "Left half") and apps whose name fits
  3. earlier requests with these words in them
While you type a tag ("@spo"), the rows are the apps it could be, and nothing else.

Everything here comes from this laptop: nothing you type is sent anywhere
before you press Enter. find() runs on every keystroke in the display's own
thread, so it must stay within a few milliseconds and must never raise.

`sure` marks a row that is most likely what you mean ("spo" -> Spotify): it is
chosen from the start, so Enter takes it. A request that already means something
as you typed it ("next" while "Next tab" is offered) is never overruled.
"""

from dataclasses import replace

from jarvis import history, instant, routines, tags
from jarvis.voice.hud import Result

ROWS = 5  # besides the answer: more than this is a list to read, not a choice to make
_available = {}               # the tools that are switched on (brain.TOOL_FUNCTIONS)
_apps = lambda: {}            # fn() -> {lower-case name: name as Windows shows it}
_open_apps = lambda: []       # fn() -> the names of the apps with a window open, front one first
_recent: tuple[float, list] = (0.0, [])  # (history file's change time, your requests, newest first, each once)
# Start-menu entries nobody opens by name.
_CLUTTER = ("uninstall", "readme", "release notes", "documentation", "license", "website", "manual", "faq")


def use(available, apps, open_apps=lambda: []) -> None:
    """main.py says which tools are on and where the lists of apps come from."""
    global _available, _apps, _open_apps
    _available, _apps, _open_apps = available, apps, open_apps


def tagged(text: str) -> tuple[tags.Tag, ...]:
    """The finished tags in this text: the typing box shows them with the app's icon."""
    return tags.find(text, _apps())


def _requests() -> list[str]:
    """Your earlier requests. Read again only when the file changed."""
    global _recent
    try:
        changed = history.FILE.stat().st_mtime
    except FileNotFoundError:
        return []
    if _recent[0] != changed:
        seen: dict[str, str] = {}
        for entry in history.recent(limit=2000):
            if not entry.get("error"):
                seen.setdefault(routines.tidy(entry["text"]), entry["text"])
        _recent = (changed, list(seen.values()))
    return _recent[1]


def _rank(name: str, typed: str) -> int | None:
    """How well a name fits: 0 = it starts with what you typed, 1 = one of its words does, None = no."""
    low = name.lower()
    if low.startswith(typed):
        return 0
    return 1 if f" {typed}" in low else None


def find(text: str, caret: int | None = None) -> list[Result]:
    """The rows under the typing box for this text. caret: where you are typing (None = at the end)."""
    try:
        return _tag_rows(text, len(text) if caret is None else caret) or _find(text)
    except Exception as e:  # typing must go on whatever happens here, but never silently
        print(f"[suggest] nothing offered for this text: {type(e).__name__}: {e}")
        return []


def _tag_rows(text: str, caret: int) -> list[Result]:
    """The apps that the tag you are typing could be. Choosing one finishes the tag; nothing is sent yet."""
    apps = _apps()
    typing = tags.being_typed(text, caret, apps)
    if typing is None:
        return []
    start, letters = typing
    if letters:
        low = letters.lower()
        fits = [(fit, len(name), name) for key, name in apps.items()
                if not any(word in key for word in _CLUTTER) and (fit := _rank(key, low)) is not None]
        names = [name for _, _, name in sorted(fits)]
    else:
        names = _open_apps()  # only the @ so far: most likely an app you have open
    after = text[caret:].lstrip()
    return [Result("app", name, "", fill=f"{text[:start]}@{name} {after}", caret=start + len(name) + 2, sure=i == 0)
            for i, name in enumerate(names[:ROWS])]


def _find(text: str) -> list[Result]:
    typed = " ".join(text.lower().split())
    if not typed:
        return []
    from jarvis import answers  # not at the top: see instant.match

    rows: list[Result] = []
    if (answer := answers.answer(text)) is not None:
        rows.append(Result("answer", answer.say, text, glance=answer.glance))

    app_text = typed.removeprefix("open ").removeprefix("launch ").strip()
    only_apps = app_text != typed
    ranked: list[tuple[int, int, Result]] = []  # (fit, kind, row): sorted by fit first, then kind
    if not only_apps:
        for routine in routines.load():
            fits = [r for r in (_rank(p, typed) for p in (routine.name, *routine.phrases)) if r is not None]
            if fits:
                ranked.append((min(fits), 0, Result("routine", routine.name, routine.name,
                                                    detail=", ".join(routine.steps))))
        for phrase in instant.commands(_available):
            if (fit := _rank(phrase, typed)) is not None:
                ranked.append((fit, 1, Result("command", phrase[0].upper() + phrase[1:], phrase)))
    if app_text and "open_app" in _available:
        for low, name in _apps().items():
            if any(word in low for word in _CLUTTER):
                continue
            if (fit := _rank(low, app_text)) is not None:
                ranked.append((fit, 2, Result("app", name, f"open {name}", fill=f"@{name} ")))
    # Within one group the shorter name is the closer match ("Word" before "WordPad").
    ranked.sort(key=lambda r: (r[0], r[1], len(r[2].title), r[2].title))
    found = [row for _, _, row in ranked[:ROWS]]

    # The first row is chosen by itself only when it continues what you typed
    # and the text doesn't already mean something without it.
    if found and not rows and ranked[0][0] == 0 and len(app_text) >= 2:
        means_something = instant.match(text, _available) is not None or routines.match(text) is not None
        if not means_something or only_apps:
            first = found[0]
            found[0] = replace(first, sure=True)

    if len(typed) >= 2:
        words = typed.split()
        taken = {routines.tidy(r.run) for r in found} | {routines.tidy(text)}
        for request in _requests():
            if len(found) >= ROWS:
                break
            low = request.lower()
            if all(w in low for w in words) and routines.tidy(request) not in taken:
                found.append(Result("recent", request, request))
    return rows + found
