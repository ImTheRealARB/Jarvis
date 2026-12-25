"""
learn.py: Jarvis learns your recurring requests and stops asking the model about them.

instant.py answers a fixed list of phrases with no model call. This file grows
a second list by itself, from what you really say. It learns DATA (a list of
words and the action they mean), never code.

How one phrase is learned:
  1. NOTICE   The model answers "open ig reels and scroll" with exactly one
              harmless action, and it works. brain.py tells seen().
  2. GROUP    You rarely use the same words twice, so requests that led to the
              same action are merged into one RULE with two sets of words:
                core     words in at least two thirds of them (open, reels, scroll).
                         Not all of them: Whisper once heard "Autoxroll", and
                         one slip must not make "scroll" optional.
                allowed  every word heard in any of them (+ brave, keep...)
              A request matches when it has all of the core and NOTHING that is
              not allowed. That second half is what makes it safe: in "open
              reels and send the first one to Sam", "send" was never heard, so
              the model gets it. "Stop scrolling reels" fails the same way.
  3. TRIAL    A new rule only watches. Each later request in its group that
              the model answers with the same action is one agreement, also when
              it brought a new word. If the rule would have picked something
              ELSE than the model, it goes back to zero or is dropped.
  4. LIVE     After AGREEMENTS_NEEDED agreements it answers by itself.
  5. OFF      Press Stop while it runs, or say "no, not that" straight after,
              and the rule is switched off and stays off.

Why not compare meanings with an embedding model (text turned into numbers, so
similar sentences get similar numbers)? Tested on 2026-12-25: "stop scrolling
instagram reels" scored CLOSER to "open instagram reels and scroll" (0.93) than
real rewordings did (0.88-0.92). Counting words has no such trap, needs no
graphics memory, and takes microseconds.

What can never be learned, whatever you say: anything outside LEARNABLE below.
So nothing that sends, deletes, pays, clicks, types or closes.

The rules are in data/learned.json (local, not in git). See or change them:
  python -m jarvis.learn                 list them
  python -m jarvis.learn --off 3         switch rule 3 off
  python -m jarvis.learn --retry 3       let rule 3 try again, from a new trial
  python -m jarvis.learn --from-log data/jarvis.log   learn from past requests
Or ask Jarvis "what have you learned", or say "forget that shortcut".

It imports only instant.py (plain logic), so the commands above need no .env.
"""

import json
import os
import re
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

from jarvis import instant

FILE = Path(__file__).resolve().parent.parent / "data" / "learned.json"  # gitignored
AGREEMENTS_NEEDED = 3
CORRECTION_SECONDS = 20.0  # "no, not that" counts against a rule only this soon after it ran
_MAX_OTHERS = 500  # how many differently-answered wordings to remember
_MAX_WORDINGS = 30  # per rule: old wordings make room for how you talk now

# The only actions a rule may run. Each one is harmless and easy to undo, and
# means the same whatever is on the screen. Left out on purpose:
#   click, type_text, press_keys  depend on the screen, and can send or close things
#   autoscroll                    its input names the window that was in front that day
#   timers, alarms, reminders     "until five" means another number of minutes each time
LEARNABLE = frozenset({
    "open_website", "open_app", "play_youtube", "stop_autoscroll",
    "set_volume", "set_brightness", "media", "lock_screen",
})
# How fast to scroll is the model's own choice (it sent 8, 10 or nothing for the
# same request), so it doesn't make two actions different.
_PACING = {"seconds", "minutes", "finishes"}

# Words that carry no meaning here: ignored in rules and in requests.
_FILLER = frozenset("a an and the then to my me for in on hey um uh so".split())
# Words whose meaning comes from somewhere else (the screen, the conversation,
# the clock), and question words. A request with one of these is never learned.
_DEPENDS = frozenset(
    "it its that this them these those there here again same one ones more another other instead also too "
    "first second third last next previous yes yeah okay "
    "today tomorrow tonight yesterday later "
    "what whats who whos why how when where which whose is are was were do does did".split())
# Words that turn a request around. One may be in a rule only if EVERY wording
# had it ("stop scrolling"), never as a word that is merely allowed.
_REVERSING = frozenset(
    "not dont never no stop cancel quit close off without except undo mute unmute pause halt end exit".split())

# Words that say what to do but not with what. A rule whose core is only these
# ("open ... scroll") doesn't know WHAT to open, so it needs one other word.
_GENERIC = frozenset(
    "open go start launch play put show scroll watch set turn make change get some i you we".split())
# Words about where or how, which people add or leave out ("in my Brave
# browser", "automatically"). Allowed once heard, but not needed.
_EXTRA = frozenset(
    "browser brave chrome app page site website tab window screen laptop computer little bit keep auto automatically".split())
# Short names, written out, so both ways of saying it are the same word.
_LONG = {"ig": "instagram", "insta": "instagram", "yt": "youtube"}

# "No, not that", said right after a rule ran: it understood you wrongly.
_CORRECTION = re.compile(r"^(?:no|nope|wrong|undo|not that|that's not|thats not|i said|i meant)\b", re.I)


@dataclass
class Rule:
    """One learned request. Everything in it is plain data, saved as JSON."""

    tool: str
    arguments: dict
    example: str  # the first wording, to show you
    wordings: list[list[str]]  # the words of each request in this group
    agreed: int = 0  # times the model did what this rule stands for
    used: int = 0  # times it answered by itself
    off: str = ""  # why it was switched off ("" = it wasn't)

    def __post_init__(self) -> None:
        self.recount()

    def recount(self) -> None:
        """Work out core and allowed from the wordings (see GROUP at the top)."""
        self.wordings = self.wordings[-_MAX_WORDINGS:]
        heard = Counter(word for wording in self.wordings for word in wording)
        common = frozenset(w for w, times in heard.items() if times * 3 >= len(self.wordings) * 2)
        needed = common - _EXTRA
        # "open the browser" has nothing left without its extras: then they are the point.
        self.core = needed if needed - _GENERIC else common
        self.allowed = frozenset(heard)

    @property
    def live(self) -> bool:
        return not self.off and self.agreed >= AGREEMENTS_NEEDED

    def fits(self, words: frozenset[str]) -> bool:
        """All of the core, and nothing it has never heard."""
        return self.core <= words <= self.allowed


@dataclass
class _Memory:
    rules: list[Rule] = field(default_factory=list)
    # Word sets of requests that were some other job (several steps, or an
    # action that can't be learned). No rule may ever grow to match one.
    others: list[list[str]] = field(default_factory=list)


_memory: _Memory | None = None  # loaded from FILE when first needed
_broken = ""  # why the file couldn't be read; learning is then off, and says so
_last_used: tuple[Rule, float] | None = None  # the rule that ran last, and when


# --- the file -------------------------------------------------------------------
def _load() -> _Memory:
    global _memory, _broken
    if _memory is None:
        _memory = _Memory()
        try:
            data = json.loads(FILE.read_text(encoding="utf-8"))
            _memory = _Memory([Rule(**r) for r in data["rules"]], data["others"])
        except FileNotFoundError:
            pass  # nothing learned yet
        except (OSError, ValueError, KeyError, TypeError) as e:
            # Not repaired and not overwritten: the file may hold weeks of
            # learning that one fixed comma brings back.
            _broken = f"{FILE} can't be read ({e}). Fix or delete it, then restart Jarvis."
            print(f"[learn] learning is OFF: {_broken}")
    return _memory


def _save() -> None:
    """Write everything, through a second file, so a crash can't leave half a file behind."""
    memory = _load()
    if _broken:
        return
    FILE.parent.mkdir(parents=True, exist_ok=True)
    temporary = FILE.with_name(FILE.name + ".tmp")
    temporary.write_text(json.dumps(asdict(memory), ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(temporary, FILE)


# --- words and actions ------------------------------------------------------------
def _words(text: str) -> frozenset[str]:
    """The words of a request that carry meaning ("Could you open the reels" -> open, reels)."""
    plain = instant._normalise(text).replace("'", "").replace("’", "").replace("-", " ")
    plain = plain.replace("autoscroll", "auto scroll")
    # "scrolling" and "scroll" are one word here. Cutting the ending is crude
    # ("morning" becomes "morn"), but both sides are cut the same way.
    words = (_LONG.get(w, w[:-3] if len(w) > 6 and w.endswith("ing") else w) for w in plain.split())
    return frozenset(words) - _FILLER


def _plain_address(url: str) -> bool:
    """
    A web page address with nothing extra in it. After "?" or "#" there can be
    search words or a private code, and "user@" can disguise a site. Such an
    address belongs to one request, not to a phrase.
    """
    parts = urlsplit(url if "://" in url else "https://" + url)
    return (parts.scheme in ("http", "https") and bool(parts.hostname)
            and not (parts.query or parts.fragment or "@" in parts.netloc))


def learnable(tool: str, arguments: dict) -> bool:
    if tool not in LEARNABLE:
        return False
    return tool != "open_website" or _plain_address(str(arguments.get("url", "")))


def _action(tool: str, arguments: dict) -> str:
    """The action as one comparable text: the model's small differences don't count."""
    kept = {}
    for name, value in arguments.items():
        if name in _PACING or value in (None, False, "") or (name, value) == ("speed", "normal"):
            continue
        kept[name] = value.strip().lower().rstrip("/") if isinstance(value, str) else value
    return f"{tool} {json.dumps(kept, sort_keys=True)}"


# --- using what was learned -----------------------------------------------------------
def match(text: str) -> Rule | None:
    """The live rule for this request, or None when the model should answer."""
    words = _words(text)
    return next((r for r in _load().rules if r.live and r.fits(words)), None)


def used(rule: Rule) -> None:
    """This rule answered a request (saved with the next change; losing one count is harmless)."""
    global _last_used
    rule.used += 1
    _last_used = (rule, time.monotonic())


def correction(text: str) -> None:
    """A new request came in: is it "no, not that" about the rule that just ran?"""
    if _last_used is None or time.monotonic() - _last_used[1] > CORRECTION_SECONDS:
        return
    if _CORRECTION.match(text.strip()):
        turn_off(_last_used[0], f"you said {text.strip()!r}")


def stopped() -> None:
    """You pressed Stop while a learned rule was running."""
    if _last_used is not None:
        turn_off(_last_used[0], "you pressed Stop while it ran")


def turn_off(rule: Rule, why: str) -> None:
    global _last_used
    rule.off, _last_used = why, None
    print(f"[learn] switched off {rule.example!r}: {why}")
    _save()


# --- learning ---------------------------------------------------------------------------
def seen(text: str, calls: list[tuple[str, dict]]) -> None:
    """The model answered a request. `calls`: every (tool, arguments) it used, [] when it only spoke."""
    memory, words = _load(), _words(text)
    if not words or _broken:
        return
    # "Open reels" while something still scrolls: the model often stops that
    # first. It is no part of the job (a new scroll ends the old one anyway).
    if len(calls) > 1:
        calls = [c for c in calls if c[0] != "stop_autoscroll"] or calls[:1]
    # The one harmless action that was the whole answer, or None for anything else.
    wanted = _action(*calls[0]) if len(calls) == 1 and learnable(*calls[0]) else None

    changed = agreed = False
    for rule in memory.rules:
        if rule.off or not rule.fits(words):
            continue
        if wanted == _action(rule.tool, rule.arguments):
            agreed = changed = True
            _add(rule, words)
        else:
            changed, rule.agreed = True, 0  # it would have been wrong: back to the start
            print(f"[learn] {rule.example!r} would have been wrong for {text!r}: its trial starts again")

    if wanted is None and calls:
        # These words meant some other job, so no rule may fit them, now or later.
        # Not when the model only spoke: "I can't right now" says nothing about
        # what the words mean (it did set the trial back, above).
        if sorted(words) not in memory.others:
            memory.others = [*memory.others, sorted(words)][-_MAX_OTHERS:]
            changed = True
        memory.rules = [r for r in memory.rules if r.off or not r.fits(words)]
    elif wanted is not None and not agreed and not words & _DEPENDS:
        changed = _grow(memory, text, words, *calls[0], wanted) or changed
    if changed:
        _save()


def _add(rule: Rule, words: frozenset[str]) -> None:
    """The model did what this rule stands for, once more, for this wording."""
    rule.wordings.append(sorted(words))
    rule.recount()
    rule.agreed += 1
    if rule.agreed == AGREEMENTS_NEEDED:
        print(f"[learn] live: {rule.example!r} now runs {rule.tool}({rule.arguments}) with no model call")


def _safe(rule: Rule, memory: _Memory) -> bool:
    """May this rule exist? Checked every time one is made or would grow."""
    if rule.core != rule.allowed and (len(rule.core) < 2 or rule.core <= _GENERIC):
        return False  # "volume", or "open ... scroll", is too little to tell requests apart
    if (rule.allowed - rule.core) & _REVERSING:
        return False  # "stop" can't be a word that merely may be there
    if any(rule.fits(frozenset(other)) for other in memory.others):
        return False  # it would catch a request that meant something else
    # Nor may it catch what a rule for another action was made from.
    mine = _action(rule.tool, rule.arguments)
    return not any(rule.fits(frozenset(wording)) for r in memory.rules
                   if _action(r.tool, r.arguments) != mine for wording in r.wordings)


def _grow(memory: _Memory, text: str, words: frozenset[str], tool: str, arguments: dict, wanted: str) -> bool:
    """Add this wording to the closest rule for the same action, or start a new rule. True if anything changed."""
    same = [r for r in memory.rules if _action(r.tool, r.arguments) == wanted]
    if any(r.off and r.fits(words) for r in same):
        return False  # you switched this one off: don't learn it a second time
    for rule in sorted((r for r in same if not r.off), key=lambda r: -len(r.core & words)):
        shared = rule.core & words
        if len(shared) * 2 < len(rule.core) or shared <= _GENERIC:
            continue  # too different to be the same request said another way
        if _safe(Rule(tool, arguments, rule.example, [*rule.wordings, sorted(words)]), memory):
            _add(rule, words)
            return True
    fresh = Rule(tool, {k: v for k, v in arguments.items() if k != "finishes"}, text.strip(), [sorted(words)])
    if not _safe(fresh, memory):
        return False
    memory.rules.append(fresh)
    return True


# --- telling you ---------------------------------------------------------------------------
def describe() -> str:
    """The answer to "what have you learned"."""
    rules = _load().rules
    if _broken:
        return f"Learning is off: {_broken}"
    live = [r for r in rules if r.live]
    trial = sum(not r.live and not r.off for r in rules)
    if not live:
        return f"Nothing learned yet. {trial} phrases are on trial."
    newest = "; ".join(f"\"{r.example}\"" for r in live[-3:])
    return f"Learned {len(live)}: {newest}. {trial} more on trial."


def forget_last() -> str:
    """The answer to "forget that shortcut": switches off the learned rule that ran last."""
    if _last_used is None:
        return "No learned shortcut has run since I started."
    rule = _last_used[0]
    turn_off(rule, "you asked me to forget it")
    return f"Forgotten: \"{rule.example}\"."


def listing() -> str:
    lines = []
    for number, r in enumerate(_load().rules, 1):
        state = f"off ({r.off})" if r.off else f"live, used {r.used}x" if r.live else f"trial {r.agreed}/{AGREEMENTS_NEEDED}"
        may = sorted(r.allowed - r.core)
        lines.append(f"{number:>3}. {state:<16} {r.example!r}\n      runs {r.tool}({json.dumps(r.arguments, ensure_ascii=False)})\n"
                     f"      needs: {' '.join(sorted(r.core))}" + (f"   may have: {' '.join(may)}" if may else ""))
    return "\n".join(lines) or "Nothing learned yet."


# --- learning from the past ------------------------------------------------------------------
_LOG_CALL = re.compile(r"\[jarvis\] tool call: (\w+)\((.*)\)$")


def from_log(lines) -> int:
    """
    Replay data/jarvis.log through seen(), oldest first. Returns how many
    requests were read. A request that never reached the model (instant), was
    stopped or failed is skipped: it shows nothing about what the model does.
    """
    requests: list[dict] = []
    for line in lines:
        line = re.sub(r"^\[\d\d:\d\d:\d\d\] ", "", line.rstrip("\n"))
        if line.startswith("you> "):
            requests.append({"text": line[5:], "calls": [], "skip": False, "answered": False})
        elif not requests:
            continue
        elif call := _LOG_CALL.match(line):
            requests[-1]["calls"].append((call[1], call[2]))
        elif line.startswith("jarvis> "):
            requests[-1]["answered"] = True
        elif line.startswith(("[instant]", "[learned]", "[jarvis] stop", "[voice] brain failed")) or " failed: " in line:
            requests[-1]["skip"] = True
    read = 0
    for r in requests:
        if r["skip"] or not r["answered"]:
            continue
        read += 1
        seen(r["text"], [(name, json.loads(arguments or "{}")) for name, arguments in r["calls"]])
    return read


def main(argv: list[str] | None = None) -> None:
    import argparse  # only the command line needs it, so Jarvis's start doesn't load it here

    parser = argparse.ArgumentParser(prog="python -m jarvis.learn", description="The requests Jarvis has learned.")
    parser.add_argument("--off", type=int, metavar="N", help="switch rule N off")
    parser.add_argument("--retry", type=int, metavar="N", help="let rule N try again, from a new trial")
    parser.add_argument("--from-log", type=Path, metavar="FILE", help="learn from past requests (only into an empty list)")
    args = parser.parse_args(argv)
    rules = _load().rules
    if _broken:
        raise SystemExit(_broken)
    if args.from_log:
        if rules:  # a second replay would count every old request twice
            raise SystemExit("Rules exist already. Delete data/learned.json first to learn from the log again.")
        with open(args.from_log, encoding="utf-8", errors="replace") as log:
            print(f"Read {from_log(log)} requests.")
    for number in (args.off, args.retry):
        if number is not None and not 1 <= number <= len(rules):
            raise SystemExit(f"There is no rule {number}.")
    if args.off is not None:
        turn_off(rules[args.off - 1], "switched off by hand")
    if args.retry is not None:
        rules[args.retry - 1].off, rules[args.retry - 1].agreed = "", 0
        _save()
    print(listing())


if __name__ == "__main__":
    main()
