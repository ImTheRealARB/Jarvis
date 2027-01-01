"""
timing.py: the "six clocks". One line per request in runs/timing.jsonl saying
where the time went, and `python -m jarvis.timing` to sum the last N up.

Idea from Freefall's per-stage timing (walidboulanouar/freefall, MIT): it logs
each stage of a request so a slow step is a number, not a feeling. The code
here is written for Jarvis.

Why a separate file and not more "[timing]" lines in data/jarvis.log: those
lines are one per event, mixed with everything else, so "how long from key
release to the first word, usually?" means grepping and lining them up by
hand. Here each request is ONE line of JSON (JSONL: one JSON object per line,
so the file can be appended to and read line by line), and every stage is
measured from the same starting moment.

The starting moment ("origin") depends on how you asked:
  * push-to-talk: the moment the key came up (key release)
  * wake word, dial click or a follow-up: the moment you stopped talking
  * typed: the moment you pressed Enter

The wait BEFORE that moment is in "end_wait" (ms): how long you had already
been quiet. Hands-free, Jarvis can't know you have finished until it has heard
JARVIS_END_SILENCE (0.65 s) of quiet, so that pause is part of the wait you
feel although every other number starts after it. For push-to-talk it is the
quiet between your last word and letting go (your own time, not Jarvis's).

The stages (milliseconds after the origin; each is the FIRST time it happened):
  transcript   your words were ready as text
  first_token  the model's first word or tool call arrived (no model = absent)
  tool_start   the first tool started   } a request with no tool has neither
  tool_end     the first tool finished  }
  first_audio  the first sound of the spoken reply went to the speaker
  first_text   the first words of a text reply showed under the dial
  done         the whole reply was spoken or shown

`path` says how the request was answered: "instant" (no model, see
instant.py), "learned" (no model either, see learn.py), "approved" (your yes
ran a saved action) or "model".
`rounds` counts model calls, so an instant request that failed and fell back
to the model shows path "instant" with rounds 1.

This file must stay cheap: it is called on every request, so it only notes
numbers in memory, and writes one line after the reply has finished.
It imports no Jarvis module, so `python -m jarvis.timing` runs without .env.
"""

import json
import math
import threading
import time
from datetime import datetime
from pathlib import Path

RUNS_DIR = Path(__file__).resolve().parent.parent / "runs"  # gitignored
LOG_FILE = RUNS_DIR / "timing.jsonl"

# The table's rows, in the order a request goes through them.
STAGES = ("transcript", "first_token", "tool_start", "tool_end", "first_audio", "first_text", "done")


class Clock:
    """
    The stopwatch for ONE request. The listener makes it, brain.ask() and the
    speaker mark stages on it, and the listener writes it when the reply is done.

    It is written from two threads (the brain and the speaker's player), so
    changes go through a lock. Marking costs about a microsecond.
    """

    def __init__(self, origin: float, trigger: str, text: str) -> None:
        self.origin = origin  # time.monotonic() at key release / end of speech / Enter
        self.trigger = trigger  # how you asked: key, wake, click, typed, follow-up
        self.text = text  # what you asked (this file is local and gitignored, like data/jarvis.log)
        self.at = datetime.now().isoformat(timespec="seconds")  # wall clock, for reading the file
        self.path = "model"  # brain.ask() changes it to "instant", "learned" or "approved"
        self.rounds = 0  # model calls made for this request
        self.error: str | None = None  # set when the request failed
        self.end_wait: float | None = None  # seconds of quiet before the origin (None = typed)
        self._marks: dict[str, float] = {}
        self._tools: list[tuple[str, float, float]] = []
        self.steps: list[str] = []  # what each tool did, in words, for the history (not written to the timing file)
        self._lock = threading.Lock()

    def mark(self, stage: str) -> None:
        """Note that `stage` happened now. Only the first time counts."""
        now = time.monotonic()
        with self._lock:
            self._marks.setdefault(stage, now)

    def tool(self, name: str, started: float, ended: float) -> None:
        """One tool ran from `started` to `ended` (time.monotonic() values)."""
        with self._lock:
            self._tools.append((name, started, ended))
            self._marks.setdefault("tool_start", started)
            self._marks.setdefault("tool_end", ended)

    def step(self, line: str) -> None:
        with self._lock:
            self.steps.append(line)

    def record(self) -> dict:
        """Everything as one JSON-ready dict, times in ms after the origin."""

        def ms(t: float) -> int:
            return round((t - self.origin) * 1000)

        with self._lock:
            return {
                "at": self.at,
                "trigger": self.trigger,
                "text": self.text,
                "path": self.path,
                "rounds": self.rounds,
                "error": self.error,
                "end_wait": None if self.end_wait is None else round(self.end_wait * 1000),
                "ms": {stage: ms(t) for stage, t in self._marks.items()},
                "tools": [{"name": n, "start": ms(s), "end": ms(e)} for n, s, e in self._tools],
            }

    def write(self, file: Path | None = None) -> None:
        """
        Append this request as one line to `file` (None = LOG_FILE, looked up
        now so tests can point it elsewhere). Raises OSError if the file can't
        be written: the caller logs that (a lost timing line must be visible,
        but must not take the reply down with it).
        """
        file = file or LOG_FILE
        file.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(self.record(), ensure_ascii=False)
        with open(file, "a", encoding="utf-8") as f:
            f.write(line + "\n")


# --- reading the log back ---------------------------------------------------
def read(file: Path = LOG_FILE, last: int = 50, path: str | None = None) -> list[dict]:
    """The newest `last` requests (optionally only one path: instant, learned, model or approved)."""
    if not file.exists():
        raise FileNotFoundError(f"{file} doesn't exist yet: it is written after each voice or typed request.")
    rows = [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines() if line.strip()]
    if path:
        rows = [r for r in rows if r["path"] == path]
    return rows[-last:]


def percentile(values: list[int], p: float) -> int:
    """Nearest-rank percentile: the value below which p% of the values fall (p50 = median)."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(p / 100 * len(ordered)) - 1)]


def table(rows: list[dict]) -> str:
    """The p50/p95 table per stage, plus how many took each path."""
    paths = {p: sum(r["path"] == p for r in rows) for p in ("instant", "learned", "approved", "model")}
    fallbacks = sum(r["path"] in ("instant", "learned") and r["rounds"] > 0 for r in rows)
    lines = [
        f"{len(rows)} requests: {paths['instant']} instant, {paths['learned']} learned ({fallbacks} fell back to the model), "
        f"{paths['approved']} approved, {paths['model']} model. "
        f"{sum(bool(r['error']) for r in rows)} failed.",
        "ms after key release (push-to-talk), end of speech (wake word, follow-up) or Enter (typed)",
        f"{'stage':<12} {'count':>5} {'p50':>7} {'p95':>7}",
    ]
    for stage in STAGES:
        values = [r["ms"][stage] for r in rows if stage in r["ms"]]
        if values:
            lines.append(f"{stage:<12} {len(values):>5} {percentile(values, 50):>7} {percentile(values, 95):>7}")
        else:
            lines.append(f"{stage:<12} {0:>5} {'-':>7} {'-':>7}")
    # Lines written before 2026-12-30 have no "end_wait", hence .get().
    waits = [r["end_wait"] for r in rows if r.get("end_wait") is not None]
    if waits:
        lines.append(f"end_wait (quiet before that moment, not in the rows above): "
                     f"{len(waits)} requests, p50 {percentile(waits, 50)}, p95 {percentile(waits, 95)}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    import argparse  # only the command line needs it, so Jarvis's start doesn't load it here

    parser = argparse.ArgumentParser(prog="python -m jarvis.timing",
                                     description="Where Jarvis's time goes, per stage, over recent requests.")
    parser.add_argument("-n", "--last", type=int, default=50, help="how many recent requests (default 50)")
    parser.add_argument("--path", choices=["instant", "learned", "approved", "model"], help="only requests answered this way")
    parser.add_argument("--file", type=Path, default=LOG_FILE, help=f"the log to read (default {LOG_FILE})")
    args = parser.parse_args(argv)
    rows = read(args.file, args.last, args.path)
    if not rows:
        raise SystemExit("No requests match.")
    print(table(rows))


if __name__ == "__main__":
    main()
