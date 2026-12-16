"""
glitches.py: log a Windows drawing error that keeps happening ONCE a minute,
not on every frame.

Why: the overlay (indicator.py) and the cursor (pointer.py) redraw up to 60
or 120 times a second. While the screen is locked, during a UAC prompt,
sleep/resume or a display change, Windows refuses those drawing calls
(UpdateLayeredWindow, BitBlt) with an OSError. The fix for that is to skip
the frame and try again on the next one (AUDIT-2026-12-17 H4); but logging
every skipped frame would write thousands of identical lines a minute and
push the useful history out of data/jarvis.log. So the first failure is
logged (loud: you can see it happened), and repeats of it stay quiet for a
minute.
"""

import time


class GlitchLog:
    """Prints "[tag] what: error" at most once per `every` seconds."""

    def __init__(self, tag: str, every: float = 60.0) -> None:
        self.tag, self.every = tag, every
        self._last = float("-inf")  # so the very first failure is always printed

    def report(self, what: str, error: OSError) -> None:
        now = time.monotonic()
        if now - self._last >= self.every:
            self._last = now
            print(f"[{self.tag}] {what}: {error} (retrying every frame; repeats for {self.every:.0f} s not logged)")
