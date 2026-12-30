"""
glance.py: an answer you can read without reading.

"What's the weather" used to come back as a sentence. A sentence has to be
read; "24°" with a small rain cloud only has to be looked at. A Glance is that
kind of answer: one big value, a few quiet words around it and, for prices, a
little line that shows the trend.

How it travels:
  a tool (weather, markets, the calculator...) calls show(Glance(...)) as well
  as returning its usual text. The text still goes to the model or the log; the
  Glance goes to the display, if there is one.

The display registers itself with set_sink(). In chat.py and in the tests
nobody does, and show() then does nothing. That is on purpose and not a hidden
failure: with no screen overlay there is nowhere to draw a card.

Pure data: no Windows calls and no drawing here (voice/hud.py draws it).
"""

from dataclasses import dataclass

# The pictures voice/hud.py knows how to draw next to the value.
ICONS = ("", "sun", "moon", "cloud", "rain", "storm", "snow", "fog", "timer", "clock", "calendar", "sum", "swap",
         "volume", "mute", "bright")


@dataclass(frozen=True)
class Glance:
    value: str                       # the answer itself, shown large: "24°", "24,312.40", "1,250"
    label: str = ""                  # what it is, above the value: "Bengaluru", "Nifty 50", "18% of 4,500"
    detail: str = ""                 # one quiet line under it: "Light rain, 19° to 28°"
    delta: str = ""                  # a change, beside the value: "+0.42%"
    good: bool | None = None         # the change's colour: True green, False red, None neutral
    trend: tuple[float, ...] = ()    # a small line chart, oldest first (at least 2 numbers to be drawn)
    icon: str = ""                   # one of ICONS
    level: float | None = None       # 0 to 1: a bar instead of a big value (volume, brightness)
    copy: str = ""                   # what the Copy button copies ("" = the value)

    def __post_init__(self) -> None:
        # A wrong name would silently draw nothing, so it is an error where it is made.
        if self.icon not in ICONS:
            raise ValueError(f"no such glance picture: {self.icon!r}")


_sink = None  # fn(Glance): voice/indicator.py's set_glance, once the display is open


def set_sink(fn) -> None:
    """The display says where cards go (indicator.start)."""
    global _sink
    _sink = fn


def show(card: Glance) -> None:
    """Show this card with the answer that is being given, if there is a display."""
    if _sink is not None:
        _sink(card)
