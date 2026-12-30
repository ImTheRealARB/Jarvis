"""
info_phrases.py: the common weather and market questions, understood without the model.

"What's the weather" and "how's nifty" mean one thing, so match() turns them
straight into a tool call and say() turns the tool's text into a short spoken
line. No language-model round in either direction.

How a caller tells success from failure (the tools return plain text):
  get_weather, today:    "<City>: <words>, <n>°C (feels <n>°C). Today <lo> to <hi>°C, ..."
  get_weather, tomorrow: "<City> tomorrow: <words>, <lo> to <hi>°C, ..."
  get_market:            "<name> (<SYMBOL>): <price>, up|down <n>% today."
                         or "... at the last close (Thu 24 Dec)." when the market has not traded today
  failures:              "I couldn't find a place called ...", "Got a price for ... but no valid
                         previous close ...", and errors (the tool raises).
Use worked(tool, result); it checks the success shapes above, so anything else
(a failure, or a format nobody planned for) goes to the model.

Pure text in, text out: no network. It must not import jarvis.instant, because
instant imports this file (a circle of imports fails at start-up).
"""

import re

# Spoken name -> Yahoo Finance symbol. info.py imports this, so there is one list.
_MARKET_ALIASES = {
    "nifty": "^NSEI", "nifty 50": "^NSEI", "sensex": "^BSESN", "bank nifty": "^NSEBANK",
    "nifty bank": "^NSEBANK", "nasdaq": "^IXIC", "s&p 500": "^GSPC", "dow": "^DJI",
    "gold": "GC=F", "crude": "CL=F", "bitcoin": "BTC-USD", "usd inr": "INR=X", "dollar": "INR=X",
}

# Symbol -> the name shown on the card and spoken back.
NICE_NAMES = {
    "^NSEI": "Nifty 50", "^BSESN": "Sensex", "^NSEBANK": "Bank Nifty", "^IXIC": "Nasdaq",
    "^GSPC": "S&P 500", "^DJI": "Dow Jones", "GC=F": "Gold", "CL=F": "Crude oil",
    "BTC-USD": "Bitcoin", "INR=X": "US dollar in rupees",
}

# What to say after the price where the bare number would be unclear.
_UNITS = {"GC=F": " US dollars an ounce", "CL=F": " US dollars a barrel", "BTC-USD": " US dollars", "INR=X": " rupees"}


# --- weather wording --------------------------------------------------------------
_WHEN = r"(?:today|tomorrow|right)"  # "right" is what is left of "right now" after _normalise drops "now"
_ASK = r"(?:(?:what's|whats|what is|how's|hows|how is|tell me|show me|check|give me) )?"
_WEATHER = re.compile(
    rf"(?:{_ASK}(?:the )?(?:(?P<before>today's|tomorrow's) )?(?:weather|temperature)(?: forecast)?(?: like| outside)?"
    r"|how (?:hot|cold|warm) is it(?: outside)?)"
    rf"(?P<mid>(?: {_WHEN})*)(?: in (?P<place>[a-z][a-z' -]*?))?(?P<end>(?: {_WHEN}| outside| like)*)"
)
# A "place" holding one of these is really a time or something else ("weather in
# the morning", "in two days", "in delhi next week"): that needs the model.
_NOT_A_PLACE = frozenset(
    "the a an my our your this that next last week weekend month year day days hour hours minute minutes "
    "morning evening afternoon night tonight yesterday on and or then at for of to with "
    "monday tuesday wednesday thursday friday saturday sunday celsius fahrenheit degrees c f "
    "one two three four five six seven".split()
)


def _weather(t: str) -> dict | None:
    m = _WEATHER.fullmatch(t)
    if not m:
        return None
    said = " ".join(filter(None, (m["before"], m["mid"], m["end"])))
    if "tomorrow" in said and "today" in said:
        return None  # "today and tomorrow" wants two answers: the model's job
    args: dict = {}
    place = m["place"]
    if place:
        words = place.split()
        if len(words) > 3 or _NOT_A_PLACE & set(words):
            return None
        args["place"] = place.title()
    if "tomorrow" in said:
        args["when"] = "tomorrow"
    return args


# --- market wording ---------------------------------------------------------------
# Only the names in the table: "how's reliance doing" goes to the model, which knows the symbols.
_NAMES = "|".join(sorted(map(re.escape, _MARKET_ALIASES), key=len, reverse=True))
_MARKET = re.compile(
    r"(?:(?P<ask>what's|whats|what is|how's|hows|how is|where's|where is|tell me|show me|check) )?"
    r"(?:the )?(?P<of>(?:current |today's )?(?:price|rate) of )?(?:the )?"
    rf"(?P<name>{_NAMES})"
    r"(?P<price> (?:stock |share )?(?:price|rate|level))?"
    r"(?P<tail>(?: (?:doing|trading|today|right|at))*)"
)
# Said on their own these clearly mean the index. Others ("gold", "bitcoin") do not.
_ALONE_OK = frozenset({"nifty", "nifty 50", "sensex", "bank nifty", "nifty bank", "nasdaq"})
# Ordinary words as much as market names: they need "price" or "rate".
_NEEDS_PRICE = frozenset({"gold", "dollar", "crude"})


def _market(t: str) -> dict | None:
    m = _MARKET.fullmatch(t)
    if not m:
        return None
    name, ask = m["name"], m["ask"] or ""
    priced = bool(m["of"] or m["price"])
    if name in _NEEDS_PRICE and not priced:
        return None
    # "what is bitcoin" asks what the thing is, not what it costs.
    if ask.startswith("what") and not (priced or m["tail"]) and name not in {"nifty", "nifty 50", "bank nifty"}:
        return None
    if name not in _ALONE_OK and not (ask or priced or m["tail"]):
        return None
    return {"name": name}


def match(t: str) -> tuple[str, dict] | None:
    """(tool, arguments) for a fixed-meaning question, else None. `t` is instant._normalise's output."""
    t = t.replace("’", "'")  # speech-to-text sometimes writes the curly apostrophe
    args = _weather(t)
    if args is not None:
        return "get_weather", args
    args = _market(t)
    if args is not None:
        return "get_market", args
    return None


# --- turning the tool's text into speech -------------------------------------------
_TODAY = re.compile(
    r"(?P<city>.+?): (?P<words>[a-z ]+), (?P<now>-?\d+)°C \(feels -?\d+°C\)\. "
    r"Today -?\d+ to (?P<hi>-?\d+)°C(?:, \d+% chance of rain)?\."
)
_TOMORROW = re.compile(
    r"(?P<city>.+?) tomorrow: (?P<words>[a-z ]+), (?P<lo>-?\d+) to (?P<hi>-?\d+)°C(?P<rain>, \d+% chance of rain)?\."
)
_PRICE = re.compile(
    r"(?P<name>.+?) \((?P<symbol>[^()]+)\): (?P<price>-?[\d,]+\.\d\d), (?P<way>up|down) (?P<pct>\d+\.\d\d)% "
    r"(?:today|at the last close \((?P<date>[^)]+)\))\."
)


def worked(tool: str, result: str) -> bool:
    """True when the tool's text is a real answer (see the module docstring)."""
    if tool == "get_weather":
        return bool(_TODAY.fullmatch(result) or _TOMORROW.fullmatch(result))
    if tool == "get_market":
        return bool(_PRICE.fullmatch(result))
    return False


def say(tool: str, result: str) -> str:
    """A short spoken sentence. Text that is not a success is returned unchanged, so nothing is hidden."""
    if tool == "get_weather":
        if m := _TODAY.fullmatch(result):
            return f"{m['now']} degrees and {m['words']} in {m['city']}, up to {m['hi']} today."
        if m := _TOMORROW.fullmatch(result):
            return f"Tomorrow in {m['city']}: {m['words']}, {m['lo']} to {m['hi']} degrees{m['rain'] or ''}."
    if tool == "get_market" and (m := _PRICE.fullmatch(result)):
        name = NICE_NAMES.get(m["symbol"], m["name"])
        price = m["price"] + _UNITS.get(m["symbol"], "")
        if m["date"]:  # market not open yet today: say which day the number is from
            return f"{name} closed at {price} on {m['date']}, {m['way']} {m['pct']}%."
        return f"{name} is at {price}, {m['way']} {m['pct']}% today."
    return result
