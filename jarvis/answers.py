"""
answers.py: "instant answers", worked out on the laptop with no language model.

"18% of 4,500", "5 km in miles", "days until 25 december" or "time in london"
each have exactly one right answer, so asking a model costs a second or two
for nothing. answer() works them out in well under 5 ms, which is fast enough
to run on every keystroke of the command bar.

The one rule that matters: a WRONG instant answer is much worse than none.
So the whole request must match, and anything that could mean something else
("24/7", "9/11", a phone number, a bare "2026") returns None and is left to
the language model.

What is covered, in the order it is tried: currency, percentages, unit
conversion, dates, world clock, arithmetic.

Numbers are handled with Decimal (exact base-10 arithmetic) instead of float
(binary), so 0.1 + 0.2 is 0.3 and not 0.30000000000000004.

Only the standard library is imported here, so importing this costs next to
nothing. jarvis.net is imported only when exchange rates must be downloaded.
"""

import json
import logging
import os
import re
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from decimal import ROUND_HALF_UP, Context, Decimal, localcontext
from pathlib import Path
from zoneinfo import ZoneInfo

from jarvis.glance import Glance

_log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Answer:
    glance: Glance  # the card for the screen
    say: str        # one short sentence to speak or show as text


# --- settings ------------------------------------------------------------------
_INDIA = os.environ.get("JARVIS_COUNTRY", "India") == "India"
_TIMEZONE = os.environ.get("JARVIS_TIMEZONE", "Asia/Kolkata")

RATES_URL = "https://open.er-api.com/v6/latest/USD"
RATES_FILE = Path(__file__).resolve().parent.parent / "data" / "rates.json"
RATES_MAX_AGE = 12 * 60 * 60  # seconds

# Limits. Without them "9^9^9^9" would freeze the command bar while Python
# tried to build a number with millions of digits.
_MAX_TEXT = 160        # characters in a request
_MAX_DIGITS = 18       # digits in one typed number
_MAX_TOKENS = 60
_MAX_DEPTH = 20        # nested brackets or signs
_MAX_EXPONENT = 100
_MAX_WORKING = Decimal("1e30")  # biggest value allowed part-way through
_MAX_RESULT = Decimal("1e18")   # biggest value ever shown


def _context() -> Context:
    """The rules for Decimal maths: 34 significant digits, and errors are raised."""
    return Context(prec=34, rounding=ROUND_HALF_UP, Emax=200, Emin=-200)


# --- number formatting ---------------------------------------------------------

def _group(digits: str, indian: bool) -> str:
    """"1234567" becomes "12,34,567" (Indian) or "1,234,567" (western)."""
    if len(digits) <= 3:
        return digits
    head, tail = digits[:-3], digits[-3:]
    step = 2 if indian else 3
    parts = []
    while head:
        parts.append(head[-step:])
        head = head[:-step]
    return ",".join(reversed(parts)) + "," + tail


def _round(value: Decimal, places: int = 6, small_digits: int = 6) -> Decimal:
    """
    Round for showing. Numbers of 1 or more keep `places` decimals; numbers
    under 1 keep `small_digits` significant digits, so 0.0000123 doesn't become 0.
    """
    if value == 0 or abs(value) < Decimal("1e-20"):  # leftover crumbs from 1/3*3-1
        return Decimal(0)
    if abs(value) >= 1:
        return value.quantize(Decimal(1).scaleb(-places))
    return value.quantize(Decimal(1).scaleb(value.adjusted() - small_digits + 1))


def _plain(value: Decimal) -> str:
    """Machine-readable form: no commas, no exponent, no trailing zeros."""
    text = format(value, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return "0" if text in ("-0", "") else text


def _pretty(value: Decimal, indian: bool = _INDIA) -> str:
    """_plain() with the thousands commas added."""
    text = _plain(value)
    sign = "-" if text.startswith("-") else ""
    whole, dot, fraction = text.lstrip("-").partition(".")
    return sign + _group(whole, indian) + dot + fraction


def _in_words(value: Decimal) -> str:
    """"12.35 lakh" for large numbers, "" below one lakh."""
    size = abs(value)
    if size >= 10**7:
        return f"{_pretty(_round(value / 10**7, 2))} crore"
    if size >= 10**5:
        return f"{_pretty(_round(value / 10**5, 2))} lakh"
    return ""


# --- reading numbers -----------------------------------------------------------
_SCALES = {
    "k": 10**3, "thousand": 10**3,
    "lakh": 10**5, "lakhs": 10**5, "lac": 10**5, "lacs": 10**5,
    "million": 10**6, "millions": 10**6, "mn": 10**6,
    "crore": 10**7, "crores": 10**7, "cr": 10**7,
    "billion": 10**9, "billions": 10**9, "bn": 10**9,
}
_INDIAN_SCALES = ("lakh", "lakhs", "lac", "lacs", "crore", "crores", "cr")
_SCALE_WORDS = "|".join(sorted(_SCALES, key=len, reverse=True))

_DIGITS = r"(?:\d+(?:,\d+)*(?:\.\d+)?|\.\d+)"
# A lone "m" means million only when glued to the number ("5m"), because
# "5 m" is five metres.
_SCALE = rf"(?:m(?![a-z])|\s?(?:{_SCALE_WORDS})(?![a-z]))"
_AMOUNT = rf"{_DIGITS}(?:{_SCALE})?"
_AMOUNT_PARTS = re.compile(rf"({_DIGITS})({_SCALE})?")
_GROUPED = re.compile(r"\d{1,3}(,\d{3})+|\d{1,2}(,\d{2})*,\d{3}")


def _digits_value(digits: str) -> Decimal | None:
    """The value of typed digits, or None if the commas are in odd places ("1,2")."""
    whole = digits.split(".")[0]
    if "," in whole and not _GROUPED.fullmatch(whole):
        return None
    bare = digits.replace(",", "")
    if len(bare.replace(".", "")) > _MAX_DIGITS:
        return None
    return Decimal(bare)


def _amount(text: str) -> tuple[Decimal, str] | None:
    """"2.5 crore" becomes (25000000, "crore"). None if it isn't just a number."""
    found = _AMOUNT_PARTS.fullmatch(text)
    if not found:
        return None
    value = _digits_value(found.group(1))
    if value is None:
        return None
    word = (found.group(2) or "").strip()
    if word:
        value *= 10**6 if word == "m" else _SCALES[word]
    return value, word


def _show_amount(text: str, indian: bool = _INDIA) -> str:
    """The typed number tidied for a label: "4500" to "4,500", "2.5 crore" kept."""
    found = _AMOUNT_PARTS.fullmatch(text)
    value = _digits_value(found.group(1))
    word = (found.group(2) or "").strip()
    shown = _pretty(value, indian)
    if not word:
        return shown
    return shown + (word if word in ("k", "m") else " " + word)


# --- tidying the request -------------------------------------------------------
_LEAD = re.compile(
    r"^(?:(?:hey|hi|ok|okay)\s+)?jarvis\b[\s,:]*"
    r"|^(?:hey|please|can you|could you|would you|will you|tell me|convert|so)\b[\s,:]*"
)
# These lead-ins say "this is a sum", which settles "is 9/11 a date or a division?"
_MATHS_LEAD = re.compile(r"^(?:what's|whats|what is|how much is|calculate|compute|work out)\b[\s,:]*")


def _clean(text: str) -> tuple[str, bool]:
    """
    Lower-case the request and take off politeness.
    Returns (request, asked): asked is True when the wording says "work this out".
    """
    t = text.lower().replace("’", "'").replace("−", "-")
    t = " ".join(t.split())
    asked = False
    while True:  # end of the sentence: "?", "=", ".", "please"
        shorter = re.sub(r"(?:\s*[?.!]|\s*,?\s*\bplease|\s*\bjarvis)$", "", t).rstrip(" ,")
        if shorter.endswith("="):
            shorter, asked = shorter[:-1].rstrip(), True
        if shorter == t:
            break
        t = shorter
    while True:  # start of the sentence, possibly several: "hey jarvis, what's"
        found = _MATHS_LEAD.match(t)
        if found:
            asked = True
        else:
            found = _LEAD.match(t)
        if not found:
            break
        t = t[found.end():]
    t = re.sub(r"\bper ?cent(?:age)?\b|\bpct\b", "%", t)
    return t, asked


def _card(value: str, label: str, say: str, *, detail: str = "", icon: str = "sum", copy: str = "") -> Answer:
    return Answer(Glance(value=value, label=label, detail=detail, icon=icon, copy=copy), say)


# --- known names ----------------------------------------------------------------
class _Names:
    """
    Finds names from a long list (units, cities, currencies) in a request.

    Each name found is swapped for a short code (control character 1, a
    number, control character 2), so the sentence patterns only need to say
    "one such code here". Putting hundreds of names inside each pattern
    instead made this file take 100 ms to import. No typed text contains
    those control characters.
    """

    def __init__(self, names: dict, glued: str = ""):
        self.value: dict[str, object] = {}  # code -> what the name stands for
        self.glued = glued                  # characters that may not follow a name
        self.by_first: dict[str, list] = {}
        for number, (name, value) in enumerate(names.items()):
            mark = f"\x01{number}\x02"
            self.value[mark] = value
            self.by_first.setdefault(name[0], []).append((name, mark))
        for found in self.by_first.values():
            found.sort(key=lambda pair: -len(pair[0]))  # "square feet" before "feet"

    def mark(self, text: str) -> str:
        out, at = [], 0
        while at < len(text):
            for name, mark in self.by_first.get(text[at], ()):
                end = at + len(name)
                # A word must be whole: "m" is not the start of "miles".
                # Symbols like $ or ' may touch whatever is next to them.
                if (text.startswith(name, at)
                        and not (name[0].isalpha() and at and text[at - 1].isalpha())
                        and not (name[-1].isalpha() and end < len(text)
                                 and (text[end].isalpha() or text[end] in self.glued))):
                    out.append(mark)
                    at = end
                    break
            else:
                out.append(text[at])
                at += 1
        return "".join(out)


_CONTROL = re.compile("[\x01\x02]")
_MARK = "\x01[0-9]+\x02"   # "one marked name"
_NAME = f"({_MARK})"        # the same, captured


# --- arithmetic ----------------------------------------------------------------
# Words become symbols first, then a tokenizer cuts the text into pieces and a
# "recursive descent" parser (one small function per precedence level, each
# calling the next) works out the value. eval() is never used: it would run any
# Python code somebody typed.
_WORD_OPS = [(re.compile(pattern), symbol) for pattern, symbol in (
    (r"\bmultiplied by\b|\btimes\b|\binto\b|×", "*"),
    (r"\bdivided by\b|÷", "/"),
    (r"\bplus\b", "+"),
    (r"\bminus\b", "-"),
    (r"\bto the power(?: of)?\b|\braised to(?: the power(?: of)?)?\b|\*\*", "^"),
    (r"\bsquared\b|²", "^2"),
    (r"\bcubed\b|³", "^3"),
    (r"\b(?:the )?square root of\b|√", " sqrt "),
    (r"(?<=[\d)%k])\s*x\s*(?=[\d(.])", "*"),
)]
_TOKEN = re.compile(rf"\s*(?:(?P<num>{_AMOUNT})|(?P<op>sqrt\b|[-+*/^()%]))")
_MONEY_MARK = re.compile(r"₹|\brs\.?(?=\s?\d)|\binr\b|\$|€|£")
_MARKS = {"₹": "₹", "rs": "₹", "rs.": "₹", "inr": "₹", "$": "$", "€": "€", "£": "£"}

_LABEL_OPS = {"*": " × ", "/": " ÷ ", "+": " + ", "-": " - ", "^": "^", "(": "(", ")": ")", "%": "%", "sqrt": "√"}
_SAY_OPS = {"*": " times ", "/": " divided by ", "+": " plus ", "-": " minus ", "^": " to the power of ",
            "(": "(", ")": ")", "%": "%", "sqrt": "the square root of "}


class _NoAnswer(Exception):
    """The text is not a sum we are sure about."""


def _tokens(text: str) -> list:
    """Cut into ("num", value, typed text) and ("op", symbol) pieces."""
    out, at = [], 0
    while at < len(text):
        found = _TOKEN.match(text, at)
        if not found or len(out) >= _MAX_TOKENS:
            raise _NoAnswer
        if found.group("num"):
            parsed = _amount(found.group("num"))
            if parsed is None:
                raise _NoAnswer
            out.append(("num", parsed[0], found.group("num")))
        else:
            out.append(("op", found.group("op")))
        at = found.end()
    return out


class _Parser:
    """
    Precedence, loosest first: + -, then * /, then a leading sign, then ^.
    Every level returns (value, is_percent). A bare percentage is remembered
    because "4500 + 18%" means "add 18 percent OF 4500", like a calculator.
    """

    def __init__(self, tokens: list):
        self.tokens = tokens
        self.at = 0
        self.depth = 0
        self.operations = 0  # no operation at all means it isn't a question

    def peek(self) -> str:
        if self.at < len(self.tokens) and self.tokens[self.at][0] == "op":
            return self.tokens[self.at][1]
        return ""

    def take(self, symbol: str) -> bool:
        if self.peek() == symbol:
            self.at += 1
            return True
        return False

    def check(self, value: Decimal) -> Decimal:
        if abs(value) > _MAX_WORKING:
            raise _NoAnswer
        return value

    def sum(self):
        value, percent = self.product()
        while self.peek() in ("+", "-"):
            sign = 1 if self.peek() == "+" else -1
            self.at += 1
            other, other_percent = self.product()
            if percent:  # "50% + 10%" could mean two things
                raise _NoAnswer
            if other_percent:
                other = value * other
            value = self.check(value + sign * other)
            self.operations += 1
        return value, percent

    def product(self):
        value, percent = self.signed()
        while self.peek() in ("*", "/"):
            symbol = self.peek()
            self.at += 1
            other, _ = self.signed()
            # Dividing by zero raises, and answer() turns that into "no answer".
            value = self.check(value * other if symbol == "*" else value / other)
            percent = False
            self.operations += 1
        return value, percent

    def signed(self):
        self.depth += 1
        if self.depth > _MAX_DEPTH:
            raise _NoAnswer
        if self.take("-"):
            value, percent = self.signed()
            value = -value
        elif self.take("+"):
            value, percent = self.signed()
        else:
            value, percent = self.power()
        self.depth -= 1
        return value, percent

    def power(self):
        value, percent = self.atom()
        if self.take("^"):
            exponent, _ = self.signed()  # right to left: 2^3^2 is 2^9
            if abs(exponent) > _MAX_EXPONENT:
                raise _NoAnswer
            value, percent = self.check(value ** exponent), False
            self.operations += 1
        return value, percent

    def atom(self):
        if self.take("("):
            value, percent = self.sum()
            if not self.take(")"):
                raise _NoAnswer
        elif self.take("sqrt"):
            inner, _ = self.signed()
            value, percent = inner.sqrt(), False
            self.operations += 1
        elif self.at < len(self.tokens) and self.tokens[self.at][0] == "num":
            value, percent = self.tokens[self.at][1], False
            self.at += 1
        else:
            raise _NoAnswer
        if self.take("%"):
            if percent:
                raise _NoAnswer
            value, percent = value / 100, True
        return value, percent


def _looks_like_something_else(text: str) -> bool:
    """Dates, idioms, ranges and phone numbers that only look like sums."""
    if re.fullmatch(r"\d+(?:\s*/\s*\d+){2,}", text):  # 12/12/2026
        return True
    pair = re.fullmatch(r"(\d+)\s*/\s*(\d+)", text)
    if pair:
        a, b = int(pair.group(1)), int(pair.group(2))
        return (a <= 31 and b <= 31) or (a, b) in {(24, 7), (50, 50), (24, 365), (80, 20), (70, 30), (60, 40)}
    # 10-20 (a range), 2026-12-30 (a date), 98450-12345 (a phone number)
    return bool(re.fullmatch(r"\+?\d+(?:-\d+)+", text))


def _arithmetic(text: str, asked: bool) -> Answer | None:
    # A full date stays a date even after "what's": 12/12/2026, 2026-12-30.
    if re.fullmatch(r"\d{1,2}/\d{1,2}/\d{2,4}|\d{4}-\d{1,2}-\d{1,2}", text):
        return None
    if not asked and _looks_like_something_else(text):
        return None
    marks = {_MARKS[m] for m in _MONEY_MARK.findall(text)}
    if len(marks) > 1:  # rupees plus dollars needs a rate, not a sum
        return None
    mark = marks.pop() if marks else ""
    body = _MONEY_MARK.sub(" ", text)
    for pattern, symbol in _WORD_OPS:
        body = pattern.sub(symbol, body)
    tokens = _tokens(body.strip())
    if not tokens:
        return None
    parser = _Parser(tokens)
    value, _ = parser.sum()
    if parser.at != len(tokens) or not parser.operations or abs(value) > _MAX_RESULT:
        return None

    words = {t[2].split()[-1] for t in tokens if t[0] == "num"}
    indian = mark == "₹" or any(w in _INDIAN_SCALES for w in words) or (_INDIA and mark == "")

    label, spoken = "", ""
    previous = None
    for token in tokens:
        if token[0] == "num":
            shown = _show_amount(token[2], indian)
            label, spoken = label + shown, spoken + shown
        else:
            symbol = token[1]
            # A "-" or "+" that doesn't follow a value is a sign, not an operation.
            after_value = previous is not None and (previous[0] == "num" or previous[1] in (")", "%"))
            if symbol in ("-", "+") and not after_value:
                label, spoken = label + symbol, spoken + ("minus " if symbol == "-" else "")
            else:
                label, spoken = label + _LABEL_OPS[symbol], spoken + _SAY_OPS[symbol]
        previous = token

    rounded = _round(value)
    number = _pretty(rounded, indian)
    shown = ("-" + mark + number[1:]) if mark and number.startswith("-") else mark + number
    return _card(shown, label, f"{spoken} is {shown}.",
                 detail=_in_words(rounded) if indian else "", copy=_plain(rounded))


# --- percentages ---------------------------------------------------------------
_MONEY = r"(₹|rs\.? ?|\$|€|£)?"
_N = rf"{_MONEY}({_AMOUNT})"
_PERCENT_OF = re.compile(rf"({_DIGITS}) ?% of {_N}")
_TIP = re.compile(rf"({_DIGITS}) ?% tip (?:on|for|of) (?:a bill of )?{_N}")
_WHAT_PERCENT = (
    # the flag says which of the two numbers is the part and which the whole
    (re.compile(rf"what ?% is {_N} of {_N}"), False),
    (re.compile(rf"{_N} is what ?% of {_N}"), False),
    (re.compile(rf"{_N} (?:as a ?%|as %) of {_N}"), False),
    (re.compile(rf"what ?% of {_N} is {_N}"), True),
)
_CHANGE = re.compile(rf"(?:(?:what(?:'s| is)? (?:the )?)?% (?:change |increase |decrease )?)?from {_N} to {_N}")


def _mark_of(mark: str | None) -> str:
    mark = (mark or "").strip()
    return "₹" if mark.startswith("rs") else mark


def _part(mark: str | None, typed: str):
    """One number in a percentage question: (value, shown text, rupee sign or "", indian?)."""
    parsed = _amount(typed)
    if parsed is None:
        raise _NoAnswer
    mark = _mark_of(mark)
    indian = mark == "₹" or parsed[1] in _INDIAN_SCALES or (_INDIA and not mark)
    return parsed[0], mark + _show_amount(typed, indian), mark, indian


def _percentage(text: str) -> Answer | None:
    found = _TIP.fullmatch(text) or _PERCENT_OF.fullmatch(text)
    if found:
        tip = found.re is _TIP
        percent = _digits_value(found.group(1))
        base, shown_base, mark, indian = _part(found.group(2), found.group(3))
        if percent is None:
            return None
        value = _round(base * percent / 100)
        if abs(value) > _MAX_RESULT:
            return None
        shown = mark + _pretty(value, indian)
        percent_text = _pretty(percent) + "%"
        if tip:
            total = mark + _pretty(_round(base + value, 2), indian)
            return _card(shown, f"{percent_text} tip on {shown_base}",
                         f"A {percent_text} tip on {shown_base} is {shown}, {total} in total.",
                         detail=f"Total {total}", copy=_plain(value))
        label = f"{percent_text} of {shown_base}"
        return _card(shown, label, f"{label} is {shown}.",
                     detail=_in_words(value) if indian else "", copy=_plain(value))

    for pattern, whole_first in _WHAT_PERCENT:
        found = pattern.fullmatch(text)
        if found:
            first = _part(found.group(1), found.group(2))
            second = _part(found.group(3), found.group(4))
            part, whole = (second, first) if whole_first else (first, second)
            if whole[0] == 0:
                return None
            value = _round(part[0] / whole[0] * 100, 2)
            shown = _pretty(value) + "%"
            return _card(shown, f"{part[1]} out of {whole[1]}", f"{part[1]} is {shown} of {whole[1]}.",
                         copy=_plain(value))

    found = _CHANGE.fullmatch(text)
    if found:
        old = _part(found.group(1), found.group(2))
        new = _part(found.group(3), found.group(4))
        if old[0] <= 0:  # change from zero or a negative number has no clear meaning
            return None
        value = _round((new[0] - old[0]) / old[0] * 100, 2)
        direction = "increase" if value > 0 else "decrease" if value < 0 else "change"
        shown = ("+" if value > 0 else "") + _pretty(value) + "%"
        difference = new[2] + _pretty(_round(abs(new[0] - old[0]), 2), new[3])
        return _card(shown, f"Change from {old[1]} to {new[1]}",
                     f"From {old[1]} to {new[1]} is a {_pretty(abs(value))}% {direction}.",
                     detail=f"{direction.capitalize()} of {difference}", copy=_plain(value))
    return None


# --- units ---------------------------------------------------------------------
# name -> (kind, size in the kind's base unit, short symbol, spoken plural)
_UNITS: dict[str, tuple[str, Decimal, str, str]] = {}


def _unit(kind: str, size: str, symbol: str, plural: str, names: str) -> None:
    for name in names.split("|"):
        _UNITS[name] = (kind, Decimal(size), symbol, plural)


# length, base metre
_unit("length", "0.001", "mm", "millimetres", "mm|millimetre|millimetres|millimeter|millimeters")
_unit("length", "0.01", "cm", "centimetres", "cm|cms|centimetre|centimetres|centimeter|centimeters")
_unit("length", "1", "m", "metres", "m|metre|metres|meter|meters")
_unit("length", "1000", "km", "kilometres", "km|kms|kilometre|kilometres|kilometer|kilometers")
_unit("length", "0.0254", "in", "inches", 'in|inch|inches|"')
_unit("length", "0.3048", "ft", "feet", "ft|feet|foot|'")
_unit("length", "0.9144", "yd", "yards", "yd|yds|yard|yards")
_unit("length", "1609.344", "mi", "miles", "mi|mile|miles")
_unit("length", "1852", "nmi", "nautical miles", "nmi|nautical mile|nautical miles")
# weight, base gram
_unit("weight", "0.001", "mg", "milligrams", "mg|milligram|milligrams")
_unit("weight", "1", "g", "grams", "g|gm|gms|gram|grams")
_unit("weight", "1000", "kg", "kilograms", "kg|kgs|kilo|kilos|kilogram|kilograms")
_unit("weight", "100000", "quintals", "quintals", "quintal|quintals")
_unit("weight", "1000000", "tonnes", "tonnes", "tonne|tonnes|metric ton|metric tons")
_unit("weight", "453.59237", "lb", "pounds", "lb|lbs|pound|pounds")
_unit("weight", "28.349523125", "oz", "ounces", "oz|ounce|ounces")
_unit("weight", "11.6638038", "tola", "tolas", "tola|tolas")
# volume, base millilitre (US kitchen measures)
_unit("volume", "1", "ml", "millilitres", "ml|millilitre|millilitres|milliliter|milliliters")
_unit("volume", "1000", "L", "litres", "l|ltr|litre|litres|liter|liters")
_unit("volume", "236.5882365", "cups", "cups", "cup|cups")
_unit("volume", "14.78676478125", "tbsp", "tablespoons", "tbsp|tablespoon|tablespoons")
_unit("volume", "4.92892159375", "tsp", "teaspoons", "tsp|teaspoon|teaspoons")
_unit("volume", "29.5735295625", "fl oz", "fluid ounces", "fl oz|fluid ounce|fluid ounces")
_unit("volume", "473.176473", "pints", "pints", "pint|pints")
_unit("volume", "946.352946", "quarts", "quarts", "quart|quarts")
_unit("volume", "3785.411784", "gal", "gallons", "gal|gallon|gallons")
# speed, base metres per second
_unit("speed", "1", "m/s", "metres per second", "m/s|mps|metres per second|meters per second")
_unit("speed", "0.2777777777777777777777777777777777", "km/h", "kilometres per hour",
      "km/h|kmh|kmph|kph|kilometres per hour|kilometers per hour")
_unit("speed", "0.44704", "mph", "miles per hour", "mph|miles per hour")
_unit("speed", "0.5144444444444444444444444444444444", "knots", "knots", "knot|knots")
# area, base square metre
_unit("area", "0.09290304", "sq ft", "square feet", "sq ft|sqft|sq feet|square feet|square foot|sq. ft")
_unit("area", "1", "sq m", "square metres", "sq m|sqm|sq metres|sq meters|square metre|square metres|square meter|square meters")
_unit("area", "1000000", "sq km", "square kilometres", "sq km|square kilometres|square kilometers")
_unit("area", "0.83612736", "gaj", "gaj", "gaj|sq yd|sq yards|square yard|square yards")
_unit("area", "4046.8564224", "acres", "acres", "acre|acres")
_unit("area", "10000", "ha", "hectares", "ha|hectare|hectares")
_unit("area", "40.468564224", "cents", "cents", "cent|cents")
# data, base byte. 1 GB is 1000 MB; the 1024 versions have their own names (GiB).
_unit("data", "1", "bytes", "bytes", "byte|bytes")
_unit("data", "1000", "KB", "kilobytes", "kb|kilobyte|kilobytes")
_unit("data", "1000000", "MB", "megabytes", "mb|megabyte|megabytes")
_unit("data", "1000000000", "GB", "gigabytes", "gb|gigabyte|gigabytes")
_unit("data", "1000000000000", "TB", "terabytes", "tb|terabyte|terabytes")
_unit("data", "1024", "KiB", "kibibytes", "kib")
_unit("data", "1048576", "MiB", "mebibytes", "mib")
_unit("data", "1073741824", "GiB", "gibibytes", "gib")
_unit("data", "1099511627776", "TiB", "tebibytes", "tib")
# time, base second (months and years are left out: they have no fixed length)
_unit("time", "1", "s", "seconds", "s|sec|secs|second|seconds")
_unit("time", "60", "min", "minutes", "min|mins|minute|minutes")
_unit("time", "3600", "h", "hours", "h|hr|hrs|hour|hours")
_unit("time", "86400", "days", "days", "day|days")
_unit("time", "604800", "weeks", "weeks", "week|weeks")
# temperature is not a simple multiple, so its size is unused
_unit("temp", "1", "°C", "degrees Celsius", "c|°c|celsius|centigrade|degrees c|degrees celsius|degree celsius")
_unit("temp", "1", "°F", "degrees Fahrenheit", "f|°f|fahrenheit|degrees f|degrees fahrenheit|degree fahrenheit")
_unit("temp", "1", "K", "kelvin", "k|kelvin")

_UNIT_NAMES = _Names(_UNITS, glued="0123456789/")
_U = _MARK
# "in" is also short for inches, so by now it has been marked like any unit.
_IN = next(mark for name, mark in zip(_UNITS, _UNIT_NAMES.value) if name == "in")
_QUANTITY = rf"(?:-?{_DIGITS}|a|an|one) ?{_U}"
_ONE_QUANTITY = re.compile(rf"(-?{_DIGITS}|a|an|one) ?({_U})")
_SOURCE = rf"{_QUANTITY}(?:(?: and | )?{_QUANTITY}){{0,2}}"
_CONVERT = re.compile(rf"({_SOURCE}) ?(?:{_IN}|to|into|as) ({_U})")
_HOW_MANY = re.compile(rf"how many ({_U}) (?:(?:are )?(?:there )?{_IN}|is|are|make|makes) ({_SOURCE})")


def _temperature(value: Decimal, source: str, target: str) -> Decimal | None:
    if source == "°C":
        celsius = value
    elif source == "°F":
        celsius = (value - 32) * 5 / 9
    else:
        celsius = value - Decimal("273.15")
    if celsius < Decimal("-273.15"):
        return None
    if target == "°C":
        return celsius
    if target == "°F":
        return celsius * 9 / 5 + 32
    return celsius + Decimal("273.15")


def _spoken(number: Decimal, plural: str) -> str:
    """"1 foot", "1 inch", "1 litre"; anything other than 1 keeps the plural."""
    if number != 1:
        return plural
    irregular = {"feet": "foot", "inches": "inch", "degrees Celsius": "degree Celsius",
                 "degrees Fahrenheit": "degree Fahrenheit", "gaj": "gaj", "kelvin": "kelvin"}
    if plural in irregular:
        return irregular[plural]
    if " per " in plural:  # "kilometres per hour"
        unit, _, rest = plural.partition(" per ")
        return f"{unit.removesuffix('s')} per {rest}"
    return plural.removesuffix("s")


def _convert_units(text: str) -> Answer | None:
    text = _UNIT_NAMES.mark(text)
    found = _CONVERT.fullmatch(text)
    if found:
        source_text, target_name = found.groups()
    else:
        found = _HOW_MANY.fullmatch(text)
        if not found:
            return None
        target_name, source_text = found.groups()

    target = _UNIT_NAMES.value[target_name]
    parts = []
    for number, name in _ONE_QUANTITY.findall(source_text):
        value = Decimal(1) if number in ("a", "an", "one") else _digits_value(number.lstrip("-"))
        if value is None:
            return None
        if number.startswith("-"):
            value = -value
        parts.append((value, _UNIT_NAMES.value[name]))
    kind = parts[0][1][0]
    if target[0] != kind or any(unit[0] != kind for _, unit in parts):
        return None  # "5 km in kg"
    if len(parts) == 1 and parts[0][1][2] == target[2]:
        return None  # "5 km in km"
    # "5 ft 10 in" adds up; "-40 c" may be negative; nothing else may.
    if kind == "temp":
        if len(parts) != 1:
            return None
        value = _temperature(parts[0][0], parts[0][1][2], target[2])
        if value is None:
            return None
    else:
        if any(number < 0 for number, _ in parts):
            return None
        value = sum(number * unit[1] for number, unit in parts) / target[1]
    if abs(value) > _MAX_RESULT:
        return None

    source = " ".join(f"{_pretty(number)} {unit[2]}" for number, unit in parts)
    spoken_source = " and ".join(f"{_pretty(number)} {_spoken(number, unit[3])}" for number, unit in parts)
    rounded = _round(value, 2, 4)
    number = _pretty(rounded)

    detail = ""
    if kind == "volume" and "cups" in (target[2], parts[0][1][2]):
        detail = "US cup, 236.6 ml"
    elif kind == "data":
        used = {target[2], parts[0][1][2]}
        detail = "1 KiB = 1,024 bytes" if any("i" in u for u in used if u != "bytes") else "1 GB = 1,000 MB"

    if target[2] == "ft" and value >= 1:
        # Heights are said as feet and inches, not "5.91 feet".
        total_inches = (value * 12).quantize(Decimal("0.1"))
        feet, inches = divmod(total_inches, 12)
        shown = f"{_pretty(feet)} ft {_plain(inches)} in"
        spoken = f"{_pretty(feet)} {'foot' if feet == 1 else 'feet'} {_plain(inches)} inches"
        copy = _plain(_round(value, 4))
    else:
        shown = f"{number} {target[2]}"
        spoken = f"{number} {_spoken(rounded, target[3])}"
        copy = _plain(rounded)
    return _card(shown, f"{source} {'to' if source.endswith(' in') else 'in'} {target[3]}", f"{spoken_source} is {spoken}.",
                 detail=detail, icon="swap", copy=copy)


# --- dates ---------------------------------------------------------------------
_MONTHS = {name: number for number, names in enumerate((
    "january|jan", "february|feb", "march|mar", "april|apr", "may", "june|jun", "july|jul",
    "august|aug", "september|sept|sep", "october|oct", "november|nov", "december|dec"), 1)
    for name in names.split("|")}
_MONTH = "(" + "|".join(sorted(_MONTHS, key=len, reverse=True)) + r")\.?"
_DAY = r"(\d{1,2})(?:st|nd|rd|th)?"
_DAY_MONTH = re.compile(rf"(?:the )?{_DAY}(?: of)? {_MONTH}(?:,? (\d{{4}}))?")
_MONTH_DAY = re.compile(rf"{_MONTH} (?:the )?{_DAY}(?:,? (\d{{4}}))?")
_ISO = re.compile(r"(\d{4})-(\d{2})-(\d{2})")
_NAMED_DAYS = {"christmas": (25, 12), "christmas day": (25, 12), "new year": (1, 1), "new years": (1, 1),
               "new year's": (1, 1), "new year's day": (1, 1), "new year's eve": (31, 12)}
_RELATIVE_DAYS = {"today": 0, "tomorrow": 1, "yesterday": -1}

_DAYS_UNTIL = re.compile(r"(?:how many )?days (?:are )?(?:there )?(?:left )?(?:until|till|til|to|before) (.+)")
_DAYS_SINCE = re.compile(r"(?:how many )?days (?:has it been |have passed )?since (.+)")
_WHAT_DAY = re.compile(r"(?:what|which) day(?: of the week)? (is|was|will|falls on)(?: it)?(?: on)? (.+?)(?: be)?")
_DATE_IN = re.compile(
    r"(?:(?:what )?(?:is )?(?:the )?date (?:will it be )?(?:in )?)(\d{1,5}) (day|week)s?(?: (from now|from today|ago))?"
    r"|(?:(?:what )?(?:is )?(?:the )?date )?(\d{1,5}) (day|week)s? (from now|from today|ago)")
_BETWEEN = re.compile(r"(?:how many )?days (?:are )?(?:there )?between (.+?) and (.+)")


def _parse_date(text: str) -> tuple[int, int, int | None] | None:
    """(day, month, year or None) for a written date, without checking it exists."""
    if text in _NAMED_DAYS:
        return (*_NAMED_DAYS[text], None)
    if found := _DAY_MONTH.fullmatch(text):
        day, month, year = found.groups()
    elif found := _MONTH_DAY.fullmatch(text):
        month, day, year = found.groups()
    elif found := _ISO.fullmatch(text):
        year, month_number, day = found.groups()
        return int(day), int(month_number), int(year)
    else:
        return None
    return int(day), _MONTHS[month], int(year) if year else None


def _make_date(day: int, month: int, year: int) -> date | None:
    try:
        return date(year, month, day)
    except ValueError:  # 31 February
        return None


def _resolve(text: str, today: date, past: bool = False) -> date | None:
    """A written date as a real one. With no year: the next one (or the last, if past)."""
    if text in _RELATIVE_DAYS:
        return today + timedelta(_RELATIVE_DAYS[text])
    parsed = _parse_date(text)
    if parsed is None:
        return None
    day, month, year = parsed
    if year is not None:
        return _make_date(day, month, year)
    step = -1 if past else 1
    for offset in range(9):  # 29 February can be up to 8 years away
        found = _make_date(day, month, today.year + step * offset)
        if found and (found <= today if past else found >= today):
            return found
    return None


def _long(day: date) -> str:
    return f"{day.day} {day:%B %Y}"


def _count(number: int, word: str) -> str:
    return f"{_pretty(Decimal(number))} {word}{'' if number == 1 else 's'}"


def _dates(text: str, today: date) -> Answer | None:
    since = _DAYS_SINCE.fullmatch(text)
    if found := since or _DAYS_UNTIL.fullmatch(text):
        target = _resolve(found.group(1), today, past=bool(since))
        if target is None:
            return None
        days = (today - target).days if since else (target - today).days
        if days < 0:  # "days until" a past year is a confused question
            return None
        shown = _count(days, "day")
        label = f"Days {'since' if since else 'until'} {_long(target)}"
        say = (f"It has been {shown} since {_long(target)}." if since
               else f"{shown} until {_long(target)}.")
        return _card(shown, label, say, detail=f"{target:%A}", icon="calendar", copy=str(days))

    if found := _WHAT_DAY.fullmatch(text):
        verb, written = found.groups()
        target = _resolve(written, today, past=verb == "was")
        if target is None:
            return None
        tense = "was" if target < today else "is"
        return _card(f"{target:%A}", _long(target), f"{_long(target)} {tense} a {target:%A}.",
                     icon="calendar", copy=f"{target:%A}")

    if found := _DATE_IN.fullmatch(text):
        first = found.group(1) is not None
        number = int(found.group(1 if first else 4))
        word = found.group(2 if first else 5)
        direction = found.group(3 if first else 6) or ""
        days = number * (7 if word == "week" else 1)
        if direction == "ago":
            days = -days
        try:
            target = today + timedelta(days)
        except OverflowError:
            return None
        when = f"{_count(number, word)} {'ago' if days < 0 else 'from today'}"
        return _card(f"{target.day} {target:%b %Y}", when.capitalize(),
                     f"{when.capitalize()} is {target:%A}, {_long(target)}.",
                     detail=f"{target:%A}", icon="calendar", copy=target.isoformat())

    if found := _BETWEEN.fullmatch(text):
        ends = []
        for written in found.groups():
            if written in _RELATIVE_DAYS:
                day = today + timedelta(_RELATIVE_DAYS[written])
                ends.append((day.day, day.month, day.year))
            else:
                ends.append(_parse_date(written))
        if None in ends:
            return None
        (day1, month1, year1), (day2, month2, year2) = ends
        first = _make_date(day1, month1, year1 or year2 or today.year)
        second = _make_date(day2, month2, year2 or year1 or today.year)
        if first is None or second is None:
            return None
        if second < first and year2 is None:  # "between 1 december and 5 january"
            second = _make_date(day2, month2, second.year + 1)
            if second is None:
                return None
        days = abs((second - first).days)
        shown = _count(days, "day")
        return _card(shown, f"{_long(first)} to {_long(second)}",
                     f"There are {shown} between {_long(first)} and {_long(second)}.",
                     icon="calendar", copy=str(days))
    return None


# --- world clock ---------------------------------------------------------------
_ZONES: dict[str, tuple[str, str]] = {}  # typed name -> (zone, name to show)


def _place(zone: str, shown: str, *names: str) -> None:
    for name in (shown.lower(), *names):
        _ZONES[name] = (zone, shown)


for _zone, _cities in {
    "Asia/Kolkata": "India|Mumbai|Delhi|New Delhi|Bengaluru|Bangalore|Chennai|Kolkata|Hyderabad|Pune",
    "Asia/Dubai": "Dubai|Abu Dhabi", "Asia/Qatar": "Doha", "Asia/Riyadh": "Riyadh", "Asia/Kuwait": "Kuwait",
    "Asia/Karachi": "Karachi", "Asia/Kathmandu": "Kathmandu", "Asia/Dhaka": "Dhaka", "Asia/Colombo": "Colombo",
    "Asia/Bangkok": "Bangkok", "Asia/Singapore": "Singapore", "Asia/Kuala_Lumpur": "Kuala Lumpur",
    "Asia/Jakarta": "Jakarta", "Asia/Manila": "Manila", "Asia/Hong_Kong": "Hong Kong",
    "Asia/Shanghai": "Shanghai|Beijing|Shenzhen", "Asia/Tokyo": "Tokyo", "Asia/Seoul": "Seoul",
    "Asia/Tehran": "Tehran", "Asia/Jerusalem": "Tel Aviv|Jerusalem",
    "Europe/London": "London", "Europe/Dublin": "Dublin", "Europe/Lisbon": "Lisbon", "Europe/Paris": "Paris",
    "Europe/Berlin": "Berlin|Frankfurt|Munich", "Europe/Madrid": "Madrid", "Europe/Rome": "Rome|Milan",
    "Europe/Amsterdam": "Amsterdam", "Europe/Brussels": "Brussels", "Europe/Zurich": "Zurich|Geneva",
    "Europe/Vienna": "Vienna", "Europe/Stockholm": "Stockholm", "Europe/Oslo": "Oslo",
    "Europe/Copenhagen": "Copenhagen", "Europe/Warsaw": "Warsaw", "Europe/Athens": "Athens",
    "Europe/Istanbul": "Istanbul", "Europe/Moscow": "Moscow",
    "Africa/Cairo": "Cairo", "Africa/Lagos": "Lagos", "Africa/Nairobi": "Nairobi",
    "Africa/Johannesburg": "Johannesburg|Cape Town",
    "America/New_York": "New York|NYC|Boston|Washington|Washington DC|Miami|Atlanta",
    "America/Chicago": "Chicago|Houston|Dallas|Austin", "America/Denver": "Denver",
    "America/Los_Angeles": "Los Angeles|San Francisco|Seattle|LA|SF|Las Vegas",
    "America/Toronto": "Toronto|Montreal", "America/Vancouver": "Vancouver", "America/Mexico_City": "Mexico City",
    "America/Sao_Paulo": "Sao Paulo|Rio", "America/Argentina/Buenos_Aires": "Buenos Aires",
    "Australia/Sydney": "Sydney|Canberra", "Australia/Melbourne": "Melbourne", "Australia/Perth": "Perth",
    "Pacific/Auckland": "Auckland", "Pacific/Honolulu": "Honolulu|Hawaii",
}.items():
    for _city in _cities.split("|"):
        _place(_zone, _city)

# Abbreviations follow their region's clock, summer time included, because
# that is what people mean by "PST" in July. IST is India here.
for _zone, _codes in {
    "Asia/Kolkata": "IST", "America/Los_Angeles": "PST|PDT|PT", "America/New_York": "EST|EDT|ET",
    "America/Chicago": "CST|CDT", "America/Denver": "MST|MDT", "UTC": "UTC|GMT", "Europe/London": "BST",
    "Europe/Paris": "CET|CEST", "Asia/Tokyo": "JST", "Asia/Seoul": "KST", "Asia/Singapore": "SGT",
    "Asia/Hong_Kong": "HKT", "Australia/Sydney": "AEST|AEDT", "Asia/Dubai": "GST",
}.items():
    for _code in _codes.split("|"):
        _ZONES[_code.lower()] = (_zone, _code)

_ZONE_NAMES = _Names(_ZONES, glued="0123456789")
_P = _NAME
_TIME = r"(noon|midnight|\d{1,2}(?:[:.]\d{2})? ?(?:a\.?m\.?|p\.?m\.?)|\d{1,2}:\d{2})"
_TIME_IN = re.compile(
    rf"(?:(?:what(?:'s| is)? )?(?:the )?(?:current )?time (?:is it )?(?:right now )?(?:in|at) {_P}(?: right now| now)?"
    rf"|{_P} time(?: now)?)")
_TARGET = rf" (?:in|to|into) (?:{_P}(?: time)?|(my time|my timezone|local time))"
_TIME_FIRST = re.compile(rf"(?:what(?:'s| is)? )?{_TIME} (?:in )?{_P}(?: time)?{_TARGET}")
_PLACE_FIRST = re.compile(rf"{_P} {_TIME}{_TARGET}")


def _clock(moment: datetime) -> str:
    return f"{moment.hour % 12 or 12}:{moment.minute:02d} {'AM' if moment.hour < 12 else 'PM'}"


def _offset_words(there: datetime, here: datetime) -> str:
    """"5 h 30 min behind you"."""
    minutes = int((there.utcoffset() - here.utcoffset()).total_seconds() // 60)
    if not minutes:
        return "Same time as you"
    hours, rest = divmod(abs(minutes), 60)
    amount = " ".join(part for part in (f"{hours} h" if hours else "", f"{rest} min" if rest else "") if part)
    return f"{amount} {'ahead of' if minutes > 0 else 'behind'} you"


def _day_word(there: date, here: date) -> str:
    return {1: "Tomorrow", -1: "Yesterday", 0: ""}.get((there - here).days, f"{there.day} {there:%b}")


def _world_clock(text: str, now: datetime) -> Answer | None:
    text = _ZONE_NAMES.mark(text)
    if found := _TIME_IN.fullmatch(text):
        zone, shown = _ZONE_NAMES.value[found.group(1) or found.group(2)]
        there = now.astimezone(ZoneInfo(zone))
        day = _day_word(there.date(), now.date())
        offset = _offset_words(there, now)
        value = _clock(there)
        return _card(value, f"Time in {shown}",
                     f"It's {value}{' ' + day.lower() if day else ''} in {shown}.",
                     detail=f"{day}, {offset}" if day else offset, icon="clock", copy=f"{there:%H:%M}")

    if found := _TIME_FIRST.fullmatch(text):
        written, source, target, mine = found.groups()
    elif found := _PLACE_FIRST.fullmatch(text):
        source, written, target, mine = found.groups()
    else:
        return None
    if written in ("noon", "midnight"):
        hour, minute = (12, 0) if written == "noon" else (0, 0)
    else:
        parts = re.fullmatch(r"(\d{1,2})(?:[:.](\d{2}))? ?([ap])?\.?(?:m\.?)?", written)
        hour, minute, half = int(parts.group(1)), int(parts.group(2) or 0), parts.group(3)
        if half:
            if not 1 <= hour <= 12:
                return None
            hour = hour % 12 + (12 if half == "p" else 0)
        if hour > 23 or minute > 59:
            return None
    source_zone, source_name = _ZONE_NAMES.value[source]
    target_zone, target_name = _ZONE_NAMES.value[target] if target else (str(now.tzinfo), "your time")
    # "5pm London" means today's date in London.
    start = now.astimezone(ZoneInfo(source_zone)).replace(hour=hour, minute=minute, second=0, microsecond=0)
    end = start.astimezone(ZoneInfo(target_zone) if target else now.tzinfo)
    day = {1: "Next day", -1: "Previous day", 0: "Same day"}[(end.date() - start.date()).days]
    value = _clock(end)
    label = f"{_clock(start)} {source_name} in {target_name}"
    extra = "" if day == "Same day" else f" the {day.lower()}"
    return _card(value, label, f"{_clock(start)} in {source_name} is {value}{extra} in {target_name}.",
                 detail=f"{day}, {end:%A}", icon="clock", copy=f"{end:%H:%M}")


# --- currency ------------------------------------------------------------------
_CURRENCIES: dict[str, str] = {}  # typed name -> ISO code
for _code in ("USD INR EUR GBP JPY AED SAR SGD AUD CAD CHF CNY HKD NZD THB MYR LKR NPR BDT PKR ZAR "
              "SEK NOK DKK KRW RUB BRL MXN IDR PHP VND TRY PLN KWD QAR OMR BHD").split():
    _CURRENCIES[_code.lower()] = _code
for _code, _words in {
    "USD": "$|dollar|dollars|us dollar|us dollars|american dollar|american dollars|bucks",
    "INR": "₹|rs|rs.|rupee|rupees|indian rupee|indian rupees",
    "EUR": "€|euro|euros", "GBP": "£|pound|pounds|quid|sterling|pounds sterling|british pound|british pounds",
    "JPY": "¥|yen|japanese yen", "CNY": "yuan|rmb|chinese yuan", "AED": "dirham|dirhams",
    "SAR": "riyal|riyals|saudi riyal|saudi riyals", "SGD": "singapore dollar|singapore dollars",
    "AUD": "australian dollar|australian dollars", "CAD": "canadian dollar|canadian dollars",
    "CHF": "franc|francs|swiss franc|swiss francs", "KRW": "won", "THB": "baht", "MYR": "ringgit",
    "LKR": "sri lankan rupee|sri lankan rupees", "NPR": "nepalese rupee|nepalese rupees",
    "PKR": "pakistani rupee|pakistani rupees", "HKD": "hong kong dollar|hong kong dollars",
    "NZD": "new zealand dollar|new zealand dollars",
}.items():
    for _word in _words.split("|"):
        _CURRENCIES[_word] = _code
_SYMBOLS = {"INR": "₹", "USD": "$", "EUR": "€", "GBP": "£", "JPY": "¥"}

_CURRENCY_NAMES = _Names(_CURRENCIES)
_C = _NAME
_A = rf"({_AMOUNT}|a|an|one)"
_TO = r" ?(?:\bin\b|\bto\b|\binto\b|=) ?"
_CUR_AFTER = re.compile(rf"{_A} ?{_C}{_TO}{_C}")              # 100 usd in inr
_CUR_BEFORE = re.compile(rf"{_C} ?{_A} ?(?:{_C})?{_TO}{_C}")  # ₹5000 in dollars, $100 usd in inr
_CUR_PAIR = re.compile(rf"{_C} (?:to|in|into) {_C}(?: rate)?")  # usd to inr
_CUR_HOW = re.compile(rf"how (?:many|much) {_C} (?:is|are|in|for|make|makes) {_A} ?{_C}")
_CUR_BARE = re.compile(rf"({_DIGITS} ?(?:{'|'.join(_INDIAN_SCALES)})){_TO}{_C}")  # 2 crore in usd


def _currency_question(text: str) -> tuple[Decimal, str, str] | None:
    """(amount, from code, to code) if the cleaned text is a currency question."""
    before = None
    text = _CURRENCY_NAMES.mark(text)
    if found := _CUR_AFTER.fullmatch(text):
        written, source, target = found.groups()
    elif found := _CUR_BEFORE.fullmatch(text):
        source, written, before, target = found.groups()
    elif found := _CUR_PAIR.fullmatch(text):
        written, (source, target) = "1", found.groups()
    elif found := _CUR_HOW.fullmatch(text):
        target, written, source = found.groups()
    elif found := _CUR_BARE.fullmatch(text):
        written, target = found.groups()
        source = None  # lakh and crore are rupee words
    else:
        return None
    codes = _CURRENCY_NAMES.value
    source, target = codes[source] if source else "INR", codes[target]
    if before and codes[before] != source:
        return None
    if written in ("a", "an", "one"):
        amount = Decimal(1)
    else:
        parsed = _amount(written)
        if parsed is None:
            return None
        amount = parsed[0]
    if source == target or amount > _MAX_RESULT:
        return None
    return amount, source, target


_rates: dict | None = None  # {"fetched": seconds since 1970, "date": "30 Dec", "rates": {...}}


def _is_fresh(table: dict) -> bool:
    return 0 <= time.time() - table["fetched"] < RATES_MAX_AGE


def _fresh_rates() -> dict | None:
    """Rates under 12 hours old from memory or disk, else None. Never downloads."""
    global _rates
    if _rates is not None and _is_fresh(_rates):
        return _rates
    try:
        table = json.loads(RATES_FILE.read_text(encoding="utf-8"))
        if isinstance(table["rates"], dict) and isinstance(table["date"], str) and _is_fresh(table):
            _rates = table
            return _rates
    except FileNotFoundError:
        pass  # normal on the first run
    except (OSError, ValueError, KeyError, TypeError) as error:
        _log.warning("The saved exchange rates could not be read (%s): %s", RATES_FILE, error)
    return None


def _download_rates() -> dict:
    """Fetch today's rates and keep them. Raises RuntimeError in plain words."""
    global _rates
    from jarvis import net  # here, not at the top: it loads the whole web stack

    try:
        body = net.get(RATES_URL, timeout=6.0).json()
        if body["result"] != "success" or not body["rates"]["INR"]:
            raise ValueError("the rates service did not report success")
        updated = datetime.fromtimestamp(body["time_last_update_unix"], timezone.utc)
        table = {"fetched": time.time(), "date": f"{updated.day} {updated:%b}", "rates": body["rates"]}
    except Exception as error:  # any failure means the same thing to the person asking
        _log.warning("Exchange rates could not be downloaded: %s", error)
        raise RuntimeError("I couldn't get today's exchange rates. Check the internet and try again.") from error
    _rates = table
    try:
        RATES_FILE.parent.mkdir(parents=True, exist_ok=True)
        RATES_FILE.write_text(json.dumps(table), encoding="utf-8")
    except OSError as error:  # the answer is still right; only the saved copy is missing
        _log.warning("The exchange rates could not be saved to %s: %s", RATES_FILE, error)
    return table


def _money(value: Decimal, code: str) -> str:
    indian = code == "INR"
    number = _pretty(_round(value, 2, 4), indian)
    if "." in number and len(number.split(".")[1]) == 1:
        number += "0"  # money reads 8.50, not 8.5
    return _SYMBOLS[code] + number if code in _SYMBOLS else f"{number} {code}"


def _currency_answer(question: tuple[Decimal, str, str], table: dict) -> Answer | None:
    amount, source, target = question
    with localcontext(_context()):
        rates = table["rates"]
        if not rates.get(source) or not rates.get(target):
            return None
        rate = Decimal(str(rates[target])) / Decimal(str(rates[source]))
        value = amount * rate
        # State the rate the way round people quote it: "1 USD = 88.12 INR".
        one, other, per = (source, target, rate) if rate >= 1 else (target, source, 1 / rate)
        detail = f"1 {one} = {_pretty(_round(per, 2 if per >= 10 else 4, 4))} {other}, {table['date']}"
        if target == "INR" and _in_words(value):
            detail = f"{_in_words(value)}. {detail}"
        shown, origin = _money(value, target), _money(amount, source)
        return _card(shown, f"{origin} in {target}", f"{origin} is about {shown}.",
                     detail=detail, icon="swap", copy=_plain(_round(value, 2, 4)))


def needs_rates(text: str) -> bool:
    """True if this is a currency question (so convert_currency should handle it)."""
    if not isinstance(text, str) or len(text) > _MAX_TEXT:
        return False
    try:
        with localcontext(_context()):
            request = _clean(text)[0]
            return not _CONTROL.search(request) and _currency_question(request) is not None
    except ArithmeticError:
        return False


def convert_currency(text: str) -> Answer | None:
    """Like answer() for currency, but may download rates. Raises RuntimeError if it can't."""
    if not needs_rates(text):
        return None
    with localcontext(_context()):
        question = _currency_question(_clean(text)[0])
    result = _currency_answer(question, _fresh_rates() or _download_rates())
    if result is None:
        raise RuntimeError(f"I don't have an exchange rate for {question[1]} to {question[2]}.")
    return result


# --- the front door ------------------------------------------------------------

def _solve(text: str, now: datetime | None) -> Answer | None:
    request, asked = _clean(text)
    if not request or _CONTROL.search(request):
        return None
    question = _currency_question(request)
    if question:
        table = _fresh_rates()
        return _currency_answer(question, table) if table else None
    result = _percentage(request) or _convert_units(request)
    if result:
        return result
    # Dates and clocks are asked as "what's the date in 3 days", "time in london".
    zone = ZoneInfo(_TIMEZONE)
    if now is None:
        now = datetime.now(zone)
    else:
        now = now.astimezone(zone) if now.tzinfo else now.replace(tzinfo=zone)
    return (_dates(request, now.date()) or _world_clock(request, now)
            or _arithmetic(request, asked))


def answer(text: str, *, now: datetime | None = None) -> Answer | None:
    """
    The instant answer to `text`, or None if it isn't one. Never raises and
    never touches the network. `now` is for tests; a time without a zone is
    taken as local.
    """
    if not isinstance(text, str) or len(text) > _MAX_TEXT:
        return None
    try:
        with localcontext(_context()):
            return _solve(text, now)
    except (_NoAnswer, ArithmeticError):
        return None  # not a sum, divide by zero, too big: the model can explain it
    except Exception:
        # This runs on every keystroke, so a bug must not take the command bar
        # down. It is logged loudly, and the fuzz test fails if this ever fires.
        _log.exception("instant answer failed for %r", text)
        return None
