"""
Instant answers (jarvis/answers.py): tables of "typed this, must show that",
a list of things that must NOT be answered, a fuzz test and a speed test.
The network is always faked and the saved-rates file lives in a temp folder.
"""

import json
import logging
import random
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import pytest

import jarvis.net
from jarvis import answers

NOW = datetime(2026, 12, 30, 18, 0)  # a Wednesday, 6 PM in India


@pytest.fixture(autouse=True)
def isolated_rates(tmp_path, monkeypatch):
    """No test may read the real saved rates or use the real internet."""
    monkeypatch.setattr(answers, "RATES_FILE", tmp_path / "rates.json")
    monkeypatch.setattr(answers, "_rates", None)

    def no_network(*args, **kwargs):
        raise AssertionError("a test tried to use the network")

    monkeypatch.setattr(jarvis.net, "get", no_network)


class FakePage:
    def __init__(self, body):
        self.body = body

    def json(self):
        return self.body


BODY = {"result": "success", "time_last_update_unix": 1798588800,  # 30 Dec 2026
        "rates": {"USD": 1, "INR": 88.0, "EUR": 0.8, "GBP": 0.75, "JPY": 150.0, "AED": 3.6725}}


def fake_rates(monkeypatch, body=BODY):
    calls = []

    def get(url, **kwargs):
        calls.append(url)
        return FakePage(body)

    monkeypatch.setattr(jarvis.net, "get", get)
    return calls


# (request, big value, copy)
CASES = [
    # arithmetic
    ("2+2", "4", "4"), ("2 + 2 =", "4", "4"), ("10 - 3", "7", "7"), ("6*7", "42", "42"),
    ("6 x 7", "42", "42"), ("6 × 7", "42", "42"), ("84 ÷ 2", "42", "42"), ("100/8", "12.5", "12.5"),
    ("2^10", "1,024", "1024"), ("2**8", "256", "256"), ("2^3^2", "512", "512"), ("-2^2", "-4", "-4"),
    ("(2+3)*4", "20", "20"), ("2+3*4", "14", "14"), ("0.1+0.2", "0.3", "0.3"), ("1.5*3", "4.5", "4.5"),
    ("1,200 + 300", "1,500", "1500"), ("12,34,567 + 1", "12,34,568", "1234568"),
    ("5 plus 7", "12", "12"), ("10 minus 4", "6", "6"), ("6 times 9", "54", "54"),
    ("6 multiplied by 9", "54", "54"), ("81 divided by 3", "27", "27"), ("2 to the power of 5", "32", "32"),
    ("12 squared", "144", "144"), ("3 cubed", "27", "27"), ("square root of 144", "12", "12"),
    ("sqrt(81) + 1", "10", "10"), ("√16", "4", "4"), ("1/3*3", "1", "1"), ("100/3", "33.333333", "33.333333"),
    ("hey jarvis what's 5*5?", "25", "25"), ("what is 5*5", "25", "25"), ("how much is 45+55", "100", "100"),
    ("calculate 9/11", "0.818182", "0.818182"), ("9/3=", "3", "3"), ("please calculate 7*8 please", "56", "56"),
    ("100-20 =", "80", "80"), ("100 - 20", "80", "80"), ("5*-3", "-15", "-15"),
    # Indian numbers
    ("2.5 crore / 12", "20,83,333.333333", "2083333.333333"), ("3 lakh + 40 thousand", "3,40,000", "340000"),
    ("2 lac * 3", "6,00,000", "600000"), ("5k + 2k", "7,000", "7000"), ("1.5m + 1", "15,00,001", "1500001"),
    ("2 million / 4", "5,00,000", "500000"), ("1 billion / 1 crore", "100", "100"),
    ("₹500 + ₹250", "₹750", "750"), ("rs 1200 * 3", "₹3,600", "3600"), ("$20 * 3", "$60", "60"),
    # percentages
    ("18% of 4500", "810", "810"), ("18 percent of 4,500", "810", "810"), ("what's 18% of 4500?", "810", "810"),
    ("18% of 2.5 lakh", "45,000", "45000"), ("18% of ₹4,500", "₹810", "810"), ("4500 + 18%", "5,310", "5310"),
    ("4500 - 10%", "4,050", "4050"), ("200 * 15%", "30", "30"), ("what percent is 45 of 60", "75%", "75"),
    ("45 is what percent of 60", "75%", "75"), ("what percentage of 60 is 45", "75%", "75"),
    ("45 as a percentage of 60", "75%", "75"), ("from 80 to 100", "+25%", "25"),
    ("percent change from 80 to 100", "+25%", "25"), ("percentage decrease from 100 to 80", "-20%", "-20"),
    ("15% tip on 1240", "186", "186"),
    # units
    ("5 km in miles", "3.11 mi", "3.11"), ("10 miles to km", "16.09 km", "16.09"),
    ("180 cm in feet", "5 ft 10.9 in", "5.9055"), ("5 ft 10 in in cm", "177.8 cm", "177.8"),
    ("5'10\" in cm", "177.8 cm", "177.8"), ("12 inches to cm", "30.48 cm", "30.48"),
    ("how many cups in a litre", "4.23 cups", "4.23"), ("how many grams in a kg", "1,000 g", "1000"),
    ("70 kg in pounds", "154.32 lb", "154.32"), ("100 lbs to kg", "45.36 kg", "45.36"),
    ("10 tola in grams", "116.64 g", "116.64"), ("32 f in c", "0 °C", "0"), ("100 c to f", "212 °F", "212"),
    ("-40 celsius in fahrenheit", "-40 °F", "-40"), ("0 c in kelvin", "273.15 K", "273.15"),
    ("2 gallons in litres", "7.57 L", "7.57"), ("100 kmph in mph", "62.14 mph", "62.14"),
    ("1000 sq ft in sq m", "92.9 sq m", "92.9"), ("1 acre in cents", "100 cents", "100"),
    ("1 hectare to acres", "2.47 acres", "2.47"), ("200 gaj in sq ft", "1,800 sq ft", "1800"),
    ("2 gb in mb", "2,000 MB", "2000"), ("1 gib in mib", "1,024 MiB", "1024"),
    ("90 minutes in hours", "1.5 h", "1.5"), ("2.5 hours in minutes", "150 min", "150"),
    ("1 hour 30 minutes in minutes", "90 min", "90"), ("convert 3 weeks to days", "21 days", "21"),
    # dates (today is 30 December 2026)
    ("days until 25 december", "360 days", "360"), ("how many days until march 3", "63 days", "63"),
    ("days till new year", "2 days", "2"), ("days since 25 december", "5 days", "5"),
    ("what day is 14 feb 2027", "Sunday", "Sunday"), ("what day was 15 august 1947", "Friday", "Friday"),
    ("date in 45 days", "13 Feb 2027", "2027-02-13"), ("what's the date in 2 weeks", "13 Jan 2027", "2027-01-13"),
    ("10 days ago", "20 Dec 2026", "2026-12-20"), ("days between 1 jan and 5 march", "63 days", "63"),
    ("how many days between 1 december and 5 january", "35 days", "35"),
    ("days until 29 feb", "426 days", "426"),
    # world clock
    ("time in london", "12:30 PM", "12:30"), ("what time is it in new york", "7:30 AM", "07:30"),
    ("what's the time in tokyo?", "9:30 PM", "21:30"), ("london time", "12:30 PM", "12:30"),
    ("5pm london in ist", "10:30 PM", "22:30"), ("9:30 am pst to ist", "11:00 PM", "23:00"),
    ("17:00 london to tokyo", "2:00 AM", "02:00"), ("london 5pm in ist", "10:30 PM", "22:30"),
    ("8 pm ist in new york", "9:30 AM", "09:30"),
]


@pytest.mark.parametrize("text,value,copy", CASES, ids=[c[0] for c in CASES])
def test_answers(text, value, copy):
    got = answers.answer(text, now=NOW)
    assert got is not None, text
    assert (got.glance.value, got.glance.copy) == (value, copy)
    assert got.say.endswith(".") and got.glance.label


NONE = [
    "", " ", "5", "2026", "-5", "(5)", "50%", "2 crore", "₹500", "open 2048", "call 9845012345",
    "call +91 98450 12345", "+91 98450 12345", "98450-12345", "24/7", "9/11", "50/50", "1/2", "10/3", "12/12/2026",
    "2026-12-30", "what's 12/12/2026", "what is 2026-12-30", "10-20", "volume 30", "timer 5 minutes", "set a timer for 5 minutes", "what is 5",
    "what's the capital of france", "open notepad", "play lofi", "next tab", "5 pm", "version 2.0.1",
    "iphone 15", "windows 11", "page 3 of 10", "1/0", "5/(2-2)", "0^0", "sqrt(-4)", "9^9^9^9",
    "10^1000", "99999999999999999999 + 1", "2 +", "+ 2 2", "2 3", "(2+3", "2+3)", "1,2 + 3", "10 % 3",
    "50% + 10%", "rs 5 + $5", "18% of", "18% of my salary", "tip on 1240", "from 0 to 10",
    "from mumbai to delhi", "what percent is 5 of 0", "5 km in kg", "5 km in km", "-5 km in miles",
    "-500 c in f", "km in miles", "5 ground in sq ft", "5 ton in kg", "days until 31 feb",
    "what day is 31 april 2027", "days until 1 jan 2000", "date in 99999 weeks ago please stop",
    "time in narnia", "5 london in ist", "25pm london in ist", "13:75 london to ist", "what time is it",
    "100 usd in xyz", "usd in usd", "2 million in usd", "open 2+2 the app", "2+2 and then email bob",
    "(" * 50 + "1+1" + ")" * 50, "-" * 100 + "1+1", "1+" * 200 + "1",
]


@pytest.mark.parametrize("text", NONE, ids=[repr(t)[:40] for t in NONE])
def test_must_be_none(text):
    assert answers.answer(text, now=NOW) is None


def test_enough_cases():
    assert len(CASES) + len(NONE) >= 120


def test_wording_and_detail():
    assert answers.answer("1 inch in mm").say == "1 inch is 25.4 millimetres."
    assert answers.answer("1 foot in cm").say == "1 foot is 30.48 centimetres."
    got = answers.answer("18% of 4500", now=NOW)
    assert got.say == "18% of 4,500 is 810."
    assert got.glance.label == "18% of 4,500" and got.glance.icon == "sum"
    assert answers.answer("12 lakh + 35 thousand").glance.detail == "12.35 lakh"
    assert answers.answer("15% tip on 1240").glance.detail == "Total 1,426"
    london = answers.answer("time in london", now=NOW).glance
    assert london.detail == "5 h 30 min behind you" and london.icon == "clock"
    tokyo = answers.answer("time in auckland", now=NOW).glance
    assert tokyo.detail == "Tomorrow, 7 h 30 min ahead of you"
    assert answers.answer("9:30 am pst to ist", now=NOW).glance.detail.startswith("Same day")
    assert answers.answer("11 pm ist in tokyo", now=NOW).glance.detail.startswith("Next day")
    assert answers.answer("days until 25 december", now=NOW).glance.icon == "calendar"
    assert answers.answer("5 km in miles").glance.icon == "swap"


# --- currency ------------------------------------------------------------------

CURRENCY = [
    ("100 usd in inr", "₹8,800", "8800"), ("₹5000 in dollars", "$56.82", "56.82"),
    ("convert 20 euros to rupees", "₹2,200", "2200"), ("usd to inr", "₹88", "88"),
    ("2 crore in usd", "$227,272.73", "227272.73"), ("$100 in inr", "₹8,800", "8800"),
    ("how many rupees in a dollar", "₹88", "88"), ("100 pounds in dollars", "$133.33", "133.33"),
    ("rs 880 in usd", "$10", "10"), ("5 lakh rupees in euros", "€4,545.45", "4545.45"),
    ("10 dirhams to inr", "₹239.62", "239.62"),
]


@pytest.mark.parametrize("text,value,copy", CURRENCY, ids=[c[0] for c in CURRENCY])
def test_currency(monkeypatch, text, value, copy):
    fake_rates(monkeypatch)
    assert answers.needs_rates(text)
    got = answers.convert_currency(text)
    assert (got.glance.value, got.glance.copy) == (value, copy)
    assert "30 Dec" in got.glance.detail and "=" in got.glance.detail


def test_rate_is_stated_and_cached(monkeypatch):
    calls = fake_rates(monkeypatch)
    assert answers.answer("100 usd in inr") is None  # nothing cached, and answer() never downloads
    got = answers.convert_currency("100 usd in inr")
    assert got.glance.detail == "1 USD = 88 INR, 30 Dec"
    assert answers.answer("100 usd in inr").glance.value == "₹8,800"
    monkeypatch.setattr(answers, "_rates", None)  # as after a restart: read from disk
    assert answers.convert_currency("5 usd in inr").glance.value == "₹440"
    assert len(calls) == 1


def test_old_rates_are_not_used(monkeypatch):
    answers.RATES_FILE.write_text(json.dumps(
        {"fetched": time.time() - 13 * 3600, "date": "1 Jan", "rates": BODY["rates"]}))
    assert answers.answer("100 usd in inr") is None

    def offline(*args, **kwargs):
        raise OSError("no internet")

    monkeypatch.setattr(jarvis.net, "get", offline)
    with pytest.raises(RuntimeError, match="exchange rates"):
        answers.convert_currency("100 usd in inr")


def test_bad_replies_and_bad_file(monkeypatch):
    answers.RATES_FILE.write_text("{not json")
    assert answers.answer("100 usd in inr") is None
    fake_rates(monkeypatch, {"result": "error"})
    with pytest.raises(RuntimeError):
        answers.convert_currency("100 usd in inr")


def test_not_currency():
    for text in ("5 km in miles", "2+2", "open notepad", "x" * 500, "70 kg in pounds"):
        assert not answers.needs_rates(text)
        assert answers.convert_currency(text) is None


# --- never raises, always quick ------------------------------------------------

PIECES = list("0123456789+-*/^()%.,=?' x×÷₹$°\"") + [
    " ", " of ", " in ", " to ", " from ", " and ", "days until ", "what day is ", "date in ", "time in ",
    "london", " pm ", "lakh", " crore", "k", "m", " usd", " inr", " km", " ft", " c", " f", "feb", " 31 ",
    "sqrt ", " percent ", " tip on ", "between ", "what's ", "hey jarvis ", " squared", " ago", "\n", "é"]


def test_fuzz(caplog):
    random.seed(7)
    caplog.set_level(logging.ERROR)
    start = time.perf_counter()
    for _ in range(5000):
        text = "".join(random.choices(PIECES, k=random.randint(0, 25)))
        answers.answer(text, now=NOW)
        answers.needs_rates(text)
    assert time.perf_counter() - start < 5
    # answer() swallows bugs so the command bar survives; here they must show.
    assert not caplog.records


def test_import_is_light():
    """A fresh Python, with the standard modules already loaded, as inside Jarvis."""
    code = ("import dataclasses, datetime, decimal, json, logging, pathlib, re, time, zoneinfo\n"
            "start = time.perf_counter()\n"
            "import jarvis.answers, sys\n"
            "print(time.perf_counter() - start, 'numpy' in sys.modules, 'jarvis.config' in sys.modules,"
            " 'jarvis.net' in sys.modules)")
    root = Path(__file__).resolve().parent.parent
    runs = [subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True,
                           check=True).stdout.split() for _ in range(3)]
    assert all(run[1:] == ["False", "False", "False"] for run in runs)
    assert min(float(run[0]) for run in runs) < 0.1  # generous: a busy test machine


def test_name_codes_cannot_be_typed():
    assert answers.answer("5 \x010\x02 in \x011\x02") is None
    assert not answers.needs_rates("5 \x010\x02 in \x011\x02")


def test_speed():
    texts = [c[0] for c in CASES] + NONE
    times = []
    for text in texts:
        start = time.perf_counter()
        answers.answer(text, now=NOW)
        times.append(time.perf_counter() - start)
    assert statistics.median(times) < 0.005
