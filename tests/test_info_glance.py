"""Weather and market cards, the short memory, and the no-model wording. net.get is faked: no internet."""

import json
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from jarvis import glance, info_phrases, instant, net
from jarvis.tools import info

IST = ZoneInfo("Asia/Kolkata")


@pytest.fixture(autouse=True)
def cards(monkeypatch):
    """Every test starts with an empty memory and collects the cards that would be shown."""
    info._cache.clear()
    info._places.clear()
    shown: list = []
    monkeypatch.setattr(glance, "_sink", shown.append)
    return shown


def _page(body: dict) -> net.Page:
    return net.Page(200, {"Content-Type": "application/json"}, json.dumps(body).encode(), [], False)


# --- weather ---------------------------------------------------------------------
def _forecast(code=61, is_day=1, chance=40):
    hours = [f"2026-12-{d}T{h:02d}:00" for d in (30, 31) for h in range(24)]
    return {
        "current": {"time": "2026-12-30T16:15", "temperature_2m": 24.2, "apparent_temperature": 25.4,
                    "weather_code": code, "is_day": is_day},
        "hourly": {"time": hours, "temperature_2m": list(range(48))},
        "daily": {"time": ["2026-12-30", "2026-12-31"], "weather_code": [code, 3],
                  "temperature_2m_min": [19.2, 18.0], "temperature_2m_max": [28.3, 27.0],
                  "precipitation_probability_max": [chance, 10]},
    }


def _fake_weather(monkeypatch, forecast):
    calls = []

    def get(url, **k):
        calls.append(url)
        if "geocoding" in url:
            found = k["fields"]["name"] != "Nowhere"
            return _page({"results": [{"name": "Bengaluru", "latitude": 12.9, "longitude": 77.6}]} if found else {})
        return _page(forecast)

    monkeypatch.setattr(net, "get", get)
    return calls


def test_weather_today_text_card_and_memory(monkeypatch, cards):
    calls = _fake_weather(monkeypatch, _forecast())
    text = info.get_weather("Bengaluru")
    assert text == "Bengaluru: light rain, 24°C (feels 25°C). Today 19 to 28°C, 40% chance of rain."
    card = cards[0]
    assert (card.value, card.label, card.icon) == ("24°", "Bengaluru", "rain")
    assert card.detail == "Light rain, 19° to 28°, 40% rain"
    assert card.trend == tuple(range(16, 28))  # 12 hours from 16:00
    # Tomorrow comes from the same download, and the card still shows.
    assert info.get_weather("Bengaluru", "tomorrow") == "Bengaluru tomorrow: overcast, 18 to 27°C, 10% chance of rain."
    assert cards[1].value == "27°" and cards[1].trend == tuple(range(24, 48)) and cards[1].icon == "cloud"
    assert len(calls) == 2  # one geocoding, one forecast


def test_weather_memory_expires(monkeypatch):
    calls = _fake_weather(monkeypatch, _forecast())
    info.get_weather("Bengaluru")
    now = time.monotonic()
    monkeypatch.setattr(info.time, "monotonic", lambda: now + 301)
    info.get_weather("Bengaluru")
    assert len(calls) == 3


@pytest.mark.parametrize("code,is_day,icon", [
    (0, 1, "sun"), (0, 0, "moon"), (3, 0, "cloud"), (45, 1, "fog"), (80, 1, "rain"), (75, 1, "snow"),
    (66, 1, "rain"), (99, 1, "storm"), (1234, 1, ""),
])
def test_icons(code, is_day, icon):
    assert info._icon(code, is_day) == icon


def test_weather_failures(monkeypatch, cards):
    _fake_weather(monkeypatch, _forecast())
    assert info.get_weather("Nowhere") == "I couldn't find a place called Nowhere."
    assert not info_phrases.worked("get_weather", "I couldn't find a place called Nowhere.")
    with pytest.raises(ValueError):
        info.get_weather("Bengaluru", "friday")
    assert not cards


def test_prefetch(monkeypatch, capsys):
    calls = _fake_weather(monkeypatch, _forecast())
    info.prefetch_weather().join(5)
    info.get_weather()
    assert len(calls) == 2

    def down(*a, **k):
        raise OSError("offline")

    info._cache.clear()
    monkeypatch.setattr(net, "get", down)
    info.prefetch_weather().join(5)  # must not raise
    assert "prefetch failed" in capsys.readouterr().out


# --- markets ---------------------------------------------------------------------
def _chart(closes, price, stamp=None, **meta):
    stamp = stamp or int(datetime.now(IST).timestamp())
    return {"chart": {"result": [{
        "meta": {"regularMarketPrice": price, "exchangeTimezoneName": "Asia/Kolkata", "currency": "INR", **meta},
        "timestamp": [stamp - 86400 * i for i in range(len(closes) - 1, -1, -1)],
        "indicators": {"quote": [{"close": closes}]},
    }]}}


def _fake_market(monkeypatch, daily, intraday):
    calls = []

    def get(url, **k):
        calls.append(k["fields"]["range"])
        if k["fields"]["range"] == "1d":
            if isinstance(intraday, Exception):
                raise intraday
            return _page(intraday)
        return _page(daily)

    monkeypatch.setattr(net, "get", get)
    return calls


def test_market_card_and_memory(monkeypatch, cards):
    calls = _fake_market(monkeypatch, _chart([24000.0, 24210.1, 24312.4], 24312.4),
                         _chart([24250.0, None, 24300.0, 24312.4], 24312.4))
    text = info.get_market("nifty")
    assert text == "nifty (^NSEI): 24,312.40, up 0.42% today."
    card = cards[0]
    assert (card.value, card.label, card.delta, card.good) == ("24,312.40", "Nifty 50", "+0.42%", True)
    assert card.detail == "Previous close 24,210.10"  # an index: no currency sign
    assert card.trend == (24250.0, 24300.0, 24312.4)
    assert info.get_market("nifty") == text and len(cards) == 2 and len(calls) == 2
    assert info_phrases.say("get_market", text) == "Nifty 50 is at 24,312.40, up 0.42% today."


def test_market_without_intraday_still_answers(monkeypatch, cards, capsys):
    calls = _fake_market(monkeypatch, _chart([100.0, 90.0], 90.0, shortName="Reliance Industries"), OSError("x"))
    assert info.get_market("reliance.ns") == "reliance.ns (RELIANCE.NS): 90.00, down 10.00% today."
    card = cards[0]
    assert card.trend == (100.0, 90.0) and card.good is False and card.label == "Reliance Industries"
    assert card.detail == "Previous close ₹100.00"
    assert "no intraday line" in capsys.readouterr().out
    info.get_market("reliance.ns")
    assert len(calls) == 4  # not remembered without its line


def test_market_closed_does_not_say_today(monkeypatch, cards):
    old = int(datetime(2026, 12, 24, 10, 0, tzinfo=IST).timestamp())
    _fake_market(monkeypatch, _chart([100.0, 101.0], 101.0, stamp=old), _chart([100.0, 101.0], 101.0))
    text = info.get_market("sensex")
    assert text == "sensex (^BSESN): 101.00, up 1.00% at the last close (Thu 24 Dec)."
    assert cards[0].detail.startswith("At the last close, Thu 24 Dec.")
    assert info_phrases.worked("get_market", text)
    assert info_phrases.say("get_market", text) == "Sensex closed at 101.00 on Thu 24 Dec, up 1.00%."


def test_market_without_previous_close(monkeypatch, cards):
    _fake_market(monkeypatch, _chart([5.0], 5.0), _chart([5.0, 5.0], 5.0))
    text = info.get_market("X")
    assert "no valid previous close" in text and not info_phrases.worked("get_market", text) and not cards


# --- wording ---------------------------------------------------------------------
@pytest.mark.parametrize("said,expected", [
    ("weather", ("get_weather", {})),
    ("What's the weather?", ("get_weather", {})),
    ("what's the weather like right now", ("get_weather", {})),
    ("weather tomorrow", ("get_weather", {"when": "tomorrow"})),
    ("what's tomorrow's weather", ("get_weather", {"when": "tomorrow"})),
    ("weather in Delhi", ("get_weather", {"place": "Delhi"})),
    ("how's the weather in New York today", ("get_weather", {"place": "New York"})),
    ("Jarvis, how hot is it?", ("get_weather", {})),
    ("nifty", ("get_market", {"name": "nifty"})),
    ("how's nifty", ("get_market", {"name": "nifty"})),
    ("how is nifty doing", ("get_market", {"name": "nifty"})),
    ("sensex today", ("get_market", {"name": "sensex"})),
    ("bank nifty", ("get_market", {"name": "bank nifty"})),
    ("price of gold", ("get_market", {"name": "gold"})),
    ("what's the price of bitcoin", ("get_market", {"name": "bitcoin"})),
    ("bitcoin price", ("get_market", {"name": "bitcoin"})),
    ("is it going to rain", None),
    ("how's reliance doing", None),
    ("gold", None),
    ("dollar", None),
    ("how's gold", None),
    ("bitcoin", None),
    ("what is bitcoin", None),
    ("what is sensex", None),
    ("weather in the morning", None),
    ("weather in two days", None),
    ("weather in delhi next week", None),
    ("weather today and tomorrow", None),
    ("open nifty", None),
    ("weather in delhi and play music", None),
])
def test_match(said, expected):
    assert info_phrases.match(instant._normalise(said)) == expected


def test_say_weather():
    today = "Bengaluru: light rain, 24°C (feels 25°C). Today 19 to 28°C, 40% chance of rain."
    assert info_phrases.say("get_weather", today) == "24 degrees and light rain in Bengaluru, up to 28 today."
    tomorrow = "Bengaluru tomorrow: overcast, 18 to 27°C, 10% chance of rain."
    assert info_phrases.say("get_weather", tomorrow) == (
        "Tomorrow in Bengaluru: overcast, 18 to 27 degrees, 10% chance of rain.")
