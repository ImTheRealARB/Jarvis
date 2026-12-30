"""
info.py: weather, news and markets. The pieces of a morning briefing.

All free, no API keys:
- Weather: Open-Meteo (open-meteo.com), a free forecast API.
- News: Google News RSS feeds. RSS is a plain XML list of headlines that
  news sites publish for feed readers; Python's built-in XML parser reads it.
- Markets: Yahoo Finance's chart endpoint, called directly (one request,
  ~0.2 s).
Weather and market answers also put a card on screen (jarvis/glance.py): the
text is for the model and the voice, the card is for the eyes.
All three go through the shared connection pool in jarvis/net.py: warm
connections reused across calls and threads (parallel morning briefings
included), and no `requests` library at startup (AUDIT-2026-12-17 M5).
"""

import threading
import time
import xml.etree.ElementTree as ET
from datetime import datetime
from urllib.parse import quote_plus
from zoneinfo import ZoneInfo

from jarvis import config, glance, net
from jarvis.info_phrases import _MARKET_ALIASES, NICE_NAMES
from jarvis.tools.schema import tool

_WEATHER_WORDS = {
    0: "clear", 1: "mostly clear", 2: "partly cloudy", 3: "overcast", 45: "foggy", 48: "foggy",
    51: "light drizzle", 53: "drizzle", 55: "heavy drizzle", 61: "light rain", 63: "rain",
    65: "heavy rain", 80: "rain showers", 81: "rain showers", 82: "heavy showers",
    95: "thunderstorms", 96: "thunderstorms with hail", 99: "thunderstorms with hail",
    56: "freezing drizzle", 57: "freezing drizzle", 66: "freezing rain", 67: "freezing rain",
    71: "light snow", 73: "snow", 75: "heavy snow", 77: "snow grains", 85: "snow showers", 86: "snow showers",
}

_places_lock = threading.Lock()
_places: dict[str, dict] = {}
_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
_YAHOO_URL = "https://query1.finance.yahoo.com/v8/finance/chart/"
_YAHOO_HEADERS = {"User-Agent": "Mozilla/5.0"}  # Yahoo refuses requests without a browser-like name
_CURRENCY_SIGNS = {"INR": "₹", "USD": "$", "EUR": "€", "GBP": "£"}

# Short memory of recent answers, so asking twice does not fetch twice.
# Weather barely moves in 5 minutes; a price is only reused for 20 seconds, so
# "today" and the number stay true enough to say. The key starts with the web
# address asked, and only successful answers are kept.
_WEATHER_SECONDS = 300
_MARKET_SECONDS = 20
_cache_lock = threading.Lock()  # tools run in parallel threads
_cache: dict[tuple, tuple[float, object]] = {}  # key -> (when stored, value)


def _cached(key: tuple, seconds: float):
    with _cache_lock:
        entry = _cache.get(key)
    # monotonic() is a clock that never jumps when Windows corrects the time.
    return entry[1] if entry and time.monotonic() - entry[0] < seconds else None


def _remember(key: tuple, value) -> None:
    with _cache_lock:
        _cache[key] = (time.monotonic(), value)


def _locate(place: str) -> dict | None:
    key = place.lower()
    with _places_lock:
        if key in _places:
            return _places[key]
    geo = net.get("https://geocoding-api.open-meteo.com/v1/search", fields={"name": place, "count": 1}).json()
    if not geo.get("results"):
        return None
    loc = geo["results"][0]
    with _places_lock:
        _places[key] = loc
    return loc


def _icon(code: int, is_day: int) -> str:
    """The card's little picture for an Open-Meteo weather code ("" if the code is unknown)."""
    if code in (0, 1):
        return "sun" if is_day else "moon"
    if code in (2, 3):
        return "cloud"
    if code in (45, 48):
        return "fog"
    if code in (71, 73, 75, 77, 85, 86):
        return "snow"
    if code in (95, 96, 99):
        return "storm"
    return "rain" if code in _WEATHER_WORDS else ""


def _forecast(loc: dict) -> dict:
    """Today, tomorrow and the hourly temperatures for one place, from memory if under 5 minutes old."""
    key = (_FORECAST_URL, loc["latitude"], loc["longitude"])
    data = _cached(key, _WEATHER_SECONDS)
    if data is None:
        # One request holds everything either question needs. Two days even for
        # "today": the next 12 hours can run past midnight.
        data = net.get(
            _FORECAST_URL,
            fields={
                "latitude": loc["latitude"], "longitude": loc["longitude"], "timezone": "auto",
                "current": "temperature_2m,apparent_temperature,weather_code,is_day",
                "hourly": "temperature_2m",
                "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max",
                "forecast_days": 2,
            },
        ).json()
        _remember(key, data)
    return data


def get_weather(place: str = "", when: str = "today") -> str:
    place = place or config.CITY
    when = when or "today"
    if when not in ("today", "tomorrow"):
        raise ValueError(f"when must be 'today' or 'tomorrow', not {when!r}")
    loc = _locate(place)
    if loc is None:
        return f"I couldn't find a place called {place}."
    data = _forecast(loc)
    now, day, hourly = data["current"], data["daily"], data["hourly"]
    i = 0 if when == "today" else 1  # which of the two days
    low, high = round(day["temperature_2m_min"][i]), round(day["temperature_2m_max"][i])
    chance = day["precipitation_probability_max"][i]  # Open-Meteo has none for some places
    rain_text = "" if chance is None else f", {chance}% chance of rain"
    rain_card = "" if chance is None else f", {chance}% rain"

    if when == "today":
        code, is_day = now["weather_code"], now["is_day"]
        words = _WEATHER_WORDS.get(code, "mixed")
        temp = round(now["temperature_2m"])
        value, label = f"{temp}°", loc["name"]
        text = (
            f"{loc['name']}: {words}, {temp}°C (feels {round(now['apparent_temperature'])}°C). "
            f"Today {low} to {high}°C{rain_text}."
        )
        # The line chart: from the current hour onwards. Times are local, like
        # "2026-12-30T16:00", so the first 13 characters are date and hour.
        ahead = [t for when_, t in zip(hourly["time"], hourly["temperature_2m"]) if when_[:13] >= now["time"][:13]]
        trend = ahead[:12]
    else:
        code, is_day = day["weather_code"][1], 1  # a whole day ahead: the daytime picture
        words = _WEATHER_WORDS.get(code, "mixed")
        value, label = f"{high}°", f"{loc['name']}, tomorrow"
        text = f"{loc['name']} tomorrow: {words}, {low} to {high}°C{rain_text}."
        trend = [t for when_, t in zip(hourly["time"], hourly["temperature_2m"]) if when_[:10] == day["time"][1]]

    glance.show(glance.Glance(
        value=value, label=label, detail=f"{words.capitalize()}, {low}° to {high}°{rain_card}",
        icon=_icon(code, is_day), trend=tuple(t for t in trend if t is not None),
    ))
    return text


def prefetch_weather() -> threading.Thread:
    """
    Fetch the home city's weather in the background, so the first "what's the
    weather" is answered from memory. Nobody is waiting on this, so a failure
    is only printed; the real question will try again and report its own error.
    """
    def work() -> None:
        try:
            loc = _locate(config.CITY)
            if loc is None:
                print(f"[info] weather prefetch: no place called {config.CITY}")
                return
            _forecast(loc)
        except Exception as e:  # any failure: this thread has no caller to raise to
            print(f"[info] weather prefetch failed: {type(e).__name__}: {e}")

    thread = threading.Thread(target=work, name="weather-prefetch", daemon=True)  # daemon: never holds up exit
    thread.start()
    return thread


def get_news(topic: str = "", count: int = 5) -> str:
    edition = "hl=en-IN&gl=IN&ceid=IN:en"
    url = (
        f"https://news.google.com/rss/search?q={quote_plus(topic)}&{edition}"
        if topic else f"https://news.google.com/rss?{edition}"
    )
    # Bytes straight to the XML parser: the feed declares its own encoding.
    titles = [t for item in ET.fromstring(net.get(url).data).iter("item") if (t := item.findtext("title"))][:count]
    if not titles:
        return f"No news found{' about ' + topic if topic else ''}."
    return " | ".join(titles)


def _chart(symbol: str, period: str, interval: str) -> dict:
    """One Yahoo chart: {"meta": ..., "timestamp": [...], "indicators": ...}. Raises if there is none."""
    chart = net.get(
        _YAHOO_URL + quote_plus(symbol), fields={"range": period, "interval": interval}, headers=_YAHOO_HEADERS,
    ).json().get("chart") or {}
    if chart.get("error"):
        err = chart["error"]
        raise RuntimeError(f"Yahoo Finance error for {symbol}: {err.get('description') or err}")
    results = chart.get("result")
    if not results:
        raise RuntimeError(f"No market data returned by Yahoo Finance for '{symbol}'.")
    return results[0]


def _closes(chart: dict) -> list[float]:
    """The prices in a chart, without the gaps Yahoo leaves as null."""
    return [c for c in chart["indicators"]["quote"][0].get("close", []) if c is not None]


def _stale_date(result: dict) -> str:
    """
    "Thu 24 Dec" if the latest daily bar is from before today at the exchange
    (weekend, holiday, not open yet), else "". Without this, "up 1% today"
    would describe an old session.
    """
    zone_name, stamps = result["meta"].get("exchangeTimezoneName"), result.get("timestamp")
    if not zone_name or not stamps:
        return ""  # Yahoo sends both for real symbols; with neither there is nothing to compare
    zone = ZoneInfo(zone_name)
    last = datetime.fromtimestamp(stamps[-1], zone).date()
    if last >= datetime.now(zone).date():
        return ""
    return f"{last:%a} {last.day} {last:%b}"


def get_market(name: str) -> str:
    symbol = _MARKET_ALIASES.get(name.strip().lower(), name.strip().upper())
    key = (_YAHOO_URL, name.strip())
    if hit := _cached(key, _MARKET_SECONDS):  # asked again within 20 s: same answer, same card
        text, card = hit
        glance.show(card)
        return text

    # Two requests at the same time: the 5-day daily one gives the price and the
    # previous close; the 5-minute one only draws the line on the card.
    intraday: dict = {}

    def fetch_line() -> None:
        try:
            intraday["trend"] = _closes(_chart(symbol, "1d", "5m"))
        except Exception as e:  # decoration only: log it, the answer must not depend on it
            print(f"[info] no intraday line for {symbol}: {type(e).__name__}: {e}")

    line = threading.Thread(target=fetch_line, name="market-line", daemon=True)
    line.start()

    result = _chart(symbol, "5d", "1d")
    meta = result["meta"]
    price = meta["regularMarketPrice"]
    # Previous close = the last daily bar before the latest one. Not the "meta"
    # previous-close fields: they have given a wrong number before.
    closes = [c for c in result["indicators"]["quote"][0]["close"][:-1] if c is not None]
    if not closes or closes[-1] == 0:
        return f"Got a price for {symbol} ({price:,.2f}) but no valid previous close to compare."
    prev = closes[-1]
    change = (price - prev) / prev * 100
    old = _stale_date(result)
    when = f"at the last close ({old})" if old else "today"
    text = f"{name} ({symbol}): {price:,.2f}, {'up' if change >= 0 else 'down'} {abs(change):.2f}% {when}."

    line.join(timeout=0.12)  # both started together, so it is normally nearly done; an answer never waits for a picture
    if line.is_alive():
        print(f"[info] intraday line for {symbol} too slow; drawing the daily closes")
    trend = intraday.get("trend") or []
    if len(trend) < 2:
        trend = _closes(result)  # the daily closes: a shorter story, but a true one
    # An index is measured in points, so it gets no currency sign.
    sign = "" if symbol.startswith("^") else _CURRENCY_SIGNS.get(meta.get("currency"), "")
    detail = f"Previous close {sign}{prev:,.2f}"
    if old:
        detail = f"At the last close, {old}. {detail}"
    card = glance.Glance(
        value=f"{price:,.2f}", label=NICE_NAMES.get(symbol) or meta.get("shortName") or symbol,
        delta=f"{change:+.2f}%", good=change >= 0, detail=detail, trend=tuple(trend),
    )
    glance.show(card)
    # A card drawn without its intraday line is not kept, so the next ask tries for the line again.
    if len(intraday.get("trend") or []) >= 2:
        _remember(key, (text, card))
    return text


TOOLS = [
    (
        tool(
            "get_weather",
            "Current weather and today's or tomorrow's forecast.",
            {"place": {"type": "string", "description": "City; default the user's city"},
             "when": {"type": "string", "enum": ["today", "tomorrow"]}},
        ),
        get_weather,
    ),
    (
        tool(
            "get_news",
            "Latest news headlines, India edition, optionally about a topic.",
            {"topic": {"type": "string", "description": "e.g. 'markets', 'AI', 'cricket'; empty = top stories"},
             "count": {"type": "integer"}},
        ),
        get_news,
    ),
    (
        tool(
            "get_market",
            "Price and today's change for an index or stock. Accepts 'nifty', 'sensex', 'bank nifty', "
            "'gold', 'bitcoin', 'usd inr', or a Yahoo symbol: NSE stocks end in .NS (RELIANCE.NS, "
            "TCS.NS, ETERNAL.NS for Zomato), US stocks plain (AAPL).",
            {"name": {"type": "string"}},
            ["name"],
        ),
        get_market,
    ),
]
