"""
info.py: weather, news and markets. The pieces of a morning briefing.

All free, no API keys:
- Weather: Open-Meteo (open-meteo.com), a free forecast API.
- News: Google News RSS feeds. RSS is a plain XML list of headlines that
  news sites publish for feed readers; Python's built-in XML parser reads it.
- Markets: Yahoo Finance's chart endpoint, called directly (one request,
  ~0.2 s). Per-thread requests.Session keeps HTTPS connections warm while
  remaining thread-safe during parallel morning briefings.
"""

import threading
import xml.etree.ElementTree as ET
from urllib.parse import quote_plus

import requests

from jarvis import config
from jarvis.tools.schema import tool

_WEATHER_WORDS = {
    0: "clear", 1: "mostly clear", 2: "partly cloudy", 3: "overcast", 45: "foggy", 48: "foggy",
    51: "light drizzle", 53: "drizzle", 55: "heavy drizzle", 61: "light rain", 63: "rain",
    65: "heavy rain", 80: "rain showers", 81: "rain showers", 82: "heavy showers",
    95: "thunderstorms", 96: "thunderstorms with hail", 99: "thunderstorms with hail",
}

_MARKET_ALIASES = {
    "nifty": "^NSEI", "nifty 50": "^NSEI", "sensex": "^BSESN", "bank nifty": "^NSEBANK",
    "nifty bank": "^NSEBANK", "nasdaq": "^IXIC", "s&p 500": "^GSPC", "dow": "^DJI",
    "gold": "GC=F", "crude": "CL=F", "bitcoin": "BTC-USD", "usd inr": "INR=X", "dollar": "INR=X",
}

# Thread-local HTTP sessions: fast keep-alive AND thread-safe when brain.py
# runs get_weather + get_news + get_market concurrently.
_tls = threading.local()
_places_lock = threading.Lock()
_places: dict[str, dict] = {}


def _http() -> requests.Session:
    sess = getattr(_tls, "http", None)
    if sess is None:
        sess = requests.Session()
        _tls.http = sess
    return sess


def _yahoo() -> requests.Session:
    sess = getattr(_tls, "yahoo", None)
    if sess is None:
        sess = requests.Session()
        sess.headers["User-Agent"] = "Mozilla/5.0"
        _tls.yahoo = sess
    return sess


def _locate(place: str) -> dict | None:
    key = place.lower()
    with _places_lock:
        if key in _places:
            return _places[key]
    resp = _http().get(
        "https://geocoding-api.open-meteo.com/v1/search", params={"name": place, "count": 1}, timeout=10
    )
    resp.raise_for_status()
    geo = resp.json()
    if not geo.get("results"):
        return None
    loc = geo["results"][0]
    with _places_lock:
        _places[key] = loc
    return loc


def get_weather(place: str = "") -> str:
    place = place or config.CITY
    loc = _locate(place)
    if loc is None:
        return f"I couldn't find a place called {place}."
    resp = _http().get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": loc["latitude"], "longitude": loc["longitude"], "timezone": "auto",
            "current": "temperature_2m,apparent_temperature,weather_code",
            "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max",
            "forecast_days": 1,
        },
        timeout=10,
    )
    resp.raise_for_status()
    data = resp.json()
    now, day = data["current"], data["daily"]
    words = _WEATHER_WORDS.get(now["weather_code"], "mixed")
    return (
        f"{loc['name']}: {words}, {round(now['temperature_2m'])}°C "
        f"(feels {round(now['apparent_temperature'])}°C). Today {round(day['temperature_2m_min'][0])} to "
        f"{round(day['temperature_2m_max'][0])}°C, {day['precipitation_probability_max'][0]}% chance of rain."
    )


def get_news(topic: str = "", count: int = 5) -> str:
    edition = "hl=en-IN&gl=IN&ceid=IN:en"
    url = (
        f"https://news.google.com/rss/search?q={quote_plus(topic)}&{edition}"
        if topic else f"https://news.google.com/rss?{edition}"
    )
    resp = _http().get(url, timeout=10)
    resp.raise_for_status()
    titles = [t for item in ET.fromstring(resp.text).iter("item") if (t := item.findtext("title"))][:count]
    if not titles:
        return f"No news found{' about ' + topic if topic else ''}."
    return " | ".join(titles)


def get_market(name: str) -> str:
    symbol = _MARKET_ALIASES.get(name.strip().lower(), name.strip().upper())
    response = _yahoo().get(
        f"https://query1.finance.yahoo.com/v8/finance/chart/{quote_plus(symbol)}",
        params={"range": "5d", "interval": "1d"},
        timeout=10,
    )
    response.raise_for_status()
    chart = response.json().get("chart") or {}
    if chart.get("error"):
        err = chart["error"]
        raise RuntimeError(f"Yahoo Finance error for {symbol}: {err.get('description') or err}")
    results = chart.get("result")
    if not results:
        raise RuntimeError(f"No market data returned by Yahoo Finance for '{symbol}'.")
    result = results[0]
    price = result["meta"]["regularMarketPrice"]
    closes = [c for c in result["indicators"]["quote"][0]["close"][:-1] if c is not None]
    if not closes or closes[-1] == 0:
        return f"Got a price for {symbol} ({price:,.2f}) but no valid previous close to compare."
    prev = closes[-1]
    change = (price - prev) / prev * 100
    return f"{name} ({symbol}): {price:,.2f}, {'up' if change >= 0 else 'down'} {abs(change):.2f}% today."


TOOLS = [
    (
        tool("get_weather", "Current weather and today's forecast.", {"place": {"type": "string", "description": "City; default the user's city"}}),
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
