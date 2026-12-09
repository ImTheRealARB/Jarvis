"""
spotify.py: control Spotify playback, on the laptop's Spotify app by default.
"""

import os
import random
import time

import spotipy
from spotipy.exceptions import SpotifyException
from spotipy.oauth2 import SpotifyOAuth

from jarvis import config
from jarvis.tools.schema import tool

_SCOPES = (
    "user-read-playback-state user-modify-playback-state "
    "user-read-currently-playing user-library-read"
)

_sp = spotipy.Spotify(
    auth_manager=SpotifyOAuth(
        client_id=config.SPOTIFY_CLIENT_ID,
        client_secret=config.SPOTIFY_CLIENT_SECRET,
        redirect_uri=config.SPOTIFY_REDIRECT_URI,
        scope=_SCOPES,
        cache_path=str(config.PROJECT_ROOT / ".spotify_cache"),
    )
)

_LAPTOP_WORDS = {"laptop", "computer", "pc", "desktop", "here", "speakers", "speaker"}
_APP_START_SECONDS = 15


def _laptop_device(devices: list) -> str | None:
    for d in devices:
        if d["type"] == "Computer":
            return d["id"]
    return None


def _start_desktop_app() -> str:
    os.startfile("spotify:")
    deadline = time.monotonic() + _APP_START_SECONDS
    while time.monotonic() < deadline:
        time.sleep(1)
        device_id = _laptop_device(_sp.devices()["devices"])
        if device_id:
            return device_id
    raise RuntimeError(
        f"Opened the Spotify app but it didn't show up as a device within {_APP_START_SECONDS} s. "
        "Is it signed in?"
    )


def _find_device(name: str | None) -> str:
    devices = _sp.devices()["devices"]
    wanted = (name or "laptop").strip().lower()

    if wanted in _LAPTOP_WORDS:
        return _laptop_device(devices) or _start_desktop_app()

    for d in devices:
        if wanted in d["name"].lower():
            return d["id"]
    names = ", ".join(f"{d['name']} ({d['type']})" for d in devices) or "none"
    raise RuntimeError(f"No Spotify device matching '{wanted}'. Available: {names}")


def spotify_devices() -> str:
    devices = _sp.devices()["devices"]
    if not devices:
        return "No Spotify devices are awake right now."
    return "; ".join(f"{d['name']} ({d['type']}{', playing' if d['is_active'] else ''})" for d in devices)


def spotify_play_liked(device: str | None = None, shuffle: bool = True) -> str:
    uris = []
    for offset in range(0, 200, 50):
        page = _sp.current_user_saved_tracks(limit=50, offset=offset)
        uris += [item["track"]["uri"] for item in page["items"] if item.get("track")]
        if not page["next"]:
            break
    if not uris:
        return "Your Liked Songs is empty."
    if shuffle:
        random.shuffle(uris)
    device_id = _find_device(device)
    _sp.start_playback(device_id=device_id, uris=uris[:100])
    return f"Playing your Liked Songs{' on shuffle' if shuffle else ''}."


def spotify_play(query: str, kind: str = "track", device: str | None = None) -> str:
    results = _sp.search(q=query, type=kind, limit=3)
    items = [it for it in results[f"{kind}s"]["items"] if it]
    if not items:
        return f"Nothing found on Spotify for '{query}'."
    item = items[0]
    device_id = _find_device(device)
    if kind == "track":
        _sp.start_playback(device_id=device_id, uris=[item["uri"]])
    else:
        _sp.start_playback(device_id=device_id, context_uri=item["uri"])
    return f"Playing {kind} '{item['name']}'."


def spotify_control(action: str) -> str:
    """Pause, resume, skip forward or go back."""
    actions = {
        "pause": _sp.pause_playback,
        "resume": _sp.start_playback,
        "next": _sp.next_track,
        "previous": _sp.previous_track,
    }
    try:
        actions[action]()
    except SpotifyException as e:
        if action == "resume" and e.http_status == 404:
            _sp.start_playback(device_id=_find_device(None))
        else:
            raise
    return f"Done: {action}."


def spotify_now_playing() -> str:
    current = _sp.current_playback()
    if not current or not current.get("item"):
        return "Nothing is playing."
    item = current["item"]
    artists = ", ".join(a["name"] for a in item["artists"])
    return f"'{item['name']}' by {artists} on {current['device']['name']}."


TOOLS = [
    (
        tool(
            "spotify_play",
            "Play music on Spotify. Use kind='artist' or 'playlist' when the user names one.",
            {
                "query": {"type": "string", "description": "What to search for"},
                "kind": {"type": "string", "enum": ["track", "artist", "album", "playlist"]},
                "device": {
                    "type": "string",
                    "description": "Where to play: leave empty for the laptop's Spotify app (default, opened if needed), or another device's name",
                },
            },
            ["query"],
        ),
        spotify_play,
    ),
    (
        tool(
            "spotify_play_liked",
            "Play the user's Liked Songs. Default device is the laptop's Spotify app (opened if needed).",
            {
                "device": {"type": "string", "description": "Leave empty for the laptop (default), or another device's name"},
                "shuffle": {"type": "boolean"},
            },
        ),
        spotify_play_liked,
    ),
    (tool("spotify_devices", "List the Spotify speakers and apps that are available."), spotify_devices),
    (
        tool(
            "spotify_control",
            "Pause, resume, skip to next, or go to previous track.",
            {"action": {"type": "string", "enum": ["pause", "resume", "next", "previous"]}},
            ["action"],
        ),
        spotify_control,
    ),
    (tool("spotify_now_playing", "Say what song is playing right now."), spotify_now_playing),
]
