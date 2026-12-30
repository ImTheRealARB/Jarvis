"""Pointing Jarvis at an app: tags ("@Spotify ..."), mentions ("in Spotify ...") and the app icons."""

import json
import time
from unittest import mock

import numpy as np
import pytest
from PIL import Image

from jarvis import brain, decide, instant, suggest, tags
from jarvis.tools import desktop, windows
from jarvis.voice import app_icons, hud

NAMES = ["Spotify", "Notepad", "Notepad++", "Word", "WordPad", "Visual Studio Code", "Brave", "Instagram", "Weather", "Excel", "Paint"]
APPS = {n.lower(): n for n in NAMES}


@pytest.fixture(autouse=True)
def parts(monkeypatch):
    monkeypatch.setattr(suggest, "_available", {"open_app"})
    monkeypatch.setattr(suggest, "_apps", lambda: APPS)
    monkeypatch.setattr(suggest, "_open_apps", lambda: ["Brave", "Spotify"])
    monkeypatch.setattr(desktop, "_app_names", dict(APPS))
    monkeypatch.setattr(app_icons, "_icons", {})


# --- finding tags in text -----------------------------------------------------------------
@pytest.mark.parametrize("text, names", [
    ("@Spotify create a playlist", ["Spotify"]),
    ("@spotify", ["Spotify"]),
    ("put @brave on the left and @visual studio code on the right", ["Brave", "Visual Studio Code"]),
    ("@notepad++ open a new tab", ["Notepad++"]),  # the longest name wins
    ("@notepad, new file", ["Notepad"]),
    ("@wordy", []),
    ("write to me@spotify.com", []),
    ("tell @john hello", []),
])
def test_tags_in_text(text, names):
    assert [t.name for t in tags.find(text, APPS)] == names


def test_a_tagged_request_reads_as_a_plain_sentence():
    text = "put @brave on the left  and @spotify on the right"
    assert tags.without_marks(text, tags.find(text, APPS)) == "put Brave on the left and Spotify on the right"


# --- the typing box -------------------------------------------------------------------------
def test_typing_a_tag_offers_apps_and_choosing_one_sends_nothing():
    rows = suggest.find("@wor")
    assert [r.title for r in rows] == ["Word", "WordPad"]
    assert (rows[0].run, rows[0].fill, rows[0].sure) == ("", "@Word ", True)


def test_the_sign_alone_offers_the_open_apps():
    assert [r.title for r in suggest.find("@")] == ["Brave", "Spotify"]


def test_a_tag_can_be_added_in_front_of_what_is_there():
    row = suggest.find("@spocreate a playlist", caret=4)[0]
    assert row.fill == "@Spotify create a playlist" and row.fill[:row.caret] == "@Spotify "


def test_a_finished_tag_offers_no_more_apps():
    assert suggest.find("@Spotify create a playlist") == []
    assert suggest.find("@john hello") == []


def test_tab_on_an_app_makes_a_tag_and_enter_still_opens_it():
    row = suggest.find("spo")[0]
    assert (row.run, row.fill) == ("open Spotify", "@Spotify ")


# --- an app named in ordinary words ------------------------------------------------------------
@pytest.mark.parametrize("text, name, sure", [
    ("Spotify, create a playlist", "Spotify", True),
    ("Spotify create a playlist.", "Spotify", True),
    ("Hey Jarvis, Spotify, make me a playlist", "Spotify", True),
    ("Word, count the words", "Word", True),
    ("In Spotify, create a playlist", "Spotify", False),
    ("Create a playlist in Spotify.", "Spotify", False),
    ("Make a new file in the Visual Studio Code app", "Visual Studio Code", False),
])
def test_mentions(text, name, sure):
    assert tags.mention(text, APPS) == tags.Mention(name, sure)


@pytest.mark.parametrize("text", [
    "Word count of this page", "Weather in London", "Paint a picture of a cat", "Spotify", "I love Spotify",
    "Play it, but not in Spotify", "Don't open that in Word", "How many rows fit in Excel?", "What is Spotify",
    "Create a playlist", "", "Jarvis", "In a word, no",
])
def test_ordinary_words_are_no_mention(text):
    assert tags.mention(text, APPS) is None


def test_websites_are_not_taken_from_ordinary_words():
    # Reels belong in the browser, also when an Instagram app is installed.
    assert tags.mention("Scroll reels on Instagram", APPS, never=instant.SITES) is None


# --- what the brain does with it ------------------------------------------------------------------
def ask(text, open_now=(), **options):
    """One request against a scripted model. Returns (answer, apps brought forward, what each round's messages were)."""
    went, rounds = [], []

    def stream(messages, tools, session, on_sentence, clock=None, answer_now=False):
        rounds.append([dict(m) for m in messages])
        return {"role": "assistant", "content": "Done by the model."}

    def use_app(app):
        went.append(app)
        return f"Switched to {app}."

    functions = {"use_app": use_app, "open_app": lambda name: went.append(name) or f"Opened {name}; its window is in front."}
    with mock.patch.object(brain, "_stream_round", stream), mock.patch.dict(brain.TOOL_FUNCTIONS, functions), \
         mock.patch.object(windows, "is_open", lambda name: name in open_now), mock.patch.object(brain, "_conversations", {}):
        return brain.ask(text, session_id="tags", **options), went, rounds


def test_the_tagged_app_is_in_front_before_the_model_is_asked():
    answer, went, rounds = ask("@spotify create a playlist called Rain")
    assert went == ["Spotify"] and len(rounds) == 1 and answer == "Done by the model."
    request = next(m["content"] for m in rounds[0] if m["role"] == "user")
    assert request.startswith("Spotify create a playlist called Rain\n(I tagged Spotify")
    assert rounds[0][-1] == {"role": "tool", "tool_call_id": mock.ANY, "content": "Switched to Spotify."}


def test_a_tag_on_its_own_only_goes_to_the_app():
    answer, went, rounds = ask("@Spotify ")
    assert (answer, went, rounds) == ("Switched to Spotify.", ["Spotify"], [])


def test_a_fixed_phrase_with_a_tag_needs_no_model():
    with mock.patch.object(instant, "known_apps", set(APPS)):
        assert ask("open @spotify")[1:] == (["spotify"], [])


def test_with_two_tags_neither_app_is_brought_forward():
    _, went, rounds = ask("compare @word with @excel")
    assert went == [] and "Word, Excel" in rounds[0][-1]["content"]


def test_spoken_mentions():
    assert ask("Spotify, create a playlist")[1] == ["Spotify"]
    assert ask("Create a playlist in Spotify", open_now=["Spotify"])[1] == ["Spotify"]
    assert ask("Create a playlist in Spotify")[1] == []  # not open: the model decides whether to open it
    assert ask("Tell me a joke")[1] == []


def test_talk_that_was_not_for_jarvis_moves_no_window():
    # "Spotify, play..." overheard in the follow-up window: the check comes before anything happens.
    def no():
        raise decide.NotForJarvis

    went = []
    with mock.patch.dict(brain.TOOL_FUNCTIONS, {"use_app": lambda app: went.append(app) or "Switched to it."}), \
         mock.patch.object(brain, "_conversations", {}), pytest.raises(decide.NotForJarvis):
        brain.ask("Spotify, play something", session_id="gate", gate=no)
    assert went == []


# --- which window belongs to an app -----------------------------------------------------------------
@pytest.mark.parametrize("program, title, yes", [
    ("spotify.exe", "Rainy Day - Some Artist", True),
    ("applicationframehost.exe", "Spotify", True),
    ("brave.exe", "Spotify", True),                       # installed from the browser: it has its own window
    ("brave.exe", "Listen now - Spotify", False),          # a tab about it
    ("notepad.exe", "spotify ideas.txt - Notepad", False),
])
def test_which_window_is_the_app(program, title, yes):
    assert windows._is_app(program, title, "Spotify", windows._programs_of("Spotify")) is yes


# --- icons --------------------------------------------------------------------------------------------
RED = Image.new("RGBA", (64, 64), (255, 0, 0, 255))


def test_icons_are_fetched_once_and_then_read_from_disk(monkeypatch, tmp_path):
    asked = []
    monkeypatch.setattr(app_icons, "FILE", tmp_path / "icons.npz")
    monkeypatch.setattr(app_icons, "fetch", lambda app_id: asked.append(app_id) or RED)
    app_icons.load({"spotify": "id1", "word": "id2"})
    app_icons._icons.clear()
    app_icons.load({"spotify": "id1", "word": "id2", "brave": "id3"})  # one new app
    assert asked == ["id1", "id2", "id3"]
    assert np.asarray(app_icons.get("Spotify", 22))[11, 11].tolist() == [255, 0, 0, 255]


def test_an_app_without_an_icon_and_a_damaged_file_are_no_problem(monkeypatch, tmp_path, capsys):
    def fetch(app_id):
        raise OSError("no icon")

    monkeypatch.setattr(app_icons, "FILE", tmp_path / "icons.npz")
    app_icons.FILE.write_bytes(b"oops")
    monkeypatch.setattr(app_icons, "fetch", fetch)
    app_icons.load({"spotify": "id1"})
    assert app_icons.get("Spotify", 22) is None
    assert "can't be read" in capsys.readouterr().out


def _red_pixels(card):
    picture = np.asarray(hud.render_preview("listening", card))
    return int(((picture[..., 0] > 200) & (picture[..., 1] < 60) & (picture[..., 2] < 60)).sum())


def test_the_icon_shows_in_the_row_and_in_the_tag():
    row = hud.Card(kind="input", text="spo", caret=3, results=(hud.Result("app", "Spotify", "open Spotify"),))
    text = "@Spotify create"
    tag = hud.Card(kind="input", text=text, caret=15, tags=tags.find(text, APPS))
    assert _red_pixels(row) == _red_pixels(tag) == 0
    app_icons._icons["spotify"] = RED
    assert _red_pixels(row) > 300 and _red_pixels(tag) > 150


def test_looking_up_tags_is_quick_with_many_apps():
    many = APPS | {f"some app number {n}": f"Some App Number {n}" for n in range(400)}
    start = time.perf_counter()
    for _ in range(20):
        tags.find("@Spotify and @Brave, make a playlist", many)
        tags.mention("Create a playlist with rainy songs in Spotify", many)
    assert (time.perf_counter() - start) / 20 < 0.01


def test_the_request_is_still_valid_json_for_the_model():
    _, _, rounds = ask('@spotify play "Rain"')
    call = next(m for m in rounds[0] if m.get("tool_calls"))["tool_calls"][0]["function"]
    assert (call["name"], json.loads(call["arguments"])) == ("use_app", {"app": "Spotify"})
