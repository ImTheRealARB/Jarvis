"""
Comprehensive verification suite for the Jarvis audit, speed/accuracy upgrades,
and flagship HUD renderer.
"""

from datetime import datetime, timedelta
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
import time
from zoneinfo import ZoneInfo

import numpy as np
import pytest


# --- 1. Brain tests -----------------------------------------------------------
def test_split_sentences_preserves_abbreviations_and_numbers():
    from jarvis.brain import _split_sentences

    buf = "Dr. Smith checked the U.S. market, e.g. Nifty 50. 1. First item! Ready now? Tail"
    done, rest = _split_sentences(buf)
    assert done == [
        "Dr. Smith checked the U.S. market, e.g. Nifty 50.",
        "1. First item!",
        "Ready now?",
    ]
    assert rest == "Tail"


def test_trim_history_never_orphans_tool_calls():
    from jarvis import brain

    msgs = [{"role": "system", "content": "sys"}]
    for i in range(25):
        msgs.append({"role": "user", "content": f"u{i}"})
        msgs.append({"role": "assistant", "content": "", "tool_calls": [{"id": f"c{i}"}]})
        msgs.append({"role": "tool", "tool_call_id": f"c{i}", "content": f"r{i}"})
        msgs.append({"role": "assistant", "content": f"a{i}"})

    brain._trim_history(msgs)
    assert msgs[0]["role"] == "system"
    assert msgs[1]["role"] == "user"
    assert len(msgs) <= brain._MAX_MESSAGES + 1


def test_parallel_read_only_tools_run_concurrently():
    from jarvis import brain, stop

    stop.clear()

    def slow_a(**_):
        time.sleep(0.25)
        return "A"

    def slow_b(**_):
        time.sleep(0.25)
        return "B"

    calls = [
        {"id": "1", "function": {"name": "get_weather", "arguments": "{}"}},
        {"id": "2", "function": {"name": "get_market", "arguments": "{}"}},
    ]
    with patch.dict(brain.TOOL_FUNCTIONS, {"get_weather": slow_a, "get_market": slow_b}):
        t0 = time.monotonic()
        results, stopped = brain._run_tools_parallel(calls)
        elapsed = time.monotonic() - t0
    assert not stopped
    assert results == ["A", "B"]
    assert elapsed < 0.45  # sequential would be >= 0.50 s


def test_ask_sequential_for_ui_tools_and_slow_announce_once():
    from jarvis import brain

    order = []

    def fn_open(name=""):
        order.append(f"open:{name}")
        return "opened"

    def fn_type(text=""):
        order.append(f"type:{text}")
        return "typed"

    round1 = {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {"id": "1", "type": "function", "function": {"name": "open_app", "arguments": '{"name":"Notepad"}'}},
            {"id": "2", "type": "function", "function": {"name": "type_text", "arguments": '{"text":"hi"}'}},
        ],
    }
    round2 = {"role": "assistant", "content": "Done."}
    spoken = []
    with (
        patch.object(brain, "_stream_round", side_effect=[round1, round2]),
        patch.dict(brain.TOOL_FUNCTIONS, {"open_app": fn_open, "type_text": fn_type}),
    ):
        reply = brain.ask("open notepad and type hi", session_id="seq-test", on_sentence=spoken.append)
    assert reply == "Done."
    assert order == ["open:Notepad", "type:hi"]
    brain.forget("seq-test")


def test_ask_slow_tool_announced_once_per_round():
    from jarvis import brain

    round1 = {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {"id": "1", "type": "function", "function": {"name": "web_search", "arguments": '{"query":"a"}'}},
            {"id": "2", "type": "function", "function": {"name": "ask_my_accounts", "arguments": '{"request":"b"}'}},
        ],
    }
    round2 = {"role": "assistant", "content": "All set."}
    spoken = []
    with (
        patch.object(brain, "_stream_round", side_effect=[round1, round2]),
        patch.dict(brain.TOOL_FUNCTIONS, {"web_search": lambda **_: "s", "ask_my_accounts": lambda **_: "m"}),
    ):
        brain.ask("check both", session_id="slow-once", on_sentence=spoken.append)
    assert spoken.count("One moment, checking.") == 1
    brain.forget("slow-once")


def test_ask_rolls_back_history_on_exception():
    from jarvis import brain

    brain.forget("err-test")
    with patch.object(brain, "_stream_round", side_effect=RuntimeError("network down")):
        with pytest.raises(RuntimeError, match="network down"):
            brain.ask("hello", session_id="err-test")
    assert len(brain._conversations["err-test"]) == 1  # only system message remains
    brain.forget("err-test")


# --- 2. Audio / TTS tests -----------------------------------------------------
def test_sanitize_for_tts():
    from jarvis.voice.audio import sanitize_for_tts

    raw = "**Check** [Nifty](https://example.com) at ₹1,250 and 29.5 °C — see https://foo.bar/baz"
    cleaned = sanitize_for_tts(raw)
    assert cleaned == "Check Nifty at 1,250 rupees and 29.5 degrees Celsius , see"


def test_trim_and_fade_removes_silence():
    from jarvis.voice.audio import _trim_and_fade

    rate = 24000
    tone = 0.5 * np.sin(2 * np.pi * 440 * np.linspace(0, 0.2, int(rate * 0.2), endpoint=False))
    padded = np.concatenate([np.zeros(rate // 2), tone, np.zeros(rate // 2)]).astype(np.float32)
    trimmed = _trim_and_fade(padded, rate)
    assert len(trimmed) < len(tone) + int(rate * 0.08)
    assert abs(float(trimmed[0])) < 0.05


def test_sentence_speaker_skips_synthesis_after_stop():
    from jarvis import stop
    from jarvis.voice import audio

    stop.clear()
    synthesized = []

    def fake_to_samples(text):
        synthesized.append(text)
        return np.zeros(100, dtype=np.float32), 24000

    stop.stop_everything()
    with patch.object(audio, "_to_samples", side_effect=fake_to_samples), patch.object(audio, "play"):
        sp = audio.SentenceSpeaker()
        sp.say("First sentence.")
        sp.say("Second sentence.")
        sp.finish()
    assert synthesized == []
    stop.clear()


# --- 3. Listener tests --------------------------------------------------------
def test_listener_wake_and_stop_patterns_and_pause():
    from jarvis.voice import listener

    assert listener._WAKE_PHRASE.match("Jarvis, check Nifty").group(1) == "check Nifty"
    assert listener._WAKE_PHRASE.match("Hey Jarvish what time is it").group(1) == "what time is it"
    assert listener._WAKE_PHRASE.match("Jarves").group(1) == ""
    assert listener._WAKE_PHRASE.match("Travis open notepad") is None

    assert listener._STOP_ALONE.search("Stop.")
    assert listener._STOP_ALONE.search("Jarvis, cancel please")
    assert listener._STOP_CALLED.search("okay we talked and then Jarvis stop now")

    listener.set_paused(True)
    assert listener.is_paused() is True
    listener.set_paused(False)
    assert listener.is_paused() is False


# --- 4. The overlay (orb + frosted pill) -----------------------------------------
def _snap(state, status="", caption="", reply=""):
    from jarvis.voice import indicator

    now = time.monotonic()
    return indicator.Snapshot(state, status, caption, reply, now + 10, now - 1.4)


def test_overlay_preview_renders_all_states_fast(tmp_path):
    from jarvis.voice import indicator

    states = [
        ("listening", "Listening", "", "", 0.65),
        ("thinking", "Searching the web", "Who won the last Formula 1 race?", "", 0.35),
        ("speaking", "Speaking", "Bengaluru is 24 degrees and mostly clear today.", "", 0.80),
        ("replying", "", "", "It's 24 degrees and clear in Bengaluru.", 0.0),
        ("error", "Error", "Could not reach the model", "", 0.0),
        ("stopped", "Stopped", "you took over (mouse moved)", "", 0.10),
    ]
    for st, status, caption, reply, level in states:
        img = indicator.render_preview_image(st, status=status, caption=caption, reply=reply, level=level)
        assert img.size == (indicator._CW, indicator._CH) and img.mode == "RGBA"
        arr = np.asarray(img)
        assert arr[int(indicator._ORB_CY), indicator._CW // 2, 3] >= 200  # the orb's body is near-solid
        assert arr[indicator._CH - 1, 0, 3] == 0  # see-through outer corner: clicks pass through
        img.save(tmp_path / f"overlay_{st}.png")

    # Time steady frames, reusing one renderer exactly as _run() does at 60 fps:
    # move the orb, paint it, compose the frame. The orb repaints every frame.
    renderer, orb = indicator._Renderer(), indicator.Orb()
    card = indicator.layout_card(_snap("thinking", "Opening excalidraw.com", "open excalidraw"), time.monotonic())
    w, h = indicator.card_size(card)
    look = indicator.Look(orb_r=indicator._R_ACTIVE, orb_look=indicator.ORB_LOOKS["thinking"], appear=1.0,
                          pill_w=w, pill_h=h, card=card, stop=1.0)
    t0 = time.perf_counter()
    for _ in range(60):
        orb.advance(1 / 60, 0.6, "thinking")
        frame = renderer.frame(indicator.paint_orb(orb, indicator._R_ACTIVE, indicator.ORB_LOOKS["thinking"]), look)
        assert frame.shape == (indicator._CH, indicator._CW, 4)
    per_frame_ms = (time.perf_counter() - t0) * 1000 / 60
    assert per_frame_ms < 6.0  # a 60 fps frame is 16.7 ms; leave most of it free


def test_orb_ripples_with_loudness_and_swirls_by_state():
    from jarvis.voice import indicator

    look = indicator.ORB_LOOKS["speaking"]

    def edge_spread(level):
        """How uneven the orb's edge is: louder voice, deeper ripples."""
        orb = indicator.Orb()
        for _ in range(40):
            orb.advance(1 / 40, level, "speaking")
        alpha = indicator.paint_orb(orb, indicator._R_ACTIVE, look)[..., 3]
        body = alpha > 0.5
        radii = indicator._DIST[body & (indicator._DIST > indicator._R_ACTIVE * 0.8)]
        return float(radii.max() - indicator._R_ACTIVE)

    assert edge_spread(0.9) > edge_spread(0.0) + 1.0
    swirls = {}
    for state in ("listening", "thinking", "stopped"):
        orb = indicator.Orb()
        for _ in range(80):
            orb.advance(1 / 40, 0.0, state)
        swirls[state] = orb.swirl
    assert swirls["thinking"] > 2 * swirls["listening"] > 0
    assert swirls["stopped"] < 0.01


def test_overlay_says_one_thing_per_row():
    from jarvis.voice import indicator

    now = time.monotonic()
    # Speaking (voice mode): the sentence only.
    card = indicator.layout_card(_snap("speaking", "Speaking", "It is 24 degrees."), now)
    assert card.title == "" and card.body == ("It is 24 degrees.",)
    # Thinking: the task with a timer, then what it heard, muted.
    card = indicator.layout_card(_snap("thinking", "Searching the web", "who won?"), now)
    assert card.title == "Searching the web" and card.timer.endswith("s")
    assert card.body == ("who won?",) and card.body_muted and card.stop
    # Thinking with a reply already written: the reply replaces your words.
    card = indicator.layout_card(_snap("thinking", "Opening excalidraw.com", "open it", "On it."), now)
    assert card.body == ("On it.",) and not card.body_muted
    # Listening: your live words, or nothing but the title.
    assert indicator.layout_card(_snap("listening", "Listening", "open spo"), now).body == ("open spo",)
    assert indicator.layout_card(_snap("listening", "Listening", "Listening..."), now).body == ()
    # Idle with nothing to read: no pill at all, just the orb.
    assert indicator.layout_card(indicator.Snapshot("idle", "", "", "", 0.0, None), now) is None


def test_long_spoken_sentence_pages_instead_of_cutting_off():
    from jarvis.voice import indicator

    sentence = ("Max Verstappen won the Abu Dhabi Grand Prix on Sunday, his fourth win of the season, "
                "finishing eleven seconds ahead of Lando Norris and Charles Leclerc in third place, "
                "after a late safety car bunched the field up and he had to defend for ten laps.")
    all_lines = indicator.wrap_lines(sentence, indicator._font("body"), indicator._TEXT_W)
    assert len(all_lines) > 3
    now = time.monotonic()
    first = indicator.layout_card(_snap("speaking", "", sentence), now, progress=0.0).body
    last = indicator.layout_card(_snap("speaking", "", sentence), now, progress=0.99).body
    assert first == tuple(all_lines[:3]) and last != first
    assert last[-1] == all_lines[-1]  # the end of the sentence is reached, uncut
    assert not any(text.endswith("...") for text in first + last)


def test_task_title_names_the_target():
    from jarvis import brain

    assert brain.task_title("open_website", '{"url": "https://www.excalidraw.com/"}') == "Opening excalidraw.com"
    assert brain.task_title("open_app", '{"name": "Spotify"}') == "Opening Spotify"
    assert brain.task_title("click", '{"target": "Save button"}') == "Clicking Save button"
    assert brain.task_title("look_at_screen", "{}") == "Reading screen"
    assert brain.task_title("open_app", "not json") == "Opening app"


def test_text_mode_prompt_asks_for_glanceable_replies():
    from jarvis import brain

    text_rules = brain._system_message(spoken=False)["content"]
    spoken_rules = brain._system_message(spoken=True)["content"]
    assert "under 20 words" in text_rules and "SPOKEN" not in text_rules
    assert "SPOKEN" in spoken_rules and "under 20 words" not in spoken_rules


def test_text_mode_skips_the_spoken_filler():
    from unittest.mock import patch

    from jarvis import brain

    round1 = {"role": "assistant", "content": "", "tool_calls": [
        {"id": "1", "type": "function", "function": {"name": "web_search", "arguments": '{"query":"a"}'}}]}
    round2 = {"role": "assistant", "content": "Done."}
    shown = []
    with (
        patch.object(brain, "_stream_round", side_effect=[round1, round2]),
        patch.dict(brain.TOOL_FUNCTIONS, {"web_search": lambda **_: "s"}),
    ):
        brain.ask("search", session_id="text-filler", on_sentence=shown.append, spoken=False)
    assert "One moment, checking." not in shown  # the overlay shows "Searching a" instead
    brain.forget("text-filler")


# --- 5. Desktop, Spreadsheet, Reminders, Info, Web, Browse tests --------------
def test_desktop_site_hint_match_and_keys():
    from jarvis.tools import desktop

    assert desktop._site_hint("https://www.instagram.com/reels/") == "instagram"
    assert desktop._site_hint("https://x.com/home") == "x"
    assert desktop._site_hint("https://open.spotify.com/") == "spotify"
    assert desktop._site_hint("https://mail.google.com/mail/u/0/") == "google"
    assert desktop._site_hint("https://youtu.be/dQw4w9WgXcQ") == "youtube"
    assert desktop._site_hint("github.com/openai/openai-python") == "github"

    assert desktop._parse_key_combo("ctrl+shift+t") == [0x11, 0x10, ord("T")]
    assert desktop._parse_key_combo("alt+tab") == [0x12, 0x09]
    with pytest.raises(ValueError):
        desktop._parse_key_combo("ctrl+notakey")

    events = desktop._build_type_events("Hi\n\t🚀")
    assert len(events) >= 8  # H, i, Enter, Tab, surrogate pair (2x2 events)


def test_spreadsheet_validation_catches_a0_and_empty():
    from jarvis.tools import spreadsheet

    problems = spreadsheet._empty_references([["Header", "=A0", "=Z9", "=D1"]])
    joined = "\n".join(problems)
    assert "invalid cell A0" in joined
    assert "Z9, which is empty" in joined
    assert "uses its own cell" in joined

    with pytest.raises(ValueError, match="no cells"):
        spreadsheet.build_spreadsheet("empty", {"1": []})


def test_reminders_cache_atomic_and_prune(tmp_path):
    from jarvis.tools import reminders

    test_file = tmp_path / "reminders.json"
    old_done = (datetime.now(ZoneInfo("Asia/Kolkata")) - timedelta(days=10)).isoformat(timespec="seconds")
    test_file.write_text(
        json.dumps([{"id": 1, "kind": "reminder", "due": old_done, "message": "old", "done": True}]),
        encoding="utf-8",
    )
    with patch.object(reminders, "_FILE", test_file):
        with pytest.raises(ValueError):
            reminders.set_timer(0)
        msg = reminders.set_timer(60, "tea")
        assert "Timer 2 set" in msg
        data = json.loads(test_file.read_text(encoding="utf-8"))
        assert len(data) == 1 and data[0]["message"] == "tea"  # 10-day-old done item pruned
        assert "tea" in reminders.list_reminders()


def test_info_and_web_error_handling():
    from jarvis.tools import info, web

    bad_resp = MagicMock()
    bad_resp.raise_for_status.side_effect = RuntimeError("HTTP 500")
    with patch.object(info, "_yahoo", return_value=SimpleNamespace(get=lambda *a, **k: bad_resp)):
        with pytest.raises(RuntimeError, match="HTTP 500"):
            info.get_market("nifty")

    null_resp = MagicMock()
    null_resp.raise_for_status.return_value = None
    null_resp.json.return_value = {"chart": {"result": None, "error": None}}
    with patch.object(info, "_yahoo", return_value=SimpleNamespace(get=lambda *a, **k: null_resp)):
        with pytest.raises(RuntimeError, match="No market data"):
            info.get_market("BADSYM")

    pdf_resp = MagicMock()
    pdf_resp.__enter__ = lambda s: s
    pdf_resp.__exit__ = lambda s, *a: False
    pdf_resp.raise_for_status.return_value = None
    pdf_resp.headers = {"Content-Type": "application/pdf"}
    with patch.object(web, "_session", return_value=SimpleNamespace(get=lambda *a, **k: pdf_resp)):
        out = web.read_webpage("https://example.com/file.pdf")
        assert "not readable web text" in out


def test_browse_templates_and_error_surfacing():
    from jarvis.tools import browse

    assert "finally" in browse._SEARCH and "page.close()" in browse._SEARCH
    assert 'waitUntil: "domcontentloaded"' in browse._SEARCH

    with patch.object(browse, "_run_once", side_effect=RuntimeError("Browse script error: boom")):
        with pytest.raises(RuntimeError, match="boom"):
            browse.use_browser("throw new Error('boom')")
