"""Quick commands (timer, volume, pause...) finish without a second model round."""

from unittest.mock import patch

from jarvis import brain


def _round(*calls, content=""):
    """A fake model reply that calls the given (name, result-ignored) tools."""
    return {
        "role": "assistant",
        "content": content,
        "tool_calls": [
            {"id": str(i), "type": "function", "function": {"name": name, "arguments": "{}"}}
            for i, name in enumerate(calls)
        ],
    }


def _ask(rounds, tools, session="quick-test"):
    """Run brain.ask with faked model rounds and tools; return (reply, spoken, model calls)."""
    spoken = []
    with (
        patch.object(brain, "_stream_round", side_effect=rounds) as model,
        patch.dict(brain.TOOL_FUNCTIONS, tools),
    ):
        reply = brain.ask("do it", session_id=session, on_sentence=spoken.append)
    history = brain._conversations[session]
    brain.forget(session)
    return reply, spoken, model.call_count, history


def test_quick_command_skips_the_second_round_and_speaks_the_confirmation():
    reply, spoken, rounds, history = _ask(
        [_round("set_timer")], {"set_timer": lambda **_: "Timer 3 set for 5 minutes."})
    assert rounds == 1  # no second model call just to say "done"
    assert spoken == ["Timer 3 set for 5 minutes."]
    assert reply == "Timer 3 set for 5 minutes."
    # The conversation ends with an assistant answer, so the next turn reads normally.
    assert history[-1] == {"role": "assistant", "content": "Timer 3 set for 5 minutes."}


def test_several_quick_commands_are_said_together_in_tidy_words():
    reply, spoken, rounds, _ = _ask(
        [_round("set_brightness", "set_volume", "media")],
        {"set_brightness": lambda **_: "Laptop screen brightness is 50%.",
         "set_volume": lambda **_: "Volume is 20% on Speakers (Realtek Audio).",
         "media": lambda **_: "Pressed play/pause."})
    assert rounds == 1
    assert spoken == ["Brightness is 50%. Volume is 20%. Done."]


def test_what_the_model_already_said_is_not_repeated():
    reply, spoken, rounds, _ = _ask(
        [_round("lock_screen", content="Locking it.")], {"lock_screen": lambda **_: "Locked."})
    assert rounds == 1
    assert spoken == []  # "Locking it." was spoken while streaming (by the real _stream_round)
    assert reply == "Locking it."


def test_a_failed_quick_command_goes_back_to_the_model():
    reply, spoken, rounds, _ = _ask(
        [_round("set_alarm"), {"role": "assistant", "content": "That time has passed."}],
        {"set_alarm": lambda **_: "That time has already passed. Ask for a future time."})
    assert rounds == 2  # the model explains the failure
    assert reply == "That time has passed."


def test_a_round_mixing_quick_and_other_tools_goes_back_to_the_model():
    reply, spoken, rounds, _ = _ask(
        [_round("set_volume", "get_weather"), {"role": "assistant", "content": "Sunny, volume set."}],
        {"set_volume": lambda **_: "Volume is 20% on Speakers.", "get_weather": lambda **_: "Sunny"})
    assert rounds == 2  # the weather still has to be read out


def test_opening_an_app_is_not_a_quick_command():
    # "open WhatsApp and tell me who messaged" starts with open_app: it must continue.
    reply, spoken, rounds, _ = _ask(
        [_round("open_app"), {"role": "assistant", "content": "Your mom messaged last."}],
        {"open_app": lambda **_: "Opened WhatsApp; its window ('WhatsApp') is in front."})
    assert rounds == 2


def test_quick_success_prefixes_match_the_real_tools():
    # If a tool's wording changes, the quick path quietly stops working (it
    # falls back to a second round). Reading the volume is safe to run for real.
    from jarvis.tools import laptop

    prefixes, _ = brain._QUICK_TOOLS["set_volume"]
    assert laptop.get_volume().startswith(prefixes)


def test_play_youtube_finishes_in_one_round():
    # "Play X on YouTube" used to be open_website + a screenshot click + a reply round.
    reply, spoken, rounds, _ = _ask(
        [_round("play_youtube")], {"play_youtube": lambda **_: "Playing on YouTube: Kanye West - I Wonder"})
    assert rounds == 1
    assert reply == "Playing on YouTube: Kanye West - I Wonder"


def test_play_youtube_takes_the_first_real_video_and_opens_its_watch_page(monkeypatch):
    from jarvis.tools import desktop

    # A trimmed copy of YouTube's results JSON: an ad first, then two videos.
    page = ('"adSlotRenderer":{"videoId":"AAAAAAAAAAA"},'
            '"videoRenderer":{"videoId":"9qkSf5WyEUc","thumbnail":{},"title":{"runs":[{"text":"I Wonder \\u0026 more"}]}},'
            '"videoRenderer":{"videoId":"nu_GPKCN9-c","title":{"runs":[{"text":"Second"}]}}')
    from jarvis import net

    # play_youtube now fetches through jarvis/net.py (AUDIT-2026-12-17 M1/M5).
    fake_page = net.Page(200, {"Content-Type": "text/html; charset=utf-8"}, page.encode(), [], False)
    opened = []
    monkeypatch.setattr(net, "get", lambda *a, **k: fake_page)
    monkeypatch.setattr(desktop, "open_website", opened.append)
    assert desktop.play_youtube("i wonder") == "Playing on YouTube: I Wonder & more"
    assert opened == ["https://www.youtube.com/watch?v=9qkSf5WyEUc"]
    assert desktop.play_youtube("x").startswith(brain._QUICK_TOOLS["play_youtube"][0])


def test_play_youtube_finds_a_title_far_after_the_video_id():
    # Real pages (2026-12-16) put ~430 characters of thumbnail data between
    # the videoId and the title for some searches ("carnatic violin"); the
    # old 400-character limit then found no video at all.
    from jarvis.tools import desktop

    thumbnails = '"thumbnail":{"thumbnails":[' + ",".join(['{"url":"https://i.ytimg.com/vi/x/hq.jpg"}'] * 12) + "]},"
    page = '"videoRenderer":{"videoId":"cjkyjCDvTWY",' + thumbnails + '"title":{"runs":[{"text":"Kunnakudi"}]}}'
    assert len(thumbnails) > 450
    match = desktop._YT_RESULT.search(page)
    assert match is not None and match.groups() == ("cjkyjCDvTWY", "Kunnakudi")


def _fake_excalidraw(monkeypatch, titles):
    """Run draw_in_excalidraw with no real keys, browser or clipboard; return what it did."""
    from types import SimpleNamespace

    from jarvis.tools import basic, desktop

    done = []
    monkeypatch.setattr(basic, "copy_to_clipboard", lambda text: done.append(("copy", text)))
    monkeypatch.setattr(desktop, "open_website", lambda url: done.append(("open", url)))
    monkeypatch.setattr(desktop, "_send_keys", lambda *vks: done.append(("keys", vks)))
    monkeypatch.setattr(desktop, "_user32", SimpleNamespace(SendInput=lambda n, *_: (done.append(("type", n)), n)[1]))
    monkeypatch.setattr(desktop.time, "sleep", lambda _s: None)
    monkeypatch.setattr(desktop, "_front_window_title", lambda: titles.pop(0) if len(titles) > 1 else titles[0])
    return desktop, done


def test_excalidraw_diagram_goes_in_through_the_mermaid_import(monkeypatch):
    desktop, done = _fake_excalidraw(monkeypatch, ["Excalidraw Whiteboard - Brave"])
    result = desktop.draw_in_excalidraw("flowchart TD\n A --> B")
    ctrl = desktop._VK_CONTROL
    assert done[0] == ("copy", "flowchart TD\n A --> B")
    assert done[1] == ("open", "https://excalidraw.com")
    assert [d[1] for d in done if d[0] == "keys"] == [
        (ctrl, desktop._VK_SLASH), (ctrl, desktop._VK_A), (ctrl, desktop._VK_V), (ctrl, desktop._VK_RETURN)]
    assert ("type", 7 * 2 + 2) in done  # "mermaid" (down+up per letter) then Enter
    assert result.startswith("Inserted the diagram in Excalidraw")


def test_excalidraw_stops_if_you_switch_windows(monkeypatch):
    # Excalidraw is in front at first, then you click into Word: no more keys.
    desktop, done = _fake_excalidraw(monkeypatch, ["Excalidraw - Brave", "Report.docx - Word"])
    import pytest

    with pytest.raises(RuntimeError, match="no longer in front"):
        desktop.draw_in_excalidraw("flowchart TD\n A --> B")
    assert [d for d in done if d[0] == "keys"] == [("keys", (desktop._VK_CONTROL, desktop._VK_SLASH))]
