"""
learn.py: requests you repeat become shortcuts, safely. Three parts: the rules
themselves, the file, and brain.py using them (with a fake model).
"""

import json
import time
from unittest import mock

import pytest

from jarvis import brain, instant, learn, stop, timing

REELS = [("open_website", {"url": "https://www.instagram.com/reels/", "keep_scrolling": True, "seconds": 10})]
WORDINGS = ["open instagram reels on brave and scroll", "open insta reels and keep scrolling for me",
            "could you open ig reels and scroll automatically", "open instagram reels in my browser and auto scroll"]


def teach(wordings=WORDINGS, calls=REELS):
    for text in wordings:
        learn.seen(text, calls)


# --- the rules --------------------------------------------------------------
def test_different_wordings_of_one_request_go_live_together():
    teach(WORDINGS[:3])
    assert learn.match(WORDINGS[0]) is None  # one example and two agreements: still on trial
    teach(WORDINGS[3:])
    assert len(learn._load().rules) == 1
    # A mix of words it was never told in this order.
    rule = learn.match("Jarvis, could you open Instagram reels in brave and keep scrolling?")
    assert rule is not None and rule.tool == "open_website"


@pytest.mark.parametrize("text", [
    "stop scrolling instagram reels",
    "don't open instagram reels and scroll",
    "close instagram reels",
    "open instagram reels and send the first one to sam",
    "open instagram reels and scroll and like everything",
    "open instagram",  # part of it is missing
    "open reels and scroll it",
    "why do i open instagram reels and scroll",
])
def test_a_word_it_never_heard_goes_to_the_model(text):
    teach()
    assert learn.match(text) is None


def test_one_misheard_word_does_not_make_a_needed_word_optional():
    teach([*WORDINGS, "open instagram reels and autoxroll"])  # Whisper, on a bad day
    assert learn.match("open instagram reels") is None


def test_a_different_answer_from_the_model_resets_or_drops_the_rule():
    teach()
    learn.seen(WORDINGS[0], [("open_app", {"name": "Instagram"})])
    assert learn.match(WORDINGS[0]) is None
    teach()  # live again
    assert learn.match(WORDINGS[0]) is not None
    learn.seen(WORDINGS[0], [("type_text", {"text": "x"})])  # the words now mean some other job
    assert learn.match(WORDINGS[0]) is None
    teach(WORDINGS * 2)
    assert learn.match(WORDINGS[0]) is None  # and can never be matched again


@pytest.mark.parametrize("tool, arguments", [
    ("click", {"target": "Send"}), ("type_text", {"text": "hi"}), ("press_keys", {"keys": "ctrl+w"}),
    ("use_browser", {"task": "pay"}), ("claude_code_start", {"task": "x"}), ("set_timer", {"minutes": 5}),
    ("autoscroll", {"window": "Brave"}), ("remember", {"fact": "x"}),
    ("open_website", {"url": "https://bank.example/pay?to=sam"}),  # words or codes in the address
    ("open_website", {"url": "https://google.com@evil.example/"}),  # a disguised address
    ("open_website", {"url": "file:///C:/x.exe"}),
])
def test_these_actions_can_never_be_learned(tool, arguments):
    teach(["do the usual thing please"] * 9, [(tool, arguments)])
    assert learn._load().rules == []


@pytest.mark.parametrize("text", ["open it again", "open that page", "what is excalidraw", "open the first one"])
def test_words_that_need_the_screen_or_the_conversation_are_not_learned(text):
    teach([text] * 9, [("open_website", {"url": "https://excalidraw.com"})])
    assert learn._load().rules == []


def test_a_stop_word_is_never_merely_allowed():
    teach(["scroll brave down", "stop scroll brave down"], [("open_app", {"name": "Brave"})])
    assert all("stop" not in r.allowed - r.core for r in learn._load().rules)


def test_the_same_action_written_differently_is_the_same():
    a = learn._action("open_website", {"url": "https://Excalidraw.com/", "finishes": True, "seconds": 8, "speed": "normal"})
    assert a == learn._action("open_website", {"url": "https://excalidraw.com"})
    assert a != learn._action("open_website", {"url": "https://excalidraw.com", "speed": "fast"})


def test_an_answer_in_words_is_no_evidence_about_the_action():
    teach()
    learn.seen(WORDINGS[1], [])  # "I can't open pages right now"
    assert learn.match(WORDINGS[1]) is None  # back on trial
    teach(WORDINGS[:3])
    assert learn.match(WORDINGS[1]) is not None  # not lost for good


# --- switching off ----------------------------------------------------------
def test_a_correction_switches_it_off_for_good():
    teach()
    learn.used(learn.match(WORDINGS[0]))
    learn.correction("no, I said Twitter")
    assert learn.match(WORDINGS[0]) is None
    teach(WORDINGS * 3)
    assert learn.match(WORDINGS[0]) is None


def test_an_ordinary_or_late_message_is_not_a_correction(monkeypatch):
    teach()
    rule = learn.match(WORDINGS[0])
    learn.used(rule)
    learn.correction("open notepad")
    assert rule.live
    now = time.monotonic()
    monkeypatch.setattr(learn.time, "monotonic", lambda: now + learn.CORRECTION_SECONDS + 5)
    learn.correction("no")
    assert rule.live


# --- the file ----------------------------------------------------------------
def test_it_survives_a_restart(learned_file, monkeypatch):
    teach()
    monkeypatch.setattr(learn, "_memory", None)
    assert learn.match(WORDINGS[0]).arguments == REELS[0][1]


def test_a_broken_file_is_reported_and_left_alone(learned_file, capsys):
    learned_file.write_text('{"rules": [', encoding="utf-8")
    teach()
    assert learned_file.read_text(encoding="utf-8") == '{"rules": ['
    assert "learning is OFF" in capsys.readouterr().out and learn.describe().startswith("Learning is off")
    assert learn.match(WORDINGS[0]) is None


def test_from_log_skips_requests_the_model_did_not_answer():
    call = '[jarvis] tool call: open_website({"url":"https://excalidraw.com"})'
    lines = []
    for extra in ("[instant] x", "[jarvis] tool open_website failed: no browser", None, None, None, None):
        lines += ["[10:00:00] you> open excalidraw", call, *([extra] if extra else []), "jarvis> It's open."]
    assert learn.from_log(lines) == 4
    assert learn.match("open excalidraw") is not None


# --- brain.py ------------------------------------------------------------------
def ask(text, rounds, website, session="s"):
    """One voice request with a fake model. (reply, its clock, how many model calls)"""
    replies = iter(rounds)
    clock = timing.Clock(time.monotonic(), "key", text)

    def one_round(*_):
        clock.rounds += 1  # the real _stream_round counts itself
        return next(replies)

    stream = mock.Mock(side_effect=one_round)
    with (mock.patch.object(brain, "_stream_round", stream),
          mock.patch.dict(brain.TOOL_FUNCTIONS, {"open_website": website})):
        reply = brain.ask(text, session, on_sentence=lambda s: None, clock=clock)
    return reply, clock, stream.call_count


# Wordings that instant.py doesn't know, so they reach the model.
BOARD = ["show my excalidraw board", "bring up the excalidraw board", "show me my excalidraw board please", "excalidraw board"]
PAGE = [("open_website", {"url": "https://excalidraw.com"})]


def model_opens():
    """The model's reply: open the page, and that finishes the request."""
    arguments = json.dumps(PAGE[0][1] | {"finishes": True})
    return {"role": "assistant", "content": "",
            "tool_calls": [{"id": "1", "type": "function", "function": {"name": "open_website", "arguments": arguments}}]}


def says(text):
    return {"role": "assistant", "content": text}


@pytest.fixture
def website():
    brain._conversations.clear()
    stop.clear()
    yield mock.Mock(return_value="Opened https://excalidraw.com; its browser window is in front.")
    brain._conversations.clear()
    stop.clear()


def test_after_the_trial_no_model_is_asked(website):
    for n, text in enumerate(BOARD):
        _, clock, calls = ask(text, [model_opens()], website, f"s{n}")
        assert (clock.path, calls) == ("model", 1)
    reply, clock, calls = ask("please bring up my excalidraw board", [], website)
    assert (clock.path, clock.rounds, calls) == ("learned", 0, 0)
    assert reply == "It's open."
    assert website.call_args.kwargs["url"] == PAGE[0][1]["url"]


def test_when_the_shortcut_fails_the_model_takes_over(website):
    teach(BOARD, PAGE)
    website.return_value = "Sent https://excalidraw.com to the browser, but its window didn't show up"
    reply, clock, calls = ask(BOARD[0], [says("The browser didn't open.")], website)
    assert reply == "The browser didn't open." and calls == 1


def test_pressing_stop_on_a_shortcut_switches_it_off(website):
    teach(BOARD, PAGE)

    def stopped_midway(**_):
        stop.stop_everything()
        return "Opened https://excalidraw.com; its window is in front."

    website.side_effect = stopped_midway
    website.__name__ = "open_website"
    ask(BOARD[0], [], website)
    assert "Stop" in learn._load().rules[0].off


def test_a_failed_or_dry_run_action_teaches_nothing(website):
    for result in ("Error running open_website: no browser", "Dry run: would open it"):
        website.return_value = result
        ask(BOARD[0], [model_opens(), says("Done.")], website)
    assert learn._load().rules == []
    website.return_value = "Opened https://excalidraw.com; its browser window is in front."
    ask(BOARD[0], [model_opens()], website)
    assert len(learn._load().rules) == 1  # the same request does teach once it works


def test_nothing_is_learned_after_outside_text(website):
    with mock.patch.object(brain.approval, "read_earlier", return_value="read_webpage"):
        ask(BOARD[0], [model_opens()], website)
    assert learn._load().rules == []


def test_chat_and_web_requests_neither_use_nor_teach(website):
    teach(BOARD, PAGE)
    stream = mock.Mock(side_effect=[model_opens()])
    with (mock.patch.object(brain, "_stream_round", stream),
          mock.patch.dict(brain.TOOL_FUNCTIONS, {"open_website": website})):
        brain.ask(BOARD[0], "web")
    assert stream.call_count == 1


def test_a_learning_problem_never_costs_you_the_answer(website, capsys):
    with mock.patch.object(learn, "seen", side_effect=OSError("disk full")):
        reply, _, _ = ask(BOARD[0], [model_opens()], website)
    assert reply == "It's open." and "disk full" in capsys.readouterr().out


def test_every_learnable_tool_has_a_confirmation_and_exists():
    for tool in learn.LEARNABLE:
        assert brain._learned_shortcut(learn.Rule(tool, {}, "", [])).tool == tool


def test_asking_what_it_learned_needs_no_model():
    found = instant.match("Jarvis, what have you learned?", brain.TOOL_FUNCTIONS)
    assert found.confirmation(brain.TOOL_FUNCTIONS[found.tool]()) == "Nothing learned yet. 0 phrases are on trial."
    found = instant.match("forget that shortcut", brain.TOOL_FUNCTIONS)
    assert found.confirmation(brain.TOOL_FUNCTIONS[found.tool]())
    assert not {"learned_shortcuts", "forget_shortcut"} & {t["function"]["name"] for t in brain.TOOLS}
