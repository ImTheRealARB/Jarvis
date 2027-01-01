"""A request with several parts is done to the end, and what was done can be looked up (2027-01-01)."""

import json
from unittest import mock

import pytest

from jarvis import approval, brain, history, timing
from jarvis.tools import past


@pytest.mark.parametrize("text, parts", [
    ("can you open wiztree and run a scan, and find out things which are hogging up most of my system storage", 3),
    ("Could you open WordCraft and write a 5-page article on AI Safety and Open Source Models?", 2),
    ("open Word", 1),
    ("open Word and Notepad", 1),  # nothing to do after it
    ("Jarvis, could you please open Spotify", 1),
    ("open Brave and go to YouTube", 1),
])
def test_the_parts_of_a_request_are_counted(text, parts):
    assert brain._parts(text) == parts


def ask(text, *rounds, **tools):
    """One request against a scripted model. A round is a list of (tool, inputs), or the model's answer."""
    replies = [{"role": "assistant", "content": r} if isinstance(r, str) else
               {"role": "assistant", "content": "", "tool_calls": [
                   {"id": f"{n}-{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(inputs)}}
                   for i, (name, inputs) in enumerate(r)]} for n, r in enumerate(rounds)]
    clock = timing.Clock(0.0, "typed", text)
    with mock.patch.object(brain, "_stream_round", side_effect=replies) as model, mock.patch.dict(brain.TOOL_FUNCTIONS, tools):
        reply = brain.ask(text, session_id="whole", clock=clock)
    messages = brain._conversations["whole"]
    brain.forget("whole")
    return reply, model.call_count, messages, clock


OPENED = {"open_app": lambda **_: "Opened WizTree; its window is in front.", "click": lambda **_: "Done: clicked 'Scan'."}


def test_opening_the_app_does_not_end_a_request_that_asks_for_more():
    text = "have a look at wiztree for me and run a scan"
    reply, rounds, messages, _ = ask(text, [("open_app", {"name": "WizTree", "finishes": True})],
                                     [("click", {"target": "Scan", "finishes": True})], **OPENED)
    assert rounds == 2 and reply == "Done."
    assert text in next(m["content"] for m in messages if m["role"] == "tool")  # the model is reminded of the rest


def test_one_call_that_does_both_parts_still_ends_it():
    both = {"url": "https://example.com/reels", "keep_scrolling": True, "finishes": True}
    _, rounds, _, _ = ask("put on that reels page for me and scroll", [("open_website", both)],
                          open_website=lambda **_: "Opened https://example.com/reels. Scrolling steadily.")
    assert rounds == 1


def test_a_reminder_and_an_app_in_one_go_need_no_second_round():
    reply, rounds, _, _ = ask("could you remind me to check the oven and open the WizTree app", [
        ("set_reminder", {"message": "oven"}), ("open_app", {"name": "WizTree", "finishes": True})],
        set_reminder=lambda **_: "I'll remind you at 10:03 PM.", **OPENED)
    assert rounds == 1 and reply == "I'll remind you at 10:03 PM. It's open."


@pytest.mark.parametrize("text, message, rounds", [
    ("remind me in 20 minutes to check the oven and open swiggy", "Check the oven", 2),  # Swiggy is missing
    ("remind me at 5 to buy milk and send the rent", "Buy milk and send the rent", 1),  # one reminder with both
])
def test_a_reminder_ends_the_request_only_if_it_holds_all_of_it(text, message, rounds):
    replies = [[("set_reminder", {"message": message})], "All set."][:rounds]
    _, asked, _, _ = ask("could you " + text, *replies, set_reminder=lambda **_: "I'll remind you at 5:00 PM.")
    assert asked == rounds


def test_pressing_a_switch_that_is_already_off_twice_counts_as_going_in_circles():
    call = {"function": {"name": "click", "arguments": '{"target": "ChatGPT"}'}}
    seen = {}
    assert [brain._repeated(call, "Already off: ChatGPT. Nothing was clicked.", seen) for _ in range(2)] == [False, True]


def test_every_step_is_kept_but_never_what_was_read_or_typed():
    _, _, _, clock = ask("have a look at it", [("open_app", {"name": "WizTree"}), ("type_text", {"text": "hunter2"}), ("read_window", {})],
                         "ok", type_text=lambda **_: "Typed 7 characters into 'x'.", read_window=lambda **_: "a private letter", **OPENED)
    assert len(clock.steps) == 3 and "WizTree" in clock.steps[0]
    assert "hunter2" not in str(clock.steps) and "letter" not in str(clock.steps)


def test_yesterday_means_the_whole_day(monkeypatch):
    from datetime import datetime, timedelta

    entry = history.add("speed up my laptop", "Done.")
    early = datetime.combine(datetime.now() - timedelta(days=1), datetime.min.time()).isoformat(timespec="seconds")
    monkeypatch.setattr(history, "recent", lambda limit, query: [entry | {"at": early}])
    assert "speed up my laptop" in past.past_requests(days=1) and past.past_requests(days=0).startswith("Nothing")


def test_jarvis_can_look_up_what_it_did():
    assert past.past_requests().startswith("Nothing")
    history.add("speed up my laptop", "I turned off two apps.", tools=["click"], steps=['click({"target": "CCleaner"}): Already off: CCleaner.'])
    history.add("what time is it", "Nine.")
    found = past.past_requests("laptop")
    assert "speed up my laptop" in found and "Already off: CCleaner" in found and "Nine" not in found
    assert past.past_requests().index("what time") < past.past_requests().index("speed up")  # the newest first
    assert "past_requests" in approval.OUTSIDE_TEXT  # an old answer can quote a stranger's email
