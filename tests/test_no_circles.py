"""2026-12-30: "summarise this article" read the page 12 times, then said "I got stuck"."""

import json
from unittest import mock

from jarvis import brain


def call(name, **arguments):
    return {"role": "assistant", "content": "", "tool_calls": [
        {"id": f"c{id(arguments)}", "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}]}


def run(model, **tools):
    """One request against a scripted model. Returns (answer, how often the model was asked)."""
    asked = []

    def stream(messages, tools_, session, on_sentence, clock=None, answer_now=False):
        asked.append(answer_now)
        return model(messages, answer_now)

    with mock.patch.object(brain, "_stream_round", stream), mock.patch.dict(brain.TOOL_FUNCTIONS, tools), \
         mock.patch.object(brain, "_conversations", {}):
        return brain.ask("please think about this one", session_id="circles"), asked


def test_reading_the_same_thing_again_ends_in_an_answer():
    def model(messages, answer_now):
        return {"role": "assistant", "content": "The rate stayed at 5.25%."} if answer_now else call("read_webpage", url="https://a.in")

    answer, asked = run(model, read_webpage=lambda url: "Rate: 5.25%")
    assert answer == "The rate stayed at 5.25%." and asked == [False, False, False, True]


def test_the_model_is_told_it_already_has_it():
    def model(messages, answer_now):
        if messages[-1]["content"] == brain._ALREADY:
            return {"role": "assistant", "content": "ok"}
        return call("read_webpage", url="https://a.in")

    assert run(model, read_webpage=lambda url: "same")[1] == [False, False, False]


def test_pressing_a_key_again_and_a_changed_page_are_no_circles():
    pages = iter(["loading", "the text", "more"])

    def model(messages, answer_now):
        done = sum(m["role"] == "tool" for m in messages)
        if done < 4:
            return call("lock_test")
        return call("read_webpage", url="https://a.in") if done < 7 else {"role": "assistant", "content": "done"}

    answer, asked = run(model, lock_test=lambda: "Pressed down.", read_webpage=lambda url: next(pages))
    assert answer == "done" and not any(asked)


def test_out_of_steps_still_gets_an_answer():
    count = iter(range(100))

    def model(messages, answer_now):
        if answer_now:  # a model that ignores "no more tools" must not run one
            return call("lock_test") | {"content": "I opened it, but couldn't finish."}
        return call("read_webpage", url=f"https://a.in/{next(count)}")

    answer, asked = run(model, read_webpage=lambda url: url, lock_test=lambda: 1 / 0)
    assert answer == "I opened it, but couldn't finish." and len(asked) == brain.MAX_TOOL_ROUNDS + 1
