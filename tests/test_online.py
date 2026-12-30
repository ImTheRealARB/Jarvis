"""2026-12-31: the Wi-Fi dropped for seconds and Jarvis threw the request away. Now it says so, waits and carries on."""

import http.server
import json
import socket
import threading
import time
import types
from unittest import mock

import pytest

from jarvis import brain, llm, online, stop
from jarvis.voice import trouble

# The real checks, before conftest.py replaces them for every test.
REAL_ROUTE, REAL_REACHABLE = online.has_route, online.reachable


@pytest.fixture
def net(monkeypatch):
    """
    A model server on this laptop and an internet that can be taken away.
    `up`: is it there. `drop_on`: the numbers of the requests during which it goes, for `gap` seconds.
    """
    state = types.SimpleNamespace(up=True, drop_on=(), gap=0.6, seen=0, bodies=[], half=False, free=threading.Event(), shown=[], spoken=[])

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            state.bodies.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            state.seen += 1
            piece = b'data: {"choices": [{"delta": {"content": "It is done. And more"}}]}\n\n'
            if state.seen in state.drop_on:
                state.up = False
                threading.Timer(state.gap, lambda: setattr(state, "up", True)).start()
                if state.half:  # the answer starts, then the line goes dead
                    self.send_response(200)
                    self.send_header("Content-Length", "5000")
                    self.end_headers()
                    self.wfile.write(piece if state.half == "said" else b": thinking\n\n")
                    self.wfile.flush()
                state.free.wait(8)
                return
            body = b'data: {"choices": [{"delta": {"content": "Rain today."}}]}\n\ndata: [DONE]\n\n'
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    monkeypatch.setattr(llm, "_URL", f"http://127.0.0.1:{httpd.server_port}/chat/completions")
    monkeypatch.setattr(llm, "_STREAM_TIMEOUT", llm.urllib3.Timeout(connect=1, read=1.0))
    monkeypatch.setattr(online, "has_route", lambda: state.up)
    monkeypatch.setattr(online, "reachable", lambda: state.up)
    monkeypatch.setattr(brain, "_conversations", {})
    monkeypatch.setattr(brain, "_set_hud", lambda status=None, **_: status and state.shown.append(status))
    stop.clear()
    yield state
    state.free.set()
    httpd.shutdown()
    stop.clear()


def ask(net, text="Tell me something nice", **options):
    return brain.ask(text, session_id="online", on_sentence=net.spoken.append, **options)


DROPPED = "The internet dropped. I'll carry on when it's back."


def test_the_same_request_is_sent_again_once_the_internet_is_back(net):
    net.drop_on, started = (1,), time.monotonic()
    assert ask(net) == "Rain today."
    assert net.seen == 2 and time.monotonic() - started < 3
    users = [[m["content"] for m in body["messages"] if m["role"] == "user"][:1] for body in net.bodies]
    assert users[0] == users[1]
    assert net.spoken == [DROPPED, "Rain today."]
    assert net.shown[-2:] == ["No internet, waiting for it", "Thinking"]


def test_two_gaps_are_both_waited_for_but_said_once(net):
    net.drop_on = (1, 2)
    assert ask(net) == "Rain today."
    assert net.seen == 3 and net.spoken.count(DROPPED) == 1


def test_nothing_is_said_aloud_when_you_typed(net):
    net.drop_on = (1,)
    ask(net, spoken=False)
    assert DROPPED not in net.spoken and "No internet, waiting for it" in net.shown


def test_an_answer_cut_off_before_its_first_sentence_is_asked_for_again(net):
    net.drop_on, net.half, net.gap = (1,), "started", 1.6
    assert ask(net) == "Rain today."
    assert net.seen == 2


def test_an_answer_you_heard_part_of_is_not_repeated(net):
    net.drop_on, net.half, net.gap = (1,), "said", 1.6
    with pytest.raises(llm.ModelError) as error:
        ask(net)
    assert net.seen == 1 and net.spoken == ["It is done."] and error.value.offline


def test_stop_ends_the_wait(net):
    net.drop_on, net.gap = (1,), 30
    threading.Timer(1.0, stop.stop_everything).start()
    started = time.monotonic()
    assert ask(net) == "Stopped."
    assert time.monotonic() - started < 2 and net.seen == 1


def test_it_does_not_wait_for_ever(net, monkeypatch):
    monkeypatch.setattr(online, "WAIT_SECONDS", 0.5)
    net.drop_on, net.gap = (1,), 30
    with pytest.raises(llm.ModelError) as error:
        ask(net)
    assert trouble.explain(error.value)[0] == "There's no internet"


def test_talk_that_may_not_be_for_jarvis_is_not_done_minutes_later(net):
    net.drop_on = (1,)
    with pytest.raises(llm.ModelError):
        ask(net, gate=lambda: None)
    assert net.seen == 1 and net.spoken == []


def test_without_a_screen_nothing_waits(net):
    net.drop_on = (1,)
    with pytest.raises(llm.ModelError) as error:
        brain.ask("Hello there", session_id="chat")
    assert error.value.offline and net.seen == 1


def test_a_silent_server_is_not_called_an_internet_problem(net):
    title, why = trouble.explain(llm.ModelError("x"))
    assert title == "The model server isn't answering" and "Your internet works" in why


# --- look-ups ------------------------------------------------------------------------
def test_the_weather_waits_for_the_internet_too(net):
    calls = []

    def weather(place="", when="today"):
        calls.append(place)
        if len(calls) == 1:
            net.up = False
            threading.Timer(0.6, lambda: setattr(net, "up", True)).start()
            time.sleep(6)  # a name look-up that hangs, as on 2026-12-31
        return "London: overcast, 6°C (feels 3°C). Today 2 to 11°C, 10% chance of rain."

    started = time.monotonic()
    with mock.patch.dict(brain.TOOL_FUNCTIONS, {"get_weather": weather}):
        assert "6 degrees" in ask(net, "What's the weather in London?")
    assert calls == ["London", "London"] and time.monotonic() - started < 3 and net.seen == 0
    assert net.spoken[0] == DROPPED


def test_a_look_up_with_its_own_problem_is_not_repeated(net):
    calls = []

    def broken():
        calls.append(1)
        raise ValueError("no such place")

    with pytest.raises(ValueError):
        online.look_up(broken)
    assert calls == [1]


def test_only_look_ups_are_ever_repeated():
    assert brain._LOOK_UPS <= brain._READ_ONLY_TOOLS


# --- the checks themselves -------------------------------------------------------------
def test_a_server_that_answers_is_reachable(monkeypatch):
    monkeypatch.setattr(online, "has_route", lambda: True)
    with socket.create_server(("127.0.0.1", 0)) as server:
        monkeypatch.setattr(online, "_HOST", "127.0.0.1")
        monkeypatch.setattr(online, "_PORT", server.getsockname()[1])
        assert REAL_REACHABLE()


def test_a_name_look_up_that_hangs_counts_as_unreachable(monkeypatch):
    monkeypatch.setattr(online.socket, "create_connection", lambda *a, **k: time.sleep(2) or mock.Mock())
    started = time.monotonic()
    assert not REAL_REACHABLE() and time.monotonic() - started < 2


def test_no_way_out_means_no_route(monkeypatch):
    monkeypatch.setattr(online.socket.socket, "connect", mock.Mock(side_effect=OSError(10051, "unreachable network")), raising=False)
    assert not REAL_ROUTE()


def test_one_lost_packet_is_not_a_lost_connection(monkeypatch):
    answers = iter([False, True, True, True, True, True])
    monkeypatch.setattr(online, "_DOUBT_AFTER", 0)
    monkeypatch.setattr(online, "reachable", lambda: next(answers))
    with online.Watch() as line:
        time.sleep(0.5)
        assert not line.lost()


def test_an_answer_in_time_sends_no_probe(monkeypatch):
    probes = []
    monkeypatch.setattr(online, "reachable", lambda: probes.append(1) or True)
    with online.Watch() as line:
        assert not line.lost()
    time.sleep(0.1)
    assert probes == []
