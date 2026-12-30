"""2026-12-30: "Actually changed my mind, could you open Twitter and scroll for me?" took 61 s. Never again."""

import http.server
import threading
import time
import types

import pytest

from jarvis import instant, llm
from jarvis.tools import clicking, desktop

X = {"url": "https://x.com/home", "keep_scrolling": True}


# --- the words before the request -------------------------------------------------
@pytest.mark.parametrize("text", [
    "Actually changed my mind, could you open Twitter and scroll for me?", "no wait, open twitter and scroll",
    "Never mind, open Twitter and scroll instead.", "I've changed my mind. Open Twitter and scroll."])
def test_small_talk_first_still_skips_the_model(text):
    found = instant.match(text, {"open_website"})
    assert (found.tool, found.arguments) == ("open_website", X)


@pytest.mark.parametrize("text", ["never mind", "actually", "I changed my mind", "no", "wait"])
def test_small_talk_alone_does_nothing(text):
    assert instant.match(text, {"open_website", "stop_autoscroll", "open_app", "media"}) is None


# --- the model connection ---------------------------------------------------------
@pytest.fixture
def server(monkeypatch):
    """A model server on this laptop. `hang`: how many of the first requests get no answer."""
    state = types.SimpleNamespace(hang=0, seen=0, free=threading.Event())

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            state.seen += 1
            if state.seen <= state.hang:
                state.free.wait(10)
                return
            body = b'data: {"choices": [{"delta": {"content": "hi"}}]}\n\ndata: [DONE]\n\n'
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    monkeypatch.setattr(llm, "_URL", f"http://127.0.0.1:{httpd.server_port}/chat/completions")
    monkeypatch.setattr(llm, "_SPARE_AFTER", 0.3)
    yield state
    state.free.set()
    httpd.shutdown()


def words(stream):
    return "".join(c["choices"][0]["delta"]["content"] for c in stream)


def test_a_stalled_request_is_overtaken_by_a_spare(server):
    server.hang, slow, started = 1, [], time.monotonic()
    assert words(llm.stream("s", on_slow=lambda: slow.append(1), model="m", messages=[])) == "hi"
    assert time.monotonic() - started < 2 and server.seen == 2 and slow == [1]


def test_a_quick_answer_costs_one_request(server):
    assert words(llm.stream("s", model="m", messages=[])) == "hi"
    time.sleep(0.5)
    assert server.seen == 1


def test_a_dead_line_is_reported_instead_of_waited_for(server, monkeypatch):
    monkeypatch.setattr(llm, "_STREAM_TIMEOUT", llm.urllib3.Timeout(connect=0.5, read=0.8))
    server.hang, started = 99, time.monotonic()
    with pytest.raises(llm.ModelError, match="could not reach"):
        llm.stream("s", model="m", messages=[])
    assert time.monotonic() - started < 3 and server.seen == 2  # no more tries after two dead ones


def test_no_spare_goes_out_after_stop(server):
    server.hang = 1
    stopped = threading.Event()
    stopped.set()
    threading.Timer(0.8, server.free.set).start()
    with pytest.raises(llm.ModelError):
        llm.stream("s", cancelled=stopped, model="m", messages=[])
    assert server.seen == 1


# --- pages and clicks ---------------------------------------------------------------
@pytest.fixture
def browser(monkeypatch):
    """Brave in front. Opening a page changes its title to `after`, and that never names the site."""
    state = types.SimpleNamespace(title="Old page - Brave", after="New Tab - Brave", scrolls=[])
    monkeypatch.setattr(desktop, "_default_browser", lambda: "brave.exe")
    monkeypatch.setattr(desktop, "_program_name", lambda hwnd: "brave.exe")
    monkeypatch.setattr(desktop, "_titles", lambda programs: {7: state.title})
    monkeypatch.setattr(desktop, "_find_window", lambda word, program=None: 7 if not word else None)
    monkeypatch.setattr(desktop, "_user32", types.SimpleNamespace(GetForegroundWindow=lambda: 7))
    monkeypatch.setattr(desktop, "_bring_to_front", lambda hwnd: None)
    monkeypatch.setattr(desktop, "front_window_title", lambda: state.title)
    monkeypatch.setattr(desktop.webbrowser, "open", lambda url: setattr(state, "title", state.after))
    monkeypatch.setattr(desktop, "autoscroll", lambda **k: state.scrolls.append(k) or "Scrolling at normal speed")
    return state


def test_a_slow_page_does_not_hold_up_scrolling(browser):
    started = time.monotonic()
    assert desktop.open_website(**X).startswith("Opened https://x.com/home in front. Scrolling")
    assert time.monotonic() - started < 0.5  # was 4.1 s
    assert (browser.scrolls[0]["window"], browser.scrolls[0]["other"]) == ("x", "Brave")


def test_a_page_to_be_read_gets_a_moment_to_load(browser):
    started = time.monotonic()
    assert desktop.open_website("https://x.com/home").startswith("Opened ")
    assert 0.9 < time.monotonic() - started < 1.8


def test_scrolling_settles_for_the_browser_when_the_title_never_names_the_site(monkeypatch):
    now, presses = [0.0], []
    monkeypatch.setattr(desktop, "time", types.SimpleNamespace(monotonic=lambda: now[0]))
    monkeypatch.setattr(desktop, "_front_window_title", lambda: "Home - Brave")
    monkeypatch.setattr(desktop, "_front_address", lambda: "")
    monkeypatch.setattr(desktop, "_press", lambda key: presses.append(now[0]))

    def wait(seconds):
        now[0] += seconds
        return now[0] > 12

    monkeypatch.setattr(desktop, "_scroll_stop", types.SimpleNamespace(wait=wait))
    desktop._scroll_loop("x", 1, 0x28, 30, other="Brave")
    assert presses[0] == 9 and len(presses) == 4


def test_a_click_does_not_wait_for_the_cursor(monkeypatch):
    from jarvis.tools import pointing

    never = threading.Event()  # a cursor that never lands
    found = pointing.Found.__new__(pointing.Found)
    for name, value in dict(x=1, y=1, label="Save", control=None, hwnd=None, description="'Save'").items():
        object.__setattr__(found, name, value)
    pressed = []
    monkeypatch.setattr(clicking, "_find", lambda *a: found)
    monkeypatch.setattr(clicking.pointer, "point", lambda *a: never)
    monkeypatch.setattr(clicking, "_mouse_click", lambda x, y: pressed.append((x, y)))
    monkeypatch.setattr(clicking, "front_window_title", lambda: "Notes")
    monkeypatch.setattr(clicking.config, "CURSOR_SHOW_ACTIONS", True)
    monkeypatch.setattr(clicking.config, "BACKGROUND", False)
    started = time.monotonic()
    assert clicking.click("Bold").startswith("Done: ")
    assert pressed == [(1, 1)] and time.monotonic() - started < 0.6  # only _settle's 0.3 s
