"""
Batch 3: the local MCP server (jarvis/mcp_server.py), the owner's spoken yes
for other programs (approval.ask_owner / answer_owner) and background mode
(JARVIS_BACKGROUND in clicking.click).

Nothing here touches Windows: every call that would read the screen, click
or type is replaced. The server tests run the REAL server (uvicorn on a free
port) and talk to it with the REAL MCP client, so the token check, the Host
check and the tool list are tested exactly as Claude Code would meet them.
"""

import asyncio
import contextlib
import socket
import threading
import time
from types import SimpleNamespace

import httpx
import pytest

from jarvis import approval, config, mcp_server, timing
from jarvis.tools import clicking

TOKEN = "t" * 40


@pytest.fixture(autouse=True)
def clean_approval(monkeypatch):
    """Each test starts with no open question and no announcer."""
    monkeypatch.setattr(approval, "_waiting", None)
    monkeypatch.setattr(approval, "_requested", None)
    monkeypatch.setattr(approval, "_owner_question", None)
    monkeypatch.setattr(approval, "_announce", None)
    monkeypatch.setattr(config, "DRY_RUN", False)


# --- approval.ask_owner / answer_owner ---------------------------------------------
def _ask_in_thread(timeout: float = 2.0):
    """ask_owner blocks like the server's worker thread does; run it on one."""
    result: list = []
    asked = threading.Event()
    approval.set_announcer(lambda q: asked.set())
    worker = threading.Thread(target=lambda: result.append(approval.ask_owner("Shall I click Send?", timeout)))
    worker.start()
    assert asked.wait(1), "the question was never announced"
    return worker, result


def test_a_spoken_yes_approves_and_gets_a_short_reply():
    worker, result = _ask_in_thread()
    assert approval.answer_owner("yes please") == "Okay."
    worker.join(1)
    assert result == [True]


def test_any_other_reply_is_a_no_and_goes_on_as_a_normal_request():
    worker, result = _ask_in_thread()
    assert approval.answer_owner("what's the time") is None  # None = handle it as a request
    worker.join(1)
    assert result == [False]


def test_silence_is_a_no():
    worker, result = _ask_in_thread(timeout=0.1)
    worker.join(1)
    assert result == [False]
    assert approval.answer_owner("yes") is None  # too late: nothing is open any more


def test_with_no_question_open_a_yes_is_a_normal_request():
    assert approval.answer_owner("yes") is None


def test_without_a_voice_loop_nobody_can_answer_so_it_fails_loudly():
    with pytest.raises(RuntimeError, match="voice loop is off"):
        approval.ask_owner("Shall I?", 1)


def test_answering_a_program_drops_an_older_question_of_jarvis():
    approval.wait_for("voice", approval.Pending("Shall I type hi?", "type_text", "{}", "a web page"))
    worker, _ = _ask_in_thread()
    approval.answer_owner("yes")
    worker.join(1)
    # Only the newest question can be answered: that "yes" must not ALSO
    # approve the stored type_text on Jarvis's next message.
    assert approval.begin("voice", "yes") == (None, None)


def test_the_listener_answers_a_programs_question_without_the_model(tmp_path, monkeypatch):
    listener = pytest.importorskip("jarvis.voice.listener")
    monkeypatch.setattr(listener.brain, "ask", lambda *a, **k: pytest.fail("the model was asked"))
    monkeypatch.setattr(approval, "answer_owner", lambda text: "Okay.")
    lis = object.__new__(listener.Listener)
    lis.heard_at = time.monotonic()
    said: list = []
    clock = timing.Clock(time.monotonic(), "click", "yes")
    reply = lis._answer("yes", SimpleNamespace(say=said.append), clock)
    assert reply == "Okay." and said == ["Okay."] and clock.path == "approved"


# --- guarded actions ----------------------------------------------------------------
def test_an_action_runs_only_after_a_yes(monkeypatch):
    asked: list = []
    monkeypatch.setattr(approval, "ask_owner", lambda q, t: asked.append(q) or False)
    result = mcp_server.guarded("click", {"target": "Send"}, lambda: pytest.fail("clicked without a yes"))
    assert result.startswith("Not done")
    # The question is written from the action itself, not by the program.
    assert asked == ['Another program wants me to click "Send". Shall I?']


def test_after_a_yes_the_action_runs_and_its_result_goes_back(monkeypatch):
    monkeypatch.setattr(approval, "ask_owner", lambda q, t: True)
    assert mcp_server.guarded("press_keys", {"keys": "ctrl+s"}, lambda: "Done: pressed ctrl+s") == "Done: pressed ctrl+s"


def test_a_risky_control_the_yes_did_not_name_is_refused_and_not_left_open(monkeypatch):
    monkeypatch.setattr(approval, "ask_owner", lambda q, t: True)
    result = mcp_server.guarded("click", {"target": "the blue button"},
                                lambda: approval.request('Shall I click "Delete account"?'))
    assert result.startswith("Not done") and "Delete account" in result
    assert approval.take_request() is None  # Jarvis's next request won't inherit it


def test_a_dry_run_asks_nothing(monkeypatch):
    monkeypatch.setattr(config, "DRY_RUN", True)
    monkeypatch.setattr(approval, "ask_owner", lambda q, t: pytest.fail("asked in a dry run"))
    assert mcp_server.guarded("click", {"target": "Send"}, lambda: "Dry run: would click") == "Dry run: would click"


# --- background mode ------------------------------------------------------------------
@pytest.fixture
def found_without_uia(monkeypatch):
    """A control UI Automation can't press, so only the mouse could click it."""
    found = SimpleNamespace(x=400, y=300, label="Map", description="the map", control=None)
    monkeypatch.setattr(clicking.pointing, "find", lambda target: found)
    monkeypatch.setattr(config, "CURSOR_SHOW_ACTIONS", False)
    clicks: list = []
    monkeypatch.setattr(clicking, "_mouse_click", lambda x, y: clicks.append((x, y)))
    monkeypatch.setattr(clicking, "_settle", lambda title: None)
    monkeypatch.setattr(clicking, "front_window_title", lambda: "Maps")
    return clicks


def test_background_mode_never_takes_the_mouse(monkeypatch, found_without_uia):
    monkeypatch.setattr(config, "BACKGROUND", True)
    result = clicking.click("the map")
    assert found_without_uia == [] and "nothing was clicked" in result


def test_without_background_mode_the_mouse_still_clicks(monkeypatch, found_without_uia):
    monkeypatch.setattr(config, "BACKGROUND", False)
    assert clicking.click("the map").startswith("Done")
    assert found_without_uia == [(400, 300)]


# --- the real server --------------------------------------------------------------------
def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@contextlib.contextmanager
def _serve(allow_actions: bool = True):
    """Run the real server on a free port in a thread; yield the port."""
    uvicorn = pytest.importorskip("uvicorn")
    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(mcp_server.build_app(TOKEN, port, allow_actions=allow_actions),
                                           host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        assert time.monotonic() < deadline, "server didn't start"
        time.sleep(0.05)
    try:
        yield port
    finally:
        server.should_exit = True
        thread.join(5)


@pytest.fixture
def served(monkeypatch):
    """The real server, actions on, with the screen and the click stubbed."""
    monkeypatch.setattr(mcp_server, "read_screen", lambda: "Window in front: 'Notepad'")
    monkeypatch.setattr(mcp_server, "click", lambda target: f"clicked {target}")
    with _serve() as port:
        yield port


def _call(port: int, token: str = TOKEN, tool: str | None = None, args: dict | None = None):
    from mcp import ClientSession
    from mcp.client.streamable_http import streamable_http_client

    async def run():
        async with httpx.AsyncClient(headers={"Authorization": f"Bearer {token}"}) as http, \
                streamable_http_client(f"http://127.0.0.1:{port}/mcp", http_client=http) as (read, write, _):
            async with ClientSession(read, write) as session:
                await session.initialize()
                if tool is None:
                    return sorted(t.name for t in (await session.list_tools()).tools)
                return (await session.call_tool(tool, args or {})).content[0].text

    return asyncio.run(run())


def test_the_server_lists_its_tools_to_a_program_with_the_token(served):
    assert _call(served) == ["click", "press_keys", "read_screen", "screenshot", "type_text"]


def test_a_tool_call_goes_through(served):
    assert _call(served, tool="read_screen") == "Window in front: 'Notepad'"
    assert _call(served, tool="click", args={"target": "Save"}) == "clicked Save"


@pytest.mark.parametrize("headers", [{}, {"Authorization": "Bearer wrong"}, {"Authorization": TOKEN}])
def test_no_token_or_a_wrong_one_is_turned_away(served, headers):
    response = httpx.post(f"http://127.0.0.1:{served}/mcp", headers=headers, json={})
    assert response.status_code == 401


def test_a_foreign_host_name_is_turned_away_even_with_the_token(served):
    # DNS rebinding: a web page's own domain name pointed at 127.0.0.1.
    response = httpx.post(f"http://127.0.0.1:{served}/mcp", json={},
                          headers={"Authorization": f"Bearer {TOKEN}", "Host": "evil.example:80",
                                   "Content-Type": "application/json", "Accept": "application/json, text/event-stream"})
    assert response.status_code in (400, 403, 421)


def test_without_control_apps_only_the_reading_tools_exist():
    with _serve(allow_actions=False) as port:
        assert _call(port) == ["read_screen", "screenshot"]
