"""
Jarvis asking Alfred. A pretend Alfred on this laptop answers; the real app,
its data and its token are never touched.
"""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from jarvis import approval, brain
from jarvis.tools import alfred


@pytest.fixture
def door(monkeypatch):
    """A pretend Alfred. `door.seen` holds what it was asked, `door.reply` what it says."""
    class Door(BaseHTTPRequestHandler):
        seen, reply, status = [], {"result": {"content": [{"type": "text", "text": "Open tasks: 2"}]}}, 200

        def do_POST(self):
            Door.seen.append((dict(self.headers), json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
            out = json.dumps(Door.reply).encode()
            self.send_response(Door.status)
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Door)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(alfred, "_URL", f"http://127.0.0.1:{server.server_port}/mcp")
    monkeypatch.setattr(alfred, "token", lambda: "pretend")
    yield Door
    server.shutdown()
    server.server_close()


def test_pending_asks_with_the_token(door):
    assert alfred.alfred_pending() == "Open tasks: 2"
    headers, body = door.seen[0]
    assert headers["Authorization"] == "Bearer pretend"
    assert body["method"] == "tools/call" and body["params"] == {"name": "pending", "arguments": {}}


def test_each_tool_uses_alfreds_own_words(door):
    alfred.alfred_calendar("2026-12-31")
    alfred.alfred_mail("Riya")
    alfred.alfred_notes(query="moats")
    alfred.alfred_notes(path="Moats.md")
    alfred.alfred_add_task("Buy milk", due="2026-12-31")
    assert [b["params"] for _, b in door.seen] == [
        {"name": "find_events", "arguments": {"from": "2026-12-31", "to": "2026-12-31"}},
        {"name": "find_mail", "arguments": {"query": "Riya"}},
        {"name": "find_notes", "arguments": {"query": "moats"}},
        {"name": "read_note", "arguments": {"path": "Moats.md"}},
        {"name": "add_task", "arguments": {"title": "Buy milk", "due": "2026-12-31"}},
    ]


def test_trouble_is_said_in_words(door, monkeypatch):
    door.status = 401
    assert "refused" in alfred.alfred_pending()
    monkeypatch.setattr(alfred, "token", lambda: None)
    assert "Settings" in alfred.alfred_pending()
    monkeypatch.setattr(alfred, "token", lambda: "pretend")
    monkeypatch.setattr(alfred, "_URL", "http://127.0.0.1:9/mcp")  # nothing listens there
    assert "isn't answering" in alfred.alfred_pending()


def test_a_missing_token_is_none_not_an_error(monkeypatch):
    monkeypatch.setattr(alfred, "_TOKEN_NAME", "no-such-token.Alfred (test)")
    assert alfred.token() is None


def test_what_alfred_says_counts_as_outside_text():
    """Anyone can send a mail or a calendar invitation, so their words may not steer the laptop unasked."""
    reads = {"alfred_pending", "alfred_calendar", "alfred_mail", "alfred_notes"}
    assert reads <= set(approval.OUTSIDE_TEXT)
    assert reads <= brain._PARALLEL_SAFE_TOOLS
    assert "alfred_add_task" not in brain._PARALLEL_SAFE_TOOLS


def test_the_prompt_mentions_alfred_only_when_he_is_there(monkeypatch):
    monkeypatch.setattr(brain, "TOOL_FUNCTIONS", {})
    assert "alfred_pending" not in brain._system_message()["content"]
    monkeypatch.setattr(brain, "TOOL_FUNCTIONS", {"alfred_pending": alfred.alfred_pending})
    assert "alfred_pending" in brain._system_message()["content"]
