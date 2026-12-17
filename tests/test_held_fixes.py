"""Tests for the 2026-12-16 fixes: phantom speech, model-request logging,
Browse error messages, and the clipboard tool behind diagram requests."""

import json

import pytest


# --- phantom speech: whole utterances Whisper makes up -----------------------
@pytest.mark.parametrize("text", [
    "Thank you for watching and see you next time.",  # the 2026-12-16 live case
    "Thanks for watching!", "you", "Bye bye bye.", "Thank you.",
    "Please subscribe and thank you so much for watching",
])
def test_made_up_phrases_are_dropped(text):
    listener = pytest.importorskip("jarvis.voice.listener")
    assert listener.is_whisper_junk(text)


@pytest.mark.parametrize("text", [
    "Thank you, open Spotify", "open youtube and thank them", "what did you watch", "bye the way, mute it",
])
def test_real_requests_with_those_words_get_through(text):
    listener = pytest.importorskip("jarvis.voice.listener")
    assert not listener.is_whisper_junk(text)


# --- model requests (jarvis/llm.py): retries, errors and streaming ------------
class _FakeResponse:
    """Stands in for a urllib3 response: a status, a body, and read1() pieces."""

    def __init__(self, status=200, body=b"", pieces=(), headers=None):
        self.status, self.data, self.headers = status, body, headers or {}
        self._pieces = list(pieces)
        self.closed = False

    def read1(self, _amount):
        return self._pieces.pop(0) if self._pieces else b""

    def drain_conn(self):
        self._pieces = []

    def close(self):
        self.closed = True


def _fake_pool(monkeypatch, responses):
    from jarvis import llm
    sent = []

    def request(method, url, **kwargs):
        sent.append(kwargs)
        reply = responses.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(llm._pool, "request", request)
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)  # no real waiting between retries
    return llm, sent


def test_model_request_retries_a_429_and_logs_it(monkeypatch, capsys):
    ok = _FakeResponse(body=b'{"choices": [{"message": {"content": "hi"}}]}')
    llm, sent = _fake_pool(monkeypatch, [_FakeResponse(429, b'{"error": {"message": "slow down"}}'), ok])
    assert llm.complete("s", model="m", messages=[]) == "hi"
    assert len(sent) == 2 and sent[0]["headers"]["x-opencode-session"] == "s"
    assert "[llm] HTTP 429 from /inference/go/v1/chat/completions; retry 1 of 2" in capsys.readouterr().out


def test_model_refusal_is_not_retried_and_says_why(monkeypatch):
    gone = _FakeResponse(410, b'{"type": "error", "error": {"message": "Model x has been deprecated."}}')
    llm, sent = _fake_pool(monkeypatch, [gone])
    with pytest.raises(llm.ModelError, match="HTTP 410 .*Model x has been deprecated"):
        llm.complete("s", model="x", messages=[])
    assert len(sent) == 1


def test_connection_errors_are_retried_then_raised(monkeypatch, capsys):
    import urllib3
    error = urllib3.exceptions.NewConnectionError(None, "no internet")
    llm, sent = _fake_pool(monkeypatch, [error, error, error])
    with pytest.raises(llm.ModelError, match="could not reach the model server"):
        llm.complete("s", model="m", messages=[])
    assert len(sent) == 3 and capsys.readouterr().out.count("[llm]") == 2


def test_stream_yields_each_piece_even_split_across_reads(monkeypatch):
    pieces = [b'data: {"choices": [{"delta": {"content": "Hel"}}]}\n\n', b'data: {"choices": [{"del',
              b'ta": {"content": "lo"}}]}\n\n: keep-alive\n\ndata: [DONE]\n\n']
    llm, _ = _fake_pool(monkeypatch, [_FakeResponse(pieces=pieces)])
    words = [c["choices"][0]["delta"]["content"] for c in llm.stream("s", model="m", messages=[])]
    assert words == ["Hel", "lo"]


def test_stream_error_after_start_raises(monkeypatch):
    pieces = [b'data: {"error": {"message": "overloaded"}}\n\n']
    llm, _ = _fake_pool(monkeypatch, [_FakeResponse(pieces=pieces)])
    with pytest.raises(llm.ModelError, match="overloaded"):
        list(llm.stream("s", model="m", messages=[]))


def test_jarvis_no_longer_loads_the_openai_library():
    import subprocess
    import sys
    code = "import sys; import jarvis.brain; print('openai' in sys.modules, 'httpx' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert out.split()[-2:] == ["False", "False"]


# --- the hidden Claude Code loads only the Google connectors ---------------------
def test_claude_learns_which_servers_to_skip(monkeypatch, tmp_path, capsys):
    mod = pytest.importorskip("jarvis.tools.claude_connectors")
    monkeypatch.setattr(mod, "_SKIP_FILE", tmp_path / "claude_skip.json")
    assert mod._learn_skips(["claude.ai Gmail", "vibe-trading", "claude.ai Canva"]) is True
    assert mod._skipped_servers() == ["claude.ai Canva", "vibe-trading"]
    assert "vibe-trading" in capsys.readouterr().out
    assert mod._learn_skips(["claude.ai Gmail", "claude.ai Google Drive", "vibe-trading"]) is False
    denied = json.loads(mod._slim_settings())["deniedMcpServers"]
    assert {"serverName": "vibe-trading"} in denied and len(denied) == 2


# --- Browse: a failing script reports its message, not just a stack -------------
def test_browse_error_wrapper_returns_the_message(monkeypatch):
    from jarvis.tools import browse
    sent = {}
    monkeypatch.setattr(browse, "_execute", lambda code, timeout_s=45, tab=None: sent.setdefault("code", code))
    browse.use_browser("return 1", background=True)
    assert "String(__err)" in sent["code"]  # the message, which Browse leaves out of err.stack


# --- the clipboard tool ---------------------------------------------------------
def test_clipboard_refuses_empty_text_and_sends_utf16_without_bom(monkeypatch):
    from jarvis.tools import basic
    calls = []
    monkeypatch.setattr(basic.subprocess, "run", lambda args, **kw: calls.append((args, kw)))
    assert "empty" in basic.copy_to_clipboard("  ")
    assert calls == []
    basic.copy_to_clipboard("graph TD\n  A --> B")
    args, kw = calls[0]
    assert args == ["clip"] and not kw["input"].startswith(b"\xff\xfe")  # no byte-order mark
    assert kw["input"].decode("utf-16-le").startswith("graph TD")


# --- Browse: pages open in front by default (owner's wish, 2026-12-17) -----------
def test_use_browser_shows_a_kept_open_tab_by_default(monkeypatch):
    from jarvis.tools import browse
    calls = []
    monkeypatch.setattr(browse, "_execute",
                        lambda code, timeout_s=45, tab=None: calls.append((code, tab)) or "done")
    assert browse.use_browser("await page.goto('https://example.com')") == "done"
    (opener, no_tab), (script, tab) = calls
    assert no_tab is None and tab.startswith("jarvis-")
    assert "keepOpen: true" in opener and f'"{tab}"' in opener  # named tab, never idle-closed
    assert script.startswith("await page.bringToFront();")      # raised before it works
    assert "page.close" not in script                            # and left open afterwards


def test_use_browser_in_the_background_closes_its_hidden_tab(monkeypatch):
    from jarvis.tools import browse
    calls = []
    monkeypatch.setattr(browse, "_execute",
                        lambda code, timeout_s=45, tab=None: calls.append((code, tab)) or "done")
    browse.use_browser("return 1", background=True)
    [(script, tab)] = calls
    assert tab is None and "bringToFront" not in script and "page.close" in script


def test_use_browser_says_so_when_the_relay_keeps_the_tab_hidden(monkeypatch):
    from jarvis.tools import browse
    replies = iter(["opened", "42\nWarnings:\n- page.bringToFront(): browse blocked Page.bringToFront: ..."])
    monkeypatch.setattr(browse, "_execute", lambda code, timeout_s=45, tab=None: next(replies))
    assert "OPENCODE_BROWSER_ALLOW_FOREGROUND" in browse.use_browser("return 42")
