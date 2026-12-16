"""Tests for the 2026-12-16 fixes: phantom speech, model-request logging,
Browse error messages, and the clipboard tool behind diagram requests."""

import logging

import httpx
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


# --- model requests: refused and retried calls leave a log line ---------------
def test_failed_model_response_is_logged(capsys):
    from jarvis import llm
    request = httpx.Request("POST", "https://opencode.ai/inference/go/v1/chat/completions")
    llm._log_failed_response(httpx.Response(429, request=request))
    llm._log_failed_response(httpx.Response(200, request=request))  # success: silent
    out = capsys.readouterr().out
    assert "[llm] HTTP 429 from /inference/go/v1/chat/completions" in out
    assert out.count("[llm]") == 1


def test_openai_retry_lines_are_passed_on(capsys):
    from jarvis import llm  # noqa: F401  (installs the filter)
    logging.getLogger("openai._base_client").info("Retrying request to %s in %f seconds", "/chat/completions", 0.4)
    assert "[llm] Retrying request to /chat/completions" in capsys.readouterr().out


# --- Browse: a failing script reports its message, not just a stack -------------
def test_browse_error_wrapper_returns_the_message(monkeypatch):
    from jarvis.tools import browse
    sent = {}
    monkeypatch.setattr(browse, "_execute", lambda code, timeout_s=45: sent.setdefault("code", code))
    browse.use_browser("return 1")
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
