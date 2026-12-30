"""The 2026-12-30 speed work: shared TLS settings, words shown as they are written, the hidden wait."""

import ssl
import time
from unittest.mock import patch

from jarvis import brain, llm, net, stop, timing
from jarvis.voice import audio


# --- one TLS context for every connection (net.py) ------------------------------------
def test_both_pools_share_one_strict_context():
    context = net.tls_context()
    assert context is net.tls_context()
    # The part that must never weaken: certificate AND host name are checked.
    assert context.verify_mode == ssl.CERT_REQUIRED and context.check_hostname
    for pool in (net.pool, llm._pool):
        assert pool.connection_from_url("https://example.invalid/").conn_kw["ssl_context"] is context
        assert "ca_certs" not in pool.connection_pool_kw  # would be read again per connection
        assert "ssl_context" not in pool.connection_from_url("http://example.invalid/").conn_kw


# --- text replies show words before the sentence ends (brain.py, audio.py) -------------
class _Words:
    """Looks like llm.stream(): a reply arriving in pieces."""

    def __iter__(self):
        for piece in ("Sunny ", "and war", "m today. Take ", "a hat."):
            yield {"choices": [{"delta": {"content": piece}}]}

    def close(self):
        pass


def _shown(monkeypatch, gate=None):
    shown = []
    monkeypatch.setattr(audio.indicator, "set_reply", shown.append)
    monkeypatch.setattr(audio.indicator, "set_state", lambda s: None)
    monkeypatch.setattr(brain, "_open_stream", lambda session, **request: _Words())
    speaker = audio.TextReply(timing.Clock(time.monotonic(), "key", "weather"))

    def say(sentence):  # what listener._answer passes to brain.ask
        speaker.say(sentence)

    say.partial = speaker.partial
    with patch.dict(brain.TOOL_FUNCTIONS, {}, clear=True):
        brain.ask("how is it outside", session_id="speed-test", on_sentence=say, spoken=False, gate=gate)
    brain.forget("speed-test")
    return shown


def test_whole_words_appear_as_they_arrive_and_the_reply_ends_complete(monkeypatch):
    shown = _shown(monkeypatch)
    assert shown[0] == "Sunny"  # before the first full stop
    assert "Sunny and war" not in shown  # never half a word
    assert shown[-1] == "Sunny and warm today. Take a hat."


def test_no_preview_while_the_follow_up_check_is_pending(monkeypatch):
    shown = _shown(monkeypatch, gate=lambda: None)
    assert shown[0] == "Sunny and warm today."  # held until a whole sentence passed the check


def test_a_stopped_text_reply_previews_nothing(monkeypatch):
    shown = []
    monkeypatch.setattr(audio.indicator, "set_reply", shown.append)
    try:
        stop._flag.set()
        audio.TextReply().partial("Sunny")
    finally:
        stop.clear()
    assert shown == []


# --- the quiet before the origin is logged (timing.py) ---------------------------------
def test_end_wait_is_recorded_and_summed():
    clock = timing.Clock(time.monotonic(), "click", "hi")
    clock.end_wait = 0.72
    clock.mark("done")
    record = clock.record()
    assert record["end_wait"] == 720
    assert "p50 720" in timing.table([record, {k: v for k, v in record.items() if k != "end_wait"}])


# --- GPT models have no "minimal" effort (config.py) -----------------------------------
def test_brain_effort_is_none_only_for_gpt_at_the_minimal_setting(monkeypatch):
    from jarvis import config

    monkeypatch.setattr(config, "REASONING_EFFORT", "minimal")
    assert config.reasoning_effort("gpt-6-luna") == "none"
    assert config.reasoning_effort("muse-ember-1.1") == "minimal"  # rejects "none"
    monkeypatch.setattr(config, "REASONING_EFFORT", "low")
    assert config.reasoning_effort("gpt-6-luna") == "low"  # what you set is what is sent
