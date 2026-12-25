"""The six-clocks timing log (jarvis/timing.py) and the places that mark it."""

import json
import time
from unittest.mock import patch

import pytest

from jarvis import brain, timing


# --- the Clock -----------------------------------------------------------------------
def test_a_stage_keeps_its_first_time_and_times_count_from_the_origin():
    clock = timing.Clock(origin=time.monotonic() - 0.5, trigger="key", text="volume up")
    clock.mark("transcript")
    time.sleep(0.02)
    clock.mark("transcript")  # a second mark is ignored
    ms = clock.record()["ms"]["transcript"]
    assert 490 <= ms <= 515  # about 500 ms after the key came up, not 520


def test_tools_are_listed_and_the_first_one_sets_tool_start_and_tool_end():
    origin = 100.0
    clock = timing.Clock(origin, "typed", "open notepad and type hi")
    clock.tool("open_app", 100.2, 100.5)
    clock.tool("type_text", 100.6, 100.7)
    rec = clock.record()
    assert rec["ms"]["tool_start"] == 200 and rec["ms"]["tool_end"] == 500  # the first tool
    assert [t["name"] for t in rec["tools"]] == ["open_app", "type_text"]
    assert rec["tools"][1] == {"name": "type_text", "start": 600, "end": 700}


def test_write_appends_one_json_line_per_request(tmp_path):
    file = tmp_path / "runs" / "timing.jsonl"  # the folder is made on first write
    for text in ("one", "two"):
        clock = timing.Clock(time.monotonic(), "key", text)
        clock.mark("done")
        clock.write(file)
    lines = file.read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["text"] for line in lines] == ["one", "two"]


# --- reading it back: python -m jarvis.timing ------------------------------------------
def _row(path="model", rounds=1, **ms):
    return {"at": "", "trigger": "key", "text": "", "path": path, "rounds": rounds, "error": None,
            "ms": ms, "tools": []}


def test_percentile_is_nearest_rank():
    values = list(range(1, 101))  # 1..100
    assert timing.percentile(values, 50) == 50
    assert timing.percentile(values, 95) == 95
    assert timing.percentile([7], 95) == 7


def test_table_shows_p50_p95_and_the_paths(tmp_path):
    file = tmp_path / "timing.jsonl"
    rows = [_row("instant", 0, transcript=100, first_audio=300 + i) for i in range(3)]
    rows += [_row("instant", 1, transcript=100, first_token=900, first_audio=1500)]  # fell back
    rows += [_row("model", 1, transcript=100, first_token=1000, first_audio=1800)]
    file.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    text = timing.table(timing.read(file, last=50))
    assert "5 requests: 4 instant, 0 learned (1 fell back to the model), 0 approved, 1 model" in text
    first_audio = next(line for line in text.splitlines() if line.startswith("first_audio"))
    assert first_audio.split() == ["first_audio", "5", "302", "1800"]
    assert next(line for line in text.splitlines() if line.startswith("tool_start")).split()[1] == "0"

    only_model = timing.read(file, last=50, path="model")
    assert len(only_model) == 1
    assert len(timing.read(file, last=2)) == 2  # the newest two


def test_reading_a_missing_log_says_so(tmp_path):
    with pytest.raises(FileNotFoundError, match="written after each"):
        timing.read(tmp_path / "nothing.jsonl")


# --- brain.ask marks the clock ----------------------------------------------------------
class _FakeStream:
    """Looks like llm.stream(): one short spoken reply."""

    def __iter__(self):
        yield {"choices": [{"delta": {"content": "Sunny today."}}]}

    def close(self):
        pass


def _ask(text, tools, clock):
    with (
        patch.object(brain, "_open_stream", lambda session, **request: _FakeStream()),
        patch.dict(brain.TOOL_FUNCTIONS, tools, clear=True),
    ):
        reply = brain.ask(text, session_id="timing-test", on_sentence=lambda s: None, clock=clock)
    brain.forget("timing-test")
    return reply


def test_an_instant_request_is_logged_as_instant_with_no_model_round():
    clock = timing.Clock(time.monotonic(), "key", "volume up")
    _ask("volume up", {"set_volume": lambda **kw: "Volume is 40% on Speakers."}, clock)
    rec = clock.record()
    assert (rec["path"], rec["rounds"]) == ("instant", 0)
    assert "first_token" not in rec["ms"]
    assert [t["name"] for t in rec["tools"]] == ["set_volume"]


def test_a_model_request_counts_its_round_and_first_token():
    clock = timing.Clock(time.monotonic(), "key", "what's the weather")
    assert _ask("what's the weather", {"set_volume": lambda **kw: "x"}, clock) == "Sunny today."
    rec = clock.record()
    assert (rec["path"], rec["rounds"]) == ("model", 1)
    assert rec["ms"]["first_token"] >= 0
    assert rec["tools"] == []


def test_without_a_clock_ask_works_as_before():
    assert _ask("what's the weather", {}, None) == "Sunny today."  # chat.py and server.py pass none


# --- the listener writes one line even when the brain fails ------------------------------
def test_a_failed_request_still_writes_its_timing_line(tmp_path, monkeypatch):
    listener = pytest.importorskip("jarvis.voice.listener")
    file = tmp_path / "timing.jsonl"
    monkeypatch.setattr(timing, "LOG_FILE", file)
    monkeypatch.setattr(listener.audio, "play", lambda *a, **k: None)

    lis = object.__new__(listener.Listener)

    def broken(text, speaker, clock, gate=None):
        raise RuntimeError("no internet")

    lis._answer = broken

    class Quiet:
        def say(self, _):
            pass

        def finish(self):
            pass

    clock = timing.Clock(time.monotonic(), "typed", "what's the weather")
    lis._respond("what's the weather", Quiet(), clock)
    rec = json.loads(file.read_text(encoding="utf-8"))
    assert rec["error"] == "no internet"
    assert "done" in rec["ms"]
