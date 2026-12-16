"""
Push-to-talk recording (listener._record_held) with fake mic chunks and
fake key events: no microphone, Whisper or GPU needed.
"""

import queue
import threading
import time

import numpy as np
import pytest

listener = pytest.importorskip("jarvis.voice.listener")


class FakeVad:
    """The speech detector, faked: silent (all-zero) chunks are silence, anything else is speech."""

    def reset_states(self):
        pass

    def predict(self, chunk):
        return 0.9 if np.any(chunk) else 0.0


def fake_listener():
    """A Listener without __init__ (which would load Whisper), with fake parts."""
    lis = object.__new__(listener.Listener)
    lis.frames = queue.Queue()
    lis.events = queue.Queue()
    lis._last_frame_at = time.monotonic()
    lis.recorded = None
    lis.vad = FakeVad()

    def transcribe(chunks, **_):
        lis.recorded = len(chunks)
        return "hello"

    lis._transcribe = transcribe
    return lis


def feed(lis, chunks: int, then: list[str], delay: float = 0.15):
    """Put mic chunks in now, then send key events a moment later (from another thread)."""
    for _ in range(chunks):
        lis.frames.put(np.zeros(listener.CHUNK, np.int16))

    def later():
        time.sleep(delay)
        for event in then:
            lis.events.put(event)

    threading.Thread(target=later, daemon=True).start()


def test_release_sends_what_was_recorded():
    lis = fake_listener()
    feed(lis, 10, ["send"])
    assert lis._record_held() == "hello"
    # Audio queued before the press is old: only the last 4 chunks (~0.3 s)
    # are kept, so the first syllable isn't clipped.
    assert lis.recorded == 4


def test_audio_during_the_hold_is_kept():
    lis = fake_listener()
    feed(lis, 0, ["send"], delay=0.4)

    def mic():  # chunks arriving live while the key is held
        for _ in range(6):
            time.sleep(0.03)
            lis.frames.put(np.zeros(listener.CHUNK, np.int16))

    threading.Thread(target=mic, daemon=True).start()
    assert lis._record_held() == "hello"
    assert lis.recorded == 6


def test_lone_tap_cancels():
    lis = fake_listener()
    feed(lis, 3, ["cancel"])
    assert lis._record_held() is None
    assert lis.recorded is None  # nothing was transcribed


def test_hands_free_keeps_recording_until_the_tap():
    lis = fake_listener()
    feed(lis, 5, ["lock"], delay=0.05)
    feed(lis, 0, ["send"], delay=0.3)
    assert lis._record_held() == "hello"


# --- live transcription while the key is held (listener._LiveTranscript) ---
SPEECH = np.ones(listener.CHUNK, np.int16)
SILENCE = np.zeros(listener.CHUNK, np.int16)


def live_with_log():
    """A _LiveTranscript whose 'Whisper' says how many chunks it heard, and a list of what the HUD showed."""
    shown: list[str] = []
    calls: list[int] = []

    def transcribe(chunks):
        calls.append(len(chunks))
        return f"heard {len(chunks)}"

    return listener._LiveTranscript(transcribe, shown.append), shown, calls


def hold(live, pattern):
    """Feed chunks one by one as the hold loop does; wait for each background pass so the test is deterministic."""
    chunks = []
    for chunk in pattern:
        chunks.append(chunk)
        live.heard(chunks, bool(np.any(chunk)))
        if live._thread is not None:
            live._thread.join()
    return chunks


def test_a_pause_before_release_makes_the_last_pass_the_transcript():
    live, shown, calls = live_with_log()
    chunks = hold(live, [SPEECH] * 10 + [SILENCE] * 6)
    # One pass ran once you had been quiet for LIVE_QUIET_CHUNKS, and the HUD showed it.
    assert calls == [10 + listener.LIVE_QUIET_CHUNKS] and shown == ["heard 14"]
    text, reused = live.final(chunks)
    assert (text, reused) == ("heard 14", True)
    assert calls == [14]  # no second Whisper pass on release


def test_talking_up_to_the_release_still_gets_a_final_pass():
    live, _, calls = live_with_log()
    chunks = hold(live, [SPEECH] * 10 + [SILENCE] * 6 + [SPEECH] * 3)  # a pause, then more words
    text, reused = live.final(chunks)
    assert not reused and text == "heard 19" and calls == [14, 19]


def test_long_speech_without_a_pause_still_updates_the_captions():
    live, shown, calls = live_with_log()
    hold(live, [SPEECH] * (listener.LIVE_TALKING_CHUNKS + 2))
    assert calls == [listener.LIVE_TALKING_CHUNKS] and shown


def test_silence_alone_never_runs_whisper_in_the_background():
    live, _, calls = live_with_log()
    hold(live, [SILENCE] * 30)
    assert calls == []


def test_speech_in_the_tail_after_release_forces_a_fresh_pass():
    live, _, calls = live_with_log()
    chunks = hold(live, [SPEECH] * 10 + [SILENCE] * 6)
    chunks.append(SPEECH)  # a word in the 0.2 s after the key came up
    live.heard(chunks, True, start_pass=False)
    text, reused = live.final(chunks)
    assert not reused and calls == [14, 17]
