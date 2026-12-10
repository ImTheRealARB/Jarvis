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


def fake_listener():
    """A Listener without __init__ (which would load Whisper), with fake parts."""
    lis = object.__new__(listener.Listener)
    lis.frames = queue.Queue()
    lis.events = queue.Queue()
    lis._last_frame_at = time.monotonic()
    lis.recorded = None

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
