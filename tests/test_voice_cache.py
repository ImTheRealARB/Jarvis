"""Short repeated replies are synthesized once (voice/audio.py). The voice is faked: no GPU, no sound."""

import numpy as np
import pytest

from jarvis.voice import audio


class FakeVoice:
    def __init__(self, fail: int = 0):
        self.made, self.fail = [], fail

    def create(self, text, **_):
        self.made.append(text)
        if self.fail:
            self.fail -= 1
            raise RuntimeError("CUDA out of memory")
        return np.ones(2400, dtype=np.float32) * 0.5, 24_000


@pytest.fixture
def voice(monkeypatch):
    fake = FakeVoice()
    monkeypatch.setattr(audio, "_get_kokoro", lambda: fake)
    audio._kept.cache_clear()
    yield fake
    audio._kept.cache_clear()  # fake audio must not reach another test


def test_a_short_reply_is_made_once(voice):
    first, second = audio._to_samples("Done."), audio._to_samples("Done.")
    assert voice.made == ["Done."]
    assert np.array_equal(first[0], second[0]) and first[1] == second[1]


def test_a_long_reply_is_made_every_time(voice):
    long = "Nifty closed higher today, led by banks and information technology."
    audio._to_samples(long)
    audio._to_samples(long)
    assert len(voice.made) == 2


def test_a_failure_is_not_remembered(voice):
    voice.fail = 1
    with pytest.raises(RuntimeError, match="out of memory"):
        audio._to_samples("Done.")
    assert len(audio._to_samples("Done.")[0]) > 0
    assert len(voice.made) == 2


def test_kept_audio_cannot_be_changed_by_accident(voice):
    samples, _ = audio._to_samples("Done.")
    with pytest.raises(ValueError):
        samples[0] = 1.0


def test_only_the_last_64_are_kept(voice):
    for n in range(100):
        audio._to_samples(f"Volume is {n}%.")
    assert audio._kept.cache_info().currsize == 64
