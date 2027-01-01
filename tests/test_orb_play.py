"""The orb hears how high a voice is, knows where you touch it, and does tricks (orb.py, indicator.py, tools/tricks.py)."""

import time

import numpy as np
import pytest

from jarvis import instant
from jarvis.tools import tricks
from jarvis.voice import hud, indicator, orb

RATE, CHUNK = 16000, 1280


def _sound(pitch: float, loud: float = 0.3) -> np.ndarray:
    return (np.sin(np.arange(CHUNK) * 2 * np.pi * pitch / RATE) * loud * 32767).astype(np.int16)


def test_a_hum_is_low_and_a_whistle_is_high():
    hum, voice, whistle = (indicator.pitch_of(_sound(p).astype(np.float32), RATE) for p in (130, 320, 2000))
    assert hum < 0.1 < voice < 0.45 < 0.8 < whistle
    assert indicator.pitch_of(np.zeros(CHUNK, np.float32), RATE) == pytest.approx(0.4)  # silence has none


def test_each_moment_of_the_sound_is_shown_in_turn(monkeypatch):
    """The microphone delivers 80 ms at once; a sound that starts halfway through must not show at its beginning."""
    chunk = _sound(300)
    chunk[:CHUNK // 2] = 0
    monkeypatch.setattr(indicator, "mic_rms", 0.0)
    monkeypatch.setattr(indicator, "_mic", None)
    assert indicator._heard_now() == (0.0, 0.4)
    clock = [100.0]
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    indicator.hear(chunk, RATE)
    early = indicator._heard_now()[0]
    clock[0] += 0.07
    late = indicator._heard_now()[0]
    assert early < 0.01 and late > 0.15
    indicator.mic_rms = 0.0  # the microphone closed
    assert indicator._heard_now()[0] == 0.0


def test_hearing_is_quick_enough_for_the_audio_thread():
    times = []
    for _ in range(40):
        started = time.perf_counter()
        indicator.hear(_sound(300), RATE)
        times.append(time.perf_counter() - started)
    assert sorted(times)[20] < 0.002  # a new chunk comes every 80 ms


def test_the_orb_can_be_touched_wherever_it_shows():
    """On the resting notch's controls and on a reply; on the sliver a drag still moves the notch."""
    controls = hud.look_for(hud.Card(kind="controls", keys=("right alt", "right ctrl")), "idle")
    x, y = hud.lead_point(controls)
    assert hud.element_at(controls, x, y) == "orb" and hud.element_at(controls, x + 20, y) == "orb"
    words = {name: (x0 + x1) / 2 for name, x0, _, x1, _ in hud.regions(controls, controls.card)}
    assert [hud.element_at(controls, words[n], y) for n in ("mic", "keys", "gear")] == ["mic", "keys", "gear"]
    reply = hud.look_for(hud.Card(lines=("Done.",)), "replying")
    assert hud.element_at(reply, *hud.lead_point(reply)) == "orb"


@pytest.mark.parametrize("said, trick", [("Do a barrel roll!", "barrel_roll"), ("I am Iron Man.", "iron_man"), ("party mode", "party"),
                                         ("self destruct", "self_destruct"), ("become a black hole", "black_hole")])
def test_a_surprise_needs_no_model(monkeypatch, said, trick):
    found = instant.match(said, {"orb_trick"})
    assert (found.tool, found.arguments) == ("orb_trick", {"trick": trick})
    asked = []
    monkeypatch.setattr(indicator, "play", lambda name: asked.append(name) or True)
    assert found.confirmation(tricks.orb_trick(**found.arguments)) and asked == [trick]


def test_surprises_are_not_given_away_and_match_what_the_orb_can_do():
    assert not any("roll" in c or "iron" in c or "destruct" in c for c in instant.commands({"orb_trick", "media"}))
    assert set(tricks.LINES) == set(orb.TRICKS)


def test_with_animations_off_jarvis_says_why_nothing_moves(monkeypatch):
    monkeypatch.setattr(indicator, "_moving", False)
    monkeypatch.setattr(indicator, "_trick", "")
    assert "Animation effects" in tricks.orb_trick("party")
    assert tricks.orb_trick("cartwheel").startswith("No such trick")
