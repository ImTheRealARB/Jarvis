"""Words the owner taught Jarvis to expect (jarvis/words.py): added from the history, read by speech recognition."""

import numpy as np
import pytest

from jarvis import words
from jarvis.settings import pages

listener = pytest.importorskip("jarvis.voice.listener")


def test_add_tidies_replaces_other_capitals_and_removes():
    assert words.load() == []
    assert words.add("  Meera ,") == "Meera"
    words.add("lofi")
    words.add("LoFi")  # the newest spelling counts, once
    assert words.load() == ["Meera", "LoFi"] == pages.shortcuts()["words"]
    words.remove("Meera")
    assert words.load() == ["LoFi"]


def test_what_can_not_be_taught_is_said():
    for bad, why in ((" , ", "Type the word"), ("x" * 41, "Just the word")):
        with pytest.raises(ValueError, match=why):
            words.add(bad)
    with pytest.raises(ValueError, match="full"):
        for n in range(30):
            words.add(f"a fairly long name number {n}")
    assert len(", ".join(words.load())) <= words.MAX_ALL  # what fitted is kept


def test_a_damaged_file_is_said_kept_and_does_not_make_jarvis_deaf(capsys):
    words.FILE.write_text("{", encoding="utf-8")
    with pytest.raises(RuntimeError, match="can't be read"):
        words.add("Meera")
    assert words.FILE.read_text(encoding="utf-8") == "{"
    assert "can't be read" in pages.shortcuts()["words_error"]
    assert listener._expected_words() == listener._INITIAL_PROMPT
    assert "NOT in use" in capsys.readouterr().out


def test_a_taught_word_reaches_the_next_recording_without_a_restart():
    asked = []

    class Model:
        def transcribe(self, samples, **how):
            asked.append(how.get("initial_prompt"))
            return [], None

    lis = object.__new__(listener.Listener)
    lis._speech_model = Model
    second = [np.zeros(16000, np.int16)]
    lis._transcribe(second)
    words.add("Meera")
    lis._transcribe(second)
    lis._transcribe(second, hotwords="Jarvis", use_prompt=False)  # the wake check stays as it was
    assert asked[0] == listener._INITIAL_PROMPT and asked[1].endswith("Substack, Meera.") and asked[2] is None
