"""The volume tools find the speaker without reading every property of it (tools/laptop.py)."""

import comtypes
import pytest

from jarvis.tools import laptop


def test_the_name_is_the_one_pycaw_reports():
    # Reads only: nothing about the sound is changed.
    from pycaw.pycaw import AudioUtilities

    comtypes.CoInitialize()
    speaker, _ = laptop._endpoint()
    assert laptop._name(speaker) == AudioUtilities.GetSpeakers().FriendlyName


def test_no_speaker_is_an_error_not_a_made_up_volume(monkeypatch):
    class NoSpeaker:
        def GetDefaultAudioEndpoint(self, flow, role):
            raise OSError("Element not found.")

    monkeypatch.setattr(comtypes, "CoCreateInstance", lambda *a, **k: NoSpeaker())
    with pytest.raises(OSError, match="not found"):
        laptop.get_volume()
