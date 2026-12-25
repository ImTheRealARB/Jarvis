"""Applies to every test: what Jarvis has learned from its owner is never read or changed by a test."""

import pytest

from jarvis import learn


@pytest.fixture(autouse=True)
def learned_file(tmp_path, monkeypatch):
    """An empty list of learned phrases, in a temporary folder. Tests that need the path take this fixture."""
    file = tmp_path / "learned.json"
    monkeypatch.setattr(learn, "FILE", file)
    for name, value in (("_memory", None), ("_broken", ""), ("_last_used", None)):
        monkeypatch.setattr(learn, name, value)
    return file
