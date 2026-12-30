"""
words.py: names and unusual words the owner taught Jarvis to expect.

When speech recognition gets a word wrong, the owner opens the history, presses
"Fix a word" on that request and types the word the right way. From then on it
is in the short text Whisper reads before every recording (voice/listener.py),
which makes that spelling more likely. The idea is FluidVoice's (you name the
word when it goes wrong, instead of filling in a list first); the code is not.

Why it does not also swap the wrong word for the right one in the transcript:
measured 2026-12-31 on 96 generated clips, expecting a word fixed 9 of 9
mistakes in quiet clips. A swap would add little, and it can do harm: "damn"
corrected to a name once would change every later "damn".

The words are in data/words.json (local, not in git). The Jarvis window writes
that file and the running Jarvis reads it, so a new word works at once.
It must not import jarvis.config: the window has to open when settings are broken.
"""

import json
import os
from pathlib import Path

FILE = Path(__file__).resolve().parent.parent / "data" / "words.json"  # gitignored

# Whisper reads at most 223 tokens (pieces of words) of such text and silently
# drops the START of a longer one. Its built-in part takes 58; 364 characters of
# names took 145 more (measured 2026-12-31), so 400 is about where it is full.
MAX_ALL = 400
MAX_ONE = 40  # a name or a short phrase, not a sentence

_cached: tuple[int, list[str]] | None = None  # (when the file last changed, its words)


def load() -> list[str]:
    """The taught words, oldest first. The file is only read again after it changed."""
    global _cached
    try:
        changed = FILE.stat().st_mtime_ns
    except FileNotFoundError:
        return []  # nothing taught yet
    if _cached is None or _cached[0] != changed:
        try:
            found = json.loads(FILE.read_text(encoding="utf-8"))
        except ValueError as e:
            raise RuntimeError(f"{FILE.name} can't be read ({e}). Fix or delete it.") from e
        if not isinstance(found, list) or not all(isinstance(w, str) for w in found):
            raise RuntimeError(f"{FILE.name} is not a list of words. Fix or delete it.")
        _cached = (changed, found)
    return list(_cached[1])


def _save(found: list[str]) -> None:
    """Write through a second file, so a crash can't leave half a file behind."""
    global _cached
    FILE.parent.mkdir(parents=True, exist_ok=True)
    temporary = FILE.with_name(FILE.name + ".tmp")
    temporary.write_text(json.dumps(found, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(temporary, FILE)
    _cached = None  # two writes can fall in the same tick of the file's clock


def add(word: str) -> str:
    """Teach one word. Returns it as saved; ValueError says why it can't be."""
    word = " ".join(word.split()).strip(" ,.")  # commas and full stops separate words in the list
    if not word:
        raise ValueError("Type the word first.")
    if len(word) > MAX_ONE:
        raise ValueError("Just the word, not the whole sentence.")
    # The same word in other capitals replaces the old one: the newest spelling counts.
    found = [w for w in load() if w.lower() != word.lower()] + [word]
    if len(", ".join(found)) > MAX_ALL:
        raise ValueError("The list is full. Remove a word under Shortcuts first.")
    _save(found)
    return word


def remove(word: str) -> None:
    _save([w for w in load() if w != word])
