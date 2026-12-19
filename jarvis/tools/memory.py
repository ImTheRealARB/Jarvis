"""
memory.py: Jarvis's long-term memory, kept as notes in your Obsidian vault.

Caches Profile.md + Memory.md by file modification timestamp (mtime) so
repeated brain turns skip disk reads while edits in Obsidian take effect
immediately, and uses os.replace() for atomic deletes.
"""

from datetime import date
import os
import threading

from jarvis import config
from jarvis.tools.schema import tool

_FOLDER = config.OBSIDIAN_VAULT / "Jarvis"
PROFILE = _FOLDER / "Profile.md"
MEMORY = _FOLDER / "Memory.md"
_MAX_CHARS = 6000

_MEMORY_HEADER = (
    "# Jarvis memory\n\n"
    "Facts Jarvis was asked to remember. Edit or delete any line; Jarvis reads this file on every request.\n\n"
)

_lock = threading.Lock()
_cache: tuple[tuple[int, int], str] | None = None  # ((profile_mtime_ns, memory_mtime_ns), text)


def _ensure_files() -> None:
    if not config.OBSIDIAN_VAULT.is_dir():
        raise SystemExit(f"JARVIS_VAULT folder not found: {config.OBSIDIAN_VAULT}")
    _FOLDER.mkdir(exist_ok=True)
    if not MEMORY.exists():
        MEMORY.write_text(_MEMORY_HEADER, encoding="utf-8")
    if not PROFILE.exists():
        raise SystemExit(f"Missing {PROFILE}: create it in Obsidian (see README, Memory).")


def context() -> str:
    """The profile + memories, cached by file mtime so edits count immediately."""
    global _cache
    with _lock:
        stamps = (PROFILE.stat().st_mtime_ns, MEMORY.stat().st_mtime_ns)
        if _cache is not None and _cache[0] == stamps:
            return _cache[1]
        profile = PROFILE.read_text(encoding="utf-8").strip()
        memories = MEMORY.read_text(encoding="utf-8").strip()
        text = f"About {config.OWNER_NAME} (their Obsidian profile):\n{profile}\n\nThings {config.OWNER_NAME} asked you to remember:\n{memories}"
        if len(text) > _MAX_CHARS:
            print(f"[memory] profile + memory is {len(text)} chars; only the first {_MAX_CHARS} are used.")
            text = text[:_MAX_CHARS]
        _cache = (stamps, text)
        return text


def remember(fact: str) -> str:
    global _cache
    fact = " ".join(fact.split())
    with _lock:
        with MEMORY.open("a", encoding="utf-8") as f:
            f.write(f"- {fact} ({date.today().isoformat()})\n")
        _cache = None
    return f"Saved to memory: {fact}"


def forget_memory(text: str) -> str:
    """Delete memory lines that contain the given words (written atomically)."""
    global _cache
    with _lock:
        lines = MEMORY.read_text(encoding="utf-8").splitlines(keepends=True)
        keep = [line for line in lines if not (line.startswith("- ") and text.lower() in line.lower())]
        removed = len(lines) - len(keep)
        if removed == 0:
            return f"No memory line contains '{text}'."
        tmp = MEMORY.with_suffix(".tmp")
        tmp.write_text("".join(keep), encoding="utf-8")
        os.replace(tmp, MEMORY)
        _cache = None
    return f"Removed {removed} memory line(s)."


_ensure_files()

TOOLS = [
    (
        tool(
            "remember",
            "Save a lasting fact to long-term memory. ONLY when the user asks you to remember something "
            "('remember that...', 'note that I...'). Never for something you guessed or worked out.",
            {"fact": {"type": "string", "description": f"The fact, short, in third person: '{config.OWNER_NAME} ...'"}},
            ["fact"],
        ),
        remember,
    ),
    (
        tool(
            "forget_memory",
            "Delete remembered facts that contain the given words, when the user asks to forget something.",
            {"text": {"type": "string"}},
            ["text"],
        ),
        forget_memory,
    ),
]
