"""
files.py: finding and opening the user's own files ("open my resume",
"the last PDF I downloaded", "open my Downloads folder").

Finding and opening are ONE tool, so "open my resume" is one model call
instead of two (each costs over a second).

It only looks at names, never inside files, and only in the personal folders.
It opens documents, pictures, sound and video. Never programs or scripts: a
file name can come from a stranger's download, and opening a script RUNS it.
"""

import os
import re
import time
import winreg
from collections import deque
from datetime import datetime
from pathlib import Path

from jarvis import config, stop
from jarvis.instant import DRY_RUN_PREFIX
from jarvis.tools.schema import tool

# kind -> file endings. Everything Jarvis may open is in here (a list of what
# is allowed, so a new dangerous kind of file stays blocked by itself). Office
# files that can carry macros (.docm, .xlsm) are left out on purpose.
KINDS = {
    "pdf": {".pdf"},
    "document": {".pdf", ".docx", ".doc", ".odt", ".rtf", ".txt", ".md", ".epub"},
    "spreadsheet": {".xlsx", ".xls", ".csv", ".ods", ".gridcraft"},
    "slides": {".pptx", ".ppt", ".odp"},
    "image": {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".heic"},
    "video": {".mp4", ".mkv", ".mov", ".avi", ".webm"},
    "audio": {".mp3", ".wav", ".m4a", ".flac", ".ogg"},
}
_OPENABLE = frozenset().union(*KINDS.values())
# Folders full of program parts, never something a person asks for by name.
_SKIP = {"node_modules", "venv", "env", "__pycache__", "site-packages", "dist", "build", "target", "$recycle.bin"}
_SEARCH_SECONDS = 2.5  # all personal folders took 5 s cold (63,000 files): the nearest folders come first, then it stops
_SHOWN = 8

# Where Windows really keeps these folders (they can be inside OneDrive).
_FOLDER_KEYS = {"desktop": "Desktop", "downloads": "{374DE290-123F-4565-9164-39C4925E467B}", "documents": "Personal",
                "pictures": "My Pictures", "videos": "My Video", "music": "My Music"}


def _folders() -> dict[str, Path]:
    """The personal folders that exist, by plain name."""
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER,
                        r"Software\Microsoft\Windows\CurrentVersion\Explorer\User Shell Folders") as key:
        found = {name: Path(os.path.expandvars(winreg.QueryValueEx(key, value)[0])) for name, value in _FOLDER_KEYS.items()}
    return {name: path for name, path in found.items() if path.is_dir()}


def _words(text: str) -> list[str]:
    """"My_Resume-2026" -> ["my", "resume", "2026"]."""
    return re.findall(r"[^\W_]+", text.lower())


def _score(wanted: list[str], stem: str) -> int:
    """How well a name fits: 0 = not at all, 3 = exactly the words asked for."""
    have = _words(stem)
    if not wanted:
        return 1  # "the latest PDF": every name fits, the newest wins
    if have == wanted:
        return 3
    if all(w in have for w in wanted):
        return 2
    return 1 if all(any(w in h for h in have) for w in wanted) else 0


def _search(wanted: list[str], kind: str, roots: list[Path]) -> tuple[list[tuple[int, float, str]], bool]:
    """
    (score, last changed, path) of everything that fits, and whether all
    folders were looked at. Folder by folder from the top (breadth first):
    what people ask for is rarely buried deep, so running out of time
    costs the least likely places.
    """
    deadline = time.monotonic() + _SEARCH_SECONDS
    waiting = deque(str(r) for r in roots)
    seen, hits = set(), []
    while waiting:
        if time.monotonic() > deadline or stop.requested():
            return hits, False
        folder = waiting.popleft()
        if folder in seen:
            continue
        seen.add(folder)
        try:
            with os.scandir(folder) as entries:
                for entry in entries:
                    if entry.name.startswith((".", "~$")):  # hidden, or Office's lock file
                        continue
                    if entry.is_dir(follow_symlinks=False):
                        if entry.name.lower() in _SKIP:
                            continue
                        waiting.append(entry.path)
                        fits = kind == "folder"
                        stem = entry.name
                    else:
                        stem, ending = os.path.splitext(entry.name)
                        ending = ending.lower()
                        fits = kind != "folder" and (kind == "any" or ending in KINDS[kind])
                    if fits and (score := _score(wanted, stem)):
                        hits.append((score, entry.stat().st_mtime, entry.path))
        except OSError:
            continue  # a folder Windows won't let us read, or one deleted this moment
    return hits, True


def _open(path: Path) -> str:
    if not path.is_dir() and path.suffix.lower() not in _OPENABLE:
        return f"Not opened: {path.name} isn't a document, picture, sound or video. The user can open it themselves: {path}"
    if config.DRY_RUN:
        return f"{DRY_RUN_PREFIX}would open {path.name}. Nothing was opened."
    os.startfile(path)
    return f"Opened {path.name}."


def find_files(name: str = "", kind: str = "any", folder: str = "", open_it: bool = False) -> str:
    """Find files by name, newest first among equally good matches; open the best one if asked."""
    kind = (kind or "any").lower()
    if kind not in KINDS and kind not in ("any", "folder"):
        return f"I don't know the kind '{kind}'. Choose one of: any, folder, {', '.join(KINDS)}."
    folders = _folders()
    exact = Path(name) if name else None
    if exact is not None and exact.is_absolute():  # a path from an earlier answer
        exact = exact.resolve()
        if not any(exact.is_relative_to(f.resolve()) for f in folders.values()):
            return "Not opened: that isn't in the user's personal folders."
        if not exact.exists():
            return f"There is no {exact}."
        return _open(exact) if open_it else f"Found {exact}"
    # "Open my downloads folder" is the folder itself, not one inside it.
    if kind == "folder" and (own := folders.get((name or folder).lower().strip())):
        return _open(own) if open_it else f"Found {own}"
    where = folder.lower().strip()
    if where and where not in folders:
        return f"I can look in {', '.join(folders)}, not in '{folder}'. Leave folder empty to search them all."
    hits, complete = _search(_words(name), kind, [folders[where]] if where else list(folders.values()))
    if stop.requested():
        return "Stopped by the user while searching."
    note = "" if complete else " (Not every folder was searched: it was taking too long. Naming the folder helps.)"
    if not hits:
        return f"Found nothing called '{name}'{f' in {where}' if where else ''}.{note}"
    hits.sort(reverse=True)  # best fit first, then newest
    lines = [f"{datetime.fromtimestamp(changed):%d %b %Y}  {path}" for _score_, changed, path in hits[:_SHOWN]]
    more = f"\n(and {len(hits) - _SHOWN} more)" if len(hits) > _SHOWN else ""
    if open_it:
        done = _open(Path(hits[0][2]))
        others = "\nOther matches:\n" + "\n".join(lines[1:]) if len(lines) > 1 else ""
        return done + others + more + note
    return "Found, best match first:\n" + "\n".join(lines) + more + note


TOOLS = [
    (
        tool(
            "find_files",
            "Find the user's own files or folders by name, and open the best match in the same step (open_it=true). "
            "For 'the latest PDF I downloaded': name empty, kind pdf, folder downloads. If the wrong one opened, "
            "call it again with the full path of another match. To then know what a file says: read_window.",
            {
                "name": {"type": "string", "description": "Words in the name, or a full path from an earlier result"},
                "kind": {"type": "string", "enum": ["any", "folder", *KINDS]},
                "folder": {"type": "string", "enum": ["", *_FOLDER_KEYS], "description": "Empty = all of them"},
                "open_it": {"type": "boolean"},
            },
            ["name", "open_it"],
        ),
        find_files,
    ),
]
