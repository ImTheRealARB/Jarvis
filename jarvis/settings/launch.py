"""
launch.py: open the settings window from inside Jarvis (the overlay's gear, tray
menu, or the open_settings voice tool).

The window is a separate process (see __main__.py for why). If one is
already open, that process brings itself to the front and the new one exits.
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def open_settings(page: str = "") -> str:
    """
    Open the Jarvis window. page: "home", "history", "routines", "shortcuts" or
    "settings" ("" = wherever it opens by itself).
    """
    # sys.executable is pythonw.exe when Jarvis runs from the login task, so
    # no console window appears. CREATE_NO_WINDOW covers python.exe runs too.
    command = [sys.executable, "-m", "jarvis.settings"] + (["--page", page] if page else [])
    subprocess.Popen(command, cwd=ROOT, creationflags=0x08000000)
    return "Settings window opened."
