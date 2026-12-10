"""settings_tool.py: lets you say "open settings"."""

from jarvis.settings.launch import open_settings
from jarvis.tools.schema import tool

TOOLS = [
    (
        tool(
            "open_settings",
            "Open Jarvis's settings window (name, hotkey, wake word, voice, microphone, models, "
            "permissions, API keys, start at login). Use when the user asks to open settings or to "
            "change one of these. Changes apply after a restart, from the window's Restart button.",
            {},
        ),
        open_settings,
    ),
]
