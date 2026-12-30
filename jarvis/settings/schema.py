"""
schema.py: the one list of every setting Jarvis reads from .env.

The settings window draws itself from this list, and tests/test_settings.py
checks it against jarvis/config.py and .env.example. So a new setting can't
be added in one place and forgotten in another: add it to config.py, here,
and .env.example, or the tests fail.

This file must NOT import jarvis.config. config.py stops the program when a
required setting is missing, and the settings window is exactly where you
would go to fill that setting in.
"""

from dataclasses import dataclass, field

# The push-to-talk key names hotkey.py understands, plus "" for no hotkey.
# (Kept here as plain text so this file has no Windows-only imports.)
HOTKEY_CHOICES = [
    "right_alt", "left_alt", "right_ctrl", "right_shift", "caps_lock",
    "scroll_lock", "pause", "insert", "menu", *[f"f{n}" for n in range(1, 25)], "",
]
# British Kokoro voices (models/voices file). Samples: data/voice_samples/kokoro_<voice>.wav
VOICE_CHOICES = ["bm_george", "bm_daniel", "bm_fable", "bm_lewis", "bf_alice", "bf_emma", "bf_isabella", "bf_lily"]

# Whisper reads at most 223 tokens (pieces of words) of hints and silently drops
# the START of a longer list. The built-in words take 58; 364 characters of
# names took 145 more (measured 2026-12-31), so 400 is about where it is full.
MAX_NAMES = 400


@dataclass
class Setting:
    env: str                 # the name in .env
    label: str               # what the window shows
    section: str             # which page of the window
    kind: str = "text"       # text | secret | bool | number | choice | mic | path
    default: str | None = None  # what config.py uses when the line is absent (None = off/empty)
    hint: str = ""           # one short line under the label
    choices: list[str] = field(default_factory=list)  # for kind="choice"
    minimum: float | None = None  # for kind="number"
    maximum: float | None = None
    required: bool = False   # config.py refuses to start without it
    needs: str = ""          # only shown while this on/off setting is on: it does nothing otherwise
    advanced: bool = False   # rarely changed: folded away under "Advanced"


SECTIONS = ["You", "Activation", "Voice", "Hearing", "Brain", "Cursor", "Permissions", "Keys and integrations", "App"]
# The group each section belongs to in the settings window's left menu
# (a gap in the menu between groups). Groups make nine sections scannable: how
# you talk to Jarvis, what it may do on your screen, and the plumbing.
SECTION_GROUPS = {
    "You": "",
    "Activation": "Talking", "Voice": "Talking", "Hearing": "Talking", "Brain": "Talking",
    "Cursor": "Acting", "Permissions": "Acting",
    "Keys and integrations": "System", "App": "System",
}

SETTINGS: list[Setting] = [
    # --- You
    Setting("JARVIS_OWNER_NAME", "Your name", "You", required=True, hint="Jarvis calls you by it."),
    Setting("JARVIS_CITY", "City", "You", default="Bengaluru", hint="For weather, news and the time."),
    Setting("JARVIS_COUNTRY", "Country", "You", default="India"),
    Setting("JARVIS_TIMEZONE", "Timezone", "You", default="Asia/Kolkata", hint="IANA name, like Europe/London."),
    # --- Activation
    Setting("JARVIS_HOTKEY", "Talk", "Activation", "choice", "right_alt",
            "Hold to talk. Double-tap for hands-free, tap to stop.", HOTKEY_CHOICES),
    Setting("JARVIS_TYPE_HOTKEY", "Type", "Activation", "choice", "right_ctrl",
            "Tap to type a request.", HOTKEY_CHOICES),
    Setting("JARVIS_DICTATION", "Dictate", "Activation", "bool", "true",
            "Hold the Type key and talk: your words are typed where the cursor is."),
    Setting("JARVIS_WAKE_WORD", "Wake word \"Jarvis\"", "Activation", "bool", "false",
            "Keeps the microphone open all the time."),
    Setting("JARVIS_WAKE_THRESHOLD", "Wake word sensitivity", "Activation", "number", "0.5",
            "Higher wakes less often by mistake.", minimum=0.1, maximum=0.95, needs="JARVIS_WAKE_WORD"),
    Setting("JARVIS_FOLLOW_UP", "Listen for a follow-up", "Activation", "bool", "true",
            "Reply after an answer without pressing the key."),
    Setting("JARVIS_FOLLOW_UP_SECONDS", "Follow-up window (seconds)", "Activation", "number", "4",
            minimum=1, maximum=30, needs="JARVIS_FOLLOW_UP"),
    Setting("JARVIS_DECIDER", "Ignore follow-up talk not meant for Jarvis", "Activation", "bool", "true",
            "A quick model check: was it said to Jarvis? Runs alongside the answer, so it adds no wait.", needs="JARVIS_FOLLOW_UP"),
    Setting("JARVIS_DECIDER_MODEL", "Follow-up check model", "Activation", default="muse-ember-1.1", advanced=True),
    Setting("JARVIS_END_SILENCE", "Pause that ends a sentence (seconds)", "Activation", "number", "0.65",
            "Only without the talk key: after a click, the wake word or an answer.", minimum=0.3, maximum=3, advanced=True),
    Setting("JARVIS_WAKE_WEBHOOK", "Wake webhook URL", "Activation", hint="Called each time Jarvis starts listening.", advanced=True),
    # --- Voice
    Setting("JARVIS_VOICE_REPLIES", "Speak replies out loud", "Voice", "bool", "false",
            "Off: you read the answers and Jarvis makes no sound."),
    Setting("JARVIS_TTS_VOICE", "Voice", "Voice", "choice", "bm_george", choices=VOICE_CHOICES, needs="JARVIS_VOICE_REPLIES"),
    Setting("JARVIS_TTS_SPEED", "Speed", "Voice", "number", "0.95", "1.0 is normal pace.", minimum=0.5, maximum=1.6, needs="JARVIS_VOICE_REPLIES"),
    Setting("JARVIS_TTS_DEVICE", "Voice runs on", "Voice", "choice", "cuda", "The graphics card is about 4 times faster.",
            ["cuda", "cpu"], needs="JARVIS_VOICE_REPLIES"),
    Setting("JARVIS_QUIET_WHEN_TYPED", "Answer typed requests silently", "Voice", "bool", "false",
            "For libraries, meetings and late nights.", needs="JARVIS_VOICE_REPLIES"),
    # --- Hearing
    Setting("JARVIS_NAMES", "Names and places you say", "Hearing",
            hint="People, areas, apps. Spelled right, with commas between."),
    Setting("JARVIS_MIC_DEVICE", "Microphone", "Hearing", "mic", None),
    Setting("JARVIS_WHISPER_MODEL", "Speech recognition model", "Hearing", "choice", "small.en",
            "Bigger is more accurate and slower.", ["tiny.en", "base.en", "small.en", "medium.en"]),
    Setting("JARVIS_WHISPER_DEVICE", "Speech recognition runs on", "Hearing", "choice", "cuda",
            "Processor with base.en is lightest on battery.", ["cuda", "cpu"], advanced=True),
    # --- Brain
    Setting("JARVIS_MODEL", "Model", "Brain", default="gpt-6-luna",
            hint="It must accept pictures: it looks at screenshots itself."),
    Setting("JARVIS_REASONING_EFFORT", "Thinking before answering", "Brain", "choice", "minimal",
            "minimal is fastest (Muse Ember rejects none); raise it if tools are chosen badly.",
            ["minimal", "none", "low", "medium", "high"]),
    Setting("JARVIS_POINT_MODEL", "Pointing model", "Brain", default="gpt-6-luna",
            hint="Finds where things are on screen for the pointer and guide mode.", advanced=True),
    Setting("OPENCODE_GO_BASE_URL", "Model endpoint", "Brain", default="https://opencode.ai/inference/go/v1",
            hint="Any OpenAI-compatible endpoint.", advanced=True),
    # --- Cursor
    Setting("JARVIS_POINTER", "Point at things on screen", "Cursor", "bool", "true",
            "\"Where's the save button?\" A ring flies there and shows you."),
    Setting("JARVIS_CURSOR_SHOW_ACTIONS", "Show the cursor when Jarvis clicks or types", "Cursor", "bool", "true"),
    Setting("JARVIS_CURSOR_TINT", "Tint your mouse pointer while Jarvis uses it", "Cursor", "bool", "true",
            "The pointer turns blue while Jarvis clicks or types, then goes back."),
    # --- Permissions
    Setting("JARVIS_ALLOW_DESKTOP", "Control apps and the browser", "Permissions", "bool", "false",
            "Open apps, type, click, use your signed-in browser."),
    Setting("JARVIS_DRY_RUN", "Dry run: show clicks and typing, do nothing", "Permissions", "bool", "false",
            "The cursor shows where; nothing is clicked, typed or pressed.", needs="JARVIS_ALLOW_DESKTOP"),
    Setting("JARVIS_BACKGROUND", "Background mode: never take my mouse", "Permissions", "bool", "false",
            "Clicks go through UI Automation only; a click that needs the mouse is skipped.", needs="JARVIS_ALLOW_DESKTOP"),
    Setting("JARVIS_MCP", "Let other programs use Jarvis (MCP server)", "Permissions", "bool", "false",
            "Claude Code and other agents can read the screen; every click asks you out loud."),
    Setting("JARVIS_MCP_TOKEN", "MCP server token", "Permissions", "secret",
            hint="The password the program must send, at least 32 characters.", needs="JARVIS_MCP"),
    Setting("JARVIS_MCP_PORT", "MCP server port", "Permissions", "number", "8766", minimum=1024, maximum=65535, needs="JARVIS_MCP"),
    Setting("JARVIS_CLAUDE_CONNECTORS", "Gmail, Calendar and Drive via Claude Code", "Permissions", "bool", "false",
            "Reads and drafts; never sends."),
    # --- Keys and integrations
    Setting("OPENCODE_GO_API_KEY", "Model API key", "Keys and integrations", "secret", required=True),
    Setting("ANTHROPIC_API_KEY", "Anthropic API key", "Keys and integrations", "secret"),
    Setting("CLAUDE_MODEL", "Claude model", "Keys and integrations", default="claude-sonnet-5-5"),
    Setting("SPOTIFY_CLIENT_ID", "Spotify client ID", "Keys and integrations"),
    Setting("SPOTIFY_CLIENT_SECRET", "Spotify client secret", "Keys and integrations", "secret"),
    Setting("SPOTIFY_REDIRECT_URI", "Spotify redirect URI", "Keys and integrations",
            default="http://127.0.0.1:8888/callback", advanced=True),
    Setting("COMPOSIO_API_KEY", "Composio API key", "Keys and integrations", "secret"),
    Setting("COMPOSIO_USER_ID", "Composio user ID", "Keys and integrations"),
    Setting("JARVIS_VAULT", "Obsidian vault folder", "Keys and integrations", "path",
            hint="Memory lives in <vault>/Jarvis/."),
    Setting("JARVIS_BROWSER_DATA", "Browser profile folder", "Keys and integrations", "path",
            hint="Empty = Brave's own. Another Chrome-type browser: its \"User Data\" folder.", advanced=True),
    Setting("JARVIS_GRIDCRAFT_CLI", "GridCraft command-line tool", "Keys and integrations", "path",
            r"C:\Program Files\GridCraft\gridcraft-cli.exe", advanced=True),
    Setting("JARVIS_SECRET", "Alexa bridge secret", "Keys and integrations", "secret", hint="Unused unless you run server.py.", advanced=True),
    # --- App
    Setting("JARVIS_INDICATOR", "Show what Jarvis hears, does and answers", "App", "bool", "true"),
    Setting("JARVIS_PILL", "Keep the notch on screen while Jarvis waits", "App", "bool", "true",
            "Hover it to talk, type or open Settings."),
    Setting("JARVIS_HISTORY", "Keep a history of requests", "App", "bool", "true",
            "Stays on this laptop."),
]

BY_ENV = {s.env: s for s in SETTINGS}


def validate(setting: Setting, value: str) -> str | None:
    """Return an error message for this value, or None if it's fine. "" means "use the default"."""
    if "\n" in value or "\r" in value:
        return "One line only."
    if " #" in value:
        return "' #' would start a comment in .env."
    if value == "":
        return "Required." if setting.required else None
    if setting.kind == "bool" and value not in ("true", "false"):
        return "Must be true or false."
    if setting.kind == "choice" and value not in setting.choices:
        return f"Must be one of: {', '.join(c or '(none)' for c in setting.choices)}."
    if setting.kind == "number":
        try:
            number = float(value)
        except ValueError:
            return "Must be a number."
        if setting.minimum is not None and number < setting.minimum:
            return f"At least {setting.minimum:g}."
        if setting.maximum is not None and number > setting.maximum:
            return f"At most {setting.maximum:g}."
    if setting.env == "JARVIS_NAMES" and len(value) > MAX_NAMES:
        return f"Too long: {len(value)} characters, at most {MAX_NAMES}."
    if setting.env == "JARVIS_TIMEZONE":
        from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

        try:
            ZoneInfo(value)
        except (ZoneInfoNotFoundError, ValueError):
            return "Unknown timezone (try Asia/Kolkata or Europe/London)."
    return None


def validate_together(values: dict[str, str]) -> dict[str, str]:
    """
    Combinations config.py refuses to start with, as {NAME: message}. `values`
    is what .env would hold after saving. Checked here so you hear about it
    while the window is open, not when Jarvis fails to start.
    """
    def value(env: str) -> str:
        return (values.get(env, BY_ENV[env].default) or "").strip()

    def on(env: str) -> bool:
        return value(env).lower() == "true"

    problems: dict[str, str] = {}
    talk, typed = value("JARVIS_HOTKEY").lower(), value("JARVIS_TYPE_HOTKEY").lower()
    if talk and talk == typed:
        problems["JARVIS_TYPE_HOTKEY"] = "Talk and Type need two different keys."
    if on("JARVIS_MCP") and len(value("JARVIS_MCP_TOKEN")) < 32:
        problems["JARVIS_MCP_TOKEN"] = "Needs at least 32 characters while other programs may use Jarvis."
    if not (talk or typed or on("JARVIS_WAKE_WORD") or on("JARVIS_PILL")):
        problems["JARVIS_HOTKEY"] = "With both keys, the wake word and the notch off, you couldn't start Jarvis at all."
    return problems
