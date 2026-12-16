"""
config.py: reads your settings (API keys etc.) from the .env file.

Why a .env file: keys must never be written into code (code gets shared,
keys must not). .env stays on your computer and is listed in .gitignore.

Rule used here: REQUIRED settings fail loudly if missing, so you find out
at startup instead of getting a confusing error mid-conversation.
OPTIONAL integrations (Spotify, Claude) simply switch off when their keys
are absent, and startup prints which ones are on.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

# Load .env from the project root (the folder above this one).
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


def _required(name: str) -> str:
    """Return a setting, or stop the program with a clear message."""
    value = os.getenv(name, "").strip()
    if not value:
        raise SystemExit(
            f"Missing required setting {name}. Copy .env.example to .env and fill it in."
        )
    return value


def _optional(name: str) -> str | None:
    """Return a setting, or None when it is not set."""
    value = os.getenv(name, "").strip()
    return value or None


# --- The brain: DeepSeek through your OpenCode Go subscription -------------
OPENCODE_GO_API_KEY = _required("OPENCODE_GO_API_KEY")
# OpenCode Go speaks the same request format as OpenAI ("OpenAI-compatible"),
# so we can use the official openai Python library and just point it here.
OPENCODE_GO_BASE_URL = os.getenv("OPENCODE_GO_BASE_URL", "https://opencode.ai/inference/go/v1")
# Benchmarked 2026-12-08 on a real Jarvis request (tools included):
#   claude-haiku-5-5 @low   0.81 s median   ($15/month allowance on Go)
#   gpt-6-luna @none        1.01 s
#   deepseek-v4.1-flash @low 1.61 s         ($100/month allowance on Go)
#   claude via `claude -p` CLI  16-19 s     (boots a whole agent per call)
# Haiku on Go is fastest but its $15/month allowance is small, and the CLI
# is far too slow for voice, so DeepSeek Flash (big allowance) is the brain.
# Re-measured 2026-12-16 (A/B, alternating calls, real prompt + 41 tools):
#   deepseek-v4.1-flash       first token 1.81 s median, done 2.08 s
#   deepseek-v4.1-flash-fast  first token 0.71 s median, done 0.75 s
# The -fast variant is the same model on a faster serving lane: ~1.1 s saved
# on EVERY round, so a 3-step task saves ~3 s. 120 probe requests (80 of them
# -fast) moved the 5-hour meter by about 1 point, so it is cheap on the plan.
# It is not listed in the Go docs yet; if it ever disappears, set
# JARVIS_MODEL=deepseek-v4.1-flash in .env.
JARVIS_MODEL = os.getenv("JARVIS_MODEL", "deepseek-v4.1-flash-fast")
# How hard the model "thinks" before answering. Measured 2026-12-08 on a
# plain spoken answer: "low" still thinks ~1,100 characters first (first
# word after ~4.9 s); "none" skips thinking (first word after ~1.0 s).
# Voice commands are simple, so none. Set low if it starts choosing tools badly.
REASONING_EFFORT = os.getenv("JARVIS_REASONING_EFFORT", "none")
# The model that reads screenshots for look_at_screen (a separate call, so
# the brain's conversation stays text-only and cheap). Measured 2026-12-08
# on one full-size 1920x1080 monitor with a known answer (title + clock):
#   claude-haiku-5-5 1.7-1.9 s, always right; glm-5.3-flash 2.3-3.1 s, right
#   at full size but misread the clock on smaller images; deepseek-v4.1-flash
#   5.3 s and misread a word. All on OpenCode Go. Haiku's allowance there is
#   small ($15/month), but one look is ~1,500 tokens, so thousands of looks fit.
VISION_MODEL = os.getenv("JARVIS_VISION_MODEL", "claude-haiku-5-5")

# --- Server: the shared secret the Alexa skill must send -------------------
# Without it, anyone who finds your tunnel URL could talk to your Jarvis.
JARVIS_SECRET = _optional("JARVIS_SECRET")

# --- Optional integrations --------------------------------------------------
SPOTIFY_CLIENT_ID = _optional("SPOTIFY_CLIENT_ID")
SPOTIFY_CLIENT_SECRET = _optional("SPOTIFY_CLIENT_SECRET")
SPOTIFY_REDIRECT_URI = os.getenv("SPOTIFY_REDIRECT_URI", "http://127.0.0.1:8888/callback")

# Laptop control through agent-desktop: off unless you switch it on.
ALLOW_DESKTOP = os.getenv("JARVIS_ALLOW_DESKTOP", "false").strip().lower() == "true"
# GridCraft's command-line tool, used by build_spreadsheet. If this file
# doesn't exist, the spreadsheet tool is switched off (and the startup line says so).
GRIDCRAFT_CLI = Path(os.getenv("JARVIS_GRIDCRAFT_CLI", r"C:\Program Files\GridCraft\gridcraft-cli.exe"))

ANTHROPIC_API_KEY = _optional("ANTHROPIC_API_KEY")
CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "claude-sonnet-5-5")

# --- Gmail, Calendar and other apps through Composio ------------------------
COMPOSIO_API_KEY = _optional("COMPOSIO_API_KEY")
# The user id your apps are connected under in Composio. Find it with:
#   python -m jarvis.composio_check
COMPOSIO_USER_ID = _optional("COMPOSIO_USER_ID")

# --- Your accounts through Claude Code (the "hybrid") -------------------------
# true = a hidden Claude Code process answers Gmail/Calendar/Drive requests
# with the connectors already linked to your Claude account.
CLAUDE_CONNECTORS = os.getenv("JARVIS_CLAUDE_CONNECTORS", "false").strip().lower() == "true"

# --- Memory: your Obsidian vault (optional) ---------------------------------
# Jarvis reads <vault>/Jarvis/Profile.md and Memory.md on every request.
_vault = _optional("JARVIS_VAULT")
OBSIDIAN_VAULT = Path(_vault) if _vault else None

# --- Who you are --------------------------------------------------------------
# Your first name. Jarvis uses it in its instructions ("You are Jarvis,
# <name>'s assistant") and Whisper gets it as a spelling hint, so it hears
# your name right. Required: there is no sensible stand-in for a name.
OWNER_NAME = _required("JARVIS_OWNER_NAME")

# --- Where you are (weather, news, time) --------------------------------------
CITY = os.getenv("JARVIS_CITY", "Bengaluru")
COUNTRY = os.getenv("JARVIS_COUNTRY", "India")
TIMEZONE = os.getenv("JARVIS_TIMEZONE", "Asia/Kolkata")

# --- Voice ------------------------------------------------------------------
# Kokoro, a small open voice model that runs on this laptop (models/ folder).
# Measured 2026-12-08: 0.18-0.25 s per short sentence on the RTX 4060,
# ~0.9 s on the CPU; edge-tts (Microsoft, online) took ~0.9 s.
# British voices: bm_george, bm_daniel, bm_fable, bm_lewis (male),
# bf_alice, bf_emma, bf_isabella, bf_lily (female).
TTS_VOICE = os.getenv("JARVIS_TTS_VOICE", "bm_george")
# 1.0 = normal pace. A touch slower sounds more like an unhurried butler.
TTS_SPEED = float(os.getenv("JARVIS_TTS_SPEED", "0.95"))
# cuda = the NVIDIA GPU (fast). cpu works too but is ~4x slower.
TTS_DEVICE = os.getenv("JARVIS_TTS_DEVICE", "cuda")
# Whisper size: tiny.en / base.en / small.en / medium.en. Bigger = more
# accurate, slower. small.en handled Indian English well in testing.
WHISPER_MODEL = os.getenv("JARVIS_WHISPER_MODEL", "small.en")
# Measured 2026-12-08 on this laptop, one 5-second sentence:
#   cuda + small.en: 0.18 s, ~720 MB RAM, keeps the NVIDIA GPU awake
#   cpu  + base.en : 1.0 s,  ~120 MB RAM (lightest; set both on battery)
#   cpu  + small.en: 3.3 s
WHISPER_DEVICE = os.getenv("JARVIS_WHISPER_DEVICE", "cuda")
# How sure the wake-word model must be (0 to 1). Raise it if Jarvis wakes
# up by mistake, lower it if it misses you.
# Show the on-screen badge + waveform while Jarvis is active.
INDICATOR = os.getenv("JARVIS_INDICATOR", "true").strip().lower() == "true"
WAKE_THRESHOLD = float(os.getenv("JARVIS_WAKE_THRESHOLD", "0.5"))
# How much silence after your last word before Whisper transcribes it (seconds).
END_SILENCE_SECONDS = float(os.getenv("JARVIS_END_SILENCE", "0.65"))
# --- How you start Jarvis -----------------------------------------------------
# Push-to-talk key: hold it to talk, double-tap for hands-free, tap to stop.
# Names: right_alt, left_alt, right_ctrl, right_shift, caps_lock, scroll_lock,
# pause, insert, menu, f1..f24. Empty = no hotkey.
HOTKEY = os.getenv("JARVIS_HOTKEY", "right_alt").strip()
# "Jarvis, ..." / "Hey Jarvis" by voice. Off by default: with it off the
# microphone is closed whenever Jarvis is idle (more private, and the GPU
# stops transcribing every sound in the room).
WAKE_WORD = os.getenv("JARVIS_WAKE_WORD", "false").strip().lower() == "true"
# After answering, keep listening this many seconds so you can reply
# without pressing the key again.
FOLLOW_UP = os.getenv("JARVIS_FOLLOW_UP", "true").strip().lower() == "true"
FOLLOW_UP_SECONDS = float(os.getenv("JARVIS_FOLLOW_UP_SECONDS", "4"))
# The small always-visible pill near the taskbar: click its mic to talk.
PILL = os.getenv("JARVIS_PILL", "true").strip().lower() == "true"
# Requests typed into the pill's text box: answer on the HUD only, without
# speaking (for libraries, meetings, late nights). Off = typed requests are
# spoken like voice ones.
QUIET_WHEN_TYPED = os.getenv("JARVIS_QUIET_WHEN_TYPED", "false").strip().lower() == "true"
if not (HOTKEY or WAKE_WORD or PILL):
    raise SystemExit("JARVIS_HOTKEY, JARVIS_WAKE_WORD and JARVIS_PILL are all off: there is no way to start Jarvis.")

# --- The pointing cursor -------------------------------------------------------
# "Where's the save button?": a cyan cursor flies to it (the point_at tool).
POINTER = os.getenv("JARVIS_POINTER", "true").strip().lower() == "true"
# The same cursor flies to whatever Jarvis clicks or types into, first.
CURSOR_SHOW_ACTIONS = os.getenv("JARVIS_CURSOR_SHOW_ACTIONS", "true").strip().lower() == "true"

# Part of the microphone's name; empty = Windows default microphone.
MIC_DEVICE = _optional("JARVIS_MIC_DEVICE")
# Optional URL called (in the background) every time you say "Hey Jarvis",
# e.g. to trigger an Alexa routine that lights up the Echo. See README.
WAKE_WEBHOOK = _optional("JARVIS_WAKE_WEBHOOK")

# --- Files Jarvis keeps (reminders, notes, screenshots) ----------------------
DATA_DIR = PROJECT_ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)
