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
# JARVIS_ENV_FILE (set in the environment, never inside .env itself, since it
# decides which file is read) picks a different settings file:
#   not set        -> the project's .env (normal use)
#   a path         -> only that file
#   "" (empty)     -> no file at all: only real environment variables count.
# Why: tests/test_audit_fixes.py::test_h4 removes the API key to check that a
# missing setting is reported, but this line then reloaded the key from the
# real .env, and a second, live Jarvis (hotkeys and mic) ran until the test's
# 60 s timeout (AUDIT-2026-12-17 H5). Settings files never override variables
# that are already set (load_dotenv's default), as before.
_env_file = os.getenv("JARVIS_ENV_FILE", str(PROJECT_ROOT / ".env"))
if _env_file:
    load_dotenv(_env_file)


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


def _number(name: str, value: str, kind: type):
    """
    Turn a setting's text into a number (kind is int or float), or stop the
    program naming the setting. A bare float() raised ValueError, which
    main.py can't show in a message box, so pythonw just vanished at login.
    """
    try:
        return kind(value)
    except ValueError:
        raise SystemExit(f"{name} in .env must be a number, not {value!r}. Fix or delete that line.") from None


def rotate_log(path: Path, max_bytes: int = 5 * 1024 * 1024) -> None:
    """
    Keep a log file from growing for ever: past max_bytes it is renamed to
    <name>.1 (replacing the older copy) and the next write starts a new file.
    Call it before opening the log, because Windows won't rename an open file.
    """
    if not path.exists() or path.stat().st_size <= max_bytes:
        return
    try:
        os.replace(path, path.with_name(path.name + ".1"))
    except OSError as e:
        # Someone has it open. Say so and keep writing to the same file.
        print(f"[logs] couldn't rotate {path.name}: {e}")


# --- The brain: DeepSeek through your OpenCode Go subscription -------------
OPENCODE_GO_API_KEY = _required("OPENCODE_GO_API_KEY")
# OpenCode Go speaks the same request format as OpenAI ("OpenAI-compatible"),
# so jarvis/llm.py sends plain HTTP requests here.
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
# BUT each response reports what it took from the Go allowance
# (usage.opencode.allowance), and the same timer request cost:
#   deepseek-v4.1-flash       0.00061
#   deepseek-v4.1-flash-fast  0.00611   (10x: never use it as the default)
#   muse-ember-1.1-free       0         (free model on Go)
# (The 5-hour meter shows whole percents only, which hid the 10x earlier.)
# Benchmarked 2026-12-16 on 6 real commands x 3 (scratchpad cheap_bench.py):
#   muse-ember-1.1-free @minimal  18/18 right, first token 1.11 s median, free
#   deepseek-v4.1-flash @minimal  18/18 right, first token 3.29 s median
# The free model was withdrawn the same afternoon (HTTP 410 "ModelDeprecated,
# use muse-ember-1.1"). Re-benchmarked 2026-12-16, same 18 requests:
#   muse-ember-1.1 @minimal        18/18, first token 1.00 s median, allowance 0.000105
#   subq-savant-1.4-free @minimal  18/18, first token 2.56 s median, free
#   deepseek-v4.1-flash @minimal   18/18, first token 2.70 s median, allowance 0.000414
# So the paid Muse Ember was the brain for three days. Then (2026-12-19) it was
# measured again with Jarvis's real prompt and tools, 24 requests each, side by side:
#   gpt-6-luna @minimal      whole decision in 0.89 s median, 2.05 s worst, $0.0004
#   glm-5.3-flash            1.01 s, 1.86 s worst, $0.0004, two wrong tools
#   muse-ember-1.1           1.26 s, 4.81 s worst, $0.0001
# One at a time, 16 each: Luna 1.31 s (none over 2 s), Muse 1.47 s (3 over 2 s).
# Luna also sees pictures well enough to place a click (POINT_MODEL below), so
# the brain can look at a screenshot itself. $15 a month is ~37,000 decisions.
# For zero allowance, set JARVIS_MODEL=subq-savant-1.4-free.
JARVIS_MODEL = os.getenv("JARVIS_MODEL", "gpt-6-luna")
# How hard the model "thinks" before answering, sent with EVERY call to Go
# (brain, control picker, screen reading). "minimal", because it is the
# lowest level all the models here accept: Muse Ember rejects "none" (400
# error), and DeepSeek thinks 0 tokens at "minimal" just as at "none".
# Raise it (low) only if tools start being chosen badly: it adds seconds.
REASONING_EFFORT = os.getenv("JARVIS_REASONING_EFFORT", "minimal")


def reasoning_effort(model: str) -> str:
    """
    The effort to send with the BRAIN's calls to `model`.

    OpenAI's GPT-6 models have no "minimal" level: their lowest is "none"
    (developers.openai.com/api/docs/models lists none, low, ...). Measured
    2026-12-30, gpt-6-luna, same requests side by side: both used 0 thinking
    tokens at the same speed and cost, but with "none" a two-step request
    ("open Notepad and type hello") came back as both steps in ONE reply 9
    times out of 11, against 5 with "minimal". Each missed step is another
    model round, about 1.2 s. Muse Ember (the follow-up checker) rejects
    "none", which is why the setting itself stays "minimal".
    """
    if REASONING_EFFORT == "minimal" and model.startswith("gpt-"):
        return "none"
    return REASONING_EFFORT
# The model that finds WHERE something is on a screenshot (pointing, guide
# mode, click-by-sight). Its own setting, because placing a point is a
# different skill from reading a screen. Measured 2026-12-17 (28 Go
# models, Brave dock icon + Recycle Bin, 3 tries each on one screenshot):
# gpt-6-luna 12/12 hits, 2.9-3.8 s, ~$0.0005 a look; muse-ember-1.1 0/6,
# claude-haiku-5-5 3/6, gemini-4-argon 0/6 at $0.021.
POINT_MODEL = os.getenv("JARVIS_POINT_MODEL", "gpt-6-luna")

# --- Server: the shared secret the Alexa skill must send -------------------
# Without it, anyone who finds your tunnel URL could talk to your Jarvis.
JARVIS_SECRET = _optional("JARVIS_SECRET")

# --- Optional integrations --------------------------------------------------
SPOTIFY_CLIENT_ID = _optional("SPOTIFY_CLIENT_ID")
SPOTIFY_CLIENT_SECRET = _optional("SPOTIFY_CLIENT_SECRET")
SPOTIFY_REDIRECT_URI = os.getenv("SPOTIFY_REDIRECT_URI", "http://127.0.0.1:8888/callback")

# Laptop control through agent-desktop: off unless you switch it on.
ALLOW_DESKTOP = os.getenv("JARVIS_ALLOW_DESKTOP", "false").strip().lower() == "true"
# Dry run: click, type_text and press_keys fly the blue cursor to where they
# WOULD act and report what they would do, but click, type and press nothing.
# For trying a new request safely. Idea from Freefall's dry-run mode
# (walidboulanouar/freefall, MIT).
DRY_RUN = os.getenv("JARVIS_DRY_RUN", "false").strip().lower() == "true"
# Background mode: Jarvis never takes your real mouse. Clicks go through UI
# Automation only (the control is told to press itself); a control that can
# only be clicked with the mouse is reported, not clicked. Your pointer stays
# where you left it. Idea from Freefall's background mode (walidboulanouar/freefall, MIT).
BACKGROUND = os.getenv("JARVIS_BACKGROUND", "false").strip().lower() == "true"

# Local MCP server (jarvis/mcp_server.py): lets another program on THIS laptop
# (Claude Code, another agent) read the screen and ask Jarvis to click or type.
# Every click, typing or key press it asks for is said out loud and waits for
# YOUR spoken yes. Off unless switched on; when on, the token is required.
MCP = os.getenv("JARVIS_MCP", "false").strip().lower() == "true"
MCP_TOKEN = _optional("JARVIS_MCP_TOKEN")  # the password a program must send (Bearer token)
MCP_PORT = _number("JARVIS_MCP_PORT", os.getenv("JARVIS_MCP_PORT", "8766"), int)  # 8765 is Freefall's; 8000 is server.py's
if MCP and len(MCP_TOKEN or "") < 32:
    # Without a strong token any program on the laptop (or a web page, via a
    # trick called DNS rebinding) could read your screen. Refuse to start.
    raise SystemExit(
        "JARVIS_MCP is on, so JARVIS_MCP_TOKEN must be a long random password (32+ characters). "
        "Make one with: python -c \"import secrets; print(secrets.token_urlsafe(32))\""
    )
# The folder where your browser keeps its profile. With remote debugging switched
# on (brave://inspect/#remote-debugging) it writes there how to reach it (tools/brave.py).
_browser_data = _optional("JARVIS_BROWSER_DATA")
BROWSER_DATA = Path(_browser_data) if _browser_data else Path.home() / "AppData/Local/BraveSoftware/Brave-Browser/User Data"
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
TTS_SPEED = _number("JARVIS_TTS_SPEED", os.getenv("JARVIS_TTS_SPEED", "0.95"), float)
# cuda = the NVIDIA GPU (fast). cpu works too but is ~4x slower.
TTS_DEVICE = os.getenv("JARVIS_TTS_DEVICE", "cuda")
# Whisper size: tiny.en / base.en / small.en / medium.en. Bigger = more
# accurate, slower. small.en handled Indian English well in testing.
WHISPER_MODEL = os.getenv("JARVIS_WHISPER_MODEL", "small.en")
# Names and places you say often, separated by commas. They join the list of
# words Whisper expects (_INITIAL_PROMPT in voice/listener.py). Measured
# 2026-12-31 on 96 generated clips: two names it kept getting wrong, once
# listed, cut wrong words from 2.9% to 1.5%; 40 names cost 0.02 s.
NAMES = _optional("JARVIS_NAMES")
# Measured 2026-12-08 on this laptop, one 5-second sentence:
#   cuda + small.en: 0.18 s, ~720 MB RAM, keeps the NVIDIA GPU awake
#   cpu  + base.en : 1.0 s,  ~120 MB RAM (lightest; set both on battery)
#   cpu  + small.en: 3.3 s
WHISPER_DEVICE = os.getenv("JARVIS_WHISPER_DEVICE", "cuda")
# How sure the wake-word model must be (0 to 1). Raise it if Jarvis wakes
# up by mistake, lower it if it misses you.
# Show the on-screen badge + waveform while Jarvis is active.
INDICATOR = os.getenv("JARVIS_INDICATOR", "true").strip().lower() == "true"
# Keep your requests and the replies on this laptop, for the History page and
# the command bar (history.py).
HISTORY = os.getenv("JARVIS_HISTORY", "true").strip().lower() == "true"
# Hold the type key and talk: the words are typed into the window you are in.
DICTATION = os.getenv("JARVIS_DICTATION", "true").strip().lower() == "true"
WAKE_THRESHOLD = _number("JARVIS_WAKE_THRESHOLD", os.getenv("JARVIS_WAKE_THRESHOLD", "0.5"), float)
# How much silence after your last word before Whisper transcribes it (seconds).
END_SILENCE_SECONDS = _number("JARVIS_END_SILENCE", os.getenv("JARVIS_END_SILENCE", "0.65"), float)
# --- How you start Jarvis -----------------------------------------------------
# Two keys, like OpenAI's Skydive. Names: right_alt, left_alt, right_ctrl,
# right_shift, caps_lock, scroll_lock, pause, insert, menu, f1..f24.
# Empty = that key is off.
# HOTKEY: hold it to talk, double-tap for hands-free, tap to stop.
# TYPE_HOTKEY: tap it to open the overlay's typing box.
HOTKEY = os.getenv("JARVIS_HOTKEY", "right_alt").strip()
TYPE_HOTKEY = os.getenv("JARVIS_TYPE_HOTKEY", "right_ctrl").strip()
if HOTKEY and HOTKEY.lower() == TYPE_HOTKEY.lower():
    raise SystemExit(f"JARVIS_HOTKEY and JARVIS_TYPE_HOTKEY are both '{HOTKEY}': pick two different keys.")
# "Jarvis, ..." / "Hey Jarvis" by voice. Off by default: with it off the
# microphone is closed whenever Jarvis is idle (more private, and the GPU
# stops transcribing every sound in the room).
WAKE_WORD = os.getenv("JARVIS_WAKE_WORD", "false").strip().lower() == "true"
# After answering, keep listening this many seconds so you can reply
# without pressing the key again.
FOLLOW_UP = os.getenv("JARVIS_FOLLOW_UP", "true").strip().lower() == "true"
FOLLOW_UP_SECONDS = _number("JARVIS_FOLLOW_UP_SECONDS", os.getenv("JARVIS_FOLLOW_UP_SECONDS", "4"), float)
# Follow-up check (jarvis/decide.py): speech heard in the follow-up window is
# first judged "said to Jarvis, or to someone else?" by a quick model call
# that runs WHILE the brain starts, so a yes costs no time. A no drops the
# request before anything is said or done. Measured 2026-12-17 on 8 test
# phrases: muse-ember-1.1 8/8 right, 0.96 s median, 0.000033 allowance per
# call; claude-haiku-5-5 7/8, 0.72 s, 0.000058.
DECIDER = os.getenv("JARVIS_DECIDER", "true").strip().lower() == "true"
DECIDER_MODEL = os.getenv("JARVIS_DECIDER_MODEL", "muse-ember-1.1")
# The small notch at the top of the screen while Jarvis is idle: hover it for
# talk / type / Settings, click it to talk. Off = only the hotkey and tray.
PILL = os.getenv("JARVIS_PILL", "true").strip().lower() == "true"
# Speak replies out loud (Kokoro voice) or show them as text under the notch,
# like OpenAI's Skydive. Off (the default since 2026-12-16): replies are text,
# Jarvis makes no sound (no voice, no chimes), and the voice model is not
# loaded. On: it loads in the background after "ready", so it never slows
# the start.
VOICE_REPLIES = os.getenv("JARVIS_VOICE_REPLIES", "false").strip().lower() == "true"
# With VOICE_REPLIES on: requests typed into the overlay are still answered
# as text only (for libraries, meetings, late nights).
QUIET_WHEN_TYPED = os.getenv("JARVIS_QUIET_WHEN_TYPED", "false").strip().lower() == "true"
if not (HOTKEY or TYPE_HOTKEY or WAKE_WORD or PILL):
    raise SystemExit("JARVIS_HOTKEY, JARVIS_TYPE_HOTKEY, JARVIS_WAKE_WORD and JARVIS_PILL are all off: "
                     "there is no way to start Jarvis.")

# --- The pointing cursor -------------------------------------------------------
# "Where's the save button?": a blue cursor flies to it (the point_at tool).
POINTER = os.getenv("JARVIS_POINTER", "true").strip().lower() == "true"
# The same cursor flies to whatever Jarvis clicks or types into, first.
CURSOR_SHOW_ACTIONS = os.getenv("JARVIS_CURSOR_SHOW_ACTIONS", "true").strip().lower() == "true"
# While Jarvis drives the mouse or keyboard, your real mouse pointer turns
# Jarvis-blue (voice/jarvis_cursor.py), so you can see it is busy and hands off.
CURSOR_TINT = os.getenv("JARVIS_CURSOR_TINT", "true").strip().lower() == "true"

# Part of the microphone's name; empty = Windows default microphone.
MIC_DEVICE = _optional("JARVIS_MIC_DEVICE")
# Optional URL called (in the background) every time you say "Hey Jarvis",
# e.g. to trigger an Alexa routine that lights up the Echo. See README.
WAKE_WEBHOOK = _optional("JARVIS_WAKE_WEBHOOK")

# --- Files Jarvis keeps (reminders, notes, screenshots) ----------------------
DATA_DIR = PROJECT_ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)
