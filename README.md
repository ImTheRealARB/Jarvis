<p align="center">
  <img src="jarvis/assets/jarvis.png" alt="Jarvis icon" width="96">
</p>

<h1 align="center">Jarvis</h1>

<p align="center">
  A voice assistant for your Windows laptop: hold a key, ask, and it answers out loud.
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="MIT License"></a>
  <img src="https://img.shields.io/badge/platform-Windows%2011-0078D6" alt="Windows 11">
  <img src="https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white" alt="Python 3.12">
</p>

<p align="center">
  <img src="docs/screenshots/jarvis-listening.png" alt="Jarvis HUD while listening: the reactor rings pulse white with your voice beside your words as you say them" width="536"><br>
  <img src="docs/screenshots/jarvis-thinking.png" alt="Jarvis HUD while working: the cyan reactor spins fast beside the current step and a timer" width="536"><br>
  <img src="docs/screenshots/jarvis-speaking.png" alt="Jarvis HUD while speaking the answer" width="536">
</p>

You hold a key (or click the pill near the taskbar, or turn on the "Jarvis" wake word), Jarvis turns speech into text with Whisper, lets a tool-calling language model do the task, and speaks the answer with Kokoro. Speech recognition and voice run on your machine, and with the wake word off the microphone is closed while Jarvis is idle; only the text request goes to the model. Out of the box it handles timers, reminders, notes, weather, news, market quotes, volume, brightness, media keys, "what's on my screen?" and "where's the save button?" (a cyan reticle flies to it). "How do I insert a table?" starts guide mode: the cursor points at each step, Jarvis says one short line, and waits for your own click before the next. "Highlight the plus and equals buttons" draws cyan outlines, arrows or numbered steps on screen that fade when you click. Can't talk? The pill's keyboard button opens a text box: type, press Enter, and the reply is spoken, or only shown on screen with `JARVIS_QUIET_WHEN_TYPED=true`. With app control on, "click Save" presses it, and the cursor shows what Jarvis clicks or types into; clicks that would send, buy, pay, delete, post or submit wait for your yes, and touching your own mouse or keyboard between its steps stops it, so it never fights you for the computer. Optional integrations add Spotify, Obsidian memory, app and browser control, and Gmail, Calendar and Drive through Claude Code.

## Installation

You need Windows 11, Python 3.12, a microphone, and a key for any OpenAI-compatible API with tool calling (the default is [OpenCode Go](https://opencode.ai)). An NVIDIA GPU with CUDA 12 makes it fast, but the CPU works too.

```powershell
git clone https://github.com/ImTheRealARB/Jarvis.git
cd Jarvis
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env      # then set OPENCODE_GO_API_KEY and JARVIS_OWNER_NAME in .env
```

Download the two Kokoro voice files (about 340 MB) into `models\`:

```powershell
New-Item -ItemType Directory -Force models
$base = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0"
Invoke-WebRequest "$base/kokoro-v1.0.onnx" -OutFile models\kokoro-v1.0.onnx
Invoke-WebRequest "$base/voices-v1.0.bin"  -OutFile models\voices-v1.0.bin
```

The wake word and Whisper models download themselves on first run. No NVIDIA GPU? Set `JARVIS_WHISPER_DEVICE=cpu` and `JARVIS_TTS_DEVICE=cpu` in `.env`.

## Usage

```powershell
python chat.py                  # typed chat: check the key and tools work first
python main.py                  # voice assistant, tray icon and reminders
python main.py --no-voice       # reminders only, no microphone
```

Wait for `[voice] ready`, then hold **Right Alt**, ask "what's the weather?", and let go. Double-tap Right Alt to talk hands-free until you tap again; tap it, or press Esc twice, while Jarvis is busy to stop it. Your words appear on the HUD as you speak, and if you pause before letting go, the answer starts about 0.4 s sooner. You can also click the mic on the pill near the taskbar (its keyboard button opens a text box, its gear opens Settings), or left-click the tray icon. The pill only shows while Jarvis is idle; turn it off in Settings > App. Follow-ups within about 4 seconds need no key. Prefer a wake word? Set `JARVIS_WAKE_WORD=true` and say "Jarvis, what's the weather?". Say "stop" or use the tray icon to interrupt, pause listening or quit. Logs go to `data\jarvis.log`.

To start Jarvis at login (hidden, restarted if it crashes), run `powershell -ExecutionPolicy Bypass -File install_startup.ps1`; run it again to remove it.

<details>
<summary><b>Configuration</b></summary>

Settings live in `.env`; only the key and your name are required. To change them without editing the file, click the gear on the pill, or right-click the tray icon and choose **Settings...**, or say "open settings" (or run `python -m jarvis.settings`). Changes apply after the window's **Restart Jarvis** button. [`.env.example`](.env.example) lists all of them.

| Name | Default | What it does |
|---|---|---|
| `OPENCODE_GO_API_KEY` | required | Key for the model provider |
| `JARVIS_OWNER_NAME` | required | Your first name; Jarvis calls you by it |
| `OPENCODE_GO_BASE_URL` | OpenCode Go | Any OpenAI-compatible endpoint |
| `JARVIS_MODEL` | `deepseek-v4.1-flash-fast` | The model that plans and calls tools |
| `JARVIS_TTS_VOICE` | `bm_george` | Kokoro voice (`bm_daniel`, `bf_emma`, ...) |
| `JARVIS_WHISPER_DEVICE`, `JARVIS_TTS_DEVICE` | `cuda` | `cpu` without an NVIDIA GPU |
| `JARVIS_MIC_DEVICE` | system default | Part of a microphone's name |
| `JARVIS_CITY`, `JARVIS_TIMEZONE` | `Bengaluru`, `Asia/Kolkata` | Location for weather, news and time |
| `JARVIS_ALLOW_DESKTOP` | `false` | App control, browsing and Claude Code tasks |
| `JARVIS_VAULT` | empty | Obsidian vault used as memory |
| `JARVIS_CLAUDE_CONNECTORS` | `false` | Gmail, Calendar and Drive through Claude Code |
| `SPOTIFY_CLIENT_ID`, `SPOTIFY_CLIENT_SECRET` | empty | Spotify control (Premium) |

If Kokoro reports it cannot use the GPU, make `onnxruntime-gpu` 1.22.0 the only ONNX runtime:

```powershell
pip uninstall -y onnxruntime
pip install onnxruntime-gpu==1.22.0 nvidia-cuda-runtime-cu12 nvidia-cufft-cu12 espeakng-loader phonemizer
pip install --no-deps kokoro-onnx==0.6.1
```

</details>

<details>
<summary><b>Optional integrations</b></summary>

- **Memory.** Set `JARVIS_VAULT` to an Obsidian vault. Jarvis reads `Jarvis/Profile.md` (you write it) and appends to `Jarvis/Memory.md` when you say "remember that...". Both are sent to the model with each request, so keep secrets out.
- **Spotify.** Create an app at developer.spotify.com with redirect URI `http://127.0.0.1:8888/callback`, put its ID and secret in `.env`, and say "play some jazz". You log in once in the browser.
- **Laptop control.** Set `JARVIS_ALLOW_DESKTOP=true`. Needs the `agent-desktop` CLI (npm), OpenCode Browse (`browse.exe` in `~/.local/bin`, extension connected) and the `claude` CLI. Claude Code jobs may edit files but cannot run shell commands.
- **Spreadsheets.** With laptop control and GridCraft installed, "build a DCF for..." writes a checked workbook to `Documents\Jarvis Sheets` (set `JARVIS_GRIDCRAFT_CLI` if GridCraft is elsewhere).
- **Gmail, Calendar, Drive.** Set `JARVIS_CLAUDE_CONNECTORS=true`. A hidden Claude Code process uses the connectors linked to your Claude account. It can read, search and draft; sending, deleting and sharing are blocked.

</details>

<details>
<summary><b>Known limitations</b></summary>

- Windows only: app control, volume, the HUD and single-instance locking use Win32 APIs.
- The system prompt in `jarvis/brain.py` and a few tool descriptions address the author by name and assume Brave. Edit them to make Jarvis yours.
- Conversations are kept in memory and forgotten on restart (Obsidian memory persists).
- Screenshots ("what's on my screen?") and memory notes are sent to your model provider. Pointing sends the names of the front window's buttons and tabs, and a screenshot only when those don't match.
- `server.py` and `alexa_skill/` are an unused Alexa relay, kept for reference.

</details>

## Contributing

Issues and pull requests are welcome. Run the tests (about 10 seconds) before sending a change; the config import needs a key, but any value works:

```powershell
$env:OPENCODE_GO_API_KEY = "test"; $env:JARVIS_OWNER_NAME = "Test"; python -m pytest
```

## License

[MIT](LICENSE). The HUD's microphone auto-level (`_AutoLevel` in `jarvis/voice/indicator.py`) is a port from [Hex](https://github.com/anomalyco/hex) (MIT, Copyright (c) 2026 Christopher Langton); until 2026-12-16 the HUD also used Hex's "dot scope" waveform, since replaced by the reactor. The HUD's look is an original design in the spirit of film-style AI heads-up displays; it uses no studio artwork. The pointing cursor borrows two ideas, written fresh for Jarvis: a cursor that flies to what the model points at, from [Clicky](https://github.com/farzaa/clicky) (MIT), and reading the front window's controls as a numbered list, from [Nus Companion](https://github.com/potlakai/nus-companion) (Apache-2.0). The Kokoro, Whisper and openWakeWord models are downloaded from their own sources and keep their own licences. Built on [Kokoro](https://github.com/thewh1teagle/kokoro-onnx), [faster-whisper](https://github.com/SYSTRAN/faster-whisper) and [openWakeWord](https://github.com/dscripka/openWakeWord).
