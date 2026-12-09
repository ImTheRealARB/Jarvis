<div align="center">

# Jarvis

**A voice assistant for your Windows laptop: say "Jarvis", talk, and it answers out loud.**

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Platform](https://img.shields.io/badge/platform-Windows-0078D6)
![Built with](https://img.shields.io/badge/built%20with-Python-3776AB)

[Features](#features) · [Install](#install) · [Usage](#usage) · [How it works](#how-it-works) · [FAQ](#faq)

</div>


<p align="center">
  <img src="docs/screenshots/jarvis-listening.png" alt="Jarvis HUD while listening, showing the live transcript" width="640"><br>
  <img src="docs/screenshots/jarvis-speaking.png" alt="Jarvis HUD while speaking" width="640">
</p>
<p align="center"><sub>The floating HUD while listening (top) and speaking (bottom).</sub></p>

## Why

Typing a request into a chat window is slow when you only want a timer, the weather or a song. Jarvis listens through your laptop microphone, does the task, and talks back through your speakers. Speech recognition and the voice run on your own machine. Only the text of your request goes to the language model you choose.

## Features

- **Wake word.** Say "Hey Jarvis", or say a whole request in one breath: "Jarvis, what's the weather?". Follow-ups within about 4 seconds need no wake word.
- **Local voice.** Whisper turns speech into text and Kokoro speaks the answer, sentence by sentence. Both run on your GPU, or on the CPU if you prefer.
- **Everyday tools.** Timers, alarms, reminders, notes, weather, news, market quotes, volume, brightness, media keys and screenshots. No accounts needed.
- **Laptop control (optional).** Open apps, type into them, keep scrolling Reels or Shorts, drive your own signed-in browser through OpenCode Browse, and hand long jobs to Claude Code in the background.
- **Screen reading.** "What's this?" sends one screenshot of the monitor you are using to a vision model. It only looks when asked and saves nothing.
- **Integrations (optional).** Spotify, Obsidian memory, GridCraft spreadsheets, and Gmail, Calendar and Drive through your Claude Code connectors.
- **On-screen HUD.** A small capsule with a live waveform shows when Jarvis listens, thinks and speaks. It has a STOP button and stays out of screenshots.
- **Stop button.** A tray icon stops whatever Jarvis is doing, pauses listening or quits. Saying "stop" works too.

## Install

Prerequisites:

- Windows 11 (developed and tested there; the code uses Win32 calls, so it does not run on macOS or Linux)
- Python 3.12 (the version this was developed and tested on)
- A microphone and speakers
- An NVIDIA GPU with CUDA 12 for the fast setup, or none: see [FAQ](#faq)
- A key for an OpenAI-compatible provider. The default is [OpenCode Go](https://opencode.ai) with the model `deepseek-v4.1-flash`.

### Step 1. Get the code and the typed chat working

```powershell
git clone https://github.com/ImTheRealARB/Jarvis.git
cd Jarvis
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
```

Open `.env` and set `OPENCODE_GO_API_KEY`. Then test the brain with typed chat:

```powershell
python chat.py
```

Ask "what time is it?". If Jarvis answers with the time, the model and tool calling work.

### Step 2. Download the voice models

The voice models are about 340 MB, so they are not in this repo. `jarvis/voice/audio.py` expects two Kokoro files in a `models` folder at the project root:

```powershell
New-Item -ItemType Directory -Force models
Invoke-WebRequest https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx -OutFile models\kokoro-v1.0.onnx
Invoke-WebRequest https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin -OutFile models\voices-v1.0.bin
```

Both files come from the [kokoro-onnx model-files-v1.0 release](https://github.com/thewh1teagle/kokoro-onnx/releases/tag/model-files-v1.0). If they are missing, Jarvis stops with "Voice model missing".

Two more models download themselves the first time you run `python main.py`: the "hey_jarvis" wake word model (openWakeWord) and the Whisper model (`small.en`, from Hugging Face).

For GPU speech, `onnxruntime-gpu` 1.22.0 must be the only ONNX runtime installed (1.22 is the last build for CUDA 12, which Whisper also uses). If Jarvis says Kokoro cannot use the GPU, run:

```powershell
pip uninstall -y onnxruntime
pip install onnxruntime-gpu==1.22.0 nvidia-cuda-runtime-cu12 nvidia-cufft-cu12 espeakng-loader phonemizer
pip install --no-deps kokoro-onnx==0.6.1
```

### Step 3. Start it

```powershell
python main.py
```

Wait for `[voice] listening`, say "Hey Jarvis", and talk after the rising chime.

### Optional: start at login

```powershell
powershell -ExecutionPolicy Bypass -File install_startup.ps1
```

This registers a Task Scheduler task that starts Jarvis 20 seconds after you log in, with no window, and restarts it if it crashes. Output goes to `data\jarvis.log`. Remove it with the same command plus `-Remove`.

## Usage

Talk to it:

1. One breath: "Jarvis, what's the weather?"
2. Or say "Jarvis", wait for the chime, then ask.
3. Follow up within about 4 seconds. Silence ends the conversation.

Command line:

| Command | What it does |
| --- | --- |
| `python main.py` | Voice assistant plus the reminders clock |
| `python main.py --no-voice` | Reminders only, no microphone |
| `python main.py --server` | Also starts the local web API (see Limitations) |
| `python chat.py` | Typed chat, for testing |

Settings live in `.env`. Only the key is required. The most useful ones:

| Name | Default | What it does |
| --- | --- | --- |
| `OPENCODE_GO_API_KEY` | none (required) | Key for the language model provider |
| `OPENCODE_GO_BASE_URL` | OpenCode Go endpoint | Point at any OpenAI-compatible API |
| `JARVIS_MODEL` | `deepseek-v4.1-flash` | The brain model |
| `JARVIS_TTS_VOICE` | `bm_george` | Kokoro voice (`bm_daniel`, `bm_fable`, `bm_lewis`, `bf_emma` and others) |
| `JARVIS_WHISPER_DEVICE`, `JARVIS_TTS_DEVICE` | `cuda` | Set both to `cpu` if you have no NVIDIA GPU |
| `JARVIS_MIC_DEVICE` | empty | Part of a microphone's name; empty means the Windows default |
| `JARVIS_CITY`, `JARVIS_TIMEZONE` | `Bengaluru`, `Asia/Kolkata` | Where weather, news and time are for |
| `JARVIS_ALLOW_DESKTOP` | `false` | Turns on app control, browsing and Claude Code tasks |
| `JARVIS_VAULT` | empty | Obsidian vault for memory |
| `JARVIS_CLAUDE_CONNECTORS` | `false` | Gmail, Calendar and Drive through Claude Code |
| `SPOTIFY_CLIENT_ID`, `SPOTIFY_CLIENT_SECRET` | empty | Turns on Spotify (Premium) |

[`.env.example`](.env.example) lists every setting the code reads.

Optional integrations:

- **Memory.** Set `JARVIS_VAULT` to an Obsidian vault. Jarvis reads `Jarvis/Profile.md` (you write it) and `Jarvis/Memory.md` (it adds a line when you say "remember that..."). Their text is sent to the model with each request, so keep passwords out.
- **Spotify.** Create an app at developer.spotify.com with redirect URI `http://127.0.0.1:8888/callback`, put the ID and secret in `.env`, and say "play some jazz". A browser window asks you to log in the first time.
- **Laptop control.** Set `JARVIS_ALLOW_DESKTOP=true`. It needs the `agent-desktop` command-line tool (installed through npm), OpenCode Browse (`browse.exe` in `~/.local/bin`, extension connected) and the `claude` CLI. Claude Code jobs may edit files but cannot run shell commands.
- **Spreadsheets.** With laptop control on and GridCraft installed, "build a DCF for..." writes a checked workbook to `Documents\Jarvis Sheets`. Set `JARVIS_GRIDCRAFT_CLI` if it is not in `C:\Program Files\GridCraft`.
- **Gmail, Calendar, Drive.** Set `JARVIS_CLAUDE_CONNECTORS=true`. A hidden Claude Code process uses the connectors already linked to your Claude account. It can read, search and draft, but sending, replying, forwarding, deleting and sharing are blocked. Answers take 25 to 45 seconds.

## How it works

```mermaid
flowchart LR
    Mic[Microphone] --> Wake["Wake word (openWakeWord and a Whisper check)"]
    Wake --> STT["Whisper speech to text"]
    STT --> Brain["brain.py: model with tool calling"]
    Brain <--> Tools["Tools: timers, notes, web, Spotify, apps"]
    Brain --> TTS["Kokoro voice"]
    TTS --> Speaker[Speakers]
```

The brain sends your request to the model along with a list of tools. When the model asks for a tool, such as `set_volume`, Jarvis runs that Python function and sends the result back, then speaks the final answer. Each tool lives in its own file under `jarvis/tools/` and exports a `TOOLS` list, so adding one means writing a module and listing it in `jarvis/tools/__init__.py`.

## Project structure

```text
main.py               Entry point: voice, reminders, tray icon, log file
chat.py               Typed chat for testing
server.py             Local web API (optional, see Limitations)
install_startup.ps1   Start at login through Task Scheduler
jarvis/
  config.py           Reads .env; required settings fail loudly
  brain.py            Agent loop: model, tool calls, conversation history
  llm.py              Shared OpenAI-compatible client
  tools/              One module per integration
  voice/              Wake word and listening, Kokoro speech, HUD capsule
  tray.py, stop.py    Tray icon and the emergency stop
alexa_skill/          Alexa relay skill (unused, kept for reference)
tests/                pytest suite
```

## Limitations

- Windows only, and the setup is tuned for an NVIDIA GPU.
- The system prompt and a few tool descriptions in `jarvis/brain.py` and `jarvis/tools/` call the user "Ankith" and assume Brave as the browser. Edit them to make Jarvis yours.
- Conversations live in memory. Restarting Jarvis forgets them (Obsidian memory stays).
- A tool answer takes about 4 to 5 seconds, a web search about 7, and a Claude Code job minutes. These are measurements from one laptop.
- The Alexa/Echo route is not used. `server.py` (FastAPI on `127.0.0.1:8000`, needs `JARVIS_SECRET`) and `alexa_skill/` are kept in case you want an Alexa relay.
- Screenshots (look_at_screen) and memory notes are sent to your model provider.

## FAQ

**Does it work without an NVIDIA GPU?**
Yes. Set `JARVIS_WHISPER_DEVICE=cpu`, `JARVIS_TTS_DEVICE=cpu`, and consider `JARVIS_WHISPER_MODEL=base.en`. It is slower: about 1 second per transcription and 1 second per spoken sentence in the author's measurements.

**Can I use a different language model?**
Any OpenAI-compatible endpoint that supports tool calling. Set `OPENCODE_GO_BASE_URL`, `OPENCODE_GO_API_KEY` and `JARVIS_MODEL`. Check that the vision model in `JARVIS_VISION_MODEL` exists on the same provider.

**It says "Voice model missing".**
You skipped [Step 2](#step-2-download-the-voice-models). The two files must be at `models\kokoro-v1.0.onnx` and `models\voices-v1.0.bin`.

**Does it listen all the time?**
The microphone is open while Jarvis runs. Wake word detection and speech recognition happen on your machine. Right-click the tray icon and choose Pause Listening to close it.

**How do I see what went wrong?**
Open `data\jarvis.log` (also in the tray menu). Every step has a `[timing]` line.

## Contributing

Issues and pull requests are welcome. Run the tests before sending a change. They take about 10 seconds. Importing the config needs a key to be set, but any value will do:

```powershell
$env:OPENCODE_GO_API_KEY = "test"
python -m pytest
```

## License

MIT. See [LICENSE](LICENSE).

The HUD waveform in `jarvis/voice/indicator.py` is a port of the "dot scope" from [Hex](https://github.com/anomalyco/hex) (MIT, Copyright (c) 2026 Christopher Langton). The Kokoro, Whisper and openWakeWord models are downloaded from their own sources and keep their own licences.

## Acknowledgements

[Kokoro](https://github.com/thewh1teagle/kokoro-onnx) for the voice, [faster-whisper](https://github.com/SYSTRAN/faster-whisper) for speech recognition, [openWakeWord](https://github.com/dscripka/openWakeWord) for the wake word, and [OpenCode](https://opencode.ai) for the model gateway.
