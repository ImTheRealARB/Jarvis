<p align="center">
  <img src="jarvis/assets/jarvis.png" alt="Jarvis icon" width="96">
</p>

<h1 align="center">Jarvis</h1>

<p align="center">
  A voice assistant for your Windows laptop: hold a key and ask, or tap a key and type, and it does the task.
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="MIT License"></a>
  <img src="https://img.shields.io/badge/platform-Windows%2011-0078D6" alt="Windows 11">
  <img src="https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white" alt="Python 3.12">
</p>

<p align="center">
  <img src="docs/screenshots/jarvis-listening.png" alt="A black notch in the top edge of the screen: a glowing core in a ring that moves with your voice, and the words you are saying" width="640"><br>
  <img src="docs/screenshots/jarvis-thinking.png" alt="The notch while Jarvis works: two rings turning round the core, the step it is on and your request" width="640"><br>
  <img src="docs/screenshots/jarvis-reply.png" alt="A weather card: the temperature large, the forecast and a picture of the weather" width="640"><br>
  <img src="docs/screenshots/jarvis-type.png" alt="The command bar: typing sp offers Spotify, a routine and an earlier request" width="640">
</p>

Hold a key and talk, or tap another and type. Jarvis turns speech into text with Whisper, lets a tool-calling language model do the task, and shows the answer in a small notch at the top of the screen, or speaks it with Kokoro if you switch that on. Speech recognition and voice run on your machine; the text of your request goes to the model you choose, along with a screenshot when it needs to see the screen and your memory notes if you use them.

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

Only if you want spoken replies (off by default), download the two Kokoro voice files (about 340 MB) into `models\`:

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

Wait for `[voice] ready`, then:

- **Talk:** hold **Right Alt**, ask "what's the weather?", and let go. Double-tap it to talk hands-free until you tap again.
- **Type:** tap **Right Ctrl**. Apps, routines, earlier requests and sums show up as you type: pick one with the arrow keys and press Enter, or just type your request.
- **Point at an app:** say "Spotify, create a playlist" or "create a playlist in Spotify". While typing, `@spo` or `spo` and Tab turns into a Spotify tag, and what you type after it is done in that app.
- **Dictate:** hold **Right Ctrl** and talk. The words are typed where your cursor is. On a web page with no text box selected, Jarvis answers them instead.
- **Stop:** tap Right Alt, or press Esc twice, while Jarvis is busy.
- **Repeat yourself:** Jarvis learns harmless requests you make often (open a page or app, volume, music) and then runs them without asking the model. Press Stop on one, or say "no" right after, and it is switched off. Ask "what have you learned?", or run `python -m jarvis.learn` for the list.

<details>
<summary><b>What you can ask</b></summary>

| Ask | What happens |
|---|---|
| Timers, reminders, notes, weather, news, market quotes, volume, brightness, media keys | Works out of the box. |
| "Play I Wonder on YouTube" | Finds the song and opens it playing, in one step. |
| "18% of 4500", "100 usd in inr", "what's the time in Tokyo?" | Answered on your laptop, without the model (exchange rates are downloaded). |
| "Left half", "put Brave and VS Code side by side", "show desktop" (with app control on) | Moves the windows. |
| "Make a routine called work mode that opens VS Code and sets the volume to 20" | From then on "work mode" does both. You can also build routines in the Jarvis window. |
| "Open the last PDF I downloaded", "close all my YouTube tabs", "open Bluetooth settings" (with app control on) | Does it in one step. |
| "Summarise this", "fix the grammar in what I copied" (with app control on) | Reads the page, document or clipboard in front of you, then answers. |
| "Skip the ads", "refresh this every minute and tell me when it's in stock", "next slide every 20 seconds" (with app control on) | Writes a small rule that keeps running in the web page until it is done or you say stop. It never presses buttons like Send, Buy, Delete, Like or Follow. |
| "Open Instagram Reels and scroll" (with app control on) | Moves to the next reel when each one ends. |
| "What's on my screen?", "where's the save button?" | Describes the screen, or flies its cursor to the button. |
| "What's filling up my storage?", "why is my laptop slow?" | Writes a small PowerShell script on the spot, runs it and tells you. Scripts that change something ask you first. |
| "What did you change in my settings yesterday?" | Looks it up in its own history. |
| "How do I insert a table?" | Guide mode: the cursor points at each step with one short line, and waits for your own click before the next. |
| "Highlight the plus and equals buttons" | Draws blue outlines, arrows or numbered steps that fade when you click. |
| "Draw a diagram of..." | Writes the diagram as text, opens Excalidraw and inserts it through Excalidraw's own import. |
| "Click Save" (with app control on) | Presses it. Your pointer turns blue while Jarvis uses it. Clicks that would send, buy, pay, delete, overwrite, post or submit wait for your yes, and touching your mouse or keyboard between steps stops it. |

Optional integrations add Spotify, Obsidian memory, app and browser control, and Gmail, Calendar and Drive through Claude Code. With the wake word off, the microphone is closed while Jarvis is idle.

</details>

The Jarvis window (right-click the tray icon and choose **Settings...**) also has your running timers, a searchable history (press the pencil on a request to teach Jarvis a word it misheard), your routines and the list of phrases that skip the model. To start a request from a shortcut or a Stream Deck button, run `python -m jarvis.remote "open notepad"`.

Both keys can be changed in Settings > Activation: click the key, then press the one you want. Replies are text; for spoken ones, turn on Settings > Voice > "Speak replies out loud". Your words appear in the notch as you speak. You can also hover the notch for its Talk, Type and Settings buttons, or left-click the tray icon. To hide the notch while Jarvis is idle, use Settings > App. Follow-ups within about 4 seconds need no key. Prefer a wake word? Set `JARVIS_WAKE_WORD=true` and say "Jarvis, what's the weather?". Say "stop" or use the tray icon to interrupt, pause listening or quit. Logs go to `data\jarvis.log`. Each request also writes one line of stage times to `runs\timing.jsonl` (key release to transcript, first model word, tools and first sound); `python -m jarvis.timing` shows the median and 95th percentile of each over the last 50 requests (`-n 200`, `--path instant`).

To start Jarvis at login (hidden, restarted if it crashes), run `powershell -ExecutionPolicy Bypass -File install_startup.ps1`; run it again to remove it.

<details>
<summary><b>Configuration</b></summary>

Settings live in `.env`; only the key and your name are required. To change them without editing the file, hover the notch and click the gear, or right-click the tray icon and choose **Settings...**, or say "open settings" (or run `python -m jarvis.settings`). With more than one screen, **Settings > Display** picks where the notch appears: one screen, or whichever you are using. Dragging the notch does the same. Changes apply after you restart Jarvis from that window. [`.env.example`](.env.example) lists all of them.

| Name | Default | What it does |
|---|---|---|
| `OPENCODE_GO_API_KEY` | required | Key for the model provider |
| `JARVIS_OWNER_NAME` | required | Your first name; Jarvis calls you by it |
| `OPENCODE_GO_BASE_URL` | OpenCode Go | Any OpenAI-compatible endpoint |
| `JARVIS_MODEL` | `gpt-6-luna` | The model that plans, calls tools and looks at screenshots (must accept pictures) |
| `JARVIS_HOTKEY` | `right_alt` | Hold to talk |
| `JARVIS_TYPE_HOTKEY` | `right_ctrl` | Tap to type |
| `JARVIS_DICTATION` | `true` | Hold the type key and talk to type what you say |
| `JARVIS_HISTORY` | `true` | Keep requests and replies on this laptop, in `data\history.jsonl` |
| `JARVIS_VOICE_REPLIES` | `false` | Speak replies out loud instead of showing text |
| `JARVIS_TTS_VOICE` | `bm_george` | Kokoro voice (`bm_daniel`, `bf_emma`, ...) |
| `JARVIS_WHISPER_DEVICE`, `JARVIS_TTS_DEVICE` | `cuda` | `cpu` without an NVIDIA GPU |
| `JARVIS_MIC_DEVICE` | system default | Part of a microphone's name |
| `JARVIS_CITY`, `JARVIS_TIMEZONE` | `Bengaluru`, `Asia/Kolkata` | Location for weather, news and time |
| `JARVIS_DECIDER` | `true` | In the follow-up window, ignore speech meant for someone else (a quick model check that runs while the answer starts) |
| `JARVIS_ALLOW_DESKTOP` | `false` | App control, browsing and Claude Code tasks |
| `JARVIS_DRY_RUN` | `false` | Clicks, typing and key presses only show the cursor and say what they would do |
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
- **Laptop control.** Set `JARVIS_ALLOW_DESKTOP=true`. Needs the `agent-desktop` CLI (npm), the `claude` CLI, and Brave (or another Chrome-type browser, see `JARVIS_BROWSER_DATA`) with "Allow remote debugging for this browser instance" turned on at `brave://inspect/#remote-debugging`; click Allow when it asks. While that is on, any program on your laptop can ask for the same access, so only click Allow right after starting Jarvis or the browser. Claude Code jobs may edit files inside `Documents` but cannot run shell commands; Stop leaves them running, "stop the Claude Code job" ends one. Jarvis asks for your yes before a risky click (send, buy, delete, overwrite...), and before it acts on anything while a web page or your email is still in the conversation. After reading something private (your email, calendar or notes) it also asks before opening a web address you did not give it, because an address can carry text to whoever runs that site. "Add a call with Asha tomorrow at 3" opens Google Calendar with the event filled in, and you press Save. For anything about the laptop that has no tool of its own, Jarvis writes a PowerShell script (`jarvis/tools/commands.py`). Windows' own parser sorts it: one that only reads runs at once, and so do a few small changes that are easy to undo; anything else shows you the commands and waits for your yes. Wiping disks, deleting system or main folders, switching off virus protection and reading saved passwords are refused (a best-effort list: your yes is the real check). What a script prints goes to the model provider. Programs that run as administrator ignore clicks from ordinary ones, so the first time you ask for something there, Windows asks you to allow a small helper (it appears as Python); it ends when Jarvis does, and Jarvis itself never runs as administrator. To try a request safely, set `JARVIS_DRY_RUN=true`: Jarvis's cursor still shows where Jarvis would click or type, and Jarvis says what it would do, but nothing is clicked, typed or pressed (opening apps and pages still happens). To keep your mouse yours, set `JARVIS_BACKGROUND=true`: clicks go only through UI Automation, and a control that can only be clicked with the mouse is reported instead of clicked.
- **Other agents (MCP server).** Set `JARVIS_MCP=true` and `JARVIS_MCP_TOKEN` to 32+ random characters (`python -c "import secrets; print(secrets.token_urlsafe(32))"`). Jarvis then serves MCP on `http://127.0.0.1:8766/mcp` (`JARVIS_MCP_PORT`) for programs on this laptop that send `Authorization: Bearer <token>`. Tools: `read_screen` and `screenshot`, plus `click`, `type_text` and `press_keys` when laptop control is on. Every action is said out loud and runs only after your spoken "yes" (a minute to answer; anything else is a no). For Claude Code: `claude mcp add --transport http jarvis http://127.0.0.1:8766/mcp --header "Authorization: Bearer <token>"`.
- **Spreadsheets.** With laptop control and GridCraft installed, "build a DCF for..." writes a checked workbook to `Documents\Jarvis Sheets` (set `JARVIS_GRIDCRAFT_CLI` if GridCraft is elsewhere).
- **Gmail, Calendar, Drive.** Set `JARVIS_CLAUDE_CONNECTORS=true`. A hidden Claude Code process uses the connectors linked to your Claude account. It starts on your first account question and closes after 10 idle minutes, and it loads only the Gmail, Calendar and Drive connectors (your other Claude Code tools and plugins stay out, which keeps it light and cheap). It can read, search and draft; sending, deleting and sharing are blocked.

</details>

<details>
<summary><b>Known limitations</b></summary>

- Windows only: app control, volume, the HUD and single-instance locking use Win32 APIs.
- The prompts assume Brave is your browser. If it is not, edit the system prompt in `jarvis/brain.py` and `_BROWSER_PROGRAM` in `jarvis/tools/desktop.py`. Your name comes from `JARVIS_OWNER_NAME`.
- Rules that keep running ("tell me when...") work on web pages only, one at a time, for up to 30 minutes unless you ask for longer. They run in a tab Jarvis opens, so a page you opened yourself is opened a second time.
- Jarvis forgets the conversation on restart (Obsidian memory persists). Your requests and its replies stay readable in the History page until you clear it, unless you set `JARVIS_HISTORY=false`.
- With the MCP server on, any program holding the token can read your screen without asking (only actions are asked about).
- Screenshots ("what's on my screen?") and memory notes are sent to your model provider. Pointing sends the names of the front window's buttons and tabs, and a screenshot only when those don't match. Password manager apps are blacked out and their contents are never listed, but a password manager inside the browser, or a secret shown in an ordinary window, is not hidden.
- `server.py` and `alexa_skill/` are an unused Alexa relay, kept for reference.

</details>

## Contributing

Issues and pull requests are welcome. Run the tests (about a minute) before sending a change; the config import needs a key, but any value works:

```powershell
$env:OPENCODE_GO_API_KEY = "test"; $env:JARVIS_OWNER_NAME = "Test"; python -m pytest
```

## License

[MIT](LICENSE). The HUD's microphone auto-level (`_AutoLevel` in `jarvis/voice/indicator.py`) is a port from [Hex](https://github.com/anomalyco/hex) (MIT, Copyright (c) 2026 Christopher Langton); the orb takes from Hex's "dot scope" the idea of showing the last moment of a voice travelling through it. The overlay is a notch that grows out of the edge of the screen, in the spirit of the ones on laptops and phones; the Jarvis mark and all drawing code are original, and it uses no studio artwork. The pointing cursor borrows two ideas, written fresh for Jarvis: a cursor that flies to what the model points at, from [Clicky](https://github.com/farzaa/clicky) (MIT), and reading the front window's controls as a numbered list, from [Nus Companion](https://github.com/potlakai/nus-companion) (Apache-2.0). Ideas from [Freefall](https://github.com/walidboulanouar/freefall) (MIT), also written fresh: instant commands, routines, the follow-up check, dry run, background mode, per-stage timing and the MCP server. The Kokoro, Whisper and openWakeWord models are downloaded from their own sources and keep their own licences. Built on [Kokoro](https://github.com/thewh1teagle/kokoro-onnx), [faster-whisper](https://github.com/SYSTRAN/faster-whisper) and [openWakeWord](https://github.com/dscripka/openWakeWord).
