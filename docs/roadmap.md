# Roadmap: Jarvis as a screen companion

Goal: Jarvis wakes on a key or a click instead of always listening, can be set up from a settings window, and can show you things on screen with its own cursor, in the spirit of HeyClicky. It can also do those things for you, with the cursor showing each step.

Decided 2026-12-10. Each phase is built, tested, committed, merged into local `main` and run live before the next one starts. Nothing is pushed without the owner asking.

## Decisions

| Topic | Decision |
|---|---|
| Stack | Stay in Python. Ideas from Clicky (MIT) and Nūs Companion (Apache-2.0) are rebuilt in Python with credit. Their names are not used. |
| Hotkey | Hold Right Alt to talk, release to send. Double-tap to keep listening until you tap again. A tap while Jarvis is busy stops it. The key can be changed in Settings. The hotkey always means voice. |
| Wake word | "Jarvis" is off by default. With it off, the mic is closed while Jarvis is idle. The follow-up window after an answer stays and has its own switch. |
| Click to start | A small pill near the taskbar that is always there (it can be dragged or hidden): a mic button to talk, a keyboard button to type (phase 7) and a gear for Settings. Tray left-click talks when idle and stops when busy. |
| Settings | A pywebview window (HTML inside a native window). It opens from the pill's gear, the HUD, the tray menu, and by saying "open settings". It edits `.env` in place, keeps the comments and hides keys until revealed. A "Restart Jarvis" button appears when a change needs one. |
| Cursor | A ghost cursor in a click-through overlay. Your real mouse stays yours. Jarvis moves the real mouse only for clicks it can't do through UI Automation. |
| Show or do | "How do I / where is" starts guide mode: Jarvis points, waits for your click, then gives the next step. "Do / open / make" means Jarvis acts, with the cursor moving ahead of each step. Sending, buying, deleting and posting still need a yes. |
| Screen context | A screenshot is taken at the key press (about 50 ms, kept in memory only). It goes to the image model only when the request needs the screen. |
| Pointing | The UI Automation control list comes first (exact boxes, picked by number, text only, fast). If that list is empty, a screenshot with a labelled grid goes to the image model instead. |
| Out of scope | Starting agents by voice and connecting Gmail or Notion (Jarvis already has Claude Code jobs and `ask_my_accounts`); memory summaries (the Obsidian memory covers it). |

## Phase 1: hotkey, optional wake word, pill

- `jarvis/voice/hotkey.py`: a low-level keyboard hook (`WH_KEYBOARD_LL`) running on its own thread. The callback only puts events on a queue and returns, because Windows removes a hook that is slow to answer. A small state machine turns key events into: start listening, stop and send, lock on, unlock, and stop Jarvis. Keys are never swallowed, so AltGr still works.
- `listener.py`: the wake-word loop runs only when `JARVIS_WAKE_WORD=true`. Otherwise the mic stream opens on a key press or pill click and closes when the answer is finished and the follow-up window ends. Saying "stop" while Jarvis talks works whenever the mic is open, and a tap of the hotkey always works.
- Screenshot at key press: `screen.py` keeps the latest press-time capture in memory, and `look_at_screen` uses it if the request came from that press.
- Pill: an idle state of the HUD window (not a second window). The mic button works now, and the gear and keyboard buttons appear in phases 2 and 7. Tray left-click: talk when idle, Stop when busy.
- New settings: `JARVIS_HOTKEY` (default `right_alt`), `JARVIS_WAKE_WORD` (default `false`), `JARVIS_FOLLOW_UP` (default `true`), `JARVIS_FOLLOW_UP_SECONDS`, `JARVIS_PILL` (default `true`).
- Tests: the hotkey state machine (hold, release, double-tap lock, tap to stop, key repeat while held) as plain unit tests. Live: hold, speak, release; double-tap for a long request; tap to interrupt; wake word off means the mic icon is gone while idle.
- Known limit: the hook does not see keys pressed in an app running as administrator unless Jarvis runs that way too.

## Phase 2: settings window

- `jarvis/settings/`: `schema.py` holds one list of every setting (env name, section, type, choices, default, needs restart). The window, `config.py` and a test that checks `.env.example` all read that list, so a setting cannot be added in one place and forgotten in another.
- Sections: You (name, city, country, timezone; country replaces the hardcoded "India"), Activation, Voice (Play button per voice using `data/voice_samples/`), Hearing, Brain, Cursor, Permissions, Keys and integrations, App (run at login, HUD, reset pill position, open log, open data folder).
- Runs as its own process (`python -m jarvis.settings`), because pywebview needs the main thread and Jarvis's main thread is busy. Saving writes `.env` with `dotenv.set_key`. "Restart Jarvis" quits through the existing Quit path, then starts the login task.
- New tool `open_settings` so "open settings" works by voice.
- Tests: write and read back every setting type, check that comments in `.env` survive, check that `.env.example` matches the schema.

## Phase 3: the pointing cursor

- `jarvis/voice/pointer.py`: a small, always-on-top, click-through window (`WS_EX_TRANSPARENT | WS_EX_LAYERED | WS_EX_NOACTIVATE`), hidden from screenshots like the HUD. It moves itself across the screen. Moving a small window is cheaper than redrawing an overlay that covers both monitors. A cyan pointer and a label bubble fly along a curve in about 250 ms, then fade a second after Jarvis is done. It is aware of each monitor's DPI and covers both monitors.
- `jarvis/tools/uia.py`: reads the front window's visible controls through UI Automation (name, type, box) and numbers them. The list is capped and trimmed so it stays small.
- New tool `point_at(target)`: the brain picks a control number from the list as text. That costs no image-model call. If the list is empty or has no match, the press-time screenshot with a labelled grid goes to the image model. The pointer flies there while Jarvis speaks.
- Credit: the pointing prompt and the idea of screenshot pixel space come from Clicky (MIT). The control-list approach comes from Nūs Companion (Apache-2.0). Any copied text or logic keeps its licence notice in the file header and in `THIRD-PARTY.md`.
- Tests: control-list formatting and trimming, grid to pixel to screen-point conversion on two monitors at different scales, and the curve maths. Live: "where is the save button", "where's the Insert tab".
- Shipped 2026-12-10, with these changes from the plan: the control number is picked by a separate small call to the brain's model inside `point_at` (the list never enters the conversation); the tool lives in `jarvis/tools/pointing.py`; the press of the talk key also warms up UI Automation, because Chromium apps (Brave, Electron) only describe their pages from the second query on; the setting is `JARVIS_POINTER` (Settings > Cursor). Nothing was copied from Clicky or Nus, so there is no `THIRD-PARTY.md`; both are credited in the file headers and the README.

## Phase 4: the cursor shows Jarvis's actions

- New tool `click(target)`: the same control list. First the ghost cursor flies to the target, then the click goes through UI Automation (Invoke, Toggle or Select). If the control cannot be clicked that way, the real mouse clicks it with SendInput and then goes back to where it was. This replaces most slow `desktop` (agent-desktop) clicks.
- `type_text` and `press_keys` show the cursor at the focused field.
- Setting `JARVIS_CURSOR_SHOW_ACTIONS`. The consent rules are unchanged: risky labels (send, buy, pay, delete, post, submit) need a yes, an idea from Nūs's `consent.js`.

- Shipped 2026-12-10: `click(target, confirmed)` in `jarvis/tools/clicking.py`, loaded with the other app-control tools (Permissions > Control apps). It reuses `pointing.find()`. UIA order: focus for text boxes, expand for drop-downs, else press, toggle, select, expand; the real mouse returns to where it was. The consent check also reads the words of the request, so "hit the delete button" asks even for Calculator's backspace (deliberately cautious). `type_text` and `press_keys` fly the cursor to the focused field first. Setting `JARVIS_CURSOR_SHOW_ACTIONS` (Settings > Cursor).

## Phase 5: guide mode

- New tool `guide(goal)`: a loop that reads the controls, picks the next step, points and says one short line. It then waits for your click inside the target (a low-level mouse hook) or for the window to change, and repeats. It stops when the goal is done, after 15 steps, or when you say "stop" or tap the key.
- Routing by wording ("how do I", "where is", "show me") lives in the system prompt.

- Shipped 2026-12-10: `guide(goal)` in `jarvis/tools/guiding.py`, loaded with the pointing cursor (`JARVIS_POINTER`), so no new setting. Each step: read the controls, one call to the brain's model returns JSON (`progress`, `say`, and `control`, `look_for` or `done`), point, speak, wait. Changes from the plan: any click counts as your move, not only a click on the target; a click elsewhere makes the model look again, and when it points at the same thing it stays quiet instead of repeating itself. The mouse hook is on only while waiting for you (never during a model call), and Enter is checked every 30 ms. A step with no click for 120 s ends the guide. Tools speak mid-request through the new `jarvis/narrate.py`. Routing in the prompt: "how do I / walk me through / teach me" = guide; "where is / show me X" = point_at; "do it / open / make" = act. Live: "work out 12 times 3" in Calculator took 5 correct steps, about 1.5 s each; the `progress` field fixed a first run where the model planned 1 × 2 × 3.

## Phase 6: drawing on screen

- The overlay gets three marks: a ring or highlight box, an arrow, and numbered steps. They fade when you click or after 8 seconds. New tool `mark_screen(marks)`.
- Shipped 2026-12-10: `mark_screen(marks)` in `jarvis/tools/marking.py`, each mark `{target, kind: highlight | arrow | step, label?}`, up to 6. Loaded with the pointing cursor (`JARVIS_POINTER`), so no new setting. Targets are found with `pointing.find()` in parallel threads (three marks took ~2.3 s live, one ~1.3 s). Ring or box is chosen by the code, not the model: a control from the list has known edges and gets a box; a spot found by sight gets a ring. Pictures come from `jarvis/voice/marks.py`; `pointer.py` shows them in a second click-through window on its own thread, hidden from screenshots like the cursor. They fade on your next mouse press (guide mode's low-level hook, now `guiding.mouse_clicks()`), after 8 s, or at once on stop. Live in Calculator: steps on 7 and plus plus an arrow to equals appeared over the right buttons, faded at 8.3 s, and a click faded them in 0.3 s.

## Phase 7: typed input

- The pill's keyboard button opens a one-line text box. Enter sends. The reply shows in the HUD caption and is spoken unless `JARVIS_QUIET_WHEN_TYPED=true`.
- Shipped 2026-12-10: the pill is 30 px wider (reactor, gear, keyboard, mic). The box (`indicator.py`) is the only Jarvis window that takes keyboard focus; it opens above the pill (below it if there's no room), is hidden from screenshots, and closes on Enter, Esc, a second click on the button, a click elsewhere, or when a voice request starts. On closing it hands the keyboard back to the window you were in, so "type my email here" acts on that window. Enter puts `("typed", text)` on the listener's queue; `converse(trigger="typed")` answers once, with no voice follow-up, and in on-demand mode never opens the microphone (stop works from the HUD and the hotkey). Quiet mode uses `audio.CaptionSpeaker`: each sentence is split into pieces that fit the caption (measured in pixels with its font) and each is held for its reading time (1 s + 0.27 s a word), with no chimes. Setting `JARVIS_QUIET_WHEN_TYPED` (Settings > Voice). Live: Enter delivered the text, Esc discarded it, focus returned to Calculator, and a real quiet reply showed as six caption pieces.

## Credits

- Clicky by Farza, https://github.com/farzaa/clicky, MIT.
- Nūs Companion by Pranav Desu, https://github.com/potlakai/nus-companion, Apache-2.0. "Nūs" and "Knot" are trademarks and are not used in Jarvis.
- Hex by Christopher Langton, MIT (the HUD waveform, already credited in `indicator.py`).

## After the roadmap: Amber hand redesign

Shipped 2026-12-10, after phase 7, on the owner's feedback.

- One colour rule for every surface (`jarvis/voice/style.py`): your voice is white, everything Jarvis does is amber, surfaces are dark ink, red only for errors. The cursor, marks, tray and settings window moved from cyan to amber.
- The HUD keeps the braided dot scope from Hex, in a 536 px ink capsule with up to two lines of text and a round Stop button. Only the dot field is redrawn each frame (about 1 ms).
- The pill is grip, gear, keyboard and mic; the right-click menu is gone. The typed box is a rounded capsule with a send button that lights up once there is text.
- An original app icon (`style.mark`, a six-arc dial) is shared by the tray, the typed box and the settings window, including its taskbar button.

## After the Amber hand: Skydive parity and the Reactor redesign (2026-12-16)

OpenAI announced Skydive on 2026-12-14 (voice and text control of the computer, live screen video, audio streamed straight into the model, "user inputs over agent inputs"). This pass closes the gaps that fit Jarvis's design without changing its brain:

- Reactor design: the owner chose a film-style AI HUD look over Amber hand. Cyan `ACCENT`, cut-corner plates, a ring "reactor" in place of the dot scope, Bahnschrift, a four-corner reticle cursor. All colours still live in `jarvis/voice/style.py`, now named by role.
- Live transcription while the talk key is held (`listener._LiveTranscript`): your words appear on the HUD as you speak, and a pause before letting go makes the transcript ready about 0.4 s sooner.
- You take over (`jarvis/voice/takeover.py`): between Jarvis's clicks and keystrokes, your own mouse or keyboard stops it. Esc twice stops Jarvis whenever it is busy.
- Left for the owner to decide: a speech-to-speech realtime model, the only change that gets near Skydive's speed, at a per-minute cost and at the price of the local voice.
