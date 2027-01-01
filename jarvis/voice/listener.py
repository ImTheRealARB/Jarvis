"""
listener.py: Jarvis's ears. Push-to-talk, the notch, and the optional wake word.

Three ways to start Jarvis (each can be switched off in .env):
  - HOTKEY (hotkey.py): hold the key, talk, let go. Double-tap = hands-free
    until you tap again. A tap while Jarvis is busy = Stop.
  - NOTCH / TRAY: click the notch (or the tray icon): a chime, then
    Jarvis listens until you stop talking.
  - WAKE WORD (JARVIS_WAKE_WORD=true): say "Jarvis, ...". The mic then stays
    open all the time. With it off, the mic is only open while Jarvis is in
    a conversation, and closed when idle.

The pipeline, step by step:
  1. WAKE WORD   (only with JARVIS_WAKE_WORD=true) Two detectors run on the mic all the time, locally
                 (nothing leaves your laptop at this stage):
                 - openWakeWord, a tiny model trained on "Hey Jarvis".
                   It does NOT fire on a plain "Jarvis" (we measured a
                   score of 0.19 where it needs 0.5).
                 - Whisper check: every speech burst (>=2 voiced chunks) is
                   transcribed (~0.1 s on the GPU) and counts as a wake
                   if it STARTS with "Jarvis" (or "hey/ok Jarvis").
                 So "Jarvis, what time is it?" works in one breath: the
                 command after the name is answered straight away.
  2. RECORD      if you only said the name: a chime, then we record until
                 you stop talking. Silero VAD ("voice activity detection",
                 a tiny model that tells speech from silence) decides when
                 you've finished.
  3. TRANSCRIBE  faster-whisper turns the recording into text, locally,
                 on your GPU (or CPU), primed with your name and city.
  4. THINK       brain.ask() sends the text to DeepSeek and runs tools.
  5. SPEAK       audio.speak() reads the answer out.
  6. FOLLOW-UP   for a few seconds after answering, Jarvis keeps listening
                 without the key or the wake word, so you can just keep
                 talking (JARVIS_FOLLOW_UP). Pressing the key during it
                 switches to push-to-talk; a short tap ends the conversation.

Mic audio is 16,000 samples per second, 16-bit, mono: the format both
openWakeWord and Whisper expect. We read it in chunks of 1,280 samples
(80 milliseconds), the chunk size openWakeWord is built for.
"""

import importlib.machinery
import importlib.util
import queue
import re
import threading
import time
import uuid
from pathlib import Path

import numpy as np
import sounddevice as sd
import urllib3

from jarvis import approval, brain, config, decide, history, instant, llm, net, privacy, stop, timing, words
from jarvis.tools import eyes, info, laptop, screen, uia
from jarvis.voice import audio, hotkey, indicator, pointer, trouble, whisper

# converse()'s trigger names as the timing log shows them ("start" reads oddly there).
_TRIGGER_NAMES = {"start": "key"}

RATE = 16000
CHUNK = 1280  # 80 ms

# How long to wait for you to START talking after the chime / after a reply.
START_TIMEOUT_AFTER_WAKE = 5.0
# Push-to-talk: keep recording this long after the key is released (AUDIT.md M3).
PTT_TAIL_SECONDS = 0.2
# Live transcription while the push-to-talk key is held (see _LiveTranscript).
LIVE_QUIET_CHUNKS = 4      # 0.32 s of silence after your last word: a pause (and lets a pass stand)
LIVE_TALKING_CHUNKS = 24   # 1.9 s of new speech with no pause: a pass anyway, so captions keep flowing
LIVE_MAX_CHUNKS = 375      # 30 s: past this, a pass costs too much; only the final pass runs
VOICED = 0.2               # speech-detector score that counts as talking (low, so it errs towards a fresh pass)
START_TIMEOUT_FOLLOW_UP = config.FOLLOW_UP_SECONDS
# How much silence means "you've finished the sentence" (from config, default 0.65 s).
END_SILENCE_SECONDS = config.END_SILENCE_SECONDS
MAX_UTTERANCE_SECONDS = 20.0
# Push-to-talk: the longest a held or hands-free (double-tap) recording may run.
MAX_HELD_SECONDS = 60.0
MAX_LOCKED_SECONDS = 180.0
# A conversation within this many seconds of the last one keeps its memory.
SESSION_GAP_SECONDS = 180

# Shared name variants Whisper occasionally emits for "Jarvis" in Indian English.
_NAME = r"(?:jarvis|jarvas|jervis|javis|jarvish|jarves|jarviss|garvis)"

# A wake = what you said STARTS with the name, optionally after hey/ok/hi.
# Group 1 is whatever you said after the name (the command, maybe empty).
_WAKE_PHRASE = re.compile(
    rf"^\W*(?:(?:hey|hi|ok|okay|yo|hello)\W+)?{_NAME}\b[\s,.!?]*(.*)$",
    re.IGNORECASE | re.DOTALL,
)

# --- "stop" while Jarvis is busy ---------------------------------------------
_STOP_WORD = r"(?:stop|cancel|enough|quiet|shut up|never ?mind|hold on)"
_STOP_ALONE = re.compile(
    rf"^\W*(?:(?:hey|ok|okay)\W+)?(?:{_NAME}\W+)?(?:be\W+)?{_STOP_WORD}"
    rf"(?:\W+(?:{_STOP_WORD}|it|that|now|please|{_NAME}))*\W*$",
    re.IGNORECASE,
)
_STOP_CALLED = re.compile(rf"\b{_NAME}\W+(?:be\W+)?{_STOP_WORD}\b", re.IGNORECASE)
STOP_COMMAND_SECONDS = 3.0  # a clean stop command is shorter than this
STOP_WINDOW_SECONDS = 2.5  # during a long burst: check this much of the latest audio...
STOP_CHECK_EVERY = 1.0  # ...this often

# Whisper "hears" these in near-silence or under a playing video: it learned
# them from millions of YouTube subtitles. An utterance made ONLY of these
# phrases (in any order, joined by "and", any punctuation) is dropped. On
# 2026-12-16 "Thank you for watching and see you next time." got through the
# old exact-match list and Jarvis answered a sentence nobody said.
_WHISPER_JUNK_PHRASES = (
    "thank you so much for watching", "thank you for watching", "thanks for watching",
    "see you in the next video", "see you next time", "see you soon",
    "please subscribe", "like and subscribe", "dont forget to subscribe", "subscribe to my channel",
    "subtitles by the amara org community", "thank you very much", "thank you", "thanks",
    "bye bye", "bye", "you",
)
_JUNK_GLUE = {"and", "so", "okay", "ok", "oh", "um", "uh"}


def is_whisper_junk(text: str) -> bool:
    """True when `text` is nothing but phrases Whisper makes up (see above)."""
    words = re.sub(r"[^a-z ]+", " ", text.lower().replace("'", "")).split()
    rest = " " + " ".join(words) + " "
    for phrase in _WHISPER_JUNK_PHRASES:  # longest first, so "thank you" can't split a longer one
        rest = rest.replace(f" {phrase} ", " ")
        rest = rest.replace(f" {phrase} ", " ")  # twice: "bye bye bye" overlaps itself
    return all(w in _JUNK_GLUE for w in rest.split())

# Words Whisper should expect (no extra time, fewer mistakes): apps and sites
# you name often, written the way they are spelled. Your own name is NOT here
# on purpose (2026-12-19): nobody asks their assistant to open themselves, and
# expecting it turned a similar name, "Niket", into yours.
_INITIAL_PROMPT = (
    f"Jarvis, {config.CITY}, Nifty, Sensex, GridCraft, Brave, Instagram Reels, YouTube Shorts, Spotify, "
    "WhatsApp, LinkedIn, Lichess, Excalidraw, Gmail, Google Docs, GitHub, Claude, ChatGPT, Figma, Substack."
)


def _expected_words() -> str:
    """The list above plus the words you taught Jarvis (jarvis/words.py), read fresh so a new one works at once."""
    try:
        taught = words.load()
    except (OSError, RuntimeError) as e:  # said, but a damaged file must not make Jarvis deaf
        print(f"[voice] your taught words are NOT in use: {e}")
        taught = []
    # Yours go last: if the text is ever too long, Whisper drops its start.
    return f"{_INITIAL_PROMPT[:-1]}, {', '.join(taught)}." if taught else _INITIAL_PROMPT

# Global mic pause toggle (controlled from the system tray menu).
_paused = threading.Event()


def set_paused(paused: bool) -> None:
    """Pause or resume microphone wake-word listening."""
    if paused:
        _paused.set()
        indicator.mic_rms = 0.0
        print("[voice] microphone paused")
    else:
        _paused.clear()
        print("[voice] microphone resumed")


def is_paused() -> bool:
    """True while the microphone is paused from the tray."""
    return _paused.is_set()



class _LiveTranscript:
    """
    Background Whisper passes while the push-to-talk key is held (2026-12-16).

    What it buys, measured on this laptop's GPU: Whisper takes about 0.27 s
    for a 2 s clip and 0.49 s for 8 s, and most of that is a fixed cost
    (Whisper pads every clip to 30 s), so a pass on just the last few words
    would not be much faster than one on the whole clip. Instead:
      1. Each time you pause (0.32 s with no speech), one pass runs on
         everything so far, in the background, unless the newest pass already
         heard all of it. Its words go on the HUD as you speak (live captions).
         If you talk 1.9 s without a pause, a pass runs anyway, for the captions.
         Why in pauses: the GPU runs one pass at a time, so a pass still
         running when you let go mid-word would make the release wait for it.
      2. On release, if the newest pass heard your last word AND the pause
         after it (`covers_everything`), that pass is the transcript, and the
         release skips Whisper altogether.
      3. Otherwise (you talked up to the release, or a pass was not done)
         one final pass runs on the whole clip. It starts at the first quiet
         block after the release instead of waiting for the end of the 0.2 s
         tail (2026-12-25). If you do say something more in the tail, that
         pass is thrown away and a new one runs on everything.
    A wrong reuse would drop your last words, so the rule leans towards a
    fresh pass: a low speech score (VOICED) counts as talking, and the tail
    after the release is checked too.
    """

    def __init__(self, transcribe, show) -> None:
        self._transcribe = transcribe   # Listener._transcribe
        self._show = show               # puts a partial transcript on the HUD
        self._thread: threading.Thread | None = None
        self._started = 0               # chunks the newest pass was given
        self.result: tuple[str | None, int] = (None, 0)  # (text, chunks it heard) of the newest finished pass
        self.last_voiced = -1           # index of the newest chunk that sounded like speech
        self._released = False          # the key is up: only the 0.2 s tail is still coming
        self._closed = False            # the recording is over: show nothing more
        self._show_lock = threading.Lock()  # see close()

    def close(self) -> None:
        """
        The recording is over (sent, cancelled or failed). A Whisper pass can't
        be interrupted, so one may still be running, but from here on its words
        are thrown away. Before, they appeared on the idle HUD a moment after
        you cancelled (AUDIT-2026-12-17 M3).

        The lock closes a small gap: without it the pass could check _closed,
        then we close and clear the HUD, then the pass shows its words anyway.
        No lock is needed around Whisper itself: the model has one worker, so
        a pass from the next press waits its turn on the GPU.
        """
        with self._show_lock:
            self._closed = True

    def covers_everything(self, heard: int) -> bool:
        """Did a pass that heard `heard` chunks hear your last word and the pause after it?"""
        # While you hold the key a short silence may be a gap inside a sentence,
        # so a pause has to be 4 blocks. With the key up you are done: one will do.
        quiet = 1 if self._released else LIVE_QUIET_CHUNKS
        return self.last_voiced >= 0 and heard >= self.last_voiced + 1 + quiet

    def settled(self, chunks: list) -> bool:
        """Were you already quiet for a full pause? Then no word can still be on its way."""
        return self.last_voiced >= 0 and len(chunks) - 1 - self.last_voiced >= LIVE_QUIET_CHUNKS

    def heard(self, chunks: list, voiced: bool, released: bool = False) -> None:
        """
        Call after each new chunk. Starts a background pass when one is due and none is running.
        released: this chunk came after the key went up (the tail).
        """
        self._released = released
        if voiced:
            self.last_voiced = len(chunks) - 1
        busy = self._thread is not None and self._thread.is_alive()
        if self.last_voiced < 0:
            return  # nothing said yet: nothing to transcribe
        if released:
            due = not voiced and not self.covers_everything(self._started)
        elif self.settled(chunks):
            due = not self.covers_everything(self._started)  # the newest pass (even a running one) lacks words
        else:
            due = voiced and len(chunks) - self._started >= LIVE_TALKING_CHUNKS
        if due and not busy and len(chunks) <= LIVE_MAX_CHUNKS:
            snapshot = list(chunks)  # a copy: the recording keeps growing while the pass runs
            self._started = len(snapshot)
            self._thread = threading.Thread(target=self._pass, args=(snapshot,), daemon=True, name="live-transcript")
            self._thread.start()

    def wake_gpu(self, warm) -> None:
        """
        Run `warm` (one tiny Whisper pass on silence) in the background, now.

        Called the moment the talk key goes down. After ~12 s idle the GPU
        drops to its power-saving clocks and the first real pass takes about
        twice as long (0.40 s vs 0.19 s for a 2 s command, measured
        2026-12-16). This pass makes the GPU speed back up while you talk.

        It runs as a pass of this class (self._thread), so the rule above
        still holds: one pass at a time. A live pass that falls due while it
        runs simply starts on the next chunk, and final() waits for it.
        It never sets self.result, so it can't be mistaken for your words.
        """
        def run() -> None:
            try:
                warm()
            except Exception as e:
                # Only a speed-up: if Whisper is really broken, the real pass
                # on release raises and says so. Logged, not hidden.
                print(f"[voice] GPU wake-up pass failed: {e!r}")

        self._thread = threading.Thread(target=run, daemon=True, name="whisper-wake")
        self._thread.start()

    def _pass(self, snapshot: list) -> None:
        try:
            text = self._transcribe(snapshot)
        except Exception as e:
            # Only a preview: the final pass on release still runs and raises
            # if Whisper is really broken, so this one just says so and stops.
            print(f"[voice] live transcript pass failed: {e!r}")
            return
        self.result = (text, len(snapshot))
        if text:
            with self._show_lock:
                if not self._closed:
                    self._show(text)

    def final(self, chunks: list) -> tuple[str | None, bool]:
        """(the transcript of the whole recording, was a background pass reused?)."""
        if self._thread is not None:
            self._thread.join()  # a pass still running might be the one that has every word
        text, heard = self.result
        if text and self.covers_everything(heard):
            return text, True
        return self._transcribe(chunks), False


def _timed(fn) -> float:
    """Run fn() and return how many seconds it took (for the startup timing line)."""
    started = time.monotonic()
    fn()
    return time.monotonic() - started


def _load_vad_class():
    """
    The Silero speech detector (VAD: voice activity detection) class from
    openWakeWord, loaded WITHOUT the rest of the openWakeWord package.

    Why: `from openwakeword.vad import VAD` first runs the package's
    __init__.py, which imports its verifier-training code and with it
    scikit-learn and SciPy: about 1,670 modules and 1.2 s (more on a cold
    start), every start, for code Jarvis never uses. vad.py itself needs
    only onnxruntime and numpy, so we run that one file directly (measured
    0.04 s). If a future openWakeWord moves vad.py, this fails loudly at
    startup instead of silently.
    """
    spec = importlib.machinery.PathFinder.find_spec("openwakeword")
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError("openwakeword is not installed (pip install -r requirements.txt)")
    path = Path(spec.submodule_search_locations[0]) / "vad.py"
    if not path.exists():
        raise RuntimeError(f"openwakeword has no vad.py at {path}; the speech detector moved in this version")
    file_spec = importlib.util.spec_from_file_location("_jarvis_openwakeword_vad", path)
    module = importlib.util.module_from_spec(file_spec)
    file_spec.loader.exec_module(module)
    return module.VAD


class Listener:
    # Seconds of quiet before the last recording ended (timing log, "end_wait").
    end_wait: float | None = None

    ignored = False  # the last request was talk meant for someone else (see _respond_and_finish)

    def __init__(self) -> None:
        self.wake = None
        if config.WAKE_WORD:
            # Only the wake word needs the full openWakeWord package (and its
            # scikit-learn import), so only then is it loaded.
            import openwakeword
            from openwakeword.model import Model

            print("[voice] loading wake word model (hey_jarvis)...")
            openwakeword.utils.download_models(["hey_jarvis"])  # no-op once downloaded
            self.wake = Model(wakeword_models=["hey_jarvis"], inference_framework="onnx")
        self.vad = _load_vad_class()()
        # What the hotkey and the notch ask for: "start", "send", "cancel",
        # "lock" (from hotkey.py) and "click" (notch / tray icon).
        self.events: queue.Queue = queue.Queue()
        # True while Jarvis thinks or talks: then the hotkey and a click mean Stop.
        self._busy = False

        # Whisper must be loaded before "ready": nothing works without it.
        # The voice (Kokoro, ~4 s) is only needed once Jarvis answers out loud,
        # which is seconds after you first press a key (you talk, the model
        # thinks), so it loads in a helper thread AFTER Whisper and never
        # delays "ready". With spoken replies off (the default) it is not
        # loaded at all: less GPU memory.
        # A broken voice model is still loud: the helper logs the error, and
        # the first spoken answer raises the same error (audio._get_kokoro).
        # main.py started loading it at launch (jarvis/voice/whisper.py).
        # Jarvis does NOT wait for it here any more (2026-12-19): loading it
        # took 4-42 s (reading ~1 GB of model and GPU libraries from disk when
        # RAM is full), and nothing else needs it. So "ready" comes as soon as
        # the mic is open: you can press and talk at once, your audio is kept,
        # and the words are written down the moment Whisper is there
        # (_speech_model). The start no longer waits for it to be ready.
        self.whisper = None  # the model, once loaded (tests put a fake here)
        if config.VOICE_REPLIES:
            threading.Thread(target=self._load_voice, daemon=True, name="voice-load").start()

        # Bounded queue (~20 s max audio) prevents unbounded RAM growth if the
        # consumer ever pauses temporarily.
        self.frames: queue.Queue = queue.Queue(maxsize=250)
        self.session_id = str(uuid.uuid4())
        self.last_talk = 0.0
        self.heard_at = 0.0  # monotonic timestamp when user stopped talking
        # Jarvis's last reply, for the follow-up check (decide.py): "what's the
        # weather" -> "24 degrees" makes "and tomorrow?" clearly for Jarvis.
        self.last_reply = ""
        # Set when the follow-up check said the speech wasn't for Jarvis:
        # the conversation then ends quietly.
        self.ignored = False
        # When the talk key last came up (push-to-talk), or None when the
        # recording ended another way. The timing log measures from it.
        self.released_at: float | None = None
        self._last_frame_at = time.monotonic()  # detects sleep/resume or unplugged mics

    @staticmethod
    def _load_voice() -> None:
        """Load the voice model in the background (see __init__ for why)."""
        try:
            print(f"[timing] voice model loaded in the background in {_timed(audio.warm_up):.1f}s")
        except Exception as e:
            print(f"[voice] VOICE MODEL FAILED TO LOAD, spoken replies will fail: {e}")

    # --- microphone ------------------------------------------------------
    def _on_audio(self, indata, frame_count, time_info, status) -> None:
        # sounddevice calls this from its own real-time audio thread.
        self._last_frame_at = time.monotonic()
        if _paused.is_set():
            indicator.mic_rms = 0.0
            return
        chunk = indata[:, 0].copy()
        if self.frames.full():
            try:
                self.frames.get_nowait()  # drop oldest chunk to keep newest audio
            except queue.Empty:
                pass
        try:
            self.frames.put_nowait(chunk)
        except queue.Full:
            pass
        # Loudness for the on-screen waveform (it adapts to your mic itself).
        indicator.mic_rms = float(np.sqrt(np.mean((chunk / 32768.0) ** 2)))

    def _drain(self) -> None:
        """Throw away queued audio safely without racy .empty() checks."""
        while True:
            try:
                self.frames.get_nowait()
            except queue.Empty:
                break

    def _mic_device(self):
        if not config.MIC_DEVICE:
            return None  # Windows default microphone
        for i, d in enumerate(sd.query_devices()):
            if config.MIC_DEVICE.lower() in d["name"].lower() and d["max_input_channels"] > 0:
                return i
        # RuntimeError, not SystemExit: SystemExit is not an Exception, so the
        # recovery code in _run_on_demand / _run_with_wake_word (which catches
        # RuntimeError, re-scans the devices and tries again) never saw it, and
        # unplugging the named mic ended Jarvis (AUDIT-2026-12-17 M11). Now it
        # is logged, you hear the error chime, and plugging it back in works.
        raise RuntimeError(f"No microphone matching JARVIS_MIC_DEVICE='{config.MIC_DEVICE}'.")

    def _mic_stream(self) -> sd.InputStream:
        """The microphone as a stream that feeds self.frames (use it in a `with`)."""
        return sd.InputStream(
            samplerate=RATE,
            channels=1,
            dtype="int16",
            blocksize=CHUNK,
            device=self._mic_device(),
            callback=self._on_audio,
        )

    def _next_frame(self, timeout: float):
        """The next mic chunk, or None after `timeout`. Raises if the mic went silent."""
        try:
            return self.frames.get(timeout=timeout)
        except queue.Empty:
            if time.monotonic() - self._last_frame_at > 5.0:
                raise RuntimeError("microphone stream stalled (no audio for 5 s)")
            return None

    # --- the hotkey, the notch and the tray icon ----------------------------
    def is_busy(self) -> bool:
        """True while Jarvis is thinking or talking (hotkey.py asks this)."""
        return self._busy

    def request_talk(self) -> None:
        """The notch or the tray icon was clicked: Stop if busy, else listen."""
        if self._busy:
            stop.stop_everything()
        elif indicator.get_state() == "idle":
            self.events.put("click")
        # Already listening (a conversation is open): the click changes nothing.

    def request_from_outside(self, text: str) -> str:
        """
        A request from another program (remote.py). "" = taken, else why not.

        Never a yes: a program could otherwise ask for something risky and then
        approve it itself. Refused by the words (the very rule that would grant
        it, approval.is_yes), not only by "is a question open?": two messages
        sent quickly after each other would slip past that, because the second
        is queued before the first has raised its question.
        """
        if approval.is_yes(text) or approval.waiting() is not None:
            return "Only you can answer Jarvis's question: say it, or press Yes or No."
        if self._busy:
            return "Jarvis is busy. Try again when it has finished."
        self.request_typed(text)
        return ""

    def request_typed(self, text: str) -> None:
        """
        Enter was pressed in the overlay's text box, or one of its Yes, No and
        Try again buttons. While Jarvis is thinking or speaking the text is
        dropped (and logged) rather than answered out of turn. While it is only
        LISTENING the text is kept: both recording loops look for it, and the
        Yes and No buttons are pressed at exactly that moment.
        """
        if self._busy:
            print(f"[voice] typed request ignored, Jarvis is busy: {text!r}")
            return
        # A tuple, so it can't be mistaken for the hotkey's "start"/"send" strings.
        self.events.put(("typed", text))

    @staticmethod
    def _open_typing() -> None:
        """The type key was tapped: show the typing box, and get the slow parts done while you type."""
        llm.preconnect()
        # Wakes up the window you were in: the first read of a window is the slow
        # one (254 ms, then ~75 ms, measured on 150 controls). Done on Enter,
        # the request had to wait for it.
        uia.warm_up()
        indicator.request_typing()

    def _next_event(self) -> str | None:
        """The next hotkey/notch event, or None if there is none right now."""
        try:
            return self.events.get_nowait()
        except queue.Empty:
            return None

    def _grab_screen(self, warm_up: bool = True) -> None:
        """
        Remember the screen as it is when you press (look_at_screen uses it).
        warm_up=False: the caller reads the window itself right away, and reads
        run one after the other, so a warm-up first would only delay that one.
        """
        def grab() -> None:
            try:
                screen.capture_at_press()
            except Exception as e:  # a failed grab must not block listening
                print(f"[voice] screen capture at press failed: {e}")
        threading.Thread(target=grab, daemon=True, name="press-capture").start()
        if config.POINTER and warm_up:
            # Wakes up Chromium apps' accessibility now, so point_at can read
            # their pages a few seconds later (see tools/uia.py).
            uia.warm_up()

    # --- recording and transcription -------------------------------------
    def record_utterance(self, start_timeout: float, keep_queued: bool = False, watch_key: bool = False) -> str | None:
        """
        Record one spoken sentence and return it as text (None = silence).

        keep_queued=False throws away audio that arrived before now: after
        Jarvis speaks, that audio is Jarvis's own voice. keep_queued=True
        keeps it: right after the wake chime it holds the start of your
        command.

        watch_key=True (every time in a conversation): if you press the hotkey
        before speaking, switch to push-to-talk (a short tap ends it). If a
        typed request is waiting, the window ends (None) and the request goes
        back in the queue, so the main loop answers it next, as a typed one.
        """
        if not keep_queued:
            self._drain()
        self.vad.reset_states()
        # Whisper runs while you pause, not after: the recording only ends
        # after END_SILENCE_SECONDS (0.65 s) of quiet, and a pass takes ~0.25 s,
        # so the words are usually ready the moment it ends (2026-12-19; the
        # talk key already worked this way).
        live = _LiveTranscript(self._transcribe, indicator.set_caption)
        try:
            return self._record_until_quiet(start_timeout, watch_key, live)
        finally:
            live.close()

    def _record_until_quiet(self, start_timeout: float, watch_key: bool, live: _LiveTranscript) -> str | None:
        """record_utterance's loop."""
        chunks, started, silent_for, waited = [], False, 0.0, 0.0
        indicator.set_deadline(start_timeout)  # the notch's ring shows how long you have to start
        while True:
            if watch_key and not started:
                event = self._next_event()
                if event == "start":
                    return self._record_held()
                if isinstance(event, tuple):  # ("typed", text): was thrown away here (AUDIT M12)
                    self.events.put(event)
                    return None
            chunk = self._next_frame(timeout=0.1 if watch_key else 2.0)
            if chunk is None:
                if watch_key:
                    waited += 0.1
                    if waited > start_timeout:
                        return None
                    continue
                return None
            seconds = len(chunk) / RATE
            speech = self.vad.predict(chunk)
            is_speech = speech > 0.35
            if not started:
                waited += seconds
                chunks = (chunks + [chunk])[-4:]  # keep ~0.3 s before speech starts
                if is_speech:
                    started = True
                    indicator.set_deadline(None)  # you're talking: no more countdown
                elif waited > start_timeout:
                    return None
                continue
            chunks.append(chunk)
            live.heard(chunks, speech > VOICED)
            was_quiet, silent_for = silent_for > 0.3, 0.0 if is_speech else silent_for + seconds
            if silent_for > 0.3 and not was_quiet:
                eyes.prefetch()  # you may be done: read the window now, so the brain needn't wait for it
            # A fixed phrase ("volume up") is complete as it is. Once a live pass
            # has heard all of it and you are quiet, there is nothing to wait for.
            if silent_for > 0.3 and live.result[0] and live.covers_everything(live.result[1]) \
                    and instant.is_whole(live.result[0]):
                break
            if silent_for > END_SILENCE_SECONDS or len(chunks) * seconds > MAX_UTTERANCE_SECONDS:
                break
        self.heard_at = time.monotonic()  # you just stopped talking (timing log)
        self.end_wait = silent_for  # ...or, exactly, this long ago (timing log)
        return live.final(chunks)[0]

    @staticmethod
    def _show_words(text: str) -> None:
        """Your words so far go on the display. A question about the weather is looked up while you finish asking it."""
        indicator.set_caption(text)
        if "weather" in text.lower():
            info.prefetch_weather()  # answers from its memory when it has a fresh one

    def _record_held(self, dictating: bool = False) -> str | None:
        """
        Push-to-talk recording: record until the key says "send" (released,
        or tapped when hands-free) or "cancel" (a lone short tap).
        Returns the text, or None if cancelled or nothing was said.
        dictating: the words are to be typed (_dictate), not answered.
        """
        indicator.set_state("listening")
        indicator.set_status("Dictating" if dictating else "Listening")
        indicator.set_caption("")
        chunks: list = []
        while True:  # keep ~0.3 s of audio from just before the press
            try:
                chunks = (chunks + [self.frames.get_nowait()])[-4:]
            except queue.Empty:
                break
        self.vad.reset_states()
        live = _LiveTranscript(self._transcribe, indicator.set_caption if dictating else self._show_words)
        live.wake_gpu(lambda: whisper.warm(self._speech_model(show=False)))  # GPU back to full speed while you talk
        typed: list[tuple] = []
        try:
            return self._record_until_released(chunks, live, typed)
        finally:  # however it ended: sent, cancelled, or the microphone failed
            live.close()
            # Enter in the typing box just before the key went down: answered
            # after this recording. It used to be thrown away (AUDIT M12).
            for event in typed:
                self.events.put(event)

    def _record_until_released(self, chunks: list, live: _LiveTranscript, typed: list[tuple]) -> str | None:
        """The recording loop of _record_held. Typed requests it meets go in `typed`."""
        locked, started = False, time.monotonic()
        released_at = None
        self.end_wait = None  # set at the release (stays None if the time limit ends the recording)
        while True:
            event = self._next_event()
            if event == "lock":
                locked = True
                indicator.set_status(f"Hands-free. Tap {hotkey.key_label(config.HOTKEY)} to send")
            elif event == "send":
                released_at = time.monotonic()
                # Timing log: how long you were quiet before letting go.
                if live.last_voiced >= 0:
                    self.end_wait = (len(chunks) - 1 - live.last_voiced) * CHUNK / RATE
                eyes.prefetch()  # the window in front, read while Whisper finishes (tools/eyes.py)
                # Keep listening a moment after the key comes up. People let go
                # as they finish the last word, and the mic's newest ~80 ms
                # block is not delivered yet, so stopping at once could clip it.
                tail_end = released_at + PTT_TAIL_SECONDS
                was_quiet = live.settled(chunks)  # you had finished before you let go
                while (left := tail_end - time.monotonic()) > 0:
                    try:
                        chunk = self.frames.get(timeout=left)
                    except queue.Empty:
                        break
                    chunks.append(chunk)
                    # Still checked for speech: a word in the tail means the
                    # last background pass missed it, so a fresh pass runs.
                    voiced = self.vad.predict(chunk) > VOICED
                    live.heard(chunks, voiced, released=True)
                    if was_quiet and not voiced:
                        break  # the block that was being recorded at the release is quiet too: nothing to wait for
                break
            elif event == "cancel":
                print("[voice] push-to-talk: short tap, nothing sent")
                return None
            elif isinstance(event, tuple):  # ("typed", text)
                typed.append(event)
            # A short wait: the key coming up is only noticed between two waits
            # (it was 0.05 s, so on average 25 ms of every request).
            chunk = self._next_frame(timeout=0.01)
            if chunk is not None:
                chunks.append(chunk)
                live.heard(chunks, self.vad.predict(chunk) > VOICED)
            limit = MAX_LOCKED_SECONDS if locked else MAX_HELD_SECONDS
            if time.monotonic() - started > limit:
                print(f"[voice] push-to-talk: {limit:.0f} s limit reached, sending")
                break
        self.heard_at = time.monotonic()
        self.released_at = released_at  # None if the time limit ended it (then heard_at is used)
        if not chunks:
            return None
        text, reused = live.final(chunks)
        if released_at is not None:
            how = "the live pass already had it" if reused else "a final Whisper pass"
            print(f"[timing] transcript {time.monotonic() - released_at:.2f}s after release ({how})")
        return text

    def _speech_model(self, show: bool = True):
        """
        Whisper, waiting for it if Jarvis started moments ago (see __init__).
        show: say on the notch why the words take a moment (the wake-up pass,
        which runs while you talk, doesn't).
        """
        if self.whisper is None:
            if not whisper.ready():
                if show:
                    indicator.set_status("Loading speech...")
                print("[voice] you spoke before Whisper finished loading: waiting for it")
            waited = _timed(lambda: setattr(self, "whisper", whisper.get()))
            if waited > 0.05:
                print(f"[timing] waited {waited:.1f}s for Whisper to finish loading")
        return self.whisper

    # --- dictation ---------------------------------------------------------
    def _dictate(self) -> None:
        """
        The type key is held: what you say is typed into the window you are in,
        word for word. No model sees it. The microphone is open (the caller
        opened it). The keys go out through desktop.type_text's own path, so a
        password box and JARVIS_DRY_RUN work as they do there.
        """
        indicator.set_reply("")
        with laptop.ducked_volume():
            text = self._record_held(dictating=True)
        if not text:
            return
        # Never a line break: in a chat box Enter sends the message.
        text = " ".join(text.split())
        from jarvis.tools import desktop  # loaded by now: brain.py imports it when laptop control is on

        if desktop.is_password_box():
            indicator.set_notice("That's a password box", "Dictation doesn't type into those.", bad=False)
            return
        if not desktop.typing_lands():
            # Nothing there takes text: a video, a page you are only reading.
            # The words were meant for Jarvis then (2026-12-30: "slow down" said
            # to Reels with this key was typed into the page and lost).
            print("[voice] dictation with no text field in front: answering it instead")
            self.converse(text, trigger="typed")
            return
        # The space at the end lets you go on with the next sentence straight away.
        result = desktop.type_text(text + " ")
        print(f"[voice] dictated {len(text)} characters")  # the words themselves stay out of the log
        if not result.startswith("Typed "):
            indicator.set_notice("Nothing was typed", result, bad=False)

    def _transcribe(
        self,
        chunks: list,
        hotwords: str | None = None,
        beam_size: int | None = None,
        use_prompt: bool = True,
    ) -> str | None:
        """Turn recorded chunks into text (None = nothing worth answering)."""
        samples = np.concatenate(chunks).astype(np.float32) / 32768.0
        beam = beam_size if beam_size is not None else (5 if config.WHISPER_DEVICE == "cuda" else 1)
        # Callers already gate audio with Silero VAD; disabling faster-whisper's
        # second vad_filter (which drops clips <250 ms) stops fast 'Jarvis' wakes
        # from being silently discarded.
        kwargs = {"language": "en", "beam_size": beam, "vad_filter": False, "hotwords": hotwords}
        if use_prompt:
            kwargs["initial_prompt"] = _expected_words()
        segments, _ = self._speech_model().transcribe(samples, **kwargs)
        text = " ".join(s.text for s in segments).strip()
        if len(text) < 2 or is_whisper_junk(text):
            if text:
                print(f"[voice] ignored a phrase Whisper makes up: {text!r}")
            return None
        return text

    # --- one conversation ------------------------------------------------
    def _wake_webhook(self) -> None:
        # Through the shared pool (jarvis/net.py), not `requests`, which loaded
        # ~77 modules at startup just for this call (AUDIT-2026-12-17 M5).
        # An error status (404, 500) is now logged too; requests ignored it.
        try:
            net.get(config.WAKE_WEBHOOK, timeout=5)
        except (urllib3.exceptions.HTTPError, net.HTTPStatusError) as e:
            print(f"[voice] wake webhook failed: {e}")

    def _answer(self, text: str, speaker, clock: timing.Clock, gate=None) -> str:
        """Ask the brain, speaking sentence by sentence; log how long it took."""
        first: list[float] = []

        def say(sentence: str) -> None:
            if not first:
                first.append(time.monotonic())
            speaker.say(sentence)

        spoken = isinstance(speaker, audio.SentenceSpeaker)
        if hasattr(speaker, "partial"):  # a text reply (audio.TextReply), not the spoken one
            say.partial = speaker.partial  # words on screen as the model writes them
        # Was this your answer to a question another program is waiting on
        # (the MCP server, approval.ask_owner)? A yes is answered here, with no
        # model call; the program's own thread then runs the action. Anything
        # else counts as a no and carries on as a normal request.
        if (reply := approval.answer_owner(text)) is not None:
            clock.path = "approved"
            say(reply)
            return reply
        reply = brain.ask(text, self.session_id, on_sentence=say, spoken=spoken, clock=clock, gate=gate)
        done = time.monotonic() - self.heard_at
        start = (first[0] - self.heard_at) if first else done
        print(f"[timing] first words {start:.1f}s, full reply {done:.1f}s after you stopped talking")
        return reply

    def _respond(self, text: str, speaker, clock: timing.Clock, gate=None) -> None:
        """Answer and speak the whole reply (runs in a worker thread)."""
        try:
            self._respond_and_finish(text, speaker, clock, gate)
        finally:
            # One line in runs/timing.jsonl, written AFTER the reply has been
            # spoken, so it never delays a word. Whatever happened above.
            clock.mark("done")
            try:
                clock.write()
            except OSError as e:  # e.g. the disk is full: say so, keep Jarvis running
                print(f"[timing] couldn't write {timing.LOG_FILE}: {e}")
            if config.HISTORY and not self.ignored:
                self._remember(clock)

    def _remember(self, clock: timing.Clock) -> None:
        """One line in data/history.jsonl, for the History page and the command bar. After the reply, so it costs no wait."""
        done = clock.record()
        try:
            history.add(done["text"], "" if clock.error else privacy.question_for_log(self.last_reply), path=done["path"],
                        ms=done["ms"]["done"], trigger=done["trigger"], tools=[t["name"] for t in done["tools"]],
                        error=clock.error, steps=clock.steps)
        except OSError as e:  # e.g. the disk is full: say so, keep Jarvis running
            print(f"[history] couldn't write {history.FILE}: {e}")

    def _respond_and_finish(self, text: str, speaker, clock: timing.Clock, gate=None) -> None:
        """_respond's work: ask the brain, then wait until the reply is spoken or shown."""
        try:
            reply = self._answer(text, speaker, clock, gate)
            self.last_reply = reply
        except decide.NotForJarvis:
            # Follow-up talk meant for someone else: nothing was said or done,
            # and brain.ask already erased the turn. End quietly.
            clock.error = "not for Jarvis"
            self.ignored = True
            speaker.finish()
            return
        except Exception as e:  # e.g. no internet, bad API key
            clock.error = str(e) or type(e).__name__
            print(f"[voice] brain failed: {type(e).__name__}: {e}")
            self.failed = True
            title, why = trouble.explain(e)
            indicator.set_state("error")
            # Stays on screen after the conversation has ended, with a button
            # that sends the same request once more.
            indicator.set_notice(title, why, buttons=("retry", "log"), retry=text)
            audio.play(audio.ERROR_CHIME, interruptible=False)
            reply = f"{title}. {why}"
            if isinstance(speaker, audio.SentenceSpeaker):
                speaker.say(reply)  # in text mode the overlay already says it
        print(f"jarvis> {privacy.question_for_log(reply)}")
        speaker.finish()

    def _listen_for_stop_while(self, job) -> None:
        """
        Run job() (think + speak) in a worker thread, and meanwhile keep
        listening: if you say "stop", press the same brake as the tray icon.
        """
        failure: list[BaseException] = []

        def run() -> None:
            try:
                job()
            except BaseException as e:  # hand it back to this thread below
                failure.append(e)

        self.vad.reset_states()
        worker = threading.Thread(target=run, daemon=True, name="answer")
        self._busy = True
        try:
            self._watch_while(worker)
        finally:
            self._busy = False
        if failure:
            raise failure[0]

    def _watch_while(self, worker: threading.Thread) -> None:
        """Listen for a spoken "stop" until the answer thread finishes."""
        worker.start()
        burst, in_speech, silent_for, next_check = [], False, 0.0, STOP_COMMAND_SECONDS
        while worker.is_alive():
            try:
                chunk = self.frames.get(timeout=0.1)  # wake up to see if the worker is done
            except queue.Empty:
                continue
            if stop.requested():
                continue  # already stopping: just keep the queue moving
            seconds = len(chunk) / RATE
            is_speech = self.vad.predict(chunk) > 0.5
            if not in_speech:
                if is_speech:
                    in_speech, burst, silent_for, next_check = True, [chunk], 0.0, STOP_COMMAND_SECONDS
                continue
            burst.append(chunk)
            silent_for = 0.0 if is_speech else silent_for + seconds
            length = len(burst) * seconds
            window = int(STOP_WINDOW_SECONDS / seconds)
            if silent_for > END_SILENCE_SECONDS:  # the burst ended
                if next_check == STOP_COMMAND_SECONDS and length <= STOP_COMMAND_SECONDS + END_SILENCE_SECONDS:
                    self._check_stop(burst, _STOP_ALONE)
                else:
                    self._check_stop(burst[-window:], _STOP_CALLED)
                in_speech, burst = False, []
            elif length >= next_check:  # long burst: maybe you're talking over Jarvis
                burst = burst[-window:]
                self._check_stop(burst, _STOP_CALLED)
                next_check = len(burst) * seconds + STOP_CHECK_EVERY

    def _check_stop(self, chunks: list, pattern: re.Pattern) -> None:
        # beam_size=1 is 2-3x faster during live barge-in stop detection.
        text = self._transcribe(chunks, hotwords="Jarvis stop", beam_size=1, use_prompt=False)
        if text and pattern.search(text):
            print(f"[voice] stop heard: {text!r}")
            stop.stop_everything()

    def converse(self, text: str | None = None, trigger: str = "wake") -> None:
        """
        One conversation. `trigger` says how it started:
          "wake"  the wake word. `text` is the command if you said it in the
                  same breath as the name ("Jarvis, what's the time"); None
                  means you only said the name, so we chime and listen.
          "start" the talk key went down: record until it's let go.
          "click" the notch or the tray icon: chime, then listen.
          "typed" the notch's text box: `text` is what you typed. One answer,
                  no listening for a voice follow-up, and silent (shown on the
                  HUD only) when JARVIS_QUIET_WHEN_TYPED is on.
        """
        typed = trigger == "typed"
        held_key = trigger == "start"  # push-to-talk
        if not typed:
            # Open the connection to the model while you talk, so the request
            # skips the network handshake (~25-160 ms) when you finish.
            llm.preconnect()
        # Spoken or text reply: text unless spoken replies are switched on in
        # Settings (JARVIS_VOICE_REPLIES); even then, typed requests can be
        # answered silently (JARVIS_QUIET_WHEN_TYPED).
        spoken = config.VOICE_REPLIES and not (typed and config.QUIET_WHEN_TYPED)
        # Chimes are sound too: only when Jarvis talks, or for the wake word
        # (hands-free, so you may not be looking at the screen).
        chimes = spoken or trigger == "wake"
        if config.WAKE_WEBHOOK and not typed:  # the webhook means "started listening"
            threading.Thread(target=self._wake_webhook, daemon=True).start()
        if time.monotonic() - self.last_talk > SESSION_GAP_SECONDS:
            self.session_id = str(uuid.uuid4())  # fresh conversation
        if held_key or trigger in ("click", "typed"):
            self._grab_screen(warm_up=not typed)  # what you're looking at as you ask
        if typed:
            eyes.prefetch()
            self.heard_at = time.monotonic()  # for the timing log line

        stopped = False
        try:
            if held_key:
                # The chime plays in the background so recording starts at once.
                if chimes:
                    threading.Thread(
                        target=audio.play, args=(audio.LISTEN_CHIME,), kwargs={"interruptible": False}, daemon=True
                    ).start()
                with laptop.ducked_volume():
                    text = self._record_held()
                if text is None:
                    return  # a lone tap or silence: end quietly, no chime
            elif text is None:
                indicator.set_state("listening")
                indicator.set_status("Listening")
                indicator.set_caption("")
                self._drain()
                # Lower music before the chime + recording so Whisper hears clearly.
                with laptop.ducked_volume():
                    if chimes:
                        audio.play(audio.LISTEN_CHIME, interruptible=False)
                    text = self.record_utterance(START_TIMEOUT_AFTER_WAKE, keep_queued=True, watch_key=True)
            first_turn = True
            while text:
                # The timing log's stopwatch for this request (jarvis/timing.py).
                # It starts when you finished asking: the key came up (push-to-talk,
                # first turn only), you stopped talking, or you pressed Enter.
                origin = self.released_at if (held_key and first_turn and self.released_at) else self.heard_at
                clock = timing.Clock(origin, _TRIGGER_NAMES.get(trigger, trigger) if first_turn else "follow-up", text)
                clock.mark("transcript")  # the text is in hand now
                # Follow-up speech (not the first turn) may be meant for someone
                # else: start the check now, in parallel with the answer (decide.py).
                gate = decide.Verdict(text, self.last_reply) if (not first_turn and config.DECIDER) else None
                clock.end_wait = None if typed and first_turn else self.end_wait
                self.ignored = self.failed = False
                first_turn = False
                print(f"you> {text}")
                indicator.set_reply("")  # a new request: the last reply goes
                indicator.set_state("thinking")
                indicator.set_status("Thinking")
                indicator.set_caption(text)
                speaker = audio.SentenceSpeaker(clock) if spoken else audio.TextReply(clock)
                self._listen_for_stop_while(lambda: self._respond(text, speaker, clock, gate))
                if self.ignored:
                    break  # talk meant for someone else: the conversation is over
                if self.failed:
                    break  # don't open the mic for a follow-up: the message would disappear at once
                pointer.release()  # answer spoken: the cursor fades a second later
                self.last_talk = time.monotonic()
                if stop.requested():
                    stopped = True
                    indicator.set_state("stopped")
                    indicator.set_status("Stopped")
                    # Say why when it wasn't the Stop button: "Stopped: you took over (mouse moved)".
                    why = stop.reason()
                    indicator.set_caption(f"Stopped: {why}" if why else "Stopped")
                    time.sleep(1.2 if why else 0.55)  # long enough to read a reason
                    break
                if typed or not config.FOLLOW_UP:
                    break  # typed: you'll type the next one too; don't open the mic for it
                indicator.set_state("listening")
                indicator.set_status("Listening")
                indicator.set_caption("")  # the reply stays readable under "Listening"
                with laptop.ducked_volume():
                    # watch_key also with no talk key set: it notices typed answers too.
                    text = self.record_utterance(START_TIMEOUT_FOLLOW_UP, watch_key=True)
        finally:
            screen.forget_press_capture()  # the screenshot lives for one conversation only
            pointer.release()  # also after an error mid-answer
            indicator.set_state("idle")
            indicator.set_caption("")
            # A Stop ends THIS conversation only. Left set, the flag would also
            # silence the next alarm or reminder (audio.play returns at once
            # while it is set), hours later, with only a toast to show for it.
            stop.clear()
        if not stopped and chimes and spoken:
            audio.play(audio.DONE_CHIME, interruptible=False)

    # --- the main loop ---------------------------------------------------
    def _wake_command(self, text: str | None, heard_hey_jarvis: bool) -> str | None:
        """
        Decide whether a burst of speech was meant for Jarvis.
        Returns None (not for us), "" (just the name: chime and listen),
        or the command said after the name.
        """
        if text is None:
            return "" if heard_hey_jarvis else None
        match = _WAKE_PHRASE.match(text)
        if match:
            return match.group(1).strip()
        # openWakeWord heard "Hey Jarvis" but Whisper spelled it oddly:
        # trust the wake model and treat the whole sentence as the command.
        return text if heard_hey_jarvis else None

    def run(self) -> None:
        if config.HOTKEY or config.TYPE_HOTKEY:
            hotkey.start(config.HOTKEY, config.TYPE_HOTKEY, self.is_busy, self.events.put, self._open_typing,
                         dictation=config.DICTATION and config.ALLOW_DESKTOP)
        if config.WAKE_WORD:
            self._run_with_wake_word()
        else:
            self._run_on_demand()

    def _run_on_demand(self) -> None:
        """
        No wake word: the mic stays CLOSED until the hotkey or the notch asks
        for it, and closes again when the conversation ends.
        """
        print("[voice] ready. Hold the hotkey or click the notch to talk.")
        while True:
            event = self.events.get()
            if isinstance(event, tuple):  # ("typed", text) from the notch's text box
                self._converse_typed(event[1])
                continue
            if event not in ("start", "click", "dictate"):
                continue  # a stray "send"/"cancel" from a key released after a stop
            if _paused.is_set():
                print("[voice] listening is paused; ignoring the key")
                self._say_paused()
                continue
            try:
                with self._mic_stream():
                    self._last_frame_at = time.monotonic()
                    if event == "dictate":
                        self._dictate()
                    else:
                        self.converse(trigger=event)
            except (sd.PortAudioError, RuntimeError) as e:
                # "audio", not "microphone": since the speaker's own errors are
                # now reported too (audio.SentenceSpeaker), either can land here.
                print(f"[voice] audio problem: {e}")
                self._say_sound_problem(e)
                # The mic stream is closed here, so it is safe to re-scan the
                # devices: a mic or speaker plugged in or out since startup is
                # picked up by the next press, with no restart.
                audio.reset_devices()
                audio.play(audio.ERROR_CHIME, interruptible=False)
            except Exception as e:  # keep running even if one turn fails
                self._say_failed(e)
            finally:
                if event == "dictate":
                    indicator.set_state("idle")
                    indicator.set_caption("")
                indicator.mic_rms = 0.0
                self._drain()

    def _converse_typed(self, text: str) -> None:
        """
        A typed request with the microphone closed (wake word off): nothing
        was asked by voice, so nothing is recorded. Stop still works from the
        HUD's STOP button and the hotkey; a spoken "stop" needs the mic.
        """
        try:
            self.converse(text, trigger="typed")
        except Exception as e:  # keep running even if one turn fails
            self._say_failed(e, retry=text)

    # --- telling you when something is wrong -------------------------------
    # A failure used to be a chime and a line in the log: you pressed the key
    # and nothing visible happened. Each one now also says so on the display.
    @staticmethod
    def _say_paused() -> None:
        indicator.set_notice("Listening is paused", "You can still type.", bad=False, buttons=("resume",))

    @staticmethod
    def _say_sound_problem(error: Exception) -> None:
        indicator.set_notice(
            "Can't use the microphone or speaker",
            # Our own RuntimeErrors are written for you ("No microphone matching...");
            # the sound library's are codes, so they get a general hint instead.
            str(error) if isinstance(error, RuntimeError)
            else "Check that it is plugged in and that Windows lets apps use the microphone.",
            buttons=("settings", "log"),
        )

    @staticmethod
    def _say_failed(error: Exception, retry: str = "") -> None:
        print(f"[voice] conversation failed: {type(error).__name__}: {error}")
        title, why = trouble.explain(error)
        indicator.set_notice(title, why, buttons=("retry", "log") if retry else ("log",), retry=retry)
        audio.play(audio.ERROR_CHIME, interruptible=False)

    def _run_with_wake_word(self) -> None:
        """The mic is open all the time and listens for "Jarvis" (and the hotkey/notch)."""
        while True:
            try:
                with self._mic_stream():
                    self._last_frame_at = time.monotonic()
                    print("[voice] listening. Say 'Jarvis' or 'Hey Jarvis', or use the hotkey/notch.")
                    burst, before, in_speech, silent_for, heard_hey = [], [], False, 0.0, False
                    while True:
                        if _paused.is_set():
                            burst, before, in_speech, silent_for, heard_hey = [], [], False, 0.0, False
                            self._drain()
                            # The mic is paused, not Jarvis: a typed request is
                            # answered as always (it used to be thrown away
                            # here); the key and the notch only get a reminder.
                            while (event := self._next_event()) is not None:
                                if isinstance(event, tuple):
                                    self._converse_typed(event[1])
                                elif event in ("start", "click", "dictate"):
                                    self._say_paused()
                            time.sleep(0.1)
                            if time.monotonic() - self._last_frame_at > 5.0:
                                raise RuntimeError("microphone stream stalled while paused")
                            continue

                        event = self._next_event()
                        if event is not None and (event in ("start", "click", "dictate") or isinstance(event, tuple)):
                            try:
                                if isinstance(event, tuple):  # ("typed", text): the mic is open anyway,
                                    self.converse(event[1], trigger="typed")  # so a spoken "stop" works too
                                elif event == "dictate":
                                    self._dictate()
                                else:
                                    self.converse(trigger=event)
                            except Exception as e:  # keep listening even if one turn fails
                                self._say_failed(e)
                            finally:
                                if event == "dictate":
                                    indicator.set_state("idle")
                                    indicator.set_caption("")
                            burst, before, in_speech, silent_for, heard_hey = [], [], False, 0.0, False
                            self.wake.reset()
                            self._drain()
                            self.vad.reset_states()
                            continue

                        chunk = self._next_frame(timeout=0.1)
                        if chunk is None:
                            continue  # no audio yet; look at the hotkey again

                        seconds = len(chunk) / RATE
                        score = self.wake.predict(chunk)["hey_jarvis"]
                        if score >= config.WAKE_THRESHOLD and not heard_hey:
                            print(f"[voice] wake word ({score:.2f})")
                            heard_hey = True
                        is_speech = self.vad.predict(chunk) > 0.35

                        if not in_speech:
                            before = (before + [chunk])[-4:]  # ~0.3 s before speech starts
                            if is_speech:  # a burst starts: collect it from the next chunk on
                                in_speech, burst, silent_for = True, list(before), 0.0
                                continue
                            if not heard_hey:
                                continue
                            burst = list(before)  # wake model fired but VAD heard no speech
                        else:
                            burst.append(chunk)
                            silent_for = 0.0 if is_speech else silent_for + seconds
                            too_long = len(burst) * seconds > MAX_UTTERANCE_SECONDS
                            if silent_for <= END_SILENCE_SECONDS and not too_long:
                                continue

                        self.heard_at = time.monotonic()
                        self.end_wait = silent_for  # timing log
                        text = self._transcribe(burst, hotwords="Jarvis", use_prompt=False)
                        command = self._wake_command(text, heard_hey)
                        burst, before, in_speech, silent_for, heard_hey = [], [], False, 0.0, False
                        self.vad.reset_states()
                        if command is None:
                            if text:
                                print(f"[voice] heard (ignored): {text!r}")
                            continue  # someone talking, not to Jarvis
                        if text:
                            print(f"[voice] wake: {text!r}")
                        try:
                            self.converse(command or None)
                        except Exception as e:  # keep listening even if one turn fails
                            self._say_failed(e)
                        # Forget audio around the wake word so it can't re-trigger.
                        self.wake.reset()
                        self._drain()
                        self.vad.reset_states()
            except (sd.PortAudioError, RuntimeError) as e:
                print(f"[voice] microphone stream stalled/disconnected ({e}), reopening...")
                self._say_sound_problem(e)
                time.sleep(1.0)
                # Re-scan before reopening (the stream is closed now), so a mic
                # plugged in or out since startup is used instead of failing.
                audio.reset_devices()
