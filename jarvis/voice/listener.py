"""
listener.py: Jarvis's ears. Push-to-talk, the pill, and the optional wake word.

Three ways to start Jarvis (each can be switched off in .env):
  - HOTKEY (hotkey.py): hold the key, talk, let go. Double-tap = hands-free
    until you tap again. A tap while Jarvis is busy = Stop.
  - PILL / TRAY: click the mic on the pill (or the tray icon): a chime, then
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

import concurrent.futures
import importlib.machinery
import importlib.util
import queue
import re
import threading
import time
import uuid
from pathlib import Path

from jarvis import config

if config.WHISPER_DEVICE == "cuda":
    # Whisper on the GPU needs NVIDIA's CUDA libraries; see jarvis/gpu.py.
    from jarvis.gpu import add_cuda_dlls

    add_cuda_dlls()

import numpy as np  # noqa: E402
import requests  # noqa: E402
import sounddevice as sd  # noqa: E402
from faster_whisper import WhisperModel  # noqa: E402

from jarvis import brain, stop  # noqa: E402
from jarvis.tools import laptop, screen  # noqa: E402
from jarvis.voice import audio, hotkey, indicator, pointer  # noqa: E402

RATE = 16000
CHUNK = 1280  # 80 ms

# How long to wait for you to START talking after the chime / after a reply.
START_TIMEOUT_AFTER_WAKE = 5.0
# Push-to-talk: keep recording this long after the key is released (AUDIT.md M3).
PTT_TAIL_SECONDS = 0.2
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

# Whisper sometimes "hears" these in near-silence. Ignore them.
_WHISPER_JUNK = {"", "you", "thank you.", "thanks for watching!", "bye.", "."}

# Proper-noun hint passed to Whisper (zero extra latency, big accuracy boost).
# The owner's name and city come from .env, so Whisper spells them right.
_INITIAL_PROMPT = (
    f"Jarvis, {config.OWNER_NAME}, {config.CITY}, Nifty, Sensex, GridCraft, Brave, "
    "Instagram Reels, YouTube Shorts, Spotify, WhatsApp."
)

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



def _timed(fn) -> float:
    """Run fn() and return how many seconds it took (for the startup timing line)."""
    started = time.monotonic()
    fn()
    return time.monotonic() - started


def _load_whisper() -> WhisperModel:
    """
    Load the speech-to-text model from the local cache, without the internet.

    By default faster-whisper asks Hugging Face on EVERY start whether the
    model changed. At login the network is often not up yet, and one failed
    check once crashed Jarvis at startup. `local_files_only=True` reads the
    copy already on disk (and loads about twice as fast). Only when the model
    has never been downloaded (a fresh install) do we fetch it, once, and say
    so; after that every start is offline.
    """
    compute = "float16" if config.WHISPER_DEVICE == "cuda" else "int8"
    try:
        return WhisperModel(
            config.WHISPER_MODEL,
            device=config.WHISPER_DEVICE,
            compute_type=compute,
            local_files_only=True,
        )
    except FileNotFoundError:
        # huggingface_hub's LocalEntryNotFoundError is a FileNotFoundError:
        # the model is not cached yet. Download it this one time.
        print(f"[voice] Whisper {config.WHISPER_MODEL} is not downloaded yet; downloading it once...")
        return WhisperModel(config.WHISPER_MODEL, device=config.WHISPER_DEVICE, compute_type=compute)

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
        # What the hotkey and the pill ask for: "start", "send", "cancel",
        # "lock" (from hotkey.py) and "click" (pill / tray icon).
        self.events: queue.Queue = queue.Queue()
        # True while Jarvis thinks or talks: then the hotkey and a click mean Stop.
        self._busy = False

        # Load the two big models AT THE SAME TIME: the voice (Kokoro) in a
        # helper thread, Whisper here. They are separate libraries
        # (onnxruntime and CTranslate2) that spend most of their load time
        # outside Python, so the waits overlap. voice.result() below hands
        # any voice-load error back to this thread, so a broken voice model
        # still stops Jarvis at startup, loudly, before "ready".
        print(f"[voice] loading Whisper {config.WHISPER_MODEL} and the voice on {config.WHISPER_DEVICE}...")
        started = time.monotonic()
        pool = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="voice-load")
        voice = pool.submit(_timed, audio.warm_up)
        whisper_s = _timed(lambda: setattr(self, "whisper", _load_whisper()))
        voice_s = voice.result()  # waits for the voice; re-raises its error here
        pool.shutdown(wait=False)
        print(f"[timing] models: Whisper {whisper_s:.1f}s, voice {voice_s:.1f}s, "
              f"{time.monotonic() - started:.1f}s together")

        # Bounded queue (~20 s max audio) prevents unbounded RAM growth if the
        # consumer ever pauses temporarily.
        self.frames: queue.Queue = queue.Queue(maxsize=250)
        self.session_id = str(uuid.uuid4())
        self.last_talk = 0.0
        self.heard_at = 0.0  # monotonic timestamp when user stopped talking
        self._last_frame_at = time.monotonic()  # detects sleep/resume or unplugged mics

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
        raise SystemExit(f"No microphone matching JARVIS_MIC_DEVICE='{config.MIC_DEVICE}'.")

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

    # --- the hotkey, the pill and the tray icon ----------------------------
    def is_busy(self) -> bool:
        """True while Jarvis is thinking or talking (hotkey.py asks this)."""
        return self._busy

    def request_talk(self) -> None:
        """The pill's mic or the tray icon was clicked: Stop if busy, else listen."""
        if self._busy:
            stop.stop_everything()
        elif indicator.get_state() == "idle":
            self.events.put("click")
        # Already listening (a conversation is open): the click changes nothing.

    def request_typed(self, text: str) -> None:
        """
        Enter was pressed in the pill's text box. The box only shows while
        Jarvis is idle, so this normally starts a request at once; if a voice
        request began in the meantime, the text is dropped (and logged) rather
        than answered out of turn.
        """
        if self._busy or indicator.get_state() != "idle":
            print(f"[voice] typed request ignored, Jarvis is busy: {text!r}")
            return
        # A tuple, so it can't be mistaken for the hotkey's "start"/"send" strings.
        self.events.put(("typed", text))

    def _next_event(self) -> str | None:
        """The next hotkey/pill event, or None if there is none right now."""
        try:
            return self.events.get_nowait()
        except queue.Empty:
            return None

    def _grab_screen(self) -> None:
        """Remember the screen as it is when you press (look_at_screen uses it)."""
        def grab() -> None:
            try:
                screen.capture_at_press()
            except Exception as e:  # a failed grab must not block listening
                print(f"[voice] screen capture at press failed: {e}")
        threading.Thread(target=grab, daemon=True, name="press-capture").start()
        if config.POINTER:
            # Wakes up Chromium apps' accessibility now, so point_at can read
            # their pages a few seconds later (see tools/uia.py).
            from jarvis.tools import uia

            uia.warm_up()

    # --- recording and transcription -------------------------------------
    def record_utterance(self, start_timeout: float, keep_queued: bool = False, watch_key: bool = False) -> str | None:
        """
        Record one spoken sentence and return it as text (None = silence).

        keep_queued=False throws away audio that arrived before now: after
        Jarvis speaks, that audio is Jarvis's own voice. keep_queued=True
        keeps it: right after the wake chime it holds the start of your
        command.

        watch_key=True (the follow-up window): if you press the hotkey
        before speaking, switch to push-to-talk (a short tap ends it).
        """
        if not keep_queued:
            self._drain()
        self.vad.reset_states()
        chunks, started, silent_for, waited = [], False, 0.0, 0.0
        while True:
            if watch_key and not started and self._next_event() == "start":
                return self._record_held()
            chunk = self._next_frame(timeout=0.1 if watch_key else 2.0)
            if chunk is None:
                if watch_key:
                    waited += 0.1
                    if waited > start_timeout:
                        return None
                    continue
                return None
            seconds = len(chunk) / RATE
            is_speech = self.vad.predict(chunk) > 0.35
            if not started:
                waited += seconds
                chunks = (chunks + [chunk])[-4:]  # keep ~0.3 s before speech starts
                if is_speech:
                    started = True
                elif waited > start_timeout:
                    return None
                continue
            chunks.append(chunk)
            silent_for = 0.0 if is_speech else silent_for + seconds
            if silent_for > END_SILENCE_SECONDS or len(chunks) * seconds > MAX_UTTERANCE_SECONDS:
                break
        self.heard_at = time.monotonic()  # you just stopped talking (timing log)
        return self._transcribe(chunks)

    def _record_held(self) -> str | None:
        """
        Push-to-talk recording: record until the key says "send" (released,
        or tapped when hands-free) or "cancel" (a lone short tap).
        Returns the text, or None if cancelled or nothing was said.
        """
        indicator.set_state("listening")
        indicator.set_status("Listening")
        indicator.set_caption("Listening...")
        chunks: list = []
        while True:  # keep ~0.3 s of audio from just before the press
            try:
                chunks = (chunks + [self.frames.get_nowait()])[-4:]
            except queue.Empty:
                break
        locked, started = False, time.monotonic()
        while True:
            event = self._next_event()
            if event == "lock":
                locked = True
                indicator.set_status("Hands-free")
            elif event == "send":
                # Keep listening a moment after the key comes up. People let go
                # as they finish the last word, and the mic's newest ~80 ms
                # block is not delivered yet, so stopping at once could clip it.
                tail_end = time.monotonic() + PTT_TAIL_SECONDS
                while (left := tail_end - time.monotonic()) > 0:
                    try:
                        chunks.append(self.frames.get(timeout=left))
                    except queue.Empty:
                        break
                break
            elif event == "cancel":
                print("[voice] push-to-talk: short tap, nothing sent")
                return None
            chunk = self._next_frame(timeout=0.05)
            if chunk is not None:
                chunks.append(chunk)
            limit = MAX_LOCKED_SECONDS if locked else MAX_HELD_SECONDS
            if time.monotonic() - started > limit:
                print(f"[voice] push-to-talk: {limit:.0f} s limit reached, sending")
                break
        self.heard_at = time.monotonic()
        if not chunks:
            return None
        return self._transcribe(chunks)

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
            kwargs["initial_prompt"] = _INITIAL_PROMPT
        segments, _ = self.whisper.transcribe(samples, **kwargs)
        text = " ".join(s.text for s in segments).strip()
        if text.lower() in _WHISPER_JUNK or len(text) < 2:
            return None
        return text

    # --- one conversation ------------------------------------------------
    def _wake_webhook(self) -> None:
        try:
            requests.get(config.WAKE_WEBHOOK, timeout=5)
        except requests.RequestException as e:
            print(f"[voice] wake webhook failed: {e}")

    def _answer(self, text: str, speaker) -> str:
        """Ask the brain, speaking sentence by sentence; log how long it took."""
        first: list[float] = []

        def say(sentence: str) -> None:
            if not first:
                first.append(time.monotonic())
            speaker.say(sentence)

        reply = brain.ask(text, self.session_id, on_sentence=say)
        done = time.monotonic() - self.heard_at
        start = (first[0] - self.heard_at) if first else done
        print(f"[timing] first words {start:.1f}s, full reply {done:.1f}s after you stopped talking")
        return reply

    def _respond(self, text: str, speaker) -> None:
        """Answer and speak the whole reply (runs in a worker thread)."""
        try:
            reply = self._answer(text, speaker)
        except Exception as e:  # e.g. no internet, bad API key
            print(f"[voice] brain failed: {e}")
            indicator.set_state("error")
            indicator.set_status("Error")
            indicator.set_caption("Could not reach brain")
            audio.play(audio.ERROR_CHIME, interruptible=False)
            reply = "Sorry, I couldn't reach my brain. Check the log for the error."
            speaker.say(reply)
        print(f"jarvis> {reply}")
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
          "start" the push-to-talk key went down: record until it's let go.
          "click" the pill's mic or the tray icon: chime, then listen.
          "typed" the pill's text box: `text` is what you typed. One answer,
                  no listening for a voice follow-up, and silent (shown on the
                  HUD only) when JARVIS_QUIET_WHEN_TYPED is on.
        """
        typed = trigger == "typed"
        quiet = typed and config.QUIET_WHEN_TYPED
        if config.WAKE_WEBHOOK and not typed:  # the webhook means "started listening"
            threading.Thread(target=self._wake_webhook, daemon=True).start()
        if time.monotonic() - self.last_talk > SESSION_GAP_SECONDS:
            self.session_id = str(uuid.uuid4())  # fresh conversation
        if trigger in ("start", "click", "typed"):
            self._grab_screen()  # what you're looking at as you ask
        if typed:
            self.heard_at = time.monotonic()  # for the timing log line

        stopped = False
        try:
            if trigger == "start":
                # The chime plays in the background so recording starts at once.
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
                indicator.set_caption("Listening...")
                self._drain()
                # Lower music before the chime + recording so Whisper hears clearly.
                with laptop.ducked_volume():
                    audio.play(audio.LISTEN_CHIME, interruptible=False)
                    text = self.record_utterance(START_TIMEOUT_AFTER_WAKE, keep_queued=True)
            while text:
                print(f"you> {text}")
                indicator.set_state("thinking")
                indicator.set_status("Thinking")
                indicator.set_caption(f"You: {text}")
                speaker = audio.CaptionSpeaker() if quiet else audio.SentenceSpeaker()
                self._listen_for_stop_while(lambda: self._respond(text, speaker))
                pointer.release()  # answer spoken: the cursor fades a second later
                self.last_talk = time.monotonic()
                if stop.requested():
                    stopped = True
                    indicator.set_state("stopped")
                    indicator.set_status("Stopped")
                    indicator.set_caption("Stopped")
                    time.sleep(0.55)  # brief crimson feedback pulse on the HUD
                    break
                if typed or not config.FOLLOW_UP:
                    break  # typed: you'll type the next one too; don't open the mic for it
                indicator.set_state("listening")
                indicator.set_status("Listening")
                indicator.set_caption("Listening for follow-up...")
                with laptop.ducked_volume():
                    text = self.record_utterance(START_TIMEOUT_FOLLOW_UP, watch_key=bool(config.HOTKEY))
        finally:
            screen.forget_press_capture()  # the screenshot lives for one conversation only
            pointer.release()  # also after an error mid-answer
            indicator.set_state("idle")
            indicator.set_caption("")
            # A Stop ends THIS conversation only. Left set, the flag would also
            # silence the next alarm or reminder (audio.play returns at once
            # while it is set), hours later, with only a toast to show for it.
            stop.clear()
        if not stopped and not quiet:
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
        if config.HOTKEY:
            hotkey.start(config.HOTKEY, self.is_busy, self.events.put)
        if config.WAKE_WORD:
            self._run_with_wake_word()
        else:
            self._run_on_demand()

    def _run_on_demand(self) -> None:
        """
        No wake word: the mic stays CLOSED until the hotkey or the pill asks
        for it, and closes again when the conversation ends.
        """
        print("[voice] ready. Hold the hotkey or click the pill's mic to talk.")
        while True:
            event = self.events.get()
            if isinstance(event, tuple):  # ("typed", text) from the pill's text box
                self._converse_typed(event[1])
                continue
            if event not in ("start", "click"):
                continue  # a stray "send"/"cancel" from a key released after a stop
            if _paused.is_set():
                print("[voice] listening is paused (tray menu); ignoring the key")
                continue
            try:
                with self._mic_stream():
                    self._last_frame_at = time.monotonic()
                    self.converse(trigger=event)
            except (sd.PortAudioError, RuntimeError) as e:
                # "audio", not "microphone": since the speaker's own errors are
                # now reported too (audio.SentenceSpeaker), either can land here.
                print(f"[voice] audio problem: {e}")
                # The mic stream is closed here, so it is safe to re-scan the
                # devices: a mic or speaker plugged in or out since startup is
                # picked up by the next press, with no restart.
                audio.reset_devices()
                audio.play(audio.ERROR_CHIME, interruptible=False)
            except Exception as e:  # keep running even if one turn fails
                print(f"[voice] conversation failed: {e}")
                audio.play(audio.ERROR_CHIME, interruptible=False)
            finally:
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
            print(f"[voice] typed request failed: {e}")
            audio.play(audio.ERROR_CHIME, interruptible=False)

    def _run_with_wake_word(self) -> None:
        """The mic is open all the time and listens for "Jarvis" (and the hotkey/pill)."""
        while True:
            try:
                with self._mic_stream():
                    self._last_frame_at = time.monotonic()
                    print("[voice] listening. Say 'Jarvis' or 'Hey Jarvis', or use the hotkey/pill.")
                    burst, before, in_speech, silent_for, heard_hey = [], [], False, 0.0, False
                    while True:
                        if _paused.is_set():
                            burst, before, in_speech, silent_for, heard_hey = [], [], False, 0.0, False
                            self._drain()
                            while self._next_event():  # ignore the key while paused
                                pass
                            time.sleep(0.1)
                            if time.monotonic() - self._last_frame_at > 5.0:
                                raise RuntimeError("microphone stream stalled while paused")
                            continue

                        event = self._next_event()
                        if event is not None and (event in ("start", "click") or isinstance(event, tuple)):
                            try:
                                if isinstance(event, tuple):  # ("typed", text): the mic is open anyway,
                                    self.converse(event[1], trigger="typed")  # so a spoken "stop" works too
                                else:
                                    self.converse(trigger=event)
                            except Exception as e:  # keep listening even if one turn fails
                                print(f"[voice] conversation failed: {e}")
                                audio.play(audio.ERROR_CHIME, interruptible=False)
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
                            print(f"[voice] conversation failed: {e}")
                            audio.play(audio.ERROR_CHIME, interruptible=False)
                        # Forget audio around the wake word so it can't re-trigger.
                        self.wake.reset()
                        self._drain()
                        self.vad.reset_states()
            except (sd.PortAudioError, RuntimeError) as e:
                print(f"[voice] microphone stream stalled/disconnected ({e}), reopening...")
                time.sleep(1.0)
                # Re-scan before reopening (the stream is closed now), so a mic
                # plugged in or out since startup is used instead of failing.
                audio.reset_devices()
