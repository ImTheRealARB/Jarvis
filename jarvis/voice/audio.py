"""
audio.py: Jarvis's mouth. Speaks text and plays chimes.

Sound goes to Windows' default output device (your laptop speakers or
whatever headphones/speaker Windows is set to).

Speech: Kokoro, a small open-source voice model (82 million parameters)
running on this laptop's GPU through onnxruntime. Text goes in, audio
samples come out, sounddevice streams them through WASAPI in 40 ms chunks,
one stream per reply, and "Stop" aborts the stream so playback cuts off
within a few tens of ms.

Only one thing may use the speaker at a time (a reminder must not talk
over an answer), so everything goes through _speaker_lock.
"""

import functools
import queue
import re
import threading
import time

from jarvis import config
from jarvis.gpu import add_cuda_dlls

if config.TTS_DEVICE == "cuda":
    add_cuda_dlls()  # before onnxruntime loads, so it can find the CUDA DLLs

import numpy as np  # noqa: E402
import sounddevice as sd  # noqa: E402
# onnxruntime and kokoro_onnx (the voice) are imported inside _get_kokoro:
# with spoken replies off they are never needed, and importing them costs
# startup time.

from jarvis import stop  # noqa: E402
from jarvis.voice import indicator  # noqa: E402

_speaker_lock = threading.Lock()
_tts_lock = threading.Lock()
_init_lock = threading.Lock()
_playback_abort = threading.Event()


def _abort_playback() -> None:
    """Stop any active chunked playback immediately and abort legacy sd.play."""
    _playback_abort.set()
    try:
        sd.stop()
    except Exception:
        pass


stop.on_stop(_abort_playback)

# The output sample rate for generated tones.
_RATE = 24000


def _tone(freqs: list[float], note_seconds: float = 0.12, volume: float = 0.28) -> np.ndarray:
    """Build a short sequence of soft harmonic chimes as raw audio samples."""
    notes = []
    n = int(_RATE * note_seconds)
    t = np.linspace(0, note_seconds, n, endpoint=False)
    # 8 ms soft attack + smooth exponential decay makes chimes sound warm, not harsh.
    attack = np.minimum(1.0, t / 0.008)
    decay = np.exp(-t / max(note_seconds * 0.55, 0.03))
    tail_fade = np.minimum(1.0, (note_seconds - t) / 0.015)
    env = attack * decay * tail_fade
    for f in freqs:
        # Fundamental + gentle 2nd harmonic gives a warm bell-like timbre.
        wave = 0.8 * np.sin(2 * np.pi * f * t) + 0.2 * np.sin(2 * np.pi * (2 * f) * t)
        notes.append((wave * env * volume).astype(np.float32))
    return np.concatenate(notes)


# Crisp rising two-note chime = "I'm listening" (~150 ms so you aren't delayed);
# falling = "got it / done".
LISTEN_CHIME = _tone([880, 1320], note_seconds=0.075, volume=0.25)
DONE_CHIME = _tone([1320, 880], note_seconds=0.09, volume=0.22)
ERROR_CHIME = _tone([440, 330], note_seconds=0.18, volume=0.28)
ALARM_SOUND = np.concatenate(
    [_tone([988, 1319, 988, 1319], 0.14, 0.45), np.zeros(_RATE // 2, np.float32)] * 4
)


def _speaker_device() -> tuple[int, "sd.WasapiSettings"]:
    """
    Windows' default speaker, reached through WASAPI (Windows' modern audio
    API) instead of PortAudio's default, the older MME.

    Measured in AUDIT.md (M1): MME keeps 0.18 s of audio in its buffer and
    takes 0.2 s to close a stream; WASAPI keeps 0.025 s and closes at once.
    `auto_convert` lets Windows resample our 24 kHz voice to the speaker's
    own rate (usually 48 kHz).
    """
    for api in sd.query_hostapis():
        if "WASAPI" in api["name"]:
            device = api["default_output_device"]
            if device < 0:
                raise RuntimeError("No speaker: Windows has no default output device.")
            return device, sd.WasapiSettings(auto_convert=True)
    raise RuntimeError("Windows WASAPI audio is not available.")


def open_output(rate: int = _RATE) -> "sd.OutputStream":
    """Open and start a mono speaker stream. The caller must close() it."""
    device, extra = _speaker_device()
    stream = sd.OutputStream(samplerate=rate, channels=1, dtype="float32", device=device, extra_settings=extra)
    stream.start()
    return stream


def play(samples: np.ndarray, rate: int = _RATE, interruptible: bool = True, stream=None) -> None:
    """
    Play raw audio in 40 ms chunks and wait until it is written.

    `stream`: an open stream to write into (SentenceSpeaker keeps one open for
    the whole reply, so sentences follow each other with no gap). Without
    one, a stream is opened for this sound and closed after it has played.

    Stop: the 40 ms chunks let stop.requested() be checked often, and abort()
    throws away what is already buffered, so the voice cuts off within a few
    tens of ms. (Closing a stream normally plays out its buffer first.)
    """
    mono = np.asarray(samples, dtype=np.float32)
    if mono.ndim > 1:
        mono = mono.mean(axis=1)
    if len(mono) == 0:
        return
    if stream is not None and stream.samplerate != rate:
        raise ValueError(f"clip is {rate} Hz but the open stream is {stream.samplerate:.0f} Hz")

    chunk_size = max(256, int(rate * 0.04))  # 40 ms per write
    own = stream is None
    with _speaker_lock:
        if interruptible and stop.requested():
            return
        _playback_abort.clear()
        indicator.set_speech(mono, rate)  # lets the on-screen bars follow the voice
        out = open_output(rate) if own else stream
        cut = False
        try:
            if out.stopped:
                out.start()  # a shared stream aborted by an earlier Stop
            for offset in range(0, len(mono), chunk_size):
                if interruptible and (stop.requested() or _playback_abort.is_set()):
                    cut = True
                    break
                block = mono[offset : offset + chunk_size]
                out.write(block.reshape(-1, 1))
        finally:
            indicator.clear_speech()
            if cut:
                out.abort()  # drop the buffered audio: silence now, not in 0.2 s
            if own:
                if not cut and not out.stopped:
                    out.stop()  # let the last buffered bit play out
                out.close()


def reset_devices() -> None:
    """
    Make PortAudio (the sound library under sounddevice) list the audio
    devices again.

    PortAudio reads the list of microphones and speakers ONCE, when it
    starts. Plug in headphones or a USB mic later and it keeps using the old
    default, or fails every time if that device was removed. Shutting it
    down and starting it again re-reads the list. `_terminate` and
    `_initialize` are private sounddevice calls (there is no public one),
    widely used for exactly this. Call it only when no stream is open:
    shutting down PortAudio closes every open stream. The speaker lock makes
    sure no clip is playing meanwhile.
    """
    with _speaker_lock:
        sd._terminate()
        sd._initialize()
    print("[voice] audio devices re-scanned")


# --- the voice: Kokoro (lazy, thread-safe GPU init) -------------------------
_MODEL_DIR = config.PROJECT_ROOT / "models"
_MODEL, _VOICES = _MODEL_DIR / "kokoro-v1.0.onnx", _MODEL_DIR / "voices-v1.0.bin"
_LANG = "en-gb" if config.TTS_VOICE.startswith("b") else "en-us"
_kokoro = None  # the loaded voice (kokoro_onnx.Kokoro), once loaded


def _get_kokoro():
    """
    Load Kokoro once (thread-safe), failing loudly if files or CUDA are missing.

    Errors are RuntimeError, never SystemExit: this can run off the main
    thread, and Python silently drops a SystemExit raised in a thread (no log
    line, and the speaker thread that called it just disappears).
    """
    global _kokoro
    if _kokoro is not None:
        return _kokoro
    with _init_lock:
        if _kokoro is not None:
            return _kokoro
        import onnxruntime as ort
        from kokoro_onnx import Kokoro

        for _file in (_MODEL, _VOICES):
            if not _file.exists():
                raise RuntimeError(f"Voice model missing: {_file}. See README step 2.")

        providers = ["CUDAExecutionProvider"] if config.TTS_DEVICE == "cuda" else ["CPUExecutionProvider"]
        session = ort.InferenceSession(str(_MODEL), providers=providers)
        if config.TTS_DEVICE == "cuda" and "CUDAExecutionProvider" not in session.get_providers():
            # onnxruntime quietly falls back to the CPU (4x slower) when CUDA fails.
            raise RuntimeError(
                "Kokoro could not use the GPU. Check onnxruntime-gpu 1.22 (CUDA 12) and the "
                "nvidia-*-cu12 packages are installed, or set JARVIS_TTS_DEVICE=cpu."
            )
        model = Kokoro.from_session(session, str(_VOICES))
        if config.TTS_VOICE not in model.get_voices():
            raise RuntimeError(f"Unknown voice {config.TTS_VOICE}. Choose from: {', '.join(model.get_voices())}")
        _kokoro = model
        return _kokoro


# --- speech cleaning and silence trimming ------------------------------------
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_URL_RE = re.compile(r"https?://\S+")
_HEADING_RE = re.compile(r"(?m)^\s*#{1,6}\s*")
_BULLET_RE = re.compile(r"(?m)^\s*[-*•]\s+")
_RUPEE_RE = re.compile(r"₹\s*([0-9][0-9,.]*)")
_CELSIUS_RE = re.compile(r"(\d+(?:\.\d+)?)\s*°\s*C\b", re.IGNORECASE)
_FAHRENHEIT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*°\s*F\b", re.IGNORECASE)


def sanitize_for_tts(text: str) -> str:
    """Clean markdown, raw URLs, and symbols so Kokoro pronounces text naturally."""
    cleaned = _MD_LINK_RE.sub(r"\1", text)
    cleaned = _URL_RE.sub("", cleaned)
    cleaned = _HEADING_RE.sub("", cleaned)
    cleaned = _BULLET_RE.sub("", cleaned)
    cleaned = cleaned.replace("**", "").replace("__", "").replace("`", "")
    cleaned = _RUPEE_RE.sub(r"\1 rupees", cleaned)
    cleaned = _CELSIUS_RE.sub(r"\1 degrees Celsius", cleaned)
    cleaned = _FAHRENHEIT_RE.sub(r"\1 degrees Fahrenheit", cleaned)
    cleaned = cleaned.replace("—", ", ").replace("–", ", ")
    return re.sub(r"\s+", " ", cleaned).strip()


def _trim_and_fade(samples: np.ndarray, rate: int) -> np.ndarray:
    """
    Trim dead silence from the start and end of a synthesized clip while keeping
    a 35 ms breath margin and applying a 5 ms fade so sentences flow seamlessly
    with zero pops or clicks.
    """
    audio = np.asarray(samples, dtype=np.float32)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if len(audio) == 0:
        return audio

    active = np.flatnonzero(np.abs(audio) > 0.008)
    if len(active) == 0:
        return np.zeros(0, dtype=np.float32)

    pad = int(rate * 0.035)  # 35 ms breathing room
    start = max(0, int(active[0]) - pad)
    end = min(len(audio), int(active[-1]) + 1 + pad)
    trimmed = audio[start:end].copy()

    fade = min(int(rate * 0.005), len(trimmed) // 2)  # 5 ms linear fade
    if fade > 0:
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        trimmed[:fade] *= ramp
        trimmed[-fade:] *= ramp[::-1]
    return trimmed


# Short sentences Jarvis says again and again ("Done.", "Volume is 40%.") are
# made once and kept. Making "Done." takes about 0.23 s on the GPU (measured
# 2026-12-25), and it was made afresh after every "next song" or "scroll down".
# Short ones only, and only the last 64: a few MB at most, in memory only.
_KEEP_UP_TO_CHARS = 40


def _to_samples(text: str) -> tuple[np.ndarray, int]:
    """Turn text into trimmed audio samples (and their sample rate, 24,000 Hz)."""
    clean = sanitize_for_tts(text)
    if not clean:
        return np.zeros(0, dtype=np.float32), _RATE
    if len(clean) <= _KEEP_UP_TO_CHARS:
        return _kept(clean)
    return _make_samples(clean)


def _make_samples(clean: str) -> tuple[np.ndarray, int]:
    """Make the audio for already-cleaned text with Kokoro."""
    kokoro = _get_kokoro()
    with _tts_lock:
        samples, rate = kokoro.create(clean, voice=config.TTS_VOICE, speed=config.TTS_SPEED, lang=_LANG)
    return _trim_and_fade(samples, rate), rate


# lru_cache remembers a function's last results, dropping the least recently
# used. An error is not remembered, so a failed attempt is tried again. The
# voice and speed aren't part of the key: changing them restarts Jarvis.
@functools.lru_cache(maxsize=64)
def _kept(clean: str) -> tuple[np.ndarray, int]:
    samples, rate = _make_samples(clean)
    samples.setflags(write=False)  # shared by every later use: an edit would fail loudly
    return samples, rate


def warm_up() -> None:
    """
    Load Kokoro NOW, on the calling (startup) thread, then synthesize one
    word in the background so the first real question skips the ~2 s CUDA
    setup cost. The word is "Done.", the reply Jarvis says most, so it is
    already made when first needed.

    Loading here, not in the background thread, means a missing model file,
    a bad voice name or a broken GPU setup stops Jarvis at startup with a
    clear error in the log, before "voice ready", instead of failing later
    in the middle of your first answer.
    """
    _get_kokoro()
    threading.Thread(target=_to_samples, args=("Done.",), daemon=True, name="tts-warmup").start()


def speak(text: str) -> None:
    """Say text out loud. Raises if the voice service fails (no silent skip)."""
    if not text.strip():
        return
    play(*_to_samples(text))


# A first sentence longer than this many words is split at its first comma
# or semicolon (AUDIT.md M7): Kokoro's time grows with length (0.15 s for 4
# words, 0.77 s for 32), so the first half can start playing while the
# second half is made.
_FIRST_SPLIT_WORDS = 10
_CLAUSE_END_RE = re.compile(r"[,;]\s+")


def first_clause_split(sentence: str) -> list[str]:
    """
    "Nifty closed at 24,310, up 0.4 percent, led by banks and IT." ->
    ["Nifty closed at 24,310,", "up 0.4 percent, led by banks and IT."]

    Only splits a long sentence, and only where both parts keep at least 3
    words, so neither part sounds clipped. Commas inside numbers (24,310) are
    not followed by a space, so they never count.
    """
    words = sentence.split()
    if len(words) <= _FIRST_SPLIT_WORDS:
        return [sentence]
    for match in _CLAUSE_END_RE.finditer(sentence):
        head, tail = sentence[: match.start() + 1].strip(), sentence[match.end():].strip()
        if len(head.split()) >= 3 and len(tail.split()) >= 3:
            return [head, tail]
    return [sentence]


class SentenceSpeaker:
    """
    Speaks a reply sentence by sentence while the brain is still writing it.

    A little assembly line with two workers (threads):
      say("...")  -> [text queue] -> maker: text to audio (Kokoro, ~0.2 s)
                  -> [audio queue] -> player: updates HUD caption & plays clip
    So while sentence 1 plays, sentence 2 is already being made, and there
    is no gap between them. finish() waits for the line to empty.
    """

    _DONE = None  # sentinel: "no more sentences"

    def __init__(self, clock=None) -> None:
        # clock: the request's timing.Clock, marked "first_audio" when the first
        # clip goes to the speaker (None = not timed, e.g. alarms).
        self._clock = clock
        self._text: queue.Queue = queue.Queue()
        self._audio: queue.Queue = queue.Queue()
        self._error: Exception | None = None
        self.spoke = False
        self._first = True  # the next say() is the reply's first sentence
        self._maker = threading.Thread(target=self._make, daemon=True, name="tts-maker")
        self._player = threading.Thread(target=self._play, daemon=True, name="tts-player")
        self._maker.start()
        self._player.start()

    def say(self, sentence: str) -> None:
        if sentence.strip():
            self.spoke = True
            # Only the first sentence is split: it decides how soon you hear
            # anything. Later sentences are made while earlier ones play.
            pieces = first_clause_split(sentence) if self._first else [sentence]
            self._first = False
            for piece in pieces:
                self._text.put(piece)

    def _make(self) -> None:
        try:
            while (sentence := self._text.get()) is not self._DONE:
                if stop.requested() or self._error:
                    continue  # skip GPU synthesis after Stop or after a failure
                try:
                    samples, rate = _to_samples(sentence)
                    if len(samples) > 0:
                        self._audio.put((sentence, samples, rate))
                except Exception as e:  # remember it; finish() raises it
                    self._error = e
        finally:
            # ALWAYS tell the player "no more clips", even if this thread dies
            # of something unexpected. Without the marker the player waits
            # forever, finish() waits on the player, and Jarvis freezes with
            # the HUD stuck on screen.
            self._audio.put(self._DONE)

    def _play(self) -> None:
        # ONE speaker stream for the whole reply, opened now while the model
        # is still thinking. Opening a stream costs about 0.25 s, and closing
        # one used to add another 0.2 s, at every sentence: that was the dead
        # air between sentences (AUDIT.md M1).
        stream = None
        try:
            stream = open_output(_RATE)
        except Exception as e:
            self._error = RuntimeError(f"speaker failed: {e}")
        try:
            while (item := self._audio.get()) is not self._DONE:
                if stop.requested() or self._error:
                    continue  # drop queued clips after Stop or after a failure
                sentence, samples, rate = item
                indicator.set_state("speaking")
                indicator.set_status("Speaking")
                indicator.set_caption(sentence)
                if self._clock is not None:
                    # The moment the first clip is handed to the open stream. You
                    # hear it about one buffer later (WASAPI keeps ~25 ms).
                    self._clock.mark("first_audio")
                try:
                    play(samples, rate, stream=stream)
                except Exception as e:  # e.g. headphones unplugged mid-answer
                    # Remember it so finish() reports it, instead of the reply
                    # being lost with no trace. The loop keeps draining the queue
                    # so the maker never waits on a dead player.
                    self._error = RuntimeError(f"speaker failed: {e}")
        finally:
            if stream is not None:
                try:
                    if not stream.stopped:
                        stream.stop()  # play out the last words, then close
                    stream.close()
                except Exception as e:
                    self._error = self._error or RuntimeError(f"speaker failed: {e}")

    def finish(self) -> None:
        """Wait until everything said so far has been spoken."""
        self._text.put(self._DONE)
        self._maker.join()
        self._player.join()
        if self._error:
            raise self._error


# How long a text reply stays readable; lives with the overlay that shows it.
reading_seconds = indicator.reading_seconds


class TextReply:
    """
    The silent stand-in for SentenceSpeaker (same say() and finish()): the
    reply appears as text under the capsule, word for word as the model writes
    it. Used whenever replies are not spoken (JARVIS_VOICE_REPLIES off, or a
    typed request with JARVIS_QUIET_WHEN_TYPED on).

    Why finish() doesn't wait: nothing is playing. The overlay itself keeps
    the reply on screen for its reading time after the conversation ends
    (indicator.set_reply), so Jarvis is ready for your next request at once.
    """

    def __init__(self, clock=None) -> None:
        self._clock = clock  # the request's timing.Clock: marked "first_text" (None = not timed)
        self.spoke = False
        self._parts: list[str] = []

    def say(self, sentence: str) -> None:
        if not sentence.strip() or stop.requested():
            return
        self._parts.append(sentence.strip())
        self.spoke = True
        self._show(" ".join(self._parts))

    def partial(self, unfinished: str) -> None:
        """
        The words so far of a sentence the model is still writing (2026-12-30).
        Text costs nothing to change, unlike speech, so there is no reason to
        hold a sentence back until its full stop: this puts the first words on
        screen 0.1-0.3 s sooner. Nothing is stored: say() follows with the
        whole sentence.
        """
        if unfinished.strip() and not stop.requested():
            self._show(" ".join([*self._parts, unfinished.strip()]))

    def _show(self, text: str) -> None:
        if self._clock is not None:
            self._clock.mark("first_text")  # the first words are about to show
        indicator.set_reply(text)
        if indicator.get_state() not in ("error", "stopped"):
            indicator.set_state("replying")

    def finish(self) -> None:
        """Nothing to wait for: the text is already on screen."""
