"""
listener.py: Jarvis's ears. The "Jarvis" / "Hey Jarvis" voice loop.

The pipeline, step by step:
  1. WAKE WORD   Two detectors run on the mic all the time, locally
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
                 on your GPU (or CPU), primed with Ankith's common names.
  4. THINK       brain.ask() sends the text to DeepSeek and runs tools.
  5. SPEAK       audio.speak() reads the answer out.
  6. FOLLOW-UP   for a few seconds after answering, Jarvis keeps listening
                 without the wake word, so you can just keep talking.

Mic audio is 16,000 samples per second, 16-bit, mono: the format both
openWakeWord and Whisper expect. We read it in chunks of 1,280 samples
(80 milliseconds), the chunk size openWakeWord is built for.
"""

import queue
import re
import threading
import time
import uuid

from jarvis import config

if config.WHISPER_DEVICE == "cuda":
    # Whisper on the GPU needs NVIDIA's CUDA libraries; see jarvis/gpu.py.
    from jarvis.gpu import add_cuda_dlls

    add_cuda_dlls()

import numpy as np  # noqa: E402
import openwakeword  # noqa: E402
import requests  # noqa: E402
import sounddevice as sd  # noqa: E402
from faster_whisper import WhisperModel  # noqa: E402
from openwakeword.model import Model
from openwakeword.vad import VAD

from jarvis import brain, stop  # noqa: E402
from jarvis.tools import laptop  # noqa: E402
from jarvis.voice import audio, indicator  # noqa: E402

RATE = 16000
CHUNK = 1280  # 80 ms

# How long to wait for you to START talking after the chime / after a reply.
START_TIMEOUT_AFTER_WAKE = 5.0
START_TIMEOUT_FOLLOW_UP = 4.0
# How much silence means "you've finished the sentence" (from config, default 0.65 s).
END_SILENCE_SECONDS = config.END_SILENCE_SECONDS
MAX_UTTERANCE_SECONDS = 20.0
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
_INITIAL_PROMPT = (
    "Jarvis, Ankith, Bengaluru, Nifty, Sensex, GridCraft, Brave, "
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


class Listener:
    def __init__(self) -> None:
        print("[voice] loading wake word model (hey_jarvis)...")
        openwakeword.utils.download_models(["hey_jarvis"])  # no-op once downloaded
        self.wake = Model(wakeword_models=["hey_jarvis"], inference_framework="onnx")
        self.vad = VAD()

        print(f"[voice] loading Whisper {config.WHISPER_MODEL} on {config.WHISPER_DEVICE}...")
        compute = "float16" if config.WHISPER_DEVICE == "cuda" else "int8"
        self.whisper = WhisperModel(config.WHISPER_MODEL, device=config.WHISPER_DEVICE, compute_type=compute)

        # Bounded queue (~20 s max audio) prevents unbounded RAM growth if the
        # consumer ever pauses temporarily.
        self.frames: queue.Queue = queue.Queue(maxsize=250)
        self.session_id = str(uuid.uuid4())
        self.last_talk = 0.0
        self.heard_at = 0.0  # monotonic timestamp when user stopped talking
        self._last_frame_at = time.monotonic()  # detects sleep/resume or unplugged mics
        # The voice's first run on the GPU is slow (CUDA setup); later ones
        # ~0.2 s. Pay that cost now, not on your first question.
        audio.warm_up()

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

    # --- recording and transcription -------------------------------------
    def record_utterance(self, start_timeout: float, keep_queued: bool = False) -> str | None:
        """
        Record one spoken sentence and return it as text (None = silence).

        keep_queued=False throws away audio that arrived before now: after
        Jarvis speaks, that audio is Jarvis's own voice. keep_queued=True
        keeps it: right after the wake chime it holds the start of your
        command.
        """
        if not keep_queued:
            self._drain()
        self.vad.reset_states()
        chunks, started, silent_for, waited = [], False, 0.0, 0.0
        while True:
            try:
                chunk = self.frames.get(timeout=2.0)
            except queue.Empty:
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
        if failure:
            raise failure[0]

    def _check_stop(self, chunks: list, pattern: re.Pattern) -> None:
        # beam_size=1 is 2-3x faster during live barge-in stop detection.
        text = self._transcribe(chunks, hotwords="Jarvis stop", beam_size=1, use_prompt=False)
        if text and pattern.search(text):
            print(f"[voice] stop heard: {text!r}")
            stop.stop_everything()

    def converse(self, text: str | None = None) -> None:
        """
        One conversation. `text` is the command if you said it in the same
        breath as the name ("Jarvis, what's the time"); None means you only
        said the name, so we chime and listen for the command.
        """
        if config.WAKE_WEBHOOK:
            threading.Thread(target=self._wake_webhook, daemon=True).start()
        if time.monotonic() - self.last_talk > SESSION_GAP_SECONDS:
            self.session_id = str(uuid.uuid4())  # fresh conversation

        stopped = False
        try:
            if text is None:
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
                speaker = audio.SentenceSpeaker()
                self._listen_for_stop_while(lambda: self._respond(text, speaker))
                self.last_talk = time.monotonic()
                if stop.requested():
                    stopped = True
                    indicator.set_state("stopped")
                    indicator.set_status("Stopped")
                    indicator.set_caption("Stopped")
                    time.sleep(0.55)  # brief crimson feedback pulse on the HUD
                    break
                indicator.set_state("listening")
                indicator.set_status("Listening")
                indicator.set_caption("Listening for follow-up...")
                with laptop.ducked_volume():
                    text = self.record_utterance(START_TIMEOUT_FOLLOW_UP)
        finally:
            indicator.set_state("idle")
            indicator.set_caption("")
        if not stopped:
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
        while True:
            try:
                stream = sd.InputStream(
                    samplerate=RATE,
                    channels=1,
                    dtype="int16",
                    blocksize=CHUNK,
                    device=self._mic_device(),
                    callback=self._on_audio,
                )
                with stream:
                    self._last_frame_at = time.monotonic()
                    print("[voice] listening. Say 'Jarvis' or 'Hey Jarvis'.")
                    burst, before, in_speech, silent_for, heard_hey = [], [], False, 0.0, False
                    while True:
                        if _paused.is_set():
                            burst, before, in_speech, silent_for, heard_hey = [], [], False, 0.0, False
                            self._drain()
                            time.sleep(0.1)
                            if time.monotonic() - self._last_frame_at > 5.0:
                                raise RuntimeError("microphone stream stalled while paused")
                            continue

                        try:
                            chunk = self.frames.get(timeout=5.0)
                        except queue.Empty:
                            raise RuntimeError("microphone stream stalled (no audio for 5 s)")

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
