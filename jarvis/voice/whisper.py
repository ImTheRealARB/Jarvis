"""
whisper.py: loads the speech-to-text model (Whisper, through faster-whisper).

Why its own file: main.py starts this load in a background thread at the
very start, BEFORE it imports the brain and the tools. Loading the model is
mostly C++ code reading ~480 MB from disk onto the GPU, which runs while
Python imports everything else, so the ~2.5 s it takes stops adding to the
start. listener.py could not host it: importing listener imports the brain,
the very thing this load should run alongside.

    start_loading()  main.py, at once; returns immediately
    get()            Listener, when it needs the model; waits if still loading
    ready()          is it there yet? (never waits)
"""

import threading
import time

from jarvis import config

_loaded: dict = {}  # "model" or "error", set by the loading thread
_done = threading.Event()
_started = False
_start_lock = threading.Lock()


def load():
    """
    Load the model from the local cache, without the internet.

    By default faster-whisper asks Hugging Face on EVERY start whether the
    model changed. At login the network is often not up yet, and one failed
    check once crashed Jarvis at startup. `local_files_only=True` reads the
    copy already on disk (and loads about twice as fast). Only when the model
    has never been downloaded (a fresh install) do we fetch it, once, and say
    so; after that every start is offline.
    """
    if config.WHISPER_DEVICE == "cuda":
        # Whisper on the GPU needs NVIDIA's CUDA libraries; see jarvis/gpu.py.
        from jarvis.gpu import add_cuda_dlls

        add_cuda_dlls()
    from faster_whisper import WhisperModel

    compute = "float16" if config.WHISPER_DEVICE == "cuda" else "int8"
    try:
        return WhisperModel(
            config.WHISPER_MODEL, device=config.WHISPER_DEVICE, compute_type=compute, local_files_only=True,
        )
    except FileNotFoundError:
        # huggingface_hub's LocalEntryNotFoundError is a FileNotFoundError:
        # the model is not cached yet. Download it this one time.
        print(f"[voice] Whisper {config.WHISPER_MODEL} is not downloaded yet; downloading it once...")
        return WhisperModel(config.WHISPER_MODEL, device=config.WHISPER_DEVICE, compute_type=compute)


def warm(model) -> None:
    """
    Transcribe one second of silence. Used twice:
      - Once after a load. The FIRST transcription after a load sets up the
        GPU's code paths and took 0.44-0.63 s against 0.13 s for every later
        one (measured 2026-12-16, small.en on cuda), so without this your
        first command after each start paid it. Here it is paid in the
        background, during the start.
      - Each time you press the talk key (listener._LiveTranscript.wake_gpu).
        After ~12 s idle the GPU drops to its power-saving clock speed and a
        2 s command took 0.40 s (median of 6) instead of 0.19 s; this pass
        brings the clocks back up while you are still talking.
    """
    import numpy as np

    segments, _ = model.transcribe(np.zeros(16000, dtype=np.float32), language="en", beam_size=5, vad_filter=False)
    list(segments)  # transcribe() is lazy: the work happens while reading the result


def _warm_in_background(model) -> None:
    """
    The first-transcription warm-up, AFTER the model is handed out.
    It used to run before _done.set(), so "ready" waited 0.3-4.2 s for it
    (AUDIT-2026-12-17 M2). Now the start doesn't wait; if you speak within
    those seconds your first command just pays the warm-up itself, which is
    no worse than before. A failed warm-up (e.g. the GPU is busy) is only
    logged: the model itself loaded fine, so voice still works.
    """
    def run() -> None:
        started = time.monotonic()
        try:
            warm(model)
            print(f"[timing] Whisper warmed in {time.monotonic() - started:.1f}s (after ready)")
        except Exception as error:
            print(f"[voice] Whisper warm-up failed (voice still works): {error!r}")

    threading.Thread(target=run, daemon=True, name="whisper-warm").start()


def _run() -> None:
    try:
        started = time.monotonic()
        model = load()
        print(f"[timing] Whisper loaded in {time.monotonic() - started:.1f}s")
        _loaded["model"] = model
    except BaseException as error:  # handed to get(), which raises it where it is needed
        _loaded["error"] = error
    _done.set()  # "ready" no longer waits for the warm-up below
    if "model" in _loaded:
        _warm_in_background(_loaded["model"])


def start_loading() -> None:
    """Begin loading in a background thread (only once; later calls do nothing)."""
    global _started
    with _start_lock:
        if _started:
            return
        _started = True
    print(f"[voice] loading Whisper {config.WHISPER_MODEL} on {config.WHISPER_DEVICE}...")
    threading.Thread(target=_run, daemon=True, name="whisper-load").start()


def ready() -> bool:
    """Has the load finished (or failed)? Never waits."""
    return _done.is_set()


def get():
    """The loaded model; starts the load if nobody did, and waits for it. A failed load raises here."""
    start_loading()
    _done.wait()
    if "error" in _loaded:
        raise _loaded["error"]
    return _loaded["model"]
