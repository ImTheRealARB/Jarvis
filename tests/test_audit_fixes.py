"""
Regression tests for the fixes from the 2026-12-10 audit (AUDIT.md).
Each test is named after the finding it guards (H1 = high #1, M4 = medium #4...),
so a failure points straight at the audit entry that explains it.
"""

import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from unittest.mock import MagicMock

import psutil
import pytest

ROOT = Path(__file__).resolve().parent.parent


class FakeStream:
    """Stands in for a sounddevice output stream: records what was done to it."""

    opened: list = []

    def __init__(self, rate=24000):
        self.samplerate, self.stopped, self.closed = float(rate), False, False
        self.written, self.aborted = 0, False
        FakeStream.opened.append(self)

    def start(self):
        self.stopped = False

    def write(self, block):
        self.written += len(block)

    def abort(self):
        self.aborted = self.stopped = True

    def stop(self):
        self.stopped = True

    def close(self):
        self.closed = True


@pytest.fixture(autouse=True)
def fake_speaker(monkeypatch):
    """No test opens the real speaker."""
    from jarvis.voice import audio

    FakeStream.opened = []
    monkeypatch.setattr(audio, "open_output", lambda rate=24000: FakeStream(rate))
    return FakeStream


def _finishes_within(fn, seconds: float):
    """Run fn in a thread; return (finished_in_time, exception_or_None)."""
    result: list = []

    def run():
        try:
            fn()
            result.append(None)
        except BaseException as e:  # hand any error back to the test
            result.append(e)

    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(seconds)
    return (not t.is_alive()), (result[0] if result else None)


# --- H1: desktop snapshots no longer deadlock on a full pipe ------------------
def test_h1_desktop_run_reads_large_output_without_hanging():
    from jarvis.tools import desktop

    started = time.monotonic()
    # 70 KB is far past the ~4 KB Windows pipe buffer that used to deadlock.
    out = desktop._run(sys.executable, ["-c", "print('x' * 70000)"], timeout_s=20)
    assert time.monotonic() - started < 10
    assert out.count("x") >= min(70000, desktop._MAX_OUTPUT_CHARS) - 10


def test_h1_desktop_run_still_honours_stop():
    from jarvis import stop
    from jarvis.tools import desktop

    stop.stop_everything()
    try:
        started = time.monotonic()
        out = desktop._run(sys.executable, ["-c", "import time; time.sleep(30)"], timeout_s=60)
        assert out == "Stopped by the user."
        assert time.monotonic() - started < 5
    finally:
        stop.clear()


# --- L9: killing a process tree survives AccessDenied -----------------------
@pytest.mark.parametrize("module", ["jarvis.tools.desktop", "jarvis.tools.claude_code"])
def test_l9_kill_tree_survives_access_denied(monkeypatch, module):
    import importlib

    mod = importlib.import_module(module)
    refused = MagicMock()
    refused.kill.side_effect = psutil.AccessDenied(1)
    parent = MagicMock()
    parent.children.return_value = [refused]
    monkeypatch.setattr(mod.psutil, "Process", lambda pid: parent)
    mod._kill_tree(1234)  # must not raise
    parent.kill.assert_called_once()  # the rest of the tree is still killed


# --- H5: Whisper loads from the local cache, downloading only if missing ----
def test_h5_whisper_loads_offline_first(monkeypatch):
    faster_whisper = pytest.importorskip("faster_whisper")
    from jarvis.voice import whisper
    calls = []
    monkeypatch.setattr(faster_whisper, "WhisperModel", lambda *a, **k: calls.append(k) or "model")
    assert whisper.load() == "model"
    assert calls == [calls[0]] and calls[0]["local_files_only"] is True


def test_h5_whisper_downloads_once_when_not_cached(monkeypatch):
    faster_whisper = pytest.importorskip("faster_whisper")
    from huggingface_hub.errors import LocalEntryNotFoundError

    from jarvis.voice import whisper

    calls = []

    def fake(*a, **k):
        calls.append(k)
        if k.get("local_files_only"):
            raise LocalEntryNotFoundError("not cached")
        return "model"

    monkeypatch.setattr(faster_whisper, "WhisperModel", fake)
    assert whisper.load() == "model"
    assert [c.get("local_files_only", False) for c in calls] == [True, False]


# --- H4: a missing .env key is written to the log, not lost -----------------
def test_h4_missing_setting_lands_in_the_log(tmp_path):
    # Run a copy of main.py from a temp folder, so its log goes to tmp/data.
    # The single-instance lock is faked out: the real Jarvis may be running.
    # --no-voice: even if this test ever broke, the copy could not open the
    # microphone or install keyboard hooks (AUDIT-2026-12-17 H5).
    (tmp_path / "main.py").write_text((ROOT / "main.py").read_text(encoding="utf-8"), encoding="utf-8")
    runner = (
        "import ctypes, runpy, sys\n"
        "k = ctypes.windll.kernel32\n"
        "k.CreateMutexW = lambda *a: 1\n"
        "k.GetLastError = lambda: 0\n"
        f"sys.argv = [{str(tmp_path / 'main.py')!r}, '--no-voice']\n"
        f"runpy.run_path({str(tmp_path / 'main.py')!r}, run_name='__main__')\n"
    )
    env = {k: v for k, v in os.environ.items() if k not in ("OPENCODE_GO_API_KEY", "JARVIS_OWNER_NAME")}
    env["PYTHONPATH"] = str(ROOT)
    # Read no settings file at all. Without this, config.py loaded the
    # project's real .env (in the main checkout), put the removed keys back,
    # and a second, live Jarvis ran until the 60 s timeout (AUDIT-2026-12-17 H5).
    env["JARVIS_ENV_FILE"] = ""
    done = subprocess.run([sys.executable, "-c", runner], env=env, capture_output=True, text=True, timeout=60)
    assert done.returncode != 0
    log = (tmp_path / "data" / "jarvis.log").read_text(encoding="utf-8")
    assert "Missing required setting" in log


# --- H2: a Stop does not silence the next alarm ------------------------------
def test_h2_stop_is_cleared_when_the_conversation_ends(monkeypatch):
    listener = pytest.importorskip("jarvis.voice.listener")
    from jarvis import stop

    lis = object.__new__(listener.Listener)
    lis.last_talk, lis.session_id = 0.0, ""
    lis._grab_screen = lambda **_: None
    lis._listen_for_stop_while = lambda job: stop.stop_everything()  # Stop mid-answer

    class Quiet:
        spoke = False

        def __init__(self, clock=None):  # the real speakers take the request's timing clock
            pass

        def say(self, _):
            pass

        def finish(self):
            pass

    monkeypatch.setattr(listener.audio, "SentenceSpeaker", Quiet)
    monkeypatch.setattr(listener.audio, "TextReply", Quiet)
    monkeypatch.setattr(listener.audio, "play", lambda *a, **k: None)
    monkeypatch.setattr(listener.time, "sleep", lambda s: None)
    try:
        lis.converse("what's the weather", trigger="typed")
        assert not stop.requested()  # the next reminder will make a sound
    finally:
        stop.clear()


# --- H3 / M4: speaker failures are reported, never a silent freeze -----------
def test_h3_voice_load_failure_is_loud_and_does_not_freeze(monkeypatch):
    from jarvis.voice import audio

    def broken():
        raise RuntimeError("Voice model missing")

    monkeypatch.setattr(audio, "_get_kokoro", broken)
    with pytest.raises(RuntimeError):
        audio.warm_up()  # fails at startup, on the calling thread

    speaker = audio.SentenceSpeaker()
    speaker.say("Hello there.")
    finished, error = _finishes_within(speaker.finish, 5)
    assert finished, "finish() hung after a voice failure"
    assert isinstance(error, RuntimeError)


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_h3_maker_always_tells_the_player_it_is_done(monkeypatch):
    from jarvis.voice import audio

    def dies(_):
        raise SystemExit("an error the maker does not catch")

    monkeypatch.setattr(audio, "_to_samples", dies)
    speaker = audio.SentenceSpeaker()
    speaker.say("Hello there.")
    finished, _ = _finishes_within(speaker.finish, 5)
    assert finished, "finish() hung because the maker died without its done marker"


def test_m4_speaker_failure_mid_answer_is_reported(monkeypatch):
    from jarvis.voice import audio

    monkeypatch.setattr(audio, "_to_samples", lambda text: ([0.1] * 10, 24000))

    def unplugged(*a, **k):
        raise OSError("device unavailable")

    monkeypatch.setattr(audio, "play", unplugged)
    speaker = audio.SentenceSpeaker()
    speaker.say("One.")
    speaker.say("Two.")
    finished, error = _finishes_within(speaker.finish, 5)
    assert finished
    assert isinstance(error, RuntimeError) and "speaker failed" in str(error)


# --- M2: Stop works while waiting for the model's first byte -----------------
def test_m2_stop_while_waiting_for_the_model(monkeypatch):
    from jarvis import brain, stop

    closed = threading.Event()

    class SlowStream:
        def close(self):
            closed.set()

    def slow_stream(session, **_):
        time.sleep(1.0)  # a server that takes its time to answer
        return SlowStream()

    monkeypatch.setattr(brain.llm, "stream", slow_stream)
    threading.Timer(0.2, stop.stop_everything).start()
    try:
        started = time.monotonic()
        assert brain._open_stream("s", model="m", messages=[]) is None
        assert time.monotonic() - started < 0.6  # gave up at Stop, not at the answer
        assert closed.wait(3), "the abandoned request was never closed"
    finally:
        stop.clear()


def test_m2_errors_from_the_model_still_raise(monkeypatch):
    from jarvis import brain

    def fails(session, **_):
        raise ConnectionError("no internet")

    monkeypatch.setattr(brain.llm, "stream", fails)
    with pytest.raises(ConnectionError):
        brain._open_stream("s", model="m", messages=[])


# --- M6: a browser script that timed out is not run a second time -----------
def test_m6_browse_does_not_rerun_a_script_after_a_timeout(monkeypatch):
    from jarvis.tools import browse

    runs = []

    def times_out(code, timeout_s, reply, tab=None):
        runs.append(code)
        raise TimeoutError("no answer")

    monkeypatch.setattr(browse, "_connect", lambda: None)
    monkeypatch.setattr(browse, "_run_once", times_out)
    monkeypatch.setattr(browse.asyncio, "run_coroutine_threadsafe", lambda coro, loop: (coro.close(), MagicMock())[1])
    with pytest.raises(RuntimeError, match="not run again"):
        browse._execute("click send")
    assert runs == ["click send"]  # once, never twice


def test_m6_browse_retries_a_failed_connection(monkeypatch):
    from jarvis.tools import browse

    attempts = []

    def flaky_connect():
        attempts.append(1)
        if len(attempts) == 1:
            raise ConnectionError("server not up yet")

    monkeypatch.setattr(browse, "_connect", flaky_connect)
    monkeypatch.setattr(browse, "_run_once", lambda code, timeout_s, reply, tab=None: "ok")
    monkeypatch.setattr(browse.asyncio, "run_coroutine_threadsafe", lambda coro, loop: (coro.close(), MagicMock())[1])
    assert browse._execute("read title") == "ok"
    assert len(attempts) == 2


# --- Stop ends a browser script, not just the waiting for it -----------------
def _browse_with_fake_session(monkeypatch):
    """The real queue and Stop code, talking to a stand-in for the Browse server."""
    import asyncio

    # Connecting for real loads this library (about a second). The connection is
    # faked below, so load it here: otherwise the first script would, and a test
    # that times Stop would be timing the loading instead.
    import mcp.types  # noqa: F401

    from jarvis.tools import browse

    started, notices = [], []

    class Session:
        _request_id = 7

        async def call_tool(self, _name, args):
            started.append(args["code"])
            if args["code"] == "forever":
                await asyncio.sleep(60)
            return MagicMock(isError=False, content=[MagicMock(text="done")])

        async def send_notification(self, notice):
            notices.append(notice.root.params.requestId)

    async def serve():
        browse._requests = asyncio.Queue()
        while True:
            code, timeout_ms, reply, tab = await browse._requests.get()
            if not reply.cancelled():
                await browse._call(Session(), code, timeout_ms, reply, tab)

    async def start():
        task = asyncio.create_task(serve())
        await asyncio.sleep(0)  # let it make its queue
        return task

    task = asyncio.run_coroutine_threadsafe(start(), browse._loop).result(5)
    monkeypatch.setattr(browse, "_connect", lambda: None)
    return browse, started, notices, lambda: browse._loop.call_soon_threadsafe(task.cancel)


def test_stop_cancels_the_running_browser_script_and_the_next_one_works(monkeypatch):
    from jarvis import stop

    browse, started, notices, close = _browse_with_fake_session(monkeypatch)
    stop.clear()
    threading.Timer(0.2, stop.stop_everything).start()
    try:
        begun = time.monotonic()
        with pytest.raises(RuntimeError, match="Stopped by the user"):
            browse._execute("forever")
        assert time.monotonic() - begun < 1
        stop.clear()  # a new request
        assert browse._execute("next") == "done"
        assert notices == [7]  # Browse was told which script to end
        assert started == ["forever", "next"]
    finally:
        stop.clear()
        close()


def test_a_script_is_not_started_after_stop(monkeypatch):
    from jarvis import stop

    browse, started, _, close = _browse_with_fake_session(monkeypatch)
    stop.stop_everything()  # pressed while Jarvis was still connecting to the browser
    try:
        with pytest.raises(RuntimeError, match="Stopped by the user"):
            browse._execute("too late")
        assert started == []
    finally:
        stop.clear()
        close()


# --- M9: Claude connector errors say why -------------------------------------
def test_m9_connector_error_includes_its_error_output(tmp_path):
    from jarvis.tools import claude_connectors

    log = tmp_path / "claude.log"
    log.write_text("old session noise\n", encoding="utf-8")
    start = log.stat().st_size
    with open(log, "a", encoding="utf-8") as f:
        f.write("\nError: not logged in. Run claude /login\n")
    assert claude_connectors._tail(log, start) == "Error: not logged in. Run claude /login"


# --- M5: audio devices can be re-scanned ------------------------------------
def test_m5_reset_devices_restarts_portaudio(monkeypatch):
    from jarvis.voice import audio

    calls = []
    monkeypatch.setattr(audio.sd, "_terminate", lambda: calls.append("terminate"))
    monkeypatch.setattr(audio.sd, "_initialize", lambda: calls.append("initialize"))
    audio.reset_devices()
    assert calls == ["terminate", "initialize"]


# --- L2: a damaged orb.json does not kill the overlay ------------------------
@pytest.mark.parametrize("content", ["{not json", '{"x": 5}', '["a list"]'])
def test_l2_damaged_orb_position_file_is_ignored(monkeypatch, tmp_path, content):
    from jarvis.voice import indicator

    bad = tmp_path / "orb.json"
    bad.write_text(content, encoding="utf-8")
    monkeypatch.setattr(indicator, "_ORB_POS", bad)
    assert indicator._load_orb_pos() is None


# --- M1: one speaker stream per reply; Stop aborts it ------------------------
def test_m1_one_stream_for_the_whole_reply(monkeypatch, fake_speaker):
    from jarvis.voice import audio

    monkeypatch.setattr(audio, "_to_samples", lambda text: (audio.np.full(2400, 0.1, audio.np.float32), 24000))
    speaker = audio.SentenceSpeaker()
    for sentence in ("One.", "Two.", "Three."):
        speaker.say(sentence)
    speaker.finish()
    assert len(fake_speaker.opened) == 1  # not one per sentence
    stream = fake_speaker.opened[0]
    assert stream.written == 3 * 2400 and stream.closed and not stream.aborted


def test_m1_stop_aborts_the_buffered_audio(fake_speaker):
    from jarvis import stop
    from jarvis.voice import audio

    long_clip = audio.np.full(24000 * 5, 0.1, audio.np.float32)
    threading.Timer(0.05, stop.stop_everything).start()

    class SlowStream(FakeStream):
        def write(self, block):
            time.sleep(0.01)  # a real stream blocks while its buffer is full
            super().write(block)

    stream = SlowStream()
    try:
        audio.play(long_clip, stream=stream)
        assert stream.aborted and stream.written < len(long_clip)
    finally:
        stop.clear()


def test_m1_a_lone_sound_opens_and_closes_its_own_stream(fake_speaker):
    from jarvis.voice import audio

    audio.play(audio.DONE_CHIME, interruptible=False)
    (stream,) = fake_speaker.opened
    assert stream.written == len(audio.DONE_CHIME) and stream.closed and not stream.aborted


# --- M7: a long first sentence starts at its first comma ---------------------
def test_m7_first_clause_split():
    from jarvis.voice.audio import first_clause_split

    long = "Nifty closed at 24,310, up 0.4 percent, led by banks and IT stocks today."
    assert first_clause_split(long) == ["Nifty closed at 24,310,", "up 0.4 percent, led by banks and IT stocks today."]
    assert first_clause_split("It's 7 PM, sir.") == ["It's 7 PM, sir."]  # short: left alone
    no_comma = "This sentence has many words but not a single comma anywhere in it."
    assert first_clause_split(no_comma) == [no_comma]


def test_m7_only_the_first_sentence_is_split(monkeypatch):
    from jarvis.voice import audio

    made = []
    monkeypatch.setattr(audio, "_to_samples", lambda text: made.append(text) or (audio.np.zeros(0), 24000))
    speaker = audio.SentenceSpeaker()
    long = "Nifty closed at 24,310, up 0.4 percent, led by banks and IT stocks today."
    speaker.say(long)
    speaker.say(long)
    speaker.finish()
    assert made == ["Nifty closed at 24,310,", "up 0.4 percent, led by banks and IT stocks today.", long]


# --- M3: push-to-talk keeps the end of your last word -----------------------
def test_m3_audio_just_after_release_is_kept():
    listener = pytest.importorskip("jarvis.voice.listener")
    import queue

    import numpy as np

    lis = object.__new__(listener.Listener)
    lis.frames, lis.events = queue.Queue(), queue.Queue()
    lis._last_frame_at = time.monotonic()
    # The speech detector, faked as hearing nothing (push-to-talk runs it since
    # the live transcription of 2026-12-16).
    lis.vad = type("Vad", (), {"reset_states": lambda self: None, "predict": lambda self, chunk: 0.0})()
    got = []
    lis._transcribe = lambda chunks, **_: got.append(len(chunks)) or "hello"
    lis.events.put("send")  # the key is already up

    def late_mic():  # the last word's final block arrives 80 ms after release
        time.sleep(0.08)
        lis.frames.put(np.zeros(listener.CHUNK, np.int16))

    threading.Thread(target=late_mic, daemon=True).start()
    assert lis._record_held() == "hello"
    assert got == [1]


# --- Startup: the speech detector loads without scikit-learn -----------------
def test_startup_vad_loads_without_sklearn():
    # A fresh interpreter, so modules other tests imported don't count.
    code = (
        "import sys, numpy as np\n"
        "from jarvis.voice import listener\n"
        "vad = listener._load_vad_class()()\n"
        "assert 0.0 <= vad.predict(np.zeros(1280, np.int16)) <= 1.0\n"
        "loaded = [m for m in sys.modules if m.split('.')[0] in ('sklearn', 'openwakeword', 'mcp')]\n"
        "print(loaded)\n"
    )
    env = dict(os.environ, PYTHONPATH=str(ROOT), OPENCODE_GO_API_KEY="test", JARVIS_OWNER_NAME="Test")
    done = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr[-800:]
    assert done.stdout.strip().splitlines()[-1] == "[]"
