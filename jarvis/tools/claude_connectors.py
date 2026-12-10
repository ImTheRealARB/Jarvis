"""
claude_connectors.py: Jarvis asks Claude Code to use your connectors
(Gmail, Google Calendar, Google Drive) and reads the answer back.

Keeps ONE warm hidden Claude Code process running in stream-json mode,
restarts after 15 requests, kills its process tree cleanly on Stop/timeout,
and restarts once automatically if stdin hits a broken pipe.
"""

import json
import os
import queue
import shutil
import subprocess
import threading
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import psutil

from jarvis import config, stop
from jarvis.tools.schema import tool

_EXE = shutil.which("claude")
if not _EXE:
    raise SystemExit("JARVIS_CLAUDE_CONNECTORS is on but the Claude Code CLI (claude) is not installed.")

_GMAIL = "mcp__claude_ai_Gmail__"
_CAL = "mcp__claude_ai_Google_Calendar__"
_DRIVE = "mcp__claude_ai_Google_Drive__"

_ALLOWED = [
    *(_GMAIL + t for t in ["search_threads", "get_thread", "get_message", "list_labels",
                           "list_drafts", "get_draft", "create_draft", "update_draft"]),
    *(_CAL + t for t in ["list_calendars", "list_events", "search_events", "get_event",
                         "suggest_time", "create_event"]),
    *(_DRIVE + t for t in ["search_files", "list_recent_files", "get_file_metadata", "read_file_content"]),
]
_BLOCKED = [
    *(_GMAIL + t for t in ["send_message", "reply", "forward", "trash_message", "trash_thread",
                           "delete_draft", "delete_label"]),
    *(_CAL + t for t in ["delete_event", "respond_to_event", "update_event"]),
    *(_DRIVE + t for t in ["share_file", "trash_file", "update_file", "create_file", "copy_file"]),
]

_INSTRUCTIONS = (
    "You are the account helper for Jarvis, a personal voice assistant. Use the Gmail, Google Calendar and "
    "Google Drive tools to answer. Your answer is read aloud: under 60 words, plain sentences, no markdown, "
    "no lists, no URLs or IDs. Use calendarId 'primary' unless told otherwise. You may create Gmail drafts and "
    "calendar events, but never send, reply, forward, delete or share anything, and never add attendees. "
    "If a tool is refused, say what you could not do."
)

_TIMEOUT_SECONDS = 120
_RESTART_AFTER = 15


def _kill_tree(pid: int) -> None:
    # Each process is killed on its own, so one that already exited or that
    # Windows refuses does not leave the rest of the tree running.
    try:
        parent = psutil.Process(pid)
        family = parent.children(recursive=True) + [parent]
    except psutil.Error:
        return
    for proc in family:
        try:
            proc.kill()
        except psutil.Error:
            pass


# Claude Code's own error output (login expired, quota, crash) goes here,
# instead of being thrown away, so a failure can say WHY.
_ERR_LOG = config.DATA_DIR / "claude.log"


def _tail(path, start: int, lines: int = 5) -> str:
    """The last few non-empty lines written to `path` after byte `start`."""
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            f.seek(start)
            text = f.read()
    except OSError:
        return ""
    kept = [line.strip() for line in text.splitlines() if line.strip()]
    return " | ".join(kept[-lines:])


class _ClaudeSession:
    """One hidden Claude Code process we can send requests to, one at a time."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._process = None
        self._events: queue.Queue = queue.Queue()
        self._requests = 0
        self._errlog = None  # the open data/claude.log while a process runs
        self._err_start = 0

    def _start(self) -> None:
        env = dict(os.environ)
        env.pop("CLAUDE_CODE_DESKTOP_APP_VERSION", None)
        self._errlog = open(_ERR_LOG, "a", encoding="utf-8")
        self._errlog.write(f"--- connector session started {datetime.now():%Y-%m-%d %H:%M:%S}\n")
        self._errlog.flush()
        self._err_start = self._errlog.tell()  # only this session's lines go in error messages
        self._process = subprocess.Popen(
            [
                _EXE, "-p", "--model", "haiku",
                "--input-format", "stream-json", "--output-format", "stream-json", "--verbose",
                "--tools", "",
                "--allowedTools", ",".join(_ALLOWED),
                "--disallowedTools", ",".join(_BLOCKED),
                "--append-system-prompt", _INSTRUCTIONS,
                "--no-session-persistence",
            ],
            cwd=config.DATA_DIR,
            env=env,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._errlog,
            text=True, encoding="utf-8",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        self._events = queue.Queue()
        threading.Thread(target=self._read, args=(self._process, self._events), daemon=True, name="claude-read").start()
        self._requests = 0
        print("[claude] connector session started")

    @staticmethod
    def _read(process, events: queue.Queue) -> None:
        for line in process.stdout:
            try:
                events.put(json.loads(line))
            except json.JSONDecodeError:
                continue
        events.put(None)

    def _stop(self) -> None:
        if self._process and self._process.poll() is None:
            _kill_tree(self._process.pid)
        self._process = None
        if self._errlog:
            self._errlog.close()
            self._errlog = None

    def _send(self, payload: str) -> None:
        try:
            self._process.stdin.write(payload)
            self._process.stdin.flush()
        except (BrokenPipeError, OSError):
            # Pipe died between requests: restart cleanly once and retry.
            self._stop()
            self._start()
            self._process.stdin.write(payload)
            self._process.stdin.flush()

    def ask(self, text: str) -> str:
        with self._lock:
            if self._process is None or self._process.poll() is not None or self._requests >= _RESTART_AFTER:
                self._stop()
                self._start()
            self._requests += 1
            now = datetime.now(ZoneInfo(config.TIMEZONE)).strftime("%A %d %B %Y, %I:%M %p")
            message = {"type": "user", "message": {"role": "user", "content": f"(Now: {now}, {config.TIMEZONE}.) {text}"}}
            self._send(json.dumps(message) + "\n")

            deadline = time.monotonic() + _TIMEOUT_SECONDS
            while True:
                if stop.requested():
                    # Kill the hung request immediately so _lock is freed and stale
                    # output never leaks into the next question.
                    self._stop()
                    return "Stopped by the user."
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    self._stop()
                    raise TimeoutError(f"Claude Code gave no answer in {_TIMEOUT_SECONDS} s")
                try:
                    event = self._events.get(timeout=min(0.2, remaining))
                except queue.Empty:
                    continue
                if event is None:
                    self._stop()
                    why = _tail(_ERR_LOG, self._err_start)
                    raise RuntimeError(
                        "the Claude Code process ended unexpectedly"
                        + (f": {why}" if why else " (no error output; see data/claude.log)")
                    )
                if event.get("type") == "assistant":
                    for part in event["message"].get("content", []):
                        if part.get("type") == "tool_use":
                            print(f"[claude] connector tool: {part['name']}")
                if event.get("type") == "result":
                    if event.get("is_error"):
                        raise RuntimeError(f"Claude Code error: {event.get('result')}")
                    return event.get("result") or ""


_session = _ClaudeSession()


def warm_up() -> None:
    """Start the process in the background at launch, so the first real request skips boot."""

    def run():
        try:
            _session.ask("Reply with just: ready")
        except Exception as e:
            print(f"[claude] warm-up failed: {e}")

    threading.Thread(target=run, daemon=True, name="claude-warmup").start()


def ask_my_accounts(request: str) -> str:
    return _session.ask(request)


TOOLS = [
    (
        tool(
            "ask_my_accounts",
            "Ask Claude, which has the user's Gmail, Google Calendar and Google Drive connected. Use for "
            "anything about their email, schedule/meetings/events, or Drive files: reading, searching, "
            "summarising, drafting an email, adding a calendar event. Slow (20-40 s). It cannot send emails.",
            {"request": {"type": "string", "description": "The full request in plain words, with any names, dates and details"}},
            ["request"],
        ),
        ask_my_accounts,
    ),
]
