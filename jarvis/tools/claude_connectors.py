"""
claude_connectors.py: Jarvis asks Claude Code to use your connectors
(Gmail, Google Calendar, Google Drive) and reads the answer back.

Keeps ONE hidden Claude Code process in stream-json mode, started on the
first account question and closed after 10 idle minutes; restarts after 15
requests, kills its process tree cleanly on Stop/timeout, and restarts once
automatically if stdin hits a broken pipe.

Why it is kept SLIM (measured 2026-12-16): a plain `claude -p` loads every
tool server and plugin the owner has installed for his own coding: 41
servers, 771 tool descriptions, 11 processes and 2.5 GB of memory (one
trading server alone held 1.4 GB). The model reads all 771 tool
descriptions on every request, so the "ready" warm-up alone cost $0.63 of
his Claude plan, and each real question about as much. With only the three
Google connectors: 55 tools, 3 processes, 600 MB, and $0.016 a question.
Claude Code cannot be told "only these servers" for claude.ai connectors
(allow-lists drop them too), so the others are DENIED by name. Their names
are learned: each session reports which servers it loaded, and any that
are not Gmail, Calendar or Drive go into data/claude_skip.json, so they
are skipped from the next start on (see _learn_skips).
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
                           "list_drafts", "get_draft", "create_draft", "update_draft",
                           # labels only tag mail and can be taken off again: harmless
                           "create_label", "label_message", "label_thread", "unlabel_message",
                           "unlabel_thread"]),
    *(_CAL + t for t in ["list_calendars", "list_events", "search_events", "get_event",
                         "suggest_time"]),
    *(_DRIVE + t for t in ["search_files", "list_recent_files", "get_file_metadata", "read_file_content",
                           # making a new file or a copy changes nothing that exists
                           "create_file", "copy_file"]),
]
_BLOCKED = [
    *(_GMAIL + t for t in ["send_message", "reply", "forward", "trash_message", "trash_thread",
                           "delete_draft", "delete_label"]),
    *(_CAL + t for t in ["delete_event", "respond_to_event", "update_event",
                         # an event with guests makes Google email them, and this process reads
                         # mail from strangers: desktop.new_calendar_event does it instead
                         "create_event"]),
    *(_DRIVE + t for t in ["share_file", "trash_file", "update_file"]),
]

_INSTRUCTIONS = (
    "You are the account helper for Jarvis, a personal voice assistant. Use the Gmail, Google Calendar and "
    "Google Drive tools to answer. Your answer is read aloud: under 60 words, plain sentences, no markdown, "
    "no lists, no URLs or IDs. Use calendarId 'primary' unless told otherwise. You may create Gmail drafts and labels, "
    "label emails, and create or copy Drive files, but never send, reply, forward, delete or share anything, and never create calendar events. "
    "If a tool is refused, say what you could not do."
)

_TIMEOUT_SECONDS = 120
_RESTART_AFTER = 15
# The hidden process holds ~600 MB while it waits. Account questions come a
# few times a day, so it is closed after this long without one and started
# again (~4-20 s, inside a tool that already takes 20-40 s) when needed.
_IDLE_CLOSE_SECONDS = 600

# The only tool servers the hidden Claude Code needs (see the module doc).
_WANTED_SERVERS = {"claude.ai Gmail", "claude.ai Google Calendar", "claude.ai Google Drive"}
_SKIP_FILE = config.DATA_DIR / "claude_skip.json"


def _skipped_servers() -> list[str]:
    """Server names learned earlier that the hidden process must not load."""
    try:
        names = json.loads(_SKIP_FILE.read_text(encoding="utf-8"))
        if not isinstance(names, list) or not all(isinstance(name, str) for name in names):
            raise ValueError("expected a list of names")
    except FileNotFoundError:
        return []
    except ValueError as e:  # also covers broken JSON and broken UTF-8
        # Safe to start again from an empty list: Jarvis wrote this file itself
        # and _learn_skips rebuilds it in the next session. Until then that one
        # session is slower to start, which beats no Gmail at all.
        print(f"[claude] {_SKIP_FILE.name} is damaged ({e}); learning it again")
        return []
    return names


def _slim_settings() -> str:
    """Extra Claude Code settings for the hidden process: no hooks, no other servers."""
    return json.dumps({
        "disableAllHooks": True,  # the owner's coding hooks have no business here
        "deniedMcpServers": [{"serverName": name} for name in _skipped_servers()],
    })


def _learn_skips(loaded: list[str]) -> bool:
    """
    Add any loaded server Jarvis does not need to data/claude_skip.json.
    Returns True when something new was added (the session should restart).
    """
    known = set(_skipped_servers())
    extra = sorted(set(loaded) - _WANTED_SERVERS - known)
    if not extra:
        return False
    _SKIP_FILE.write_text(json.dumps(sorted(known | set(extra)), indent=1), encoding="utf-8")
    print(f"[claude] the hidden Claude Code loaded {len(extra)} tool servers Jarvis doesn't use; "
          f"skipping them from the next start: {', '.join(extra)}")
    return True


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
        self._idle_timer: threading.Timer | None = None

    def _start(self) -> None:
        try:
            self._launch()
        except Exception:
            self._stop()  # closes the log file opened just before the failure
            raise

    def _launch(self) -> None:
        env = dict(os.environ)
        env.pop("CLAUDE_CODE_DESKTOP_APP_VERSION", None)
        config.rotate_log(_ERR_LOG)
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
                "--settings", _slim_settings(),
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
        # `with` closes our end of the pipe when the process ends. Done here,
        # by the only thread that reads it: closing a pipe while another
        # thread is reading from it can hang.
        with process.stdout:
            for line in process.stdout:
                try:
                    events.put(json.loads(line))
                except json.JSONDecodeError:
                    continue
        events.put(None)

    def _stop(self) -> None:
        """End the process and give everything back to Windows: memory, pipes, log file."""
        process, self._process = self._process, None
        if process is not None:
            if process.poll() is None:
                _kill_tree(process.pid)
            try:
                # kill() only asks; wait() collects the ended process, so
                # Windows can forget it. Takes milliseconds after a kill.
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                print(f"[claude] the hidden Claude Code (PID {process.pid}) is still running 2 s after being killed")
            try:
                process.stdin.close()
            except OSError:
                pass  # unsent text for a process that is gone: nothing to save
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

    def _close_if_idle(self) -> None:
        """Called by the idle timer: close the process unless a request is running."""
        if self._lock.acquire(blocking=False):
            try:
                if self._process is not None:
                    print(f"[claude] connector session closed after {_IDLE_CLOSE_SECONDS // 60} idle minutes")
                    self._stop()
            finally:
                self._lock.release()

    def ask(self, text: str) -> str:
        with self._lock:
            if self._idle_timer is not None:
                self._idle_timer.cancel()
            try:
                return self._ask(text)
            finally:
                self._idle_timer = threading.Timer(_IDLE_CLOSE_SECONDS, self._close_if_idle)
                self._idle_timer.daemon = True
                self._idle_timer.start()

    def _ask(self, text: str) -> str:
        # The caller (ask) holds self._lock.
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
            if event.get("type") == "system" and event.get("subtype") == "init":
                loaded = [server["name"] for server in event.get("mcp_servers", [])]
                if _learn_skips(loaded):
                    self._requests = _RESTART_AFTER  # restart slim before the next question
            if event.get("type") == "assistant":
                for part in event["message"].get("content", []):
                    if part.get("type") == "tool_use":
                        print(f"[claude] connector tool: {part['name']}")
            if event.get("type") == "result":
                if event.get("is_error"):
                    # E.g. the 5-hour usage limit. Don't keep ~600 MB around for
                    # ten minutes for a session that just failed.
                    self._stop()
                    raise RuntimeError(f"Claude Code error: {event.get('result')}")
                return event.get("result") or ""


_session = _ClaudeSession()


def ask_my_accounts(request: str) -> str:
    return _session.ask(request)


TOOLS = [
    (
        tool(
            "ask_my_accounts",
            "Ask Claude, which has the user's Gmail, Google Calendar and Google Drive connected. Use for "
            "anything about their email, schedule/meetings/events, or Drive files: reading, searching, "
            "summarising, drafting an email. Slow (20-40 s). It cannot send emails or add calendar events.",
            {"request": {"type": "string", "description": "The full request in plain words, with any names, dates and details"}},
            ["request"],
        ),
        ask_my_accounts,
    ),
]
