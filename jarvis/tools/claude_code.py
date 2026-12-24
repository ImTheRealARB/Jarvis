"""
claude_code.py: Jarvis hands coding or file tasks to Claude Code in background jobs.
"""

import os
import shutil
import subprocess
import threading
from pathlib import Path

import psutil

from jarvis.tools.claude_connectors import _slim_settings
from jarvis.tools.schema import tool

_EXE = shutil.which("claude")
if not _EXE:
    raise SystemExit("JARVIS_ALLOW_DESKTOP is on but the Claude Code CLI (claude) is not installed.")

_DEFAULT_FOLDER = Path.home() / "Documents"
_MODELS = {"haiku", "sonnet"}
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_TIMEOUT_SECONDS = 30 * 60

_jobs: dict[int, dict] = {}
_lock = threading.Lock()


def _run_job(job_id: int) -> None:
    with _lock:
        job = _jobs[job_id]
        model, folder, task = job["model"], job["folder"], job["task"]

    env = dict(os.environ)
    env.pop("CLAUDE_CODE_DESKTOP_APP_VERSION", None)
    try:
        process = subprocess.Popen(
            [_EXE, "-p", "--model", model, "--permission-mode", "acceptEdits", "--output-format", "text",
             # The same trimmed settings the account helper uses: no hooks, and
             # none of the other tool servers it has learned to skip. Without
             # this every job loaded all of them (measured there: 2.5 GB).
             "--settings", _slim_settings()],
            cwd=folder,
            env=env,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            creationflags=_NO_WINDOW,
        )
    except OSError as e:
        # Nothing started, so say why. Unhandled, this thread died and the job
        # showed "running" for ever.
        with _lock:
            if job["status"] == "running":
                job["status"], job["result"] = "failed", f"Claude Code could not start: {e}"
        print(f"[jarvis] Claude Code job {job_id} could not start: {e}")
        return
    with _lock:
        job["process"] = process
        already_stopped = job["status"] == "stopped"
    if already_stopped:  # between "start" and the process being up; communicate() below then ends at once
        _kill_tree(process.pid)
    try:
        stdout, stderr = process.communicate(task, timeout=_TIMEOUT_SECONDS)
        output = (stdout or stderr or "").strip()
        with _lock:
            if job["status"] == "running":
                job["status"] = "done" if process.returncode == 0 else "failed"
                job["result"] = output[-3000:]
    except subprocess.TimeoutExpired:
        _kill_tree(process.pid)
        process.communicate()  # collects the killed process and closes its pipes
        with _lock:
            job["status"], job["result"] = "failed", "Timed out after 30 minutes."
    with _lock:
        job["process"] = None  # ended: nothing left to stop
        final_status = job["status"]
    print(f"[jarvis] Claude Code job {job_id} {final_status}")


def _kill_tree(pid: int) -> None:
    """End a process and everything it started (claude runs through cmd.exe)."""
    # Each process is killed on its own: one that already exited
    # (NoSuchProcess) or that Windows refuses (AccessDenied) must not stop the
    # rest of the tree from being killed, or crash the caller.
    try:
        parent = psutil.Process(pid)
        family = parent.children(recursive=True) + [parent]
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return
    for process in family:
        try:
            process.kill()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass


def claude_code_stop(job_id: int | None = None) -> str:
    """Stop one running job (default: the latest)."""
    with _lock:
        if not _jobs:
            return "No Claude Code jobs yet."
        target_id = job_id or max(_jobs)
        job = _jobs.get(target_id)
        if job is None:
            return f"No job {target_id}."
        if job["status"] != "running":
            return f"Job {target_id} already {job['status']}."
        job["status"], job["result"] = "stopped", "Stopped by the user before it finished."
        proc = job.get("process")
    if proc:
        _kill_tree(proc.pid)
    return f"Stopped job {target_id}. Files it already changed stay changed."


# Stop (the key, the tray, saying "stop") does NOT end these jobs: it cuts off
# what Jarvis is doing now, and a job may be 20 minutes into its work. Say "stop
# the Claude Code job" for that. Quitting Jarvis ends them (stop.quit_jarvis).


def _refused(target: Path) -> bool:
    """
    True unless `target` is Documents or a normal folder inside it. A job edits
    files without asking, and the model picks the folder, so places like .ssh
    are out of reach (AUDIT-2026-12-17 H1). resolve() first works out ".." and
    links, so neither can be used to get out.
    """
    home, target = _DEFAULT_FOLDER.resolve(), target.resolve()
    if not target.is_relative_to(home):
        return True
    return any(part.startswith(".") for part in target.relative_to(home).parts)


def claude_code_start(task: str, folder: str | None = None, model: str = "haiku") -> str:
    if model not in _MODELS:
        return f"Unknown model {model}; use haiku or sonnet."
    target = Path(folder).expanduser() if folder else _DEFAULT_FOLDER
    if not target.is_dir():
        return f"Folder not found: {target}"
    if _refused(target):
        return f"Not started: Claude Code jobs only work inside {_DEFAULT_FOLDER}, and not in hidden folders."
    with _lock:
        job_id = len(_jobs) + 1
        _jobs[job_id] = {
            "task": task, "folder": str(target), "model": model, "status": "running", "result": "",
        }
    threading.Thread(target=_run_job, args=(job_id,), daemon=True, name=f"claude-job-{job_id}").start()
    return f"Started Claude Code job {job_id} ({model}) in {target}."


def claude_code_status(job_id: int | None = None) -> str:
    with _lock:
        if not _jobs:
            return "No Claude Code jobs yet."
        target_id = job_id or max(_jobs)
        job = _jobs.get(target_id)
        if job is None:
            return f"No job {target_id}."
        status = job["status"]
        result = job["result"]
    if status == "running":
        return f"Job {target_id} is still running."
    return f"Job {target_id} {status}. Claude Code said: {result}"


TOOLS = [
    (
        tool(
            "claude_code_start",
            "Start a coding, writing or file task in Claude Code on the laptop. Runs in the "
            "background and takes minutes; tell the user to ask for the status later.",
            {
                "task": {"type": "string", "description": "Full instructions for Claude Code"},
                "folder": {
                    "type": "string",
                    "description": "Absolute path of a folder inside Documents; default Documents",
                },
                "model": {
                    "type": "string",
                    "enum": ["haiku", "sonnet"],
                    "description": "haiku for simple tasks (default); sonnet for hard ones: "
                    "large changes, tricky bugs, careful writing, or when the user asks for it",
                },
            },
            ["task"],
        ),
        claude_code_start,
    ),
    (
        tool(
            "claude_code_status",
            "Check a Claude Code job and read its result. Default: the latest job.",
            {"job_id": {"type": "integer"}},
        ),
        claude_code_status,
    ),
    (
        tool(
            "claude_code_stop",
            "Stop a running Claude Code job when the user wants to cancel or scrap it. Default: the latest job.",
            {"job_id": {"type": "integer"}},
        ),
        claude_code_stop,
    ),
]
