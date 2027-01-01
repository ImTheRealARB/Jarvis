"""
script_runner.py: starts run_script.ps1 with one script and collects what it
prints. Used by Jarvis (commands.py) and by the administrator helper, so it must
not import jarvis.config.
"""

import json
import os
import re
import subprocess
import threading
from pathlib import Path

import psutil

_RUNNER = Path(__file__).resolve().with_name("run_script.ps1")
_POWERSHELL = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32/WindowsPowerShell/v1.0/powershell.exe"
# What Jarvis's .env put into the environment. A script inherits the environment,
# and what it prints goes to the model, so "list the environment" would send your keys out.
_SECRET = re.compile(r"KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL|^JARVIS_|^ALFRED_", re.I)
MAX_KEPT = 200_000  # characters kept of what a script prints; the rest is dropped as it comes


class Job:
    """One running script. Every method returns at once."""

    def __init__(self, script: str, allow: str, folder: str) -> None:
        self._parts: list[str] = []
        self._size = 0
        self._process = subprocess.Popen(
            [str(_POWERSHELL), "-NoLogo", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", str(_RUNNER)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, cwd=folder,
            env={k: v for k, v in os.environ.items() if not _SECRET.search(k)},
            creationflags=subprocess.CREATE_NO_WINDOW)
        self._reader = threading.Thread(target=self._read, daemon=True, name="script-output")
        self._reader.start()
        # A script is at most a few kB, which always fits the pipe, so this can't block.
        self._process.stdin.write(json.dumps({"script": script, "allow": allow}).encode("utf-8"))
        self._process.stdin.close()

    def _read(self) -> None:
        for line in self._process.stdout:
            if self._size < MAX_KEPT:
                self._parts.append(line.decode("utf-8", "replace").rstrip("\r\n"))
                self._size += len(line)

    def output(self) -> tuple[str, bool]:
        """(everything printed so far, is it done?)"""
        done = self._process.poll() is not None and not self._reader.is_alive()
        return "\n".join(list(self._parts)), done

    def kill(self) -> None:
        """End the script and everything it started."""
        try:
            parent = psutil.Process(self._process.pid)
            family = [*parent.children(recursive=True), parent]
        except psutil.Error:
            return
        for process in family:
            try:
                process.kill()
            except psutil.Error:  # it ended by itself this very moment
                pass
