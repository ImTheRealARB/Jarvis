"""
The UIA thread must start even when it is the first to import comtypes.

`import comtypes` sets up COM on the importing thread in single-threaded
mode (STA). The UIA thread then asks for multi-threaded mode (MTA), which
Windows refuses on a thread already set up ("Cannot change thread mode
after it is set"), and the thread pool was broken for the whole run.

Each test runs in a fresh Python process, because once comtypes is imported
(by this test run, or by anything else) the bug can no longer show.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="UI Automation is Windows only")


def _fresh(code: str) -> subprocess.CompletedProcess:
    # The whole environment (APPDATA points Python at user-installed
    # packages), with the test settings on top.
    env = {**os.environ, "OPENCODE_GO_API_KEY": "test", "JARVIS_OWNER_NAME": "Test", "JARVIS_ENV_FILE": ""}
    return subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True, timeout=60)


def test_the_uia_thread_starts_when_it_is_the_first_to_import_comtypes():
    done = _fresh(
        "import sys\n"
        "from jarvis.tools import uia\n"
        "assert 'comtypes' not in sys.modules, 'imported too early: this test would prove nothing'\n"
        "uia._worker.submit(lambda: None).result(timeout=30)\n"
        "print('started')\n"
    )
    assert done.returncode == 0 and "started" in done.stdout, done.stderr[-800:]


def test_importing_uia_still_does_not_import_comtypes():
    # Keeping comtypes out of the start saves ~65 ms (uia is imported at
    # startup through pointing.py); the fix must not undo that.
    done = _fresh("import sys\nfrom jarvis.tools import uia\nprint('comtypes' in sys.modules)\n")
    assert done.stdout.strip() == "False", done.stderr[-800:]
