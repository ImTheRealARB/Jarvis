"""numpy is loaded with one OpenBLAS thread, so it doesn't hold ~600 MB (jarvis/blas.py)."""

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _fresh(code: str, **extra: str) -> str:
    """Run code in a new Python (numpy can only be loaded once per process)."""
    env = {k: v for k, v in os.environ.items() if k != "OPENBLAS_NUM_THREADS"} | extra
    done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env,
                          capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    return done.stdout.strip()


_MEASURE = (
    "import os, psutil\n"
    "from jarvis import blas\n"
    "before = psutil.Process().memory_info().private\n"
    "blas.load_numpy()\n"
    "print((psutil.Process().memory_info().private - before) // 2**20, os.environ.get('OPENBLAS_NUM_THREADS'))\n"
)


def test_numpy_holds_little_memory_and_the_setting_is_not_left_behind():
    grown, setting = _fresh(_MEASURE).split()
    assert int(grown) < 100  # about 9 MB; about 30 MB per processor core without the setting
    assert setting == "None"  # programs Jarvis starts must not inherit it


def test_your_own_setting_is_kept():
    assert _fresh(_MEASURE, OPENBLAS_NUM_THREADS="4").split()[1] == "4"


def test_it_says_so_when_numpy_is_already_loaded():
    out = _fresh(
        "import numpy\n"
        "from jarvis import blas\n"
        "try:\n"
        "    blas.load_numpy()\n"
        "except RuntimeError as e:\n"
        "    print(e)\n"
    )
    assert "before anything imports numpy" in out


def test_main_loads_numpy_this_way_before_anything_that_imports_it():
    source = (ROOT / "main.py").read_text(encoding="utf-8")
    assert source.index("blas.load_numpy()") < source.index("from jarvis import brain")
