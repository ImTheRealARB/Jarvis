"""
blas.py: load numpy with one maths thread instead of one per processor core.

numpy does its matrix maths through a library called OpenBLAS. When numpy is
first imported, OpenBLAS sets aside about 30 MB of memory for EVERY processor
core, for threads that would share a big calculation. On a 20-thread laptop
that is about 610 MB of "committed" memory (memory Windows has promised to the
program and must be able to back with RAM or the page file).

Jarvis never does a calculation big enough to need them: its largest is
turning a few seconds of sound into the picture Whisper reads, about 10 ms.
Measured 2026-12-25 (i7 with RTX 4060, medians of 9 runs): 1 thread and the
default took the same time within the noise, and used 9 MB against 619 MB.

The setting is read once, while numpy loads, so this must run BEFORE anything
else imports numpy. It is removed again straight afterwards: programs Jarvis
starts (a Claude Code job, say) inherit its settings, and their numpy should
not be slowed down by ours.
"""

import os
import sys

_SETTING = "OPENBLAS_NUM_THREADS"


def load_numpy() -> None:
    """Import numpy with one OpenBLAS thread. A value you set yourself is left alone."""
    if "numpy" in sys.modules:
        # Too late to have any effect. Say so instead of silently using 600 MB.
        raise RuntimeError("blas.load_numpy() must run before anything imports numpy")
    if _SETTING in os.environ:
        import numpy  # noqa: F401 (your value applies)

        return
    os.environ[_SETTING] = "1"
    try:
        import numpy  # noqa: F401
    finally:
        del os.environ[_SETTING]
