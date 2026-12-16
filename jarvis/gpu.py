"""
gpu.py: lets Python find NVIDIA's CUDA libraries on Windows.

Whisper (speech to text) and Kokoro (the voice) both run on the GPU. They
need NVIDIA's CUDA libraries (cuBLAS, cuDNN, the CUDA runtime, cuFFT),
which are installed as pip packages (nvidia-*-cu12). Each package keeps
its DLL files ("dynamic link libraries", Windows' shared code files) in
its own bin folder, and Windows only looks in folders it has been told
about. This adds every one of those folders, once.

Must run BEFORE importing faster_whisper or onnxruntime, because those
load the DLLs at import time.
"""

import glob
import os
import threading

_done = False
# The Whisper loader and the main thread both call this while Jarvis starts.
# Without the lock both could see _done == False and add every folder twice.
_lock = threading.Lock()


def add_cuda_dlls() -> None:
    global _done
    with _lock:  # the second caller waits here, then finds the work done
        if _done:
            return
        import nvidia  # the namespace all nvidia-*-cu12 packages install into

        for folder in nvidia.__path__:
            for bin_dir in glob.glob(os.path.join(folder, "*", "bin")):
                os.add_dll_directory(bin_dir)
                os.environ["PATH"] = bin_dir + os.pathsep + os.environ["PATH"]
        _done = True
