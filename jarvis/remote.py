"""
remote.py: hand the running Jarvis a request from another program.

    python -m jarvis.remote "open notepad"

The Jarvis window uses it for "Run" and "Ask again"; you can put the command
behind a Stream Deck button or a shortcut. It is treated exactly like a request
you typed, with the same questions before anything risky. The answer to such a
question can't come this way (listener.request_from_outside): only you say yes.

How: a Windows "named pipe", a private line between two programs on the same
computer. It has no network address, so nothing outside this laptop can reach
it. The two sides also prove they know the same random key, which Jarvis writes
to data/remote.key each time it starts: only a program that can read your files
can connect. (multiprocessing.connection does that handshake for us: a
challenge and a reply, the key itself is never sent.)
"""

import secrets
import sys
import threading
import time
from multiprocessing.connection import Client, Listener
from pathlib import Path

PIPE = r"\\.\pipe\JarvisRequests"
KEY_FILE = Path(__file__).resolve().parent.parent / "data" / "remote.key"
MAX_TEXT = 4000  # longer than anything typed by hand: a bigger message is a mistake


def serve(on_request) -> None:
    """
    Take requests in a background thread. on_request(text) must return quickly
    (it only queues): "" when it took the request, else the reason it didn't,
    which the other program shows.
    """
    key = secrets.token_bytes(32)
    KEY_FILE.parent.mkdir(parents=True, exist_ok=True)
    KEY_FILE.write_bytes(key)
    listener = Listener(PIPE, family="AF_PIPE", authkey=key)

    def run() -> None:
        while True:
            try:
                with listener.accept() as line:
                    if not line.poll(2):  # connected and said nothing: don't let it hold the line
                        continue
                    text = line.recv_bytes(MAX_TEXT * 4).decode("utf-8").strip()
                    if text:
                        line.send_bytes((on_request(text[:MAX_TEXT]) or "ok").encode("utf-8"))
            except Exception as e:  # a wrong key, a caller that hung up: the next one must still get through
                print(f"[remote] a request from another program failed: {type(e).__name__}: {e}")
                time.sleep(0.5)  # if the line itself is broken, don't fail thousands of times a second

    threading.Thread(target=run, daemon=True, name="remote").start()


def send(text: str) -> None:
    """Give the running Jarvis a request. Raises RuntimeError, worded for people, when it isn't running."""
    try:
        with Client(PIPE, family="AF_PIPE", authkey=KEY_FILE.read_bytes()) as line:
            line.send_bytes(text.encode("utf-8"))
            if not line.poll(3):
                raise RuntimeError("Jarvis didn't answer. Try again in a moment.")
            if (answer := line.recv_bytes(1000).decode("utf-8")) != "ok":
                raise RuntimeError(answer)
    except (FileNotFoundError, ConnectionError, EOFError) as e:
        raise RuntimeError("Jarvis isn't running. Start it first.") from e


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit('usage: python -m jarvis.remote "what you want Jarvis to do"')
    try:
        send(" ".join(sys.argv[1:]))
    except RuntimeError as error:
        sys.exit(str(error))
