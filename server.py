"""
server.py: puts Jarvis on a small web address so the Alexa skill can reach it.

FastAPI = a Python library for building web APIs; uvicorn runs it.
The Alexa skill sends:  POST /ask  {"text": "...", "session_id": "..."}
with the header X-Jarvis-Secret, and gets back {"reply": "..."}.

Run:  python server.py      (then expose it with Cloudflare Tunnel, see README)
"""

import secrets

import uvicorn
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel

from jarvis import config
from jarvis.brain import ask, forget

if not config.JARVIS_SECRET:
    # Required for the server (not for chat.py): an open Jarvis on the
    # internet would let strangers spend your AI allowance.
    raise SystemExit("Set JARVIS_SECRET in .env before running the server.")

app = FastAPI()


class AskBody(BaseModel):
    text: str
    session_id: str


def _check(secret: str | None) -> None:
    # compare_digest avoids leaking the secret through response timing.
    if not secret or not secrets.compare_digest(secret, config.JARVIS_SECRET):
        raise HTTPException(status_code=401, detail="bad secret")


@app.post("/ask")
def ask_endpoint(body: AskBody, x_jarvis_secret: str | None = Header(default=None)):
    _check(x_jarvis_secret)
    return {"reply": ask(body.text, body.session_id)}


@app.post("/forget")
def forget_endpoint(body: AskBody, x_jarvis_secret: str | None = Header(default=None)):
    _check(x_jarvis_secret)
    forget(body.session_id)
    return {"ok": True}


@app.get("/health")
def health():
    return {"ok": True}


if __name__ == "__main__":
    # 127.0.0.1 = only this computer can connect directly; the tunnel
    # is the single, secret-protected way in from outside.
    uvicorn.run(app, host="127.0.0.1", port=8000)
