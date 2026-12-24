"""
mcp_server.py: lets OTHER programs on this laptop use Jarvis's eyes and hands.

MCP (Model Context Protocol) is the standard way AI agents call tools: Claude
Code, for example, can connect to an MCP server and then use its tools as if
they were its own. This file makes Jarvis such a server, so an agent can:

  read_screen   the window in front and its buttons, boxes and links (as text)
  screenshot    a picture of the screen you are looking at
  click         click a control by name          } each one is said out loud
  type_text     type into the focused box        } and waits for YOUR spoken
  press_keys    press a shortcut (ctrl+s, enter) } yes (approval.ask_owner)

Idea from Freefall's MCP server (walidboulanouar/freefall, MIT). Written for
Jarvis.

Who can connect, and why it is safe enough:
  - It listens on 127.0.0.1 only: other computers can't reach it at all.
  - Every request must carry the token from .env (JARVIS_MCP_TOKEN) in an
    `Authorization: Bearer <token>` header (a "bearer token": whoever holds
    it is let in, like a ticket). Wrong or missing token -> 401, nothing runs.
  - DNS rebinding protection: a web page in your browser can try to reach
    127.0.0.1 by pointing its own domain name at it. The server refuses any
    request whose Host header isn't 127.0.0.1/localhost, so that trick fails
    even before the token check.
  - The actions (click, type, keys) are the dangerous part. The program asking
    may itself have read a booby-trapped page, so the same approval gate as
    Jarvis's own actions applies, stricter: EVERY action is asked, out loud,
    and runs only after your clear yes. The question is written from the
    action itself (approval.describe), never by the program.
  - The actions exist only when "Control apps" is on (JARVIS_ALLOW_DESKTOP),
    and they obey dry run (JARVIS_DRY_RUN) and background mode
    (JARVIS_BACKGROUND), because they ARE Jarvis's own tools.

What it does NOT guard: reading. read_screen and screenshot need no yes:
switching the server on and handing a program the token is your consent to
let it see your screen.

The heavy libraries (mcp, starlette, uvicorn: ~0.5 s to import) are imported
only inside start()'s own thread, after Jarvis is ready, so the server costs
the start nothing.
"""

import io
import json
import secrets
import threading
import time

from jarvis import approval, config

ASK_TIMEOUT = 60.0  # seconds to wait for your yes before it counts as a no
BUSY_WAIT = 30.0  # seconds to wait for Jarvis to finish a conversation before asking
MAX_SIDE = 1920  # screenshot size limit, the same as look_at_screen's


# --- the tools (plain functions: easy to test without a server) ---------------
def read_screen() -> str:
    """The window in front and its visible controls, numbered (UI Automation)."""
    from jarvis.tools import screen, uia

    window = uia.read_front_window()
    controls = uia.format_list(window) or "(no controls readable through UI Automation)"
    return f"Window in front: '{screen.front_window_title()}'\nVisible controls:\n{controls}"


def screenshot_jpeg() -> bytes:
    """The monitor with the window in front, as JPEG bytes (in memory only)."""
    from PIL import Image, ImageGrab

    from jarvis.tools import screen

    # Not screen._screenshot_jpeg: that one may reuse the picture taken when
    # YOU last pressed the talk key, which could be minutes old here.
    image = ImageGrab.grab(bbox=screen.front_monitor_box(), all_screens=True)
    image.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, "JPEG", quality=80, subsampling=0)  # same sharpness as look_at_screen
    return buffer.getvalue()


def guarded(name: str, arguments: dict, run) -> str:
    """
    Run one action for another program, but only after the owner's spoken yes.
    `name` + `arguments` say what it is (for the question); `run()` does it.
    """
    if config.DRY_RUN:
        # Nothing will happen, so there is nothing to approve (the same rule
        # as Jarvis's own risky clicks in a dry run).
        return run()
    question = f"Another program wants me to {approval.describe(name, json.dumps(arguments))}. Shall I?"
    if not approval.ask_owner(question, ASK_TIMEOUT):
        return "Not done: the owner did not say yes (or did not answer within a minute)."
    with approval.approving(question):  # a risky click may check the yes named its control
        result = run()
    if (asked := approval.take_request()) is not None:
        # click() found a risky control (Send, Delete...) whose name the
        # approved question didn't contain, so it refused. Don't leave that
        # question lying around for Jarvis's next request.
        return f"Not done: the control found needs its own yes ({asked}). Ask for it by its exact name."
    return result


def click(target: str) -> str:
    from jarvis.tools import clicking

    return guarded("click", {"target": target}, lambda: clicking.click(target))


def type_text(text: str) -> str:
    from jarvis.tools import desktop

    return guarded("type_text", {"text": text}, lambda: desktop.type_text(text))


def press_keys(keys: str) -> str:
    from jarvis.tools import desktop

    return guarded("press_keys", {"keys": keys}, lambda: desktop.press_keys(keys))


# --- asking out loud (handed to approval.set_announcer by main.py) -------------
def announcer(listener):
    """
    How approval.ask_owner asks: wait until Jarvis is idle (never interrupt a
    conversation), show a toast, say the question if spoken replies are on,
    then open the microphone as if you had clicked the dial, so you can just
    say "yes".
    """

    def announce(question: str) -> None:
        from winotify import Notification

        from jarvis.voice import audio, indicator

        deadline = time.monotonic() + BUSY_WAIT
        while listener.is_busy() or indicator.get_state() != "idle":
            if time.monotonic() > deadline:
                raise TimeoutError("Jarvis stayed busy for 30 s, so the owner wasn't asked. Try again.")
            time.sleep(0.2)
        Notification(app_id="Jarvis", title="Another program asks", msg=question).show()
        indicator.set_reply(question)  # on the display too, with its Yes and No buttons
        if config.VOICE_REPLIES:
            audio.speak(question)
        listener.request_talk()  # chime + listen, exactly like a click on the dial

    return announce


# --- the server ------------------------------------------------------------------
class BearerAuth:
    """
    ASGI middleware (a wrapper every request passes through before the real
    app) that lets in only requests carrying the right token.
    """

    def __init__(self, app, token: str) -> None:
        self.app = app
        self.expected = f"Bearer {token}".encode()

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] == "http":
            given = dict(scope["headers"]).get(b"authorization", b"")
            # compare_digest takes the same time however much of the token
            # matches, so the token can't be guessed character by character.
            if not secrets.compare_digest(given, self.expected):
                await send({"type": "http.response.start", "status": 401,
                            "headers": [(b"content-type", b"text/plain"), (b"www-authenticate", b"Bearer")]})
                await send({"type": "http.response.body", "body": b"Missing or wrong bearer token."})
                return
        # "lifespan" (server start/stop) passes straight through.
        await self.app(scope, receive, send)


def build_app(token: str, port: int, allow_actions: bool):
    """The whole server as an ASGI app: MCP tools behind the token check."""
    import anyio
    from mcp.server.fastmcp import FastMCP, Image
    from mcp.server.transport_security import TransportSecuritySettings

    hosts = [f"127.0.0.1:{port}", f"localhost:{port}"]
    server = FastMCP(
        "jarvis",
        instructions=(
            "Jarvis is the owner's voice assistant on this Windows laptop. read_screen and screenshot show "
            "what is on the owner's screen. click, type_text and press_keys act on the window in front; "
            "each one is said out loud and waits up to a minute for the owner's spoken yes, so ask for one "
            "step at a time and tell the user to answer Jarvis."
        ),
        host="127.0.0.1",
        port=port,
        transport_security=TransportSecuritySettings(
            enable_dns_rebinding_protection=True,
            allowed_hosts=hosts,
            allowed_origins=[f"http://{h}" for h in hosts],
        ),
    )

    # The tools are async wrappers that run the plain functions on a worker
    # thread (anyio.to_thread): asking for a yes blocks for up to a minute,
    # and that must not freeze the server for other calls.
    # name= is what callers see; the *_tool function names only avoid
    # hiding this module's plain functions of the same name.
    @server.tool(name="read_screen", description=(
        "The window in front and its visible buttons, boxes and links, as text. Fast, no picture."))
    async def read_screen_tool() -> str:
        return await anyio.to_thread.run_sync(read_screen)

    @server.tool(name="screenshot", description="A JPEG picture of the monitor the owner is working on.")
    async def screenshot_tool() -> Image:
        return Image(data=await anyio.to_thread.run_sync(screenshot_jpeg), format="jpeg")

    if allow_actions:
        @server.tool(name="click", description=(
            "Click a button, tab, link, menu item or check box in the window in front, by its name: "
            "'Save', 'Reply'. Waits for the owner's spoken yes (up to 60 s)."))
        async def click_tool(target: str) -> str:
            return await anyio.to_thread.run_sync(click, target)

        @server.tool(name="type_text", description=(
            "Type text into the box that has the keyboard focus. Waits for the owner's spoken yes (up to 60 s)."))
        async def type_text_tool(text: str) -> str:
            return await anyio.to_thread.run_sync(type_text, text)

        @server.tool(name="press_keys", description=(
            "Press a key or shortcut in the window in front: 'enter', 'ctrl+s', 'alt+tab'. "
            "Waits for the owner's spoken yes (up to 60 s)."))
        async def press_keys_tool(keys: str) -> str:
            return await anyio.to_thread.run_sync(press_keys, keys)

    return BearerAuth(server.streamable_http_app(), token)


def start() -> None:
    """Start the server on its own thread (called once Jarvis is ready)."""

    def run() -> None:
        try:
            import uvicorn

            app = build_app(config.MCP_TOKEN, config.MCP_PORT, allow_actions=config.ALLOW_DESKTOP)
            uv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=config.MCP_PORT, log_level="warning"))
            print(f"[mcp] serving on http://127.0.0.1:{config.MCP_PORT}/mcp "
                  f"(actions {'on' if config.ALLOW_DESKTOP else 'off: Control apps is off'})")
            uv.run()
        except BaseException as e:  # SystemExit too: uvicorn exits that way when the port is taken
            print(f"[mcp] server stopped: {type(e).__name__}: {e}")
            raise

    threading.Thread(target=run, daemon=True, name="mcp").start()
