"""
standing.py: "keep doing this while / until / whenever that".

Every other tool does one thing, once. But many requests are a rule that must
keep running: go to the next video when this one ends, skip the ads, reload
until tickets are on sale and tell me, warn me when the price drops, turn the
page every minute. On 2026-12-30 "scroll when each reel ends" failed because
nothing let the model say that, so it picked the nearest tool and raced ahead.

Here the model writes the rule itself, as a few lines of JavaScript that run
over and over INSIDE the page, on any site. No tool per site is needed. The
helpers below hide what is fiddly (has the video ended? which button is
"next"?), so a rule is usually one short line: fast to write, hard to get wrong.

How it runs: a timer in the page runs the rule about 4 times a second. Every 3 s
a thread here looks in on it: it collects messages for the user, notices an
error, and puts the rule back after a reload. The rule only runs on the site it
was started on.

Only one rule runs at a time; a new one replaces it, and "stop" ends it.
"""

import json
import re
import threading
import time
from urllib.parse import urlsplit

from jarvis import stop
from jarvis.tools import clicking
from jarvis.tools.schema import tool

_tab: str | None = None  # the tab used last...
_tab_site = ""  # ...and the site it was opened for: a new rule for that site reuses it
_LOOK_IN = 3.0  # seconds between two looks at the page
_FAILURES = 3  # looks in a row that may fail (the page is loading) before giving up
NEXT_VIDEO = "if (videoEnded()) next();"

# %(code)s is the model's rule. It is part of the script, not text handed to the
# page to run, because many sites forbid pages to run text (CSP).
_SCRIPT = r"""
const seen = await page.evaluate(async (a) => {
  const here = location.hostname.replace(/^www\./, '');
  if (a.site && here !== a.site) return {left: true};
  if (document.readyState === 'loading') return {memory: a.memory};  // after a reload: next time
  let job = window.__jarvisJob;
  if (!job || job.token !== a.token) {
    if (job) clearInterval(job.timer);
    job = window.__jarvisJob = {token: a.token, said: [], error: null, done: false, busy: false};
    const memory = job.memory = a.memory || {};   // the rule's own notes; they survive a reload
    const say = (text) => { text = String(text).slice(0, 200); if (memory.__last !== text) { memory.__last = text; job.said.push(text); } };
    const done = (text) => { if (text) say(text); job.done = true; clearInterval(job.timer); };
    const text = () => document.body?.innerText || '';
    const every = (seconds) => {
      const now = Date.now(), key = '__every' + seconds;
      if (!memory[key]) { memory[key] = now; return false; }
      if (now - memory[key] < seconds * 1000) return false;
      memory[key] = now;
      return true;
    };
    const onScreen = (e) => { const r = e.getBoundingClientRect(); return r.width > 0 && r.height > 0 && getComputedStyle(e).visibility !== 'hidden'; };
    const label = (e) => (e.getAttribute('aria-label') || e.innerText || e.value || e.title || '').trim();
    const find = (name) => {
      const word = new RegExp('(^|[^a-z0-9])' + name.toLowerCase().replace(/[.*+?^${}()|[\]\\]/g, '\\$&') + '($|[^a-z0-9])');
      return [...document.querySelectorAll('button, a, input[type=button], input[type=submit], [role=button], [aria-label]')]
        .filter(e => !e.disabled && onScreen(e) && label(e).length < 80 && word.test(label(e).toLowerCase()))
        .sort((x, y) => label(x).length - label(y).length)[0];
    };
    const press = (name) => {
      const e = find(name);
      if (!e) return false;
      if (new RegExp(a.risky, 'i').test(label(e))) { job.error = 'risky'; done(); return false; }
      (e.closest('button, a, [role=button]') || e).click();
      return true;
    };
    // The video being watched: the biggest one on screen.
    const video = () => {
      const area = (v) => { const r = v.getBoundingClientRect();
        return Math.max(0, Math.min(r.right, innerWidth) - Math.max(r.left, 0)) * Math.max(0, Math.min(r.bottom, innerHeight) - Math.max(r.top, 0)); };
      return [...document.querySelectorAll('video')].filter(v => area(v) > 10000).sort((x, y) => area(y) - area(x))[0];
    };
    let watched = null, was = 0, told = 0;
    const videoEnded = () => {   // true ONCE per video, also when it repeats by itself
      const v = video();
      if (!v || !v.duration) return false;
      if (v !== watched || v.currentSrc !== watched.__src) { watched = v; v.__src = v.currentSrc; was = 0; told = 0; }
      const restarted = was > v.duration - 1 && v.currentTime < was - 1;
      was = v.currentTime;
      if (v.paused && !v.ended) return false;    // you paused it: wait for you
      if (!(v.ended || restarted || v.duration - v.currentTime < 0.25) || Date.now() - told < 3000) return false;
      told = Date.now();
      return true;
    };
    const next = () => {         // the next video, picture, slide or page
      if (press('next')) return true;
      const inside = video() || document.elementFromPoint(innerWidth / 2, innerHeight / 2);
      for (let e = inside; e; e = e.parentElement)
        if (e.scrollHeight > e.clientHeight + 50 && /auto|scroll/.test(getComputedStyle(e).overflowY) || e === document.scrollingElement) {
          const from = e.scrollTop;
          e.scrollBy({top: e.clientHeight});
          return e.scrollTop !== from || e.scrollHeight - e.clientHeight - from > 5;
        }
      return false;
    };
    const rule = async () => {
%(code)s
    };
    job.step = async () => {
      if (job.busy || job.done) return;
      if (Date.now() > a.until) return done();
      job.busy = true;
      try { await rule(); } catch (e) { job.error = String(e); done(); } finally { job.busy = false; }
    };
    job.timer = setInterval(job.step, 250);
  }
  // Also run it from here: a browser slows the timers of a tab you can't see to one a minute.
  await Promise.race([job.step(), new Promise(r => setTimeout(r, 1000))]);
  return {said: job.said.splice(0), done: job.done, error: job.error, memory: job.memory, site: here};
}, %(input)s);
return "<<<" + JSON.stringify(seen) + ">>>";
"""
_REMOVE = """return await page.evaluate((t) => {
  const job = window.__jarvisJob;
  if (job && job.token === t) { clearInterval(job.timer); job.done = true; }
}, %d);"""

# An error text can carry words from the page, and those must never reach the
# model as if Jarvis said them. Only these shapes, which hold nothing but a name
# from the code, are passed on.
_SAFE_ERROR = re.compile(r"(?:Reference|Type)Error: (?:[\w$.]{1,40} is not (?:defined|a function)"
                         r"|Cannot read properties of (?:null|undefined) \(reading '[\w$]{1,40}'\))")

# On top of the risky words of a click: a rule presses unwatched, so nothing other people would see either.
_NEVER = clicking.RISKY.pattern + r"|\b(like|unlike|follow|unfollow|comment|reply|share|repost|accept|join|connect|call)\b"

_lock = threading.Lock()
_job: dict | None = None  # the rule that runs now
_tokens = 0


def active() -> str | None:
    """What is being kept up now, in words, or None."""
    job = _job
    return job["what"] if job else None


def _site(url: str) -> str:
    return (urlsplit(url).hostname or "").removeprefix("www.")


def _answer(result: str):
    """What the script returned. Browse writes the tab before it and what happened to the page after it."""
    return json.loads(result.partition("<<<")[2].rpartition(">>>")[0])


def _open(url: str) -> str:
    """
    Show the page in a tab of Jarvis's own, in front (Browse can only look inside
    tabs it opened). Returns the tab's name. Doesn't wait for the page to load.
    """
    global _tab, _tab_site
    from jarvis.tools import browse, desktop

    old = _tab
    if old is not None and _tab_site == _site(url):
        try:
            _go(old, url)
            desktop.show_browser(url)
            return old
        except RuntimeError as e:  # you closed it
            if stop.requested():
                raise
            print(f"[standing] the old tab is gone, opening a new one ({str(e)[:80]})")
            old = None
    # A fresh tab for another site: leaving Instagram inside its own tab took up
    # to 15 s (2026-12-30), a new tab a fraction of a second.
    tab = f"jarvis-go-{time.time_ns() // 1_000_000}"
    browse._execute(f"await browse.tabs({{action: 'new', id: {json.dumps(tab)}, keepOpen: true}}); return 'ok';", timeout_s=8)
    _go(tab, url)
    _tab, _tab_site = tab, _site(url)
    desktop.show_browser(url)
    if old is not None:  # it stays open, but two videos must not play at once
        threading.Thread(target=_quiet, args=(old,), daemon=True, name="standing-quiet").start()
    return tab


def _go(tab: str, url: str) -> None:
    from jarvis.tools import browse

    # Already there (only the pace changes, say): don't start the page again.
    # 300 ms is only how long to wait here: the page goes on loading after it.
    browse._execute(
        f"if (page.url() === 'about:blank' && {json.dumps(tab)} === {json.dumps(_tab)}) throw new Error('closed'); "
        f"await page.bringToFront(); if (page.url() !== {json.dumps(url)}) "
        f"await page.goto({json.dumps(url)}, {{waitUntil: 'commit', timeout: 300}}); return 'ok';", timeout_s=8, tab=tab)


def _quiet(tab: str) -> None:
    from jarvis.tools import browse

    try:
        browse._execute("return await page.evaluate(() => document.querySelectorAll('video, audio').forEach(v => v.pause()));",
                        timeout_s=8, tab=tab)
    except RuntimeError as e:
        print(f"[standing] couldn't pause the page before (closed already?): {str(e)[:80]}")


def _look(job: dict, timeout_s: float = 10) -> dict:
    """Run the rule once and hear how it goes. Puts it in the page first if it isn't there."""
    from jarvis.tools import browse

    given = {"site": job["site"], "token": job["token"], "until": job["until"], "memory": job["memory"],
             "risky": _NEVER}
    found = _answer(browse._execute(_SCRIPT % {"code": job["code"], "input": json.dumps(given)}, timeout_s=timeout_s, tab=job["tab"]))
    job["memory"] = found.get("memory") or job["memory"]
    job["site"] = job["site"] or found.get("site")  # where the page ended up: twitter.com becomes x.com
    return found


def _problem(error: str) -> str:
    if error == "risky":
        return "it wanted to press a button that sends, buys, deletes or reacts to someone, and that is the user's to press"
    known = _SAFE_ERROR.fullmatch(error)
    return known.group() if known else "the code failed on this page"


def _tell(text: str) -> None:
    """Something for the user, while they do something else."""
    from jarvis import config
    from jarvis.voice import audio, indicator

    print("[standing] told the user something")  # not what: it can be private
    indicator.set_reply(text)
    audio.play(audio.LISTEN_CHIME)
    if config.VOICE_REPLIES:
        audio.speak(text)


def _finish(job: dict) -> bool:
    """This rule is over. False if it already was (stopped, or replaced)."""
    global _job
    with _lock:
        if _job is not job:
            return False
        _job = None
        return True


def _react(job: dict, found: dict) -> bool:
    """Pass on what the page reported. True while the rule goes on."""
    for text in found.get("said", []):
        if _job is job:
            _tell(str(text))
    if found.get("left"):
        if _finish(job):
            print("[standing] ended: the tab shows another site")
        return False
    if found.get("error"):
        if _finish(job):
            _tell(f"I stopped: {_problem(found['error'])}." if found["error"] != "risky"
                  else "I stopped: the next step is a button like Send, Buy or Follow, so that one is yours.")
        return False
    if found.get("done"):
        _finish(job)
        return False
    return True


def _loaded(tab: str) -> None:
    from jarvis.tools import browse

    browse._execute("await page.waitForLoadState('domcontentloaded'); return 'ok';", timeout_s=20, tab=tab)


def _keep_up(job: dict, at_once: bool = False) -> None:
    failed = 0
    while not job["ended"].wait(0 if at_once else _LOOK_IN):
        try:
            if at_once:
                _loaded(job["tab"])
                at_once = False
            if not _react(job, _look(job)):
                return
            failed = 0
        except (RuntimeError, ValueError) as e:  # ValueError: an answer that isn't JSON
            if _job is not job:
                return
            failed += 1
            print(f"[standing] couldn't look at the page ({failed}): {str(e)[:160]}")
            if failed >= _FAILURES:
                if _finish(job):
                    _tell("I lost that tab, so I stopped.")
                return


def keep_doing(code: str, what: str, url: str = "", minutes: float = 30) -> str:
    """See the module text. Returns once the rule has run once without an error."""
    from jarvis.tools import desktop

    url = url.strip() or desktop._front_address()
    if not url:
        return "Error: no web page is in front, so give the url."
    if not url.startswith(("http://", "https://")):
        url = "https://" + url
    if stop.requested():
        return "Not started: the user pressed stop."
    return start(url, code, what, minutes)


def start(url: str, code: str, what: str, minutes: float = 30, sure: bool = False) -> str:
    """sure: the rule is Jarvis's own and known to work, so don't wait for its first run."""
    global _job, _tokens

    desktop_scroll_off()
    tab = _open(url)
    with _lock:
        _tokens += 1
        # The time makes the number unique: after a restart of Jarvis an old rule may still be in the page.
        job = {"token": int(time.time() * 1000) + _tokens, "site": None, "tab": tab, "code": code, "what": what,
               "until": int((time.time() + minutes * 60) * 1000), "memory": {}, "ended": threading.Event()}
        _job = job
    started = f"Started: {what}. It keeps running by itself for up to {minutes:g} minutes, or until the user says stop."
    keep_up = threading.Thread(target=_keep_up, args=(job, sure), daemon=True, name="standing")
    if sure:
        keep_up.start()
        return started
    try:
        _loaded(tab)
        found = _look(job, timeout_s=20)
    except (RuntimeError, ValueError) as e:
        _finish(job)
        print(f"[standing] didn't start: {str(e)[:300]}")
        # The code can't be read at all. The page never saw it, so these are no words of the page.
        if (typo := re.search(r"^SyntaxError: .{1,120}$", str(e), re.M)) and "execute.js" in str(e):
            return f"Error: {typo.group()}. Nothing is running: correct the code and call it again."
        return ("Error: the rule didn't start (a mistake in the code, or the page didn't answer). "
                "Check the code; if it looks right, tell the user.")
    if found.get("error"):
        _finish(job)
        return f"Error: {_problem(found['error'])}. Nothing is running."
    if found.get("left"):
        _finish(job)
        return "Error: the site sent the browser to another address (a sign-in page?). Nothing is running."
    if _react(job, found):
        keep_up.start()
        return started
    return f"Finished: {what}. It was done at once."


def desktop_scroll_off() -> None:
    """End what ran before: an older rule, or key presses that would land in the new page."""
    from jarvis.tools import desktop

    desktop.stop_autoscroll()


def end() -> bool:
    """Stop the rule. True if one was running."""
    global _job
    with _lock:
        job, _job = _job, None
    if job is None:
        return False
    job["ended"].set()
    threading.Thread(target=_remove, args=(job["tab"], job["token"]), daemon=True, name="standing-stop").start()
    return True


def _remove(tab: str, token: int) -> None:
    from jarvis.tools import browse

    # Pressing Stop cancels every Browse script, this one too, until its flag
    # is cleared about half a second later.
    deadline = time.monotonic() + 3
    while stop.requested() and time.monotonic() < deadline:
        time.sleep(0.02)
    try:
        browse._execute(_REMOVE % token, timeout_s=8, tab=tab)
    except RuntimeError as e:
        print(f"[standing] couldn't reach the page to stop it (closed already?): {str(e)[:160]}")


TOOLS = [
    (
        tool(
            "keep_doing",
            "Start something that goes on BY ITSELF on a web page: whenever X happens do Y, keep doing Z, every N "
            "seconds, until W, tell me when V. Use it for any request like that, on any site: next video when one ends, "
            "skip ads, reload until something is available, watch a price or a score. You write the rule: `code` is "
            "JavaScript run about 4 times a second inside the page. Helpers: videoEnded() (true once when the video on "
            "screen ends), next() (next video, slide or page), press('words') (press the button with these words; false if "
            "there is none), every(seconds) (true once per that many seconds), text() (the page's text), say('...') (tell "
            "the user, goes on), done('...') (tell the user and stop), memory (an object that survives a reload); "
            "document, scrollBy and location.reload() work too. Examples: `if (videoEnded()) next();` | `press('skip')` | "
            "`if (/in stock/i.test(text())) done('It is in stock.'); else if (every(60)) location.reload();` | "
            "`if (every(5)) next();`. It never sends, posts, buys, deletes, likes or follows. A new one replaces the old one.",
            {
                "code": {"type": "string", "description": "The rule, as short as possible"},
                "what": {"type": "string", "description": "What it does, a few words for the user: 'next reel when each one ends'"},
                "url": {"type": "string", "description": "The page. Leave out for the page in front."},
                "minutes": {"type": "number", "description": "End after this long (default 30)"},
            },
            ["code", "what"],
        ),
        keep_doing,
    ),
]
