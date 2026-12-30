"""
browse.py: web search, and doing things on a page, in the owner's REAL browser
(their tabs and logins), over the direct line in brave.py.

Why their own browser: searching from Python got blocked (2026-12-08:
DuckDuckGo bot check, Google "unusual traffic" page in a separate headless
Chrome, junk Bing RSS). Google in their own browser answered normally. A small
separate browser would have none of their logins, and the same bot checks.
"""

import json
import threading
from urllib.parse import quote_plus

from jarvis import stop
from jarvis.tools import brave
from jarvis.tools.schema import tool

_MAX_TEXT = 6000

# --- helpers for scripts -----------------------------------------------------------
# Shared with the rules in standing.py. They hide what is fiddly, so what the
# model writes stays short: fast to write, and hard to get wrong.
FINDERS = r"""
    const text = () => document.body?.innerText || '';
    const onScreen = (e) => { const r = e.getBoundingClientRect(); return r.width > 0 && r.height > 0 && getComputedStyle(e).visibility !== 'hidden'; };
    const label = (e) => (e.getAttribute('aria-label') || e.innerText || e.value || e.title || '').trim();
    const find = (name) => {
      const word = new RegExp('(^|[^a-z0-9])' + name.toLowerCase().replace(/[.*+?^${}()|[\]\\]/g, '\\$&') + '($|[^a-z0-9])');
      return [...document.querySelectorAll('button, a, input[type=button], input[type=submit], [role=button], [aria-label]')]
        .filter(e => !e.disabled && onScreen(e) && label(e).length < 80 && word.test(label(e).toLowerCase()))
        .sort((x, y) => label(x).length - label(y).length)[0];
    };
"""

# %(code)s is the model's script. It is part of the function, not text handed to
# the page to run, because many sites forbid pages to run text (CSP).
_SCRIPT = r"""async (a) => {
  if (document.readyState === 'loading') await new Promise(r => document.addEventListener('DOMContentLoaded', r, {once: true}));
""" + FINDERS + r"""
    const sleep = (seconds) => new Promise(r => setTimeout(r, seconds * 1000));
    const waitFor = async (test, seconds = 8) => {
      for (const end = Date.now() + seconds * 1000; ; await sleep(0.05)) {
        const found = await test();
        if (found) return found;
        if (Date.now() > end) throw new Error('waited ' + seconds + ' s for: ' + String(test).slice(0, 120));
      }
    };
    const press = async (name) => {
      const e = await waitFor(() => find(name), 2).catch(() => null);
      if (!e) throw new Error('no button "' + name + '". On the page: ' + [...document.querySelectorAll('button, a, [role=button]')].filter(onScreen).map(label).filter(Boolean).slice(0, 60).join(' | ').slice(0, 900));
      if (new RegExp(a.risky, 'i').test(label(e))) throw new Error('"' + label(e) + '" needs the user\'s yes. Press it with the click tool, which asks them');
      (e.closest('button, a, [role=button]') || e).click();
      return label(e);
    };
    const fill = async (name, value) => {
      const words = name.toLowerCase();
      const called = (e) => [e.getAttribute('aria-label'), e.placeholder, e.name, e.id, e.type, ...[...(e.labels || [])].map(l => l.innerText)].join(' ').toLowerCase();
      const e = await waitFor(() => [...document.querySelectorAll('input:not([type=hidden]), textarea, select, [contenteditable=true], [role=textbox]')]
        .find(e => onScreen(e) && called(e).includes(words)), 4);
      if (e.type === 'password') throw new Error('a password is the user\'s to type');
      e.focus();
      if (e.isContentEditable) { document.execCommand('selectAll'); document.execCommand('insertText', false, value); return; }
      // Through the browser's own setter: sites built with React ignore a plain e.value = ...
      const kind = e.tagName === 'SELECT' ? HTMLSelectElement : e.tagName === 'TEXTAREA' ? HTMLTextAreaElement : HTMLInputElement;
      Object.getOwnPropertyDescriptor(kind.prototype, 'value').set.call(e, value);
      e.dispatchEvent(new Event('input', {bubbles: true}));
      e.dispatchEvent(new Event('change', {bubbles: true}));
    };
    const key = (name) => {
      const codes = {Enter: 13, Escape: 27, ' ': 32, ArrowLeft: 37, ArrowUp: 38, ArrowRight: 39, ArrowDown: 40};
      const code = codes[name] || name.toUpperCase().charCodeAt(0), to = document.activeElement || document.body;
      for (const kind of ['keydown', 'keyup']) to.dispatchEvent(new KeyboardEvent(kind, {key: name, code: name, keyCode: code, which: code, bubbles: true, cancelable: true}));
    };
  return await (async () => {
%(code)s
  })();
}"""


# --- searching ---------------------------------------------------------------------
_RESULTS = r"""async () => {
  // As soon as the results are there, not when the whole page has loaded.
  for (const end = Date.now() + 8000; Date.now() < end && !document.querySelector('#rso h3'); )
    await new Promise(r => setTimeout(r, 25));
  if (document.readyState === 'loading') await new Promise(r => document.addEventListener('DOMContentLoaded', r, {once: true}));
  return {
    results: [...document.querySelectorAll('#search a h3')].slice(0, 6).map(h => h.innerText + ' | ' + (h.closest('a')?.href || '')),
    text: (document.querySelector('#rso') || document.body).innerText.slice(0, 2800),
  };
}"""


def web_search(query: str) -> str:
    tab = brave.open_tab("https://www.google.com/search?hl=en&gl=in&q=" + quote_plus(query), hidden=True)
    try:
        try:
            found = brave.run(tab, _RESULTS)
        except brave.Moved:  # Google sent the tab on. Only reading, so a second look is safe.
            found = brave.run(tab, _RESULTS)
    finally:
        # Not waited for: the answer is already here.
        threading.Thread(target=brave.close, args=(tab,), daemon=True, name="brave-close").start()
    return json.dumps(found, ensure_ascii=False)


# --- doing things on a page ----------------------------------------------------------
def front_tab() -> dict | None:
    """
    The tab the owner is looking at: the one on show in the browser window that
    is in front, or in the topmost one when another program is. None if there is none.
    """
    from _ctypes import COMError

    from jarvis.tools import desktop, uia

    browser = desktop._default_browser()
    programs = {browser} if browser else set(desktop._BROWSERS)
    window = desktop._user32.GetForegroundWindow()
    if not window or desktop._program_name(window) not in programs:
        window = desktop._find_window("", program=programs)
    if not window:
        return None
    # The browser doesn't say which tab is on show; Windows knows the address of
    # the page in the window. Two tabs can have the same one, so then ask them.
    try:
        address = uia.page_address(window)
    except (COMError, OSError, RuntimeError) as e:
        print(f"[browse] couldn't read the address of the page ({e})")
        return None
    same = [tab for tab in brave.tabs() if address and tab["url"].partition("#")[0] == address.partition("#")[0]]
    if len(same) > 1:
        same = [tab for tab in same if brave.run(tab["targetId"], "() => document.visibilityState", timeout=2) == "visible"] or same
    return same[0] if same else None


def full(url: str) -> str:
    url = url.strip()
    return url if not url or url.startswith(("http://", "https://")) else "https://" + url


def use_browser(code: str, url: str = "", background: bool = False) -> str:
    """
    Run the model's script in a page of the owner's browser.

    With an address: in a new tab, in front (the owner's wish on 2026-12-17: they
    watch it work, and it stays open). background: in a hidden tab that is
    closed afterwards. Without one: in the tab they are looking at.
    """
    from jarvis.tools import clicking, desktop

    url = full(url)
    if url:
        tab = brave.open_tab(url, hidden=background)
        if not background:
            desktop.show_browser(url)
    else:
        front = front_tab()
        if front is None:
            return "Error: no web page is in front, so give the url."
        tab, background = front["targetId"], False  # never close a tab of theirs
    try:
        script = _SCRIPT.replace("%(code)s", code)
        found = brave.run(tab, script, {"risky": clicking.RISKY.pattern}, timeout=60)
    except brave.Moved:
        return _arrived(tab)
    except brave.ScriptError as e:
        raise RuntimeError(f"Browser script error: {str(e)[:1200]}") from None
    finally:
        if background:
            brave.close(tab)
    if found is None:
        return "(script ran with no return value)"
    return (found if isinstance(found, str) else json.dumps(found, ensure_ascii=False))[:_MAX_TEXT]


_WHERE = """async () => {
  if (document.readyState === 'loading') await new Promise(r => document.addEventListener('DOMContentLoaded', r, {once: true}));
  return [document.title, location.href, (document.body?.innerText || '').slice(0, 3000)];
}"""


def _arrived(tab: str) -> str:
    """The script led to another page (a link, a search), which ended it. That is normal: say where it is now."""
    for _ in range(4):  # some pages send you on more than once
        try:
            title, address, words = brave.run(tab, _WHERE)
        except brave.Moved:
            if stop.requested():
                raise RuntimeError(brave.STOPPED) from None
            continue
        return (f"The script led to another page, which ended it there. Now open: {title} ({address}). "
                f"To go on, call again WITHOUT a url. The page says:\n{words}")
    raise RuntimeError("The page keeps sending itself to other addresses.")


def warm_up() -> None:
    brave.warm_up()


TOOLS = [
    (
        tool(
            "web_search",
            "Search Google (in the user's own browser, out of sight). Use it for anything current or "
            "factual you aren't sure of: news, prices, scores, how-tos, places, people, companies. "
            "Returns the top results and the results page text, which usually holds the answer. "
            "For details, read_webpage the best link.",
            {"query": {"type": "string"}},
            ["query"],
        ),
        web_search,
    ),
    (
        tool(
            "use_browser",
            "Do or read something on a website in the user's real browser, where they are signed in (Gmail, LinkedIn, "
            "shopping sites...). With `url`: opens it in a new tab in front and works there; never call open_website for "
            "the same page first. WITHOUT `url`: works in the tab the user is looking at, also one they opened, and in "
            "the page an earlier call led to. `code` is the body of an async JavaScript function that runs INSIDE the page: "
            "use document as usual and `return` what you need. Helpers: await press('words') (press the button or link with "
            "these words), await fill('label or placeholder', 'text'), key('Enter'), await waitFor(() => condition), "
            "await sleep(seconds), text() (the page's text). A press that opens another page ends the script and returns that "
            "page's text; go on with a new call without url. Do everything you can in ONE call. "
            "Example: `await fill('search', 'usb hub'); key('Enter'); await waitFor(() => /results/i.test(text())); return text().slice(0, 3000)`. "
            "Never send, post, delete, buy or submit without the user's yes. To just show a page, use open_website instead.",
            {"code": {"type": "string", "description": "The script body"},
             "url": {"type": "string", "description": "The page to open. Leave out for the tab in front."},
             "background": {"type": "boolean",
                            "description": "true = with a url, in a hidden tab that closes afterwards; only when the user asks"}},
            ["code"],
        ),
        use_browser,
    ),
]
