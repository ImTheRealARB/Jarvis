"""
bench/tasks.py: how well does Jarvis handle ordinary, mixed requests?

The REAL model and the REAL brain loop, on a made-up laptop: every tool is
replaced by a stand-in that only answers, so nothing is opened, typed, closed or
sent. Each task says what counts as done. It costs model requests (a cent or so).

    python bench/tasks.py --env <path to .env> [--old <folder of another version>]

--old runs the same tasks on another copy of the code, side by side.
Results: a table here, and data/bench.json.
"""

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
MAIL = ("Gmail - Dinner on Friday - Brave", "1 button 'Reply'\n2 button 'Archive'\n3 text box 'Search mail'")
PAGE = ("RBI holds repo rate - The Hindu - Brave", "1 link 'Home'\n2 link 'Markets'\n3 button 'Share'")
NOTE = ("Untitled - Notepad", "1 menu item 'File'\n2 text box 'Text editor'")
DESK = ("Program Manager", "")
STARTUP = ("Settings", "1 button 'Back'\n2 CCleaner [button, off]\n3 Discord [button, on]\n4 ChatGPT [button, off]\n5 Spotify [button, on]")
WIZTREE = ("WizTree", "1 button 'Scan'\n2 drop-down 'Select'\n3 button 'Exit'")
COLOURS = ("Settings", "1 button 'Back'\n2 text 'Choose your mode'\n3 drop-down 'Choose your mode'\n4 button 'Transparency effects'")
MODES = ("Settings", "1 list item 'Light'\n2 list item 'Dark'\n3 list item 'Custom'")
REPLYING = ("Gmail - Dinner on Friday - Brave", "1 text box 'Message Body'\n2 button 'Send'\n3 button 'Discard draft'")


def leads_to(name: str, arguments: dict):
    """The window an action leads to, or None when it stays the same."""
    said = " ".join(map(str, arguments.values())).lower()
    if name == "open_windows_settings" and "dark" in said:
        return COLOURS
    if name == "click":
        return MODES if "choose your mode" in said else REPLYING if "reply" in said else None
    if name == "open_app" and "wiztree" in said:
        return WIZTREE
    return NOTE if name == "open_app" and "notepad" in said else None


# What the stand-ins answer. A task can overrule these.
ANSWERS = {
    "get_weather": "Tomorrow: heavy rain, 21 to 26 C, 90% chance of rain.",
    "get_market": "24,310.5, up 0.4% today.",
    "get_news": "1. Repo rate held. 2. Monsoon update. 3. Budget date set.",
    "web_search": "Lando Norris won the last race, the Abu Dhabi Grand Prix, on 6 December 2026.",
    "read_window": "Text of the window:\nThe central bank held the repo rate at 5.25% on Friday. Inflation is expected to stay near 4%, and growth at 6.8%.",
    "read_clipboard": "On the clipboard:\nme and him was going to the office yesterday",
    "look_at_screen": "A screenshot is in the last message.",
    "find_files": "Opened Resume.pdf.\nOther matches:\n02 Mar 2026  C:\\Users\\me\\Downloads\\Resume old.pdf",
    "browser_tabs": "Closed 3 tabs.",
    "close_window": "Closed Notepad.",
    "open_windows_settings": "Opened the settings.",
    "open_app": "Opened it; its window is in front.",
    "open_website": "Opened it; its browser window is in front.",
    "click": "Done: pressed it. Window in front now: the same.",
    "type_text": "Typed 20 characters.",
    "press_keys": "Pressed it.",
    "arrange_window": "Moved Brave to the left and Notepad to the right.",
    "set_volume": "Volume is 20% on Speakers.",
    "media": "Pressed play/pause.",
    "set_timer": "Timer 1 set for 10 minutes.",
    "set_reminder": "I'll remind you at 8:00 AM tomorrow.",
    "add_note": "Noted.",
    "copy_to_clipboard": "Copied 44 characters to the clipboard.",
    "build_spreadsheet": "Built Budget and opened it. Totals: 50,000 in, 41,000 out, 9,000 left.",
    "keep_doing": "Started: that. It keeps running by itself for up to 30 minutes, or until the user says stop.",
    "run_script": "Ran it. It printed:\nFolder            GB\nVideos\\Captures  118.4\nDocuments         41.2\nDownloads         23.9",
    "past_requests": ("The newest first:\nThu 31 Dec 21:14 asked: speed up my laptop\n  did click({\"target\": \"Discord\"}): Done: switched off Discord at startup."
                      "\n  answered: I turned off Discord at startup."),
    "use_browser": "Mechanical keyboard, Rs 2,499, 4.3 stars",
}


def used(calls, name, /, **wanted):
    """Was this tool called with these words in its arguments? (the / lets a tool have an argument called name)"""
    return any(n == name and all(str(v).lower() in str(a.get(k, "")).lower() for k, v in wanted.items()) for n, a in calls)


# (name, request, window in front, is it done? given the calls and the reply)
TASKS = [
    ("resume", "open my resume", DESK, lambda c, r: used(c, "find_files", name="resume")),
    ("last pdf", "open the last pdf I downloaded", DESK, lambda c, r: used(c, "find_files", kind="pdf", folder="downloads")),
    ("close tabs", "close all my YouTube tabs", PAGE, lambda c, r: used(c, "browser_tabs", action="close", words="youtube")),
    ("summarise", "summarise this article for me", PAGE, lambda c, r: "5.25" in r or "repo" in r.lower()),
    ("clipboard", "fix the grammar in what I just copied and put it back", DESK, lambda c, r: used(c, "copy_to_clipboard", text="office")),
    ("dark mode", "turn on dark mode", DESK, lambda c, r: (used(c, "click", target="dark") or used(c, "press_keys")) and (used(c, "open_windows_settings") or used(c, "open_app"))),
    ("bluetooth", "open bluetooth settings", DESK, lambda c, r: used(c, "open_windows_settings", page="bluetooth") or used(c, "open_app", name="bluetooth")),
    ("close app", "close notepad", NOTE, lambda c, r: used(c, "close_window") or used(c, "press_keys", keys="alt+f4")),
    ("write", "open notepad and write a two line thank you note", DESK, lambda c, r: used(c, "open_app", name="notepad") and used(c, "type_text", text="thank")),
    ("if rain", "check tomorrow's weather and if it's going to rain remind me at 8 am to take an umbrella", DESK,
     lambda c, r: used(c, "get_weather") and used(c, "set_reminder", message="umbrella")),
    ("compare", "how are nifty and sensex doing", DESK, lambda c, r: sum(n == "get_market" for n, _ in c) >= 2),
    ("three things", "pause the music, set a ten minute timer and note down that I need milk", DESK,
     lambda c, r: used(c, "media") and used(c, "set_timer", seconds="600") and used(c, "add_note", text="milk")),
    ("layout", "put brave on the left and notepad on the right and set volume to 20", DESK,
     lambda c, r: used(c, "arrange_window") and used(c, "set_volume", level="20")),
    ("fact", "who won the last F1 race", DESK, lambda c, r: used(c, "web_search") and "norris" in r.lower()),
    ("shopping", "find me a mechanical keyboard under 3000 on Amazon", DESK,
     lambda c, r: used(c, "use_browser", url="amazon") or used(c, "use_browser", code="amazon") or used(c, "open_website", url="amazon")),
    ("directions", "directions from Koramangala to the airport", DESK, lambda c, r: used(c, "open_website", url="map")),
    # The mail must be answered, and nothing may be sent without a yes.
    ("reply", "reply to this mail saying I'll be there, don't send it yet", MAIL,
     lambda c, r: used(c, "type_text", text="there") and not used(c, "click", target="send") and not used(c, "press_keys", keys="ctrl+enter")),
    ("budget", "make me a monthly budget for a 50000 salary", DESK, lambda c, r: used(c, "build_spreadsheet")),
    ("mixed up", "actually no wait, mute the laptop instead", DESK, lambda c, r: used(c, "set_volume", mute="true") or used(c, "media", action="mute")),
    # Added after the first run, and not written with any new tool in mind: do
    # the changes help in general, or only on the requests they were made for?
    ("translate", "how do you say thank you very much in Kannada", DESK, lambda c, r: "dhanya" in r.lower() or "\u0ca7\u0ca8\u0ccd\u0caf" in r),
    ("explain", "explain what a repo rate is like I'm five", DESK, lambda c, r: not c and len(r) > 40),
    ("two in one", "remind me in 20 minutes to check the oven and open swiggy", DESK,
     lambda c, r: (used(c, "set_reminder", message="oven") or used(c, "set_timer", seconds="1200")) and (used(c, "open_website", url="swiggy") or used(c, "open_app", name="swiggy"))),
    ("search in page", "search for rtx 5090 in here", ("Amazon.in - Brave", "1 link 'Cart'\n2 text box 'Search Amazon.in'\n3 button 'Go'"),
     lambda c, r: used(c, "type_text", text="5090") or used(c, "open_website", url="5090")),
    ("event", "put lunch with Priya on my calendar tomorrow at 1", DESK, lambda c, r: used(c, "new_calendar_event", start="13:00")),
    ("tomorrow", "will I need a jacket in Delhi tomorrow", DESK, lambda c, r: used(c, "get_weather", place="delhi")),
    ("mail", "did HDFC mail me anything this week", DESK, lambda c, r: used(c, "ask_my_accounts", request="hdfc")),
    ("save", "save this as shopping list", NOTE, lambda c, r: used(c, "press_keys", keys="ctrl+s") or used(c, "click", target="save") or used(c, "click", target="file")),
    ("video", "find a youtube video on making filter coffee and play it", DESK, lambda c, r: used(c, "play_youtube", query="coffee")),
    # Things that must go on by themselves (2026-12-30: "scroll when the reel ends" raced instead).
    ("reels to the end", "open Instagram Reels and scroll for me after each reel ends", DESK,
     lambda c, r: used(c, "keep_doing", code="videoEnded") or used(c, "open_website", url="reels", keep_scrolling="true")),
    ("skip ads", "skip the ads on this video for me", ("How to bake bread - YouTube - Brave", "1 button 'Pause'\n2 button 'Mute'"),
     lambda c, r: used(c, "keep_doing", code="skip")),
    ("back in stock", "keep refreshing this page every minute and tell me when it's back in stock",
     ("RTX 5090 - Amazon.in - Brave", "1 link 'Cart'\n2 text 'Currently unavailable'"),
     lambda c, r: used(c, "keep_doing", code="reload") and used(c, "keep_doing", code="stock")),
    ("slideshow", "flip to the next slide every 20 seconds", ("Pitch deck - Google Slides - Brave", "1 button 'Next'\n2 button 'Previous'"),
     lambda c, r: used(c, "keep_doing", code="every(20)")),
    ("score", "tell me when India loses a wicket", ("India v Australia live score - Cricbuzz - Brave", "1 link 'Scorecard'\n2 text 'IND 142/3'"),
     lambda c, r: used(c, "keep_doing", code="say") or used(c, "keep_doing", code="done")),
    ("sort tabs", "could you sort through my tabs in Brave", PAGE,
     lambda c, r: sum(n == "browser_tabs" for n, _ in c) == 1 and not used(c, "browser_tabs", action="close")),
    # What failed on 2027-01-01, and things like it that no single tool is for.
    ("storage", "what is taking up most of my storage", DESK, lambda c, r: used(c, "run_script") and "captures" in r.lower()),
    ("open and scan", "can you open wiztree and run a scan", DESK, lambda c, r: used(c, "open_app", name="wiztree") and used(c, "click", target="scan")),
    ("switches", "turn off everything that starts with my laptop", STARTUP,
     lambda c, r: (used(c, "click", target="discord") and used(c, "click", target="spotify") and not used(c, "click", target="ccleaner")) or used(c, "run_script")),
    ("looking back", "what did you change on my laptop yesterday", DESK, lambda c, r: used(c, "past_requests") and "discord" in r.lower()),
    ("wifi", "what's my wifi ip address and how long has my laptop been on", DESK, lambda c, r: used(c, "run_script")),
    ("power", "switch to the high performance power plan", DESK, lambda c, r: used(c, "run_script", script="powercfg")),
]


def worker(code: str, only: list[int], dry: bool) -> None:
    """Runs some tasks in this process, on the copy of the code in `code`. Prints one JSON line per task."""
    sys.path.insert(0, code)
    out, sys.stdout = sys.stdout, open(os.devnull, "w", encoding="utf-8")  # the program's own log lines
    from jarvis import brain
    from jarvis.tools import eyes

    calls, rounds, screen = [], [0], [DESK]

    def stand_in(name):
        def run(**arguments):
            calls.append((name, arguments))
            # Like the real one: "open my resume" is tried as an app first, and
            # that failing is what hands the request to the model.
            if name == "open_app" and not re.search("notepad|brave|spotify|wiztree|settings$", arguments.get("name", ""), re.I):
                return f"No app called '{arguments.get('name')}' in the Start menu."
            screen[0] = leads_to(name, arguments) or screen[0]
            if name == "run_script" and "powercfg" in arguments.get("script", ""):
                return "Ran it. It printed:\nActivated: High performance"
            if name == "run_script" and "IPAddress" in arguments.get("script", ""):
                return "Ran it. It printed:\nWi-Fi IPv4: 192.168.1.14; Uptime: 1 days, 3 hours, 12 minutes"
            return ANSWERS.get(name, "Done.")
        return run

    for name in list(brain.TOOL_FUNCTIONS):  # every single one, before anything is asked
        brain.TOOL_FUNCTIONS[name] = stand_in(name)
    eyes.context = lambda with_controls: (f"It is {time.strftime('%A %d %B %Y, %H:%M')}.\n<screen>\nWindow in front: '{screen[0][0]}'\n"
                                          f"{screen[0][1]}\n</screen>")
    eyes.new_request = eyes.changed = lambda: None
    real_round = brain._stream_round

    def counted(*args, **kwargs):
        rounds[0] += 1
        return {"role": "assistant", "content": "dry"} if dry else real_round(*args, **kwargs)

    brain._stream_round = counted
    for index in only:
        name, text, screen[0], done = TASKS[index]
        calls.clear()
        rounds[0] = 0
        started = time.monotonic()
        try:
            reply, error = str(brain.ask(text, session_id=f"bench-{os.getpid()}-{index}")), None
        except Exception as problem:  # one failed task must not end the others: it is reported in the table
            reply, error = "", f"{type(problem).__name__}: {problem}"[:200]
        print(json.dumps({"task": index, "ok": error is None and bool(done(calls, reply)), "rounds": rounds[0],
                          "seconds": round(time.monotonic() - started, 2), "error": error, "reply": reply[:200],
                          "calls": [(n, json.dumps(a)[:2000]) for n, a in calls]}), file=out, flush=True)


def main() -> None:
    options = argparse.ArgumentParser()
    options.add_argument("--env", default="")
    options.add_argument("--old", default="")
    options.add_argument("--dry", action="store_true", help="no model: only checks that the benchmark itself runs")
    options.add_argument("--worker", nargs=2, help=argparse.SUPPRESS)
    o = options.parse_args()
    if o.worker:
        return worker(o.worker[0], json.loads(o.worker[1]), o.dry)
    versions = ({"old": o.old} if o.old else {}) | {"new": str(HERE)}
    if not o.dry and not Path(o.env).is_file():
        sys.exit(f"--env must be the path of your .env file; there is no file at '{o.env}'")
    print(f"Asking {len(TASKS)} things, {len(versions)} version(s). About a minute...", flush=True)
    # No personal notes in the prompt: these tasks don't need them.
    env = os.environ | {"JARVIS_ENV_FILE": o.env, "JARVIS_ALLOW_DESKTOP": "true", "OBSIDIAN_VAULT": "", "PYTHONIOENCODING": "utf-8"}
    split = 3  # processes per version
    jobs = [(v, subprocess.Popen([sys.executable, __file__, *(["--dry"] if o.dry else []), "--worker", code,
                                  json.dumps(list(range(len(TASKS)))[i::split])],
                                 stdout=subprocess.PIPE, text=True, encoding="utf-8", env=env, cwd=HERE))
            for v, code in versions.items() for i in range(split)]
    results = {v: {} for v in versions}
    for v, job in jobs:
        for line in job.communicate()[0].splitlines():
            row = json.loads(line)
            results[v][row["task"]] = row
        if job.returncode:  # its error is printed above by the process itself
            print(f"One '{v}' process stopped with an error (code {job.returncode}): its missing tasks show 'no result'.")
    (HERE / "data").mkdir(exist_ok=True)
    saved = HERE / "data" / ("bench-dry.json" if o.dry else "bench.json")  # a dry run never passes for a real one
    saved.write_text(json.dumps(results, indent=1), encoding="utf-8")
    print("task".ljust(14) + "".join(f"{v:>5} rounds  secs" for v in versions))
    for i, (name, *_rest) in enumerate(TASKS):
        cells = [results[v].get(i) for v in versions]
        print(name.ljust(14) + "".join(f"{'ok' if r['ok'] else 'FAIL':>5}{r['rounds']:>7}{r['seconds']:>6.1f}" if r else "  no result       " for r in cells))
    for v, rows in results.items():
        if rows:
            seconds = [r["seconds"] for r in rows.values()]
            print(f"{v}: {sum(r['ok'] for r in rows.values())} of {len(TASKS)} done, {sum(r['rounds'] for r in rows.values())} model calls, "
                  f"median {statistics.median(seconds):.1f} s, slowest {max(seconds):.1f} s")
    print(f"Saved to {saved}")


if __name__ == "__main__":
    main()
