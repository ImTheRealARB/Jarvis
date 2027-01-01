"""
commands.py: run_script, Jarvis's general way to do what no other tool does.

"What is taking up my storage", "why is my laptop slow", "switch to the high
performance power plan": there is no point in a tool for each. The model writes a
short PowerShell script on the spot, and this runs it. PowerShell, because it is
part of Windows and because Windows can take a script apart for us (see below).

What keeps it safe, in this order (the model decides none of it):
  1. REFUSED: what can wreck the laptop or hand over your passwords is never run,
     with or without a yes: wiping a disk, deleting Windows or your whole user
     folder, switching off virus protection, reading saved passwords.
  2. run_script.ps1 takes the script apart with Windows' own parser. If every
     command in it only looks, it runs at once.
  3. Small changes that are easy to undo (a new folder, a power plan, one of your
     own Windows preferences) also run at once, because you asked for them. Not
     after Jarvis has read a web page or an email, whose text could be steering it.
  4. Anything else is asked about first. The question shows the commands that
     change something, and your yes runs exactly that script, once.

No such list is perfect, and REFUSED is only the seat belt: step 4 is the brake.
"""

import json
import re
import time
from pathlib import Path

from jarvis import admin, approval, config, stop
from jarvis.instant import DRY_RUN_PREFIX
from jarvis.tools import script_runner
from jarvis.tools.schema import tool

MAX_SECONDS = 600
_SHOWN = 6000  # characters of output the model gets: about 2,000 tokens, sent again with every later round

_PROTECTED = (r"(?:[A-Za-z]:[\\/]*(?:\*|[\"'\s;|)]|$)"  # a whole drive
              r"|[\\/](?:Windows|Program Files(?: \(x86\))?|ProgramData|Users)[\\/]*(?:\*|[\"';|)]|\s|$)"
              r"|[\\/]Windows[\\/]System32|[\\/]Users[\\/][^\\/\"';|]+[\\/]*(?:\*|[\"';|)]|\s|$)"
              r"|(?:\$HOME|\$env:USERPROFILE|\$env:SystemRoot|\$env:windir|\$env:SystemDrive|\$env:ProgramFiles|~)[\\/]*(?:\*|[\"'\s;|)]|$)"
              r"|[\\/]Documents[\\/]*(?:\*|[\"'\s;|)]|$)|[\\/]Documents[\\/]Jarvis\b)")
# (what to look for, what to call it)
_REFUSED = [(re.compile(pattern, re.I | re.S), what) for pattern, what in (
    (r"\b(?:Format-Volume|Clear-Disk|Initialize-Disk|Remove-Partition|Set-Partition|Reset-PhysicalDisk|diskpart)\b|\bformat(?:\.com)?\s+[a-z]:",
     "wiping or repartitioning a disk"),
    (r"\b(?:bcdedit|bootrec|bcdboot|reagentc)\b", "changing how Windows starts"),
    (r"\bvssadmin\b.*\bdelete\b|\bwbadmin\b.*\bdelete\b|\bDisable-ComputerRestore\b|\bcipher\b.*/w", "deleting backups or restore points"),
    (r"\bSet-MpPreference\b|\bAdd-MpPreference\b|\bRemove-MpPreference\b|\bUninstall-WindowsFeature\b.*Defender|DisableAntiSpyware|DisableRealtimeMonitoring"
     r"|\bSet-NetFirewallProfile\b.*False|\bnetsh\b.*firewall.*\boff\b|\bEnableLUA\b|ConsentPromptBehavior",
     "switching off Windows' protection"),
    (r"\b(?:Remove-Item|ri|rm|rmdir|rd|del|erase|Clear-Item|Clear-Content|takeown|icacls|Move-Item|mi|move)\b[^;|\n]*?" + _PROTECTED,
     "deleting or moving a whole drive, Windows or a main folder of yours"),
    (r"\breg(?:\.exe)?\s+delete\s+\"?(?:HKLM|HKEY_LOCAL_MACHINE|HKCR|HKEY_CLASSES_ROOT)\\?(?:SYSTEM|SAM|SECURITY|SOFTWARE)?\"?\s"
     r"|\bRemove-Item\b[^;|\n]*(?:HKLM:|HKEY_LOCAL_MACHINE)[\\/]*(?:SYSTEM|SAM|SECURITY|SOFTWARE)?[\\/]*(?:Microsoft[\\/]*)?[\"'\s]",
     "deleting a main part of the registry"),
    (r"\b(?:Remove-LocalUser|Disable-LocalUser|New-LocalUser|Add-LocalGroupMember|Set-LocalUser)\b|\bnet1?(?:\.exe)?\s+(?:user|localgroup)\b",
     "changing the accounts on this laptop"),
    # Ways to hide what a script does, or to run something fetched from the internet unseen.
    (r"-e(?:nc|ncodedcommand)?\s+[A-Za-z0-9+/=]{40,}|\bFromBase64String\b|\b(?:Invoke-Expression|iex)\b", "a hidden command"),
    # Passwords and keys: what a script prints goes to the model provider.
    (r"[\\/\"'\s*]\.env\b(?!\w)|[\\/]\.ssh\b|[\\/]\.aws\b|\bid_(?:rsa|ed25519)\b|\bLogin Data\b|\bcmdkey\b|\bvaultcmd\b"
     r"|\bwlan\b.*key\s*=\s*clear|\bConvertFrom-SecureString\b|\bremote\.key\b|Microsoft[\\/](?:Credentials|Protect|Vault)\b|config[\\/]SAM\b",
     "reading saved passwords or keys"),
)]

_asked: dict[str, tuple] = {}  # a question -> the exact script it was asked about
_running: list = []  # what stop has to end


def refusal(script: str) -> str | None:
    """What makes this a script that is never run, or None."""
    plain = script.replace("`", "")  # a backtick inside a word changes nothing for PowerShell, only for a reader
    return next((what for pattern, what in _REFUSED if pattern.search(plain)), None)


class _Here:
    """A script with Jarvis's own rights."""

    def __init__(self, script: str, allow: str) -> None:
        self._job = script_runner.Job(script, allow, str(Path.home()))
        self.output, self.end = self._job.output, self._job.kill


class _AsAdministrator:
    """The same through the helper (admin.py). Windows asks you the first time."""

    def __init__(self, script: str, allow: str) -> None:
        admin.ensure()
        self._number = admin.ask("run", script=script, allow=allow, folder=str(Path.home()))

    def output(self) -> tuple[str, bool]:
        answer = admin.ask("output", job=self._number)
        return answer["text"], answer["done"]

    def end(self) -> None:
        admin.ask("end", job=self._number)


def _end_all() -> None:
    for job in list(_running):
        job.end()


stop.on_stop(_end_all)


def _run(script: str, allow: str, as_admin: bool, seconds: float) -> tuple[dict, str, str]:
    """(what run_script.ps1 made of it, what the script printed, "" or why it was cut short)"""
    job = (_AsAdministrator if as_admin else _Here)(script, allow)
    _running.append(job)
    cut = ""
    try:
        deadline = time.monotonic() + seconds
        while True:
            text, done = job.output()
            if done:
                break
            if stop.requested() or time.monotonic() > deadline:
                cut = "the user pressed stop" if stop.requested() else f"it was not done after {seconds:.0f} s"
                job.end()
                break
            time.sleep(0.05)
    finally:
        _running.remove(job)
    first, _, printed = text.partition("\n")
    try:
        verdict = json.loads(first)
    except ValueError:
        if cut:  # ended before it was even judged
            return {"kind": "look", "changes": []}, "", cut
        raise RuntimeError(f"PowerShell itself failed: {text[:500] or 'it printed nothing'}") from None
    return verdict, printed.strip(), cut


def _shorten(text: str) -> str:
    """The start and the end of a long output: totals and errors tend to be at the end."""
    if len(text) <= _SHOWN:
        return text
    return (f"{text[:_SHOWN * 3 // 4].rstrip()}\n... ({len(text) - _SHOWN} characters left out: "
            f"have the script sort, filter or total) ...\n{text[-_SHOWN // 4:].lstrip()}")


def _question(what: str, changes: list[str], as_admin: bool) -> str:
    """Built from the commands themselves; the model's own words are only quoted."""
    shown = "; ".join(changes[:3]) + (f"; and {len(changes) - 3} more" if len(changes) > 3 else "")
    return (f'Shall I run this{" as administrator" if as_admin else ""}? It is for "{" ".join(what.split())[:80]}", '
            f"and it does: {shown}")


def run_script(script: str, what: str, as_admin: bool = False, seconds: float = 120) -> str:
    what_not = refusal(script)
    if what_not:
        print(f"[script] refused: {what_not}")
        return (f"Refused: this looks like {what_not}, which Jarvis never does, whoever asks. Don't try it another way. "
                "Tell the user, and that they can do it themselves.")
    if config.DRY_RUN:
        return f"{DRY_RUN_PREFIX}would run a script to {what}. Nothing was run."
    seconds = min(max(float(seconds), 5), MAX_SECONDS)
    exact = (script, what, as_admin)
    agreed = any(approval.said_yes_to(question) for question, asked in _asked.items() if asked == exact)
    allow = "all" if agreed else "look" if approval.careful() else "gentle"
    started = time.monotonic()
    verdict, printed, cut = _run(script, allow, as_admin, seconds)
    kind, changes = verdict["kind"], verdict["changes"]
    print(f"[script] {kind}{' (as administrator)' if as_admin else ''}: {what!r} in {time.monotonic() - started:.1f}s"
          f"{', ' + cut if cut else ''}, {len(printed)} characters")
    if kind == "broken":
        return f"Error: that is not valid PowerShell 5.1, so nothing was run. {' '.join(changes)}"
    if not agreed and (kind == "change" or kind == "gentle" and allow == "look"):
        question = _question(what, changes, as_admin)
        _asked.clear()  # only the newest question can be answered
        _asked[question] = exact
        return approval.request(question)
    result = f"It printed:\n{_shorten(printed)}" if printed else "It printed nothing."
    if cut:
        return f"Cut short: {cut}. {result}"
    return f"Ran it. {result}"


TOOLS = [
    (
        tool(
            "run_script",
            "Write and run a PowerShell 5.1 script on this laptop: for anything about the laptop no other tool does. Find out "
            "what fills the storage or slows it down, look through files, settings, programs, the network; change a Windows "
            "setting, tidy files, install with winget. Prefer it to opening a program and clicking around when the answer or "
            "the change is what the user wants. Never use it to open an app, a file or a page, to click or to type: open_app, "
            "find_files, open_website, click and type_text do that. Scripts that only look run at once; the app itself asks the user about changes, "
            "so don't ask first, and put all the changes into ONE script. Print short, sorted results (Select-Object -First 15), "
            "sizes in GB. To add up big folders fast, use robocopy in list mode: robocopy $dir NUL /L /E /BYTES /NFL /NDL /NJH /XJ /R:0 /W:0 /MT:16 "
            "and read its 'Bytes' line (hidden folders such as AppData count too).",
            {
                "script": {"type": "string", "description": "The PowerShell 5.1 script. No && or ||, nothing that waits for a key press."},
                "what": {"type": "string", "description": "What it is for, in a few plain words: 'find the biggest folders'"},
                "as_admin": {"type": "boolean", "description": "Run as administrator, only if it fails or can't work without (Windows asks the user once)"},
                "seconds": {"type": "number", "description": f"How long it may take (default 120, at most {MAX_SECONDS})"},
            },
            ["script", "what"],
        ),
        run_script,
    ),
]
