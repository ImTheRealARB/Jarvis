"""
spreadsheet.py: build a spreadsheet (e.g. a financial model) and open it in GridCraft.

This tool:
  1. Accepts {row number: cells from column A} so the model explicitly numbers
     every row and avoids off-by-one reference errors.
  2. Checks for invalid references (e.g. A0), self-references, or blank cells.
  3. Runs gridcraft-cli headless (~0.1 s) to build and compute formulas.
  4. Reads calculated values back and rejects any #VALUE!, #REF!, etc.
  5. Saves to Documents\\Jarvis Sheets (without overwriting) and opens GridCraft.
"""

import csv
import io
import json
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from jarvis import config, stop
from jarvis.tools import desktop
from jarvis.tools.schema import tool

_FOLDER = Path.home() / "Documents" / "Jarvis Sheets"
_APP = config.GRIDCRAFT_CLI.with_name("gridcraft.exe")

_REF = re.compile(r"(?<![A-Za-z_:$])\$?([A-Z]{1,3})\$?([0-9]+)(?![0-9A-Za-z_(:])")
_ERROR = re.compile(r"^#(VALUE!|REF!|DIV/0!|NAME\?|N/A|NUM!|NULL!|SPILL!|CALC!)")


def _column_letters(index: int) -> str:
    """0 -> A, 25 -> Z, 26 -> AA."""
    letters = ""
    index += 1
    while index:
        index, rest = divmod(index - 1, 26)
        letters = chr(65 + rest) + letters
    return letters


def _column_index(letters: str) -> int:
    """A -> 0, Z -> 25, AA -> 26."""
    number = 0
    for ch in letters:
        number = number * 26 + ord(ch) - 64
    return number - 1


def _empty_references(rows: list) -> list[str]:
    """Flag formulas pointing at invalid (e.g. A0), self, or blank cells."""
    problems = []
    for r, row in enumerate(rows):
        for c, value in enumerate(row):
            if not (isinstance(value, str) and value.startswith("=")):
                continue
            formula = re.sub(r'"[^"]*"', '""', value)
            for col, row_number in _REF.findall(formula):
                rr, cc = int(row_number) - 1, _column_index(col)
                if rr < 0 or cc < 0:
                    problems.append(f"{_column_letters(c)}{r + 1} ({value}) uses invalid cell {col}{row_number}")
                    continue
                if (rr, cc) == (r, c):
                    problems.append(f"{_column_letters(c)}{r + 1} ({value}) uses its own cell")
                    continue
                target = rows[rr][cc] if 0 <= rr < len(rows) and 0 <= cc < len(rows[rr]) else None
                if target is None or target == "":
                    problems.append(f"{_column_letters(c)}{r + 1} ({value}) uses {col}{row_number}, which is empty")
    return problems


def _short(value: str) -> str:
    """22321.428571 -> 22321.4 (6 significant digits is plenty to talk about)."""
    try:
        return f"{float(value):.6g}"
    except ValueError:
        return value


def _cli(*args: str) -> str:
    done = subprocess.run(
        [str(config.GRIDCRAFT_CLI), *args],
        capture_output=True, text=True, encoding="utf-8", timeout=60,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if done.returncode != 0:
        raise RuntimeError(f"gridcraft-cli {args[0]} failed: {(done.stderr or done.stdout).strip()[:500]}")
    return done.stdout


def _open_in_gridcraft(path: Path) -> str:
    subprocess.Popen([str(_APP), str(path)])
    # GridCraft may title its window with either "Model" (stem) or "Model.xlsx".
    stem = path.stem.lower()
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        hwnd = desktop._find_window(stem)
        if stop.requested():  # you pressed Stop: don't pull the window in front of you
            return "The file is saved, but the user stopped before its window opened."
        if hwnd:
            desktop._bring_to_front(hwnd)
            return "It's open in GridCraft."
        time.sleep(0.2)
    raise RuntimeError(f"Saved {path}, but GridCraft didn't show its window within 10 s.")


def _to_grid(rows: dict) -> list[list]:
    """{"1": [...], "4": [...]} -> 0-indexed grid list; missing rows are blank."""
    numbers = {int(key): list(cells) for key, cells in rows.items()}
    if not numbers or min(numbers) < 1:
        raise ValueError("rows needs row numbers starting at 1")
    grid: list[list] = [[] for _ in range(max(numbers))]
    for number, cells in numbers.items():
        grid[number - 1] = cells
    return grid


def build_spreadsheet(name: str, rows: dict, formats: dict | None = None, open_it: bool = True) -> str:
    rows = _to_grid(rows)
    width = max((len(row) for row in rows), default=0)
    if width == 0:
        raise ValueError("Spreadsheet has no cells.")

    problems = _empty_references(rows)

    with tempfile.TemporaryDirectory() as scratch:
        draft = Path(scratch) / "draft.xlsx"
        commands = [
            {"command": "range.setValues", "params": {"range": "A1", "values": rows}},
            {"command": "home.bold", "params": {"range": f"A1:{_column_letters(width - 1)}1", "on": True}},
            {"command": "home.bold", "params": {"range": f"A1:A{len(rows)}", "on": True}},
        ]
        for cell_range, code in (formats or {}).items():
            commands.append({"command": "home.numberFormat", "params": {"range": cell_range, "code": code}})
        commands.append({"command": "home.autofitColumnWidth", "params": {}})
        values_csv = Path(scratch) / "values.csv"
        commands.append({"command": "file.exportCsv", "params": {"path": str(values_csv), "values": True}})
        script = Path(scratch) / "build.jsonl"
        script.write_text("\n".join(json.dumps(c) for c in commands), encoding="utf-8")
        _cli("run", "--script", str(script), "--out", str(draft), "--quiet")

        values = list(csv.reader(io.StringIO(values_csv.read_text(encoding="utf-8-sig"))))
        for r, row in enumerate(values):
            for c, value in enumerate(row):
                if _ERROR.match(value.strip()):
                    formula_text = rows[r][c] if r < len(rows) and c < len(rows[r]) else "?"
                    problems.append(f"{_column_letters(c)}{r + 1} shows {value.strip()} (formula: {formula_text})")

        if problems:
            return "NOT saved, fix these and call build_spreadsheet again:\n" + "\n".join(problems[:20])

        _FOLDER.mkdir(parents=True, exist_ok=True)
        safe = re.sub(r'[<>:"/\\|?*]', "", name).strip() or "Sheet"
        path = _FOLDER / f"{safe}.xlsx"
        number = 2
        while path.exists():
            path = _FOLDER / f"{safe} {number}.xlsx"
            number += 1
        shutil.copy(draft, path)

    table = "\n".join(",".join(_short(v) for v in row) for row in values[:60])
    opened = _open_in_gridcraft(path) if open_it else "Not opened."
    return f"Saved {path}. {opened}\nCalculated values:\n{table}"


TOOLS = [
    (
        tool(
            "build_spreadsheet",
            "Build a spreadsheet, e.g. a financial model, budget or table, save it and open it in GridCraft. "
            "Use this for ANY spreadsheet work; never type a sheet in with type_text. "
            "rows maps each spreadsheet ROW NUMBER to that row's cells, starting at column A: "
            "{\"1\": [\"\", 2026, 2027], \"3\": [\"Growth\", 0.1], \"5\": [\"Revenue\", 100, \"=B5*(1+$B$3)\"]}. "
            "Decide the row number of every row first, then write formulas using those numbers "
            "(in that example B3 is the growth rate and B5 the first revenue). Row numbers you leave out "
            "are blank rows. Put labels in column A and years or periods across row 1. Put assumptions "
            "(growth, margins, tax, WACC) in their own labelled rows and point formulas at those cells instead "
            "of typing numbers into formulas. Formulas are strings starting with '='. The tool checks the "
            "sheet and, if any formula is broken, saves nothing and tells you what to fix. It returns the "
            "calculated values.",
            {
                "name": {"type": "string", "description": "File name, e.g. 'Simple DCF model'"},
                "rows": {
                    "type": "object",
                    "description": "Row number (as a string) -> that row's cells from column A. "
                    "Each cell is a number, a text, a formula ('=B2*(1+B3)') or null.",
                    "additionalProperties": {"type": "array", "items": {"type": ["string", "number", "null"]}},
                },
                "formats": {
                    "type": "object",
                    "description": "Optional number formats: cell range -> format code, e.g. "
                    "{'B2:F8': '#,##0', 'B10:F10': '0.0%'}",
                    "additionalProperties": {"type": "string"},
                },
                "open_it": {"type": "boolean", "description": "Open it in GridCraft (default true)"},
            },
            ["name", "rows"],
        ),
        build_spreadsheet,
    ),
]
