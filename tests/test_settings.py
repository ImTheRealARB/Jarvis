"""
The settings list (jarvis/settings/schema.py) must match what config.py
reads and what .env.example documents; saving must keep .env's comments.
"""

import re
from pathlib import Path

from jarvis.settings import store
from jarvis.settings.schema import BY_ENV, HOTKEY_CHOICES, SECTION_GROUPS, SECTIONS, SETTINGS

ROOT = Path(__file__).resolve().parents[1]
CONFIG = (ROOT / "jarvis" / "config.py").read_text(encoding="utf-8")


def _config_settings() -> dict[str, str | None]:
    """{NAME: default} for every os.getenv / _required / _optional in config.py."""
    found: dict[str, str | None] = {}
    for name, default in re.findall(r'os\.getenv\("([A-Z_]+)",\s*r?"([^"]*)"\)', CONFIG):
        found[name] = default
    for name in re.findall(r'_(?:required|optional)\("([A-Z_]+)"\)', CONFIG):
        found[name] = None
    return found


def test_schema_matches_config():
    in_config = _config_settings()
    assert set(in_config) == set(BY_ENV), (
        f"only in config.py: {set(in_config) - set(BY_ENV)}; only in schema: {set(BY_ENV) - set(in_config)}"
    )
    for name, default in in_config.items():
        assert BY_ENV[name].default == default, f"{name}: config default {default!r}, schema {BY_ENV[name].default!r}"


def test_env_example_lists_every_setting():
    example = (ROOT / ".env.example").read_text(encoding="utf-8")
    missing = [s.env for s in SETTINGS if not re.search(rf"^#?\s*{s.env}=", example, re.M)]
    assert not missing, f".env.example is missing {missing}"


def test_hotkey_choices_match_hotkey_module():
    from jarvis.voice.hotkey import _KEYS

    assert set(HOTKEY_CHOICES) - {""} == set(_KEYS)


def test_save_keeps_comments_and_unsets(tmp_path):
    env = tmp_path / ".env"
    env.write_text("# my keys\nOPENCODE_GO_API_KEY=abc\nJARVIS_CITY=Pune  \n# end\n", encoding="utf-8")
    assert store.save({"JARVIS_CITY": None, "JARVIS_TTS_SPEED": "1.1", "JARVIS_VAULT": r"C:\Notes\Vault"}, env) == {}
    text = env.read_text(encoding="utf-8")
    assert "# my keys" in text and "# end" in text
    assert "JARVIS_CITY" not in text
    values = store.read(env)
    assert values["JARVIS_TTS_SPEED"] == "1.1"
    assert values["JARVIS_VAULT"] == r"C:\Notes\Vault"
    assert values["OPENCODE_GO_API_KEY"] == "abc"


def test_save_rejects_bad_values_and_writes_nothing(tmp_path):
    env = tmp_path / ".env"
    env.write_text("OPENCODE_GO_API_KEY=abc\n", encoding="utf-8")
    errors = store.save({"JARVIS_TTS_SPEED": "fast", "JARVIS_TIMEZONE": "Mars/Base", "JARVIS_CITY": "Pune",
                         "OPENCODE_GO_API_KEY": ""}, env)
    assert set(errors) == {"JARVIS_TTS_SPEED", "JARVIS_TIMEZONE", "OPENCODE_GO_API_KEY"}
    assert "JARVIS_CITY" not in env.read_text(encoding="utf-8")


def test_hotkey_none_is_written_as_empty(tmp_path):
    env = tmp_path / ".env"
    assert store.save({"JARVIS_HOTKEY": ""}, env) == {}
    assert store.read(env) == {"JARVIS_HOTKEY": ""}


def test_every_section_has_a_menu_group():
    # The settings window's left menu groups sections under headings; a section
    # added to SECTIONS without a group would crash state() with a KeyError.
    assert set(SECTION_GROUPS) == set(SECTIONS)


GOOD_TOKEN = "t" * 40


def test_save_refuses_combinations_jarvis_would_not_start_with(tmp_path):
    """config.py stops at these; the window must say so while it is still open."""
    env = tmp_path / ".env"
    # MCP on without a token, then with a short one, then right.
    assert set(store.save({"JARVIS_MCP": "true"}, env)) == {"JARVIS_MCP_TOKEN"}
    assert set(store.save({"JARVIS_MCP": "true", "JARVIS_MCP_TOKEN": "short"}, env)) == {"JARVIS_MCP_TOKEN"}
    assert not env.exists()  # nothing was written on the way
    assert store.save({"JARVIS_MCP": "true", "JARVIS_MCP_TOKEN": GOOD_TOKEN}, env) == {}
    # The same key twice (right_ctrl is the default Type key), and no way in at all.
    assert set(store.save({"JARVIS_HOTKEY": "right_ctrl"}, env)) == {"JARVIS_TYPE_HOTKEY"}
    assert set(store.save({"JARVIS_HOTKEY": "", "JARVIS_TYPE_HOTKEY": "", "JARVIS_PILL": "false"}, env)) == {"JARVIS_HOTKEY"}


def test_an_old_problem_does_not_block_other_changes(tmp_path):
    env = tmp_path / ".env"
    env.write_text("JARVIS_MCP=true\n", encoding="utf-8")  # already broken by hand
    assert store.save({"JARVIS_CITY": "Pune"}, env) == {}
    assert store.read(env)["JARVIS_CITY"] == "Pune"


def test_what_a_setting_needs_is_a_switch_that_comes_before_it():
    # The page hides a setting until its switch is on, so the switch must be
    # an on/off setting in the same section, above it, and not folded away.
    order = [s.env for s in SETTINGS]
    for s in SETTINGS:
        if s.needs:
            switch = BY_ENV[s.needs]
            assert switch.kind == "bool" and switch.section == s.section and not switch.advanced
            assert order.index(s.needs) < order.index(s.env)
        assert not (s.required and (s.needs or s.advanced)), f"{s.env} is required, so it must always show"


def test_running_status_follows_the_windows_objects(monkeypatch):
    from jarvis import running

    # Names of our own, so a Jarvis that really runs can't change the answer.
    monkeypatch.setattr(running, "MUTEX", "Local\\JarvisTestMutex")
    monkeypatch.setattr(running, "_READY", "Local\\JarvisTestReady")
    assert running.status() == "off"
    handle = running._k32.CreateMutexW(None, False, running.MUTEX)
    try:
        assert running.status() == "starting"
        running.mark_ready()
        assert running.status() == "ready"
    finally:
        running._k32.CloseHandle(running.wintypes.HANDLE(handle))
    assert running.status() == "off"  # Windows forgets it when Jarvis ends


def test_your_names_join_the_words_whisper_expects():
    """A fresh Python for each: the list is put together when the listener is imported."""
    import os
    import subprocess
    import sys

    def prompt(names):
        env = {**os.environ, "OPENCODE_GO_API_KEY": "test", "JARVIS_OWNER_NAME": "Test", "JARVIS_ENV_FILE": "", "JARVIS_NAMES": names}
        code = "from jarvis.voice.listener import _INITIAL_PROMPT as p; print('PROMPT', p)"
        done = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=60)
        assert done.returncode == 0, done.stderr
        return next(line for line in done.stdout.splitlines() if line.startswith("PROMPT"))

    assert prompt("").endswith("Figma, Substack.")  # nothing set: exactly as before
    assert prompt("Meera, Hebbal, ").endswith("Substack, Meera, Hebbal.")  # last, and no stray comma


def test_a_list_of_names_too_long_for_whisper_is_refused():
    from jarvis.settings import schema

    names = schema.BY_ENV["JARVIS_NAMES"]
    assert schema.validate(names, "Meera, Hebbal") is None
    assert "at most 400" in schema.validate(names, "x" * 401)
