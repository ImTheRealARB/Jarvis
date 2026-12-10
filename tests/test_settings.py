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
