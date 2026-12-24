"""
store.py: read and write .env for the settings window.

Writes go through python-dotenv's set_key / unset_key, which change only the
one line for that setting and keep every other line and comment as it was.

A setting is either SET (a line "NAME=value" exists) or UNSET (no line, so
config.py uses its default). Clearing a field in the window unsets it,
except where an empty value means something (the hotkey's "(none)").
"""

from pathlib import Path

from dotenv import dotenv_values, set_key, unset_key

from jarvis.settings.schema import BY_ENV, Setting, validate, validate_together

ENV_PATH = Path(__file__).resolve().parents[2] / ".env"


def read(path: Path = ENV_PATH) -> dict[str, str]:
    """Every NAME=value line in .env (missing file = nothing set yet)."""
    if not path.exists():
        return {}
    return {k: (v or "") for k, v in dotenv_values(path).items()}


def _empty_is_a_value(setting: Setting) -> bool:
    return setting.kind == "choice" and "" in setting.choices


def save(changes: dict[str, str | None], path: Path = ENV_PATH) -> dict[str, str]:
    """
    Apply {NAME: value} to .env. value None (or "" where empty means nothing)
    removes the line, so the default applies. Nothing is written unless every
    value is valid; returns {NAME: error} for the ones that aren't.
    """
    errors: dict[str, str] = {}
    cleaned: dict[str, str | None] = {}
    for env, value in changes.items():
        setting = BY_ENV.get(env)
        if setting is None:
            errors[env] = "Unknown setting."
            continue
        if value is not None:
            value = value.strip()
            if value == "" and not _empty_is_a_value(setting):
                value = None
        if value is None:
            if setting.required:
                errors[env] = "Required."
                continue
            cleaned[env] = None
            continue
        problem = validate(setting, value)
        if problem:
            errors[env] = problem
        else:
            cleaned[env] = value
    if errors:
        return errors
    present = read(path)
    after = {**present, **{env: value for env, value in cleaned.items() if value is not None}}
    for env, value in cleaned.items():
        if value is None:
            after.pop(env, None)
    # Only complain about a combination this save is part of: an old problem in
    # .env must not stop you from changing your city.
    if (together := validate_together(after)) and together != validate_together(present):
        return together
    if not path.exists():
        path.write_text("", encoding="utf-8")
    for env, value in cleaned.items():
        if value is None:
            if env in present:
                unset_key(path, env)
        else:
            # quote_mode="never": plain NAME=value, so Windows paths keep
            # their backslashes and the file stays easy to read by hand.
            set_key(path, env, value, quote_mode="never")
    return {}
