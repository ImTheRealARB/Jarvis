"""
tools/: everything Jarvis can DO, beyond talking.

How "tool calling" works (the key idea of this whole project):
1. We send the AI model a list of tools: a name, a one-line description,
   and the inputs each one takes (written as a JSON schema).
2. When you ask "play Arijit Singh", the model does not answer
   in words. It replies "call spotify_play with query='Arijit Singh'".
3. Our code (brain.py) runs that Python function and sends the result
   back to the model, which then answers you in words.

Each tool module exposes TOOLS: a list of (schema, python_function) pairs.
To add a new integration, write a new module and add it to load_tools().
"""

from jarvis import config
from jarvis.tools import basic, info, laptop, notes, reminders, routine_tools, screen, settings_tool, tricks, web


def load_tools():
    """Collect every tool whose integration is configured.

    Returns (schemas, functions):
      schemas   -> the tool list sent to the model with every request
      functions -> dict: tool name -> the Python function to run
    """
    # Always on: need no accounts (look_at_screen uses the same OpenCode key as the brain).
    modules = [basic, laptop, reminders, notes, info, screen, web, settings_tool, routine_tools, tricks]
    enabled = ["time", "laptop basics", "reminders", "notes", "weather/news/markets", "screen reading", "web pages", "settings", "routines"]

    if config.HISTORY:
        from jarvis.tools import past

        modules.append(past)
        enabled.append("your history")

    if config.POINTER:
        from jarvis.tools import guiding, marking, pointing

        # Guide mode and screen marks draw in the same overlay, so they live under the same switch.
        modules += [pointing, guiding, marking]
        enabled.append("pointing cursor, guide mode and screen marks")

    if config.OBSIDIAN_VAULT:
        from jarvis.tools import memory

        modules.append(memory)
        enabled.append("memory (Obsidian)")
    # Alfred (the notes, tasks and calendar app). Its own switch is the only
    # setting: "Let Jarvis in" makes a token, and the token turns this on.
    from jarvis.tools import alfred

    if alfred.token():
        modules.append(alfred)
        enabled.append("Alfred (tasks, calendar, mail, notes)")

    if config.CLAUDE_CONNECTORS:
        from jarvis.tools import claude_connectors

        modules.append(claude_connectors)
        enabled.append("Gmail/Calendar/Drive via Claude Code")
    if config.COMPOSIO_API_KEY and config.COMPOSIO_USER_ID:
        from jarvis.tools import composio_tools

        modules.append(composio_tools)
        enabled.append("gmail/calendar (Composio)")

    if config.SPOTIFY_CLIENT_ID and config.SPOTIFY_CLIENT_SECRET:
        from jarvis.tools import spotify  # imported only when used

        modules.append(spotify)
        enabled.append("spotify")

    if config.ANTHROPIC_API_KEY:
        from jarvis.tools import claude

        modules.append(claude)
        enabled.append("claude")

    if config.ALLOW_DESKTOP:
        from jarvis.tools import browse, claude_code, clicking, commands, desktop, files, reading, standing, windows

        modules += [desktop, clicking, commands, browse, claude_code, windows, files, reading, standing]
        enabled.append("laptop control (desktop, files, tabs, scripts, Claude Code)")
        enabled.append("web search + browser")
        if config.GRIDCRAFT_CLI.exists():
            from jarvis.tools import spreadsheet

            modules.append(spreadsheet)
            enabled.append("spreadsheets (GridCraft)")
        else:
            print(f"[jarvis] spreadsheets off: {config.GRIDCRAFT_CLI} not found")

    print(f"[jarvis] tools enabled: {', '.join(enabled)}")

    schemas, functions = [], {}
    for module in modules:
        for schema, fn in module.TOOLS:
            schemas.append(schema)
            functions[schema["function"]["name"]] = fn
    return schemas, functions
