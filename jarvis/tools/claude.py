"""
claude.py: lets Jarvis hand a hard question to Claude.

The Go model (Muse Ember by default) stays the everyday brain (fast, on your Go plan).
For deep reasoning or careful writing, it can call this tool.
Needs an Anthropic API key (pay per use, console.anthropic.com):
a Claude Pro subscription cannot be used here.
"""

import anthropic

from jarvis import config
from jarvis.tools.schema import tool

_client = anthropic.Anthropic(api_key=config.ANTHROPIC_API_KEY)


def ask_claude(question: str) -> str:
    message = _client.messages.create(
        model=config.CLAUDE_MODEL,
        max_tokens=600,
        system="Answer concisely; the answer will be read aloud.",
        messages=[{"role": "user", "content": question}],
    )
    return message.content[0].text


TOOLS = [
    (
        tool(
            "ask_claude",
            "Ask Claude, a stronger AI, for hard reasoning, analysis or careful writing. "
            "Use only when the user asks for Claude or the task is genuinely hard.",
            {"question": {"type": "string"}},
            ["question"],
        ),
        ask_claude,
    ),
]
