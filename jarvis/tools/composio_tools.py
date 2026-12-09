"""
composio_tools.py: Gmail, Google Calendar and any other app you've
connected in Composio (composio.dev), without building each integration.

How it works: Composio holds your app logins. We open a Composio
"session" for your user id that allows only the tools listed in
COMPOSIO_TOOLS below. Composio gives us those tools' descriptions in the
same format our other tools use, and runs them when the model calls them.

Why a short fixed list instead of "all of Gmail": every tool's
description is sent to the AI on every request. Fewer tools = faster
answers and fewer wrong picks. Add more slugs here when you need them
(browse them at https://docs.composio.dev, under Toolkits).

Safety: sending email by voice is risky (Whisper can mishear a name).
So Jarvis can only DRAFT emails; you send them from Gmail.
"""

from composio import SESSION_PRESET_DIRECT_TOOLS, Composio

from jarvis import config

# toolkit -> tools Jarvis may use
COMPOSIO_TOOLS = {
    "gmail": ["GMAIL_FETCH_EMAILS", "GMAIL_CREATE_EMAIL_DRAFT"],
    "googlecalendar": [
        "GOOGLECALENDAR_EVENTS_LIST",
        "GOOGLECALENDAR_CREATE_EVENT",
        "GOOGLECALENDAR_FIND_FREE_SLOTS",
    ],
}

_composio = Composio(api_key=config.COMPOSIO_API_KEY)
_session = _composio.sessions.create(
    user_id=config.COMPOSIO_USER_ID,
    toolkits=list(COMPOSIO_TOOLS),
    tools={toolkit: {"enable": slugs} for toolkit, slugs in COMPOSIO_TOOLS.items()},
    session_preset=SESSION_PRESET_DIRECT_TOOLS,  # just these tools, no search step
)


def _make_runner(slug: str):
    """Build the Python function that runs one Composio tool."""

    def run(**arguments) -> str:
        result = _session.execute(slug, arguments=arguments)
        if result.result_type == "failed":
            return f"{slug} failed: {result.error or 'no details'} (log {result.log_id})"
        # Tool output can be long (whole emails); the model needs the gist.
        return str(result.data)[:6000]

    return run


# session.tools() already returns OpenAI-format schemas (Composio's default
# provider), so they slot straight into our tool list.
TOOLS = [(schema, _make_runner(schema["function"]["name"])) for schema in _session.tools()]
