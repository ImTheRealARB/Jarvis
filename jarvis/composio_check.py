"""
composio_check.py: finds the user id your Composio apps are connected under.

Run:  python -m jarvis.composio_check
Then put the right id into .env as COMPOSIO_USER_ID.
"""

from composio import Composio

from jarvis import config

if not config.COMPOSIO_API_KEY:
    raise SystemExit("Set COMPOSIO_API_KEY in .env first (dashboard.composio.dev > Settings > API keys).")

accounts = Composio(api_key=config.COMPOSIO_API_KEY).connected_accounts.list()
items = getattr(accounts, "items", accounts)
if not items:
    raise SystemExit("No connected apps found for this API key's project.")
for a in items:
    toolkit = getattr(getattr(a, "toolkit", None), "slug", "?")
    print(f"user_id={getattr(a, 'user_id', '?'):30} app={toolkit:20} status={getattr(a, 'status', '?')}")
