"""
llm.py: one shared OpenAI-compatible client for OpenCode Go.

Why put this in its own file instead of creating OpenAI(...) in both
brain.py and screen.py:
- Every OpenAI client opens its own HTTPS connection pool. Sharing ONE
  client lets look_at_screen reuse the warm TLS connection that brain.py
  already opened, saving a handshake (~200-400 ms).
- The default timeout in the openai library is 10 minutes, which makes a
  stalled Wi-Fi socket look like a frozen app. Setting explicit connect,
  read, write, and pool timeouts via httpx makes stalls fail loudly and
  predictably instead of hanging.
"""

import httpx
from openai import OpenAI

from jarvis import config

# Explicit timeouts: fail fast on dead sockets (5 s to connect), allow up to
# 45 s for a slow streamed response, and cap connection-pool waits at 5 s.
_TIMEOUT = httpx.Timeout(connect=5.0, read=45.0, write=15.0, pool=5.0)

# Keep up to 5 warm keep-alive HTTPS connections ready across brain + vision.
_HTTP_CLIENT = httpx.Client(
    timeout=_TIMEOUT,
    limits=httpx.Limits(max_connections=10, max_keepalive_connections=5),
)

client = OpenAI(
    api_key=config.OPENCODE_GO_API_KEY,
    base_url=config.OPENCODE_GO_BASE_URL,
    timeout=_TIMEOUT,
    max_retries=2,
    http_client=_HTTP_CLIENT,
)
