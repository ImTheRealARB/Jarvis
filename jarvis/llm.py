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

import logging

import httpx
from openai import OpenAI

from jarvis import config

# Explicit timeouts: fail fast on dead sockets (5 s to connect), allow up to
# 45 s for a slow streamed response, and cap connection-pool waits at 5 s.
_TIMEOUT = httpx.Timeout(connect=5.0, read=45.0, write=15.0, pool=5.0)



def _log_failed_response(response: httpx.Response) -> None:
    """
    Log every refused or failed answer from the model server. The openai
    library retries 429 (rate limit) and 5xx errors on its own (max_retries
    below), which hides them: a request that took 6 s because of two silent
    retries looked the same as a slow model. Now each one leaves a line.
    """
    if response.status_code >= 400:
        print(f"[llm] HTTP {response.status_code} from {response.request.url.path} "
              f"(the client retries 429 and 5xx up to {_MAX_RETRIES} times)")


def _log_retry(record: logging.LogRecord) -> bool:
    """Connection errors are retried too, with no response to see: the openai
    library only says so in its own log, so pass its 'Retrying' lines on."""
    message = record.getMessage()
    if message.startswith("Retrying request"):
        print(f"[llm] {message}")
    return False  # we printed it; the record itself goes nowhere


_MAX_RETRIES = 2
# The openai library logs "Retrying request to /chat/completions in 0.4 seconds" at INFO.
_openai_log = logging.getLogger("openai._base_client")
_openai_log.setLevel(logging.INFO)
_openai_log.addFilter(_log_retry)

# Keep up to 5 warm keep-alive HTTPS connections ready across brain + vision.
_HTTP_CLIENT = httpx.Client(
    timeout=_TIMEOUT,
    limits=httpx.Limits(max_connections=10, max_keepalive_connections=5),
    event_hooks={"response": [_log_failed_response]},
)

client = OpenAI(
    api_key=config.OPENCODE_GO_API_KEY,
    base_url=config.OPENCODE_GO_BASE_URL,
    timeout=_TIMEOUT,
    max_retries=_MAX_RETRIES,
    http_client=_HTTP_CLIENT,
)
