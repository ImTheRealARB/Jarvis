"""
trouble.py: turn an error into words that help.

Jarvis used to answer every failure with "Could not reach the model", also when
the real cause was a wrong key, a used-up allowance or a bug of its own. That
sends you looking in the wrong place. Here each kind of failure gets a title
(what happened) and a reason (what you can do about it).

The full technical text always goes to the log too; this is only what the
display and the voice say.
"""

from jarvis.llm import ModelError


def explain(error: BaseException) -> tuple[str, str]:
    """(title, what to do) for an error that ended a request."""
    if not isinstance(error, ModelError):
        # Not a refusal by the model server, so it is a fault in Jarvis itself:
        # say which, or the log is hard to search.
        return "Something broke inside Jarvis", f"{type(error).__name__}: the log has the details."
    status = error.status
    if error.offline:
        return "There's no internet", "Check the Wi-Fi, then try again."
    if status is None:  # the internet was checked and works (llm._no_answer)
        return "The model server isn't answering", "Your internet works, so the problem is on its side. Try again in a minute."
    if status in (401, 403):
        return "The model server refused the key", "Check OPENCODE_GO_API_KEY in Settings."
    if status in (402, 429):
        return "The model is busy or the allowance is used up", "Wait a minute, then try again."
    if status >= 500:
        return "The model server has a problem", f"It answered with error {status}. This usually passes: try again soon."
    if status == 200:  # it started well, then sent an error in place of the reply
        return "The model stopped half-way", "Try again. The log has the details."
    return "The model server didn't accept that", f"It answered with error {status}. The log has the details."
