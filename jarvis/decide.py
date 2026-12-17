"""
Quick yes/no judgments by a small, fast model call ("the decider").

Idea credit: Freefall (github.com/walidboulanouar/freefall, MIT) hands quick
judgments such as "is this speech for me?" to a fast decision model, so the
big model only plans.

Jarvis uses it for ONE judgment: in the follow-up window (the few seconds the
mic stays open after a reply), was what it heard said TO Jarvis, or to
someone else in the room? Before this, anything heard became a request.

How it costs no time when the answer is yes:
    listener                brain.ask
    Verdict(...) starts --> the model round starts at the same moment
                            ...first sentence or first tool call is ready...
                            gate() waits for the verdict (usually already in)
                            yes: carry on        no: raise NotForJarvis
A "no" comes before anything is said or done, so nothing needs undoing.

What it never does: approve anything. Risky actions are judged by code
(clicking.RISKY, approval.py); a model can only ever make Jarvis do LESS here.
"""
import threading
import time

from jarvis import config, llm

# Longest wait for a verdict once the answer is ready. Past it the request
# goes ahead (as it did before the decider existed) and the log says so:
# a slow judgment must not hold a real request hostage.
_WAIT_SECONDS = 4.0

_SYSTEM = (
    "You judge one thing for a voice assistant. The assistant just answered the user, "
    "and its microphone stayed open. Decide if the text it then heard was said TO the "
    "assistant. Commands, questions and requests are for the assistant even when they "
    "change topic (\"who won the match\", \"make it shorter\"). Say no ONLY when it is "
    "clearly speech to another person (names someone else, answers someone else, talks "
    "about the assistant in the third person) or plain chatter, laughter or noise. "
    "When unsure, say yes. Answer with exactly one word: yes or no."
)


class NotForJarvis(Exception):
    """The follow-up speech wasn't meant for Jarvis: drop the request quietly."""


def parse(reply: str) -> bool:
    """
    The model's one-word answer as True/False. Anything else is an error,
    never a guess (a guess "yes" would bring back the old behaviour silently).
    """
    word = reply.strip().lower().strip(".!\"' ")
    if word.startswith("yes"):
        return True
    if word.startswith("no"):
        return False
    raise llm.ModelError(f"decider gave no yes/no: {reply[:60]!r}")


def said_to_jarvis(heard: str, last_reply: str) -> bool:
    """One model call: was `heard` meant for Jarvis, given what Jarvis last said?"""
    extra = {"reasoning_effort": config.REASONING_EFFORT} if config.REASONING_EFFORT else {}
    reply = llm.complete(
        "decider",  # its own session id: it never shares the brain's conversation
        model=config.DECIDER_MODEL,
        messages=[
            {"role": "system", "content": _SYSTEM},
            {"role": "user", "content": f'Assistant said: "{last_reply[-300:]}"\nHeard: "{heard}"'},
        ],
        # Muse thinks a little before its one word, and the thinking counts
        # against max_tokens; a tight limit came back empty.
        max_tokens=400,
        temperature=0,
        **extra,
    )
    return parse(reply)


class Verdict:
    """
    Starts the judgment in a background thread the moment it is made; calling
    the object later waits for the answer. Made by the listener for follow-up
    speech only, passed to brain.ask as `gate`.
    """

    def __init__(self, heard: str, last_reply: str):
        self.heard = heard
        self._done = threading.Event()
        self._answer: bool | None = None
        self._error: Exception | None = None
        self.started = time.monotonic()
        threading.Thread(target=self._run, args=(heard, last_reply), name="decider", daemon=True).start()

    def _run(self, heard: str, last_reply: str) -> None:
        try:
            self._answer = said_to_jarvis(heard, last_reply)
        except Exception as e:  # handed to __call__, which logs it
            self._error = e
        finally:
            self._done.set()

    def __call__(self) -> None:
        """Wait for the verdict. Returns on yes; raises NotForJarvis on no."""
        waited = time.monotonic()
        if not self._done.wait(_WAIT_SECONDS):
            print(f"[decide] no verdict after {_WAIT_SECONDS:.0f}s: answering anyway")
            return
        took = time.monotonic() - self.started
        held = time.monotonic() - waited  # how long the answer actually waited for it
        if self._error is not None:
            # Logged loudly; the request goes ahead, as before the decider.
            print(f"[decide] check failed ({self._error}): answering anyway")
            return
        print(f"[decide] {'for Jarvis' if self._answer else 'NOT for Jarvis'} "
              f"in {took:.2f}s (answer held {held:.2f}s): {self.heard!r}")
        if not self._answer:
            raise NotForJarvis(self.heard)
