"""
lambda_function.py: the Alexa skill. It is only a RELAY: it has no brain.

Flow: you say "Alexa, open Jarvis" -> Alexa turns your words into text ->
this code sends the text to YOUR computer's Jarvis server (through the
Cloudflare Tunnel) -> speaks back whatever Jarvis replies.

Paste this into the skill's Code tab (lambda/lambda_function.py).
Alexa-hosted skills have no settings screen for secrets, so the two
values below go in this file. It stays private inside your Amazon
developer account: never copy it anywhere public.

The trick that lets you say ANYTHING: the intent's only sample is
"{query}" with a slot type broad enough to capture a whole sentence
(borrowed from the k4l1sh/alexa-gpt skill, where it is proven to work).
"""

import logging

import ask_sdk_core.utils as ask_utils
import requests
from ask_sdk_core.dispatch_components import AbstractExceptionHandler, AbstractRequestHandler
from ask_sdk_core.skill_builder import SkillBuilder

# ---- Fill these two in -----------------------------------------------------
JARVIS_URL = "https://YOUR-TUNNEL-ADDRESS"  # from Cloudflare Tunnel, no trailing slash
JARVIS_SECRET = "SAME-VALUE-AS-JARVIS_SECRET-IN-YOUR-.env"
# ----------------------------------------------------------------------------

# Alexa hangs up after ~8 seconds. We give Jarvis 7 so we can still
# say something useful instead of Alexa's generic error.
TIMEOUT_SECONDS = 7

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


def _ask_jarvis(text, session_id):
    response = requests.post(
        f"{JARVIS_URL}/ask",
        json={"text": text, "session_id": session_id},
        headers={"X-Jarvis-Secret": JARVIS_SECRET},
        timeout=TIMEOUT_SECONDS,
    )
    response.raise_for_status()  # a 401 or 500 becomes an exception, logged below
    return response.json()["reply"]


class LaunchHandler(AbstractRequestHandler):
    """'Alexa, open Jarvis'."""

    def can_handle(self, handler_input):
        return ask_utils.is_request_type("LaunchRequest")(handler_input)

    def handle(self, handler_input):
        return handler_input.response_builder.speak("Jarvis here.").ask("Go ahead.").response


class QueryHandler(AbstractRequestHandler):
    """Everything you say after opening Jarvis."""

    def can_handle(self, handler_input):
        return ask_utils.is_intent_name("JarvisQueryIntent")(handler_input)

    def handle(self, handler_input):
        text = ask_utils.request_util.get_slot_value(handler_input, "query")
        # One Alexa session = one Jarvis conversation, so follow-ups have context.
        session_id = handler_input.request_envelope.session.session_id
        try:
            reply = _ask_jarvis(text, session_id)
        except requests.Timeout:
            reply = "That is taking a while. It may still finish; ask me again in a moment."
        except Exception as e:
            logger.error(f"Jarvis call failed: {e}")
            reply = "I can't reach your computer. Is the Jarvis server and tunnel running?"
        # .ask() keeps the microphone open so you can keep talking.
        return handler_input.response_builder.speak(reply).ask("Anything else?").response


class StopHandler(AbstractRequestHandler):
    def can_handle(self, handler_input):
        return ask_utils.is_intent_name("AMAZON.StopIntent")(handler_input) or ask_utils.is_intent_name(
            "AMAZON.CancelIntent"
        )(handler_input)

    def handle(self, handler_input):
        return handler_input.response_builder.speak("Later.").response


class SessionEndedHandler(AbstractRequestHandler):
    def can_handle(self, handler_input):
        return ask_utils.is_request_type("SessionEndedRequest")(handler_input)

    def handle(self, handler_input):
        return handler_input.response_builder.response


class ErrorHandler(AbstractExceptionHandler):
    def can_handle(self, handler_input, exception):
        return True

    def handle(self, handler_input, exception):
        logger.error(exception, exc_info=True)
        return handler_input.response_builder.speak("Something broke in the skill. Check the logs.").response


sb = SkillBuilder()
sb.add_request_handler(LaunchHandler())
sb.add_request_handler(QueryHandler())
sb.add_request_handler(StopHandler())
sb.add_request_handler(SessionEndedHandler())
sb.add_exception_handler(ErrorHandler())
lambda_handler = sb.lambda_handler()
