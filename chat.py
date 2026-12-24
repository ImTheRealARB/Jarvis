"""
chat.py: talk to Jarvis by typing, in the terminal. Test here first:
if it works here, any problem later is in the Alexa part, not the brain.

Run:  python chat.py
"""

import uuid

from jarvis.brain import ask
from jarvis.tools import reminders

reminders.start_scheduler()  # so timers set while chatting still ring
session = str(uuid.uuid4())  # one conversation for this whole run
print("Jarvis ready. Type a message, or 'quit'.")
try:
    while True:
        text = input("you> ").strip()
        if text.lower() in {"quit", "exit"}:
            break
        if text:
            try:
                print("jarvis>", ask(text, session))
            except Exception as e:  # no network, a bad key, the model refusing: say it and carry on
                print(f"Error: {type(e).__name__}: {e}")
except (KeyboardInterrupt, EOFError):
    print()  # Ctrl+C or Ctrl+Z: leave quietly, without a traceback
