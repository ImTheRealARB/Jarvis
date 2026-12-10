"""
Tests for phase 5, guide mode (tools/guiding.py): reading the planner's
JSON, telling a click on the target from a click elsewhere, and the step
loop itself. The loop tests swap the model, the screen, the cursor and
your clicks for fakes (pytest's monkeypatch), so nothing is drawn, nothing
is clicked and no model is called.
"""

import pytest

from jarvis import narrate, stop
from jarvis.tools import guiding, uia
from jarvis.tools.guiding import Step, Target


# --- the planner's reply -------------------------------------------------------
def test_parse_step_reads_each_kind_of_reply():
    assert guiding.parse_step('{"progress": "Word is open.", "say": "Click Insert, top left.", "control": 3}', 5) == Step("Click Insert, top left.", control=3)
    assert guiding.parse_step('{"say": "Find Share.", "look_for": "the Share button"}', 0) == Step("Find Share.", look_for="the Share button")
    assert guiding.parse_step('{"say": "Type the name, then press Enter."}', 5) == Step("Type the name, then press Enter.")
    assert guiding.parse_step('{"say": "Done, the table is in.", "done": true}', 5) == Step("Done, the table is in.", done=True)
    # Thinking text or code fences around the JSON are fine; control 0 means "point at nothing".
    assert guiding.parse_step('Sure!\n```json\n{"say": "Press Enter.", "control": 0}\n```', 5) == Step("Press Enter.")


def test_parse_step_refuses_bad_replies():
    with pytest.raises(RuntimeError):
        guiding.parse_step("Click the Insert tab.", 5)  # no JSON
    with pytest.raises(RuntimeError):
        guiding.parse_step('{"control": 2}', 5)  # nothing to say
    with pytest.raises(RuntimeError):
        guiding.parse_step('{"say": "Click it.", "control": 9}', 5)  # not on the list
    with pytest.raises(RuntimeError):
        guiding.parse_step('{"say": "Click it.", "control": "2"}', 5)  # a string, not a number


# --- your clicks -----------------------------------------------------------------
def test_inside_allows_a_little_slack():
    box = (100, 100, 200, 140)
    assert guiding.inside((150, 120), box)
    assert guiding.inside((96, 120), box)  # just off the edge still counts
    assert not guiding.inside((80, 120), box)


def test_describe_tells_the_planner_what_happened():
    target = Target(150, 120, "Insert", "Insert", (100, 100, 200, 140))
    assert guiding.describe(("click", (150, 120)), target) == "clicked 'Insert', as asked"
    assert "somewhere else" in guiding.describe(("click", (900, 700)), target)
    assert "somewhere else" in guiding.describe(("click", (150, 120)), None)
    assert guiding.describe(("enter",), target) == "pressed Enter"
    assert guiding.describe(("window", "Table options"), target) == "switched to the window 'Table options'"


# --- the step loop, with fakes -------------------------------------------------
class _Fakes:
    """Records what the guide said and pointed at; plays back planned steps and your moves."""

    def __init__(self, monkeypatch, steps: list[Step], moves: list):
        self.said: list[str] = []
        self.pointed: list[str] = []
        self.moves_seen: list[str] = []
        window = uia.Window("Document - Word", (0, 0, 1000, 800), [
            uia.Control("Insert", "tab", (100, 100, 200, 140)),
            uia.Control("Table", "button", (300, 200, 360, 260)),
        ])
        steps, moves = list(steps), list(moves)

        def plan(goal, history, window):
            self.moves_seen.append(history[-1] if history else "nothing yet")
            return steps.pop(0)

        monkeypatch.setattr(guiding, "_read_window", lambda: window)
        monkeypatch.setattr(guiding, "_plan", plan)
        monkeypatch.setattr(guiding, "wait_for_move", lambda timeout: moves.pop(0))
        monkeypatch.setattr(guiding, "SETTLE_SECONDS", 0)
        monkeypatch.setattr(guiding.pointer, "point", lambda x, y, label: self.pointed.append(label))
        monkeypatch.setattr(guiding.pointer, "release", lambda: self.pointed.append("(released)"))
        narrate.use(self.said.append)
        stop.clear()


@pytest.fixture(autouse=True)
def _no_speaker_left_behind():
    yield
    narrate.use(None)
    stop.clear()


def test_guide_walks_through_steps_until_done(monkeypatch):
    fakes = _Fakes(monkeypatch, [
        Step("Click Insert, top left.", control=1),
        Step("Now click Table.", control=2),
        Step("Done, pick a size.", done=True),
    ], [("click", (150, 120)), ("click", (330, 230))])
    result = guiding.guide("insert a table")
    assert fakes.said == ["Click Insert, top left.", "Now click Table.", "Done, pick a size."]
    assert fakes.pointed == ["Insert", "Table"]
    assert fakes.moves_seen == [
        "nothing yet",
        "You said 'Click Insert, top left.'; they clicked 'Insert', as asked",
        "You said 'Now click Table.'; they clicked 'Table', as asked",
    ]
    assert "finished after 2 steps" in result


def test_guide_keeps_quiet_when_the_step_repeats(monkeypatch):
    # You clicked elsewhere, so the planner points at Insert again: the cursor stays, the line isn't repeated.
    fakes = _Fakes(monkeypatch, [
        Step("Click Insert, top left.", control=1),
        Step("Click Insert, top left.", control=1),
        Step("That's it.", done=True),
    ], [("click", (900, 700)), ("click", (150, 120))])
    guiding.guide("insert a table")
    assert fakes.said == ["Click Insert, top left.", "That's it."]
    assert fakes.pointed == ["Insert", "Insert"]


def test_guide_lets_the_cursor_go_when_there_is_nothing_to_point_at(monkeypatch):
    fakes = _Fakes(monkeypatch, [
        Step("Type the file name, then press Enter."),
        Step("Saved.", done=True),
    ], [("enter",)])
    guiding.guide("save the file")
    assert fakes.pointed == ["(released)"]
    assert fakes.moves_seen[-1].endswith("; they pressed Enter")


def test_guide_ends_when_you_wander_off(monkeypatch):
    fakes = _Fakes(monkeypatch, [Step("Click Insert, top left.", control=1)], [None])
    result = guiding.guide("insert a table")
    assert fakes.said[-1] == "I'll stop here. Ask me again when you're ready."
    assert "no click" in result


def test_guide_stops_when_stop_is_pressed(monkeypatch):
    fakes = _Fakes(monkeypatch, [Step("Click Insert, top left.", control=1)], [None])

    def pressed_stop(timeout):
        stop._flag.set()  # what stop_everything() does, without running its handlers
        return None

    monkeypatch.setattr(guiding, "wait_for_move", pressed_stop)
    result = guiding.guide("insert a table")
    assert result == guiding._STOPPED
    assert fakes.said == ["Click Insert, top left."]  # no "I'll stop here" after a stop


def test_guide_gives_up_after_the_step_limit(monkeypatch):
    monkeypatch.setattr(guiding, "MAX_STEPS", 3)
    steps = [Step(f"Step {n}.", control=1 + n % 2) for n in range(3)]
    fakes = _Fakes(monkeypatch, steps, [("click", (0, 0))] * 3)
    result = guiding.guide("something long")
    assert "3-step limit" in result
    assert len(fakes.said) == 4  # three steps and the closing line


def test_narrate_without_a_speaker_only_prints(capsys):
    narrate.use(None)
    narrate.say("Click Insert.")
    assert "Click Insert." in capsys.readouterr().out
