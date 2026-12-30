"""privacy.py: nothing private in screenshots, in the list of controls, or in the log."""

import json
from unittest import mock

import pytest
from PIL import Image

from jarvis import approval, brain, privacy
from jarvis.tools import desktop, pointing, screen, uia

WHITE, BLACK = (255, 255, 255), (0, 0, 0)


@pytest.fixture
def windows(monkeypatch):
    """Pretend windows, front one first: (handle, box). Handle 7 is a password manager, 9 a see-through overlay."""
    def show(*listed):
        monkeypatch.setattr(privacy, "_windows", lambda: list(listed))
        monkeypatch.setattr(privacy, "is_private", lambda hwnd: hwnd == 7)
        monkeypatch.setattr(privacy, "_covers", lambda hwnd: hwnd != 9)
    return show


def picture():
    return Image.new("RGB", (100, 100), WHITE)


def test_a_password_manager_is_black_and_the_rest_untouched(windows):
    windows((7, (10, 10, 40, 40)), (1, (0, 0, 100, 100)))
    out = privacy.hide(picture(), (0, 0))
    assert out.getpixel((20, 20)) == BLACK and out.getpixel((60, 60)) == WHITE


def test_the_box_is_shifted_on_a_monitor_left_of_the_main_one(windows):
    windows((7, (-90, 10, -60, 40)))
    out = privacy.hide(picture(), (-100, 0))
    assert out.getpixel((20, 20)) == BLACK and out.getpixel((60, 20)) == WHITE


def test_a_window_in_front_stays_visible_but_an_overlay_uncovers_nothing(windows):
    windows((1, (30, 0, 100, 100)), (7, (10, 10, 60, 60)))
    out = privacy.hide(picture(), (0, 0))
    assert out.getpixel((20, 20)) == BLACK and out.getpixel((50, 50)) == WHITE
    windows((9, (0, 0, 100, 100)), (7, (10, 10, 60, 60)))
    assert privacy.hide(picture(), (0, 0)).getpixel((50, 50)) == BLACK


def test_without_a_manager_the_picture_is_passed_on_unchanged(windows):
    windows((1, (0, 0, 100, 100)))
    image = picture()
    assert privacy.hide(image, (0, 0)) is image


def test_every_picture_that_is_sent_goes_through_it(windows, monkeypatch):
    """The three senders and the picture taken at the key press. Black everywhere = it was hidden."""
    from jarvis import mcp_server

    windows((7, (0, 0, 4000, 4000)))
    monkeypatch.setattr("PIL.ImageGrab.grab", lambda *a, **k: picture())
    monkeypatch.setattr("jarvis.tools.grab.desktop", picture)  # the one taken at the key press
    for module in (screen, pointing):
        monkeypatch.setattr(module, "front_monitor_box", lambda: (0, 0, 100, 100))
    monkeypatch.setattr(screen, "_desktop_origin", lambda: (0, 0))
    seen = []
    real = Image.Image.save
    monkeypatch.setattr(Image.Image, "save", lambda self, *a, **k: (seen.append(self.getpixel((55, 55))), real(self, *a, **k))[1])
    monkeypatch.setattr(pointing, "draw_grid", lambda image: image)
    monkeypatch.setattr(pointing.llm, "complete", lambda *a, **k: '{"x": null, "y": null}')

    screen.forget_press_capture()
    screen._screenshot_jpeg(False)
    screen._screenshot_jpeg(True)
    screen.capture_at_press()
    screen._screenshot_jpeg(False)
    mcp_server.screenshot_jpeg()
    pointing.find_by_sight("ok button")
    assert seen == [BLACK] * 5


def test_the_press_picture_has_true_colours_and_the_right_piece(windows, monkeypatch):
    """grab.desktop hands red and blue over swapped; what the model sees must not be, hidden windows or not."""
    from jarvis.tools import grab

    def swapped():
        image = Image.new("RGBX", (200, 100), (30, 20, 10, 0))  # blue 30, green 20, red 10
        image.paste((60, 50, 40, 0), (100, 0, 200, 100))
        return image

    monkeypatch.setattr(grab, "desktop", swapped)
    monkeypatch.setattr(screen, "front_monitor_box", lambda: (0, 0, 100, 100))
    monkeypatch.setattr(screen, "_desktop_origin", lambda: (-100, 0))  # a monitor on the left
    for private in ((1, (0, 0, 5, 5)), (7, (0, 0, 50, 50))):
        windows(private)
        screen.capture_at_press()
        image = screen._take_press_capture(False)
        assert image.size == (100, 100) and image.mode == "RGB"
        assert image.getpixel((90, 90)) == (40, 50, 60)
    assert image.getpixel((10, 10)) == BLACK


def test_a_picture_that_cannot_be_checked_is_not_sent(monkeypatch):
    monkeypatch.setattr(privacy, "_windows", mock.Mock(side_effect=OSError("no")))
    with pytest.raises(OSError):
        privacy.hide(picture(), (0, 0))


# --- typing into a password box ------------------------------------------------
@pytest.fixture
def keyboard(monkeypatch):
    """A keyboard that only counts."""
    sent = []
    monkeypatch.setattr(desktop, "_user32", mock.Mock(SendInput=lambda n, *a: sent.append(n) or n))
    monkeypatch.setattr(desktop, "_front_window_title", lambda: "Bank")
    monkeypatch.setattr(desktop.clicking, "show_at_focus", lambda label: None)
    monkeypatch.setattr(desktop.config, "DRY_RUN", False)
    monkeypatch.setattr(uia, "focus_is_password", lambda: True)
    approval.take_request()
    yield sent
    approval.take_request()


def test_a_password_box_needs_your_yes_to_exactly_that(keyboard):
    desktop.type_text("hunter2")
    question = approval.take_request()
    assert keyboard == [] and question == "Shall I type 7 characters into the password box in 'Bank'?"
    with approval.approving(f'Shall I type "{question}" into "Bank"?'):  # a yes to something that only quotes it
        desktop.type_text("hunter2")
    assert keyboard == []
    with approval.approving(question):
        assert desktop.type_text("hunter2").startswith("Typed 7 characters")
    assert keyboard


def test_an_ordinary_box_is_typed_into_at_once(keyboard, monkeypatch):
    monkeypatch.setattr(uia, "focus_is_password", lambda: False)
    assert desktop.type_text("hello").startswith("Typed 5 characters")


# --- the log ---------------------------------------------------------------------
def test_typed_text_never_reaches_the_log(capsys):
    call = {"id": "1", "type": "function", "function": {"name": "type_text", "arguments": '{"text": "hunter2"}'}}
    rounds = [{"role": "assistant", "content": "", "tool_calls": [call]}, {"role": "assistant", "content": "Done."}]
    typed = mock.Mock(return_value="Typed 7 characters into 'Bank'.")
    with mock.patch.object(brain, "_stream_round", side_effect=rounds), \
            mock.patch.dict(brain.TOOL_FUNCTIONS, {"type_text": typed}):
        brain.ask("fill that in", "privacy-test")
    brain.forget("privacy-test")
    assert typed.call_args.kwargs["text"] == "hunter2"  # typed in full...
    out = capsys.readouterr().out
    assert "hunter2" not in out and "[7 characters]" in out  # ...but not written down


def test_a_question_about_typing_hides_the_text_in_the_log_only(capsys):
    arguments = json.dumps({"text": 'my "secret" into "x" pin'})
    question = f"Shall I {approval.describe('type_text', arguments)}?"
    assert "secret" in question  # you still see it
    approval.wait_for("s", approval.Pending(question, "type_text", arguments, settles=False))
    approval.drop("s")
    assert "secret" not in capsys.readouterr().out
    assert "secret" not in privacy.question_for_log(question)


@pytest.mark.parametrize("broken", ['{"text": "hunter2', '["hunter2"]', '{"txt": "hunter2"}', '{"text": 5}'])
def test_broken_arguments_are_not_logged_either(broken):
    assert "hunter2" not in privacy.call_for_log("type_text", broken)


def test_other_tools_are_logged_as_before():
    assert privacy.call_for_log("open_app", '{"name": "Notepad"}') == '{"name": "Notepad"}'
