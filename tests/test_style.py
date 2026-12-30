"""One look everywhere: the overlay, the icon and the window draw the same mark."""

import re
from pathlib import Path

from jarvis.voice import style

WINDOW = Path(style.__file__).resolve().parents[1] / "settings" / "window.html"


def test_the_window_draws_the_same_mark():
    copy = re.search(r'id="mark-path" d="([^"]+)"', WINDOW.read_text(encoding="utf-8")).group(1)
    assert copy == style.mark_path()


def test_the_mark_is_a_ring_with_a_gap_at_every_icon_size():
    for size in (16, 20, 24, 32, 48, 256):
        picture = style.mark(size)
        assert picture.size == (size, size) and picture.mode == "RGBA"
        light = style.glyph(size)
        assert light.getpixel((size // 2, size // 2)) == 0, "the middle is open"
        assert max(light.tobytes()) > 150, "the ring is still clear"
