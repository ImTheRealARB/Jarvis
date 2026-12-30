"""The dark glass (voice/glass.py): the words on it must be readable whatever is behind it."""

import numpy as np
import pytest
from PIL import Image

from jarvis.voice import glass, hud, style


def _light(rgb) -> float:
    """Relative luminance, as WCAG defines it."""
    c = np.asarray(rgb, dtype=float) / 255
    c = np.where(c <= 0.03928, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return float(c @ [0.2126, 0.7152, 0.0722])


def _contrast(a, b) -> float:
    a, b = sorted((_light(a), _light(b)), reverse=True)
    return (a + 0.05) / (b + 0.05)


BEHIND = {
    "white": (255, 255, 255), "yellow": (255, 230, 0), "cyan": (0, 255, 255), "red": (255, 0, 0), "black": (0, 0, 0)}


@pytest.mark.parametrize("name", BEHIND)
def test_words_stay_readable_over_any_page(name):
    k = 1.0
    hud.set_scale(k)
    renderer = hud.Renderer(k)
    pane = glass.pane_from(Image.new("RGB", (renderer.w, renderer.h), BEHIND[name]), k)
    card = hud.Card(kind="status", lines=(" ",), voice="jarvis")
    shape = hud.shape_for(card)
    look = hud.Look(lead=shape.lead, left=shape.left, right=shape.right, height=shape.height, appear=1.0, card=card,
                    pane=pane, glassy=1.0, at=(0, 0))
    frame = np.array(renderer.frame(hud.Meter(), look))
    left, top, right, bottom = hud.plate_box(look)
    # The body without the rim, the mark or any words: the lower right part.
    x0, x1 = int((left + right) / 2), int(right - 20)
    y0, y1 = int(top + 14), int(bottom - 14)
    body = frame[y0:y1, x0:x1]
    assert body[..., 3].min() == 255, "the glass itself is solid: the light in it is a picture of the page"
    worst = max((tuple(int(v) for v in p[2::-1]) for p in body.reshape(-1, 4)), key=_light)
    assert _contrast((255, 255, 255), worst) >= 7
    assert _contrast(style.MUTED_ON_GLASS, worst) >= 4.5
