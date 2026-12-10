"""
make_icon.py: write the Jarvis app icon files from style.mark().

    python -m jarvis.assets.make_icon

Writes, next to this file:
  jarvis.ico  every size Windows asks for (16 to 256 px), each drawn at its
              own size rather than shrunk from the big one, so the small ones
              drop the hair-thin rings instead of blurring them
  jarvis.png  the 256 px version, for the README or anywhere else

Run it again after changing the mark in style.py. The files are committed so
Jarvis never has to draw them at startup.
"""

from pathlib import Path

from jarvis.voice import style

HERE = Path(__file__).resolve().parent
SIZES = (256, 64, 48, 40, 32, 24, 20, 16)  # the sizes Windows uses for taskbar, title bar, Alt-Tab, Explorer


def main() -> None:
    images = [style.mark(size) for size in SIZES]
    # An .ico is a bundle of pictures; append_images puts each hand-drawn size in it.
    images[0].save(HERE / "jarvis.ico", sizes=[(s, s) for s in SIZES], append_images=images[1:])
    images[0].save(HERE / "jarvis.png")
    print(f"Wrote {HERE / 'jarvis.ico'} and jarvis.png")


if __name__ == "__main__":
    main()
