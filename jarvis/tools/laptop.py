"""
laptop.py: everyday laptop controls. Volume, media keys, brightness,
battery, screenshots, lock screen.
"""

import contextlib
import ctypes
import time
from datetime import datetime
from pathlib import Path

import psutil
from PIL import ImageGrab

from jarvis import glance
from jarvis.tools.schema import tool

# The volume (pycaw, comtypes) and brightness (screen_brightness_control)
# libraries are imported inside the functions that use them: together they
# cost ~350 ms of every start for commands you may not give for hours.
# main.py imports them in the background right after "ready" (PRELOAD), so
# even the first volume or brightness command doesn't wait for them.
PRELOAD = ("comtypes", "pycaw.pycaw", "screen_brightness_control")

_MEDIA_KEYS = {"play_pause": 0xB3, "next": 0xB0, "previous": 0xB1, "stop": 0xB2}
_KEYUP = 0x0002

_user32 = ctypes.WinDLL("user32", use_last_error=True)  # own copy: see CLAUDE.md, "ctypes rule"
_user32.SetThreadDpiAwarenessContext.restype = ctypes.c_void_p
_user32.SetThreadDpiAwarenessContext.argtypes = [ctypes.c_void_p]
# media() used to rely on desktop.py having set this on the shared handle.
_user32.keybd_event.argtypes = [ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint32, ctypes.c_size_t]
_user32.keybd_event.restype = None


def _endpoint():
    """
    The default speaker and its volume control.

    Not pycaw's AudioUtilities.GetSpeakers(): that also reads every property
    Windows keeps about the device, which took about 105 ms of the 110 ms
    (measured 2026-12-25), and set_volume looks the speaker up twice. Asking
    Windows for the device alone takes about 4 ms. It is still looked up
    every time, so plugging in headphones is noticed.
    """
    import comtypes
    from pycaw.api.endpointvolume import IAudioEndpointVolume
    from pycaw.api.mmdeviceapi import IMMDeviceEnumerator
    from pycaw.constants import CLSID_MMDeviceEnumerator, EDataFlow, ERole

    comtypes.CoInitialize()
    enumerator = comtypes.CoCreateInstance(CLSID_MMDeviceEnumerator, IMMDeviceEnumerator, comtypes.CLSCTX_INPROC_SERVER)
    # Raises if Windows has no speaker at all.
    speaker = enumerator.GetDefaultAudioEndpoint(EDataFlow.eRender.value, ERole.eMultimedia.value)
    interface = speaker.Activate(IAudioEndpointVolume._iid_, comtypes.CLSCTX_ALL, None)
    return speaker, interface.QueryInterface(IAudioEndpointVolume)


def _name(speaker) -> str:
    """The speaker's name as Windows shows it: the one property we need."""
    import comtypes
    from pycaw.api.mmdeviceapi.depend import PROPERTYKEY

    # Windows' fixed id for "friendly name" (PKEY_Device_FriendlyName).
    key = PROPERTYKEY()
    key.fmtid = comtypes.GUID("{a45c254e-df1c-4efd-8020-67d146a850e0}")
    key.pid = 14
    value = speaker.OpenPropertyStore(0).GetValue(comtypes.pointer(key))  # 0 = read only
    try:
        return value.GetValue()
    finally:
        value.clear()  # the text is Windows' memory; hand it back


def get_volume() -> str:
    speaker, vol = _endpoint()
    muted = " (muted)" if vol.GetMute() else ""
    return f"Volume is {round(vol.GetMasterVolumeLevelScalar() * 100)}%{muted} on {_name(speaker)}."


def set_volume(level: int | None = None, change: int | None = None, mute: bool | None = None) -> str:
    """Set volume to `level` (0-100), or move it by `change` (e.g. +10, -20), or mute/unmute."""
    _, vol = _endpoint()
    if mute is not None:
        vol.SetMute(1 if mute else 0, None)
    if level is None and change is not None:
        level = round(vol.GetMasterVolumeLevelScalar() * 100) + change
    if level is not None:
        level = max(0, min(100, level))
        vol.SetMasterVolumeLevelScalar(level / 100, None)
        if level > 0:
            vol.SetMute(0, None)
    # The bar on the capsule shows where the volume really is now, read back from Windows.
    now, muted = vol.GetMasterVolumeLevelScalar(), bool(vol.GetMute())
    glance.show(glance.Glance("Muted" if muted else f"{round(now * 100)}%", label="Volume", level=0.0 if muted else now,
                              icon="mute" if muted else "volume"))
    return get_volume()


@contextlib.contextmanager
def ducked_volume(duck_to: float = 0.15):
    """
    Temporarily lower the volume (while Jarvis listens), then restore it.
    If no Windows audio endpoint is available (e.g. unplugged headphones),
    log a warning and still yield so the voice turn continues normally.
    """
    try:
        _, vol = _endpoint()
        before = vol.GetMasterVolumeLevelScalar()
        if before > duck_to:
            vol.SetMasterVolumeLevelScalar(duck_to, None)
    except Exception as e:
        print(f"[laptop] volume ducking unavailable: {e}")
        yield
        return

    try:
        yield
    finally:
        try:
            vol.SetMasterVolumeLevelScalar(before, None)
        except Exception as e:
            print(f"[laptop] volume restore failed: {e}")


def media(action: str) -> str:
    """Press a media key: works with Spotify app, YouTube in a browser, anything."""
    key = _MEDIA_KEYS[action]
    _user32.keybd_event(key, 0, 0, 0)
    _user32.keybd_event(key, 0, _KEYUP, 0)
    return f"Pressed {action.replace('_', '/')}."


def set_brightness(level: int | None = None, change: int | None = None) -> str:
    import screen_brightness_control as sbc

    current = sbc.get_brightness(display=0)[0]
    if level is None and change is not None:
        level = current + change
    if level is not None:
        sbc.set_brightness(max(0, min(100, level)), display=0)
        current = sbc.get_brightness(display=0)[0]
    glance.show(glance.Glance(f"{current}%", label="Brightness", level=current / 100, icon="bright"))
    return f"Laptop screen brightness is {current}%."


def battery() -> str:
    b = psutil.sensors_battery()
    if b is None:
        return "No battery found."
    state = "charging" if b.power_plugged else "on battery"
    left = ""
    if not b.power_plugged and b.secsleft not in (psutil.POWER_TIME_UNLIMITED, psutil.POWER_TIME_UNKNOWN):
        left = f", about {b.secsleft // 3600}h {b.secsleft % 3600 // 60}m left"
    return f"Battery {round(b.percent)}%, {state}{left}."


def screenshot() -> str:
    folder = Path.home() / "Pictures" / "Jarvis"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"screenshot-{datetime.now():%Y%m%d-%H%M%S}.png"
    # Per-monitor V2 DPI awareness so multi-monitor high-DPI grabs are never cropped.
    previous = _user32.SetThreadDpiAwarenessContext(ctypes.c_void_p(-4))
    try:
        ImageGrab.grab(all_screens=True).save(path)
    finally:
        _user32.SetThreadDpiAwarenessContext(ctypes.c_void_p(previous))
    return f"Saved screenshot to {path}."


def lock_screen() -> str:
    time.sleep(1)  # let Jarvis finish saying "locking" first
    _user32.LockWorkStation()
    return "Locked."


TOOLS = [
    (tool("get_volume", "Read the current sound volume."), get_volume),
    (
        tool(
            "set_volume",
            "Change the sound volume. 'louder' = change +10, 'quieter' = change -10.",
            {
                "level": {"type": "integer", "description": "Exact volume 0-100"},
                "change": {"type": "integer", "description": "Relative change, e.g. 10 or -10"},
                "mute": {"type": "boolean"},
            },
        ),
        set_volume,
    ),
    (
        tool(
            "media",
            "Press a media key to control whatever is playing on the laptop (Spotify app, YouTube...).",
            {"action": {"type": "string", "enum": list(_MEDIA_KEYS)}},
            ["action"],
        ),
        media,
    ),
    (
        tool(
            "set_brightness",
            "Read or change the laptop screen brightness.",
            {"level": {"type": "integer"}, "change": {"type": "integer"}},
        ),
        set_brightness,
    ),
    (tool("battery", "Battery level and charging state."), battery),
    (
        tool(
            "screenshot",
            "Save a screenshot to the user's Pictures folder, only when they ask to save one. "
            "You cannot see it: to see or check the screen, use look_at_screen.",
        ),
        screenshot,
    ),
    (tool("lock_screen", "Lock the laptop."), lock_screen),
]
