"""
orb.py: Jarvis's orb. Pure drawing and motion: no windows, no threads.
(hud.py puts it in the notch, indicator.py feeds it every frame.)

The orb ("the reactor", 2027-01-01) is a glass ball with energy moving in it.
Around it float points of light, and while Jarvis works a gold ring runs round
it whose far side is bent up over the top, the way a black hole bends light.

  your voice     loudness throws light off the ball and lifts the points.
                 How high the sound is matters too: a hum gives a few broad
                 violet flares, a whistle many fine mint-coloured needles
  working        the gold ring opens and the points join it
  Jarvis speaks  light travels from the core outwards
  at rest        completely still, so it costs nothing
  wrong, paused  red with "!", grey with a square

And you can play with it:
  the mouse      lightning jumps from the core to the mouse, as in a plasma ball
  drag it        it rolls under your hand, and a flick leaves it spinning
  hold it        it charges up; let go and it discharges
  spin it hard   it collapses into a black hole, and comes back with a bang
  tricks         orb_trick (tools/tricks.py): see TRICKS

Two parts:
  Meter       what moves. advance() is called once a frame with the time that
              passed; nothing in here draws.
  paint_orb   draws one picture of a Meter.
Lengths are in "logical" pixels (see hud.py), and inside the drawing in
"radii": 1 = the ball's edge.

How the light is added up. Every light belongs to one of four colours (DEEP,
MID, HOT, SPARK). We add up brightness in four grey pictures, which may go far
above 1, multiply by the colours once at the end, and squeeze the result into
what a screen can show, as film does. So bright places turn white and seem to
glow, and a change of colour costs nothing.
"""

import functools
import math
from dataclasses import dataclass, field

import numpy as np

from jarvis.voice import style

TAU = 2 * math.pi
F32 = np.float32

# --- a state's look ---------------------------------------------------------------------
# One row of numbers, so one state cross-fades into the next: four colours (12
# numbers), then how much of each kind of movement there is.
LISTEN, WORK, SPEAK, CALM, ALERT, HALT, CLOCK = range(12, 19)
DEEP, MID, HOT, SPARK = range(4)  # the body of the ball, its veins, their brightest part, the gold
# How fast the energy moves (radians a second) for each of the first six.
_TURNING = np.array((1.3, 2.4, 1.6, 0.0, 0.0, 0.0), F32)


def _tone(rgb: tuple, *parts: int) -> np.ndarray:
    tone = np.zeros(19, F32)
    tone[:12] = np.array(rgb, F32).reshape(-1) / 255
    tone[list(parts)] = 1
    return tone


# Still, with a little life: the mouse is over the notch.
_awake = _tone(style.REACTOR, CALM)
_awake[[CALM, SPEAK]] = 0.4, 0.6

TONES = {
    "idle":      _tone(style.REACTOR, CALM),
    "awake":     _awake,
    "listening": _tone(style.REACTOR_VOICE, LISTEN),
    "thinking":  _tone(style.REACTOR_WORK, WORK),
    "speaking":  _tone(style.REACTOR, SPEAK),
    "replying":  _tone(style.REACTOR, CALM),
    "error":     _tone(style.REACTOR_WRONG, ALERT),
    "stopped":   _tone(style.REACTOR_OFF, HALT),
    "live":      _tone(style.REACTOR, CLOCK),
}

# --- sizes and times ----------------------------------------------------------------------
BALL_R = 19.5                # the ball's radius
LEAD_W, LEAD_H = 62.0, 62.0  # the patch it is drawn in, with room for its light
WAVE_LIFE = 0.8              # seconds until a ring that was sent out has faded away
_HEARD = 20                  # how many moments of loudness the ball shows (1/60 s each)
_POINTS = 150                # points of light round the ball
_FRONT, _BACK = 0.25, 0.92   # how flat the gold ring looks where it passes before and behind the ball
_ROLL = -0.28                # how far the gold ring is tipped sideways (radians)

# --- play ----------------------------------------------------------------------------------
HOLD = 0.45                  # seconds: a longer press is play, not a click
_FULL = 1.6                  # seconds of holding until it is fully charged
_SLOWS = 1.5                 # seconds until a spin has dropped to about a third
_TOP_SPIN = 60.0             # radians a second
_OVERLOAD = 28.0             # spinning faster than this builds up towards the black hole: a few hard flicks in a row
# The black hole, in seconds from its start: fallen in, still a hole, burst open again.
_FALLEN, _BURST, _BACK_AGAIN = 0.55, 3.6, 4.7
# What orb_trick can ask for, and for how many seconds the notch stays open to show it.
TRICKS = {"barrel_roll": 2.2, "black_hole": 5.0, "party": 9.0, "iron_man": 9.0, "self_destruct": 8.4}
_COUNTDOWN = 3.3             # self_destruct: seconds of counting before the hole


def _turned(x: float, y: float) -> np.ndarray:
    """A 3 x 3 rotation: roll the ball x radians to the right and y radians down, as a hand on its front does."""
    angle = math.hypot(x, y)
    if angle < 1e-6:
        return np.eye(3)
    a, b = -y / angle, x / angle  # the axis lies in the screen, across the movement (Rodrigues' formula)
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c + a * a * (1 - c), a * b * (1 - c), b * s],
                     [a * b * (1 - c), c + b * b * (1 - c), -a * s],
                     [-b * s, a * s, c]])


def _ease(x: float) -> float:
    """0..1 with a soft start and a soft end."""
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


@dataclass
class Meter:
    """The orb's moving parts, fed by indicator.py each frame."""
    level: float = 0.0           # loudness now, smoothed (0..1)
    swell: float = 0.0           # the same, on a soft spring: it shoots past and swings back
    pitch: float = 0.4           # how high the sound is, smoothed (0 = a hum, 1 = a whistle or a hiss)
    turn: float = 2.4            # the energy's own clock; it starts where the still ball looks best
    part: float = 0.0            # how much of a running timer is left (0..1)
    ring: float = 0.0            # how far the gold ring is open (0..1)
    heard: np.ndarray = field(default_factory=lambda: np.zeros(_HEARD, F32))  # the last moments of loudness, newest first
    waves: tuple = ()            # the rings sent out: (how old in seconds, how strong), newest last
    shake: float = 9.0           # seconds since something went wrong: it shakes its head
    # Play.
    facing: np.ndarray = field(default_factory=lambda: _turned(0.5, 0.35))  # which way the ball is turned
    spin: tuple = (0.0, 0.0)     # how fast it is rolling (right, down; radians a second)
    touch: tuple = (0.0, 0.0)    # where the mouse is, from the ball's middle, in radii
    near: float = 0.0            # how much the mouse counts (0 = away, 1 = on the ball)
    held: bool = False           # a hand is on it
    charge: float = 0.0          # how long it has been held (0..1)
    strain: float = 0.0          # how near it is to collapsing (0..1)
    hole: float = -1.0           # seconds since it collapsed; -1 = it is a ball
    trick: str = ""              # which trick is running...
    acted: float = 0.0           # ...and for how many seconds
    dress: float = 0.0           # how much of a trick's own colours there is
    _costume: str = ""           # which ones (they stay while `dress` fades out)
    _speed: float = 0.0          # of the spring
    _usual: float = 0.0          # the loudness of the last moment: a syllable stands out above it
    _doing: int = -1             # which kind of movement was the main one
    _since: float = 0.0          # time not yet put into `heard`

    @property
    def restless(self) -> bool:
        """Is something still moving, though the state itself is a still one?"""
        return bool(self.waves) or self.shake < 0.6 or abs(self._speed) > 0.05 or self.level > 0.01 or self.ring > 0.01 \
            or math.hypot(*self.spin) > 0.02 or self.near > 0.01 or self.held or self.charge > 0.01 \
            or self.hole >= 0 or bool(self.trick) or self.dress > 0.01

    @property
    def playing(self) -> bool:
        """Is there something going on that you would want to see to its end?"""
        return self.held or self.hole >= 0 or bool(self.trick) or self.strain > 0.05 or math.hypot(*self.spin) > 1.5

    def pose(self) -> tuple:
        """Everything a picture of it depends on, rounded: two equal poses look the same, so nothing is drawn twice."""
        numbers = (self.level, self.swell, self.pitch, self.turn, self.ring, min(self.shake, 0.6), self.near, self.charge, self.strain,
                   self.hole, self.dress, self.acted if self.dress else 0.0, *self.touch, *self.facing.flat, *(age for age, _ in self.waves))
        return tuple(round(float(v), 3) for v in numbers)

    # --- what a hand or a trick does to it ---
    def roll(self, x: float, y: float, dt: float) -> None:
        """Your hand moved it this far (in radii) in dt seconds: it rolls along, and keeps that speed when you let go."""
        self.facing = _turned(x, y) @ self.facing
        dt = max(dt, 1 / 240)
        keep = math.exp(-dt / 0.04)  # the speed of the last few moments, so one odd mouse event doesn't count
        speed = tuple(v * keep + move / dt * (1 - keep) for v, move in zip(self.spin, (x, y)))
        most = max(1.0, math.hypot(*speed) / _TOP_SPIN)
        self.spin = (speed[0] / most, speed[1] / most)

    def grab(self) -> None:
        """A hand is put on it: it stops, and begins to charge."""
        self.held, self.spin = True, (0.0, 0.0)

    def let_go(self, thrown: bool) -> None:
        """thrown: it was being rolled, so it spins on. Otherwise what was charged up goes off."""
        self.held = False
        if thrown:  # each hard flick adds to the last: see _play
            self.strain += 0.3 * max(0.0, (math.hypot(*self.spin) - _OVERLOAD) / (_TOP_SPIN - _OVERLOAD))
        else:
            self.spin = (0.0, 0.0)
            if self.charge > 0.05:
                self.waves = (*self.waves[-2:], (0.0, 0.6 + 1.2 * self.charge))
                self._speed += 6 + 14 * self.charge
        self.charge = 0.0

    def perform(self, trick: str) -> None:
        if trick not in TRICKS:
            raise ValueError(f"the orb has no trick called {trick!r}")
        self.trick, self.acted = trick, 0.0
        if trick == "black_hole":
            self.hole = 0.0
        if trick in ("party", "iron_man", "self_destruct"):
            self._costume = trick

    # --- time ---
    def advance(self, dt: float, level: float, moving: bool = True, tone: np.ndarray | None = None,
                touch: tuple[float, float] | None = None, pitch: float = 0.4) -> None:
        """
        tone: the state's look; it says how fast the energy moves. touch: where
        the mouse is, from the ball's middle in radii (None = not there).
        pitch: how high the sound is, 0..1.
        """
        dt = min(dt, 0.25)  # after a stall, don't jump
        tau = 0.05 if level > self.level else 0.16  # rise fast, fall slower, like a meter needle
        self.level += (level - self.level) * (1 - math.exp(-dt / tau))
        if not moving:  # reduced motion: the ball gets brighter with the voice, and nothing moves or plays
            self.swell, self.waves, self.shake, self.ring, self._speed = self.level, (), 9.0, 0.0, 0.0
            self.spin, self.near, self.held, self.charge, self.hole = (0.0, 0.0), 0.0, False, 0.0, -1.0
            self.trick, self.dress, self.strain = "", 0.0, 0.0
            return
        if level > 0.05:  # silence has no pitch: keep the last one
            self.pitch += (pitch - self.pitch) * (1 - math.exp(-dt / 0.10))
        speed = float((tone[LISTEN:CLOCK] * _TURNING).sum()) if tone is not None else 1.0
        self.turn += dt * speed
        doing = int(np.argmax(tone[LISTEN:CLOCK + 1])) + LISTEN if tone is not None else self._doing

        # A change of state gives the ball a small push, and says what just happened.
        self.shake += dt
        if doing != self._doing:
            if self._doing >= 0:
                self._speed += 4.0
                if doing == ALERT:
                    self.shake = 0.0
                elif self._doing == WORK:
                    self.waves = (*self.waves[-2:], (0.0, 0.9))  # done: one ring goes out
            self._doing = doing
        to = 1.0 if doing == WORK else 0.0
        self.ring += (to - self.ring) * (1 - math.exp(-dt / (0.22 if to else 0.14)))

        # The spring, in steps of at most 1/120 s: a long step would make it explode.
        steps = max(1, math.ceil(dt * 120))
        for _ in range(steps):
            self._speed += ((self.level - self.swell) * 420 - self._speed * 17) * dt / steps
            self.swell += self._speed * dt / steps

        # Each syllable (louder than the moment before it) sends one ring out.
        self.waves = tuple((age + dt, how) for age, how in self.waves if age + dt < WAVE_LIFE)
        if level > self._usual + 0.14 and (not self.waves or self.waves[-1][0] > 0.17):
            self.waves = (*self.waves[-2:], (0.0, min(1.0, 0.35 + level) * 0.32))
        self._usual += (level - self._usual) * (1 - math.exp(-dt / 0.22))

        # What was heard, moment by moment: it travels through the ball (see paint_orb).
        self._since += dt
        fresh = min(int(self._since * 60), _HEARD)
        if fresh:
            self._since = (self._since * 60 % 1) / 60
            self.heard = np.concatenate([np.full(fresh, self.level, F32), self.heard[:-fresh]])
        self._play(dt, speed, touch)

    def _play(self, dt: float, speed: float, touch: tuple[float, float] | None) -> None:
        """The mouse, the spin, the black hole and the tricks."""
        # While you play with it its energy moves, even when Jarvis is at rest.
        self.turn += dt * 1.3 * max(0.0, max(self.near, float(self.playing)) - speed)
        # The mouse: all of it on the ball, nothing of it from three radii away.
        far = math.hypot(*touch) if touch is not None else 9.0
        to = min(1.0, max(0.0, (3.0 - far) / 1.6))
        if touch is not None and to > 0:
            follow = 1.0 if self.near < 0.02 else 1 - math.exp(-dt / 0.045)
            self.touch = tuple(v + (t - v) * follow for v, t in zip(self.touch, touch))
        self.near += (to - self.near) * (1 - math.exp(-dt / (0.06 if to > self.near else 0.14)))
        if self.near < 0.004:
            self.near = 0.0
        if self.held:
            still = math.hypot(*self.spin) < 1.5
            self.charge = min(1.0, self.charge + dt / _FULL) if still else max(0.0, self.charge - dt * 3)
            self.spin = tuple(v * math.exp(-dt / 0.08) for v in self.spin)  # the hand stands still: so does the ball

        # Rolling on by itself, slower and slower; a busy ball also turns on its own.
        rolled = math.hypot(*self.spin)
        drift = 0.38 * speed * dt
        if self.trick == "barrel_roll":  # one and a half turns with a soft start and end, twice as fast in the middle
            done, self.acted = self.acted / 1.6, self.acted + dt
            drift += (_ease(self.acted / 1.6) - _ease(done)) * TAU * 3
        if self.held:
            self.facing = _turned(drift, 0.0) @ self.facing
        elif rolled > 0.02 or drift:
            self.facing = _turned(self.spin[0] * dt + drift, self.spin[1] * dt) @ self.facing
            self.spin = tuple(v * math.exp(-dt / _SLOWS) for v in self.spin)
            if rolled < 0.05:
                self.spin = (0.0, 0.0)
        if abs(float(self.facing[0] @ self.facing[1])) > 1e-6:  # many small turns add up to a small error
            self.facing = np.linalg.qr(self.facing)[0] * np.sign(np.diag(np.linalg.qr(self.facing)[1]))

        # Too much spin: it can't hold itself together.
        over = (rolled - _OVERLOAD) / (_TOP_SPIN - _OVERLOAD)
        self.strain = min(1.0, max(0.0, self.strain + (dt * 0.5 * min(1.0, 0.45 + over) if over > 0 else 0.0 if self.held else -dt * 0.4)))
        if self.strain >= 1 and self.hole < 0:
            self.hole, self.strain = 0.0, 0.0
        if self.hole >= 0:
            before, self.hole = self.hole, self.hole + dt
            if before < _BURST <= self.hole:  # the bang
                self.waves, self._speed = ((0.0, 1.8), (0.1, 1.0)), 22.0
                self.spin = (0.0, 0.0)
            if self.hole > _BACK_AGAIN:
                self.hole = -1.0

        if self.trick:
            if self.trick != "barrel_roll":
                before, self.acted = self.acted, self.acted + dt
                if self.trick == "self_destruct" and before < _COUNTDOWN:
                    self.charge = self.acted / _COUNTDOWN
                    if math.ceil(before) != math.ceil(self.acted):  # a beat at every second of the countdown
                        self.waves, self._speed = (*self.waves[-2:], (0.0, 1.4)), self._speed + 12
                    if self.acted >= _COUNTDOWN:
                        self.hole, self.charge = 0.0, 0.0
            if self.acted >= TRICKS[self.trick] - 0.3:
                self.trick, self.acted = "", 0.0
        to = 1.0 if self.trick and self.trick == self._costume else 0.0
        self.dress += (to - self.dress) * (1 - math.exp(-dt / 0.18))
        if not to and self.dress < 0.01:
            self.dress = 0.0


# --- what stays the same from frame to frame ------------------------------------------------
@functools.lru_cache(maxsize=4)
def _patch(k: float) -> tuple[np.ndarray, ...]:
    """Each pixel of the patch, in radii from its middle pixel: x, y, how far, in which direction."""
    w, h = round(LEAD_W * k / 2), round(LEAD_H * k / 2)
    xs, ys = np.meshgrid(np.arange(-w, w + 1, dtype=F32) / k / BALL_R, np.arange(-h, h + 1, dtype=F32) / k / BALL_R)
    return xs, ys, np.hypot(xs, ys), np.arctan2(ys, xs)


@functools.lru_cache(maxsize=4)
def _rays(k: float) -> tuple[np.ndarray, ...]:
    """The flares' pattern round the ball: waves that fit a whole number of times, as (sine, cosine) pairs."""
    way = _patch(k)[3]
    return tuple(f(n * way) for n in (3, 5, 11, 17, 29, 37) for f in (np.sin, np.cos))


@functools.lru_cache(maxsize=4)
def _edge(k: float) -> tuple[np.ndarray, ...]:
    """Things that depend on the distance only: how much of a pixel the ball covers, the light round it, the end of the patch."""
    dist = _patch(k)[2]
    out = np.maximum(dist - 1, 0)
    cover = np.clip((1 - dist) * BALL_R * k + 0.5, 0, 1)
    end = np.clip((LEAD_W / 2 / BALL_R - 0.02 - dist) / 0.17, 0, 1)
    return cover, out, np.exp(-out * 9) * (1 - cover), np.exp(-out * 3.2) * (1 - cover), end


@functools.lru_cache(maxsize=4)
def _inside(k: float) -> tuple:
    """
    The square round the ball, in finer pixels (`fine` across each real one, so
    thin veins have smooth edges). Only the pixels the ball touches are worked on,
    in one long row; `where` says where each belongs. For each: x, y and z on the near half of the
    ball, how much the ball covers, the light along its edge, its distance from
    the middle.
    """
    fine = 2 if k < 1.4 else 1  # on a sharp screen the pixels are fine enough already
    half = math.ceil(BALL_R * k)
    at = ((np.arange((2 * half + 1) * fine, dtype=F32) + 0.5) / fine - half - 0.5) / k / BALL_R
    x, y = (v.reshape(-1) for v in np.meshgrid(at, at))
    where = np.flatnonzero(np.hypot(x, y) < 1 + 1 / (BALL_R * k))
    x, y = x[where], y[where]
    far = np.hypot(x, y)
    z = np.sqrt(np.clip(1 - far * far, 0, 1))
    cover = np.clip((1 - far) * BALL_R * k * fine + 0.5, 0, 1)
    lit = 0.62 + 0.42 * np.cos(np.arctan2(y, x) + 0.9)  # the light comes from the upper right...
    glass = ((1 - z) ** 3.2 * 1.25 + np.exp(-np.abs(far - 0.985) * BALL_R * k * 1.1) * 0.55) * lit * cover
    shine = np.exp(-((x + 0.30) ** 2 / 0.05 + (y + 0.62) ** 2 / 0.010)) * 0.22 * cover  # ...and a window is mirrored in it
    return fine, half, where, x, y, z, cover, glass, shine, far


def _squeeze(y: np.ndarray) -> np.ndarray:
    """How flat the gold ring looks at this height: an arch above the middle, a thin band below it."""
    return _BACK + (_FRONT - _BACK) / (1 + np.exp(-(y - 0.02) * 10))


@functools.lru_cache(maxsize=4)
def _bent(k: float) -> tuple[np.ndarray, ...]:
    """
    The gold ring lies flat round the ball. We look at it almost from the side,
    so its near part is a thin band across the ball. Its far part would be
    hidden behind the ball, but the light is bent over the top, so we see that
    part as an arch. Both are circles squeezed by a different amount; towards
    the left and right ends one amount goes over into the other.
    For each pixel: how far out on the ring it is, where round it, and whether
    that is the near part (above 0) or the far one.
    """
    xs, ys, dist, _ = _patch(k)
    x, y = xs * math.cos(_ROLL) - ys * math.sin(_ROLL), xs * math.sin(_ROLL) + ys * math.cos(_ROLL)
    squeezed = y / _squeeze(y)
    return np.hypot(x, squeezed), np.arctan2(squeezed, x), y


# The points: spread evenly over a ball (a "Fibonacci sphere": each is a golden
# angle further round than the last), and four random numbers for each.
_i = np.arange(_POINTS) + 0.5
_down, _round = np.arccos(1 - 2 * _i / _POINTS), math.pi * (1 + 5 ** 0.5) * _i
_BALL = np.stack([np.cos(_round) * np.sin(_down), np.cos(_down), np.sin(_round) * np.sin(_down)], axis=1)
_LUCK = np.random.default_rng(7).random((4, _POINTS))


def _colours(meter: Meter, tone: np.ndarray) -> np.ndarray:
    """The four colours now (4 x 3): the state's own, moved by how high your voice is, or a trick's."""
    colours = tone[:12].reshape(4, 3)
    heard = float(tone[LISTEN]) * min(1.0, meter.level * 1.6)
    if heard > 0.01:
        side = style.REACTOR_LOW if meter.pitch < 0.4 else style.REACTOR_HIGH
        much = heard * min(1.0, abs(meter.pitch - 0.4) * 2.6)
        colours = colours + (np.array(side, F32) / 255 - colours) * much * np.array([[0.8], [0.9], [0.25], [0.0]], F32)
    if meter.dress > 0:
        if meter._costume == "party":
            hue = meter.acted * 2.6 + np.array([[0.0], [2.3], [3.2], [4.4]]) + np.array([[0.0, TAU / 3, 2 * TAU / 3]])
            own = (0.5 + 0.5 * np.cos(hue)) * np.array([[0.9], [1.0], [0.4], [1.0]]) + np.array([[0.0], [0.05], [0.6], [0.0]])
        else:
            own = np.array(style.REACTOR_ARMOUR if meter._costume == "iron_man" else style.REACTOR_WRONG) / 255
        colours = colours + (own.astype(F32) - colours) * meter.dress
    return colours


# --- drawing ----------------------------------------------------------------------------------
def paint_orb(k: float, meter: Meter, tone: np.ndarray, opened: float = 1.0) -> np.ndarray:
    """
    The orb as a premultiplied H x W x 4 picture (0..1, red first), its middle
    in the picture's middle pixel. opened: 0..1, how far the notch has opened.
    """
    xs, ys, dist, _ = _patch(k)
    listen, work, speak, _, alert, halt = (float(tone[i]) for i in range(LISTEN, CLOCK))
    there = min(1.0, float(tone[LISTEN:CLOCK].sum()))  # 0 while a timer's ring stands here instead
    sign = min(1.0, alert + halt)
    voice = listen + speak
    level = meter.level * voice
    swell = min(1.3, max(-0.3, meter.swell)) + 0.5 * meter.charge
    # How much of it is a black hole, and how much is left of the bang after it.
    hole = 0.0 if meter.hole < 0 else _ease(meter.hole / _FALLEN) * (1 - _ease((meter.hole - _BURST) / 0.25))
    bang = math.exp(-(meter.hole - _BURST) * 5) if meter.hole >= _BURST else 0.0
    ring = max(meter.ring, hole)
    t = meter.turn + (meter.hole * 3 if meter.hole >= 0 else 0.0)
    cover, out, tight, wide, end = _edge(k)
    light = np.zeros((4, *dist.shape), F32)

    _paint_ball(light, k, meter, t, level, swell, work, listen, speak, sign, hole)

    # The light round the ball. A voice throws flares off it: a few broad ones
    # for a low sound, many fine ones for a high sound.
    light[MID] += tight * (0.30 + 0.35 * max(0.0, swell)) * (1 - 0.6 * sign) * (1 - hole) + wide * (0.09 + 0.16 * level + 0.3 * bang) * (1 - hole)
    flares = level + 0.8 * meter.charge + 0.9 * meter.strain + 1.2 * bang
    if flares > 0.01:
        high = min(1.0, max(0.0, (meter.pitch - 0.2) / 0.5)) if voice > 0.01 else 0.6
        weights = ((1 - high) ** 2, (1 - high), 1.2 * high * (1 - high) + 0.25, 0.9 * high, high ** 2, 0.8 * high ** 2)
        total = sum(w * w for w in weights) ** 0.5
        waves, pattern = _rays(k), np.zeros_like(dist)
        for n, (w, pace) in enumerate(zip(weights, (1.5, -2.3, 3.1, -4.0, 5.2, -6.1))):
            if w > 0.02:
                pattern += waves[2 * n] * (w / total * math.cos(pace * t)) + waves[2 * n + 1] * (w / total * math.sin(pace * t))
        flare = np.clip(0.30 + 0.75 * pattern, 0, 1.5)
        light[MID] += (1 - cover) * (1 - hole) * min(1.6, flares) * flare * np.exp(-out * (13 - 7 * flare)) * 2.2

    if bang > 0.01:
        light[HOT] += bang * 4 * np.exp(-np.square(dist) * 3.5)
        light[MID] += bang * 1.5 * np.exp(-dist * 1.6)
    if ring > 0.01:
        _paint_ring(light, k, t, ring, hole)
    _paint_points(light, k, meter, level * (0.6 + 0.7 * meter.pitch), ring, hole, bang, sign)

    # The rings that go out into the dark: a syllable, "done", a discharge, the bang.
    for age, how in meter.waves:
        part = age / WAVE_LIFE
        at = 1 + 0.40 * (1 - (1 - part) ** 2.4)
        band = np.exp(-np.square((dist - at) * BALL_R / (0.7 + 0.8 * part))) * (how * 0.6 * (1 - part) ** 1.6 * (1 - hole))
        light[MID] += band
        light[HOT] += band * 0.5

    picture = np.tensordot(light, _colours(meter, tone), axes=(0, 0))
    picture = 1 - np.exp(-1.45 * picture)
    if sign > 0.01:
        for shape, amount in ((_mark(k, "!"), alert), (_mark(k, "square"), halt)):
            picture = np.maximum(picture, (shape * amount)[..., None])
    # Opening: it lights up from the middle outwards.
    shown = np.clip((opened * 1.7 - dist) * 5, 0, 1) if opened < 0.995 else 1.0
    picture *= (end * shown * there)[..., None]
    if meter.shake < 0.6:
        picture = _moved(picture, 2.4 * k * math.sin(meter.shake * 33) * math.exp(-meter.shake * 7))
    # The notch behind it is black, so the light's own brightness can be its opacity.
    return np.concatenate([picture, picture.max(axis=2, keepdims=True)], axis=2).astype(F32)


def _paint_ball(light, k, meter, t, level, swell, work, listen, speak, sign, hole) -> None:
    """The glass ball and what moves in it."""
    fine, half, where, x, y, z, cover, glass, shine, far = _inside(k)
    size = 1 - 0.55 * hole  # falling in: everything in it is drawn towards the middle
    back = meter.facing.T.astype(F32)  # from the screen to the ball's own directions
    ball = np.zeros((4, *x.shape), F32)
    power = (1 + 1.2 * level + 0.9 * meter.charge + 1.2 * meter.strain) * (1 - 0.45 * sign)
    # What was heard a moment ago, by distance from the middle. Your voice goes
    # in from the edge to the core, Jarvis's comes out from the core.
    if meter.heard.max() > 0.004:
        place = np.clip(far, 0, 1) * (_HEARD - 1)
        gone = np.interp(place if speak > listen else (_HEARD - 1) - place, np.arange(_HEARD), meter.heard)
        pulse = (1 + 1.1 * min(1.0, listen + speak) * (gone - 0.4 * meter.level)).astype(F32)
    else:
        pulse = 1.0
    grain = 2.5 / size + (0.5 * (meter.pitch - 0.4) * min(1.0, 2 * level))  # a higher sound: a finer web
    for side, strength in ((1.0, 1.0), (-1.0, 0.42)):  # the near half, and the far half seen through it
        zs = z * side
        a, b, c = ((back[i, 0] * x + back[i, 1] * y + back[i, 2] * zs) * grain for i in range(3))
        # "Domain warping": push the place where a pattern is looked up around
        # with waves of ever smaller size. It turns plain stripes into plasma.
        for i, f in enumerate((1.0, 1.8, 3.1)):
            a = a + np.sin(b * f + (0.8 * t + i)) / f
            b = b + np.sin(c * f - (0.6 * t - 2 * i)) / f
            c = c + np.sin(a * f + 0.5 * t) / f
        one, two = np.abs(np.sin(a * 1.15 + b * 0.7)), np.abs(np.sin(b * 1.5 - c * 1.1 + 1))
        cloud = 0.5 + 0.5 * np.sin(c * 1.2 + a * 0.6)
        ball[MID] += strength * power * (0.42 * np.exp(-one * 3.4) + 0.75 * np.exp(-two * 17))
        ball[HOT] += strength * power * 1.15 * np.exp(-one * (15 - 6 * min(1.0, level)))
        ball[DEEP] += strength * (0.07 + 0.48 * cloud * cloud * cloud)
        if work > 0.01:  # gold runs along the second set of veins
            ball[SPARK] += strength * work * 1.9 * np.exp(-two * 9) * np.clip(np.sin(a * 0.9 + t * 1.7) * 1.6, 0, 1)
    ball *= pulse
    # The core.
    near_core = far / (0.9 + 0.25 * max(0.0, swell))
    hot = 1 - 0.85 * sign
    ball[HOT] += np.exp(-np.square(near_core / 0.15)) * (1.5 + 1.4 * level + 2.0 * meter.charge) * hot
    ball[MID] += np.exp(-near_core / 0.21) * (0.75 + 1.1 * level + 0.9 * meter.charge) * hot
    if meter.near > 0.01 and hole < 0.5:
        _paint_bolts(ball, k, meter, x, y, far)
    ball *= cover
    ball[MID] += glass * (1 + 0.5 * level)
    ball[HOT] += glass * 0.25 + shine
    if hole > 0:  # black, with one thin line of light round it
        rim = np.exp(-np.abs(far - 1 + 0.30 * hole) * BALL_R * k * 0.9) * cover
        ball *= (1 - hole) ** 1.5
        ball[HOT] += rim * 1.3 * hole
        ball[MID] += rim * 0.8 * hole
    side = (2 * half + 1) * fine
    square = np.zeros((4, side * side), F32)
    square[:, where] = ball
    square = square.reshape(4, side, side)
    if fine > 1:  # back to real pixels: the mean of each little square of 2 x 2
        square = (square[:, ::2, ::2] + square[:, 1::2, ::2] + square[:, ::2, 1::2] + square[:, 1::2, 1::2]) * 0.25
    mid = light.shape[1] // 2
    light[:, mid - half:mid + half + 1, mid - half:mid + half + 1] += square


def _paint_bolts(ball, k, meter, x, y, far) -> None:
    """Lightning from the core to the mouse: to the point of the glass nearest to it, if it is outside."""
    tx, ty = meter.touch
    length = max(1e-3, math.hypot(tx, ty))
    dx, dy, reach = tx / length, ty / length, min(length, 0.97)
    along, across = x * dx + y * dy, y * dx - x * dy
    part = np.clip(along / max(reach, 0.12), 0, 1)
    sway = np.sin(part * math.pi)  # both ends are held, the middle swings
    beyond = np.maximum(np.maximum(-along, along - reach), 0) * 14
    clock = meter.turn * 3 + 7.0 * (tx + ty)  # moving the mouse stirs them
    for n, (wide, bright) in enumerate(((0.10, 1.0), (0.24, 0.6), (-0.22, 0.6))):
        path = sway * (wide * math.sin(clock * 1.3 + 2 * n) + 0.09 * np.sin(along * 9 - clock * 4 + n * 2.1)
                       + 0.05 * np.sin(along * 21 + clock * 7 + n))
        away = np.abs(across - path) + beyond
        ball[HOT] += np.exp(-away * 26) * bright * 1.7 * meter.near
        ball[MID] += np.exp(-away * 7) * bright * 0.6 * meter.near
    spot = np.square(x - dx * reach) + np.square(y - dy * reach)  # where it meets the glass
    ball[HOT] += np.exp(-spot * 60) * 1.5 * meter.near
    ball[MID] += np.exp(-spot * 11) * 0.8 * meter.near


def _paint_ring(light, k, t, ring, hole) -> None:
    """The ring of hot gas: gold while Jarvis works, the same bent light round the black hole."""
    far, way, front = _bent(k)
    dist = _patch(k)[2]
    edge = 1 - 0.30 * hole  # the black hole is smaller than the ball, and its ring is wider
    inner, width = edge * 1.06, 0.36 * ring + 0.30 * hole
    x = np.clip((far - inner) / width, 0, 1)
    turn = way + t * 2.6 * (1 - 0.45 * x)  # the inner part overtakes the outer one, as round a planet
    streaks = 0.66 + 0.22 * np.sin(3 * turn + far * 14) + 0.20 * np.sin(5 * turn - far * 23 + 1)
    beam = 0.50 + 0.65 * (0.5 + 0.5 * np.cos(way - 0.35))  # the side that comes towards you is brighter
    # Its far part goes behind the ball; its near part passes in front.
    seen = np.maximum(np.clip(front * 14, 0, 1), np.clip((dist - edge) * BALL_R * k + 0.5, 0, 1))
    band = np.clip((far - inner + 0.03) * 20, 0, 1) * (1 - x) * seen * streaks * beam * (ring * (2.3 + 0.8 * hole))
    heat = np.square(1 - x)
    light *= 1 - 0.6 * np.clip(band, 0, 1)
    light[HOT] += band * heat * 0.95
    light[SPARK] += band * 1.5
    # Its glow: a soft band without streaks, so the gold shines instead of looking painted on.
    light[SPARK] += np.exp(-np.abs(far - inner - 0.3 * width) * 5) * seen * beam * (0.34 * ring)


def _paint_points(light, k, meter, lifted, ring, hole, bang, sign) -> None:
    """The points of light. Each is a small round spot, set down between the pixels, so it moves smoothly."""
    joins, when, where, size = _LUCK
    p = _BALL @ meter.facing.T
    lift = 1.05 + 0.34 * np.clip(lifted * 1.5 - when * 0.75, 0, 1) * (0.55 + 0.45 * np.sin(meter.turn * 6 + where * 40))
    lift = lift + 0.16 * meter.charge * np.sin(meter.turn * 22 + where * 40) * when
    if meter.near > 0.01:  # those near the mouse are drawn to it
        tx, ty = meter.touch
        length = max(1.0, math.hypot(tx, ty))
        pull = np.exp(-(np.square(p[:, 0] - tx / length) + np.square(p[:, 1] - ty / length)) * 5) * (p[:, 2] > -0.2) * meter.near
        lift = lift + 0.20 * pull
    else:
        pull = 0.0
    x, y, z = (p * lift[:, None]).T
    seen = np.where(z > 0, 0.35 + 0.65 * z, 0.30 * (np.hypot(x, y) > 1.0))  # behind the ball there is nothing to see
    gold = np.zeros(_POINTS)
    if ring > 0.01:  # some join the ring (see _bent for the two squeezed halves)
        go = np.clip(ring * 1.6 - when * 0.6, 0, 1) * (joins < 0.6 + 0.4 * hole)
        go = go * go * (3 - 2 * go)
        turn = where * TAU - meter.turn * (1.6 + joins)
        out = (1.12 + 0.26 * size) * (1 - 0.22 * hole)
        up = np.sin(turn) * out
        flat = np.where(up > 0, up * _FRONT, up * _BACK)
        rx, ry = np.cos(turn) * out, flat
        rx, ry = rx * math.cos(_ROLL) + ry * math.sin(_ROLL), ry * math.cos(_ROLL) - rx * math.sin(_ROLL)
        x, y = x + (rx - x) * go, y + (ry - y) * go
        seen = seen + (np.where((up > 0) | (np.hypot(rx, ry) > 1), 0.9, 0.0) - seen) * go
        gold = go
    if meter.hole >= 0 and meter.hole < _FALLEN:  # they fall in
        fall = 1 - 0.5 * _ease(meter.hole / _FALLEN) * when
        x, y = x * fall, y * fall
    if bang > 0.01:  # and are thrown out again
        x, y = x * (1 + 0.35 * bang * when), y * (1 + 0.35 * bang * when)
    strength = seen * (0.35 + 0.65 * size) * (0.85 + 0.9 * min(1.0, lifted) + 1.2 * pull + bang) * (1 - 0.8 * sign)
    h, w = light.shape[1:]
    px, py = x * BALL_R * k + w // 2, y * BALL_R * k + h // 2
    left, top = np.round(px).astype(int), np.round(py).astype(int)
    soft = 2 * (0.52 * max(1.0, k * 0.8)) ** 2
    reach = np.arange(-1, 2) if k < 1.4 else np.arange(-2, 3)
    dx, dy = (v.reshape(-1, 1) for v in np.meshgrid(reach, reach))
    ix, iy = left + dx, top + dy  # one row for each pixel of a spot, one column for each point
    much = np.exp(-(np.square(ix - px) + np.square(iy - py)) / soft) * strength
    much *= (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
    at = (np.clip(iy, 0, h - 1) * w + np.clip(ix, 0, w - 1)).ravel()  # bincount adds up what falls on the same pixel
    light[HOT] += np.bincount(at, (much * (1 - 0.8 * gold)).ravel(), w * h).reshape(h, w).astype(F32)
    if ring > 0.01:
        light[SPARK] += np.bincount(at, (much * gold * 1.6).ravel(), w * h).reshape(h, w).astype(F32)


@functools.lru_cache(maxsize=8)
def _mark(k: float, name: str) -> np.ndarray:
    """The "!" or the square in the middle of the ball, as how much of each pixel it covers."""
    xs, ys = (v * BALL_R for v in _patch(k)[:2])

    def rounded(cx, cy, hw, hh, r):
        x, y = np.abs(xs - cx) - (hw - r), np.abs(ys - cy) - (hh - r)
        return np.hypot(np.maximum(x, 0), np.maximum(y, 0)) + np.minimum(np.maximum(x, y), 0) - r

    shape = np.minimum(rounded(0, -3.0, 1.9, 6.2, 1.9), rounded(0, 8.0, 2.1, 2.1, 2.1)) if name == "!" else rounded(0, 0, 5.2, 5.2, 1.7)
    return np.clip(0.5 - shape * k, 0, 1).astype(F32)


def _moved(picture: np.ndarray, by: float) -> np.ndarray:
    """The picture moved sideways, also by a part of a pixel. Its edges are empty, so what rolls over is nothing."""
    whole = math.floor(by)
    part = by - whole
    return np.roll(picture, whole, axis=1) * (1 - part) + np.roll(picture, whole + 1, axis=1) * part
