"""The tip over the part before the hand goes down: ``snap_measured``.

``pick_snap`` puts the COMMANDED pick point on the part. A real arm stands beside its command. In run 7
of the first arm (2026-12-31) the command was on the brick to 0.0 mm at each of five failed closes, and
the tip was 5 to 9 mm beside it at 25 mm height, where each finger has 4 mm of room. One finger came
down on top of the brick every time. The simulated arm is 0.4 mm off there.

``Trim`` keeps the hand ``WAIT_ABOVE`` over the part's top. Once the tip stands still it adds what is
left between the command and the MEASURED pick point (the joint angles that the arm reports) to the
command, and looks again when the arm answered. An arm that is asked while it still moves would be
corrected too far. With the tip over the part's middle, or after ``WAIT_STEPS``, the hand goes down to
the middle of the part's height, and for a plate or a tile to the desk. It stays there for
``GRIP_STEPS`` at most, for a policy that saw the hand wait asks for less depth, and a grip on the upper
edge slips. It goes no lower, whatever the policy asks for: in run 8 the tips came to 0.5 mm over the
shelf by the numbers, and the height is known to 1 mm. The jaws stay open until the hand is down
(``busy``). On the way down the trim is frozen, so a finger that touches something does not wind it up,
and it leaves over ``FADE_STEPS`` when a part is held or the hand goes away.

``glide`` brings the command to each of these places along a minimum-jerk curve, from the speed that it
has. Without it the command stops over the part from 95 mm/s in one step, takes a trim of 9 mm in one
step and starts down at full speed. These were the largest jerks of run 8, 253 m/s3.

``stand_off`` is the same error for the simulated arm (``arm_error``)."""

from __future__ import annotations

import math
from collections import Counter

WAIT_ABOVE = 0.010
"""m over the part's top: the hand waits there. INITIAL, as the rest: the rig's next runs measure it."""
IN_PLACE = 0.002
"""m in xy between the measured pick point and the part's middle that ends the wait."""
STILL = 0.0005
"""m in xy a step: under it the tip stands still."""
ANSWER_STEPS = 2
"""The steps that an arm gets to answer a trim before it is asked again."""
WAIT_STEPS = 15
"""The longest wait: 1 s on the rig at half pace."""
DOWN_STEP = 0.006
"""m a step: how fast the hand may go down after a wait, 90 mm/s on the rig."""
SINKS = 0.001
"""m a step: over it the hand still goes down."""
LIMIT, LIMIT_Z = 0.020, 0.006
"""m: the longest trim in xy and in height. The first arm needed 5 to 9 mm and 3 to 6 mm."""
FLAT_HALF = 0.0032
"""m: under this half height a part is a plate or a tile (1.6), and not a brick (4.8)."""
FLAT_GRIP = 0.0026
"""m over what a flat part lies on: the pick point's place there. The jaw tips reach 2.1 mm under it.
In 40 tries of the teacher at ten plates and tiles each, tips 0.0 and 0.8 mm over the desk lifted 40,
1.4 mm lifted 25 and 2.0 mm lifted 14 (2027-01-02)."""
ON_DESK = 0.005
"""m: a flat part whose foot is read lower lies on the desk, the one height that is known well. With the
read one the jaws closed over the part: 2 or 3 mm of error are a part's whole height."""
COMMAND_FLOOR = -0.001
"""m over what the part stands on: the trim takes the COMMAND no lower. The tips of an arm that follows
it fully are then 3 mm in the desk, and 5 mm in a desk that stands 2 mm higher than the rig says. The
first arm pressed with 8 N where its command was 10 mm under a finger on a brick, so that is 4 N. The
loop holds the arm at 15 N (``torque.FORCE_CAP_N``); the daemon of maker-arm-rs has no such stop."""
GRIP_STEPS = 20
"""The steps at the bottom that a close and the hold detector get."""
FADE_STEPS = 8
GLIDE_STEP = 0.006
"""m a step: the peak speed of a glide, 90 mm/s on the rig."""
GLIDE_MIN_STEPS = 3
GLIDE_FROM = 0.016
"""m over the waiting place: a falling hand starts to brake here."""
NO_PATH = 0.040
"""m a step: over it the command jumped, and a glide starts from rest."""
COUNTS = ("trim_waits", "trim_timeouts", "trim_limited")
"""In the payload's ``perception`` block: the descents that waited over the part, the waits that ran
out, and the trims cut to their limit."""


def toward(place, speed, change, goal, steps: int) -> tuple[float, float, float]:
    """One axis, in steps of time: the (place, speed, change of speed) one step on, on the curve of the
    least jerk that comes to rest in ``goal`` after ``steps`` steps. Pure."""
    n = float(steps)
    d, e, f = goal - place - speed * n - change * n * n / 2, -speed - change * n, -change
    c3 = (10 * d - 4 * e * n + f * n * n / 2) / n**3
    c4 = (-15 * d + 7 * e * n - f * n * n) / n**4
    c5 = (6 * d - 3 * e * n + f * n * n / 2) / n**5
    return (
        place + speed + change / 2 + c3 + c4 + c5,
        speed + change + 3 * c3 + 4 * c4 + 5 * c5,
        change + 6 * c3 + 12 * c4 + 20 * c5,
    )


class Glide:
    """The command on its way to the places that ``Trim`` names."""

    def __init__(self):
        self.at = None  # the last command
        self.speed = self.change = (0.0, 0.0, 0.0)
        self.steps, self._goal = 0, None

    def follow(self, command) -> None:
        """The command goes its own way: keep its speed for a glide to come."""
        speed = tuple(a - b for a, b in zip(command, self.at or command))
        jumped = math.hypot(*speed) > NO_PATH
        speed = (0.0, 0.0, 0.0) if jumped else speed
        self.change = tuple(a - b for a, b in zip(speed, self.speed))
        self.at, self.speed = tuple(command), speed
        self.steps, self._goal = 0, None

    def __call__(self, goal) -> tuple[float, float, float]:
        """The next command on the way to ``goal``."""
        if self._goal is None or math.dist(goal, self._goal) > SINKS / 2:
            need = math.ceil(1.875 * math.dist(goal, self.at) / GLIDE_STEP)
            self.steps, self._goal = max(self.steps - 1, GLIDE_MIN_STEPS, need), tuple(goal)
        if self.steps > 0:
            axes = [
                toward(*axis, self.steps) for axis in zip(self.at, self.speed, self.change, goal)
            ]
            self.at, self.speed, self.change = zip(*axes)
            self.steps -= 1
        else:
            self.at, self.speed, self.change = tuple(goal), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
        return self.at


class Trim:
    """One env's trim. ``counts`` hears of waits, of those that ran out and of trims cut to the limit."""

    def __init__(self, counts: Counter, glide: bool = False):
        self.counts = counts
        self.glide = Glide() if glide else None
        self.descents: list[dict] = []
        """Per wait its end: the trim and what was left in xy (mm), and the steps it took."""
        self.x = self.y = self.z = 0.0
        self.busy = False  # the hand waits or still goes down: no time to close
        self.asked = False
        """The loop sets it: a wrist look is on its way, and the hand does not go down without it."""
        self._leave = 0
        self._shift = (0.0, 0.0, 0.0)
        self._least = -math.inf
        """m: the lowest command of the last descent. It also holds while the hand grips and lifts."""
        self._new_descent()

    def _new_descent(self) -> None:
        self._last = None  # the measured point of the step before
        self._waited = self._answer = self._low = 0
        self._height, self._down = math.inf, False

    def __call__(self, want, pick, row, live: bool) -> tuple[float, float, float]:
        """The offset (m, world x y z) for the commanded pick point ``want`` (``pick_snap``'s shift is
        in it), with the measured ``pick`` and the served target ``row`` (``target_context``).
        ``live`` is ``snap_window`` before a hold."""
        want, glide = [float(v) for v in want], self.glide
        shift = self._rule(want, pick, row, live)
        if glide is None:
            return shift
        aim = [a + b for a, b in zip(want, shift)]
        if live and (self._down or self._waited):
            self._shift = tuple(a - b for a, b in zip(glide(aim), want))
            return self._shift
        glide.follow(aim)
        return shift

    def _rule(self, want, pick, row, live: bool) -> tuple[float, float, float]:
        self.busy = False
        if live:
            self._shift = self._live(want, [float(v) for v in pick], row)
            return self._shift
        if self._last is not None:
            self._leave = FADE_STEPS
            self._new_descent()
            self.x = self.y = self.z = 0.0
        if self._leave:
            share, self._leave = (self._leave - 1) / self._leave, self._leave - 1
            self._shift = tuple(v * share for v in self._shift)
        x, y, z = self._shift
        if want[2] > self._least + WAIT_ABOVE:  # the hand left the part's place
            self._least = -math.inf
        return x, y, max(z, self._least - want[2])

    def _live(self, want, pick, row) -> tuple[float, float, float]:
        goal, middle, half = (float(row[0]), float(row[1])), float(row[2]), float(row[6])
        last, self._last = self._last or (math.inf, math.inf, pick[2]), pick
        still = math.dist(pick[:2], last[:2]) < STILL
        glide = self.glide
        glides = glide is not None and glide.steps > 0
        # A glide goes to the part's own middle. The policy's rows tremble by a millimetre, and a goal
        # that moves with them is never reached: the jaws would stay open.
        aside = (0.0, 0.0) if glide is None else (goal[0] - want[0], goal[1] - want[1])
        if self._down:
            self._height -= DOWN_STEP if glide is None else math.inf
            foot, bottom = middle - half, middle
            if half < FLAT_HALF:
                foot = 0.0 if foot < ON_DESK else foot
                bottom = foot + FLAT_GRIP
            low = self._low > 0 or self._height < bottom
            self._low += low
            self._answer = max(0, self._answer - 1) if low else ANSWER_STEPS
            # The time at the bottom starts when the glide down ends, and only once: the policy's
            # height trembles, and each new glide would hold the jaws open again.
            if glide is not None and (self._low == 1 or (glides and self._low == 2)):
                self._low, self._answer = 1, ANSWER_STEPS
            self.busy = self._answer > 0 or last[2] - pick[2] > SINKS
            if low:  # at the bottom, and after the grip's time back to the policy's height
                back = DOWN_STEP * max(0, self._low - GRIP_STEPS)
                self._height = min(max(want[2], bottom), bottom + back)
            floor = foot + COMMAND_FLOOR
            self._least = max(floor, bottom + self.z)
            z = max(floor, self._height + self.z) - want[2]
            return self.x + aside[0], self.y + aside[1], z
        self._height = middle + half + WAIT_ABOVE
        there = still and not self.asked and math.dist(pick[:2], goal) < IN_PLACE
        rests, waits = abs(last[2] - pick[2]) < SINKS, want[2] < self._height
        if glide is not None:
            falls = glide.speed[2] < -SINKS and want[2] < self._height + GLIDE_FROM
            waits = waits or falls or self._waited > 0
            there, still = there and not glides, still and not glides
            # it comes in slowly, and its height is read then
            rests = abs(last[2] - pick[2]) < STILL
        self._answer = ANSWER_STEPS if glides else self._answer - (self._answer > 0)
        # ``pick_snap`` brings the command over the part first, a few mm a step. A glide goes there by
        # itself, and takes its trims only there.
        base = want if glide is None else goal
        over_it = math.dist(want[:2], goal) < IN_PLACE if glide is None else waits
        if still and over_it and not there and not self._answer and not self.asked:
            x, y = self.x + base[0] - pick[0], self.y + base[1] - pick[1]
            over = max(1.0, math.hypot(x, y) / LIMIT)
            self.counts["trim_limited"] += over > 1.0
            self.x, self.y, self._answer = x / over, y / over, ANSWER_STEPS
        if not waits:
            return self.x, self.y, 0.0
        self.counts["trim_waits"] += self._waited == 0
        self._waited += not glides or self._waited == 0
        self._down = (there and rests and self._waited > 1) or self._waited > WAIT_STEPS
        self.counts["trim_timeouts"] += self._down and not there
        self.busy = True
        if self._down and rests:  # it stands, and this high
            self.z = max(-LIMIT_Z, min(LIMIT_Z, self._height - pick[2]))
        if self._down:
            left = [1e3 * (p - g) for p, g in zip(pick, goal)]
            named = zip("xyz", (1e3 * self.x, 1e3 * self.y, 1e3 * self.z))
            row = {**dict(named), "left_x": left[0], "left_y": left[1]}
            self.descents.append({k: round(v, 1) for k, v in row.items()} | {"steps": self._waited})
        return self.x + aside[0], self.y + aside[1], self._height + self.z - want[2]


OFF_HIGH, OFF_LOW = (0.090, 0.003), (0.060, 0.016)
"""(height over the desk, offset), m: what the simulated arm needs outward to stand where the first arm
stood: 3 mm outside in the air, and 5 to 9 mm outside at 15 to 25 mm height. It is more than that near
the desk, for the simulated hand comes down 4 to 6 mm on the inner side and follows a change slowly.
Between the two heights the offset grows in a straight line."""
OFF_SIDE, OFF_UP = 0.0007, 0.003


def stand_off(pick, scale: float = 1.0) -> tuple[float, float, float]:
    """``arm_error``: how far an arm like the first one stands beside its command ``pick`` (m, its z
    over the desk): outward from its base, a little to the side, and up. Pure."""
    x, y, z = (float(v) for v in pick)
    (high, far), (low, near) = OFF_HIGH, OFF_LOW
    share = min(1.0, max(0.0, (high - z) / (high - low)))
    out, reach = far + share * (near - far), math.hypot(x, y) or 1.0
    return (
        scale * (out * x + OFF_SIDE * y) / reach,
        scale * (out * y - OFF_SIDE * x) / reach,
        scale * OFF_UP,
    )
