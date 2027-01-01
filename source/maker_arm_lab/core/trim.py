"""The tip over the part before the hand goes down: ``snap_measured``.

``pick_snap`` puts the COMMANDED pick point on the part. A real arm stands beside its command. In run 7
of the first arm (2026-12-31) the command was on the brick to 0.0 mm at each of five failed closes, and
the tip was 5 to 9 mm beside it at 25 mm height, where each finger has 4 mm of room. One finger came
down on top of the brick every time. The simulated arm is 0.4 mm off there.

``Trim`` keeps the hand ``WAIT_ABOVE`` over the part's top. Once the tip stands still it adds what is
left between the command and the MEASURED pick point (the joint angles that the arm reports) to the
command, and looks again when the arm answered. An arm that is asked while it still moves would be
corrected too far. With the tip over the part's middle, or after ``WAIT_STEPS``, the hand goes down to
the middle of the part's height. It stays there for ``GRIP_STEPS`` at most, for a policy that saw the
hand wait asks for less depth, and a grip on the upper edge slips. It goes no lower, whatever the policy
asks for: in run 8 the tips came to 0.5 mm over the shelf by the numbers, and the height is known to
1 mm. The jaws stay open until the hand is down (``busy``). On the way down the trim is frozen, so
a finger that touches something does not wind it up, and it leaves over ``FADE_STEPS`` when a part is
held or the hand goes away.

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
OVER_DESK = 0.0035
"""m over what the part stands on: the pick point goes no lower for a flat part's middle. The jaw tips
reach 2.1 mm under it."""
COMMAND_FLOOR = -0.001
"""m over what the part stands on: the trim takes the COMMAND no lower. The tips of an arm that follows
it fully are then 3 mm in the desk, and 5 mm in a desk that stands 2 mm higher than the rig says. The
first arm pressed with 8 N where its command was 10 mm under a finger on a brick, so that is 4 N. The
loop holds the arm at 15 N (``torque.FORCE_CAP_N``); the daemon of maker-arm-rs has no such stop."""
GRIP_STEPS = 20
"""The steps at the bottom that a close and the hold detector get."""
FADE_STEPS = 8
COUNTS = ("trim_waits", "trim_timeouts", "trim_limited")
"""In the payload's ``perception`` block: the descents that waited over the part, the waits that ran
out, and the trims cut to their limit."""


class Trim:
    """One env's trim. ``counts`` hears of waits, of those that ran out and of trims cut to the limit."""

    def __init__(self, counts: Counter):
        self.counts = counts
        self.descents: list[dict] = []
        """Per wait its end: the trim and what was left in xy (mm), and the steps it took."""
        self.x = self.y = self.z = 0.0
        self.busy = False  # the hand waits or still goes down: no time to close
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
        self.busy = False
        if live:
            self._shift = self._live([float(v) for v in want], [float(v) for v in pick], row)
            return self._shift
        if self._last is not None:
            self._leave = FADE_STEPS
            self._new_descent()
            self.x = self.y = self.z = 0.0
        if self._leave:
            share, self._leave = (self._leave - 1) / self._leave, self._leave - 1
            self._shift = tuple(v * share for v in self._shift)
        x, y, z = self._shift
        if float(want[2]) > self._least + WAIT_ABOVE:  # the hand left the part's place
            self._least = -math.inf
        return x, y, max(z, self._least - float(want[2]))

    def _live(self, want, pick, row) -> tuple[float, float, float]:
        goal, middle, half = (float(row[0]), float(row[1])), float(row[2]), float(row[6])
        last, self._last = self._last or (math.inf, math.inf, pick[2]), pick
        still = math.dist(pick[:2], last[:2]) < STILL
        if self._down:
            self._height -= DOWN_STEP
            bottom = max(middle, middle - half + OVER_DESK)
            low = self._low > 0 or self._height < bottom
            self._low += low
            self._answer = max(0, self._answer - 1) if low else ANSWER_STEPS
            self.busy = self._answer > 0 or last[2] - pick[2] > SINKS
            if low:  # at the bottom, and after the grip's time back to the policy's height
                back = DOWN_STEP * max(0, self._low - GRIP_STEPS)
                self._height = min(max(want[2], bottom), bottom + back)
            floor = middle - half + COMMAND_FLOOR
            self._least = max(floor, bottom + self.z)
            return self.x, self.y, max(floor, self._height + self.z) - want[2]
        self._height = middle + half + WAIT_ABOVE
        there = still and math.dist(pick[:2], goal) < IN_PLACE
        rests, waits = abs(last[2] - pick[2]) < SINKS, want[2] < self._height
        self._answer -= self._answer > 0
        # ``pick_snap`` brings the command over the part first, a few mm a step.
        if still and not there and not self._answer and math.dist(want[:2], goal) < IN_PLACE:
            x, y = self.x + want[0] - pick[0], self.y + want[1] - pick[1]
            over = max(1.0, math.hypot(x, y) / LIMIT)
            self.counts["trim_limited"] += over > 1.0
            self.x, self.y, self._answer = x / over, y / over, ANSWER_STEPS
        if not waits:
            return self.x, self.y, 0.0
        self.counts["trim_waits"] += self._waited == 0
        self._waited += 1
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
        return self.x, self.y, self._height + self.z - want[2]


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
