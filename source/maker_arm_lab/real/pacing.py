"""The loop's clock on a rig (MS5 design sections 4.3 and 8): pace the steps at the control
rate and classify every tick for the watchdogs and the twin gate's bars.

A tick is one loop step, from the end of the previous step's wait to the end of this one's.
With nothing late it lasts one period. A step whose work overruns the period does not sleep,
and the next deadline restarts one period after it, so a late tick is never followed by a
short one. Its row goes out at its end, though, and the next step's row some ms into the next
tick: ``RowGrid`` keeps the two a period apart in the plan, and ``Pacer.pause`` lets the loop
wait out that period. Ticks carry three tags: whether a
perception call ran, whether the rig planned a leg (both are counted apart and have their own
cap) and the server's time in the policy call, which tells forward ticks from queue pops.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from maker_arm_lab.real.latency import percentile

CONTROL_HZ = 30.0
TICK_CAP_S = 0.100
"""MS5 design section 8: a tick without a perception call over this holds the arm."""
PERCEPTION_TICK_CAP_S = 2.0
"""A tick with a perception call over this holds the arm. The MS5 design (section 8) set 1 s. A
``parts`` call takes 0.3 s on an RTX 5090 and 1.1 to 1.6 s on the Jetson Thor, and the arm holds
its last row meanwhile."""
PLAN_TICK_CAP_S = 2.0
"""A tick in which the rig plans a leg holds the arm over this, as a look's does: the leg before it
has ended or the policy has just been cut off, so the arm stands on its last row meanwhile. The
planner tries one heading after the other, and a hand-off that needs many took 704 ms in a
rehearsal on the Jetson Thor (2027-01-01), which ended the run at the plain tick's 100 ms."""
FORWARD_MS = 2.0
"""A policy call over this many ms ran a forward; a queue pop takes microseconds."""
LATE_SLACK_S = 0.002
"""A wake-up this far past the deadline is sleep overshoot, not a late tick."""
GRID_TOLERANCE = 0.25
"""Of a period: a row pushed this long after the row before it was due starts a new grid."""
GRID_CREEP = 0.03
"""Of a period: how far a row's due time leaves the grid towards its own push, at most."""
GRID_GAIN = 0.1
"""The share of a push's distance from the grid that its row takes up. Run 9 of the real arm showed
why it is not the whole distance: the pushes were off by 2 ms at the median and 10 ms at p95, so
with the creep alone over half of the rows sat at the creep's end, 2 ms before or after the grid."""


@dataclass(frozen=True)
class Tick:
    duration_s: float
    perception: bool
    policy_ms: float | None
    planned: bool = False


class Pacer:
    def __init__(
        self, period_s: float, clock: Callable[[], float] = time.monotonic, sleep=time.sleep
    ):
        self.period, self.clock, self.sleep = float(period_s), clock, sleep
        self.mark = clock()
        self.deadline = self.mark + self.period

    def wait(self) -> float:
        """Sleep to the deadline, or not at all when it passed; return the tick's duration."""
        now = self.clock()
        if now < self.deadline:
            self.sleep(self.deadline - now)
            now = self.clock()
        duration = now - self.mark
        on_time = now <= self.deadline + LATE_SLACK_S
        self.deadline = (self.deadline if on_time else now) + self.period
        self.mark = now
        return duration

    def restart(self) -> None:
        """Start a new tick now, one period to its deadline: a pause is no tick's work."""
        self.mark = self.clock()
        self.deadline = self.mark + self.period

    def late(self) -> bool:
        """Whether this tick's work is past its deadline already: its ``wait`` will not sleep."""
        return self.clock() > self.deadline + LATE_SLACK_S

    def pause(self, until: float) -> None:
        """Sleep to ``until`` on this pacer's clock and start a new tick there."""
        now = self.clock()
        if now < until:
            self.sleep(until - now)
        self.restart()


class RowGrid:
    """The due times of the rows that go out, on one grid.

    A row that is due one period after its own push repeats every unevenness of the loop's
    pushes in the plan: the time from the observation to the push differs from step to step by
    some ms, and the arm is asked for a row's way in a period that is as much shorter or
    longer. On the grid a row is due one period after the row before it. The grid follows the
    loop slowly: a row takes up ``gain`` of its own push's distance from the grid, and never more
    than ``creep`` of a period. So a steady offset is taken up within some tens of rows, and the
    scatter of single pushes reaches the due times at a tenth of its size.

    A row pushed more than ``tolerance`` of a period after the row before it was due starts a
    new grid, one period after its push: the arm stood, or the loop fell behind. A row pushed
    early never does, so two rows are never due closer than a period less the creep."""

    def __init__(self, period_s: float, tolerance=GRID_TOLERANCE, creep=GRID_CREEP, gain=GRID_GAIN):
        self.period = float(period_s)
        self.tolerance, self.creep = tolerance * self.period, creep * self.period
        self.gain = float(gain)
        self.last: float | None = None

    def due(self, now: float) -> float:
        """The due time of the row that is pushed at ``now``, on the clock of ``now``."""
        due = now + self.period
        if self.last is not None:
            off = now - self.last  # a push on the grid comes when the row before it is due
            if off <= self.tolerance:
                due = self.last + self.period + max(-self.creep, min(self.creep, self.gain * off))
        self.last = due
        return due


class TickLog:
    """Every tick of a run, with the tags noted during it."""

    def __init__(self):
        self.ticks: list[Tick] = []
        self._perception = self._planned = False
        self._policy_ms: float | None = None

    def note_perception(self) -> None:
        self._perception = True

    def note_plan(self) -> None:
        self._planned = True

    def note_policy(self, policy_ms: float | None) -> None:
        self._policy_ms = policy_ms

    def close(self, duration_s: float) -> Tick:
        tick = Tick(float(duration_s), self._perception, self._policy_ms, self._planned)
        self.ticks.append(tick)
        self._perception, self._policy_ms, self._planned = False, None, False
        return tick


def _forwarded(tick: Tick) -> bool:
    return tick.policy_ms is not None and tick.policy_ms > FORWARD_MS


def over_cap(tick: Tick, forward_s: float = 0.0) -> str | None:
    """None, or why the tick holds the arm. ``forward_s`` is what the policy's own forward may add
    to either cap on a tick that ran one: 0 for a policy whose forward fits in them."""
    forward = forward_s > 0.0 and _forwarded(tick)
    what, cap = "tick", TICK_CAP_S
    if tick.planned:
        what, cap = "plan tick", PLAN_TICK_CAP_S
    if tick.perception:
        what, cap = "perception tick", PERCEPTION_TICK_CAP_S
    cap += forward_s * forward
    if tick.duration_s <= cap:
        return None
    kind = ("forward " if forward else "") + what
    return f"{kind} of {1e3 * tick.duration_s:.0f} ms over {1e3 * cap:.0f} ms"


def _block(ms: Sequence[float]) -> dict:
    if not ms:
        return {"n": 0, "p50": None, "p99": None, "max": None}
    return {
        "n": len(ms),
        "p50": round(percentile(ms, 50), 1),
        "p99": round(percentile(ms, 99), 1),
        "max": round(max(ms), 1),
    }


def tick_summary(ticks: Sequence[Tick]) -> dict:
    """The twin gate's tick read (MS5 design P5): plain ticks (no perception call and no plan of the
    rig's), perception ticks, plan ticks, and among the plain ones the forward ticks, each p50, p99
    and max in ms."""
    still = [t for t in ticks if not (t.perception or t.planned)]
    plain = [1e3 * t.duration_s for t in still]
    seen = [1e3 * t.duration_s for t in ticks if t.perception]
    planned = [1e3 * t.duration_s for t in ticks if t.planned and not t.perception]
    forward = [1e3 * t.duration_s for t in still if _forwarded(t)]
    return {
        "plain_ms": _block(plain),
        "perception_ms": _block(seen),
        "plan_ms": _block(planned),
        "forward_ms": _block(forward),
        "plain_over_100ms": sum(ms > 1e3 * TICK_CAP_S for ms in plain),
    }


class TimedPolicy:
    """A policy client whose every step tags the tick with the server's policy time. A step
    that raises (a timeout, a server error) holds the arm through ``trip(reason, detail)``.
    With a ``record`` (``real.loop_record.LoopRecord``) every step that comes back is one of
    its rows: when the call ran, and how many calls old the observation behind its action is,
    where the server says so. Every other attribute is the client's."""

    def __init__(self, policy, ticks: TickLog, trip, record=None):
        self._policy, self._ticks, self._trip, self._record = policy, ticks, trip, record

    def __getattr__(self, name):
        return getattr(self._policy, name)

    def step(self, *args, **kwargs):
        start = time.monotonic_ns()
        try:
            action = self._policy.step(*args, **kwargs)
        except Exception as err:
            self._trip("policy", f"{type(err).__name__}: {err}")
            raise
        policy_ms = getattr(self._policy, "last_policy_ms", None)
        self._ticks.note_policy(policy_ms)
        if self._record is not None:
            calls = getattr(self._policy, "last_obs_calls", None)  # per row; the rig has one
            self._record.called(
                start, time.monotonic_ns(), policy_ms, None if calls is None else calls[0]
            )
        return action


ROW_ACCEL_MAX = (5.0, 5.0, 5.0, 5.0, 5.0, 15.0)
"""rad/s2 of J1 to J6 between the rows that go out. In the rig's first good pick and place no joint of
J1 to J5 asked for more than 4.3; a policy that missed its grip asked for 38 and shook the shelf."""


def eased(x, v, target, dt: float, accel=ROW_ACCEL_MAX) -> tuple[np.ndarray, np.ndarray]:
    """The row to send, and its speed, one step of ``dt`` after the row ``x`` that moved at ``v``:
    ``target``, unless that asks a joint for more than ``accel``. All joints then share one time
    law, which can always stop at ``target``. Pure."""
    accel = np.asarray(accel, dtype=np.float64)
    way = np.asarray(target, dtype=np.float64) - x
    far = (np.abs(way) / accel).max()
    if far > 0.0:
        way = way * min(1.0 / dt, dt * (math.sqrt(0.25 + 2.0 * far / dt**2) - 0.5) / far)
    turn = way - v
    hard = (np.abs(turn) / accel).max()
    v = v + turn * (min(1.0, dt / hard) if hard > 0.0 else 1.0)
    return x + v * dt, v
