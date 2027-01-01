"""The arm backends over ``maker_arm_rs`` (MS5 design sections 4.3 and 8).

``DaemonArm`` is the real arm's: a client of the serve daemon of maker-arm-rs, which holds the
bus, the arm's calibrated profile and the ``Tracking`` controller. The lab opens no bus there
(``docs/ms5-foundations.md``, 7.1). ``SdkArm`` runs the same controller in this process, on the
SDK's simulator.

``SdkArm`` owns one ``maker_arm_rs.Arm``: it connects over SocketCAN (or to the SDK's own
simulator), enables, and starts the ``Tracking`` controller in the SDK's 200 Hz loop, at
SCHED_FIFO and pinned when ``rt`` is given. The env pushes one row a control step (six joint
targets and the gripper motor angle), due ahead on the loop clock; the controller
interpolates to it and then holds it. ``Arm`` is unsendable: build and use it on one thread.

Only ``Tracking`` runs through ``Arm``, the contact-aware rung A of the tracking design: the
SDK refuses rung F, and B0 and B1 are bench rungs that need a Python command every tick. The
gripper motor angle maps to the jaw opening through ``core.profile.gripper_angle``'s
provisional linear map and its inverse ``jaw_fraction`` until A1 measures the transmission. The
daemon converts the angle itself, so a ``DaemonArm``'s jaw is the position of one jaw in m.

The contact residual is what the arm's model does not explain: ``Dynamics.inverse`` at the
measured joint state and the reference acceleration, minus the motors' torque reports. Under
a push f at the pick point it is J^T f, the constraint torque the simulator's
``arm_torques`` gives (MS7d design, L6 and L7).
"""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass

import maker_arm_rs
import numpy as np
import torch

from maker_arm_lab.core import profile as _profile
from maker_arm_lab.robots.frames import ARM_JOINT_NAMES, GRIPPER_OPEN_POS, PICK_OFFSET_MEASURED

FIRST_TICK_TIMEOUT_S = 5.0
LINK_STALE_S = 0.2
"""A daemon whose last reply is older than this no longer answers (``DaemonClient.now``)."""
JAW_KNEE = 0.9
"""``arm_jaw``'s share of the arm's own jaw travel that keeps its metres. On an arm that opens to
40 mm a jaw this is a gap of 72 mm, over the 69 mm to which the teacher opens for the widest part
(``grasp.landing_half_gap`` at ``parts.MAX_GRASP_WIDTH``)."""
START_TEMP_C = 50.0
STOP_TEMP_C = 55.0
"""C, the hottest winding: a ``DaemonArm`` does not start at the first or over it, and reads as
"hot" from the second on. The printed housing softens at 57 C. Between `serve` and its peak an
episode of 84 to 113 s under torque warmed the hottest motor by 5 to 7 C (2027-01-01)."""


@dataclass(frozen=True)
class ArmReading:
    t: float  # s, the SDK loop clock (since connect)
    q: tuple[float, ...]  # (6,) rad, URDF joint coordinates
    dq: tuple[float, ...]  # (6,) rad/s
    tau: tuple[float, ...]  # (6,) N m, the motors' torque reports
    gripper: float  # rad, the gripper motor's angle; m, one jaw, with the arm's ``jaw_in_m``
    state: str  # "enabled" while the loop runs the controller
    alive: bool  # the SDK loop thread still ticks, or the daemon still answers
    fault: str | None


def jaw_fraction(
    profile: dict, angle: float, gripper_map: tuple[float, float] | None = None
) -> float:
    """The jaw opening fraction of gripper motor angle ``angle``, clipped to [0, 1].

    Without ``gripper_map`` it inverts ``core.profile.gripper_angle``'s provisional linear
    map (INITIAL: the gripper map script replaces it). With ``gripper_map = (a, b)``, the
    caliper line ``gap = a * angle + b`` (m, the full gap between the jaws), the fraction is
    the gap over the gap at the open limit (``core.profile.gripper_open_limit``) put through
    the same line. ValueError if that gap is not positive."""
    closed, opened = _profile.gripper_closed_limit(profile), _profile.gripper_open_limit(profile)
    if gripper_map is None:
        return min(1.0, max(0.0, (float(angle) - closed) / (opened - closed)))
    a, b = float(gripper_map[0]), float(gripper_map[1])
    full = a * opened + b
    if not full > 0.0:
        raise ValueError(f"the gripper map gives a gap of {full} m at the open limit {opened} rad")
    return min(1.0, max(0.0, (a * float(angle) + b) / full))


def gripper_angle_of(
    profile: dict, fraction: float, gripper_map: tuple[float, float] | None = None
) -> float:
    """The gripper motor angle that commands jaw opening ``fraction`` (clipped to [0, 1]): the
    inverse of ``jaw_fraction``. Without ``gripper_map`` it is ``core.profile.gripper_angle``.
    With ``(a, b)``, ``angle = (fraction * full_gap - b) / a``, ``full_gap`` the gap at the
    open limit, clamped to the gripper's soft limits. ValueError if the map is flat (a = 0)
    or gives no positive gap at the open limit."""
    f = min(1.0, max(0.0, float(fraction)))
    if gripper_map is None:
        return _profile.gripper_angle(profile, f)
    g = profile["joints"][_profile.GRIPPER_INDEX]
    lo, hi = float(g["q_lo"]), float(g["q_hi"])
    a, b = float(gripper_map[0]), float(gripper_map[1])
    full = a * _profile.gripper_open_limit(profile) + b
    if a == 0.0 or not full > 0.0:
        raise ValueError(f"the gripper map ({a}, {b}) cannot be inverted to a command")
    return min(hi, max(lo, (f * full - b) / a))


def arm_jaw(jaw: float, arm_open: float) -> float:
    """m: the position to command of one jaw of an arm whose jaws open to ``arm_open``, for the
    position ``jaw`` in the URDF's travel (0 to ``GRIPPER_OPEN_POS``), which a policy commands.

    The real jaws open less far than the URDF's. Up to ``JAW_KNEE`` of ``arm_open`` a metre stays
    a metre, so the gap over a part is the one the policy and the hold detector mean. Past it the
    rest of the URDF's travel shrinks into the rest of the arm's, so fully open stays fully open:
    the loop waits for ``loop.SELECT_OPEN_FRACTION`` of the URDF's travel after each release."""
    knee = JAW_KNEE * arm_open
    if jaw <= knee:
        return jaw
    return knee + (jaw - knee) * (arm_open - knee) / (GRIPPER_OPEN_POS - knee)


def urdf_jaw(jaw: float, arm_open: float) -> float:
    """m: the inverse of ``arm_jaw``, clipped to the URDF's travel: what the loop reads for a
    measured position ``jaw``."""
    knee = JAW_KNEE * arm_open
    if jaw > knee:
        jaw = knee + (jaw - knee) * (GRIPPER_OPEN_POS - knee) / (arm_open - knee)
    return min(GRIPPER_OPEN_POS, max(0.0, jaw))


def pick_point(ik, q) -> np.ndarray:
    """(3,) the FK pick point, ``grasp_center`` plus ``PICK_OFFSET_MEASURED`` in its frame."""
    pos, rot = ik.fk(torch.as_tensor(np.asarray(q, dtype=np.float64)))
    return pos.numpy() + rot.numpy() @ np.asarray(PICK_OFFSET_MEASURED)


def pick_jacobian(ik, q, eps: float = 1e-6) -> np.ndarray:
    """(3, 6) translational Jacobian of the FK pick point, central differences."""
    q = np.asarray(q, dtype=np.float64)
    cols = []
    for j in range(6):
        step = np.zeros(6)
        step[j] = eps
        cols.append((pick_point(ik, q + step) - pick_point(ik, q - step)) / (2.0 * eps))
    return np.stack(cols, axis=1)


def reference_acceleration(targets: Sequence[Sequence[float]], dt: float) -> tuple[float, ...]:
    """The second difference of the last three commanded arm targets over ``dt``; zeros with
    fewer than three."""
    if len(targets) < 3:
        return (0.0,) * 6
    a, b, c = (np.asarray(t, dtype=np.float64) for t in list(targets)[-3:])
    return tuple(float(v) for v in (c - 2.0 * b + a) / (dt * dt))


def contact_residual(dynamics, q, dq, ddq, tau) -> tuple[float, ...]:
    """(6,) N m: ``dynamics.inverse(q, dq, ddq)`` minus the measured torque ``tau``."""
    model = dynamics.inverse(list(map(float, q)), list(map(float, dq)), list(map(float, ddq)))
    return tuple(float(m) - float(t) for m, t in zip(model, tau))


def _reading(snap: dict | None) -> ArmReading | None:
    if snap is None:
        return None
    return ArmReading(
        t=float(snap["t"]),
        q=tuple(float(v) for v in snap["positions"][:6]),
        dq=tuple(float(v) for v in snap["velocities"][:6]),
        tau=tuple(float(v) for v in snap["torques"][:6]),
        gripper=float(snap["positions"][6]),
        state=str(snap["state"]),
        alive=bool(snap["loop_alive"]),
        fault=snap["fault"],
    )


class SdkArm:
    """One arm session: ``start`` enables and starts tracking, then ``push`` one row a step."""

    controller = "tracking"
    jaw_in_m = False
    """The row's seventh entry and ``ArmReading.gripper`` are the gripper motor's angle."""
    release_command: str | None = None
    """None: ``stop`` disables the motors. Else the operator's command that does."""

    def __init__(
        self,
        arm,
        dynamics,
        profile: dict | None = None,
        params: dict | None = None,
        rt=None,
        residual: dict | None = None,
    ):
        """``residual`` is the SDK's learned residual dict (``models.residual.export``), None
        for none."""
        self.arm = arm
        self.profile = profile if profile is not None else maker_arm_rs.profile()
        self.tracking = maker_arm_rs.Tracking(
            dynamics, params=params, profile=self.profile, residual=residual
        )
        self.rt = None if rt is None else (int(rt[0]), int(rt[1]))

    @classmethod
    def connect(cls, interface: str, dynamics, profile: dict | None = None, **kwargs) -> SdkArm:
        """``interface`` "sim" is the SDK's built-in simulator, anything else a SocketCAN
        interface such as "can0" or "vcan0". ``profile`` (a reduced ``maker_arm_rs.profile()``,
        ``real.rig.reduced_profile``) reaches both the arm and the ``Tracking`` controller; the
        SDK refuses one that loosens a limit with ValueError before it connects."""
        if interface == "sim":
            arm = maker_arm_rs.Arm.sim(profile)
        else:
            arm = maker_arm_rs.Arm.socketcan(interface, profile)
        return cls(arm, dynamics, profile=profile, **kwargs)

    def start(self) -> ArmReading:
        """Enable, start tracking and wait for the loop's first snapshot.

        If ``start_tracking`` raises after ``enable`` succeeds, the session is left enabled
        with no loop running it; the caller must still call ``stop()`` to disable the motors.
        """
        self.arm.enable()
        self.arm.start_tracking(self.tracking, rt=self.rt)
        deadline = time.monotonic() + FIRST_TICK_TIMEOUT_S
        while time.monotonic() < deadline:
            reading = self.read()
            if reading is not None:
                return reading
            time.sleep(0.005)
        raise RuntimeError(f"no snapshot within {FIRST_TICK_TIMEOUT_S} s of start_tracking")

    def read(self) -> ArmReading | None:
        return _reading(self.arm.snapshot())

    def now(self) -> float | None:
        """The loop clock, None once the loop has not ticked for 0.2 s."""
        return self.tracking.now()

    def push(self, due: float, dt: float, row: Sequence[float]) -> None:
        self.tracking.push(float(due), float(dt), [[float(v) for v in row]])

    def push_rows(self, t0: float, dt: float, rows: Sequence[Sequence[float]]) -> None:
        """Rows k of ``rows`` (six joints and the gripper motor angle) due at ``t0 + k dt``."""
        self.tracking.push(float(t0), float(dt), [[float(v) for v in row] for row in rows])

    def telemetry(self) -> dict | None:
        return self.tracking.telemetry()

    def drain(self) -> tuple[dict | None, dict]:
        """Every tick since the last drain: the loop's columns (``Arm.drain``, None with no
        loop) and the controller's (``Tracking.drain``). Join them on ``t`` and ``tick_t``."""
        return self.arm.drain(), self.tracking.drain()

    def hold(self) -> None:
        """Swap in the SDK's hold at the current pose (torque stays on).

        Ends this session's use of ``self.tracking``: from the loop's next tick, ``push``
        raises RuntimeError and ``now`` returns None. There is no resuming this ``Tracking``
        short of ``stop()`` and a fresh session.
        """
        self.arm.hold_now()

    def stop(self) -> None:
        """Disable every motor: the arm goes limp."""
        self.arm.stop()


STREAM_LEAD_S = 0.04
"""The SDK's client reads the plan 20 ms ahead, every 10 ms. A caller that sends each row one period
ahead lets that read run past the last row: the arm then stood still at every row and caught up, 15
times a second (the rig's run of 2026-12-31). The other 10 ms are for a row that comes late."""


class DaemonArm:
    """The arm behind a ``maker-arm-cli serve`` daemon (``maker_arm_rs.DaemonClient``), with
    ``SdkArm``'s surface. The daemon speaks URDF joint coordinates: its profile holds the arm's
    joint signs, zeros, limits and caps (``maker-arm-cli export --calibration``).

    This client only sends targets. It never enables and never releases the motors, so ``hold``
    and ``stop`` both leave the arm held at the last row, and so does a crash of this process.
    The operator releases it with ``release_command``."""

    controller = "daemon"
    jaw_in_m = True
    """The row's seventh entry and ``ArmReading.gripper`` are the position of one jaw, 0 closed."""
    lead_s = STREAM_LEAD_S
    """How far behind its due time a pushed row is played (``push_rows``), for the loop record."""

    def __init__(self, client, release_command: str = "maker-arm-cli release"):
        self.client = client
        self.release_command = release_command
        self.hottest = math.nan  # C, the hottest motor over every read

    @classmethod
    def connect(cls, interface: str, socket: str | None = None) -> DaemonArm:
        """The daemon of ``interface`` at its default socket, or the one at ``socket``.
        RuntimeError if none answers there, or another client commands it."""
        where = f"--socket {socket}" if socket else f"--interface {interface}"
        client = maker_arm_rs.DaemonClient(interface, socket=socket)
        return cls(client, f"maker-arm-cli release {where}")

    def start(self) -> ArmReading:
        """Take the arm at the pose it is in. RuntimeError, with no command sent, unless the
        daemon holds the arm and its hottest motor is under ``START_TEMP_C``."""
        snap = self.client.snapshot()
        if snap["mode"] != "holding":
            raise RuntimeError(f"the daemon is {snap['mode']} (fault {snap['fault']}), not holding")
        name, hot = _hottest(snap["temperatures"])
        if not hot < START_TEMP_C:
            raise RuntimeError(f"{name} is at {hot:.1f} C; start under {START_TEMP_C:.0f} C")
        self.client.activate()
        return self.read()

    def read(self) -> ArmReading:
        """The daemon's last reply. ``state`` is "enabled" while the daemon follows this client
        and every motor is under ``STOP_TEMP_C``, "hot" over it, and else the daemon's mode."""
        snap = self.client.snapshot()
        name, hot = _hottest(snap["temperatures"])
        self.hottest = float(np.fmax(self.hottest, hot))
        state, fault = snap["mode"], snap["error"]
        if fault is None and snap["fault"]:
            fault = f"{snap['fault']}"
        if snap["following"] and fault is None:
            state = "enabled"
            if not hot < STOP_TEMP_C:
                state, fault = "hot", f"{name} at {hot:.1f} C, limit {STOP_TEMP_C:.0f} C"
        return ArmReading(
            t=float(snap["t"]),
            q=tuple(float(v) for v in snap["positions"][:6]),
            dq=tuple(float(v) for v in snap["velocities"][:6]),
            tau=tuple(float(v) for v in snap["torques"][:6]),
            gripper=float(snap["positions"][6]),
            state=state,
            alive=snap["age"] <= LINK_STALE_S,
            fault=fault,
        )

    def now(self) -> float | None:
        """The daemon's loop clock, None once it has not answered for ``LINK_STALE_S``."""
        return self.client.now()

    def push(self, due: float, dt: float, row: Sequence[float]) -> None:
        self.push_rows(due, dt, [row])

    def push_rows(self, t0: float, dt: float, rows: Sequence[Sequence[float]]) -> None:
        """Rows k of ``rows`` (six joints and one jaw in m) due at ``t0 + k dt``, all of them
        ``STREAM_LEAD_S`` later. RuntimeError with the reason once the daemon stopped following."""
        t0 = float(t0) + STREAM_LEAD_S
        self.client.push(t0, float(dt), [[float(v) for v in row] for row in rows])

    def telemetry(self) -> dict:
        """The daemon's counters since its start and this client's: ``clamped`` (commands cut to
        the profile's limits), ``refused``, ``slowed`` (commands that the client's speed limit
        kept short of the plan), the daemon's ``digest`` and the hottest motor so far, C."""
        snap = self.client.snapshot()
        out = {k: snap[k] for k in ("digest", "clamped", "refused", "slowed", "error")}
        return {**out, "hottest_c": self.hottest}

    def hold(self) -> None:
        """End the stream: the daemon holds the last row it got. There is no resuming short of a
        new ``start``."""
        self.client.deactivate()

    def stop(self) -> None:
        """As ``hold``: the motors stay on."""
        self.client.deactivate()


def _hottest(temperatures: Sequence[float]) -> tuple[str, float]:
    """The hottest motor that answers and its temperature, C; NaN with none."""
    names = (*ARM_JOINT_NAMES, "the gripper")
    known = [(float(t), n) for t, n in zip(temperatures, names) if not math.isnan(t)]
    return max(known)[::-1] if known else ("every motor", math.nan)


HOLD_STALE_S = 0.2
"""The motors' CAN_TIMEOUT: a loop whose tick has not changed for this long no longer runs."""


class SdkHoldArm:
    """One arm session under the SDK's hold controller (``Arm.start_hold``): the arm holds the
    pose it had at ``start`` on the profile's PD gains, with no model, no feed-forward and no
    ``Tracking``. ``real_session``'s surface (``read``, ``now``, ``telemetry``, ``drain``,
    ``hold``, ``stop``); ``push_rows`` raises, since this controller takes no target. Under the
    reduced caps a PD hold sags by G / kp, which is what a session with no trusted model
    gets (ruling R32: the model's joint frame is not yet the arm's)."""

    controller = "hold"

    def __init__(self, arm, profile: dict | None = None, rt=None):
        self.arm = arm
        self.profile = profile if profile is not None else maker_arm_rs.profile()
        self.rt = None if rt is None else (int(rt[0]), int(rt[1]))
        self._tick = None
        self._tick_mono = 0.0

    @classmethod
    def connect(cls, interface: str, profile: dict | None = None, rt=None) -> SdkHoldArm:
        """As ``SdkArm.connect``, with no controller to build."""
        if interface == "sim":
            arm = maker_arm_rs.Arm.sim(profile)
        else:
            arm = maker_arm_rs.Arm.socketcan(interface, profile)
        return cls(arm, profile=profile, rt=rt)

    def start(self) -> ArmReading:
        """Enable, start the hold loop and wait for its first snapshot; as ``SdkArm.start``,
        a failure after ``enable`` leaves the motors to the caller's ``stop()``."""
        self.arm.enable()
        self.arm.start_hold(rt=self.rt)
        deadline = time.monotonic() + FIRST_TICK_TIMEOUT_S
        while time.monotonic() < deadline:
            reading = self.read()
            if reading is not None:
                return reading
            time.sleep(0.005)
        raise RuntimeError(f"no snapshot within {FIRST_TICK_TIMEOUT_S} s of start_hold")

    def read(self) -> ArmReading | None:
        return _reading(self.arm.snapshot())

    def now(self) -> float | None:
        """The loop clock as ``Tracking.now`` reads it: the last tick's ``t`` plus the wall
        time since that tick changed. None before the first tick, and None once the tick has
        not changed for ``HOLD_STALE_S``."""
        snap = self.arm.snapshot()
        if snap is None:
            return None
        mono = time.monotonic()
        if snap["tick"] != self._tick:
            self._tick, self._tick_mono = snap["tick"], mono
        elif mono - self._tick_mono > HOLD_STALE_S:
            return None
        return float(snap["t"]) + (mono - self._tick_mono)

    def telemetry(self) -> None:
        return None

    def push_rows(self, t0: float, dt: float, rows) -> None:
        raise RuntimeError("the hold controller takes no target; use the tracking controller")

    def drain(self) -> tuple[dict | None, None]:
        """The loop's columns (``Arm.drain``); there is no controller telemetry."""
        return self.arm.drain(), None

    def hold(self) -> None:
        """Nothing to swap: the hold controller already holds. ``hold_now`` would re-target
        the sagged pose and let the arm sink by one more sag."""

    def stop(self) -> None:
        """Disable every motor: the arm goes limp."""
        self.arm.stop()
