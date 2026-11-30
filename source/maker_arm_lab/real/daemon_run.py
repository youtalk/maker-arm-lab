"""The body of one run through the serve daemon: a session plan played through
``arm_controller``, and the marks file that ``real.daemon_log`` joins to the daemon's telemetry.
``scripts/real_daemon_run.py`` is its thin client.

On the real arm the tracking controller runs inside ``maker-arm-cli serve`` under ROS 2. This
run never opens the bus, never enables and never releases. It plays the plan of
``real.session.load_plan`` (``hold``, ``traj``, ``prompt``) on a client with the surface of
``real.ros.TrajectoryClient``:

- ``measured()``: the six measured joint angles and their age in seconds, or None.
- ``send(t, q)``: one trajectory goal, rows at ``SEND_HZ`` from 0. It raises RuntimeError
  when the controller refuses the goal.
- ``result()``: None while the goal runs, then its error code (0 is success).
- ``cancel()`` and ``spin(seconds)``.

Before a ``traj`` the arm walks to row 0 by a minimum-jerk move
(``real.session.approach_rows``), marked as its own ``approach`` segment. The walk starts at
the last row of the goal before it, which the controller holds, and at the measured pose
when no whole goal came before. A segment's start
and end are ``time.time_ns()``, the clock of the telemetry's clock pairs. The marks file is
rewritten after every segment, so a run that dies keeps the segments before.

Once a second the run reads the daemon (``maker-arm-cli status``). It cancels the goal, so
the controller holds, when a motor reaches the stop temperature, when the daemon's mode is
neither ``following`` nor ``holding``, and when the joint states go stale. The marks then
carry the cut.

A release in a raised pose drops the arm. So with a ``park`` pose (near the folded rest) the
run ends with a walk there, marked ``approach`` with the label ``park``. A temperature cut
walks there too: a few seconds more of torque cost less than a fall. After any other cut
the arm holds where it is, and the operator decides.

numpy and the stdlib only.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np

from maker_arm_lab.real import session

MARKS_SCHEMA = "maker-arm-lab/daemon-marks/1"
SEND_HZ = 100.0
"""``arm_controller``'s rate: a goal carries every second row of a 200 Hz trajectory."""
MAX_VELOCITY = 2.0
MAX_ACCELERATION = 4.0
"""``joint_limits.yaml`` of maker_arm_moveit_config, rad/s and rad/s^2."""
APPROACH_SPEED_RAD_S = 0.16  # INITIAL: the pilot runs of 2026-11-29
"""The mean speed of the walk to a trajectory's first row: a peak of 0.3 rad/s."""
AT_START_RAD = 0.01
"""Closer than this to row 0, there is no walk."""
START_TEMP_C = 45.0  # INITIAL: MS5 daemon amendment
STOP_TEMP_C = 60.0  # INITIAL: MS5 daemon amendment
STALE_S = 1.0
WATCH_S = 1.0
GOAL_GRACE_S = 5.0
"""A goal that runs this long past its last row did not finish."""
SETTLE_S = 0.5
MODES = ("following", "holding")
PARK_LABEL = "park"


class RunFailure(Exception):
    """A failure with a token reason: ``daemon``, ``temperature``, ``ros``, ``traj``,
    ``marks``, ``end_of_input``, ``interrupted``."""

    def __init__(self, reason: str, detail: str):
        super().__init__(f"{reason}: {detail}")
        self.reason, self.detail = reason, detail


def check_ros_limits(traj: dict, name: str = "") -> None:
    """Raise ValueError when ``traj`` (``t``, ``q`` at 200 Hz) passes the ROS joint limits."""
    v = np.gradient(traj["q"], traj["t"], axis=0)
    a = np.gradient(v, traj["t"], axis=0)
    if np.abs(v).max() > MAX_VELOCITY or np.abs(a).max() > MAX_ACCELERATION:
        raise ValueError(
            f"{name}: peak {np.abs(v).max():.2f} rad/s and {np.abs(a).max():.2f} rad/s^2, over "
            f"{MAX_VELOCITY} rad/s or {MAX_ACCELERATION} rad/s^2"
        )


def goal_rows(q: np.ndarray, dt: float = session.DT) -> tuple[np.ndarray, np.ndarray]:
    """``(t, q)`` at ``SEND_HZ`` from rows at ``1 / dt``: every second row, and always the
    last one."""
    q = np.asarray(q, dtype=np.float64)
    step = max(1, round(1.0 / SEND_HZ / dt))
    index = np.unique(np.r_[np.arange(0, q.shape[0], step), q.shape[0] - 1])
    return index * dt, q[index]


def daemon_status(interface: str) -> dict:
    """The daemon's ``STATUS`` line as a dict; RunFailure when it does not answer."""
    try:
        done = subprocess.run(
            ["maker-arm-cli", "status", "--interface", interface],
            capture_output=True, text=True, timeout=5, check=False,
        )  # fmt: skip
    except (OSError, subprocess.SubprocessError) as err:
        raise RunFailure("daemon", f"maker-arm-cli status: {err}") from err
    line = next((x for x in done.stdout.splitlines() if x.startswith("STATUS ")), None)
    if line is None:
        raise RunFailure("daemon", (done.stdout + done.stderr).strip()[:300] or "no STATUS line")
    return json.loads(line[len("STATUS ") :])


def hottest(status: dict) -> float:
    return max((t for t in status.get("temp_c", []) if t is not None), default=float("nan"))


class Marks:
    """The marks file: created at the start (an existing path is refused), rewritten whole
    after every change."""

    def __init__(self, path, plan_path, interface: str, profile: dict):
        self.path = Path(path)
        self.data = {
            "schema": MARKS_SCHEMA,
            "plan": str(plan_path),
            "interface": interface,
            "profile": profile,
            "segments": [],
            "records": {},
            "cut": None,
        }
        with open(self.path, "x") as f:
            json.dump(self.data, f, indent=1)

    def save(self) -> None:
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps(self.data, indent=1))
        os.replace(tmp, self.path)

    def segment(self, kind: str, label: str, start_ns: int, end_ns: int) -> None:
        self.data["segments"].append(
            {"kind": kind, "label": label, "start_unix_ns": start_ns, "end_unix_ns": end_ns}
        )
        self.save()

    def cut(self, reason: str, detail: str) -> None:
        self.data["cut"] = {"unix_ns": time.time_ns(), "reason": reason, "detail": detail}
        self.save()


class _Run:
    def __init__(self, client, marks, status, lines, stop_temp, out, interrupted):
        self.client, self.marks, self.status, self.lines = client, marks, status, lines
        self.stop_temp, self.out, self.interrupted = stop_temp, out, interrupted
        self._next_watch = 0.0
        self.commanded = None  # the last row of the last whole goal: the controller holds it

    def watch(self) -> None:
        """Raise RunFailure when the arm must stop."""
        flag = self.interrupted()
        if flag:
            raise RunFailure("interrupted", flag if isinstance(flag, str) else "Ctrl-C")
        if time.monotonic() < self._next_watch:
            return
        self._next_watch = time.monotonic() + WATCH_S
        measured = self.client.measured()
        if measured is None or measured[1] > STALE_S:
            raise RunFailure("ros", "the joint states went stale")
        status = self.status()
        if status.get("mode") not in MODES:
            raise RunFailure("daemon", f"mode {status.get('mode')}, fault {status.get('fault')}")
        if not hottest(status) < self.stop_temp:
            raise RunFailure("temperature", f"{hottest(status)} C, limit {self.stop_temp} C")

    def spin(self, seconds: float, until=lambda: False) -> None:
        end = time.monotonic() + seconds
        while time.monotonic() < end and not until():
            self.client.spin(min(0.02, max(end - time.monotonic(), 0.0)))
            self.watch()

    def send(self, t: np.ndarray, q: np.ndarray) -> None:
        self.commanded = None
        try:
            self.client.send(t, q)
        except RuntimeError as err:
            raise RunFailure("ros", str(err)) from err
        self.spin(float(t[-1]) + GOAL_GRACE_S, lambda: self.client.result() is not None)
        code = self.client.result()
        if code is None:
            raise RunFailure("ros", "the goal did not finish")
        if code != 0:
            raise RunFailure("ros", f"the goal ended with error code {code}")
        self.commanded = np.array(q[-1], dtype=np.float64)

    def walk(self, label: str, target) -> None:
        """Walk to ``target`` from the controller's last command. The arm holds a pose with a
        static error, and ``arm_controller`` starts a goal from its last command
        (``interpolate_from_desired_state``): a walk from the measured pose steps the command
        by that error. Only the first goal, and the one after a cut goal, start at the
        measured pose."""
        target = np.asarray(target, dtype=np.float64)
        here = self.commanded
        if here is None:
            measured = self.client.measured()
            if measured is None:
                raise RunFailure("ros", "no joint states")
            here = np.asarray(measured[0])
        if float(np.abs(target - here).max()) <= AT_START_RAD:
            return
        rows = session.approach_rows(here, target, APPROACH_SPEED_RAD_S)
        start = time.time_ns()
        self.send(*goal_rows(np.asarray([*rows, target])))
        self.marks.segment("approach", label, start, time.time_ns())
        self.spin(SETTLE_S)

    def traj(self, label: str, traj: dict) -> None:
        self.walk(label, traj["q"][0])
        start = time.time_ns()
        self.send(*goal_rows(traj["q"]))
        self.marks.segment("traj", label, start, time.time_ns())

    def hold(self, seconds: float) -> None:
        start = time.time_ns()
        self.spin(seconds)
        self.marks.segment("hold", "", start, time.time_ns())

    def prompt(self, text: str, record: str) -> None:
        start = time.time_ns()
        self.lines.clear()
        print(f"{text}\n(type the answer for '{record}', then Enter)", file=self.out, flush=True)
        while True:
            try:
                line = self.lines.get(0.02)
            except EOFError:
                raise RunFailure("end_of_input", f"the input ended at prompt {record!r}") from None
            if line is not None:
                break
            self.spin(0.02)
        self.marks.data["records"][record] = line.rstrip("\r\n")
        self.marks.segment("prompt", record, start, time.time_ns())


def run_plan(
    client,
    segments: list[dict],
    marks: Marks,
    status,
    lines,
    *,
    stop_temp: float = STOP_TEMP_C,
    park=None,
    out=None,
    interrupted=lambda: False,
) -> dict:
    """Play ``segments`` (``real.session.load_plan``) on ``client``, each into ``marks``, then
    walk to ``park`` (six angles) when it is given. ``status()`` is the daemon's status dict
    and ``lines`` a ``real.session.Lines``. Returns ``{"segments": count}``. On a failure it
    cancels the goal, writes the cut into the marks and raises RunFailure; a
    KeyboardInterrupt is the ``interrupted`` failure. After a temperature cut it still walks
    to ``park``."""
    run = _Run(client, marks, status, lines, stop_temp, out, interrupted)
    try:
        for i, seg in enumerate(segments):
            print(
                f"segment {i + 1}/{len(segments)}: {seg['kind']} {seg.get('label', '')}".rstrip(),
                file=out,
                flush=True,
            )
            if seg["kind"] == "hold":
                run.hold(seg["seconds"])
            elif seg["kind"] == "traj":
                run.traj(seg["label"], seg["traj"])
            else:
                run.prompt(seg["text"], seg["record"])
        if park is not None:
            run.walk(PARK_LABEL, park)
    except (RunFailure, KeyboardInterrupt) as err:
        client.cancel()
        failure = err if isinstance(err, RunFailure) else RunFailure("interrupted", "Ctrl-C")
        marks.cut(failure.reason, failure.detail)
        if park is not None and failure.reason == "temperature":
            run.stop_temp = float("inf")
            try:
                run.walk(PARK_LABEL, park)
            except RunFailure as second:
                failure = RunFailure(failure.reason, f"{failure.detail}; no park: {second}")
        whole = len(marks.data["segments"])
        raise RunFailure(
            failure.reason, f"{failure.detail} ({whole} whole segments in {marks.path})"
        ) from err
    return {"segments": len(marks.data["segments"])}
