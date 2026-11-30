"""Play a session plan on the arm through the serve daemon's ``arm_controller`` and write the
segment marks (``real.daemon_run``).

    source /opt/ros/jazzy/setup.bash && source ~/src/maker_arm_ros2/install/setup.bash
    .venv/bin/python scripts/real_daemon_run.py --plan ~/data/maker-arm-ms5/plans/exc_S/plan_fit_0.json \\
        --profile .../config/daemon/real_profile_caps05.json --marks ~/data/maker-arm-ms5/logs/s3.marks.json

The arm runs under ``real.launch.py`` (or ``simarm.launch.py``) with a daemon that someone
started with ``maker-arm-cli serve --telemetry``. This script never opens the bus, never
enables and never releases. ``--plan`` is the plan JSON of ``real_session.py`` (``hold``,
``traj``, ``prompt``). ``--profile`` is the daemon's own profile file: every trajectory must
pass ``real.session.check_traj`` against it and stay under the ROS joint limits, before
anything moves. The marks file is never overwritten. ``scripts/real_daemon_log.py`` joins it
to the daemon's telemetry.

The run refuses to start when the daemon neither follows nor holds, and when a motor is at
``--start_temp`` or hotter. It cancels the goal, so the controller holds, at ``--stop_temp``,
on a daemon fault, on stale joint states and on Ctrl-C, SIGTERM or SIGHUP. With ``--park``
(a pose near the folded rest) the run ends with a walk there, and a temperature cut walks
there too, so the release that follows does not drop the arm. The lab venv needs the
``real`` dependency group (PyYAML, for rclpy).

It prints exactly one ``DRUN_OK {segments, marks}`` or ``DRUN_FAIL {reason, detail}`` line on
every exit path and exits through ``os._exit``.
"""

import argparse
import json
import os
import signal
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))


SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)


class Failure(Exception):
    def __init__(self, reason: str, detail: str):
        super().__init__(f"{reason}: {detail}")
        self.reason, self.detail = reason, detail


class TokenArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        print("DRUN_FAIL " + json.dumps({"reason": "usage", "detail": message}), flush=True)
        os._exit(2)


def build_parser() -> argparse.ArgumentParser:
    parser = TokenArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, help="the session plan (JSON)")
    parser.add_argument("--profile", required=True, help="the daemon's profile file (JSON)")
    parser.add_argument("--marks", required=True, help="the marks file to create (JSON)")
    parser.add_argument("--interface", default="can0", help="the daemon's interface")
    parser.add_argument("--start_temp", type=float, default=None, help="C, default START_TEMP_C")
    parser.add_argument("--stop_temp", type=float, default=None, help="C, default STOP_TEMP_C")
    parser.add_argument(
        "--park", type=float, nargs=6, default=None,
        help="the pose to end in, also after a temperature cut (URDF joint coordinates)",
    )  # fmt: skip
    parser.add_argument("--yes", action="store_true", help="skip the typed yes")
    return parser


def run(args, client_factory=None, status=None) -> dict:
    """``client_factory()`` and ``status()`` replace the ROS client and ``maker-arm-cli
    status`` in the tests."""
    from maker_arm_lab.assets.urdf_prep import ARM_JOINT_NAMES
    from maker_arm_lab.real import daemon_run, session

    plan_path, marks_path = Path(args.plan).expanduser(), Path(args.marks).expanduser()
    start_temp = daemon_run.START_TEMP_C if args.start_temp is None else args.start_temp
    stop_temp = daemon_run.STOP_TEMP_C if args.stop_temp is None else args.stop_temp
    try:
        profile = json.loads(Path(args.profile).expanduser().read_text())
        segments = session.load_plan(plan_path, profile)
        for seg in segments:
            if seg["kind"] == "traj":
                daemon_run.check_ros_limits(seg["traj"], seg["label"])
        for joint, q in zip(profile["joints"], args.park or []):
            lo = float(joint["q_lo"]) + session.TRAJ_MARGIN_RAD
            hi = float(joint["q_hi"]) - session.TRAJ_MARGIN_RAD
            if not lo <= q <= hi:
                raise ValueError(f"--park: {joint['name']} at {q} is outside [{lo:.4f}, {hi:.4f}]")
    except (OSError, ValueError, KeyError, TypeError) as err:
        raise Failure("plan", str(err)) from err
    if marks_path.exists():
        raise Failure("marks", f"{marks_path} exists; nothing is ever overwritten")
    status = status or (lambda: daemon_run.daemon_status(args.interface))
    flag = {}

    def on_signal(signum, _frame):
        flag.setdefault("name", signal.Signals(signum).name)

    previous = {s: signal.signal(s, on_signal) for s in SIGNALS}
    client = None
    try:
        now = status()
        if now.get("mode") not in daemon_run.MODES:
            raise Failure("daemon", f"mode {now.get('mode')}: enable the arm first")
        if not daemon_run.hottest(now) < start_temp:
            raise Failure("temperature", f"{daemon_run.hottest(now)} C, limit {start_temp} C")
        if not args.yes:
            print("type yes to move the arm:", file=sys.stderr, flush=True)
            if sys.stdin.readline().strip() != "yes":
                raise Failure("confirm", "not confirmed")
        if client_factory is None:
            from maker_arm_lab.real.ros import TrajectoryClient

            client_factory = lambda: TrajectoryClient(ARM_JOINT_NAMES)
        try:
            client = client_factory()
        except RuntimeError as err:
            raise Failure("ros", str(err)) from err
        marks = daemon_run.Marks(marks_path, plan_path, args.interface, profile)
        summary = daemon_run.run_plan(
            client, segments, marks, status, session.Lines(),
            stop_temp=stop_temp, park=args.park, out=sys.stderr,
            interrupted=lambda: flag.get("name", False),
        )  # fmt: skip
    except daemon_run.RunFailure as err:
        raise Failure(err.reason, err.detail) from err
    finally:
        if client is not None:
            client.close()
        for signum, handler in previous.items():
            signal.signal(signum, handler)
    return {**summary, "marks": str(marks_path)}


def main(argv=None, **fakes) -> int:
    args = build_parser().parse_args(argv)
    try:
        token, code = "DRUN_OK " + json.dumps(run(args, **fakes)), 0
    except Failure as err:
        token = "DRUN_FAIL " + json.dumps({"reason": err.reason, "detail": err.detail})
        code = 1
    except KeyboardInterrupt:
        token, code = "DRUN_FAIL " + json.dumps({"reason": "interrupted", "detail": ""}), 1
    except Exception as err:  # noqa: BLE001 -- any uncaught error must still print a token
        detail = f"{err}\n{traceback.format_exc()}"
        token, code = "DRUN_FAIL " + json.dumps({"reason": "exception", "detail": detail}), 1
    print(token, flush=True)
    return code


if __name__ == "__main__":
    os._exit(main())
