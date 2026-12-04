"""Write the fixed trajectory set of the motion reads on the daemon path
(``docs/ms5-foundations.md`` section 7.7): two session plans for ``scripts/real_daemon_run.py``.

    .venv/bin/python scripts/real_fixed_set.py --profile .../daemon/real_profile_caps05.json \\
        --out_dir ~/data/maker-arm-ms5/control/plans/fixed

Every move is about ``--pose`` (default ``WORK``, the SRDF ``work`` pose).

Each plan starts with ``settle.npz``, the pose held ``SETTLE_S``: the run walks the arm there
from wherever it is (the SRDF ``home`` after ``go_home``), so every hold is at the pose.

- ``plan_a.json``: a ``HOLD_S`` hold, then ``REPS`` times a transport of J1, J2 and J3 (a
  minimum-jerk move of ``TRANSPORT_RAD`` in ``TRANSPORT_S``, out and back, a ``STOP_S`` hold
  after each: the stop window of ``real.motion``), then the two push prompts of section 4.
- ``plan_b.json``: a short hold, then a slow sweep of every joint (0 -> ``+SWEEP_RAD`` ->
  ``-SWEEP_RAD`` -> 0 at a constant speed, with ``RAMP_S`` velocity ramps) at each speed of
  ``SWEEP_SPEEDS``. The files are ``slow_j<N>_v<speed>.npz``: ``real.motion.slow_pulse``
  reads them, and ``maker-arm-cli ripple`` (maker-arm-rs) fits the ripple lines on the slowest.

``--profile`` is the daemon's profile file. Every file must pass ``real.session.check_traj``
against it and ``real.daemon_run.check_ros_limits``. Nothing is written unless every check
passes, and no file is ever overwritten.

It prints exactly one ``FIXED_SET_OK {plans: {name: {segments, seconds}}, out_dir}`` or
``FIXED_SET_FAIL {reason, detail}`` line on every exit path and exits through ``os._exit``.
``seconds`` is the plan time without the walks and the prompts.
"""

import argparse
import json
import os
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))

WORK = (0.0, -0.95, 1.2, -0.7, -0.1, 0.0)
"""The SRDF ``work`` pose of maker_arm_moveit_config."""
HOLD_S = 60.0  # INITIAL: MS5 daemon amendment
SETTLE_S = 1.0
REPS = 2  # INITIAL: MS5 daemon amendment
TRANSPORTS = ((0, 1.0), (1, -1.0), (2, 1.0))
"""(joint index, sign of the move out): J1, J2 and J3."""
TRANSPORT_RAD, TRANSPORT_S, STOP_S = 0.3, 0.8, 3.0  # INITIAL: MS5 daemon amendment
SWEEP_RAD, RAMP_S = 0.2, 0.25  # INITIAL: MS5 daemon amendment
SWEEP_SPEEDS = (0.05, 0.15, 0.25)  # INITIAL: MS5 daemon amendment
SWEEP_HOLD_S = 10.0
GAP_S = 1.0
"""Run B stays near 3 minutes of plan time: J3 heats about 3 C per minute of torque."""
PROMPTS = (
    ("push_free", "Do not touch the arm for 10 s. Then type ok."),
    ("push_5n", "Push the tip down with the scale to 5 N and hold 5 s. Type the reading in N."),
)


class Failure(Exception):
    def __init__(self, reason: str, detail: str):
        super().__init__(f"{reason}: {detail}")
        self.reason, self.detail = reason, detail


class TokenArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        print("FIXED_SET_FAIL " + json.dumps({"reason": "usage", "detail": message}), flush=True)
        os._exit(2)


def build_parser() -> argparse.ArgumentParser:
    parser = TokenArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, help="the daemon's profile file (JSON)")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--pose", type=float, nargs=6, default=list(WORK), help="default WORK")
    return parser


def sweep_offsets(speed: float, dt: float):
    """The swept joint's offset per tick: 0 -> +SWEEP_RAD -> -SWEEP_RAD -> 0 at ``speed``,
    the velocity ramped by half a cosine over ``RAMP_S`` at each end of a leg."""
    import numpy as np

    v = []
    for sign, dist in ((1.0, SWEEP_RAD), (-1.0, 2.0 * SWEEP_RAD), (1.0, SWEEP_RAD)):
        ramp, cruise = round(RAMP_S / dt), round((dist / speed - RAMP_S) / dt)
        up = 0.5 - 0.5 * np.cos(np.pi * (np.arange(ramp) + 0.5) / ramp)
        leg = np.concatenate([up, np.ones(cruise), up[::-1]])
        v.append(sign * dist / (leg.sum() * dt) * leg)  # a whole number of ticks: exact length
    return np.concatenate([[0.0], np.cumsum(np.concatenate(v)) * dt])


def run(args) -> dict:
    import numpy as np

    from maker_arm_lab.core import dynamics_model
    from maker_arm_lab.core import profile as core_profile
    from maker_arm_lab.core.trajectory import min_jerk
    from maker_arm_lab.real import daemon_run, session

    out = Path(args.out_dir).expanduser()
    try:
        profile = json.loads(Path(args.profile).expanduser().read_text())
        grip = core_profile.gripper_angle(profile, dynamics_model.JAW_FRACTION)
    except (OSError, ValueError, KeyError, TypeError) as err:
        raise Failure("profile", f"{args.profile}: {err}") from err
    dt = session.DT
    pose = np.asarray(args.pose, dtype=np.float64)
    files: dict[str, np.ndarray] = {}

    def move(name: str, joint: int, offsets) -> dict:
        q = np.tile(pose, (len(offsets), 1))
        q[:, joint] += offsets
        files[name] = q
        return {"traj": name}

    settle = move("settle.npz", 0, np.zeros(round(SETTLE_S / dt) + 1))
    plan_a = [settle, {"hold": HOLD_S}]
    n = round(TRANSPORT_S / dt)
    shape = np.array([min_jerk(k / n) for k in range(n + 1)])
    for rep in range(REPS):
        for joint, sign in TRANSPORTS:
            out_name, back_name = (f"tr_j{joint + 1}_{way}_{rep}.npz" for way in ("out", "back"))
            far = sign * TRANSPORT_RAD
            plan_a += [move(out_name, joint, far * shape), {"hold": STOP_S}]
            plan_a += [move(back_name, joint, far * (1.0 - shape)), {"hold": STOP_S}]
    plan_a += [{"prompt": text, "record": record} for record, text in PROMPTS]
    plan_b = [settle, {"hold": SWEEP_HOLD_S}]
    for joint in range(6):
        for speed in SWEEP_SPEEDS:
            name = f"slow_j{joint + 1}_v{round(100 * speed):03d}.npz"
            plan_b += [move(name, joint, sweep_offsets(speed, dt)), {"hold": GAP_S}]
    plans = {"plan_a.json": plan_a, "plan_b.json": plan_b}

    taken = [name for name in (*files, *plans) if (out / name).exists()]
    if taken:
        raise Failure("exists", f"{out} already holds {taken}; nothing is ever overwritten")
    trajs = {
        name: {"t": np.arange(q.shape[0]) * dt, "q": q, "grip": np.full(q.shape[0], grip)}
        for name, q in files.items()
    }
    for name, traj in trajs.items():
        try:
            session.check_traj(traj, profile)
            daemon_run.check_ros_limits(traj, name)
        except (ValueError, KeyError, TypeError) as err:
            raise Failure("traj", f"{name}: {err}") from err
    out.mkdir(parents=True, exist_ok=True)
    for name, traj in trajs.items():
        np.savez(out / name, **traj)
    summary = {}
    for name, segments in plans.items():
        meta = {"pose": pose.tolist(), "profile": str(args.profile)}
        with open(out / name, "x") as f:
            json.dump({"segments": segments, "fixed_set": meta}, f, indent=2)
        seconds = sum(seg.get("hold", 0.0) for seg in segments) + sum(
            (trajs[seg["traj"]]["t"][-1] for seg in segments if "traj" in seg), 0.0
        )
        summary[name] = {"segments": len(segments), "seconds": round(float(seconds), 1)}
    return {"plans": summary, "out_dir": str(out)}


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        token, code = "FIXED_SET_OK " + json.dumps(run(args)), 0
    except Failure as err:
        token = "FIXED_SET_FAIL " + json.dumps({"reason": err.reason, "detail": err.detail})
        code = 1
    except KeyboardInterrupt:
        token, code = "FIXED_SET_FAIL " + json.dumps({"reason": "interrupted", "detail": ""}), 1
    except Exception as err:  # noqa: BLE001 -- any uncaught error must still print a token
        detail = f"{err}\n{traceback.format_exc()}"
        token, code = "FIXED_SET_FAIL " + json.dumps({"reason": "exception", "detail": detail}), 1
    print(token, flush=True)
    return code


if __name__ == "__main__":
    os._exit(main())
