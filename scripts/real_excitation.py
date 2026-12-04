"""Design the identification excitations for a session (MS5 control plan task 7): ``count``
Fourier trajectories about a center pose (``ident.excitation``), each checked as the session
will check it, and the session plans that run them.

    .venv/bin/python scripts/real_excitation.py --rig ~/data/maker-arm-ms5/rig.json \\
        --seed S --count 10 --out_dir ~/data/maker-arm-ms5/plans/exc_S

It writes ``exc_00.npz`` .. ``exc_NN.npz`` (``t``, ``q``, ``grip`` for ``real_session.py``,
and ``dq``, ``ddq``, ``a``, ``b``, ``q0``, ``wf_hz``), ``static_00.npz`` .. (``--static_poses``
of them, each a pose of the held-out excitations held ``STATIC_S`` at rest: the torque at rest
scatters by the joint's stiction about any model, so three poses cannot judge a joint whose
stiction is as large as the models' difference) and two session plans, each a
hold, its files, a hold (the session's minimum-jerk approach walks the arm between them at
rest): ``plan_fit.json`` runs every excitation but the last two, ``plan_heldout.json`` runs
the last two (``exc_08`` and ``exc_09`` for ``--count 10``, the pre-registered held-out set,
MS5 revision section 8.3) and the static poses. Each plan is its own session and so its own
log: ``maker-arm-cli ident`` (maker-arm-rs) ``--logs`` takes the fit plan's logs and ``--heldout`` the held-out
plan's, whole files. The profile is the rig's reduced one (``real.rig.reduced_profile``).
Every file must pass ``real.session.check_traj``, the excitations must keep every moving link
origin of the bench plant's arm at least ``MIN_CLEARANCE_M`` above the rig's desk and
outside every ``--avoid X Y Z R`` sphere (a camera or a pole above the desk: the desk check
does not see it), and the fit excitations' stacked regressor must have a condition number (``ident.fit
.excitation_condition``) of at most ``COND_MAX``; the token names the columns that number
leaves out (``dropped_columns``, with the residual of each). Nothing is written unless every
check passes, and no file is ever overwritten.

For a run through the serve daemon (``scripts/real_daemon_run.py``) the profile is the
daemon's own file, and the trajectories stay under the ROS joint limits:

    .venv/bin/python scripts/real_excitation.py --profile .../daemon/real_profile_caps05.json \\
        --desk_z 0.0 --v_max 1.8 --a_max 3.6 --run_s 150 --center 0 -0.95 1.2 -0.7 -0.1 0 \\
        --seed S --out_dir ~/data/maker-arm-ms5/control/plans/exc_S

``--profile`` replaces the rig (and ``--desk_z`` its desk height), and every file must also
pass ``real.daemon_run.check_ros_limits``. ``--run_s`` cuts each plan into runs whose
estimated time under torque is at most that long (a motor heats about 3 C per minute):
``plan_fit_0.json``, ``plan_fit_1.json``, .. and ``plan_heldout_0.json``, .. . The fit reads
the logs of all of them.

It prints exactly one ``EXCITE_OK {cond, ...}`` or ``EXCITE_FAIL {reason, detail}`` line on
every exit path and exits through ``os._exit``.
"""

import argparse
import json
import os
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))

COND_MAX = 200.0  # INITIAL: session 3
MIN_CLEARANCE_M = 0.05  # INITIAL: session 3
"""How far above the desk every moving link origin of the arm must stay."""
HOLD_S = 5.0
HELDOUT = 2
"""The last two excitations of a seed are the held-out set (MS5 revision section 8.3)."""
STATIC_POSES = 3
STATIC_S = 3.0
"""The held-out plan also holds this many poses (``--static_poses``) for this long, for 8.3's
static part."""
PLAN_FIT = "plan_fit.json"
PLAN_HELDOUT = "plan_heldout.json"
APPROACH_S = 8.0  # INITIAL: MS5 daemon amendment
"""``--run_s`` counts this long for the walk to each file's first row."""


class Failure(Exception):
    def __init__(self, reason: str, detail: str):
        super().__init__(f"{reason}: {detail}")
        self.reason, self.detail = reason, detail


class TokenArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        print("EXCITE_FAIL " + json.dumps({"reason": "usage", "detail": message}), flush=True)
        os._exit(2)


def build_parser() -> argparse.ArgumentParser:
    parser = TokenArgumentParser(description=__doc__)
    parser.add_argument("--rig", help="rig JSON (real.rig.RigConfig)")
    parser.add_argument("--profile", help="the daemon's profile file (JSON), in place of --rig")
    parser.add_argument("--desk_z", type=float, default=0.0, help="with --profile: the desk, m")
    parser.add_argument("--v_max", type=float, default=None, help="a speed ceiling, rad/s")
    parser.add_argument("--a_max", type=float, default=None, help="an acceleration ceiling")
    parser.add_argument("--run_s", type=float, default=None, help="cut the plans: s per run")
    parser.add_argument(
        "--avoid", type=float, nargs=4, action="append", default=[], metavar=("X", "Y", "Z", "R"),
        help="a point in the base frame (a camera, a pole) and the distance to keep from it, m",
    )  # fmt: skip
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--static_poses", type=int, default=STATIC_POSES, help="held poses")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument(
        "--center", type=float, nargs=6, default=None,
        help="the pose to swing about, URDF joint coordinates (default EXCITE_CENTER)",
    )  # fmt: skip
    parser.add_argument(
        "--amplitude", type=float, default=None,
        help="the farthest swing from the center, rad (default EXCITE_AMPLITUDE_RAD)",
    )  # fmt: skip
    parser.add_argument("--wf_hz", type=float, default=0.1)
    parser.add_argument("--harmonics", type=int, default=5)
    parser.add_argument("--v_scale", type=float, default=0.5)
    parser.add_argument("--duration_s", type=float, default=20.0)
    return parser


def link_origins(trajs, stride: int = 5):
    """(N, links, 3): every moving link origin (link_004 to grasp_center) of the bench
    plant's arm over ``trajs``, in the base frame."""
    import mujoco
    import numpy as np

    from maker_arm_lab.mj import bench

    plant = bench.build_plant()
    data = mujoco.MjData(plant.model)
    first = plant.model.body("link_004").id
    out = []
    for traj in trajs:
        for q in traj["q"][::stride]:
            data.qpos[plant.qpos] = q
            mujoco.mj_kinematics(plant.model, data)
            out.append(data.xpos[first:].copy())
    return np.asarray(out)


def cut_runs(files: list[tuple[str, float]], run_s: float | None) -> list[list[str]]:
    """``files`` (name, seconds) in order, cut into runs. A run's time is its two holds plus,
    per file, the file and ``APPROACH_S``; it holds at least one file. ``run_s`` None gives
    one run."""
    runs, names, used = [], [], 2 * HOLD_S
    for name, seconds in files:
        cost = seconds + APPROACH_S
        if names and run_s is not None and used + cost > run_s:
            runs.append(names)
            names, used = [], 2 * HOLD_S
        names.append(name)
        used += cost
    return [*runs, names]


def plan_names(base: str, runs: list[list[str]]) -> list[str]:
    """``plan_fit.json`` for one run, ``plan_fit_0.json``, .. for several."""
    if len(runs) == 1:
        return [base]
    return [base.replace(".json", f"_{k}.json") for k in range(len(runs))]


def static_poses(rng, trajs, count: int, seconds: float, dt: float) -> list[dict]:
    """``count`` held poses for the held-out plan, each a row drawn at random from the held-out
    excitations (so inside their limits and clearance), held ``seconds`` at rest."""
    out = []
    for k in range(count):
        traj = trajs[k % len(trajs)]
        row = traj["q"][int(rng.integers(traj["q"].shape[0]))]
        n = round(seconds / dt) + 1
        t = [i * dt for i in range(n)]
        out.append({"t": t, "q": [list(row)] * n, "grip": [float(traj["grip"][0])] * n})
    return out


def run(args) -> dict:
    import numpy as np

    from maker_arm_lab.core import dynamics_model as dm
    from maker_arm_lab.ident import excitation, fit
    from maker_arm_lab.real import daemon_run, session
    from maker_arm_lab.real.rig import RigConfig, reduced_profile

    if args.center is None:
        args.center = list(excitation.EXCITE_CENTER)
    if args.amplitude is None:
        args.amplitude = excitation.EXCITE_AMPLITUDE_RAD
    if args.count < HELDOUT + 1:
        raise Failure("usage", f"--count must be at least {HELDOUT + 1}, got {args.count}")
    if args.static_poses < 1:
        raise Failure("usage", f"--static_poses must be at least 1, got {args.static_poses}")
    if (args.rig is None) == (args.profile is None):
        raise Failure("usage", "give exactly one of --rig and --profile")
    out = Path(args.out_dir).expanduser()
    names = [f"exc_{k:02d}.npz" for k in range(args.count)]
    statics = [f"static_{k:02d}.npz" for k in range(args.static_poses)]
    fit_names, held_names = names[:-HELDOUT], names[-HELDOUT:]
    fit_runs = cut_runs([(n, args.duration_s) for n in fit_names], args.run_s)
    held_runs = cut_runs(
        [*((n, args.duration_s) for n in held_names), *((n, STATIC_S) for n in statics)],
        args.run_s,
    )
    plans = dict(
        zip(
            [*plan_names(PLAN_FIT, fit_runs), *plan_names(PLAN_HELDOUT, held_runs)],
            [*fit_runs, *held_runs],
        )
    )
    files = [*names, *statics, *plans]
    taken = [n for n in files if (out / n).exists()]
    if taken:
        raise Failure("exists", f"{out} already holds {taken}; nothing is ever overwritten")
    if args.profile is not None:
        try:
            profile = json.loads(Path(args.profile).expanduser().read_text())
        except (OSError, ValueError) as err:
            raise Failure("profile", f"{args.profile}: {err}") from err
        desk_z = args.desk_z
    else:
        rig_path = Path(args.rig).expanduser()
        try:
            rig = RigConfig.from_json(rig_path)
            profile = reduced_profile(rig)
        except (OSError, ValueError, TypeError) as err:
            raise Failure("rig", f"{rig_path}: {err}") from err
        desk_z = float(rig.desk_z)
    rng = np.random.default_rng(args.seed)
    try:
        trajs = excitation.design_excitation(
            rng, profile, args.center, count=args.count,
            wf_hz=args.wf_hz, harmonics=args.harmonics, v_scale=args.v_scale,
            duration_s=args.duration_s, amplitude_rad=args.amplitude,
            v_max=args.v_max, a_max=args.a_max,
        )  # fmt: skip
    except (ValueError, KeyError, TypeError) as err:
        raise Failure("design", str(err)) from err
    holds = [
        {k: np.asarray(v, dtype=np.float64) for k, v in h.items()}
        for h in static_poses(rng, trajs[-HELDOUT:], args.static_poses, STATIC_S, session.DT)
    ]
    for name, traj in zip([*names, *statics], [*trajs, *holds]):
        try:
            session.check_traj(traj, profile)
            if args.profile is not None:
                daemon_run.check_ros_limits(traj, name)
        except ValueError as err:
            raise Failure("traj", f"{name}: {err}") from err
    origins = link_origins(trajs)
    clearance = float(origins[..., 2].min()) - desk_z
    if clearance < MIN_CLEARANCE_M:
        raise Failure(
            "desk", f"a link comes {clearance:.3f} m from the desk, under {MIN_CLEARANCE_M} m"
        )
    avoid = []
    for x, y, z, radius in args.avoid:
        near = float(np.linalg.norm(origins - np.array([x, y, z]), axis=-1).min())
        if near < radius:
            raise Failure(
                "avoid", f"a link comes {near:.3f} m from ({x}, {y}, {z}), under {radius} m"
            )
        avoid.append(near)
    cond, rank, dropped = fit.excitation_condition(trajs[:-HELDOUT], dm.urdf_bodies())
    weak = [[fit.COLUMN_NAMES[i], r] for i, r in dropped]
    if not cond <= COND_MAX:
        raise Failure("cond", f"the stacked regressor's condition number {cond:.1f} > {COND_MAX}")
    out.mkdir(parents=True, exist_ok=True)
    for name, traj in zip([*names, *statics], [*trajs, *holds]):
        np.savez(out / name, **{k: np.asarray(v) for k, v in traj.items()})
    meta = {
        "seed": args.seed,
        "count": args.count,
        "static_poses": args.static_poses,
        "center": list(args.center),
        "amplitude_rad": args.amplitude,
        "wf_hz": args.wf_hz,
        "harmonics": args.harmonics,
        "v_scale": args.v_scale,
        "duration_s": args.duration_s,
        "profile": args.profile,
        "v_max": args.v_max,
        "a_max": args.a_max,
        "run_s": args.run_s,
        "avoid": args.avoid,
        "avoid_m": avoid,
        "cond": cond,
        "base_columns": rank,
        "dropped_columns": weak,
        "min_clearance_m": clearance,
        "fit": fit_names,
        "heldout": [*held_names, *statics],
    }
    for plan_name, segs in plans.items():
        plan = {
            "segments": [{"hold": HOLD_S}, *({"traj": n} for n in segs), {"hold": HOLD_S}],
            "excitation": {**meta, "plan": plan_name},
        }
        with open(out / plan_name, "x") as f:
            json.dump(plan, f, indent=2)
    return {
        "cond": cond,
        "base_columns": rank,
        "dropped": len(weak),
        "dropped_columns": weak,
        "plans": list(plans),
        "fit": fit_names,
        "heldout": [*held_names, *statics],
        "min_clearance_m": clearance,
        "avoid_m": avoid,
        "out_dir": str(out),
    }


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        summary = run(args)
        token, code = "EXCITE_OK " + json.dumps(summary), 0
    except Failure as err:
        token = "EXCITE_FAIL " + json.dumps({"reason": err.reason, "detail": err.detail})
        code = 1
    except KeyboardInterrupt:
        token, code = "EXCITE_FAIL " + json.dumps({"reason": "interrupted", "detail": ""}), 1
    except Exception as err:  # noqa: BLE001 -- any uncaught error must still print a token
        detail = f"{err}\n{traceback.format_exc()}"
        token, code = "EXCITE_FAIL " + json.dumps({"reason": "exception", "detail": detail}), 1
    print(token, flush=True)
    return code


if __name__ == "__main__":
    os._exit(main())
