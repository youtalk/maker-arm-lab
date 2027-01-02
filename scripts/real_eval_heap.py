"""The heap gate client on the real arm (MS5 design sections 4.2, 7 and 8): one process runs
one real episode.

``RealEnv`` under the unchanged heap loop with ``perceived``, every loop rule of policy S (MS7j)
minus the image classifier (``SERVED_SWITCHES``, ``SERVED_RIG`` and ``SERVED_ORACLE``) and the
knob scales at ``all=0``, because the noise is the rig's own. The policy server (lerobot_stack)
and the perception worker run on this host.

The arm runs behind the serve daemon of maker-arm-rs, which holds the CAN bus, the arm's calibrated
profile (joint signs, zeros, limits, caps) and the tracking controller. This client opens no bus: it
streams targets to the daemon (``real.arm.DaemonArm``). ``--model`` is the file that the daemon got
as ``--dynamics``; the loop reads the contact force as the motor torque that this model does not
explain. The client refuses an arm that stands far from the pose where every demonstration began
(``check_start_pose``), or whose motors are warm, before it sends a target. ``--arm sim`` runs the
SDK's simulator in this process instead, with no daemon.

``--policy`` names what the server serves (``POLICIES``), and the client refuses a server with
other settings before it connects the arm:

- ``act_s`` (the default): policy S, in the simulator's nominal overhead view;
- ``pi05_rig``: a pi0.5 policy adapted to the rig's own cameras
  (``lerobot_stack/colab_rig_view.sh``), in the overhead view that it learned, a phone's on a
  tripod;
- ``pi05_stand``: the same with the kit's USB camera on the kit's camera stand in front of the arm
  (``OVERHEAD=stand``);
- ``pi05_left`` and ``pi05_right``: the same with that stand beside the arm (left is +y).
- ``pi05_right_moving``: ``pi05_right`` with the forward in the background, so the arm moves on.
- ``pi05_flow``: adapted to the teacher that moves without stops and turns the wrist clockwise
  (``TEACHER="--flow --descend_speed 2.5 --wrist_max_deg 45"``), in the view of that stand where it was
  measured (``OVERHEAD=shelf``), with a short forward in the background.
- ``pi05_flow_4_graph``: the same policy with that forward replayed as a CUDA graph, at a shorter delay.

Every policy so far learned over a desk level with the arm's base, so the loop serves it with
``level_desk`` at the drop of the rig's desk (``desk_z`` in the rig JSON). Measure that height: a
wrong value costs parts, and one that is too deep presses on the desk.

The loop asks the worker for the calls ``parts``, ``boxes``, ``wrist`` and ``lift``, and finds the
gripper tag (``marker``) itself with the rig's ``tag_id`` and ``tag_offset``. ``wrist`` needs the
wrist camera's calibration in the rig. ``--without`` names the ones to run without
(``CALL_SWITCHES``). Before it connects the arm, the client refuses a worker or a rig that lacks one
of the others.

    source /opt/ros/jazzy/setup.zsh
    uv run python scripts/real_eval_heap.py --rig ~/data/maker-arm-ms5/rig.json --model MODEL \\
        --sheet ~/data/maker-arm-ms5/sheets/e000.json --heap_k 10 --dilation 0.5 \\
        --run_seed 20265100 --out ~/data/maker-arm-ms5/reads/e000.json

It prints exactly one ``EVAL_OK`` or ``EVAL_FAIL`` line on every exit path and exits through
``os._exit``. A failure (a watchdog, Ctrl-C, an exception) holds the arm first, and after a finished
episode the arm holds the last pose. The daemon keeps holding it when this client is gone, so the
operator releases it with ``maker-arm-cli release``, which the client prints. On the SDK's simulator
the motors are disabled on the operator's typed ``RELEASE`` or end of input (``--release prompt``,
the default) or at once (``--release now``). The payload's truth metrics are blind (``RealEnv``): the
operator's box count grades the episode, and the payload says ``real.graded: false``.

``--loop_record PATH`` writes one row per policy call, on a failure too: the frames the call read,
how many calls old the observation behind its action is, and when its row went out.
``scripts/real_loop_age.py`` reads the picture age of the played rows from it.
"""

import argparse
import gc
import hashlib
import importlib
import importlib.util
import json
import math
import os
import random
import signal
import sys
import threading
import time
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))
sys.path.insert(0, str(ROOT / "lerobot_stack"))

from maker_arm_lab.core.eval_loop import EvalFailure

SLOTS_PER_PART = 2
"""The loop's detection slots per part poured: room for a segmenter that splits a part."""
POLICY_TIMEOUT_MS = 1000
"""A policy step with no reply within this holds the arm (MS5 design section 8)."""
SERVED_SWITCHES = {
    "select_at_release": True,
    "replan_on_switch": True,
    "squeeze_floor": True,
    "square_wrist": True,
    "scripted_rake": True,
    "part_failures": True,
    "pick_snap": True,
    "dwell_close": True,
    "adopt_held": True,
    "park_done": True,
    "rake_turn": True,
    "box_filter_xy": True,
    "release_gap": True,
    "rearm_hold": True,
    "box_walls": True,
    "marker_bias": True,
    "wrist_fix": True,
    "class_views": True,
    "hold_force": True,
    "force_cap": True,
    "thin_snap": True,
    "snap_closed": True,
    "carry_guard": True,
    "overhang_guard": True,
    "missed_lift": True,
    "cell_failure_cap": 5,
}
"""The loop's switches, served unchanged on the rig: the MS7d official read's
(docs/ms7d-perception-levers.md, rule R3 and the nine levers), MS7e's serving lever S2
(``thin_snap``, docs/ms7e-widened-task.md) and the flat study's ``snap_closed``
(docs/ms7e-flat-study.md), and the later switches of policy S (ACT F5 200k): the carry and
overhang guards, the missed-lift read and the failure cap per cell. The classifier and what
needs it (``classifier``, ``cls_flip``, ``vote_weights``, ``categories``) stay out, and so do
the scene operations the operator does by hand (``box_empty``, ``tray_refill``). Source:
``inference.loop`` of ``reads/i_S_d2039/eval_020.json``."""
SERVED_RIG = {"release_lean": True, "carry_via": True, "passenger_check": True}
"""``OracleRig``'s switches in S's rig."""
SERVED_INFERENCE = {"n_action_steps": 50, "action_warp": 1.5}
"""What the policy server must serve with: start it with ``--n_action_steps 50 --action_warp
1.5``. The client refuses any other server."""
SERVED_PI05_INFERENCE = {
    "n_action_steps": 25,
    "action_warp": 1.0,
    "num_inference_steps": 10,
    "noise_scale": 0.0,
    "jaw_noise_abs": 1.0,
    "still_noise_scale": 1.0,
    "still_rad": 0.15,
    "still_open": 0.9,
    "retry_noise_scale": 1.0,
    "jaw_latch": 15,
}
"""The same for the pi0.5 policies, as ``colab_rig_view.sh`` read them: a merged checkpoint
whose ``config.json`` has ``n_action_steps`` 25, behind ``pi05_server.py --noise_scale 0
--still_noise_scale 1.0 --jaw_noise_abs 1 --jaw_latch 15 --retry_noise_scale 1.0``."""
SERVED_PI05_MOVING = {
    **SERVED_PI05_INFERENCE,
    "n_action_steps": 50,
    "infer_delay": 12,
    "rtc": 25,
    "background": True,
    "eager": True,
}
"""The same policy with the arm moving through each forward: ``--infer_delay 12 --rtc --background
--eager``, and ``n_action_steps`` 50 in its ``config.json``. At half pace 12 steps are 0.8 s, and a
guided forward has to fit in them (``pi05_server.py``). With 25 the guidance ends where the played
actions begin, and in run 8 of the first arm (2026-12-31) the hand went back and forth on its way."""
SERVED_PI05_FAST = {
    **SERVED_PI05_MOVING,
    "infer_delay": 6,
    "num_inference_steps": 5,
    "vision_autocast": True,
}
"""The same with the forward made short: ``--vision_autocast --num_steps 5 --infer_delay 6``. On the
Jetson Thor it took 0.27 s in the loop, and 0.356 s at most in the 103 forwards of run 10. Six steps are
0.4 s at half pace. In the simulator the policy of ``pi05_flow`` put 182 of 200 parts into the right box
so, 184 at a delay of 7, 160 at 5, and 177 with the long forward at a delay of 12."""
SERVED_PI05_GRAPH = {
    **SERVED_PI05_FAST,
    "infer_delay": 4,
    "play_rows": 7,
    "rtc_closed": True,
    "cuda_graph": True,
}
"""The same with a younger picture: ``--infer_delay 4 --play_rows 7 --rtc_closed --cuda_graph``. On the
Jetson Thor the replayed forward took 170 ms at the median and 189 ms at most in 972 forwards beside
the arm's loop, the cameras and the perception worker (2027-01-02, simulated arm), so it fits in 4 steps
of 67 ms. In the simulator, on ten heaps of 20 parts, the policy left 5 of 200 parts so, 6 at a delay of 5
with the same rows and 5 at a delay of 6, in 206, 212 and 213 tries."""
SERVED_PI05_SWITCHES = {
    **SERVED_SWITCHES,
    "retry_noise_at": 20,
    "guard_margin": 0.020,
    "lift_budget": 300,
    "lift_limit": 45,
    "up_limit": 120,
    "carry_limit": 450,
    "close_on": True,
    "grip_guard": True,
    "look_pose": True,
    "failed_last": True,
    "square_above": 0.080,
    "scripted_rake": False,
}
"""S's switches, the two that the pi0.5 reads add (MS7h), and those of the rig's first runs. A try
with no lift ends after ``lift_budget`` steps, 26 s at half pace and not 70: on the simulator 99 %
of the first grips come by step 525 and 95 % by 291. The wrist turns to the part from
``square_above`` m over it on and not from 0.040, so it touches fewer parts more than 20 degrees
askew: 52 of 608 against 100 of 605. With both, 544 of 600 parts were stowed, and 542 without them.
A part held for ``lift_limit`` steps with no rise begun, 3 s at half pace, goes to the rig. On the
simulator the policy of ``pi05_flow`` began to rise after 17 steps at the median and 22 at p90. It
stood 45 steps in 30 of 1,052 tries, each with the target in the jaws, and 16 of them ended with no
stow. One held for ``up_limit`` steps in a row and not 5 cm up, 8 s at half pace, goes there too.
So does one held for ``carry_limit`` steps in all, 30 s at half pace, wherever the hand is: in 207
tries with all these rules on the simulator one reached it, and it was stowed.
``close_on`` grips a brick that lies on its long side, 10 mm between the jaws and not 12.
``grip_guard`` keeps a part that the policy would let go on its way up: with white and clear bricks,
40 % of them turned over or on a side, 189 of 200 parts went into the right box with it and 184
without, in 200 tries and not 222. ``look_pose``: a run with nothing left to take ends on a look
from where the arm hides nothing. ``failed_last``: a part that failed waits until the others had as
many tries. On five simulated heaps of 30 parts of all families 126 of 150 went into the right box
with it and 108 without, in 192 tries each, and 4 parts got no try and not 22. No rake: with no grip
possible the loop would sweep the closed jaws along the desk, which no real arm has done yet."""
PI05_FORWARD_S = 0.9
"""What a refill of the pi0.5 queue may add to a tick. It runs up to two forwards, because a still
chunk is drawn again. One took at most 166 ms on an idle RTX 5090
(docs/ms7k-pi05-accuracy-sim2real.md, section 7) and 372 ms (p99) on the Jetson Thor. The arm holds
its last row meanwhile, as through a perception call."""
CALL_SWITCHES = {"marker": "marker_bias", "wrist": "wrist_fix", "lift": "class_views"}
"""The looks that the loop can run without, and the switch that goes off with each. The client takes
the ``marker`` look itself (``real.perceive.RealMarker``) and the worker the other two. With no
``lift`` the class at lift reads as a miss too, so a part goes to the box of its overhead class.
On the simulator pi0.5 without all three stowed 537 of 600 parts against 576 with them, on the desk
44 mm under the base: the jaws close 3.3 mm off sideways, not 1.7 mm (medians)."""
SERVED_ORACLE = {"wall_band_cont": True}
"""The teacher's switches: MS7e's serving lever S3, the continuous jaws' landing band in the
grasp model's wall test (docs/ms7e-widened-task.md)."""


@dataclass(frozen=True)
class Served:
    """How the client serves one policy."""

    inference: dict
    switches: dict
    view: str = ""
    """The function of ``camera_model`` that gives the overhead view it learned from the rig's own
    camera. Empty: it learned the simulator's."""
    forward_s: float = 0.0
    """What its forward may add to a tick's cap (``pacing.over_cap``)."""


SERVED_MOVING_SWITCHES = {
    **SERVED_PI05_SWITCHES,
    "blend": 1.5,
    "snap_measured": True,
    "glide": True,
    "close_gate": True,
    "clear_enough": 0.020,
}
"""What the moving forward adds: the smoothed rows, and since run 7 of the first arm (2026-12-31) the
three rules against a finger on top of the brick. There the arm stood 5 to 9 mm beside its command, the
jaws closed in the air in four of nine descents, and the long side of a lone 2x4 was the target."""
POLICIES = {
    "act_s": Served(SERVED_INFERENCE, SERVED_SWITCHES),
    "pi05_rig": Served(SERVED_PI05_INFERENCE, SERVED_PI05_SWITCHES, "rig_view", PI05_FORWARD_S),
    "pi05_stand": Served(SERVED_PI05_INFERENCE, SERVED_PI05_SWITCHES, "stand_view", PI05_FORWARD_S),
    "pi05_left": Served(SERVED_PI05_INFERENCE, SERVED_PI05_SWITCHES, "left_view", PI05_FORWARD_S),
    "pi05_right": Served(SERVED_PI05_INFERENCE, SERVED_PI05_SWITCHES, "right_view", PI05_FORWARD_S),
    "pi05_right_moving": Served(
        SERVED_PI05_MOVING, SERVED_MOVING_SWITCHES, "right_view", PI05_FORWARD_S
    ),
    "pi05_flow": Served(  # adapted to the teacher of --flow, in the view of the shelf
        SERVED_PI05_FAST, SERVED_MOVING_SWITCHES, "shelf_view", PI05_FORWARD_S
    ),
    "pi05_flow_4_graph": Served(
        SERVED_PI05_GRAPH, SERVED_MOVING_SWITCHES, "shelf_view", PI05_FORWARD_S
    ),
}

DESK_DROP_MAX_M = 0.10
"""The deepest desk under the arm's base that ``check_desk`` takes. It catches a value in mm. The
reads of ``level_desk`` cover 0.044 m."""
OVERHEAD_OFF_MAX_M = 0.06
"""How far from the learned place the overhead camera may stand for a policy with a ``Served.view``,
per axis. The reads at ``--camera_spread 3`` moved it by up to this. The warp corrects the turn and
the desk plane, so what is left is the parallax of what stands over the desk."""
START_OFF_MAX_RAD = 0.35  # INITIAL: 20 degrees, no read measured what the policy takes
"""How far each joint may stand from the pose where every demonstration began
(``robots.frames.HOME_JOINT_POS``). From the folded rest the policy has seen nothing, and its first
targets are far away."""
OVERHEAD_COVERAGE_MIN = 0.99
"""The least share of a ``Served.view`` that the camera's frame must cover. The rest is black, which
the policy never saw."""

CAMERA_WAIT_S = 5.0
"""From the open camera to its first picture: 1 s goes to the exposure (``real.uvc``)."""

LOOKS = 3
"""How many pictures of the shelf may fail the check before the run is refused. From the second on the
worker also names what lies beside the picking area, which takes it 0.8 s more."""


class TokenArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        print("EVAL_FAIL " + json.dumps({"reason": "usage", "detail": message}), flush=True)
        os._exit(2)


def build_parser() -> argparse.ArgumentParser:
    parser = TokenArgumentParser(description=__doc__)
    parser.add_argument(
        "--policy", choices=sorted(POLICIES), default="act_s", help="what the server serves"
    )
    parser.add_argument("--rig", default="", help="rig JSON (real.rig.RigConfig); default nominal")
    parser.add_argument("--sheet", required=True, help="the episode sheet (real_episode_sheet.py)")
    parser.add_argument("--heap_k", type=int, required=True, help="parts poured into the tray")
    parser.add_argument(
        "--dilation", type=float, required=True, help="0.5 for first episodes, 1.0 for reads"
    )
    parser.add_argument("--run_seed", type=int, default=0)
    parser.add_argument("--layout_seed", type=int, default=0)
    parser.add_argument(
        "--arm",
        default="",
        help="the interface of the serve daemon, default the rig's; 'sim' runs the SDK's "
        "simulator in this process, with no daemon",
    )
    parser.add_argument("--socket", default="", help="the daemon's socket; default its interface's")
    parser.add_argument(
        "--model", default="", help="the daemon's --dynamics file; needed unless --arm sim"
    )
    parser.add_argument("--server", default="tcp://127.0.0.1:5555")
    parser.add_argument("--worker", default="tcp://127.0.0.1:5600")
    parser.add_argument(
        "--without",
        default="",
        help=f"the looks to run without, comma separated: {', '.join(CALL_SWITCHES)}",
    )
    parser.add_argument(
        "--look_ahead",
        action="store_true",
        help="take the next selection's overhead picture while the arm carries, and not at the "
        "release, where the arm waits for it",
    )
    parser.add_argument(
        "--late_look",
        action="store_true",
        help="let the hand go on while the picture of the release is read, and not stand for it",
    )
    parser.add_argument("--namespace", default="/conduit")
    parser.add_argument(
        "--camera_path",
        choices=("jpeg", "direct"),
        default="jpeg",
        help="jpeg: each overhead frame goes through a JPEG, and the views are warped in numpy. "
        "direct (a USB overhead camera only): no JPEG on the way, both warps through OpenCV",
    )
    parser.add_argument(
        "--row_grid",
        action="store_true",
        help="the rows are due on one grid (real.pacing.RowGrid), and the loop waits one period "
        "after a row that went out late; without it each row is due one period after its push",
    )
    parser.add_argument(
        "--wait_for",
        default="",
        metavar="FILE",
        help="load everything that does not need the arm, see that both cameras give pictures and "
        "print CLIENT_WAITS. Once FILE exists, with the caller's PID and the number of bricks (0: one "
        "or more), see it again and print CLIENT_SEES. Once FILE.arm exists take the arm, and refuse "
        "a shelf that is not ready",
    )
    parser.add_argument("--max_wall_minutes", type=float, default=None)
    parser.add_argument(
        "--release",
        choices=("prompt", "now"),
        default="prompt",
        help="with --arm sim: when to disable the motors. The daemon's arm stays held",
    )
    parser.add_argument("--out", default="")
    parser.add_argument(
        "--loop_record",
        default="",
        help="write one row per policy call here, on every exit path: what the picture age of "
        "the played rows is read from (scripts/real_loop_age.py)",
    )
    return parser


def parse_args(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.heap_k <= 0:
        parser.error(f"--heap_k must be positive, got {args.heap_k}")
    if not 0.0 < args.dilation <= 1.0:
        parser.error(f"--dilation must be in (0, 1], got {args.dilation}")
    args.without = [name for name in args.without.split(",") if name]
    if not set(args.without) <= set(CALL_SWITCHES):
        parser.error(f"--without takes {', '.join(CALL_SWITCHES)}, got {','.join(args.without)}")
    return args


def open_sources(rig, namespace: str, closers: list, view, direct: bool = False):
    """The rig's two image sources, started. ``direct`` (``--camera_path direct``) takes the
    overhead frames with no JPEG on their way and warps both cameras through OpenCV."""
    from maker_arm_lab.core.cameras import WRIST_FOV_DEG
    from maker_arm_lab.real.camera_model import Pinhole, Pose, quat_matrix, wrist_warp
    from maker_arm_lab.real.sources import ConduitOverhead, UvcWrist
    from maker_arm_lab.real.stand import StandReference
    from maker_arm_lab.real.uvc import overhead_stream

    camera = (
        None if rig.overhead_k is None else Pinhole.from_ros_k(*rig.overhead_size, rig.overhead_k)
    )
    pose = Pose.from_pos_quat(rig.overhead_pos, rig.overhead_quat)
    stand = (
        None
        if rig.overhead_ref is None
        else StandReference.load(Path(rig.overhead_ref).expanduser())
    )
    overhead = ConduitOverhead(pose, camera, rig.desk_z, view, stand)
    subscriber = overhead_stream(
        rig,
        namespace,
        **({"on_image": overhead.on_image} if direct else {"on_jpeg": overhead.on_jpeg}),
        on_info=overhead.on_info,
        on_depth=overhead.on_depth,
        on_depth_info=overhead.on_depth_info,
        on_error=overhead.on_error,
    ).start()
    closers.append(subscriber.close)
    if rig.wrist_k is None:
        wrist_camera, warp = Pinhole.sim(WRIST_FOV_DEG), None
    else:
        wrist_camera = Pinhole.from_ros_k(*rig.wrist_size, rig.wrist_k)
        warp = wrist_warp(wrist_camera, quat_matrix(rig.wrist_rot).T)
    wrist = UvcWrist(rig.wrist_device, wrist_camera, warp, rig.wrist_dist, fast=direct).start()
    closers.append(wrist.close)
    return overhead, wrist


def check_served_inference(server, need: dict = SERVED_INFERENCE) -> None:
    """Refuse a policy server whose inference settings are not ``need``: other chunking, warp or
    noise, or a setting that ``need`` does not name. An MS7j or MS7k emulation knob
    (``infer_delay``, ``rtc``, ``infer_delay_jitter``) is one of these: the real arm has its own
    inference delay, and the knobs are real only with ``background``. A setting at None is off."""
    served = {"action_warp": 1.0, **server.inference, "n_action_steps": server.n_action_steps}
    served = {k: v for k, v in served.items() if k != "chunk_size" and v is not None}
    if served != need:
        raise EvalFailure("served_inference", f"server serves {served}, need {need}")


def check_overhead_place(rig, view) -> None:
    """Refuse a rig whose overhead camera does not stand about where ``view``'s does."""
    want = [*view.pose.pos[:2], view.pose.pos[2] + rig.desk_z]
    if not all(abs(p - w) <= OVERHEAD_OFF_MAX_M for p, w in zip(rig.overhead_pos, want)):
        raise EvalFailure(
            "overhead_view",
            f"the rig's overhead_pos is {list(rig.overhead_pos)}; the policy learned a camera at "
            f"{[round(float(w), 3) for w in want]} m in the arm's base frame, and each axis may be "
            f"{OVERHEAD_OFF_MAX_M} off",
        )


def check_overhead_coverage(coverage: float) -> None:
    if not coverage >= OVERHEAD_COVERAGE_MIN:
        raise EvalFailure(
            "overhead_view",
            f"the overhead frame covers {coverage:.3f} of the view that the policy learned, need "
            f"{OVERHEAD_COVERAGE_MIN}",
        )


def check_desk(rig) -> None:
    """Refuse a rig whose desk no policy can be served over. ``level_desk`` takes the desk's drop
    under the arm's base out, so the drop has to be 0 or more and in meters."""
    if not 0.0 <= rig.base_z <= DESK_DROP_MAX_M:
        raise EvalFailure(
            "desk_z",
            f"the rig's desk_z is {rig.desk_z}; it is the desk top's z in the arm's base frame in "
            f"m, from -{DESK_DROP_MAX_M} to 0",
        )


def check_camera_path(args, config) -> None:
    """Only a USB overhead camera has frames to take with no JPEG on their way."""
    if args.camera_path == "direct" and config.overhead_device is None:
        raise EvalFailure(
            "camera_path",
            "--camera_path direct needs a USB overhead camera, and the rig has no overhead_device",
        )


def check_jaw(args, config) -> None:
    """A daemon's arm needs the rig's ``jaw_open``. With the URDF's travel in its place the arm
    never reads as open enough, and the loop waits in vain after each release."""
    from maker_arm_lab.robots.frames import GRIPPER_OPEN_POS

    if args.arm != "sim" and not 0.0 < (config.jaw_open or 0.0) <= GRIPPER_OPEN_POS:
        raise EvalFailure(
            "jaw_open",
            f"jaw_open is {config.jaw_open} m in the rig JSON; measure one jaw's position with the "
            f"jaws fully open (maker-arm-cli status), over 0 and up to {GRIPPER_OPEN_POS} m",
        )


def load_model(args):
    """The arm's dynamics for the contact force: the daemon's own file, or the URDF's on the SDK's
    simulator. The URDF's masses are not the real arm's, so a daemon needs ``--model``."""
    from maker_arm_lab.core import dynamics_model as dm

    if args.arm == "sim":
        return dm.dynamics(dm.urdf_bodies())
    if not args.model:
        raise EvalFailure("model", "give --model, the file that the daemon runs with --dynamics")
    try:
        return dm.from_model(Path(args.model).expanduser())
    except (OSError, ValueError) as err:
        raise EvalFailure("model", str(err)) from err


def connect_arm(args, config, dynamics):
    """The daemon's arm, or the SDK's simulator with ``--arm sim``. It commands nothing yet."""
    from maker_arm_lab.real.arm import DaemonArm, SdkArm

    if args.arm == "sim":
        return SdkArm.connect("sim", dynamics, params=config.tracking_params)
    socket = str(Path(args.socket).expanduser()) if args.socket else None
    try:
        return DaemonArm.connect(args.arm or config.can_interface, socket)
    except RuntimeError as err:
        raise EvalFailure("daemon", str(err)) from err


def check_start_pose(q) -> None:
    """Refuse an arm that does not stand about where every demonstration began. ``q``: rad, the
    true joint angles."""
    from maker_arm_lab.robots.frames import ARM_JOINT_NAMES, HOME_JOINT_POS

    off = {n: float(v) - HOME_JOINT_POS[n] for n, v in zip(ARM_JOINT_NAMES, q)}
    far = {n: round(v, 3) for n, v in off.items() if not abs(v) <= START_OFF_MAX_RAD}
    if far:
        raise EvalFailure(
            "start_pose",
            f"these joints are over {START_OFF_MAX_RAD} rad from the start pose: {far}; walk the "
            "arm there first (README, the start pose)",
        )


def stand_by(call: Path) -> int:
    """Load what the rest of the build imports, then wait for the file ``call``. Up to here the client
    is no client of the daemon, and nothing that it refuses has cost the arm its torque. ``call`` holds
    the caller's PID and the number of bricks, which this returns."""
    for name in ("core.loop", "core.perception"):
        importlib.import_module(f"maker_arm_lab.{name}")
    print(f"CLIENT_WAITS {call}", flush=True)
    wait_for(call)
    caller, bricks = (int(word) for word in call.read_text().split())
    threading.Thread(target=end_with, args=(caller,), daemon=True).start()
    return bricks


def wait_for(file: Path) -> None:
    while not file.exists():
        time.sleep(0.05)


def end_with(caller: int) -> None:
    """End the episode as a Ctrl-C does once the process ``caller`` is gone. The client is not the
    child of who called it, so else nobody could stop it then."""
    while Path(f"/proc/{caller}").exists():
        time.sleep(0.2)
    os.kill(os.getpid(), signal.SIGINT)


def new_pictures(timeout_s: float = CAMERA_WAIT_S, **sources) -> None:
    """Wait for a picture of each camera that came in after this call, and refuse a camera that gives
    none. A camera that hangs still opens (2026-12-31, 2027-01-01)."""
    since = time.monotonic_ns()
    end = time.monotonic() + timeout_s
    for name, source in sources.items():
        while (got := source.frames.get()) is None or got.arrival_mono_ns < since:
            if time.monotonic() > end:
                raise EvalFailure(
                    "camera",
                    f"THE {name.upper()} CAMERA GIVES NO PICTURE ({source.error}): pull its own "
                    "plug, not the one of a hub before it, and put it back in",
                )
            time.sleep(0.02)


def look(env, want: int) -> None:
    """Warm the perception up and refuse a shelf that is not ready, by the rules of the step ``look``.
    Some pictures miss a box or a brick, so it looks up to ``LOOKS`` times."""
    from maker_arm_lab.real import shelf

    backend = env.perception_backend
    moves = getattr(env.overhead_source, "stand_moves", [])
    for n in range(LOOKS):
        before = len(moves)
        bricks, seen = backend.warm_up(shelf.BESIDE_M if n else 0.0)
        why, remark = [], ""
        if moves:  # one per picture, for a rig that has the shelf's edges
            px = [px for px in moves[before:] if px is not None]
            moved, remark = shelf.camera_moved(px[-1] if px else None)
            why = [moved] if moved else []
        why += shelf.faults(backend.boxes, bricks, seen.get("outside", []), want, env.rig)
        remark += shelf.pull(shelf.far_edge(seen, env.rig), env.rig)
        print(shelf.verdict(why, backend.boxes, bricks, remark), flush=True)
        if not why:
            return
    raise EvalFailure("look", "; ".join(why))


def start_arm(arm, zeros) -> None:
    """Take the arm. ``zeros`` are the rig's ``joint_zeros``. The simulator's arm starts at its own
    zero pose and is not checked."""
    if arm.release_command is not None:
        check_start_pose([q + zero for q, zero in zip(arm.read().q, zeros)])
    try:
        arm.start()
    except RuntimeError as err:
        raise EvalFailure("daemon" if arm.release_command else "arm", str(err)) from err


def loop_switches(args) -> dict:
    """The policy's switches, less the ones of the looks that the loop runs without."""
    return POLICIES[args.policy].switches | {CALL_SWITCHES[name]: False for name in args.without}


def check_worker_calls(serves, without) -> None:
    """Refuse a worker that lacks a call the loop makes: the first one would hold the arm."""
    lacks = {"parts", "boxes", "wrist", "lift"} - set(without) - set(serves)
    if lacks:
        raise EvalFailure(
            "worker_calls",
            f"the worker serves {sorted(serves)} and the loop also needs {sorted(lacks)}; "
            "--without can leave out wrist and lift",
        )


def check_tag(config, without) -> None:
    """Refuse a rig that does not say which tag is on the gripper and where, unless the loop runs
    without the marker. The tag's detector is OpenCV's, of the ``real`` group."""
    if "marker" in without:
        return
    if config.tag_id is None or config.tag_offset is None:
        raise EvalFailure(
            "tag",
            f"tag_id is {config.tag_id} and tag_offset {config.tag_offset} in the rig JSON; "
            "scripts/real_register_base.py writes the offset. --without marker runs without the tag",
        )
    if importlib.util.find_spec("cv2") is None:
        raise EvalFailure("tag", "no OpenCV here: uv sync --group real, or --without marker")


def check_wrist(config, without) -> None:
    """Refuse a rig that does not say where the wrist camera sits on the gripper, unless the loop
    runs without the wrist look: from the simulator's mount a look is centimetres off."""
    lacks = [k for k in ("wrist_k", "wrist_pos") if getattr(config, k) is None]
    if "wrist" not in without and lacks:
        raise EvalFailure(
            "wrist",
            f"{' and '.join(lacks)} not in the rig JSON: calibrate the wrist camera. --without wrist "
            "runs without its look",
        )


def reach_the_tray(config) -> None:
    """Widen this process's reach when the rig's tray has a corner beyond it. The selector skips a
    part out of reach, and a rig that lays parts there has a policy that learned to fetch them."""
    from maker_arm_lab.core import layout

    corner = [abs(c) + side / 2 for c, side in zip(config.tray_centre, config.tray_interior)]
    if math.hypot(*corner) > layout.SCATTER_MAX_RADIUS:
        layout.reach_wide()


def selector(env, rng, budget: int):
    """The factory of the ``HeapOracle`` that selects each target on ``env``, a rig."""
    from maker_arm_lab.core.heap_oracle import HeapOracle

    def factory(i, bl, episode_draw):
        return HeapOracle(
            bl,
            env.parts,
            env.destination_bins[i],
            episode_draw,
            rng=rng,
            cycle_budget=budget,
            boxes=env.desk_box_poses[i],
            tray=env.rig.tray_walls,
            tray_lean_deg=env.tray_lean_deg,
            **SERVED_ORACLE,
        )

    return factory


def build_world(args, world: dict) -> None:
    """Fill ``world`` step by step, so that a failure halfway still finds the arm to hold."""
    import policy_client
    from maker_arm_lab.core import oracle
    from maker_arm_lab.core.layout import sample_run_draw
    from maker_arm_lab.core.loop import cycle_budget, episode_length_s
    from maker_arm_lab.real import camera_model
    from maker_arm_lab.real.env import RealEnv
    from maker_arm_lab.real.pacing import TimedPolicy
    from maker_arm_lab.real.perceive import RealPerception, WorkerClient
    from maker_arm_lab.real.rig import RigConfig
    from maker_arm_lab.tasks.manager_based.lego_sort.oracle_runtime import OracleRig

    served = POLICIES[args.policy]
    config = RigConfig.from_json(Path(args.rig).expanduser()) if args.rig else RigConfig()
    check_desk(config)
    reach_the_tray(config)
    check_camera_path(args, config)
    check_jaw(args, config)
    check_tag(config, args.without)
    check_wrist(config, args.without)
    dynamics = load_model(args)
    if served.view:
        view = getattr(camera_model, served.view)()
        check_overhead_place(config, view)
    else:
        view = camera_model.sim_view(config.overhead_back_m)
    sheet = json.loads(Path(args.sheet).expanduser().read_text())
    budget = cycle_budget(args.heap_k)
    world.update(config=config, sheet=sheet, budget=budget, closers=[])
    server = policy_client.ServerPolicy(args.server, recv_timeout_ms=POLICY_TIMEOUT_MS)
    world["closers"].append(server.close)
    check_served_inference(server, served.inference)
    server.warm_up()
    client = WorkerClient(args.worker)
    world["closers"].append(client.close)
    world["worker_id"] = client.worker_id
    check_worker_calls(client.serves, args.without)
    call = Path(args.wait_for).expanduser() if args.wait_for else None
    direct = args.camera_path == "direct"
    overhead, wrist = open_sources(config, args.namespace, world["closers"], view, direct)
    world["overhead"] = overhead
    new_pictures(overhead=overhead, wrist=wrist)
    bricks = None
    if call is not None:
        bricks = stand_by(call)
        new_pictures(overhead=overhead, wrist=wrist)
        print("CLIENT_SEES", flush=True)
        wait_for(call.with_name(call.name + ".arm"))
        new_pictures(overhead=overhead, wrist=wrist)
    arm = world["arm"] = connect_arm(args, config, dynamics)
    start_arm(arm, config.zeros)
    env = RealEnv(
        arm,
        overhead,
        wrist,
        config,
        num_slots=SLOTS_PER_PART * args.heap_k,
        class_to_box=sheet["class_to_box"],
        episode_length_s=episode_length_s(budget),
        dilation=args.dilation,
        draw=sample_run_draw(random.Random(args.layout_seed)),
        dynamics=dynamics,
        forward_s=served.forward_s,
        row_grid=args.row_grid,
    )
    world["env"] = env
    if served.view:
        check_overhead_coverage(env.overhead_coverage)
    env.perception_backend = RealPerception(
        env,
        client,
        env.cfg.num_bricks,
        read_lift="lift" not in args.without,
        ahead=args.look_ahead,
        late=args.late_look,
    )
    if bricks is None:
        env.perception_backend.warm_up()
    else:
        look(env, bricks)
    rng = random.Random(args.run_seed)

    world["rig"] = OracleRig(
        env,
        env.cfg.bin_layout,
        oracle.OracleNoise(),
        rng,
        oracle_factory=selector(env, rng, budget),
        **SERVED_RIG,
    )
    world["policy"] = TimedPolicy(server, env.ticks, env.trip, env.record)
    # A full collection over the modules and the env built above takes about 0.09 s, most of a
    # tick's cap. Run it now and keep them out of the later ones.
    gc.collect()
    gc.freeze()
    env.pacer.restart()  # the build since the env is no tick's work


def default_wall_minutes(budget: int, dilation: float) -> float:
    """The simulated protocol's cap (``mj_eval_heap.py``), stretched by the dilation."""
    from maker_arm_lab.core.loop import CYCLE_STEP_BUDGET

    return budget * CYCLE_STEP_BUDGET * 0.15 / 60.0 / dilation


def real_block(args, world: dict) -> dict:
    from maker_arm_lab.real.pacing import tick_summary

    env, arm = world["env"], world["arm"]
    return {
        "graded": False,
        "policy": args.policy,
        "dilation": args.dilation,
        "heap_k": args.heap_k,
        "slots": env.cfg.num_bricks,
        "lift_budget": POLICIES[args.policy].switches.get("lift_budget", 0),
        "sheet": world["sheet"],
        "rig": asdict(world["config"]),
        "worker_id": world.get("worker_id"),
        "without": args.without,
        "look_ahead": args.look_ahead,
        "late_look": args.late_look,
        "camera_path": args.camera_path,
        "row_grid": args.row_grid,
        "marker": marker_block(env),
        "ticks": tick_summary(env.ticks.ticks),
        "stale_pauses": {
            "n": len(env.stale_pauses),
            "total_s": round(sum(env.stale_pauses), 3),
            "max_ms": round(1e3 * max(env.stale_pauses), 1) if env.stale_pauses else None,
        },
        "arm": arm.controller,
        "model": _model_file(args),
        "telemetry": arm.telemetry(),
        "overhead_coverage": env.overhead_coverage,
        "stand_moves_px": getattr(world.get("overhead"), "stand_moves", None),
        "k_drift": getattr(world.get("overhead"), "k_drift", None),
        "rebuilds": getattr(world.get("overhead"), "rebuilds", None),
    }


def marker_block(env) -> dict | None:
    """What the gripper tag read in the last episode, or None without it. The estimate (x, y, mm) is
    how far the camera's view has moved since the base registration."""
    marker = getattr(env.perception_backend, "last_marker", None)
    if marker is None:
        return None
    estimate = [round(1e3 * v, 2) for v in marker.estimate[:2]]
    return {"looks": marker.looks, "misses": marker.misses, "estimate_mm": estimate}


def _model_file(args) -> dict | None:
    if not args.model:
        return None
    data = Path(args.model).expanduser().read_bytes()
    return {"path": args.model, "sha256": hashlib.sha256(data).hexdigest()}


def hold(world: dict) -> None:
    """Hold the arm unless a watchdog already did."""
    env, arm = world.get("env"), world.get("arm")
    if arm is None or (env is not None and env.holding):
        return
    try:
        arm.hold()
    except Exception:  # noqa: BLE001 -- nothing more can be done from here
        traceback.print_exc()


def release(arm, mode: str, stdin=None) -> None:
    """Disable the motors: at once, or on the typed word RELEASE or the end of input. A Ctrl-C
    at the prompt keeps the arm held and asks again. The daemon's arm stays held, and the operator
    reads which command releases it."""
    if arm is None:
        return
    if arm.release_command is not None:
        print(
            "The daemon holds the arm, and its motors heat up. Support the arm, then release it:\n"
            f"  {arm.release_command}",
            file=sys.stderr,
            flush=True,
        )
    elif mode == "prompt":
        stdin = stdin if stdin is not None else sys.stdin
        print(
            "The arm holds. Support it, then type RELEASE to disable the motors.",
            file=sys.stderr,
            flush=True,
        )
        while True:
            try:
                line = stdin.readline()
            except KeyboardInterrupt:
                print("Ctrl-C: the arm still holds. Type RELEASE.", file=sys.stderr, flush=True)
                continue
            if not line or line.strip() == "RELEASE":
                break
    try:
        arm.stop()
    except Exception:  # noqa: BLE001 -- the token is already out
        traceback.print_exc()


def main(argv=None) -> int:
    """Run one episode. Ctrl-C ends the episode (``interrupted``); from then on, through the
    closers, the token and the release prompt, a Ctrl-C only says the arm still holds: an
    escaping ``KeyboardInterrupt`` would skip the token and ``os._exit``, and dropping the SDK
    arm at interpreter exit disables the motors without the typed ``RELEASE``."""
    args = parse_args(argv)
    world: dict = {}
    episode = [True]

    def on_sigint(signum, frame):
        if episode[0]:
            episode[0] = False
            raise KeyboardInterrupt
        arm, note = world.get("arm"), "the run is closing"
        if arm is not None:
            how = "type RELEASE" if arm.release_command is None else arm.release_command
            note = f"the arm still holds; to disable the motors: {how}"
        # os.write, not print: a SIGINT inside a sys.stderr write (a traceback in a closer,
        # the prompt) would re-enter its buffer and raise RuntimeError past os._exit.
        os.write(2, f"Ctrl-C: {note}.\n".encode())

    previous = signal.signal(signal.SIGINT, on_sigint)
    try:
        return _run(args, world, episode)
    finally:
        signal.signal(signal.SIGINT, previous)


def _run(args, world: dict, episode: list) -> int:
    code, token = 1, None
    try:
        try:
            build_world(args, world)
            from maker_arm_lab.core import loop, perception

            wall = args.max_wall_minutes or default_wall_minutes(world["budget"], args.dilation)
            payload = loop.rollout(
                world["env"],
                world["rig"],
                world["policy"],
                run_seed=args.run_seed,
                layout_seed=args.layout_seed,
                permutation=(0, 1, 2, 3),
                cycle_budget=world["budget"],
                max_wall_minutes=wall,
                perceived=True,
                noise_scales=perception.parse_scales("all=0"),
                level_desk=world["config"].base_z,
                **loop_switches(args),
            )
            payload["real"] = real_block(args, world)
            token, code = "EVAL_OK " + json.dumps(payload), 0
        finally:
            episode[0] = False
    # Each branch sets code = 1: a Ctrl-C can land after the EVAL_OK assignment, before the
    # inner finally, and the exit code must still agree with the token.
    except EvalFailure as err:
        token, code = "EVAL_FAIL " + json.dumps({"reason": err.reason, "detail": err.detail}), 1
    except KeyboardInterrupt:
        token = "EVAL_FAIL " + json.dumps({"reason": "interrupted", "detail": "Ctrl-C"})
        code = 1
    except Exception as err:  # noqa: BLE001 -- any uncaught error must still print a token
        detail = f"{err}\n{traceback.format_exc()}"
        token, code = "EVAL_FAIL " + json.dumps({"reason": "exception", "detail": detail}), 1
    if code != 0:
        hold(world)
    for close in reversed(world.get("closers", [])):
        try:
            close()
        except Exception:  # noqa: BLE001 -- closing must not cost the token
            traceback.print_exc()
    if args.loop_record and world.get("env") is not None:
        try:
            world["env"].record.write(args.loop_record)
        except Exception:  # noqa: BLE001 -- the record must not cost the token
            traceback.print_exc()
    if code == 0 and args.out:
        try:
            out = Path(args.out).expanduser()
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(json.loads(token[len("EVAL_OK ") :]), indent=2))
        except Exception as err:  # noqa: BLE001 -- the episode ran; still one token
            token, code = "EVAL_FAIL " + json.dumps({"reason": "write_out", "detail": str(err)}), 1
    print(token, flush=True)
    release(world.get("arm"), args.release)
    return code


if __name__ == "__main__":
    os._exit(main())
