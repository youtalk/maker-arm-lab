"""The MuJoCo LegoSort environment behind the duck-typed surface ``OracleRig`` drives.

Every member below exists because something reads it: ``OracleRig`` (the rig), the batch
loop in ``scripts/generate_batch.py``, ``core.stowed`` (grading), and the rollout loop in
``scripts/eval_policy.py``. The names and shapes are Isaac Lab's, so those consumers run
unchanged on either backend:

    env.device, env.num_envs, env.cfg.num_bricks, env.cfg.bin_layout, env.max_episode_length
    env.scene["robot"].data.{joint_pos, joint_vel, joint_pos_limits, body_pos_w, body_quat_w,
                             computed_torque, applied_torque}, .find_bodies, .find_joints
    env.scene["brick_N"].data.{root_pos_w, root_quat_w, root_lin_vel_w}
    env.scene["finger_left_brick"].data.force_matrix_w   (N,1,B,3), likewise right
    env.scene.env_origins (N,3), zeros: every env is its own world
    env.action_manager.total_action_dim == 7, .get_term("arm_action")._joint_names / .clamped
    env.termination_manager.active_terms, .get_term("success")
    env.obs_buf["images"]["wrist_rgb" | "overhead_rgb"]   (N,224,224,3) uint8
    env.recorder_manager.exported_successful_episode_count
    env.step(action) -> (None, None, terminated, truncated, {}), env.reset(seed=, env_ids=)

MuJoCo-only members (the Isaac env has none of these; core/ reads them through getattr):
    env.bin_layouts (one core.layout.BinLayout per env), env.episode_draws, env.run_draw
    env.context_mode, env.obs_buf["context"], env.context_camera, env.context_privileged
    env.oracle_actor (N,) int16, set by the DAgger loop: 0 records nothing, k records the
        frame as takeover k
    env.record_all (MS7i, with a recorder): every frame is recorded, actor 0 too, with the
        heap loop's env.loop_cycle (N,) int16, env.loop_subtask (N,) int8 and
        env.loop_policy_action (N,7) float32 (``mj.recorder``'s three record_all datasets)
    env.gripper_mode ("binary" | "continuous") and env.jaw_targets(raw)
    heap mode (MS6, ``parts`` given): env.parts, env.destination_bins (N,) long,
        env.stow_half_extents, env.target_part (N,) int16 (the overhead marker; from the rig's
        env.oracle_marker_part, which names the next part through RETREAT), env.context_box,
        env.context_camera_box (N,9), env.context_target (N,7), env.context_camera_box_target
        (N,16), env.obs_buf["images"]["overhead_depth"] (N,224,224) uint16,
        env.stamp_markers() (the heap loop stamps the frame it hands the policy),
        env.marker_from_rig (default True; the heap loop's policy mode sets False so a
        takeover keeps the marker on the loop's target), env.tray (MS7a: the heap drops
        inside the four walls of layout.tray_static_boxes)
    desk boxes (MS7a, ``desk_boxes`` > 0, heap mode only): env.desk_boxes, env.desk_box_poses
        (N, M, 3) float64 per-episode (x, y, yaw) of each box, env.class_to_box (N, C) int64
        (the box of each of the C env.class_names classes, drawn per episode; the four
        core.parts.BASE_CLASSES unless an MS7e switch is on),
        env.destination_bins (N, K) long (part b of env i goes to box destination_bins[i, b],
        its class's box), env.place_desk_boxes(i, poses), env.deep_box_floor (MS7e flat
        track: every box floor's collider reaches desk_boxes.DESK_BOX_FLOOR_DEPTH under the desk),
        env.set_context_box(i, box) (the context row's box part, set per target)
    categories (MS7f design section 6.2, ``categories=True`` under the box draw): env.categories,
        env.part_classes (K,) each part's class (its category; part_class without the switch),
        env.class_boxes (N lists of C tuples: every box of each category, the first one
        class_to_box's), env.destination_mask (N, K, M) bool (the grader's correct boxes of each
        part) and env.part_box_sets(i) (the teacher's box_sets); the rig's stash
        env.oracle_marker_box names the box its teacher sends the marker's part to
    env.set_part_poses(i, poses) (MS5 sensing, heap mode): every part of env i at one
        (x, y, z, yaw) of a truth layout, still, then the images of env i refreshed
    perceived state (MS7c design section 6, heap mode): env.marker_points (N, 3) float32, NaN
        by default and after the env's reset; a finite row is the frozen marker that
        stamp_markers() draws in place of target_part's live centre; the recording rig's
        env.oracle_marker_point (N, 3) sets it where it sets target_part.
        env.perceived_box_poses, None by default, or (N, M, 3) perceived (x, y, yaw) per desk
        box that set_context_box() serves in place of desk_box_poses; its owner writes row i
        at each episode start and then calls set_context_box(i, ...) again, because the
        reset serves box 0 before that
    a desk under the arm (``Stress.desk_drop``, heap mode): env.base_z, the height of the arm's
        base origin over the desk top. The world keeps the desk top at z = 0, so every position
        here and in the loop is a world one, env.context_target included. env.served_rows(rows)
        takes a context row to the frame that the policy and the recorder see
    arm torques (MS7d L6 and L7, core.torque): env.arm_torques(i) -> (constraint (6,),
        gravity (6,), actuator (6,), pick Jacobian (3, 6)) float64 tensors of env i's arm

Semantics carried over from ``ManagerBasedRLEnv`` because the rig depends on them: a done
env is auto-reset INSIDE ``step`` (its state tensors already show the next episode when
``step`` returns, and the ``success`` term keeps the terminating step's value until the next
``step``); the six arm targets pass through ``core.profile``'s Rust clamp and the per-env
``clamped`` flag says whether that changed the target this step. Under the MS7k stress knob
``track_lag_ms`` the clamped targets then pass through a first-order lag (``lag_alpha``).

Batching is a Python loop over one ``MjModel``/``MjData`` pair per env. Per-env models are
what make per-episode physics randomization (brick mass and friction, desk color) possible;
the cost is one ``copy`` of a compiled model per env at construction.
"""

from __future__ import annotations

import copy
import math
import random
import re
import types
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np
import torch

from maker_arm_lab.assets.urdf_prep import gripper_velocity_limit
from maker_arm_lab.core import cameras, layout, overlay
from maker_arm_lab.core import desk_boxes as _boxes
from maker_arm_lab.core import profile as _profile
from maker_arm_lab.core.cameras import OVERHEAD_B2_BACK_M
from maker_arm_lab.core.checker import HELD_MIN_FORCE, held_brick_from_forces
from maker_arm_lab.core.heap_oracle import STOW_HALF_EXTENTS
from maker_arm_lab.core.parts import BASE_CLASSES, Part, part_category, part_class
from maker_arm_lab.core.quat import compose_offset_rot, quat_apply, quat_mul, rpy_from_quat
from maker_arm_lab.core.stowed import parts_in_desk_boxes, parts_resting_box, per_brick_stowed
from maker_arm_lab.core.target import target_brick
from maker_arm_lab.mj import scene
from maker_arm_lab.mj.context_names import (
    CONTEXT_CAMERA_NAMES,  # noqa: F401 -- re-exported as mj_env.CONTEXT_CAMERA_NAMES
    CONTEXT_DIMS,
    CONTEXT_MAX_BRICKS,
    CONTEXT_PRIVILEGED_NAMES,  # noqa: F401 -- re-exported as mj_env.CONTEXT_PRIVILEGED_NAMES
    base_frame_rows,
)
from maker_arm_lab.mj.depth import noisy_depth_mm
from maker_arm_lab.mj.recorder import MAX_INT8_PART, ShardRecorder
from maker_arm_lab.mj.stress import (
    HOLLOW_SHADE,
    WARP_SOURCE_PX,
    Stress,
    degrade,
    draw_look,
    draw_tray_colour,
    draw_turn,
    offset_rotation,
)
from maker_arm_lab.real import camera_model
from maker_arm_lab.robots.frames import (
    ARM_JOINT_NAMES,
    GRIPPER_CLOSED_POS,
    GRIPPER_OPEN_POS,
    HOME_JOINT_POS,
    PICK_OFFSET_MEASURED,
    WRIST_CAM_POS_IN_WRIST,
    WRIST_CAM_ROT_IN_WRIST,
)

CONTROL_HZ = 30
# The binary gripper command is turned into a jaw target that moves at the URDF's jaw velocity
# limit (0.1 m/s) instead of jumping. Isaac's implicit PhysX drive absorbed the jump; a MuJoCo
# position actuator with kp 1000 N/m and a 20 N force cap saturates for the whole 52 mm of
# travel, and a saturated actuator has no implicit damping, so the jaw slammed into its stop
# and bounced (measured 2026-09-10: -8.8 mm, then +62.7 mm). Ramping the target keeps the
# demand under the cap in transit and leaves the stall force on a brick at kp x 7.9 mm, the
# same 7.6-7.9 N Isaac measured.
GRIPPER_RATE_M_PER_S = gripper_velocity_limit()
# The Isaac reset-level DR ranges (datagen.LegoSortDatagenEnvCfg.__post_init__), verbatim.
DESK_COLOR_RANGE = {"r": (0.3, 0.7), "g": (0.25, 0.55), "b": (0.2, 0.45)}
BRICK_MASS_SCALE = (0.7, 1.3)
BRICK_FRICTION_SCALE = (0.8, 1.2)  # Isaac's static_friction_range; MuJoCo has one coefficient
HEAP_PARK_X = 3.0
PARK_Z = 1.0
"""m: the height a parked part (MS7f: a refill's waiting part, an emptied box's part) floats at,
at (HEAP_PARK_X, 0.1 * its index): off the desk, over ``heap_oracle.CANDIDATE_MAX_Z``, with its
colliders off and its gravity compensated, so it touches nothing and stays still."""
BOX_PARK_X = -1.0
"""Where a desk box the episode's count leaves over waits (m along x, behind the arm and off the
desk), as the scene builds every box before the first reset."""
"""Where a heap part waits (m along x, well past the 0.9 m desk) until its drop batch."""
# Per-frame camera jitter (MS4 lever 1): resampled on every rendered frame, on top of the
# per-episode camera draw, so the policy cannot read the camera pose off a static background.
# The context feature reports the per-episode pose, not this jitter, which stands in for the
# calibration error of the real rig.
FRAME_CAM_JITTER_M = 0.005
FRAME_CAM_JITTER_DEG = 1.0
# The point on the tool axis a desk-resting brick occupies, as OracleRig.pick_point builds it.
# The privileged channel's target rule measures from THIS point, not from the tool body, so it
# is the same distance `EnvOracle._next_brick` takes its nearest candidate by.
_PICK_OFFSET = torch.tensor(PICK_OFFSET_MEASURED)


def lag_alpha(dt: float, lag_ms: float) -> float:
    """MS7k ``track_lag_ms``: the step gain of a first-order lag of time constant ``lag_ms``
    sampled every ``dt`` s, 1 - exp(-dt / tau). A step command then reaches 1 - 1/e of its
    size after tau."""
    return -math.expm1(-dt / (lag_ms / 1000.0))


def _rot6(q: np.ndarray) -> np.ndarray:
    """First two columns of the rotation matrix of a MuJoCo (w, x, y, z) quaternion."""
    w, x, y, z = (float(v) for v in q)
    return np.array(
        [
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y + w * z),
            2.0 * (x * z - w * y),
            2.0 * (x * y - w * z),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z + w * x),
        ],
        dtype=np.float32,
    )


def _random_quat(rng: random.Random) -> tuple[float, float, float, float]:
    """A uniformly random (w, x, y, z) rotation (Shoemake's subgroup algorithm)."""
    u1, u2, u3 = rng.random(), rng.random(), rng.random()
    a, b = math.sqrt(1.0 - u1), math.sqrt(u1)
    return (
        a * math.sin(2.0 * math.pi * u2),
        a * math.cos(2.0 * math.pi * u2),
        b * math.sin(2.0 * math.pi * u3),
        b * math.cos(2.0 * math.pi * u3),
    )


class _Robot:
    """``scene["robot"]``: joint and body state views plus the two name lookups the rig uses."""

    def __init__(self, env: MjLegoSortEnv):
        self._env = env
        self.joint_names = list(scene.JOINT_NAMES)
        n, nbody = env.num_envs, env.models[0].nbody
        # float32, as Isaac Lab's ArticulationData: the rig mixes these with float32 constants.
        self._joint_pos = np.zeros((n, 8), dtype=np.float32)
        self._joint_vel = np.zeros((n, 8), dtype=np.float32)
        self._body_pos = np.zeros((n, nbody, 3), dtype=np.float32)
        self._body_quat = np.zeros((n, nbody, 4), dtype=np.float32)
        self._computed = np.zeros((n, 8), dtype=np.float32)
        self._applied = np.zeros((n, 8), dtype=np.float32)
        limits = np.array(
            [env.models[0].jnt_range[j] for j in env.handles.joint_ids], dtype=np.float32
        )
        self.data = types.SimpleNamespace(
            joint_pos=torch.from_numpy(self._joint_pos),
            joint_vel=torch.from_numpy(self._joint_vel),
            joint_pos_limits=torch.from_numpy(np.broadcast_to(limits, (n, 8, 2)).copy()),
            body_pos_w=torch.from_numpy(self._body_pos),
            body_quat_w=torch.from_numpy(self._body_quat),
            computed_torque=torch.from_numpy(self._computed),
            applied_torque=torch.from_numpy(self._applied),
        )

    def find_bodies(self, name: str):
        return ([self._env.models[0].body(name).id], [name])

    def find_joints(self, names, preserve_order: bool = False):
        """Isaac's ``find_joints``: each entry is a name or a regex; indices into the 8-vector."""
        found: list[tuple[int, str]] = []
        for pattern in names:
            for index, joint in enumerate(self.joint_names):
                if joint == pattern or re.fullmatch(pattern, joint):
                    found.append((index, joint))
        if not preserve_order:
            found.sort()
        return ([i for i, _ in found], [n for _, n in found])

    def refresh(self, i: int) -> None:
        env, h = self._env, self._env.handles
        m, d = env.models[i], env.datas[i]
        self._joint_pos[i] = d.qpos[list(h.joint_qpos)]
        self._joint_vel[i] = d.qvel[list(h.joint_dof)]
        self._body_pos[i] = d.xpos
        self._body_quat[i] = d.xquat
        acts = list(h.arm_actuators) + list(h.gripper_actuators)
        kp = m.actuator_gainprm[acts, 0]
        kv = -m.actuator_biasprm[acts, 2]
        self._computed[i] = kp * (d.ctrl[acts] - self._joint_pos[i]) - kv * self._joint_vel[i]
        self._applied[i] = d.actuator_force[acts]


class _Brick:
    def __init__(self, num_envs: int):
        self._pos = np.zeros((num_envs, 3), dtype=np.float32)
        self._quat = np.zeros((num_envs, 4), dtype=np.float32)
        self._vel = np.zeros((num_envs, 3), dtype=np.float32)
        self.data = types.SimpleNamespace(
            root_pos_w=torch.from_numpy(self._pos),
            root_quat_w=torch.from_numpy(self._quat),
            root_lin_vel_w=torch.from_numpy(self._vel),
        )


class _Contact:
    def __init__(self, num_envs: int, num_bricks: int):
        self._force = np.zeros((num_envs, 1, num_bricks, 3), dtype=np.float32)
        self.data = types.SimpleNamespace(force_matrix_w=torch.from_numpy(self._force))


class _Scene:
    def __init__(self, env: MjLegoSortEnv):
        self.env_origins = torch.zeros(env.num_envs, 3)
        self._items: dict[str, object] = {"robot": _Robot(env)}
        for b in range(env.cfg.num_bricks):
            self._items[f"brick_{b}"] = _Brick(env.num_envs)
        for side in ("left", "right"):
            self._items[f"finger_{side}_brick"] = _Contact(env.num_envs, env.cfg.num_bricks)

    def __getitem__(self, key: str):
        return self._items[key]

    def keys(self):
        return self._items.keys()


class MjLegoSortEnv:
    def __init__(
        self,
        num_envs: int,
        draw: dict,
        *,
        num_bricks: int = 6,
        parts: Sequence[Part] | None = None,
        cameras: bool = True,
        start_pose_offset_rad: float = 0.05,
        desk_color: bool = True,
        physics_dr: bool = True,
        episode_draws: bool = False,
        frame_jitter: bool = False,
        spatial_scale: float = 1.0,
        context: str = "none",
        episode_length_s: float = 180.0,
        export_dir: Path | str | None = None,
        shard_name: str = "shard",
        export_all: bool = False,
        record_all: bool = False,
        gripper_mode: str = "binary",
        desk_boxes: int = 0,
        tray: bool = False,
        tray_lean_deg: float = 0.0,
        class_names: Sequence[str] = BASE_CLASSES,
        box_draw: int = 0,
        box_unseen: str | None = None,
        deep_box_floor: bool = False,
        release_lean: bool = False,
        round_physics: bool = False,
        categories: bool = False,
        deep_tray: bool = False,
        tray_refill: bool = False,
        pile_pgs: bool = False,
        stress: Stress | None = None,
    ):
        # MS6 phase B design 5.4: "binary" is the raw >= 0 opens contract every corpus before
        # phase B was recorded with; "continuous" reads action[:, 6] as the jaw gap in meters.
        if gripper_mode not in ("binary", "continuous"):
            raise ValueError(f"gripper_mode must be 'binary' or 'continuous', got {gripper_mode!r}")
        self.gripper_mode = gripper_mode
        self.device = "cpu"
        self.num_envs = num_envs
        self.cameras = cameras
        bl = layout.BinLayout(
            bin_x=draw["bin_x"],
            bin_ys=tuple(draw["bin_ys"]),
            slot_colors=tuple(draw["slot_colors"]),
        )
        self.cfg = types.SimpleNamespace(
            num_bricks=num_bricks,
            bin_layout=bl,
            start_pose_offset_rad=start_pose_offset_rad,
            desk_color=desk_color,
            physics_dr=physics_dr,
            episode_draws=episode_draws,
            frame_jitter=frame_jitter,
            spatial_scale=spatial_scale,
            episode_length_s=episode_length_s,
            cameras=cameras,
        )
        if context not in CONTEXT_DIMS:
            raise ValueError(f"context must be one of {sorted(CONTEXT_DIMS)}, got {context!r}")
        self.parts = tuple(parts) if parts is not None else None
        if tray and self.parts is None:
            raise ValueError("the tray holds a heap; the six-brick task has none")
        self.tray = tray
        if tray_lean_deg and not tray:
            raise ValueError("tray_lean_deg leans the tray's walls; it needs tray=True")
        self.tray_lean_deg = float(tray_lean_deg)
        if (deep_tray or tray_refill) and not tray:
            raise ValueError("deep_tray and tray_refill change the tray; they need tray=True")
        # MS7f design 5.3: H1, the deep tray, stacks the whole heap over its pile; H1',
        # the refill, starts with layout.TRAY_REFILL_START parts in and parks the rest.
        self.deep_tray = deep_tray
        self.tray_refill = tray_refill
        self.tray_wall_height = (
            layout.DEEP_TRAY_WALL_HEIGHT if deep_tray else layout.TRAY_WALL_HEIGHT
        )
        if deep_box_floor and desk_boxes <= 0:
            raise ValueError("deep_box_floor deepens the desk box floors; it needs desk_boxes")
        self.deep_box_floor = deep_box_floor
        # MS7e rung B2 (design section 4.5): the overhead camera's nominal x moves back so the
        # boxes behind the side band stay in frame. The rig's own `release_lean` leans EXTEND.
        self.release_lean = release_lean
        self.camera_back = OVERHEAD_B2_BACK_M if release_lean else 0.0
        if self.parts is not None:
            # MS6 rework section 6: heap mode has one bin, at y = 0.0. Flatten the layout
            # this env starts with so self.bin_layouts, the built box, the release target and
            # the grader's bin centre all agree from the first reset, not only after an
            # episode_draws redraw.
            bl = replace(bl, bin_ys=(0.0, 0.0, 0.0, 0.0))
            num_bricks = len(self.parts)
            self.cfg.num_bricks = num_bricks
            if context == "privileged":
                raise ValueError(
                    "the privileged channel holds six bricks; a heap serves camera, camera_box "
                    "or camera_box_target"
                )
        elif context == "camera_box_target":
            raise ValueError("the target channel is a heap channel; six bricks serve camera")
        elif num_bricks > CONTEXT_MAX_BRICKS:
            raise ValueError(f"context channels hold {CONTEXT_MAX_BRICKS} bricks, got {num_bricks}")
        if desk_boxes < 0 or (desk_boxes > 0 and self.parts is None):
            raise ValueError(f"desk_boxes needs a heap and a count >= 0, got {desk_boxes}")
        if box_draw and not (
            desk_boxes and _boxes.BOX_COUNT_MIN <= box_draw <= _boxes.DESK_BOX_SLOTS
        ):
            raise ValueError(
                f"box_draw draws {_boxes.BOX_COUNT_MIN} to {_boxes.DESK_BOX_SLOTS} desk boxes "
                f"and needs desk_boxes > 0, got box_draw {box_draw}, desk_boxes {desk_boxes}"
            )
        if box_unseen is not None and (not box_draw or box_unseen not in _boxes.UNSEEN_DRAWS):
            raise ValueError(f"box_unseen is one of {sorted(_boxes.UNSEEN_DRAWS)} under box_draw")
        # MS7e design section 4.2: the box draw builds every slot, draws the count, the sizes
        # and the poses per episode and parks the boxes the count leaves over off the desk.
        self.box_draw = box_draw
        self.box_unseen = box_unseen
        rung, unseen, ceilings = (
            (_boxes.B2_DRAW, _boxes.B2_UNSEEN_DRAWS, _boxes.B2_UNSEEN_CEILINGS)
            if release_lean
            else (_boxes.B1_DRAW, _boxes.UNSEEN_DRAWS, _boxes.UNSEEN_CEILINGS)
        )
        self._box_draw_args = {**rung, **unseen.get(box_unseen, {})}
        self._box_count_max = min(box_draw, ceilings.get(box_unseen, box_draw))
        if box_draw:
            desk_boxes = _boxes.DESK_BOX_SLOTS
        # MS7a design, desk boxes: N boxes on the desk replace the shelf and its heap bin.
        self.desk_boxes = desk_boxes
        self.desk_box_poses = np.zeros((num_envs, desk_boxes, 3))
        self.desk_box_sizes = np.tile(_boxes.interior(desk_boxes), (num_envs, desk_boxes, 1))
        self.box_count = np.full(num_envs, desk_boxes, dtype=np.int64)
        self.box_draw_rounds = np.zeros(num_envs, dtype=np.int64)  # extra size-draw rounds
        self.perceived_box_poses = None  # MS7c: (N, M, 3) when the loop serves perceived boxes
        # The episode's box per class, in class_names order (MS7a design, classes): the active
        # class list, core.parts.PART_CLASSES when an MS7e switch is on (MS7e design section 5).
        # MS7f --categories (design section 6.2): the classes are the active categories, and a
        # category may take two boxes (class_boxes), the first in class_to_box.
        if categories and not box_draw:
            raise ValueError("categories maps the categories onto the drawn boxes: needs box_draw")
        self.categories = categories
        self.class_names = tuple(class_names)
        self._class_of = part_category if categories else part_class
        self.part_classes = tuple(map(self._class_of, self.parts or ()))  # each part's class
        # The heap's bounding volume per class, the load the box draw's fold fits to its boxes.
        self._class_volumes = [
            sum(math.prod(p.size) for p, k in zip(self.parts or (), self.part_classes) if k == c)
            for c in self.class_names
        ]
        self.class_to_box = np.zeros((num_envs, len(self.class_names)), dtype=np.int64)
        self.class_boxes: list[tuple[tuple[int, ...], ...]] = [()] * num_envs  # --categories
        self.context_mode = context
        self.context_camera = np.zeros((num_envs, CONTEXT_DIMS["camera"]), dtype=np.float32)
        self.context_privileged = np.zeros((num_envs, CONTEXT_DIMS["privileged"]), dtype=np.float32)
        self.context_box = np.zeros((num_envs, 3), dtype=np.float32)
        self.context_camera_box = np.zeros((num_envs, CONTEXT_DIMS["camera_box"]), dtype=np.float32)
        # One buffer: the 9-wide camera+box row, then the target row as a view into it, so a
        # write to context_target lands in the served vector.
        self.context_camera_box_target = np.zeros(
            (num_envs, CONTEXT_DIMS["camera_box_target"]), dtype=np.float32
        )
        self.context_target = self.context_camera_box_target[:, CONTEXT_DIMS["camera_box"] :]
        served = {
            "none": np.zeros((num_envs, 0), dtype=np.float32),
            "camera": self.context_camera,
            "privileged": self.context_privileged,
            "camera_box": self.context_camera_box,
            "camera_box_target": self.context_camera_box_target,
        }[context]
        self.max_episode_length = round(episode_length_s * CONTROL_HZ)
        # The run-level draw, and the draw in force per env: equal to run_draw for every env
        # unless episode_draws redraws bins, lights and cameras at each reset.
        self.run_draw = dict(draw)
        self.episode_draws = [self.run_draw] * num_envs
        self.bin_layouts: list[layout.BinLayout] = [bl] * num_envs
        # MS7j: the stress knobs. Tasks 6 to 9 act on them, this only holds them.
        self.stress = stress or Stress()
        if self.stress.desk_drop and parts is None:
            raise ValueError("desk_drop needs parts: the six-brick rows stay in the desk's frame")
        self.base_z = self.stress.desk_drop
        base_model, self.handles = scene.build_model(
            draw,
            num_bricks,
            cameras,
            parts=self.parts,
            num_desk_boxes=desk_boxes,
            tray=tray,
            tray_lean_deg=self.tray_lean_deg,
            deep_box_floor=deep_box_floor,
            camera_back=self.camera_back,
            round_physics=round_physics,
            tray_wall_height=self.tray_wall_height,
            base_z=self.base_z,
            underside=self.stress.part_looks,
            tray_floor=self.stress.flat_tray,
        )
        names = [base_model.geom(g).name for g in range(base_model.ngeom)]
        self._tray_geoms = [g for g, name in enumerate(names) if name.startswith("tray_")]
        self._hollow_geoms = {
            g
            for geoms in self.handles.body_geoms
            for g in geoms
            if base_model.geom(g).name.endswith(scene.HOLLOW_GEOMS)
        }
        # The part each part geom belongs to: a jaw on a collision stud (round_physics) holds
        # that part as surely as a jaw on its collider.
        self._geom_part = {g: b for b, geoms in enumerate(self.handles.body_geoms) for g in geoms}
        self.models = [base_model] + [copy.copy(base_model) for _ in range(num_envs - 1)]
        self.datas = [mujoco.MjData(m) for m in self.models]
        # MS7f --pile_pgs: the step solves a large pile with PGS (_pick_solver) and returns to
        # the model's own solver after it; the reset's drop and settle keep the model's.
        self.pile_pgs = pile_pgs
        self._own_solver = (base_model.opt.solver, base_model.opt.iterations)
        # A parked part's colliders and gravity come back from these (``_unpark``).
        self._contype = base_model.geom_contype.copy()
        self._conaffinity = base_model.geom_conaffinity.copy()
        self._gravcomp = base_model.body_gravcomp.copy()
        self._nominal_inertia = base_model.body_inertia[list(self.handles.brick_bodies)].copy()
        self._nominal_mass = base_model.body_mass[list(self.handles.brick_bodies)].copy()
        # A part's colliders are every geom of its body that collides, studs aside: one, or an
        # LDraw part's hulls. The friction draw reads them all; a round part's collision studs
        # (round_physics) keep their friction.
        self._colliders = tuple(
            tuple(
                g
                for g in geoms
                if base_model.geom_contype[g] and "_stud_" not in base_model.geom(g).name
            )
            for geoms in self.handles.body_geoms
        )
        self.renderers = [mujoco.Renderer(m, 224, 224) for m in self.models] if cameras else []
        # MS7j --warp_back: a moved camera renders here and warps back through _warps[i], a
        # ViewWarp per moved camera id that each reset draws (_stress_cameras).
        self._warp_renderers = (
            [mujoco.Renderer(m, WARP_SOURCE_PX, WARP_SOURCE_PX) for m in self.models]
            if cameras and self.stress.warp_back
            else []
        )
        self._warps: list[dict] = [{} for _ in self.models]
        self._wrist_hires: list = [None] * len(self.models)  # ``wrist_crop``'s, on first use
        self._cam_wrist = base_model.camera("wrist").id if cameras else -1
        self._cam_overhead = base_model.camera("overhead").id if cameras else -1
        self.profile = _profile.sim_profile()
        self.scene = _Scene(self)
        self._arm_term = types.SimpleNamespace(
            _joint_names=list(ARM_JOINT_NAMES),
            clamped=torch.zeros(num_envs, dtype=torch.bool),
        )
        self.action_manager = types.SimpleNamespace(
            total_action_dim=7, get_term=lambda name: self._arm_term
        )
        self._success = torch.zeros(num_envs, dtype=torch.bool)
        self.termination_manager = types.SimpleNamespace(
            active_terms=["time_out", "success"], get_term=lambda name: self._success
        )
        self._wrist = np.zeros((num_envs, 224, 224, 3), dtype=np.uint8)
        self._overhead = np.zeros((num_envs, 224, 224, 3), dtype=np.uint8)
        self.obs_buf = {
            "images": {
                "wrist_rgb": torch.from_numpy(self._wrist),
                "overhead_rgb": torch.from_numpy(self._overhead),
            },
            "context": torch.from_numpy(served),
        }
        self._np_rng = np.random.default_rng(0)
        if self.parts is not None:
            if desk_boxes:
                self.destination_bins = torch.zeros(num_envs, num_bricks, dtype=torch.long)
                if categories:
                    self.destination_mask = torch.zeros(
                        num_envs, num_bricks, desk_boxes, dtype=torch.bool
                    )
                interior = _boxes.interior(desk_boxes)
                self.stow_half_extents = torch.tensor(_boxes.stow_region(interior)[1])
            else:
                self.destination_bins = torch.zeros(num_envs, dtype=torch.long)
                self.stow_half_extents = torch.tensor(STOW_HALF_EXTENTS)
            self.target_part = torch.full((num_envs,), -1, dtype=torch.int16)
            self.marker_points = torch.full((num_envs, 3), math.nan)
            # MS7f: the parts parked now (a refill's waiting parts, an emptied box's parts) and
            # each env's waiting parts in their drop order (``tray_refill``).
            self.parked = torch.zeros(num_envs, num_bricks, dtype=torch.bool)
            # MS7f H2: the parts an emptying graded correct this episode. They are parked, and
            # the episode's success counts them as stowed.
            self.emptied_ok = torch.zeros(num_envs, num_bricks, dtype=torch.bool)
            self.pool: list[list[int]] = [[] for _ in range(num_envs)]
            if cameras:
                self._depth = np.zeros((num_envs, 224, 224), dtype=np.uint16)
                self.obs_buf["images"]["overhead_depth"] = torch.from_numpy(self._depth)
        self.episode_length_buf = np.zeros(num_envs, dtype=np.int64)
        self._grip_ctrl = np.full((num_envs, 2), GRIPPER_OPEN_POS)
        self.recorder = (
            ShardRecorder(
                Path(export_dir) / f"{shard_name}.hdf5",
                num_envs,
                export_all=export_all,
                cameras=cameras,
                depth=self.parts is not None,
                gripper_mode=gripper_mode,
                class_names=self.class_names,
                wide_ids=num_bricks > MAX_INT8_PART,
            )
            if export_dir is not None
            else None
        )
        self.record_all = record_all
        if record_all:  # MS7i: the heap loop writes these on every step
            self.loop_cycle = torch.zeros(num_envs, dtype=torch.int16)
            self.loop_subtask = torch.zeros(num_envs, dtype=torch.int8)
            self.loop_policy_action = torch.zeros(num_envs, 7)
        self.recorder_manager = (
            self.recorder
            if self.recorder is not None
            else types.SimpleNamespace(exported_successful_episode_count=0)
        )
        self._rng = random.Random(0)
        self._camera_rng = random.Random("camera:0")  # --camera_spread's alone: scenes keep _rng
        self._look_rng = random.Random("look:0")  # so do --part_looks and --sparse_turned

    # -- gym-ish surface ---------------------------------------------------------

    def reset(self, seed: int | None = None, env_ids: torch.Tensor | None = None):
        if seed is not None:
            # Isaac Lab's configure_seed seeds these three; the scatter sampler in core.layout
            # draws from the global `random`, so the seed reaches it the same way.
            random.seed(seed)
            np.random.seed(seed % 2**32)
            torch.manual_seed(seed)
            self._rng = random.Random(seed)
            self._camera_rng = random.Random(f"camera:{seed}")
            self._look_rng = random.Random(f"look:{seed}")
            self._np_rng = np.random.default_rng(seed % 2**32)
        ids = range(self.num_envs) if env_ids is None else [int(i) for i in env_ids.tolist()]
        for i in ids:
            self._reset_env(i)
        self._refresh(ids, images=True)
        return None, {}

    def step(self, action: torch.Tensor):
        raw = torch.as_tensor(action).detach().to("cpu", torch.float32)
        if raw.shape != (self.num_envs, 7):
            raise ValueError(
                f"expected an action of shape ({self.num_envs}, 7), got {tuple(raw.shape)}"
            )
        grip_target, grip_fraction = self.jaw_targets(raw[:, 6])
        arm = _profile.clamp_targets_tensor(
            raw[:, :6].double(), grip_fraction, self.profile, self._arm_term.clamped
        )
        targets = np.concatenate(
            [arm.numpy(), np.stack([grip_target, grip_target], axis=1)], axis=1
        )
        h = self.handles
        robot = self.scene["robot"]
        actor = getattr(self, "oracle_actor", None)
        recorded = [False] * self.num_envs
        heap = self.parts is not None
        if heap:
            if getattr(self, "marker_from_rig", True):
                self._update_target_parts(actor)
            self.stamp_markers()
        if self.recorder is not None:
            phase = getattr(self, "oracle_cycle_phase", None)
            brick = getattr(self, "oracle_cycle_brick", None)
            for i in range(self.num_envs):
                who = 1 if actor is None else int(actor[i])
                if who == 0 and not self.record_all:
                    continue  # a policy-driven DAgger frame: not recorded (design 6.4)
                recorded[i] = True
                extra = {}
                if self.record_all:
                    extra = {
                        "loop_cycle": int(self.loop_cycle[i]),
                        "subtask": int(self.loop_subtask[i]),
                        "policy_action": self.loop_policy_action[i].numpy(),
                    }
                self.recorder.pre_step(
                    i,
                    robot._joint_pos[i],
                    raw[i].numpy(),
                    int(phase[i]) if phase is not None else -1,
                    int(brick[i]) if brick is not None else -1,
                    self._wrist[i] if self.cameras else None,
                    self._overhead[i] if self.cameras else None,
                    context_camera=self.context_camera[i],
                    context_privileged=None if heap else self.context_privileged[i],
                    actor=who,
                    depth=self._depth[i] if heap and self.cameras else None,
                    target_part=int(self.target_part[i]) if heap else -1,
                    context_box=self.context_box[i] if heap else None,
                    context_target=self.served_rows(self.context_target[i]) if heap else None,
                    **extra,
                )
        step_limit = GRIPPER_RATE_M_PER_S / CONTROL_HZ
        self._grip_ctrl += np.clip(targets[:, 6:] - self._grip_ctrl, -step_limit, step_limit)
        arm, lag = list(h.arm_actuators), self.stress.track_lag_ms
        for i in range(self.num_envs):
            d = self.datas[i]
            if not lag:
                d.ctrl[arm] = targets[i, :6]
            d.ctrl[list(h.gripper_actuators)] = self._grip_ctrl[i]
            if self.pile_pgs:
                self._pick_solver(i)
            if not lag:
                mujoco.mj_step(self.models[i], d, nstep=scene.CONTROL_SUBSTEPS)
                continue
            # MS7k track_lag_ms: the arm's actuator target y follows the command u through
            # y += alpha (u - y) at each substep; the reset sets y to the measured joints.
            alpha = lag_alpha(self.models[i].opt.timestep, lag)
            for _ in range(scene.CONTROL_SUBSTEPS):
                d.ctrl[arm] += alpha * (targets[i, :6] - d.ctrl[arm])
                mujoco.mj_step(self.models[i], d)
        self.episode_length_buf += 1
        self._refresh(range(self.num_envs), images=False)
        stowed = per_brick_stowed(self)
        if heap:
            stowed = stowed | self.emptied_ok  # MS7f H2: an emptied box's graded parts
        success = stowed.all(dim=-1)
        truncated = torch.from_numpy(self.episode_length_buf >= self.max_episode_length)
        self._success = success.clone()
        terminated = success.clone()
        if self.recorder is not None:
            clamped = self._arm_term.clamped.numpy()
            for i in range(self.num_envs):
                if recorded[i]:
                    self.recorder.post_step(i, targets[i], bool(clamped[i]))
        done = (terminated | truncated).nonzero().flatten().tolist()
        for i in done:
            if self.recorder is not None:
                self.recorder.end(i, bool(success[i]))
            self._reset_env(i)
        self._refresh(range(self.num_envs), images=True)
        return None, None, terminated, truncated, {}

    def _pick_solver(self, i: int) -> None:
        """MS7f --pile_pgs: PGS at scene.PILE_PGS_ITERATIONS while the largest constraint island
        of env i's last step holds more than scene.PILE_PGS_MIN_NV dofs, else the model's own
        solver. MuJoCo finds the islands under either solver."""
        m, d = self.models[i], self.datas[i]
        big = d.nisland > 0 and int(d.island_nv[: d.nisland].max()) > scene.PILE_PGS_MIN_NV
        if big:
            m.opt.solver, m.opt.iterations = mujoco.mjtSolver.mjSOL_PGS, scene.PILE_PGS_ITERATIONS
        else:
            m.opt.solver, m.opt.iterations = self._own_solver

    def jaw_targets(self, raw_gripper: torch.Tensor) -> tuple[np.ndarray, torch.Tensor]:
        """The per-jaw prismatic target (N,) and the clamp's opening fraction (N,) for the
        raw gripper column, in this env's gripper mode."""
        g = raw_gripper.detach().to("cpu", torch.float64)
        if self.gripper_mode == "continuous":
            per_jaw = (0.5 * g).clamp(GRIPPER_CLOSED_POS, GRIPPER_OPEN_POS)
        else:
            # torch.where promotes bare Python floats to float32 before any later .to() call
            # runs, which rounds GRIPPER_OPEN_POS; keep both branches float64 from the start.
            per_jaw = torch.where(
                g >= 0.0,
                torch.full_like(g, GRIPPER_OPEN_POS),
                torch.full_like(g, GRIPPER_CLOSED_POS),
            )
        return per_jaw.numpy(), per_jaw / GRIPPER_OPEN_POS

    def _update_target_parts(self, actor) -> None:
        """Heap mode: the rig's cycle stash names the marker's part on the envs it drives.

        The marker follows ``oracle_marker_part``, which names the NEXT part through RETREAT
        (the rig's ``_stash_cycle_state``); ``oracle_cycle_brick`` stays the accounting id the
        recorder and the converter segment cycles by, and is the fallback for a stash that
        has no marker id (a test stub). A rig that records the perceived state (MS7c) also
        stashes ``oracle_marker_point``, the frozen marker, copied into ``marker_points``.
        """
        brick = getattr(self, "oracle_cycle_brick", None)
        if brick is None:
            return
        marker = getattr(self, "oracle_marker_part", brick)
        target = getattr(self, "oracle_cycle_target", None)
        point = getattr(self, "oracle_marker_point", None)
        for i in range(self.num_envs):
            if actor is None or int(actor[i]) > 0:
                self.target_part[i] = int(marker[i])
                if point is not None:
                    self.marker_points[i] = point[i]  # NaN clears it
                if self.desk_boxes and int(marker[i]) >= 0:
                    # MS7f --categories: the box the teacher's own load record sends it to.
                    box = getattr(self, "oracle_marker_box", None)
                    box = -1 if box is None else int(box[i])
                    box = box if box >= 0 else int(self.destination_bins[i, int(marker[i])])
                    self.set_context_box(i, box)
                if target is None:
                    continue
                row = target[i].numpy()
                # A takeover that resumed at LIFT on a held part names the part but ranks no
                # grasp until REOPEN's regrasp, so the rig's row is zeros; the corpus never
                # shows a zero row on a marked part. Keep the loop's row, the one the policy
                # pinched under (campaign n round 2, 2026-09-22). The teacher's own batches
                # (actor None) and an unmarked stash (-1) copy the rig's row as before.
                marked_no_grasp = int(marker[i]) >= 0 and not row.any()
                if actor is not None and marked_no_grasp and self.context_target[i].any():
                    continue
                self.context_target[i] = row

    def set_context_box(self, i: int, box: int) -> None:
        """Serve box ``box``'s pose as env ``i``'s context box part (``CONTEXT_BOX_NAMES``).

        Writes ``context_box`` and its copies in the camera_box and camera_box_target rows, so
        a recorded frame and a served one agree. With desk boxes (MS7a design, desk boxes) the
        row is the box's (x, y, yaw) and follows the current target's box: the rig's marker in
        ``step`` and the heap loop's selection both call this. Without them it is the one heap
        bin, ``(bin_x, bin_y, 0)``, for the whole episode, as in MS6. With
        ``perceived_box_poses`` set (MS7c), the desk box row is the perceived pose.
        """
        if self.desk_boxes:
            poses = self.desk_box_poses
            if self.perceived_box_poses is not None:
                poses = self.perceived_box_poses  # MS7c: the box as the rig perceives it
            row = poses[i, box]
        else:
            bl = self.bin_layouts[i]
            row = (bl.bin_x, bl.bin_ys[box], 0.0)
        self.context_box[i] = row
        self.context_camera_box[i, 6:] = self.context_box[i]
        self.context_camera_box_target[i, 6:9] = self.context_box[i]

    def served_rows(self, rows: np.ndarray) -> np.ndarray:
        """Context rows that end in the target channel, as the policy and the recorder see them:
        the target's z in the arm's base frame (``base_frame_rows``), or from the desk under
        ``desk_row``."""
        return rows if self.stress.desk_row else base_frame_rows(rows, self.base_z)

    def part_box_sets(self, i: int) -> tuple[tuple[int, ...], ...] | None:
        """Env ``i``'s boxes of each part: under ``--categories`` every box of the part's
        category, the first one first (MS7f design section 6.2), the teacher's ``box_sets``.
        None with the switch off: the part's one box is ``destination_bins``'s."""
        if not self.categories:
            return None
        own = dict(zip(self.class_names, self.class_boxes[i]))
        return tuple(own[c] for c in self.part_classes)

    def arm_torques(self, i: int) -> tuple[torch.Tensor, ...]:
        """MS7d L6 and L7: what ``core.torque`` turns into the pick-point force, read from env
        ``i``'s last forward pass, arrays only and no contact loop. The constraint torque on
        the six arm joints (``qfrc_constraint``, which the QDD spike found equal to the
        contact torques J^T f), the gravity torque the arm's ``gravcomp`` cancels
        (``qfrc_gravcomp``), the six arm actuator torques (``actuator_force``) and the (3, 6)
        translational Jacobian of the FK pick point, the tool body plus
        ``PICK_OFFSET_MEASURED``. All float64. It stands for the real arm's motor torque
        reports: ``core.torque`` adds their noise and model error, and the heap loop's no-truth
        test leaves it alone."""
        m, d, h = self.models[i], self.datas[i], self.handles
        dofs, tool = list(h.joint_dof[:6]), h.tool_body
        pick = d.xpos[tool] + d.xmat[tool].reshape(3, 3) @ np.asarray(PICK_OFFSET_MEASURED)
        jac = np.zeros((3, m.nv))
        mujoco.mj_jac(m, d, jac, None, pick, tool)
        rows = (
            d.qfrc_constraint[dofs],
            d.qfrc_gravcomp[dofs],
            d.actuator_force[list(h.arm_actuators)],
        )
        return (*(torch.from_numpy(r) for r in rows), torch.from_numpy(jac[:, dofs]))

    def place_desk_boxes(self, i: int, poses, sizes=()) -> None:
        """Stand env ``i``'s desk boxes at ``poses``, one (x, y, yaw) per box, on the desk, and
        resize the first ``len(sizes)`` of them to those interiors (``scene.apply_desk_box_size``;
        a box keeps its size otherwise).

        Writes the mocap bodies; the next ``mj_forward`` or step moves the geoms.
        """
        for j, size in enumerate(sizes):
            if not np.array_equal(self.desk_box_sizes[i, j], size):
                depth = _boxes.DESK_BOX_FLOOR_DEPTH if self.deep_box_floor else 0.0
                scene.apply_desk_box_size(self.models[i], j, size, depth)
                self.desk_box_sizes[i, j] = size
        d = self.datas[i]
        for j, (x, y, yaw) in enumerate(poses):
            self.desk_box_poses[i, j] = (x, y, yaw)
            mocap = self.handles.desk_box_mocap[j]
            d.mocap_pos[mocap] = (x, y, 0.0)
            d.mocap_quat[mocap] = (math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0))

    def stamp_markers(self) -> None:
        """Draw the target marker into the overhead frame about to be observed (design 9).

        Projected through the pose the frame was rendered with: ``cam_xpos``/``cam_xmat`` are
        those ``_refresh`` left after the per-frame jitter, and no physics ran since. ``step``
        calls it before the recorder reads the frame, and the heap loop calls it again after
        it moves ``target_part`` and before the policy reads the frame. A second stamp at the
        same point writes the same pixels (``overlay.stamp_marker`` sets fixed values).

        A finite ``marker_points`` row is stamped instead of the target's live centre: the
        frozen marker of MS7c, the perceived centre at selection held for the whole cycle.

        Under an MS7j overhead camera knob, the projection is through the episode's nominal
        overhead camera, not the moved one: a real rig stamps through the pose it believes.
        Under ``native_view`` the rig knows the moved pose, so the moved camera projects.
        """
        if not self.cameras:
            return
        h, c = self.handles, self._cam_overhead
        for i in range(self.num_envs):
            m, d = self.models[i], self.datas[i]
            t = int(self.target_part[i])
            if bool(self.marker_points[i].isfinite().all()):
                point = self.marker_points[i].tolist()
            elif t >= 0:
                point = d.xpos[h.brick_bodies[t]]
            else:
                continue
            if self.stress.overhead_camera_on() and not self.stress.native_view:
                pos, rot = self._overhead_pose(i)
                uv = camera_model.project(
                    camera_model.Pinhole.sim(cameras.OVERHEAD_FOV_DEG),
                    camera_model.Pose.from_pos_quat(pos, rot),
                    point,
                )
            else:
                uv = overlay.project_point(
                    d.cam_xpos[c],
                    d.cam_xmat[c],
                    float(m.cam_fovy[c]),
                    224,
                    224,
                    point,
                )
            if uv is not None:
                overlay.stamp_marker(self._overhead[i], *uv)

    def jitter_overhead(self, i: int) -> None:
        """Draw env ``i``'s per-frame overhead camera jitter (MS4 lever 1) on top of the
        episode's camera draw: 3 position and 3 angle draws from the reset rng."""
        m, d = self.models[i], self.datas[i]
        pos, rot = self._overhead_pose(i)
        jm, jd = FRAME_CAM_JITTER_M, FRAME_CAM_JITTER_DEG
        dpos = [self._rng.uniform(-jm, jm) for _ in range(3)]
        drot = [self._rng.uniform(-jd, jd) for _ in range(3)]
        m.cam_pos[self._cam_overhead] = [p + j for p, j in zip(pos, dpos)]
        m.cam_quat[self._cam_overhead] = quat_mul(
            compose_offset_rot(rot, drot), cameras.ROS_TO_MUJOCO_CAM
        )
        # Fixed-camera world poses are derived by mj_camlight, which mj_step already ran
        # before this edit; re-derive them or the renderer uses the old pose.
        mujoco.mj_camlight(m, d)

    def narrow_overhead(self, i: int, point) -> np.ndarray:
        """MS7f design section 6.3, view 1: a (224, 224, 3) uint8 frame of env ``i`` around the
        world ``point``, at ``cameras.NARROW_FOV_DEG``, the stand-in for a 224 px crop of the
        real rig's frame. The overhead camera stays where its last frame put it (the episode's
        camera draw and that frame's jitter) and turns by the smallest rotation that puts
        ``point`` on its optical axis, so the image keeps the overhead frame's up. A crop of the
        same frame differs by the image plane's tilt, at most 11 degrees over the tray.

        It draws nothing, and it puts the camera's pose and angle back before it returns, so the
        next frame and every draw are what they would have been without it."""
        m, d, c = self.models[i], self.datas[i], self._cam_overhead
        saved = m.cam_quat[c].copy(), float(m.cam_fovy[c])
        eye, rot = d.cam_xpos[c].copy(), d.cam_xmat[c].reshape(3, 3).copy()
        ahead = -rot[:, 2]  # a MuJoCo camera looks along its -z
        want = np.asarray(point, dtype=float) - eye
        want /= np.linalg.norm(want)
        axis = np.cross(ahead, want)
        sin = float(np.linalg.norm(axis))
        half = 0.5 * math.atan2(sin, float(ahead @ want))
        turn = (math.cos(half), *(axis * (math.sin(half) / sin if sin > 0.0 else 0.0)))
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, rot.flatten())
        # The overhead camera hangs off the world body, so its model pose is its world pose.
        m.cam_quat[c] = quat_mul(turn, quat)
        m.cam_fovy[c] = cameras.NARROW_FOV_DEG
        try:
            mujoco.mj_camlight(m, d)
            r = self.renderers[i]
            r.update_scene(d, camera=c)
            return r.render().copy()
        finally:
            m.cam_quat[c], m.cam_fovy[c] = saved
            mujoco.mj_camlight(m, d)

    def wrist_crop(self, i: int) -> np.ndarray:
        """MS7f design section 6.3, view 2 at native pixels: env ``i``'s wrist camera now,
        rendered at ``cameras.WRIST_CLASSIFIER_PX`` (same pose and field of view as the policy's
        224 px frame), cropped to ``cameras.WRIST_CLASSIFIER_CROP``: a (224, 224, 3) uint8 frame
        around the fingertips. It draws nothing. 1.04 ms a call against 0.98 ms at 224 px (EGL,
        RTX 5090, 2026-09-30)."""
        if self._wrist_hires[i] is None:
            px = cameras.WRIST_CLASSIFIER_PX
            self._wrist_hires[i] = mujoco.Renderer(self.models[i], px, px)
        r = self._wrist_hires[i]
        r.update_scene(self.datas[i], camera=self._cam_wrist)
        y0, y1, x0, x1 = cameras.WRIST_CLASSIFIER_CROP
        return r.render()[y0:y1, x0:x1].copy()

    def close(self) -> None:
        hires = [r for r in self._wrist_hires if r is not None]
        for r in self.renderers + self._warp_renderers + hires:
            r.close()
        self.renderers, self._warp_renderers = [], []
        self._wrist_hires = [None] * len(self.models)
        if self.recorder is not None:
            self.recorder.close()

    # -- internals -----------------------------------------------------------------

    def _overhead_pose(self, i: int) -> tuple[list[float], tuple[float, ...]]:
        """Env ``i``'s nominal overhead camera in the world: the episode's draw."""
        return scene.overhead_camera_pose(self.episode_draws[i], self.camera_back, self.base_z)

    def _stress_cameras(self, i: int) -> None:
        """Apply the MS7j camera knobs to env ``i``'s nominal cameras: the episode's draw with
        ``camera_back``, so the offsets follow every episode's pose. Under ``--warp_back`` it
        also draws each moved camera's warp back to its nominal view. The overhead warp maps
        the desk plane z = 0. The wrist warp undoes the offset rotation only, as the real wrist
        path corrects the rotation and not the position. ``Stress`` and
        ``stress.offset_rotation`` give the frames of the offsets. ``camera_spread`` adds this
        episode's draw to them. Every reset writes the whole pose, so nothing accumulates. With
        every camera knob off it changes nothing."""
        s = self.stress
        if not self.cameras:
            return
        m, draw, px = self.models[i], self.episode_draws[i], WARP_SOURCE_PX
        cams = []
        spread = s.draw_spread(self._camera_rng)
        if s.overhead_camera_on():
            o = np.add(s.overhead_offset or (0.0,) * 6, spread[0])
            pos, rot = self._overhead_pose(i)
            moved = (np.add(pos, o[3:]), offset_rotation(rot, *o[:3]))
            fovy = cameras.OVERHEAD_FOV_DEG + s.overhead_fov_delta
            h = camera_model.plane_homography(
                camera_model.Pinhole.sim(fovy, px),
                camera_model.Pose.from_pos_quat(*moved),
                camera_model.Pinhole.sim(cameras.OVERHEAD_FOV_DEG),
                camera_model.Pose.from_pos_quat(pos, rot),
            )
            cams.append((self._cam_overhead, moved, fovy, h))
        if s.wrist_camera_on():
            o = np.add(s.wrist_offset or (0.0,) * 6, spread[1])
            rot = WRIST_CAM_ROT_IN_WRIST
            pos = np.add(WRIST_CAM_POS_IN_WRIST, draw["wrist_cam_dpos"])
            moved = (pos + camera_model.quat_matrix(rot) @ o[3:], offset_rotation(rot, *o[:3]))
            fovy = cameras.WRIST_FOV_DEG + s.wrist_fov_delta
            turn = camera_model.quat_matrix(offset_rotation((1.0, 0.0, 0.0, 0.0), *o[:3]))
            h = camera_model.rotation_homography(
                camera_model.Pinhole.sim(fovy, px),
                camera_model.Pinhole.sim(cameras.WRIST_FOV_DEG),
                turn.T,
            )
            cams.append((self._cam_wrist, moved, fovy, h))
        for c, (pos, rot), fovy, h in cams:
            m.cam_pos[c] = pos
            m.cam_quat[c] = quat_mul(rot, cameras.ROS_TO_MUJOCO_CAM)
            m.cam_fovy[c] = fovy
            if s.warp_back:
                self._warps[i][c] = camera_model.ViewWarp(h, (px, px), supersample=2)

    def _render(self, i: int, camera: int) -> np.ndarray:
        """Env ``i``'s 224 px frame of ``camera``. The order is: render, degrade (exposure, blur,
        JPEG), then warp back to the nominal view if ``_stress_cameras`` drew a warp.
        ``stamp_markers`` stamps the marker after that, crisp, as the real path does."""
        warp = self._warps[i].get(camera)
        r = self.renderers[i] if warp is None else self._warp_renderers[i]
        r.update_scene(self.datas[i], camera=camera)
        frame = degrade(r.render(), self.stress)
        return frame if warp is None else warp.apply(frame)

    def _reset_env(self, i: int) -> None:
        m, d, h = self.models[i], self.datas[i], self.handles
        if self.cfg.episode_draws:
            ep = layout.sample_run_draw(self._rng, self.cfg.spatial_scale)
            ep["slot_colors"] = self.run_draw["slot_colors"]  # the permutation is per run
            bl = layout.BinLayout(
                bin_x=ep["bin_x"], bin_ys=tuple(ep["bin_ys"]), slot_colors=tuple(ep["slot_colors"])
            )
            if self.parts is not None:
                # MS6 rework section 6: heap mode has one bin, at y = 0.0. The release target,
                # the grader's bin centre and the built box are then the same box.
                bl = replace(bl, bin_ys=(0.0, 0.0, 0.0, 0.0))
            self.episode_draws[i] = ep
            self.bin_layouts[i] = bl
            if not self.desk_boxes:  # desk boxes build no bins
                scene.apply_bins(m, bl, heap=self.parts is not None)
            scene.apply_lighting(m, ep)
            scene.apply_cameras(m, ep, self.camera_back, self.base_z)
        if self.stress.hard_light:
            scene.apply_hard_light(m, self.episode_draws[i])
        self._stress_cameras(i)
        # Physics DR first: mj_setConst re-derives the model constants AT qpos0 and resets the
        # data to it, so it has to run before the pose below is written.
        if self.cfg.desk_color:
            m.geom_rgba[h.desk_geom, :3] = [random.uniform(*DESK_COLOR_RANGE[c]) for c in "rgb"]
        if self.stress.flat_tray:
            m.geom_rgba[self._tray_geoms, :3] = draw_tray_colour(self._look_rng)
        if self.cfg.physics_dr:
            for b, body in enumerate(h.brick_bodies):
                scale = random.uniform(*BRICK_MASS_SCALE)
                m.body_mass[body] = self._nominal_mass[b] * scale
                m.body_inertia[body] = self._nominal_inertia[b] * scale
                friction = scene.BRICK_FRICTION[0] * random.uniform(*BRICK_FRICTION_SCALE)
                m.geom_friction[list(self._colliders[b]), 0] = friction
            mujoco.mj_setConst(m, d)
        mujoco.mj_resetData(m, d)
        offset = self.cfg.start_pose_offset_rad
        for k, name in enumerate(ARM_JOINT_NAMES):
            lo, hi = m.jnt_range[h.joint_ids[k]]
            q = HOME_JOINT_POS[name] + (random.uniform(-offset, offset) if offset > 0.0 else 0.0)
            d.qpos[h.joint_qpos[k]] = min(max(q, lo), hi)
        for adr in h.joint_qpos[6:]:
            d.qpos[adr] = GRIPPER_OPEN_POS
        if self.parts is None:
            bl = self.bin_layouts[i]
            poses = layout.sample_brick_poses(
                self.cfg.num_bricks,
                layout.MIN_SEPARATION,
                {
                    "x": layout.scatter_x(bl),
                    "y": layout.SCATTER_Y,
                    "z": (layout.SPAWN_Z, layout.SPAWN_Z),
                    "yaw": (-math.pi, math.pi),
                },
                max_radius=layout.SCATTER_MAX_RADIUS,
            )
            for b, pose in enumerate(poses):
                adr = h.brick_qpos[b]
                d.qpos[adr : adr + 3] = pose[:3]
                d.qpos[adr + 3 : adr + 7] = (
                    math.cos(pose[5] / 2.0),
                    0.0,
                    0.0,
                    math.sin(pose[5] / 2.0),
                )
                d.qvel[h.brick_dof[b] : h.brick_dof[b] + 6] = 0.0
        else:
            self._drop_heap(i)
        # Hold the pose the reset left: the first command the rig sends is this same pose.
        d.ctrl[list(h.arm_actuators)] = d.qpos[list(h.joint_qpos[:6])]
        d.ctrl[list(h.gripper_actuators)] = GRIPPER_OPEN_POS
        self._grip_ctrl[i] = GRIPPER_OPEN_POS
        pos, rot = scene.overhead_camera_pose(self.episode_draws[i], self.camera_back)
        self.context_camera[i] = np.array([*pos, *rpy_from_quat(rot)], dtype=np.float32)
        if self.parts is not None:
            self.context_camera_box[i, :6] = self.context_camera[i]
            self.context_camera_box_target[i, :6] = self.context_camera[i]
            # Desk boxes: box 0 until the first target names its own box (the only box of
            # rung 1). MS6: the one heap bin.
            self.set_context_box(i, 0 if self.desk_boxes else int(self.destination_bins[i]))
            self.context_target[i] = 0.0
            self.marker_points[i] = math.nan
        mujoco.mj_forward(m, d)
        self.episode_length_buf[i] = 0
        if self.recorder is not None:
            self.recorder.begin(
                i,
                self._initial_state(i),
                parts=[p.name for p in self.parts] if self.parts is not None else None,
            )

    def _drop_heap(self, i: int) -> None:
        """Design section 6: a destination, a color per part, a drop on the desk or into the
        tray (``self.tray``), a settle."""
        m, d, h = self.models[i], self.datas[i], self.handles
        k = self.cfg.num_bricks
        zone = None
        if self.desk_boxes:
            # MS7a design, desk boxes: the boxes stand first, from the same per-reset rng, and
            # the heap drops on the tray footprint beside them, walls or not.
            if self.box_draw:
                n = self._rng.randint(_boxes.BOX_COUNT_MIN, self._box_count_max)
                poses, sizes, extra = _boxes.draw_boxes(self._rng, n, **self._box_draw_args)
                self.box_draw_rounds[i] = extra
                parked = [(BOX_PARK_X, 0.2 * j, 0.0) for j in range(n, self.desk_boxes)]
                self.place_desk_boxes(i, poses + parked, sizes)
                self.box_count[i] = n
            else:
                self.place_desk_boxes(i, _boxes.sample_boxes(self._rng, self.desk_boxes))
            n = int(self.box_count[i])
            if self.categories:
                sets = _boxes.category_map(self._rng, sizes, self.class_names, self._class_volumes)
                self.class_to_box[i] = [own[0] for own in sets]
            elif self.box_draw:
                self.class_to_box[i] = _boxes.fitted_class_map(
                    self._rng, sizes, self.class_names, self._class_volumes
                )
            else:
                self.class_to_box[i] = _boxes.class_map(self._rng, n, self.class_names)
            self.destination_bins[i] = torch.tensor(
                _boxes.part_destinations(
                    self.parts, self.class_to_box[i], self.class_names, self._class_of
                )
            )
            if self.categories:
                self.class_boxes[i] = sets
                self.destination_mask[i] = False
                for b, own in enumerate(self.part_box_sets(i)):
                    self.destination_mask[i, b, list(own)] = True
            zone = layout.tray_bounds()
        else:
            # MS6 rework section 6: heap mode has one bin, at y = 0.0. The release target,
            # the grader's bin centre and the built box are then the same box.
            self.destination_bins[i] = 0
        self._unpark(i, range(k))  # the last episode's parked parts
        self.emptied_ok[i] = False
        # Hold the arm where the reset left it while the heap settles; nothing is recorded.
        d.ctrl[list(h.arm_actuators)] = d.qpos[list(h.joint_qpos[:6])]
        d.ctrl[list(h.gripper_actuators)] = GRIPPER_OPEN_POS
        for b, part in enumerate(self.parts):
            rgba = layout.BRICK_RGBA[self._rng.choice(layout.BRICK_COLOR_ORDER)]
            hollow = rgba
            if self.stress.part_looks:
                rgba = draw_look(self._look_rng)
                shade = self._look_rng.uniform(*HOLLOW_SHADE)
                hollow = (*(shade * c for c in rgba[:3]), rgba[3])
            for g in h.body_geoms[b]:
                m.geom_rgba[g] = hollow if g in self._hollow_geoms else rgba
            # Parked far off the desk until its batch is released; nothing is there to hit.
            adr = h.brick_qpos[b]
            d.qpos[adr : adr + 3] = (HEAP_PARK_X, 0.1 * b, 0.0)
            d.qvel[h.brick_dof[b] : h.brick_dof[b] + 6] = 0.0
        # MS7f H1': the first TRAY_REFILL_START parts drop, the rest wait parked for refills.
        first = min(k, layout.TRAY_REFILL_START) if self.tray_refill else k
        self.pool[i] = list(range(first, k))
        self._park(i, self.pool[i])
        gap = self.stress.sparse_gap if self.stress is not None else 0.0
        if gap > 0:
            self._drop_sparse(i, gap)
        else:
            self._drop_batches(i, list(range(first)), zone, stacked=self.deep_tray)
        self._settle(i, stacked=self.deep_tray)

    def _drop_sparse(self, i: int, gap: float) -> None:
        """MS7j sparse scene: all parts in one batch, each upright on its base (identity
        quaternion, the part frame's z up) with the pose's yaw, its lowest point 5 mm over
        the tray floor. The floor is the desk at z = 0 for the shallow and the deep tray alike.
        ``sparse_turned`` lays some bricks on their top or their long side (``draw_turn``). The
        yawed footprint sets a part's clearance. The lowest point is read from the geoms, since a
        slope's hull is not centred."""
        m, d, h = self.models[i], self.datas[i], self.handles
        batch = list(range(len(self.parts)))
        self._unpark(i, batch)
        turned = self.stress.sparse_turned
        lies = [(1.0, 0.0, 0.0, 0.0)] * len(batch)
        if turned:
            lies = [draw_turn(self._look_rng, self.parts[b], turned) for b in batch]
        sides = [0.0 < abs(q[0]) < 1.0 for q in lies]
        sizes = [
            (self.parts[b].size[0], self.parts[b].size[2 if side else 1])
            for b, side in zip(batch, sides)
        ]
        radius = layout.SCATTER_MAX_RADIUS if self.stress.wide_area else math.inf
        poses = layout.sample_sparse_poses(self._rng, sizes, gap, radius)
        for b, lie in zip(batch, lies):
            adr = h.brick_qpos[b]  # apart: 40 parts in one place overflow the solver's memory
            d.qpos[adr : adr + 7] = (HEAP_PARK_X, 0.1 * b, 0.0, *lie)
        mujoco.mj_forward(m, d)
        for b, lie, (x, y, yaw) in zip(batch, lies, poses):
            geoms = [g for g in h.body_geoms[b] if "_under_" not in m.geom(g).name]
            rows = [(d.geom_xmat[g].reshape(3, 3), m.geom_aabb[g]) for g in geoms]
            low = min(
                d.geom_xpos[g][2] + (r @ a[:3])[2] - np.abs(r[2]) @ a[3:]
                for g, (r, a) in zip(geoms, rows)
            )
            adr = h.brick_qpos[b]
            d.qpos[adr : adr + 3] = (x, y, 0.005 + d.xpos[h.brick_bodies[b]][2] - low)
            turn = (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))
            d.qpos[adr + 3 : adr + 7] = quat_mul(turn, lie)
            d.qvel[h.brick_dof[b] : h.brick_dof[b] + 6] = 0.0
        mujoco.mj_forward(m, d)

    def _settle(self, i: int, stacked: bool) -> None:
        """HEAP_SETTLE_STEPS of physics with the arm held. A stacked pile (the MS7f deep tray,
        a refill) then settles on in HEAP_DROP_BATCH_STEPS chunks until no part in the tray
        moves faster than layout.STACKED_SETTLE_SPEED, for at most STACKED_SETTLE_MAX_STEPS."""
        m, d, h = self.models[i], self.datas[i], self.handles
        mujoco.mj_step(m, d, nstep=layout.HEAP_SETTLE_STEPS)
        extra = 0
        while stacked and extra < layout.STACKED_SETTLE_MAX_STEPS:
            speed = max(
                (
                    float(np.linalg.norm(d.qvel[h.brick_dof[b] : h.brick_dof[b] + 3]))
                    for b, body in enumerate(h.brick_bodies)
                    if not bool(self.parked[i, b]) and self._in_tray(d.xpos[body])
                ),
                default=0.0,
            )
            if speed <= layout.STACKED_SETTLE_SPEED:
                break
            mujoco.mj_step(m, d, nstep=layout.HEAP_DROP_BATCH_STEPS)
            extra += layout.HEAP_DROP_BATCH_STEPS

    def _drop_batches(self, i: int, parts: list[int], zone, stacked: bool) -> None:
        """Release ``parts`` in batches HEAP_DROP_BATCH_STEPS apart, each over points clear of
        one another, so the parts pile up instead of being written into each other in the air.

        A part's centre starts uniform in [HEAP_DROP_Z_MIN, HEAP_DROP_Z_MIN +
        HEAP_DROP_Z_PER_PART * len(parts)]. ``stacked`` (the MS7f deep tray and the refill)
        starts it instead with its lowest point up to STACKED_DROP_Z_SPAN over the top of the
        pile in the tray so far (``_pile_top``): a 150-part heap reaches over that fixed band,
        and a part started inside the pile is flung out of the tray."""
        m, d, h = self.models[i], self.datas[i], self.handles
        z_top = layout.HEAP_DROP_Z_MIN + layout.HEAP_DROP_Z_PER_PART * len(parts)
        for start in range(0, len(parts), layout.HEAP_DROP_BATCH):
            batch = parts[start : start + layout.HEAP_DROP_BATCH]
            self._unpark(i, batch)
            points = layout.sample_heap_batch(
                self._rng,
                self.bin_layouts[i],
                [self.parts[b].half_diagonal for b in batch],
                zone=zone,
                tray=self.tray,
            )
            top = 0.0
            if stacked:
                # _pile_top reads xpos: bring it to the qpos written since the last step, or the
                # first batch reads the parts' spawn poses (the model's qpos0) as a pile.
                mujoco.mj_forward(m, d)
                top = self._pile_top(i)
            for b, (x, y) in zip(batch, points):
                if stacked:
                    lo = max(layout.HEAP_DROP_Z_MIN, top + self.parts[b].half_diagonal)
                    z = self._rng.uniform(lo, lo + layout.STACKED_DROP_Z_SPAN)
                else:
                    z = self._rng.uniform(layout.HEAP_DROP_Z_MIN, z_top)
                adr = h.brick_qpos[b]
                d.qpos[adr : adr + 3] = (x, y, z)
                d.qpos[adr + 3 : adr + 7] = _random_quat(self._rng)
                d.qvel[h.brick_dof[b] : h.brick_dof[b] + 6] = 0.0
            mujoco.mj_forward(m, d)
            mujoco.mj_step(m, d, nstep=layout.HEAP_DROP_BATCH_STEPS)

    def _pile_top(self, i: int) -> float:
        """m: the highest point of the pile in the tray, each part's centre plus its half
        diagonal, over the parts in the tray (``layout.in_tray``); 0 with none."""
        d, h = self.datas[i], self.handles
        return max(
            (
                float(d.xpos[body][2]) + self.parts[b].half_diagonal
                for b, body in enumerate(h.brick_bodies)
                if not bool(self.parked[i, b]) and self._in_tray(d.xpos[body])
            ),
            default=0.0,
        )

    def _in_tray(self, pos) -> bool:
        return layout.in_tray(pos, self.tray_lean_deg, self.tray_wall_height)

    def _park(self, i: int, parts) -> None:
        """MS7f: park ``parts`` of env ``i`` at (HEAP_PARK_X, 0.1 * b, PARK_Z), still, with
        their colliders off and their gravity compensated, so they touch nothing and never
        fall. The next ``mj_forward`` or step moves their geoms."""
        m, d, h = self.models[i], self.datas[i], self.handles
        for b in parts:
            adr, dof = h.brick_qpos[b], h.brick_dof[b]
            d.qpos[adr : adr + 7] = (HEAP_PARK_X, 0.1 * b, PARK_Z, 1.0, 0.0, 0.0, 0.0)
            d.qvel[dof : dof + 6] = 0.0
            m.body_gravcomp[h.brick_bodies[b]] = 1.0
            geoms = list(h.body_geoms[b])
            m.geom_contype[geoms] = 0
            m.geom_conaffinity[geoms] = 0
            self.parked[i, b] = True

    def set_part_poses(self, i: int, poses: Sequence[tuple[float, float, float, float]]) -> None:
        """Stand part ``b`` of env ``i`` at ``poses[b]`` = (x, y, z, yaw), still, with a yaw-only
        quaternion and its collider and gravity back, then refresh env ``i``'s state and images."""
        m, d, h = self.models[i], self.datas[i], self.handles
        self._unpark(i, range(len(poses)))
        for b, (x, y, z, yaw) in enumerate(poses):
            adr, dof = h.brick_qpos[b], h.brick_dof[b]
            d.qpos[adr : adr + 7] = (x, y, z, math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0))
            d.qvel[dof : dof + 6] = 0.0
        mujoco.mj_forward(m, d)
        self._refresh([i], images=True)

    def _unpark(self, i: int, parts) -> None:
        """Give parked ``parts`` of env ``i`` their colliders and gravity back; they stay where
        they are until the caller places them."""
        m, h = self.models[i], self.handles
        for b in parts:
            if not bool(self.parked[i, b]):
                continue
            body, geoms = h.brick_bodies[b], list(h.body_geoms[b])
            m.body_gravcomp[body] = self._gravcomp[body]
            m.geom_contype[geoms] = self._contype[geoms]
            m.geom_conaffinity[geoms] = self._conaffinity[geoms]
            self.parked[i, b] = False

    def tray_parts(self, i: int) -> list[int]:
        """MS7f: env ``i``'s parts in the tray (``layout.in_tray``), parked parts never. The
        person who refills or clears the tray sees them, so this reads the simulator."""
        d, h = self.datas[i], self.handles
        return [
            b
            for b, body in enumerate(h.brick_bodies)
            if not bool(self.parked[i, b]) and self._in_tray(d.xpos[body])
        ]

    def tray_count(self, i: int) -> int:
        """MS7f H1': how many parts ``tray_parts`` finds."""
        return len(self.tray_parts(i))

    def refill_tray(self, i: int) -> int:
        """MS7f H1', a person's event between cycles (MS7f design 5.3): when
        layout.TRAY_REFILL_AT or fewer parts are in env ``i``'s tray and parts still wait, drop
        the next waiting parts in until TRAY_REFILL_START are in, or none wait. The drop is
        stacked (``_drop_batches``) and settles (``_settle``) with the arm held where it is.
        The event takes no control step: the episode's step count does not move. Returns
        the parts dropped, 0 with no event."""
        if not self.tray_refill or not self.pool[i]:
            return 0
        count = self.tray_count(i)
        if count > layout.TRAY_REFILL_AT:
            return 0
        n = min(layout.TRAY_REFILL_START - count, len(self.pool[i]))
        parts, self.pool[i] = self.pool[i][:n], self.pool[i][n:]
        self._drop_batches(i, parts, None, stacked=True)
        self._settle(i, stacked=True)
        self._refresh([i], images=True)
        return n

    def empty_full_boxes(self, i: int) -> list[tuple[int, list[int], list[bool]]]:
        """MS7f H2, a person's event between cycles (MS7f design 5.4): every desk box of env
        ``i`` whose parts at rest in it (``parts_resting_box``) sum a bounding volume of at
        least its interior volume over ``desk_boxes.BOX_VOLUME_PER_PART_VOLUME`` is emptied.
        The grader reads each of its parts at that moment (``per_brick_stowed``, at rest in a
        box of its own), then they are parked; ``emptied_ok`` keeps the grade for the episode's
        success. The person looks at the boxes, so this reads
        the simulator. Returns (box, parts, graded correct) per emptied box, in box order."""
        if not self.desk_boxes:
            return []
        resting = parts_resting_box(self)[i].tolist()
        own = per_brick_stowed(self)[i].tolist()
        out = []
        for j in range(int(self.box_count[i])):
            inside = [b for b, box in enumerate(resting) if box == j]
            load = sum(math.prod(self.parts[b].size) for b in inside)
            capacity = math.prod(self.desk_box_sizes[i, j]) / _boxes.BOX_VOLUME_PER_PART_VOLUME
            if inside and load >= capacity:
                out.append((j, inside, [bool(own[b]) for b in inside]))
                self.emptied_ok[i, inside] = torch.tensor([bool(own[b]) for b in inside])
                self._park(i, inside)
        if out:
            mujoco.mj_forward(self.models[i], self.datas[i])
            self._refresh([i], images=True)
        return out

    def stray_parts(self, i: int) -> list[int]:
        """MS7f stretch rule 2 (MS7f design 10.4): env ``i``'s parts at rest outside the tray
        and outside every desk box, no higher than layout.IN_TRAY_MAX_Z (on the desk, or on the
        floor under it); parked parts never. A person sees them, so this reads the simulator."""
        d, h, k = self.datas[i], self.handles, self.cfg.num_bricks
        boxed = parts_in_desk_boxes(self)[i].tolist() if self.desk_boxes else [False] * k
        out = []
        for b, body in enumerate(h.brick_bodies):
            if bool(self.parked[i, b]) or boxed[b] or self._in_tray(d.xpos[body]):
                continue
            speed = float(np.linalg.norm(d.qvel[h.brick_dof[b] : h.brick_dof[b] + 3]))
            if speed <= layout.STACKED_SETTLE_SPEED and d.xpos[body][2] <= layout.IN_TRAY_MAX_Z:
                out.append(b)
        return out

    def jaw_parts(self, i: int) -> list[int]:
        """MS7f stretch rule 3: the parts touching either finger of env ``i`` (the contacts)."""
        left = self.scene["finger_left_brick"]._force[i, 0]
        right = self.scene["finger_right_brick"]._force[i, 0]
        return [b for b in range(self.cfg.num_bricks) if left[b].any() or right[b].any()]

    def tray_top_parts(self, i: int) -> list[int]:
        """MS7f stretch rule 3: env ``i``'s parts over the tray higher than its walls."""
        d, h = self.datas[i], self.handles
        return [
            b
            for b, body in enumerate(h.brick_bodies)
            if not bool(self.parked[i, b])
            and self._in_tray(d.xpos[body])
            and d.xpos[body][2] > self.tray_wall_height
        ]

    def return_to_tray(self, i: int, parts) -> None:
        """MS7f stretch runs: a person puts ``parts`` back into env ``i``'s tray, a stacked
        drop and a settle with the arm held where it is (``refill_tray``'s). No control step."""
        if not parts:
            return
        self._drop_batches(i, list(parts), None, stacked=True)
        self._settle(i, stacked=True)
        self._refresh([i], images=True)

    def remove_parts(self, i: int, parts) -> None:
        """MS7f stretch rule 1: a person takes ``parts`` off env ``i``'s desk; they stay parked."""
        self._park(i, parts)
        mujoco.mj_forward(self.models[i], self.datas[i])
        self._refresh([i], images=True)

    def _initial_state(self, i: int) -> dict[str, np.ndarray]:
        d, h, bl = self.datas[i], self.handles, self.bin_layouts[i]
        state = {
            "robot_joint_position": d.qpos[list(h.joint_qpos)].astype(np.float32),
            "robot_joint_velocity": d.qvel[list(h.joint_dof)].astype(np.float32),
            "robot_root_pose": np.concatenate([d.xpos[h.base_body], d.xquat[h.base_body]]).astype(
                np.float32
            ),
            "robot_root_velocity": np.zeros(6, dtype=np.float32),
            "brick_root_pose": np.stack([d.qpos[a : a + 7] for a in h.brick_qpos]).astype(
                np.float32
            ),
            "brick_root_velocity": np.stack([d.qvel[a : a + 6] for a in h.brick_dof]).astype(
                np.float32
            ),
            "bin_layout": np.array([bl.bin_x, *bl.bin_ys], dtype=np.float32),
        }
        if self.desk_boxes:
            # One destination per part and every box pose, so forensics rebuild the scene.
            state["destination_bin"] = self.destination_bins[i].numpy().astype(np.int64)
            state["desk_box_poses"] = self.desk_box_poses[i].astype(np.float32)
            if self.box_draw:
                state["desk_box_sizes"] = self.desk_box_sizes[i].astype(np.float32)
                state["box_count"] = np.array([self.box_count[i]], dtype=np.int64)
                state["box_draw_rounds"] = np.array([self.box_draw_rounds[i]], dtype=np.int64)
            state["class_to_box"] = self.class_to_box[i].copy()
            if self.categories:  # MS7f: every box of each category, (C, M) in class_names order
                mask = np.zeros((len(self.class_names), self.desk_boxes), dtype=bool)
                for c, own in enumerate(self.class_boxes[i]):
                    mask[c, list(own)] = True
                state["class_box_mask"] = mask
        elif self.parts is not None:
            state["destination_bin"] = np.array([int(self.destination_bins[i])], dtype=np.int64)
        return state

    def _refresh(self, ids, images: bool) -> None:
        h = self.handles
        robot = self.scene["robot"]
        left = self.scene["finger_left_brick"]._force
        right = self.scene["finger_right_brick"]._force
        force = np.zeros(6)
        for i in ids:
            m, d = self.models[i], self.datas[i]
            robot.refresh(i)
            for b, body in enumerate(h.brick_bodies):
                brick = self.scene[f"brick_{b}"]
                brick._pos[i] = d.xpos[body]
                brick._quat[i] = d.xquat[body]
                brick._vel[i] = d.qvel[h.brick_dof[b] : h.brick_dof[b] + 3]
            left[i] = 0.0
            right[i] = 0.0
            for k in range(d.ncon):
                con = d.contact[k]
                geoms = (con.geom1, con.geom2)
                for side, finger in enumerate(h.finger_geoms):
                    if geoms[0] in finger or geoms[1] in finger:
                        other = geoms[1] if geoms[0] in finger else geoms[0]
                        b = self._geom_part.get(other)
                        if b is not None:
                            mujoco.mj_contactForce(m, d, k, force)
                            world = con.frame.reshape(3, 3).T @ force[:3]
                            (left if side == 0 else right)[i, 0, b] += world
            if images and self.cameras:
                if self.cfg.frame_jitter:
                    self.jitter_overhead(i)
                self._wrist[i] = self._render(i, self._cam_wrist)
                self._overhead[i] = self._render(i, self._cam_overhead)
                if self.parts is not None:
                    r = self.renderers[i]
                    r.enable_depth_rendering()
                    try:
                        r.update_scene(d, camera=self._cam_overhead)
                        depth_m = r.render()
                    finally:
                        r.disable_depth_rendering()
                    self._depth[i] = noisy_depth_mm(depth_m, self._overhead[i], self._np_rng)
        if self.parts is None:
            # MS4 c2 design 5.2 and 5.3: the privileged channel after the forces and the brick
            # states are current, because the target rule reads both. A heap has no privileged
            # channel (the loop below is a no-op for it), so skip these two grader passes.
            stowed = per_brick_stowed(self)
            held = held_brick_from_forces(
                torch.from_numpy(left).norm(dim=-1).squeeze(1),
                torch.from_numpy(right).norm(dim=-1).squeeze(1),
                min_force=HELD_MIN_FORCE,
            )
        nb = self.cfg.num_bricks
        if self.parts is None:
            for i in ids:
                d = self.datas[i]
                row = self.context_privileged[i]
                row[:] = 0.0
                for b, adr in enumerate(h.brick_qpos):
                    row[9 * b : 9 * b + 3] = d.qpos[adr : adr + 3]
                    row[9 * b + 3 : 9 * b + 9] = _rot6(d.qpos[adr + 3 : adr + 7])
                brick_pos = torch.stack(
                    [self.scene[f"brick_{b}"].data.root_pos_w[i] for b in range(nb)]
                )
                # The PICK POINT, not the tool body: `EnvOracle._next_brick` takes its nearest
                # candidate by the distance from `SceneSnapshot.pick_point`, which is the tool
                # body plus the rotated PICK_OFFSET_MEASURED. The two agree only with a level
                # tool and part by ~3 cm at a tilted approach, which flips this one-hot on near
                # ties -- a mislabelled target in the channel the policy is asked to read.
                pick_point_xy = (
                    robot.data.body_pos_w[i, h.tool_body]
                    + quat_apply(robot.data.body_quat_w[i, h.tool_body], _PICK_OFFSET)
                )[:2]
                target = target_brick(
                    int(held[i]),
                    brick_pos,
                    pick_point_xy,
                    stowed[i],
                    layout.top_down_x_limit(self.bin_layouts[i]),
                )
                if target >= 0:
                    row[54 + target] = 1.0
                row[60 : 60 + nb] = stowed[i].numpy().astype(np.float32)
