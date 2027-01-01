"""The rig as the loop needs it (MS5 design sections 4.1 and 7.1): the calibrated geometry in
one JSON file, and the episode sheet's box draw with labels a rig can perceive. Stdlib and
``core`` only.

Box labels. The simulator knows box j by index; on the desk the four near-black boxes look
alike. So the sheet and the loop both label boxes by where they stand. Boxes 0 and 2 stand on
the +y side and boxes 1 and 3 on the -y side, as ``desk_boxes.sample_boxes`` places them, and
on each side the box with the smaller x takes the lower label. Two boxes of one side never
share an x: the side band is 4 cm deep in |y| and a box is 10 cm across, so their centres
differ by more than a box width in x. The sheet relabels its draw by this rule and carries
the class map through the relabeling, which keeps the class map uniform over the boxes. The
loop labels the perceived boxes by the same rule (``label_boxes``); the sheet is never a loop
input.
"""

from __future__ import annotations

import json
import math
import random
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

from maker_arm_lab.core import cameras, desk_boxes
from maker_arm_lab.core.parts import BASE_CLASSES
from maker_arm_lab.core.profile import load_profile

NUM_BOXES = 4
NUM_MOTORS = 7
"""Six arm joints and the gripper, the order of ``maker_arm_rs.profile()["joints"]``."""
CAP_KEYS = ("tau_max", "kp", "kd")
"""The profile keys ``caps`` scales. The error clamp ``e_max`` follows kp (``capped_e_max``)."""
ARM_DOF = 6
E_MAX_DEFAULT_RAD = 0.03
"""The SDK's default error clamp per arm joint (``TrackingParams::default().e_max``,
INITIAL there); ``tests/test_real_rig.py`` pins it to the SDK's behaviour."""
CALIBRATION_KEYS = ("direction", "offset")
JOINT_ZERO_MAX_RAD = 0.2
"""The largest ``joint_zeros`` entry, 11 degrees. The first arm's largest is 5.1 degrees, and a list
in degrees does not pass."""
PART_SIZE_TOL_M = 0.001
"""How far a detection's footprint may be from one of ``RigConfig.parts``. Two bricks of the worker's
catalogue are 8 mm apart."""


@dataclass(frozen=True)
class RigConfig:
    """The rig's geometry and the arm session's settings. Every pose is in the arm's base
    frame; camera poses are world from camera, ROS optical frame, (w, x, y, z)."""

    overhead_pos: tuple[float, float, float] = tuple(cameras.OVERHEAD_CAM_POS)  # INITIAL: A2
    overhead_quat: tuple[float, float, float, float] = tuple(
        cameras.OVERHEAD_CAM_ROT
    )  # INITIAL: A2
    overhead_k: tuple[float, ...] | None = None
    """None: Conduit's ``camera/wide/camera_info`` gives it (P6 measures it). A K given here is
    in the ROS/OpenCV convention (the centre of pixel (0, 0) at (0, 0)); ``Pinhole.from_ros_k``
    reads it."""
    overhead_size: tuple[int, int] | None = None
    overhead_device: str | None = None
    """The V4L2 device of a USB overhead camera. None: the overhead camera is the phone's Conduit
    stream. The kit's two cameras have the same name and serial number, so name each by its port
    (``/dev/v4l/by-path/...``) and leave it there. A USB camera needs ``overhead_k`` and
    ``overhead_size`` (``scripts/real_wrist_intrinsics.py --camera overhead``)."""
    overhead_dist: tuple[float, ...] | None = None
    """OpenCV's five distortion coefficients of the USB overhead camera, of the same script. None:
    the frames are not undistorted."""
    overhead_ref: str | None = None
    """The file of edges that stand still to the arm (``real.stand.StandReference``), taken with
    ``overhead_pos`` and ``overhead_quat``. Each look then corrects the camera's place by them, for a
    stand that bends. None: the camera stands where these two say."""
    overhead_back_m: float = cameras.OVERHEAD_B2_BACK_M
    """The target view's shift back from the nominal camera, m: the release lean's B2 view the
    policy trained on. 0.0 is the MS7d camera."""
    wrist_k: tuple[float, ...] | None = None
    """None: the wrist source already serves the simulated wrist view (the twin, wave 2). A K
    given here is in the ROS/OpenCV convention (the centre of pixel (0, 0) at (0, 0)); read it
    with ``Pinhole.from_ros_k``."""
    wrist_size: tuple[int, int] | None = None
    wrist_dist: tuple[float, ...] | None = None
    """OpenCV's five distortion coefficients of the wrist camera
    (``scripts/real_wrist_intrinsics.py``). None: the frames are not undistorted."""
    wrist_rot: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)  # INITIAL: A2 hand-eye
    """The real wrist camera's axes in the simulated mount's frame (``robots.frames``)."""
    wrist_pos: tuple[float, float, float] | None = None
    """m: the real wrist camera's position in ``link_007``, of the same hand-eye fit. The first arm's
    is in ``docs/ms5-production-desk.md``, 5.6. None is the simulated mount's, about 70 mm away."""
    wrist_latency_s: float = 0.0
    """s: how long after its exposure a wrist frame arrives, 0.027 for the first arm's camera
    (``docs/ms5-production-desk.md``, 6.6). ``RealEnv`` takes the arm's pose of the exposure for the
    frame: at 0.1 m/s, 0.027 s are 3 mm."""
    wrist_device: str = "/dev/video0"  # INITIAL: A2 confirms the UVC device
    can_interface: str = "can0"
    rt: tuple[int, int] | None = (80, 5)
    """SCHED_FIFO priority and core of the SDK loop: the Thor's T2 setting."""
    tracking_params: dict = field(default_factory=lambda: {"tau_th": [2.0] * 6})  # INITIAL: A1
    tray_lean_deg: float = 30.0
    tray_walls: bool = True
    """Whether the tray stands on the desk. False on a bare desk: the selector then refuses no grip for
    a wall."""
    desk_z: float = 0.0
    """m: the desk top's z in the arm's base frame, measured on the rig. It is negative where the
    base stands over the desk, as on a mounting plate. ``RealEnv`` counts heights from it, and
    ``scripts/real_eval_heap.py`` takes it out for the policy (``core.loop.LevelDesk``)."""
    keep_in: tuple[float, float, float, float] | None = None
    """m: ``(x_lo, x_hi, y_lo, y_hi)`` in the arm's base frame, where the whole hand must stay in
    every commanded row (``real.env.HAND_POINTS_M``). ``RealEnv`` holds the arm and ends the run
    before it sends a row outside. Set it where a wall or a display stands near the arm. The elbow
    is not checked. None sets no bound."""
    tray_centre: tuple[float, float] = (0.195, 0.0)  # INITIAL: task 9 measures it
    tray_interior: tuple[float, float] = (0.13, 0.20)  # INITIAL: task 9 measures it
    tray_floor_z: float = 0.0  # INITIAL: task 9 measures it
    """The tray's floor above the desk, m (``floor_z`` is its z in the base frame)."""
    box_interior: tuple[float, float, float] = desk_boxes.interior(4)  # INITIAL: task 9
    box_wall: float = 0.005  # INITIAL: plan task 9 measures it; the real boxes have 1-2 mm walls
    ipad_z: float = 0.0061  # INITIAL: task 9 measures it
    """The iPad's screen glass above the desk, m (``glass_z`` is its z in the base frame). The
    tray interior is (x, y) in the base frame; the tray stands at ``tray_centre``."""
    tag_offset: tuple[float, float, float] | None = None
    """The gripper tag's centre in the ``grasp_center`` frame, m (``scripts/real_register_base.py``
    writes it; sensing-owned). None until the base is registered."""
    tag_id: int | None = None
    """The gripper tag's 36h11 id. ``real.perceive.RealMarker`` looks for this tag in the overhead
    frames, and ``tag_offset`` tells it where the arm holds the tag."""
    caps: dict | None = None
    """The session's reduced caps: ``{"tau_max": [7], "kp": [7], "kd": [7]}``, each a scale in
    (0, 1] of ``maker_arm_rs.profile()``'s per-joint value (``reduced_profile``). None, or a
    key left out, keeps the profile's value. The exposure steps of the MS5 sessions set it."""
    calibration: dict | None = None
    """The motor to URDF map: ``{"direction": [7], "offset": [7]}``, joint = direction *
    (motor - offset). None keeps the profile's identity map (session 2 measures it). Only the
    identity is accepted until the profile's limits are re-expressed in joint coordinates."""
    gripper_map: tuple[float, float] | None = None
    """The gripper's motor angle to jaw gap line, ``gap = a * angle + b`` in m, from the
    caliper (``scripts/real_gripper_map.py``). None keeps the provisional map of
    ``core.profile`` (``real.arm.jaw_fraction``)."""

    parts: tuple[tuple[float, float], ...] | None = None
    """m: the footprints, length and width, of the parts that lie on the desk. What the worker finds in
    another size is then no part (``may_lie``). In the tenth run of the first arm (2027-01-01) the
    shadow beside a box read as a brick of 4 by 10 studs, and the hand went there after both real
    bricks were away. None takes every size."""

    joint_zeros: tuple[float, ...] | None = None
    """rad: each arm joint's true angle less the angle that the arm reports, six values. None is all
    0. The true angles are the URDF's, so the FK of a reported angle is wrong by these. The first
    arm's are in ``docs/ms5-production-desk.md``, 5.6. The arm keeps its own angles, which its
    dynamics model was fitted on: ``RealEnv`` adds the zeros to what it reads and takes them out of
    what it commands, and ``scripts/real_register_base.py`` adds them to its pairs."""
    jaw_open: float | None = None
    """m: the position of one jaw, half the gap, with the arm's jaws fully open, as the serve
    daemon reports it. The loop fits the URDF's travel into it (``real.arm.arm_jaw``). None, for
    the simulator only, is the URDF's own."""

    @property
    def zeros(self) -> tuple[float, ...]:
        """rad: ``joint_zeros``, with six 0 for None."""
        return (0.0,) * ARM_DOF if self.joint_zeros is None else self.joint_zeros

    def may_lie(self, size) -> bool:
        """Whether a detection of this (length, width, ...) is one of ``parts``. The worker sends the
        size of a brick in its catalogue, so the two agree to ``PART_SIZE_TOL_M``."""
        return self.parts is None or any(
            math.dist(size[:2], part) <= PART_SIZE_TOL_M for part in self.parts
        )

    @property
    def base_z(self) -> float:
        """m: the height of the arm's base origin over the desk top, ``mj.env``'s ``base_z``."""
        return 0.0 - self.desk_z

    @property
    def floor_z(self) -> float:
        """m: the tray floor's z in the arm's base frame."""
        return self.desk_z + self.tray_floor_z

    @property
    def glass_z(self) -> float:
        """m: the iPad glass's z in the arm's base frame, at the tray spot."""
        return self.desk_z + self.ipad_z

    @classmethod
    def from_json(cls, path) -> RigConfig:
        """The rig at ``path``. ValueError for an unknown key, a ``gripper_map`` that is
        not two finite numbers with a nonzero slope, ``joint_zeros`` that are not six small
        angles, a ``keep_in`` that is not two ranges, or ``parts`` that are not footprints."""
        data = json.loads(Path(path).read_text())
        unknown = set(data) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown rig keys {sorted(unknown)}")
        if data.get("gripper_map") is not None:
            check_gripper_map(data["gripper_map"])
        if data.get("joint_zeros") is not None:
            check_joint_zeros(data["joint_zeros"])
        if data.get("keep_in") is not None:
            check_keep_in(data["keep_in"])
        if data.get("parts") is not None:
            check_parts(data["parts"])
        return cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in data.items()})

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)


def check_gripper_map(value) -> tuple[float, float]:
    """``gap = a * angle + b`` as ``(a, b)``; ValueError unless both are finite numbers and
    ``a != 0`` (a flat line cannot be inverted to a command, ``real.arm.gripper_angle_of``)."""
    if isinstance(value, (str, bytes)) or not hasattr(value, "__len__") or len(value) != 2:
        raise ValueError(f"gripper_map needs [a, b], got {value!r}")
    for i, v in enumerate(value):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise ValueError(f"gripper_map[{i}] = {v!r} is not a finite number")
    if value[0] == 0:
        raise ValueError("gripper_map has slope a = 0: the line cannot be inverted")
    return float(value[0]), float(value[1])


def check_joint_zeros(value) -> None:
    """ValueError unless ``value`` is six finite numbers within ``JOINT_ZERO_MAX_RAD`` of 0."""
    if isinstance(value, (str, bytes)) or not hasattr(value, "__len__") or len(value) != ARM_DOF:
        raise ValueError(f"joint_zeros needs {ARM_DOF} values, got {value!r}")
    for i, v in enumerate(value):
        number = isinstance(v, (int, float)) and not isinstance(v, bool)
        if not number or not abs(v) <= JOINT_ZERO_MAX_RAD:
            raise ValueError(
                f"joint_zeros[{i}] = {v!r} is not within {JOINT_ZERO_MAX_RAD} rad of 0"
            )


def check_keep_in(value) -> None:
    """ValueError unless ``value`` is ``[x_lo, x_hi, y_lo, y_hi]``, finite, each low under its high."""
    if isinstance(value, (str, bytes)) or not hasattr(value, "__len__") or len(value) != 4:
        raise ValueError(f"keep_in needs [x_lo, x_hi, y_lo, y_hi], got {value!r}")
    for i, v in enumerate(value):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise ValueError(f"keep_in[{i}] = {v!r} is not a finite number")
    if value[0] >= value[1] or value[2] >= value[3]:
        raise ValueError(f"keep_in {value!r} has an empty range")


def check_parts(value) -> None:
    """ValueError unless ``value`` is ``[[length, width], ...]``: one pair at least, each of finite
    numbers with 0 < width <= length."""
    if isinstance(value, (str, bytes)) or not hasattr(value, "__len__") or not len(value):
        raise ValueError(f"parts needs [[length, width], ...], got {value!r}")
    for i, pair in enumerate(value):
        good = isinstance(pair, (list, tuple)) and len(pair) == 2
        good = good and all(
            isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
            for v in pair
        )
        if not good or not 0 < pair[1] <= pair[0]:
            raise ValueError(f"parts[{i}] = {pair!r} is not a length and a width in m")


def _seven(name: str, values) -> list[float]:
    if isinstance(values, (str, bytes)) or len(values) != NUM_MOTORS:
        raise ValueError(f"{name} needs {NUM_MOTORS} values, got {values!r}")
    out = []
    for i, v in enumerate(values):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise ValueError(f"{name}[{i}] = {v!r} is not a finite number")
        out.append(float(v))
    return out


def reduced_profile(rig: RigConfig) -> dict:
    """``maker_arm_rs.profile()`` with the rig's ``caps`` scaling each joint's ``tau_max``,
    ``kp`` and ``kd`` (the controller's ``e_max`` follows kp: ``session_tracking_params``) and
    its ``calibration`` setting each joint's ``direction`` and
    ``offset``, which for now must be the identity (direction 1, offset 0): the profile's
    limits are still the motor frame's. A scale outside (0, 1], a non-identity calibration or
    an unknown key raises ValueError naming it (a group
    that is not an object, TypeError); the SDK
    checks the result again when the arm connects (``Arm.sim``, ``Arm.socketcan``)."""
    profile = load_profile()
    joints = profile["joints"]
    for group, allowed, value in (
        ("caps", CAP_KEYS, rig.caps),
        ("calibration", CALIBRATION_KEYS, rig.calibration),
    ):
        if value is None:
            continue
        if not isinstance(value, dict):
            raise TypeError(f"{group} must be an object, got {value!r}")
        unknown = sorted(set(value) - set(allowed))
        if unknown:
            raise ValueError(f"{group} has unknown keys {unknown}; allowed {list(allowed)}")
    for key, scales in (rig.caps or {}).items():
        for i, s in enumerate(_seven(f"caps.{key}", scales)):
            if not 0.0 < s <= 1.0:
                raise ValueError(f"caps.{key}[{i}] = {s} is outside (0, 1]")
            joints[i][key] = float(joints[i][key]) * s
    identity = {"direction": 1.0, "offset": 0.0}
    for key, values in (rig.calibration or {}).items():
        for i, v in enumerate(_seven(f"calibration.{key}", values)):
            if v != identity[key]:
                raise ValueError(
                    f"calibration.{key}[{i}] = {v}: only the identity calibration is accepted "
                    "while the profile's joint limits (q_lo, q_hi) are still in the motor frame; "
                    "the SDK clamp and check_traj read them as joint coordinates, so resolve "
                    "the limit frame first"
                )
            joints[i][key] = v
    return profile


def _kp_scales(caps: dict | None) -> list[float]:
    if caps is not None and not isinstance(caps, dict):
        raise TypeError(f"caps must be an object, got {caps!r}")
    if not caps or "kp" not in caps:
        return [1.0] * NUM_MOTORS
    scales = _seven("caps.kp", caps["kp"])
    for i, s in enumerate(scales):
        if not 0.0 < s <= 1.0:
            raise ValueError(f"caps.kp[{i}] = {s} is outside (0, 1]")
    return scales


def capped_e_max(kp_scales: Sequence[float] | None) -> list[float]:
    """The error clamp per arm joint that keeps the spring ceiling ``kp * e_max`` at the
    profile's (ruling R33): ``E_MAX_DEFAULT_RAD / kp_scale``. A reduced kp alone would also
    cut the most torque the spring can add to the gravity feed-forward, by the same scale, and
    an arm whose model is light then sags to its limit (at kp 0.25 the bench's j2 ran 1.5 rad
    with the model's mass at 0.65 of the plant's). The reduced ``tau_max`` still bounds the
    command. None: the profile's kp (scale 1)."""
    scales = [1.0] * NUM_MOTORS if kp_scales is None else list(kp_scales)
    return [E_MAX_DEFAULT_RAD / float(s) for s in scales[:ARM_DOF]]


def session_tracking_params(rig: RigConfig, params: dict) -> dict:
    """``params`` (the rig's ``tracking_params`` with any override) with ``e_max`` set by
    ruling R33 from the rig's ``caps.kp`` (``capped_e_max``). An explicit ``e_max`` (six
    values) wins only where it does not exceed that; past it, ValueError naming the joint."""
    out = dict(params)
    cap = capped_e_max(_kp_scales(rig.caps))
    if "e_max" not in out:
        out["e_max"] = cap
        return out
    given = out["e_max"]
    if isinstance(given, (str, bytes)) or not hasattr(given, "__len__") or len(given) != ARM_DOF:
        raise ValueError(f"e_max needs {ARM_DOF} values, got {given!r}")
    for j, (v, c) in enumerate(zip(given, cap)):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise ValueError(f"e_max[{j}] = {v!r} is not a finite number")
        if v > c * (1.0 + 1e-12):
            raise ValueError(
                f"e_max[{j}] = {v} exceeds {c:.6g} rad, {E_MAX_DEFAULT_RAD} over the joint's kp "
                "scale: past it the spring could push more than the profile's kp * e_max"
            )
    out["e_max"] = [float(v) for v in given]
    return out


def fold_box_yaw(yaw: float) -> float:
    """A square box's yaw in [-pi/4, pi/4): every quarter turn looks the same."""
    return (float(yaw) + math.pi / 4.0) % (math.pi / 2.0) - math.pi / 4.0


def label_boxes(poses: Sequence[Sequence[float]]) -> list[tuple[float, float, float]]:
    """The four (x, y, yaw) poses in label order: +y near, -y near, +y far, -y far. Raises
    ValueError unless exactly two boxes stand on each side."""
    if len(poses) != NUM_BOXES:
        raise ValueError(f"expected {NUM_BOXES} boxes, got {len(poses)}")
    boxes = [tuple(float(v) for v in p) for p in poses]
    plus = sorted((p for p in boxes if p[1] > 0.0), key=lambda p: p[0])
    minus = sorted((p for p in boxes if p[1] <= 0.0), key=lambda p: p[0])
    if len(plus) != 2 or len(minus) != 2:
        raise ValueError(f"expected two boxes on each side, got {len(plus)} and {len(minus)}")
    return [plus[0], minus[0], plus[1], minus[1]]


def episode_sheet(seed: int, episode: int) -> dict:
    """One real episode's sheet: the four box poses the operator places, in label order, and
    the class map over those labels, drawn with the simulator's own rules from
    ``random.Random(f"ms5-sheet:{seed}:{episode}")``."""
    rng = random.Random(f"ms5-sheet:{seed}:{episode}")
    drawn = [tuple(float(v) for v in p) for p in desk_boxes.sample_boxes(rng, NUM_BOXES)]
    classes = desk_boxes.class_map(rng, NUM_BOXES)
    labelled = label_boxes(drawn)
    label_of = [labelled.index(p) for p in drawn]
    return {
        "seed": seed,
        "episode": episode,
        "box_poses": [list(p) for p in labelled],
        "class_to_box": [label_of[b] for b in classes],
        "classes": list(BASE_CLASSES),
    }
