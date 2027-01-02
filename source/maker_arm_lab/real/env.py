"""``RealEnv``: the real arm and rig behind the env surface ``core/loop.py`` reads (MS5 design
section 4.3).

One env, the MS7d scene: the tray, four desk boxes, the continuous gripper and the 16-wide
``camera_box_target`` context. Names and shapes are ``mj.env``'s (its module docstring lists
them), so the loop, ``OracleRig`` and the scripts run unchanged:

- measured: ``scene["robot"].data`` from the arm's snapshot and FK (the tool body is the only
  body, index 0), ``obs_buf["images"]`` from the two sources, ``arm_torques(i)``;
- served: ``obs_buf["context"]`` (the camera row, the perceived box of the target's class and
  the loop's target row), ``stamp_markers()``, ``set_context_box(i, box)``,
  ``marker_points``, ``target_part``;
- configured: ``parts`` (placeholder slots), ``class_to_box`` (the episode sheet's), ``tray``,
  ``tray_lean_deg``, ``desk_boxes``, ``destination_bins``, ``stow_half_extents``;
- blind: ``scene["brick_b"]`` parked at ``perception.PARKED_CENTRE`` and at rest, zero finger
  forces, NaN ``desk_box_poses`` and a success term that never fires. A rig has no simulator
  truth: the loop's metrics and the rig's episode stats read these and count no stow. The
  operator counts the boxes (MS5 design section 7.1); the loop's census gives the cycles.

Heights. The world of the loop has its z = 0 on the desk top, as the simulator's does, and the
arm's base origin stands ``base_z`` m over it (``RigConfig.desk_z``, negated). So the loop's desk
constants hold on any mounting plate. The FK, the marker and ``context_target`` count from the
desk. The rig JSON, ``served_rows`` and every pose on the perception worker's wire stay in the
arm's base frame, and ``real.perceive`` lifts the worker's points by ``base_z``.

The loop's perception is ``perception_backend`` (``real.perceive.RealPerception``), which the
caller sets once the worker client exists (``core.loop.backend_of``).

``step`` runs the simulator's command path (the SDK clamp on the six arm targets, the gap to
an opening fraction), pushes one row due one period ahead on the arm clock, waits for the next
tick and observes. After its last row the plan holds it, so a stalled loop holds the arm where
the last command put it, as the lockstep simulator's time stands still. ``dilation`` below 1
stretches the period (0.5 runs 15 steps a second, MS5 design section 8). The overhead view is the
one the policy learned, ``overhead.emulates`` (``camera_model.OverheadView``): the marker projects
through its camera, and the context's camera row holds the position that the policy's
demonstrations gave with it.

Every step checks the watchdogs of MS5 design section 8. One that trips calls ``trip``: the
arm holds (``arm.hold``) and ``EvalFailure("watchdog_<reason>")`` ends the run; a step after
that raises at once and pushes nothing. The arm's state is checked before the push, so a
faulted arm or a stopped SDK loop gets no row, and a push that raises holds the same way.

Frame age is checked at every policy call. ``step`` observes both frames after its tick, and
``stamp_markers``, which ``core.loop`` calls right before every policy call, observes them
again: a perception tick may run up to 1 s between the two, so only the second check bounds
the age of the view the policy reads. A frame that fails either check is never copied into
``obs_buf``, so the policy never reads a stale view. A stale frame pauses the run instead of
ending it: the env pushes nothing, so the arm holds its last row as it does through a
perception tick, and it polls the sources (and the arm's state) until both frames are fresh
again. A pause that outlasts ``STALE_WAIT_S`` trips. The pacer restarts after a pause, so the
wait does not count toward a tick's cap; ``stale_pauses`` keeps each pause's length. The
Conduit stream over the home Wi-Fi drops past 300 ms about once every few minutes (the full
wrist pass of 2026-10-09), so a trip on the first stale frame ended nearly every episode. The perception backend reads
the frames observed at the step (``overhead_frame``, ``wrist_frame``); the policy may read
newer ones, which is harmless because the arm holds its last row during the perception tick.
The one exception is ``class_views``' third wrist view (MS7d L5), a second look at the part
between the jaws: it reads the newest wrist frame (``wrist_frame(latest=True)``) under the
same age check, so it is not the frame the lift call classified.

Frame age, a declared decision: ``FRAME_AGE_CAP_S`` counts from a frame's arrival on this
host's monotonic clock, not from its capture stamp. A capture-stamp age needs the
iPhone-to-Thor clock offset that the P7 read measures, so the capture-to-arrival latency is
not inside the 300 ms cap until wave 2 revisits it with the P7 numbers. The same cap, counted
the same way, applies to the wrist frame.
"""

from __future__ import annotations

import math
import random
import re
import time
import types
import xml.etree.ElementTree as ET
from collections import deque
from collections.abc import Callable
from functools import partial

import numpy as np
import torch

from maker_arm_lab.assets.urdf_prep import (
    ARM_JOINT_NAMES,
    GRIPPER_JOINT_NAMES,
    VENDORED_URDF,
    arm_joint_limits,
)
from maker_arm_lab.core import cameras, layout, overlay
from maker_arm_lab.core import desk_boxes as _boxes
from maker_arm_lab.core import dynamics_model as dm
from maker_arm_lab.core import profile as _profile
from maker_arm_lab.core.eval_loop import EvalFailure
from maker_arm_lab.core.global_ik import GlobalIK
from maker_arm_lab.core.parts import Part
from maker_arm_lab.core.perception import PARKED_CENTRE
from maker_arm_lab.core.quat import rpy_from_quat
from maker_arm_lab.mj.context_names import CONTEXT_CAMERA_NAMES, CONTEXT_DIMS, base_frame_rows
from maker_arm_lab.real import camera_model, loop_record, pacing
from maker_arm_lab.real.arm import (
    arm_jaw,
    contact_residual,
    gripper_angle_of,
    jaw_fraction,
    pick_jacobian,
    pick_point,
    reference_acceleration,
    urdf_jaw,
)
from maker_arm_lab.real.frames import FrameBundle
from maker_arm_lab.real.perceive import camera_block
from maker_arm_lab.real.rig import NUM_BOXES, RigConfig
from maker_arm_lab.robots.frames import (
    GRIPPER_OPEN_POS,
    JAW_FULL_GAP,
    TOOL_BODY,
    WRIST_CAM_POS_IN_WRIST,
    WRIST_CAM_ROT_IN_WRIST,
)

FRAME_AGE_CAP_S = 0.300
"""MS5 design section 8: a frame older than this (since its arrival) at a policy call holds.
Checked when ``step`` observes the frames and again in ``stamp_markers``, right before the
policy call."""
PICK_FLOOR_MARGIN_M = 0.005  # INITIAL: A0 sets it on the real desk
"""m under the desk plane the FK pick point may reach before the floor watchdog holds."""
FIRST_FRAME_TIMEOUT_S = 5.0
STALE_WAIT_S = 2.0
"""The longest pause a stale frame may hold the run for before it trips (owner, 2026-10-09)."""
STALE_POLL_S = 0.01
TAG_STILL_S = 0.5
"""How long the gripper tag must have stood still before a frame may be compared with the FK: the
frame's age cap plus 0.2 s for the way from the phone, which the age does not count."""
TAG_STILL_M = 0.002
"""m: how far the FK tag centre may have moved in that time."""
TOOL_TRACK_S = 1.0
"""How long the tool's poses are kept for ``wrist_camera_header``: a frame may be as old as the age
cap and its way from the camera, and the last step may be older than its period."""
LOOK_AGAIN_EVERY = 5
"""Control steps between two looks at an area that the arm hides (``core.loop``'s look again). The
perceiver puts a look off while the arm hides too much (``perceive.FEW_HIDDEN``)."""
LOOK_AGAIN_STEPS = 60
"""How long the loop looks again before the run ends. The policy has no target then and hovers over
the area. In a rehearsal the simulator's 300 steps held the arm up for a minute after the last brick.
A brick that was seen once is remembered under the arm, so little is lost."""
OVERHEAD_SPAN_S = 0.2
"""How old an overhead frame can be when it arrives (``RealEnv.overhead_arm``)."""
SLOT_PART = Part("rig_slot", "brick", 0, 0, (0.008, 0.008, 0.008), False, 0.0)
"""What every slot names: a rig knows no catalog part per slot. Only the blind metrics and the
payload read it."""


HAND_POINTS_M = np.array(
    [
        (x, side * y, z)
        for x, y, z in (
            (-0.062, 0.069, -0.120),
            (-0.058, 0.078, -0.106),
            (-0.058, 0.079, -0.120),
            (-0.036, 0.082, -0.136),
            (-0.031, 0.004, -0.033),
            (-0.012, 0.012, -0.026),
            (-0.004, 0.030, -0.032),
            (-0.004, 0.054, -0.204),
            (0.004, 0.054, -0.204),
            (0.007, 0.083, -0.095),
            (0.018, 0.0, -0.026),
            (0.018, 0.080, -0.130),
            (0.108, 0.021, -0.065),
        )
        for side in (1.0, -1.0)
    ]
)
"""m, in ``link_007``: the corners of the hand with its camera mount and both jaws, closed and fully
open. In every direction they reach as far as the vendored meshes, less 4 mm at most
(``tests/test_real_keep_in.py`` measures it). Cables are not in the meshes."""


def _grasp_center_in_wrist() -> np.ndarray:
    """``grasp_center`` in ``link_007``: the vendored URDF's fixed joint, which has no
    rotation."""
    root = ET.parse(VENDORED_URDF).getroot()
    joint = next(j for j in root.iter("joint") if j.get("name") == "grasp_center_joint")
    origin = joint.find("origin")
    if any(float(v) != 0.0 for v in origin.get("rpy", "0 0 0").split()):
        raise ValueError("grasp_center_joint has a rotation; the wrist camera pose assumes none")
    return np.array([float(v) for v in origin.get("xyz").split()])


class _Robot:
    """``scene["robot"]``: the measured joint state, the tool body and the two lookups."""

    def __init__(self):
        self.joint_names = [*ARM_JOINT_NAMES, *GRIPPER_JOINT_NAMES]
        limits = [*arm_joint_limits(), (0.0, GRIPPER_OPEN_POS), (0.0, GRIPPER_OPEN_POS)]
        self.data = types.SimpleNamespace(
            joint_pos=torch.zeros(1, 8),
            joint_vel=torch.zeros(1, 8),
            joint_pos_limits=torch.tensor([limits], dtype=torch.float32),
            body_pos_w=torch.zeros(1, 1, 3),
            body_quat_w=torch.zeros(1, 1, 4),
            computed_torque=torch.zeros(1, 8),
            applied_torque=torch.zeros(1, 8),
        )

    def find_bodies(self, name: str):
        if name != TOOL_BODY:
            raise KeyError(f"the rig tracks only {TOOL_BODY}, not {name}")
        return ([0], [name])

    def find_joints(self, names, preserve_order: bool = False):
        """Isaac's ``find_joints``, as ``mj.env``'s: each entry a name or a regex."""
        found = [
            (index, joint)
            for pattern in names
            for index, joint in enumerate(self.joint_names)
            if joint == pattern or re.fullmatch(pattern, joint)
        ]
        if not preserve_order:
            found.sort()
        return ([i for i, _ in found], [n for _, n in found])


class _Blind:
    """A slot as the metrics read it: parked, at rest."""

    def __init__(self):
        self.data = types.SimpleNamespace(
            root_pos_w=torch.tensor([PARKED_CENTRE], dtype=torch.float32),
            root_quat_w=torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
            root_lin_vel_w=torch.zeros(1, 3),
        )


class _Scene:
    def __init__(self, num_slots: int):
        self.env_origins = torch.zeros(1, 3)
        self._items: dict[str, object] = {"robot": _Robot()}
        for b in range(num_slots):
            self._items[f"brick_{b}"] = _Blind()
        for side in ("left", "right"):
            force = torch.zeros(1, 1, num_slots, 3)
            self._items[f"finger_{side}_brick"] = types.SimpleNamespace(
                data=types.SimpleNamespace(force_matrix_w=force)
            )

    def __getitem__(self, key: str):
        return self._items[key]

    def keys(self):
        return self._items.keys()


class RealEnv:
    def __init__(
        self,
        arm,
        overhead,
        wrist,
        rig: RigConfig,
        *,
        num_slots: int,
        class_to_box,
        episode_length_s: float,
        dilation: float = 1.0,
        draw: dict | None = None,
        clock=time.monotonic,
        sleep=time.sleep,
        ik: GlobalIK | None = None,
        dynamics=None,
        forward_s: float = 0.0,
        row_grid: bool = False,
    ):
        if not 0.0 < dilation <= 1.0:
            raise ValueError(f"dilation must be in (0, 1], got {dilation}")
        if sorted(int(b) for b in class_to_box) != list(range(NUM_BOXES)):
            raise ValueError(f"class_to_box must map the classes onto boxes 0..3: {class_to_box}")
        self.arm, self.overhead_source, self.wrist_source, self.rig = arm, overhead, wrist, rig
        self.device, self.num_envs = "cpu", 1
        self.gripper_mode, self.context_mode = "continuous", "camera_box_target"
        self.tray, self.tray_lean_deg, self.desk_boxes = True, float(rig.tray_lean_deg), NUM_BOXES
        draw = dict(draw) if draw is not None else layout.sample_run_draw(random.Random(0))
        bl = layout.BinLayout(
            bin_x=draw["bin_x"],
            bin_ys=(0.0, 0.0, 0.0, 0.0),
            slot_colors=tuple(draw.get("slot_colors", (0, 1, 2, 3))),
        )
        self.cfg = types.SimpleNamespace(
            num_bricks=int(num_slots),
            bin_layout=bl,
            episode_draws=False,
            frame_jitter=False,
            spatial_scale=1.0,
            episode_length_s=float(episode_length_s),
            cameras=True,
        )
        self.bin_layouts, self.run_draw, self.episode_draws = [bl], draw, [draw]
        self.parts = (SLOT_PART,) * int(num_slots)
        self.class_to_box = np.array([[int(b) for b in class_to_box]], dtype=np.int64)
        self.destination_bins = torch.zeros(1, int(num_slots), dtype=torch.long)
        interior = _boxes.interior(NUM_BOXES)
        self.stow_half_extents = torch.tensor(_boxes.stow_region(interior)[1])
        self.desk_box_poses = np.full((1, NUM_BOXES, 3), np.nan)
        self.desk_box_sizes = np.tile(interior, (1, NUM_BOXES, 1))
        self.perceived_box_poses = None
        self.perception_backend = None
        self.recorder = None
        self.target_part = torch.full((1,), -1, dtype=torch.int16)
        self.marker_points = torch.full((1, 3), math.nan)
        self.oracle_actor = torch.zeros(1, dtype=torch.int16)
        self.max_episode_length = round(float(episode_length_s) * pacing.CONTROL_HZ)
        self.dilation = float(dilation)
        self.forward_s = float(forward_s)  # what a policy forward may add to a tick's cap
        self.period = 1.0 / (pacing.CONTROL_HZ * self.dilation)
        self.profile = _profile.sim_profile()
        self._arm_term = types.SimpleNamespace(
            _joint_names=list(ARM_JOINT_NAMES), clamped=torch.zeros(1, dtype=torch.bool)
        )
        self.action_manager = types.SimpleNamespace(
            total_action_dim=7, get_term=lambda name: self._arm_term
        )
        self._success = torch.zeros(1, dtype=torch.bool)
        self.termination_manager = types.SimpleNamespace(
            active_terms=["time_out", "success"], get_term=lambda name: self._success
        )
        self._zeros = np.asarray(rig.zeros, dtype=np.float64)  # true less reported, rad
        self._jaw_open = GRIPPER_OPEN_POS if rig.jaw_open is None else float(rig.jaw_open)
        self.base_z = rig.base_z
        self.ik = ik if ik is not None else GlobalIK(base_z=self.base_z)
        if self.ik.base_z != self.base_z:
            raise ValueError(f"the solver's base_z is {self.ik.base_z}, the rig's {self.base_z}")
        self.dynamics = dynamics if dynamics is not None else dm.dynamics(dm.urdf_bodies())
        self.scene = _Scene(int(num_slots))
        self._view = overhead.emulates
        self.context_camera = np.array(
            [[*self._view.row_pos, *rpy_from_quat(cameras.OVERHEAD_CAM_ROT)]],
            dtype=np.float32,
        )
        self.context_box = np.zeros((1, 3), dtype=np.float32)
        self.context_camera_box_target = np.zeros(
            (1, CONTEXT_DIMS["camera_box_target"]), dtype=np.float32
        )
        self.context_camera_box_target[:, : len(CONTEXT_CAMERA_NAMES)] = self.context_camera
        self.context_target = self.context_camera_box_target[:, CONTEXT_DIMS["camera_box"] :]
        self._overhead = np.zeros((1, 224, 224, 3), dtype=np.uint8)
        self._wrist = np.zeros((1, 224, 224, 3), dtype=np.uint8)
        self.obs_buf = {
            "images": {
                "wrist_rgb": torch.from_numpy(self._wrist),
                "overhead_rgb": torch.from_numpy(self._overhead),
            },
            "context": torch.from_numpy(self.context_camera_box_target),
        }
        self.ticks = pacing.TickLog()
        # What the picture age of a played row needs (``real.loop_record``). ``lead_s`` is how
        # far behind its due time the arm's client plays a row, where the arm says so.
        self.record = loop_record.LoopRecord(self.period, getattr(arm, "lead_s", None))
        # ``row_grid``: the rows are due on one grid (``pacing.RowGrid``), and after a row that
        # went out late the loop waits one period from it. Without it every row is due one
        # period after its own push, as in every run so far.
        self.grid = pacing.RowGrid(self.period) if row_grid else None
        self.holding = False
        self.stale_pauses: list[float] = []
        self._clock, self._sleep = clock, sleep
        self.pacer = None
        self.look_again_every, self.look_again_steps = LOOK_AGAIN_EVERY, LOOK_AGAIN_STEPS
        self._steps = 0
        self._row = None  # the last row sent (true joints), its speed and when (``_eased``)
        self._targets: deque = deque(maxlen=3)
        self._gc_in_wrist = _grasp_center_in_wrist()
        self._tag_track: deque = deque()  # (s, the FK tag centre) over the last ``TAG_STILL_S``
        self._tool_track: deque = deque()  # (monotonic ns, FK pos, FK rot, joints)
        self._wait_for_frames(clock, sleep)
        self._refresh(self.arm.read())
        self.pacer = pacing.Pacer(self.period, clock, sleep)

    # -- the watchdogs ------------------------------------------------------------------------

    def trip(self, reason: str, detail: str):
        """MS5 design section 8: hold the arm where it is and end the run.

        Always raises ``EvalFailure("watchdog_<reason>", detail)``, never returns: callers
        (``real.perceive`` among them) rely on a trip not coming back. Only the first trip
        commands the hold."""
        if not self.holding:
            self.holding = True
            try:
                self.arm.hold()
            except Exception as err:  # noqa: BLE001 -- the failure still ends the run
                detail = f"{detail} (the hold failed: {err})"
        raise EvalFailure(f"watchdog_{reason}", detail)

    def _wait_for_frames(self, clock, sleep) -> None:
        deadline = clock() + FIRST_FRAME_TIMEOUT_S
        while self.overhead_source.frames.get() is None or self.wrist_source.frames.get() is None:
            if clock() > deadline:
                self.trip("frame", f"no camera frame within {FIRST_FRAME_TIMEOUT_S} s")
            sleep(0.01)

    # -- the gym-ish surface ------------------------------------------------------------------

    def step(self, action: torch.Tensor):
        if self.holding:
            raise EvalFailure("watchdog_hold", "a step after the arm was held")
        raw = torch.as_tensor(action).detach().to("cpu", torch.float32)
        if raw.shape != (1, 7):
            raise ValueError(f"expected an action of shape (1, 7), got {tuple(raw.shape)}")
        fraction = (raw[:, 6].double() / JAW_FULL_GAP).clamp(0.0, 1.0)
        arm = _profile.clamp_targets_tensor(
            raw[:, :6].double(), fraction, self.profile, self._arm_term.clamped
        )
        self._check_arm(self.arm.read())
        now = self.arm.now()
        if now is None:
            self.trip("arm", "the arm's loop stopped ticking")
        target = self._eased(arm[0].numpy(), now)
        self._check_reach(target)
        grip = self._jaw_command(float(fraction[0]))
        due = now + self.period if self.grid is None else self.grid.due(now)
        try:
            row = [float(v) for v in np.asarray(target) - self._zeros]
            self.arm.push(due, self.period, [*row, grip])
        except Exception as err:  # noqa: BLE001 -- trip raises EvalFailure("watchdog_arm")
            self.trip("arm", f"the push failed: {type(err).__name__}: {err}")
        self.record.pushed(time.monotonic_ns(), due - now, due)
        self._targets.append(target)
        # A row that went out after its tick's deadline (a look or a forward before it): the
        # next step would push some ms later, and the loop would run that far ahead of the grid.
        stalled = self.grid is not None and self.pacer.late()
        wait_out = self._clock() + self.period if stalled else None
        tick = self.ticks.close(self.pacer.wait())
        self.record.ticked(tick.duration_s, tick.perception)
        self._steps += 1
        late = pacing.over_cap(tick, self.forward_s)
        if late is not None:
            self.trip("tick", late)
        if wait_out is not None:
            self.pacer.pause(wait_out)
        self._refresh(self.arm.read())
        truncated = torch.tensor([self._steps >= self.max_episode_length])
        return None, None, torch.zeros(1, dtype=torch.bool), truncated, {}

    def _eased(self, target, now: float) -> list[float]:
        """The arm's part of the row to send (``pacing.eased``). A forward or a look outlasts the last
        row, and the arm stands on it: the next move starts from rest."""
        if self._row is None:
            self._row = self.scene["robot"].data.joint_pos[0, :6].double().numpy(), np.zeros(6), now
        x, v, sent = self._row
        x, v = pacing.eased(
            x, v if now - sent < 1.5 * self.period else 0.0 * v, target, self.period
        )
        self._row = x, v, now
        return x.tolist()

    def _jaw_command(self, fraction: float) -> float:
        """The jaw entry of the arm's row for opening ``fraction``, in the arm's own unit."""
        if self.arm.jaw_in_m:
            return arm_jaw(fraction * GRIPPER_OPEN_POS, self._jaw_open)
        return gripper_angle_of(self.profile, fraction, self.rig.gripper_map)

    def _jaw_position(self, gripper: float) -> float:
        """m: the position of one jaw in the URDF's travel, from the arm's own reading."""
        if self.arm.jaw_in_m:
            return urdf_jaw(gripper, self._jaw_open)
        return jaw_fraction(self.profile, gripper, self.rig.gripper_map) * GRIPPER_OPEN_POS

    def _check_reach(self, target) -> None:
        """Trip before a row goes out that takes a point of the hand out of the rig's ``keep_in``."""
        if self.rig.keep_in is None:
            return
        pos, rot = (v.numpy() for v in self.ik.fk(torch.tensor(target, dtype=torch.float64)))
        hand = pos[:2] + (HAND_POINTS_M - self._gc_in_wrist) @ rot.T[:, :2]
        x_lo, x_hi, y_lo, y_hi = self.rig.keep_in
        (x0, y0), (x1, y1) = hand.min(0), hand.max(0)
        if x0 < x_lo or x1 > x_hi or y0 < y_lo or y1 > y_hi:
            self.trip(
                "reach",
                f"a commanded hand from ({x0:.3f}, {y0:.3f}) to ({x1:.3f}, {y1:.3f}) m "
                f"leaves keep_in",
            )

    def _check_arm(self, reading) -> None:
        """Trip unless the arm has a snapshot, runs the controller and its loop still ticks."""
        if reading is None:
            self.trip("arm", "no arm snapshot")
        if reading.state != "enabled" or not reading.alive:
            reason = "hot" if reading.state == "hot" else "arm"
            self.trip(reason, f"the arm is {reading.state} (fault {reading.fault})")

    def _refresh(self, reading) -> None:
        self._check_arm(reading)
        self._reading = reading
        q = np.asarray(reading.q, dtype=np.float64) + self._zeros
        per_jaw = self._jaw_position(reading.gripper)
        data = self.scene["robot"].data
        data.joint_pos[0] = torch.tensor([*q, per_jaw, per_jaw])
        data.joint_vel[0, :6] = torch.tensor(reading.dq)
        tau = torch.tensor([*reading.tau, 0.0, 0.0])
        data.computed_torque[0], data.applied_torque[0] = tau, tau
        pos, rot = self.ik.fk(torch.from_numpy(q))
        self._tool = (pos.numpy(), rot.numpy())
        self._track_tag()
        self._track_tool()
        data.body_pos_w[0, 0] = pos.float()
        data.body_quat_w[0, 0] = torch.tensor(camera_model.matrix_quat(rot.numpy()))
        pick = pick_point(self.ik, q)
        if pick[2] < -PICK_FLOOR_MARGIN_M:
            self.trip("floor", f"the FK pick point is at z {pick[2]:.4f} m from the desk")
        self._overhead_latest, self._wrist_latest = self._observe_images()

    def _observe_images(self) -> tuple:
        """Wait until both latest frames are fresh (``_await_fresh``), then copy their views
        into ``obs_buf``; return the two ``Latest``. Nothing is copied before both pass."""
        overhead, wrist = self._await_fresh(("overhead", "wrist"))
        self._overhead[0] = overhead.view
        self._wrist[0] = wrist.view
        self.record.seen(overhead.arrival_mono_ns, wrist.arrival_mono_ns)
        return overhead, wrist

    def _await_fresh(self, names) -> list:
        """The named sources' latest frames once every one is fresh. A stale frame pauses: poll
        the sources and the arm until they are, for at most ``STALE_WAIT_S``, then trip with
        the stalest frame's age. A source with no frame at all trips at once."""
        start = None
        while True:
            now = time.monotonic_ns()
            frames = [self._latest(name) for name in names]
            ages = [(now - f.arrival_mono_ns) / 1e9 for f in frames]
            if max(ages) <= FRAME_AGE_CAP_S:
                break
            if start is None:
                start = self._clock()
            elif self._clock() - start > STALE_WAIT_S:
                name, age = max(zip(names, ages), key=lambda pair: pair[1])
                error = getattr(self._source(name), "error", None)
                self.trip(
                    "frame",
                    f"the {name} frame is {1e3 * age:.0f} ms old after a "
                    f"{STALE_WAIT_S:.1f} s pause ({error})",
                )
            self._check_arm(self.arm.read())
            self._sleep(STALE_POLL_S)
        if start is not None:
            self.stale_pauses.append(self._clock() - start)
            if self.pacer is not None:
                self.pacer.restart()
        return frames

    def _source(self, name: str):
        return self.overhead_source if name == "overhead" else self.wrist_source

    def _latest(self, name: str):
        latest = self._source(name).frames.get()
        if latest is None:
            self.trip("frame", f"no {name} frame")
        return latest

    def stamp_markers(self) -> None:
        """Observe the latest frames again (the frame-age watchdog at the policy call; the
        sources warp on arrival, so this is a copy), then stamp the frozen marker into the
        overhead view, projected through the camera the view emulates. ``core.loop``
        calls it right before every policy call. A second stamp on the same frames writes the
        same pixels."""
        self._observe_images()
        if not bool(self.marker_points[0].isfinite().all()):
            return
        point = self.marker_points[0].tolist()
        uv = camera_model.project(self._view.camera, self._view.pose, point)
        if uv is not None:
            overlay.stamp_marker(self._overhead[0], *uv)

    def set_context_box(self, i: int, box: int) -> None:
        """Serve box ``box``'s perceived pose as the context box part (``mj.env``'s rule)."""
        poses = (
            self.desk_box_poses if self.perceived_box_poses is None else self.perceived_box_poses
        )
        self.context_box[i] = poses[i, box]
        self.context_camera_box_target[i, 6:9] = self.context_box[i]

    def served_rows(self, rows: np.ndarray) -> np.ndarray:
        """Context rows as the policy sees them, the target's z in the arm's base frame
        (``mj.env``'s rule)."""
        return base_frame_rows(rows, self.base_z)

    def arm_torques(self, i: int) -> tuple[torch.Tensor, ...]:
        """MS7d L6 and L7 on the rig: the contact residual (``real.arm``), the model's gravity
        torque, the measured torque and the pick Jacobian, float64. ``core.torque`` reads the
        residual as the constraint torque; at the loop's ``all=0`` scales it adds nothing. The
        model takes the angles that the arm reports, as its fit did, and the Jacobian the true
        ones."""
        r = self._reading
        ddq = reference_acceleration(self._targets, self.period)
        residual = contact_residual(self.dynamics, r.q, r.dq, ddq, r.tau)
        gravity = self.dynamics.gravity(list(r.q))
        jac = pick_jacobian(self.ik, np.asarray(r.q) + self._zeros)
        f64 = lambda v: torch.tensor(np.asarray(v), dtype=torch.float64)
        return f64(residual), f64(gravity), f64(r.tau), f64(jac)

    def _track_tag(self) -> None:
        """Keep the FK tag centre of this step, and drop those over ``TAG_STILL_S`` old."""
        if self.rig.tag_offset is None:
            return
        pos, rot = self._tool
        tag = pos - np.array([0.0, 0.0, self.base_z]) + rot @ np.asarray(self.rig.tag_offset)
        now = self._clock()
        self._tag_track.append((now, tag))
        while now - self._tag_track[0][0] > TAG_STILL_S:
            self._tag_track.popleft()

    def _track_tool(self) -> None:
        """Keep the tool pose of this step, on the clock of the frames' arrival."""
        now = time.monotonic_ns()
        joints = self.scene["robot"].data.joint_pos[0].numpy().copy()
        self._tool_track.append((now, *self._tool, joints))
        while now - self._tool_track[0][0] > TOOL_TRACK_S * 1e9:
            self._tool_track.popleft()

    def _tool_at(self, t_ns: float) -> tuple[np.ndarray, np.ndarray]:
        """The tool pose at ``t_ns``, between the two steps around it; the nearest one outside."""
        track = self._tool_track
        after = next((j for j, step in enumerate(track) if step[0] >= t_ns), len(track) - 1)
        t1, pos1, rot1, _ = track[after]
        t0, pos0, rot0, _ = track[max(after - 1, 0)]
        w = min(max((t_ns - t0) / (t1 - t0), 0.0), 1.0) if t1 > t0 else 1.0
        u, _, vt = np.linalg.svd((1.0 - w) * rot0 + w * rot1)  # the rotation nearest the mean
        return (1.0 - w) * pos0 + w * pos1, u @ vt

    # -- what the perception backend reads -------------------------------------------------

    def gripper_tag(self) -> np.ndarray | None:
        """(3,) the gripper tag's centre by FK, in the arm's base frame. None with no
        ``tag_offset`` in the rig, and while the tag moves (``TAG_STILL_M``)."""
        if not self._tag_track:
            return None
        points = np.array([p for _, p in self._tag_track])
        if np.linalg.norm(points - points[-1], axis=1).max() > TAG_STILL_M:
            return None
        return points[-1]

    def overhead_frame(
        self, latest: bool = False, later: bool = False
    ) -> FrameBundle | Callable[[], FrameBundle]:
        """The worker's view of the overhead frame observed at the last step. The policy may
        have read a newer one (``stamp_markers``). ``latest`` reads the newest frame instead.
        ``later`` gives a function that makes the view of this step's frame, on whatever thread
        calls it: the JPEG and the camera's place take longer than what a step has to spare."""
        frame = self.overhead_source.frames.get() if latest else self._overhead_latest
        bundle = partial(self.overhead_source.bundle, frame)
        return bundle if later else bundle()

    def overhead_arm(self) -> list[np.ndarray]:
        """The arm's true joint angles and jaw positions at the steps that the overhead frame of the
        last step can show: from ``OVERHEAD_SPAN_S`` before it arrived to its arrival, and the step
        before those. Its own latency is not measured."""
        end = self._overhead_latest.arrival_mono_ns
        track = self._tool_track
        first = sum(row[0] < end - 1e9 * OVERHEAD_SPAN_S for row in track)
        last = sum(row[0] <= end for row in track)
        return [row[3] for row in list(track)[max(first - 1, 0) : last + 1]]

    def wrist_frame(self, latest: bool = False) -> np.ndarray:
        """The wrist frame observed at the last step, the camera's own resolution. ``latest``
        reads the newest frame instead (``class_views``' third view), which pauses and trips
        like the step's check if it is older than ``FRAME_AGE_CAP_S``."""
        if latest:
            return self._await_fresh(("wrist",))[0].raw
        return self._wrist_latest.raw

    def wrist_camera_header(self) -> dict:
        """The wrist camera of the frame observed at the last step, in the arm's base frame, at the
        moment the frame was taken (``rig.wrist_latency_s`` before it arrived): FK to
        ``grasp_center``, back to ``link_007``, then the mount, which is the rig's ``wrist_pos`` (the
        simulated one of ``robots.frames`` without it) and its hand-eye rotation."""
        taken = self._wrist_latest.arrival_mono_ns - 1e9 * self.rig.wrist_latency_s
        pos, rot = self._tool_at(taken)
        link = pos - np.array([0.0, 0.0, self.base_z]) - rot @ self._gc_in_wrist
        mount = WRIST_CAM_POS_IN_WRIST if self.rig.wrist_pos is None else self.rig.wrist_pos
        cam_pos = link + rot @ np.asarray(mount)
        cam_rot = (
            rot
            @ camera_model.quat_matrix(WRIST_CAM_ROT_IN_WRIST)
            @ camera_model.quat_matrix(self.rig.wrist_rot)
        )
        return camera_block(self.wrist_source.camera, cam_pos, camera_model.matrix_quat(cam_rot))

    @property
    def overhead_coverage(self) -> float | None:
        warp = getattr(self.overhead_source, "warp", None)
        return None if warp is None else warp.coverage

    def close(self) -> None:
        """The caller owns the arm and the sources; the env holds nothing to close."""
