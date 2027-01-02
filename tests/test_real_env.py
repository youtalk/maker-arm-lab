"""MS5 design section 4.3 and section 8: RealEnv's surface, its step and its watchdogs."""

import dataclasses
import math
import time

import numpy as np
import pytest
import torch

from maker_arm_lab.assets.urdf_prep import GRIPPER_JOINT_NAMES
from maker_arm_lab.core import cameras
from maker_arm_lab.core import dynamics_model as dm
from maker_arm_lab.core.eval_loop import EvalFailure
from maker_arm_lab.core.gate import policy_state
from maker_arm_lab.core.global_ik import GlobalIK
from maker_arm_lab.core.loop import snapped_arm
from maker_arm_lab.core.profile import gripper_angle, sim_profile
from maker_arm_lab.core.quat import rpy_from_quat
from maker_arm_lab.core.torque import pick_force
from maker_arm_lab.real import arm as real_arm
from maker_arm_lab.real import camera_model, pacing
from maker_arm_lab.real.arm import pick_point
from maker_arm_lab.real.env import TAG_STILL_S, RealEnv
from maker_arm_lab.real.rig import RigConfig
from maker_arm_lab.robots.frames import ARM_JOINT_REGEX, GRIPPER_OPEN_POS, JAW_FULL_GAP, TOOL_BODY
from real_fakes import HOME, FakeArm, FakeClock, FakeOverhead, FakeWrist, make_env

PERIOD = 1.0 / 30.0


def _action(gap=0.05):
    a = torch.zeros(1, 7)
    a[0, :6] = torch.tensor(HOME)
    a[0, 6] = gap
    return a


def test_the_surface_is_the_mj_envs():
    env, _, _ = make_env()
    robot = env.scene["robot"]
    assert robot.find_joints([ARM_JOINT_REGEX])[0] == [0, 1, 2, 3, 4, 5]
    assert robot.find_joints(list(GRIPPER_JOINT_NAMES))[0] == [6, 7]
    assert robot.find_bodies(TOOL_BODY) == ([0], [TOOL_BODY])
    assert robot.data.joint_pos_limits.shape == (1, 8, 2)
    assert env.obs_buf["images"]["overhead_rgb"].shape == (1, 224, 224, 3)
    assert env.obs_buf["context"].shape == (1, 16) and env.cfg.num_bricks == 6
    assert env.action_manager.total_action_dim == 7
    assert not bool(env.termination_manager.get_term("success")[0])


def test_construction_reads_the_arm_through_fk_and_the_transmission():
    env, _, _ = make_env()
    data = env.scene["robot"].data
    assert data.joint_pos[0, :6].tolist() == pytest.approx(HOME, abs=1e-6)
    assert data.joint_pos[0, 6].item() == pytest.approx(GRIPPER_OPEN_POS, abs=1e-7)
    pos, _ = GlobalIK().fk(torch.tensor(HOME, dtype=torch.float64))
    assert data.body_pos_w[0, 0].tolist() == pytest.approx(pos.tolist(), abs=1e-6)


def test_the_context_serves_the_nominal_camera_and_the_target_row_is_a_view():
    env, _, _ = make_env(rig=RigConfig(overhead_back_m=0.0))
    want = [*cameras.OVERHEAD_CAM_POS, *rpy_from_quat(cameras.OVERHEAD_CAM_ROT)]
    assert env.obs_buf["context"][0, :6].tolist() == pytest.approx(want, abs=1e-6)
    env.context_target[0] = 1.0
    assert env.obs_buf["context"][0, 9:].tolist() == [1.0] * 7
    env.perceived_box_poses = np.array([[[0.1, 0.2, 0.3]] * 4])
    env.set_context_box(0, 2)
    assert env.obs_buf["context"][0, 6:9].tolist() == pytest.approx([0.1, 0.2, 0.3])


def test_a_step_pushes_the_clamped_row_one_period_ahead_and_waits_for_the_tick():
    env, arm, clock = make_env()
    t0 = arm.now()
    _, _, terminated, truncated, _ = env.step(_action(0.05))
    due, dt, row = arm.pushes[-1]
    assert dt == pytest.approx(PERIOD) and due == pytest.approx(t0 + PERIOD)
    assert row[:6] == pytest.approx(HOME, abs=1e-6)
    assert row[6] == pytest.approx(gripper_angle(sim_profile(), 0.05 / JAW_FULL_GAP))
    assert clock.sleeps[-1] == pytest.approx(PERIOD)
    assert not bool(terminated[0]) and not bool(truncated[0])
    assert len(env.ticks.ticks) == 1


def test_on_the_grid_rows_pushed_unevenly_are_due_a_period_apart():
    env, arm, clock = make_env(row_grid=True)
    creep, heads = pacing.GRID_CREEP * PERIOD, (0.004, 0.001, 0.007, 0.0, 0.003, 0.009, 0.002)
    pushed = []
    for head in heads:  # what the observation and the policy call take before the push
        clock.advance(head)
        pushed.append(arm.now())
        env.step(_action())
    dues = [due for due, _, _ in arm.pushes]
    assert dues[0] == pytest.approx(pushed[0] + PERIOD)  # the first row starts the grid
    gaps, plain = np.diff(dues), np.diff(pushed)
    assert np.abs(plain - PERIOD).max() > 0.006 and np.abs(gaps - PERIOD).max() <= creep + 1e-12
    assert np.abs(gaps - PERIOD).max() < 0.001  # a tenth of a push's distance, not all of it
    assert len(clock.sleeps) == len(heads)  # one wait a step: nothing was waited out
    assert all(dt == pytest.approx(PERIOD) for _, dt, _ in arm.pushes)


def test_on_the_grid_the_loop_waits_out_a_period_after_a_row_that_went_out_late():
    env, arm, clock = make_env(row_grid=True)
    env.step(_action())
    env.ticks.note_perception()
    clock.advance(0.5)  # a look before the push: the row goes out at the end of a long tick
    late = arm.now()
    sleeps = len(clock.sleeps)
    env.step(_action())
    assert arm.pushes[-1][0] == pytest.approx(late + PERIOD)  # a new grid
    assert env.ticks.ticks[-1].duration_s == pytest.approx(0.5)  # the tick is the work's
    # The tick's own wait did not sleep; the loop waited one period from the push after it.
    assert clock.sleeps[sleeps:] == [pytest.approx(PERIOD)]
    assert arm.now() == pytest.approx(late + PERIOD)
    clock.advance(0.004)
    env.step(_action())
    assert arm.pushes[-1][0] == pytest.approx(late + 2 * PERIOD + pacing.GRID_GAIN * 0.004)
    assert env.ticks.ticks[-1].duration_s == pytest.approx(PERIOD) and not env.holding


def test_without_the_grid_a_late_row_is_followed_at_once_as_in_every_run_so_far():
    env, arm, clock = make_env()
    assert env.grid is None
    env.step(_action())
    env.ticks.note_perception()
    clock.advance(0.5)
    sleeps = len(clock.sleeps)
    env.step(_action())
    assert clock.sleeps[sleeps:] == []
    clock.advance(0.004)
    now = arm.now()
    env.step(_action())
    assert arm.pushes[-1][0] == pytest.approx(now + PERIOD)
    assert arm.pushes[-1][0] - arm.pushes[-2][0] == pytest.approx(0.004)  # 4 ms after the row


def test_commands_and_state_share_the_gripper_map():
    rig = RigConfig(gripper_map=(-0.03, 0.002))
    env, arm, _ = make_env(rig=rig)
    env.step(_action(0.03))
    angle = arm.pushes[-1][2][6]
    assert angle == pytest.approx(
        real_arm.gripper_angle_of(sim_profile(), 0.03 / JAW_FULL_GAP, (-0.03, 0.002))
    )
    assert angle != pytest.approx(gripper_angle(sim_profile(), 0.03 / JAW_FULL_GAP))
    clock = FakeClock()
    back, _, _ = make_env(clock=clock, arm=FakeArm(clock, gripper=angle), rig=rig)
    fraction = policy_state(back.scene["robot"].data.joint_pos)[0, 6].item()
    assert fraction == pytest.approx(0.03 / JAW_FULL_GAP, abs=1e-6)


def test_half_dilation_doubles_the_period():
    env, arm, clock = make_env(dilation=0.5)
    env.step(_action())
    assert arm.pushes[-1][1] == pytest.approx(2 * PERIOD) and clock.sleeps[-1] == pytest.approx(
        2 * PERIOD
    )


def test_the_episode_truncates_at_its_length():
    env, _, _ = make_env(episode_length_s=2 * PERIOD)
    assert not bool(env.step(_action())[3][0])
    assert bool(env.step(_action())[3][0])


def test_an_arm_that_reports_its_jaw_in_metres_gets_it_in_metres():
    """The serve daemon's arm: the rig's motor map plays no part, because the daemon has it."""
    clock = FakeClock()
    arm = FakeArm(clock, gripper=0.02)
    arm.jaw_in_m = True
    rig = RigConfig(gripper_map=(-0.03, 0.002), jaw_open=0.0398)
    env, _, _ = make_env(clock=clock, arm=arm, rig=rig)
    assert env.scene["robot"].data.joint_pos[0, 6:].tolist() == pytest.approx([0.02, 0.02])
    for gap, jaw in ((0.03, 0.015), (JAW_FULL_GAP, 0.0398)):
        env.step(_action(gap=gap))
        assert arm.pushes[-1][2][6] == pytest.approx(jaw)
    assert env.scene["robot"].data.joint_pos[0, 6].item() == pytest.approx(GRIPPER_OPEN_POS)


def test_a_gripper_angle_past_its_range_keeps_the_state_fraction_in_range():
    g = sim_profile()["joints"][6]
    # the vendor profile opens toward negative angles: past q_lo is open, past q_hi closed
    for angle, want in ((g["q_lo"] - 0.5, 1.0), (g["q_hi"] + 0.5, 0.0)):
        clock = FakeClock()
        env, _, _ = make_env(clock=clock, arm=FakeArm(clock, gripper=angle))
        assert policy_state(env.scene["robot"].data.joint_pos)[0, 6].item() == pytest.approx(want)


def test_the_marker_stamps_at_the_nominal_projection_and_nan_stamps_nothing():
    env, _, _ = make_env()
    before = env.obs_buf["images"]["overhead_rgb"].clone()
    env.stamp_markers()
    assert torch.equal(env.obs_buf["images"]["overhead_rgb"], before)
    point = (0.25, 0.05, 0.0)
    env.marker_points[0] = torch.tensor(point)
    env.stamp_markers()
    u, v = camera_model.project(*camera_model.sim_overhead(env.rig.overhead_back_m), point)
    assert env.obs_buf["images"]["overhead_rgb"][0, int(v), int(u)].tolist() == [255, 255, 255]


def test_arm_torques_read_a_push_at_the_pick_point():
    env, arm, _ = make_env()
    dynamics = dm.dynamics(dm.urdf_bodies())
    arm.tau = tuple(dynamics.gravity(HOME))
    env.step(_action())
    residual, _, _, jac = env.arm_torques(0)
    assert float(pick_force(jac, residual).norm()) < 1e-6
    push = np.array([0.0, 0.0, -10.0])
    arm.tau = tuple(np.array(dynamics.gravity(HOME)) - jac.numpy().T @ push)
    env.step(_action())
    residual, _, _, jac = env.arm_torques(0)
    assert pick_force(jac, residual).numpy() == pytest.approx(push, abs=1e-6)


ZEROS = (0.0, -0.0236, -0.0883, -0.0632, 0.0309, 0.0)
"""rad: true less reported, about the first arm's."""


def test_the_joint_zeros_leave_the_loop_with_the_true_angles_and_the_arm_with_its_own():
    clock = FakeClock()
    reported = [q - zero for q, zero in zip(HOME, ZEROS)]
    arm = FakeArm(clock, q=reported)
    env, _, _ = make_env(clock=clock, arm=arm, rig=RigConfig(joint_zeros=ZEROS))
    want, _, _ = make_env()
    data = env.scene["robot"].data
    assert data.joint_pos[0, :6].tolist() == pytest.approx(HOME, abs=1e-6)
    assert torch.allclose(data.body_pos_w, want.scene["robot"].data.body_pos_w, atol=1e-6)
    env.step(_action())
    assert arm.pushes[-1][2][:6] == pytest.approx(reported, abs=1e-6)
    assert data.joint_pos[0, :6].tolist() == pytest.approx(HOME, abs=1e-6)
    # The model was fitted on reported angles, and the force acts at the true pick point.
    dynamics = dm.dynamics(dm.urdf_bodies())
    push = np.array([0.0, 0.0, -10.0])
    jac = real_arm.pick_jacobian(env.ik, HOME)
    arm.tau = tuple(np.array(dynamics.gravity(reported)) - jac.T @ push)
    env.step(_action())
    residual, _, _, jac = env.arm_torques(0)
    assert pick_force(jac, residual).numpy() == pytest.approx(push, abs=1e-4)


def test_the_wrist_camera_sits_on_its_mount():
    env, _, _ = make_env()
    header = env.wrist_camera_header()
    tool = env.scene["robot"].data.body_pos_w[0, 0].numpy()
    distance = np.linalg.norm(np.array(header["pose"]["pos"]) - tool)
    assert distance == pytest.approx(math.hypot(0.030, 0.169639 - 0.118), abs=1e-3)
    assert header["size"] == [224, 224]


def test_the_rig_places_the_wrist_camera_on_the_gripper():
    nominal, _, _ = make_env()
    env, _, _ = make_env(rig=RigConfig(wrist_pos=(0.086, 0.003, -0.074)))
    was, now = (e.wrist_camera_header()["pose"] for e in (nominal, env))
    moved = np.subtract((0.086, 0.003, -0.074), (0.030, 0.0, -0.118))
    assert math.dist(was["pos"], now["pos"]) == pytest.approx(np.linalg.norm(moved), abs=1e-6)
    assert now["quat"] == was["quat"]


def test_the_wrist_camera_stands_where_it_took_the_frame(monkeypatch):
    """The arm moves between two steps: the pose of a frame that is ``age`` old and took
    ``wrist_latency_s`` to arrive lies between the poses of the steps around that moment."""
    now = [10**12]
    monkeypatch.setattr(time, "monotonic_ns", lambda: now[0])
    monkeypatch.setattr(
        pacing, "eased", lambda x, v, target, dt: (target, v)
    )  # the turn in one row
    env, _, _ = make_env(rig=RigConfig(wrist_latency_s=0.040))
    first = env.wrist_camera_header()["pose"]
    turn = _action()
    turn[0, 0] += 0.2
    now[0] += 100_000_000
    env.step(turn)  # the fake arm is there at once, and a frame arrives now
    late = env.wrist_camera_header()["pose"]
    env.rig = RigConfig()
    last = env.wrist_camera_header()["pose"]
    base = np.array(first["pos"])
    turned = math.atan2(last["pos"][1], last["pos"][0]) - math.atan2(base[1], base[0])
    part = math.atan2(late["pos"][1], late["pos"][0]) - math.atan2(base[1], base[0])
    assert abs(turned) == pytest.approx(0.2, abs=1e-3)
    assert part / turned == pytest.approx(0.6, abs=0.01)
    rot = camera_model.quat_matrix(late["quat"])
    assert rot @ rot.T == pytest.approx(np.eye(3), abs=1e-9)
    env.rig = RigConfig(wrist_latency_s=5.0)  # older than every kept step: the oldest one
    assert env.wrist_camera_header()["pose"]["pos"] == pytest.approx(first["pos"])


def _images(env):
    return {k: v.clone() for k, v in env.obs_buf["images"].items()}


def _same_images(env, before):
    return all(torch.equal(env.obs_buf["images"][k], v) for k, v in before.items())


def test_a_stale_overhead_frame_holds_the_arm():
    overhead = FakeOverhead()
    env, arm, _ = make_env(overhead=overhead)
    before = _images(env)
    overhead.age_s = 0.5
    overhead.view = np.full((224, 224, 3), 200, dtype=np.uint8)
    with pytest.raises(EvalFailure) as err:
        env.step(_action())
    assert err.value.reason == "watchdog_frame" and arm.holds == 1
    assert _same_images(env, before)
    pushes = len(arm.pushes)
    with pytest.raises(EvalFailure):
        env.step(_action())
    assert len(arm.pushes) == pushes and arm.holds == 1


def test_a_picture_made_later_is_of_the_step_that_asked_for_it():
    overhead = FakeOverhead()
    env, _, _ = make_env(overhead=overhead)
    overhead.bundle = lambda latest: latest
    first, later = env.overhead_frame(), env.overhead_frame(later=True)
    env.step(_action())
    assert env.overhead_frame() is not first and later() is first


def test_a_stale_frame_trip_names_the_sources_last_drop():
    """MS5 final review M3: the detail carries why the frames stopped, not "(None)"."""
    overhead = FakeOverhead()
    env, _, _ = make_env(overhead=overhead)
    overhead.age_s, overhead.error = 0.5, "jpeg: UnidentifiedImageError: cannot identify"
    with pytest.raises(EvalFailure) as err:
        env.step(_action())
    assert err.value.reason == "watchdog_frame" and "UnidentifiedImageError" in err.value.detail


def test_a_stale_wrist_frame_holds_the_arm_and_the_policy_never_sees_it():
    wrist = FakeWrist()
    env, arm, _ = make_env(wrist=wrist)
    before = _images(env)
    wrist.age_s = 0.5
    wrist.view = np.full((224, 224, 3), 200, dtype=np.uint8)
    with pytest.raises(EvalFailure) as err:
        env.step(_action())
    assert err.value.reason == "watchdog_frame" and arm.holds == 1
    assert _same_images(env, before)


def test_a_frame_stale_at_the_policy_call_holds_before_the_policy_reads_it():
    overhead = FakeOverhead()
    env, arm, _ = make_env(overhead=overhead)
    env.step(_action())
    before = _images(env)
    # A perception tick between the step and the policy call lets the frame age past the cap.
    overhead.age_s = 0.5
    overhead.view = np.full((224, 224, 3), 200, dtype=np.uint8)
    with pytest.raises(EvalFailure) as err:
        env.stamp_markers()
    assert err.value.reason == "watchdog_frame" and arm.holds == 1
    assert _same_images(env, before)


class _RecoveringOverhead(FakeOverhead):
    """Stale (0.5 s old) until ``clock`` reaches ``fresh_at``, then fresh, with a new view."""

    def __init__(self, clock):
        super().__init__()
        self.clock, self.fresh_at = clock, -math.inf

    @property
    def age_s(self):
        return 0.5 if self.clock() < self.fresh_at else 0.0

    @age_s.setter
    def age_s(self, value):
        pass


def test_a_stale_frame_pauses_the_run_and_resumes_on_a_fresh_one():
    clock = FakeClock()
    overhead = _RecoveringOverhead(clock)
    env, arm, _ = make_env(clock=clock, overhead=overhead)
    env.step(_action())
    pushes = len(arm.pushes)
    overhead.fresh_at = clock() + 0.4
    overhead.view = np.full((224, 224, 3), 200, dtype=np.uint8)
    env.stamp_markers()
    assert len(arm.pushes) == pushes and arm.holds == 0 and not env.holding
    assert len(env.stale_pauses) == 1 and 0.4 <= env.stale_pauses[0] <= 0.4 + 2 * 0.01
    assert int(env.obs_buf["images"]["overhead_rgb"][0, 0, 0, 0]) == 200
    env.step(_action())  # the pause is no tick's work: no watchdog_tick
    assert len(arm.pushes) == pushes + 1


def test_a_pause_longer_than_the_wait_trips():
    from maker_arm_lab.real.env import STALE_WAIT_S

    clock = FakeClock()
    overhead = _RecoveringOverhead(clock)
    env, arm, _ = make_env(clock=clock, overhead=overhead)
    env.step(_action())
    overhead.fresh_at = clock() + STALE_WAIT_S + 0.5
    with pytest.raises(EvalFailure) as err:
        env.stamp_markers()
    assert err.value.reason == "watchdog_frame" and "pause" in err.value.detail
    assert arm.holds == 1


def test_an_arm_fault_during_a_pause_trips_the_arm_watchdog():
    clock = FakeClock()
    overhead = _RecoveringOverhead(clock)
    env, arm, _ = make_env(clock=clock, overhead=overhead)
    env.step(_action())
    overhead.fresh_at = clock() + 1.0
    arm.state = "fault"
    with pytest.raises(EvalFailure) as err:
        env.stamp_markers()
    assert err.value.reason == "watchdog_arm" and arm.holds == 1


def test_the_policy_call_reads_the_newest_fresh_frame():
    overhead = FakeOverhead()
    env, _, _ = make_env(overhead=overhead)
    env.step(_action())
    overhead.view = np.full((224, 224, 3), 200, dtype=np.uint8)
    env.stamp_markers()
    assert int(env.obs_buf["images"]["overhead_rgb"][0, 0, 0, 0]) == 200


def test_the_loop_record_joins_the_frames_the_call_and_its_row():
    env, arm, _ = make_env()
    assert env.record.header["period_s"] == pytest.approx(PERIOD)
    assert env.record.header["lead_s"] is None  # this arm does not say one
    env.step(_action())  # the teacher's step: no policy call, so no row
    assert env.record.rows == []
    policy = pacing.TimedPolicy(_Served(), env.ticks, env.trip, env.record)
    for look in (False, True):
        if look:
            env.ticks.note_perception()
        before = time.monotonic_ns()
        env.stamp_markers()  # the frames of the call
        policy.step()
        env.step(_action())
        row = env.record.rows[-1]
        assert row["overhead_ns"] <= row["start_ns"] and row["wrist_ns"] <= row["start_ns"]
        assert before - 1e9 <= row["overhead_ns"]  # the frames' own clock
        assert row["start_ns"] <= row["end_ns"] <= row["push_ns"] <= time.monotonic_ns()
        assert row["ahead_s"] == pytest.approx(PERIOD) and row["obs_calls"] == 4
        assert row["due_s"] == arm.pushes[-1][0]
        assert row["tick_s"] == pytest.approx(env.ticks.ticks[-1].duration_s)
        assert row["look"] is look
    assert len(env.record.rows) == 2 and len(arm.pushes) == 3


def test_on_the_grid_the_loop_record_says_how_far_ahead_each_row_is_due():
    env, arm, clock = make_env(row_grid=True)
    policy = pacing.TimedPolicy(_Served(), env.ticks, env.trip, env.record)
    ahead = []
    for head in (0.0, 0.006, 0.006):
        clock.advance(head)
        env.stamp_markers()
        policy.step()
        now = arm.now()
        env.step(_action())
        assert env.record.rows[-1]["ahead_s"] == pytest.approx(arm.pushes[-1][0] - now)
        assert env.record.rows[-1]["due_s"] == arm.pushes[-1][0]  # on the arm's clock
        ahead.append(env.record.rows[-1]["ahead_s"])
    left = 1 - pacing.GRID_GAIN  # of a push's distance from the grid, after its row
    assert ahead == pytest.approx([PERIOD, PERIOD - 0.006 * left, PERIOD - 0.006 * left**2])


class _LeadArm(FakeArm):
    lead_s = 0.04


def test_the_loop_record_takes_the_lead_of_an_arm_that_says_one():
    clock = FakeClock()
    env, _, _ = make_env(clock=clock, arm=_LeadArm(clock))
    assert env.record.header["lead_s"] == 0.04


class _Served:
    last_policy_ms, last_obs_calls = 0.01, [4]

    def step(self):
        return "action"


def test_a_tick_over_its_cap_holds_but_a_perception_tick_has_a_second():
    env, arm, clock = make_env()
    env.ticks.note_perception()
    clock.advance(0.5)
    env.step(_action())
    clock.advance(0.2)
    with pytest.raises(EvalFailure) as err:
        env.step(_action())
    assert err.value.reason == "watchdog_tick" and arm.holds == 1


def test_a_policy_with_a_long_forward_brings_its_own_cap():
    env, arm, clock = make_env(forward_s=0.4)
    env.ticks.note_policy(160.0)
    clock.advance(0.45)
    env.step(_action())
    clock.advance(0.2)  # no forward in this one
    with pytest.raises(EvalFailure) as err:
        env.step(_action())
    assert err.value.reason == "watchdog_tick" and arm.holds == 1


def test_the_rig_view_moves_the_marker_and_the_context_row():
    """The marker goes through the camera that the view emulates, and the camera row gives the
    position that the policy's demonstrations gave."""
    rows, marks, point = [], [], (0.195, 0.045, 0.01)
    for view in (camera_model.sim_view(), camera_model.rig_view()):
        overhead = FakeOverhead()
        overhead.emulates = view
        env, _, _ = make_env(overhead=overhead)
        env.marker_points[0] = torch.tensor(point)
        env.stamp_markers()
        drawn = (env.obs_buf["images"]["overhead_rgb"][0].numpy() != 90).any(axis=2)
        v, u = np.nonzero(drawn)
        marks.append((u.mean() + 0.5, v.mean() + 0.5))
        assert marks[-1] == pytest.approx(
            camera_model.project(view.camera, view.pose, point), abs=1.0
        )
        rows.append(env.obs_buf["context"][0, :6].tolist())
    assert abs(marks[0][1] - marks[1][1]) > 10.0
    assert rows[0][0] - rows[1][0] == pytest.approx(0.139) and rows[0][1:] == rows[1][1:]


def test_a_perception_tick_over_two_seconds_holds():
    env, arm, clock = make_env()
    env.ticks.note_perception()
    clock.advance(2.2)
    with pytest.raises(EvalFailure) as err:
        env.step(_action())
    assert err.value.reason == "watchdog_tick" and arm.holds == 1


def test_an_arm_fault_or_a_stopped_loop_holds_and_never_pushes_again():
    env, arm, _ = make_env()
    arm.state = "fault"
    with pytest.raises(EvalFailure) as err:
        env.step(_action())
    assert err.value.reason == "watchdog_arm" and arm.pushes == [] and arm.holds == 1
    env, arm, _ = make_env()
    arm.state = "hot"  # a word of its own: this arm can still fold itself
    with pytest.raises(EvalFailure) as err:
        env.step(_action())
    assert err.value.reason == "watchdog_hot" and arm.pushes == [] and arm.holds == 1
    env, arm, _ = make_env()
    arm.alive = False
    with pytest.raises(EvalFailure) as err:
        env.step(_action())
    assert err.value.reason == "watchdog_arm" and arm.pushes == [] and arm.holds == 1


class _ClocklessArm(FakeArm):
    """Alive and enabled, so ``_check_arm`` passes, but the SDK loop has no clock."""

    def now(self):
        return None


def test_a_loop_clock_that_stops_holds_and_pushes_nothing():
    """MS5 final review M4: the ``now() is None`` branch of ``step``."""
    clock = FakeClock()
    env, arm, _ = make_env(clock=clock, arm=_ClocklessArm(clock))
    with pytest.raises(EvalFailure) as err:
        env.step(_action())
    assert err.value.reason == "watchdog_arm" and "stopped ticking" in err.value.detail
    assert arm.pushes == [] and arm.holds == 1


class _FailingPushArm(FakeArm):
    def push(self, due, dt, row):
        raise RuntimeError("the tracking session was held")


def test_a_push_that_raises_holds_the_arm():
    clock = FakeClock()
    env, arm, _ = make_env(clock=clock, arm=_FailingPushArm(clock))
    with pytest.raises(EvalFailure) as err:
        env.step(_action())
    assert err.value.reason == "watchdog_arm" and arm.holds == 1
    assert "RuntimeError" in str(err.value)


def test_a_pick_point_under_the_desk_holds_the_arm():
    with pytest.raises(EvalFailure) as err:
        make_env(rig=RigConfig(desk_z=1.0))
    assert err.value.reason == "watchdog_floor"


DROP = 0.044
LOW = RigConfig(desk_z=-DROP)


def test_a_lower_desk_lifts_the_arm_in_the_loops_world_and_not_on_the_wire():
    level, _, _ = make_env()
    env, _, _ = make_env(rig=LOW)
    data, was = env.scene["robot"].data, level.scene["robot"].data
    assert env.base_z == DROP and level.base_z == 0.0
    assert torch.equal(data.joint_pos, was.joint_pos)
    rise = (data.body_pos_w - was.body_pos_w)[0, 0].tolist()
    assert rise == pytest.approx([0.0, 0.0, DROP], abs=1e-6)
    wire, level_wire = env.wrist_camera_header()["pose"], level.wrist_camera_header()["pose"]
    assert wire["pos"] == pytest.approx(level_wire["pos"]) and wire["quat"] == level_wire["quat"]


def test_the_served_row_counts_the_targets_z_from_the_arms_base():
    env, _, _ = make_env(rig=LOW)
    rows = env.context_camera_box_target.copy()
    assert np.array_equal(env.served_rows(rows), rows)  # no target yet
    rows[0, 9:] = [0.2, 0.01, 0.005, 1.0, 0.0, 0.016, 0.005]
    served = env.served_rows(rows)
    assert served[0, 11] == pytest.approx(0.005 - DROP)
    assert np.array_equal(np.delete(served, 11, 1), np.delete(rows, 11, 1))
    level, _, _ = make_env()
    assert level.served_rows(rows) is rows


def test_the_floor_watchdog_follows_the_desk():
    """The pick point 30 mm under the arm's base is under a level desk and over a lower one."""
    ik, q = GlobalIK(), torch.tensor(HOME, dtype=torch.float64)
    pick = pick_point(ik, HOME)
    while pick[2] > -0.030:
        q = snapped_arm(ik, q, (0.0, 0.0, -0.01))
        pick = pick_point(ik, q.tolist())
    clock = FakeClock()
    with pytest.raises(EvalFailure) as err:
        make_env(clock=clock, arm=FakeArm(clock, q=q.tolist()))
    assert err.value.reason == "watchdog_floor"
    env, arm, _ = make_env(clock=clock, arm=FakeArm(clock, q=q.tolist()), rig=LOW)
    assert not env.holding and arm.holds == 0


def test_the_gripper_tag_is_where_the_arm_holds_it_and_is_read_only_at_rest():
    offset = (0.004, 0.05, 0.03)
    clock = FakeClock()
    rig = dataclasses.replace(LOW, tag_offset=offset, joint_zeros=ZEROS)
    env, _, _ = make_env(clock=clock, arm=FakeArm(clock), rig=rig)
    true = torch.tensor([q + z for q, z in zip(HOME, ZEROS)], dtype=torch.float64)
    pos, rot = GlobalIK().fk(true)  # the arm's base frame, not the desk's
    assert env.gripper_tag() == pytest.approx(pos.numpy() + rot.numpy() @ np.array(offset))
    action = torch.tensor([[*true.tolist(), JAW_FULL_GAP]], dtype=torch.float32)
    still = env.gripper_tag()
    action[0, 0] += 0.05  # about 1 cm at the tag
    for _ in range(3):
        env.step(action)
    assert env.gripper_tag() is None
    for _ in range(math.ceil(TAG_STILL_S / env.period) + 1):
        env.step(action)
    moved = env.gripper_tag()
    assert np.linalg.norm(moved - still) > 0.005


def test_a_rig_with_no_tag_offset_has_no_gripper_tag():
    env, _, _ = make_env()
    assert env.gripper_tag() is None


def test_a_solver_at_another_height_than_the_rigs_is_refused():
    clock = FakeClock()
    with pytest.raises(ValueError, match="base_z"):
        RealEnv(
            FakeArm(clock),
            FakeOverhead(),
            FakeWrist(),
            LOW,
            num_slots=2,
            class_to_box=[0, 1, 2, 3],
            episode_length_s=1.0,
            clock=clock,
            sleep=clock.sleep,
            ik=GlobalIK(),
        )


def test_class_to_box_must_be_a_permutation_of_the_four_boxes():
    with pytest.raises(ValueError):
        make_env(class_to_box=(0, 0, 1, 2))


def test_the_real_env_context_camera_follows_the_rig_target():
    env, _, _ = make_env(rig=RigConfig(overhead_back_m=0.139))
    assert env.context_camera[0, 0] == pytest.approx(cameras.OVERHEAD_CAM_POS[0] - 0.139)


def test_a_jump_of_the_policy_goes_out_in_small_rows_from_rest_after_every_pause():
    env, arm, _ = make_env()
    limit = pacing.ROW_ACCEL_MAX[0] * env.period**2
    jump = _action()
    jump[0, 0] += 0.3
    for _ in range(4):
        env.step(jump)
    sent = np.array([row[0] for _, _, row in arm.pushes]) - HOME[0]
    assert np.diff(sent, 2, prepend=[0.0, 0.0]) == pytest.approx([limit] * 4, abs=1e-6)
    env._clock.advance(0.09)  # a forward
    env.step(jump)
    assert arm.pushes[-1][2][0] - arm.pushes[-2][2][0] == pytest.approx(limit, abs=1e-6)
