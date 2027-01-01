"""MS5 design section 4.3: the arm backend over maker_arm_rs, on the SDK's own simulator."""

import contextlib
import math
import subprocess
import time

import maker_arm_rs
import numpy as np
import pytest

import daemon_runs
from maker_arm_lab.assets.urdf_prep import ARM_JOINT_NAMES
from maker_arm_lab.core import dynamics_model as dm
from maker_arm_lab.core import grasp
from maker_arm_lab.core.global_ik import GlobalIK
from maker_arm_lab.core.parts import MAX_GRASP_WIDTH
from maker_arm_lab.core.profile import gripper_angle, sim_profile
from maker_arm_lab.real import arm as real_arm
from maker_arm_lab.real import loop_record
from maker_arm_lab.robots.frames import GRIPPER_OPEN_POS, HOME_JOINT_POS

HOME = [HOME_JOINT_POS[n] for n in ARM_JOINT_NAMES]


def test_jaw_fraction_inverts_the_provisional_transmission_and_clips():
    profile = sim_profile()
    for f in (0.0, 0.25, 1.0):
        assert real_arm.jaw_fraction(profile, gripper_angle(profile, f)) == pytest.approx(f)
    g = profile["joints"][6]
    # the vendor profile opens toward negative angles: q_lo is open, q_hi closed
    assert real_arm.jaw_fraction(profile, g["q_lo"] - 0.5) == 1.0
    assert real_arm.jaw_fraction(profile, g["q_hi"] + 0.5) == 0.0


def test_the_gripper_map_replaces_the_provisional_one():
    profile = sim_profile()
    g = profile["joints"][6]
    a, b = -0.050667, -0.001733  # m per rad, m: the map measured on the arm (maker_arm_ros2)
    full = a * g["q_lo"] + b
    mid = 0.5 * (g["q_lo"] + g["q_hi"])
    got = real_arm.jaw_fraction(profile, mid, gripper_map=(a, b))
    assert got == pytest.approx((a * mid + b) / full)
    assert real_arm.jaw_fraction(profile, g["q_lo"], gripper_map=(a, b)) == pytest.approx(1.0)
    assert real_arm.jaw_fraction(profile, g["q_lo"] - 1.0, gripper_map=(a, b)) == 1.0
    assert real_arm.jaw_fraction(profile, g["q_hi"] + 5.0, gripper_map=(a, b)) == 0.0
    # without the map the provisional line stays
    assert real_arm.jaw_fraction(profile, mid) == real_arm.jaw_fraction(
        profile, mid, gripper_map=None
    )
    with pytest.raises(ValueError, match="open limit"):
        real_arm.jaw_fraction(profile, mid, gripper_map=(-a, b))


def test_the_pick_jacobian_predicts_a_small_motion():
    ik = GlobalIK()
    jac = real_arm.pick_jacobian(ik, HOME)
    dq = np.array([0.01, -0.02, 0.015, 0.0, 0.01, -0.01]) * 0.01
    moved = real_arm.pick_point(ik, np.array(HOME) + dq) - real_arm.pick_point(ik, HOME)
    assert jac.shape == (3, 6) and jac @ dq == pytest.approx(moved, abs=1e-7)


def test_the_reference_acceleration_is_the_second_difference():
    dt = 1.0 / 30.0
    targets = [[0.5 * 2.0 * (k * dt) ** 2] * 6 for k in range(3)]
    assert real_arm.reference_acceleration(targets, dt) == pytest.approx((2.0,) * 6)
    assert real_arm.reference_acceleration(targets[:2], dt) == (0.0,) * 6


def test_a_static_arm_whose_motors_carry_gravity_has_no_contact_residual():
    dynamics = dm.dynamics(dm.urdf_bodies())
    tau = dynamics.gravity(HOME)
    residual = real_arm.contact_residual(dynamics, HOME, (0.0,) * 6, (0.0,) * 6, tau)
    assert residual == pytest.approx((0.0,) * 6, abs=1e-9)


def test_the_sdk_arm_starts_pushes_holds_and_stops_on_the_sdk_simulator():
    sdk = real_arm.SdkArm.connect("sim", dm.dynamics(dm.urdf_bodies()))
    try:
        first = sdk.start()
        assert first.state == "enabled" and first.alive and len(first.q) == 6
        target = list(first.q)
        target[0] += 0.02
        sdk.push(sdk.now() + 0.05, 1.0 / 30.0, [*target, first.gripper])
        time.sleep(0.5)
        moved = sdk.read()
        assert abs(moved.q[0] - target[0]) < abs(first.q[0] - target[0])
        telemetry = sdk.telemetry()
        assert telemetry["tick_t"] - first.t > 0.3
        assert telemetry["max_interval"] > 0.0 and math.isfinite(telemetry["max_interval"])
        sdk.hold()
        time.sleep(0.3)
        assert sdk.now() is None
        with pytest.raises(RuntimeError):
            sdk.push(0.0, 1.0 / 30.0, [*target, first.gripper])
        assert sdk.read().state == "enabled"
    finally:
        sdk.stop()
    assert sdk.read() is None or sdk.read().state != "enabled"


def test_the_sdk_arm_connects_with_a_reduced_profile_and_sends_its_gains():
    profile = maker_arm_rs.profile()
    for j in profile["joints"]:
        j["kp"] *= 0.5
    sdk = real_arm.SdkArm.connect("sim", dm.dynamics(dm.urdf_bodies()), profile=profile)
    try:
        sdk.start()
        time.sleep(0.2)
        ticks, trk = sdk.drain()
        assert len(ticks["t"]) > 10 and len(trk["tick_t"]) > 10
        cap = np.array([j["kp"] for j in profile["joints"]])
        assert (np.asarray(ticks["cmd_kp"]) <= cap + 1e-9).all()
    finally:
        sdk.stop()


def test_a_raised_profile_is_refused_before_the_sdk_arm_connects():
    profile = maker_arm_rs.profile()
    profile["joints"][2]["tau_max"] *= 2.0
    with pytest.raises(ValueError, match=r"joints\[2\]\.tau_max"):
        real_arm.SdkArm.connect("can-does-not-exist", dm.dynamics(dm.urdf_bodies()),
                                profile=profile)  # fmt: skip


def test_gripper_angle_of_inverts_jaw_fraction_under_a_map_and_clamps():
    profile = sim_profile()
    g = profile["joints"][6]
    for gripper_map in ((-0.050667, -0.001733), (-0.03, 0.002), None):
        for f in np.linspace(0.0, 1.0, 11):
            angle = real_arm.gripper_angle_of(profile, float(f), gripper_map)
            assert g["q_lo"] <= angle <= g["q_hi"]
            if gripper_map is None or f > 0.0:
                assert real_arm.jaw_fraction(profile, angle, gripper_map) == pytest.approx(f)
    # a map whose closed gap is positive cannot reach fraction 0: the command stops at q_hi
    assert real_arm.gripper_angle_of(profile, 0.0, (-0.03, 0.002)) == g["q_hi"]
    with pytest.raises(ValueError):
        real_arm.gripper_angle_of(profile, 0.5, (0.0, 0.05))


def test_the_jaw_map_keeps_a_parts_metres_and_reads_the_arms_full_opening_as_full():
    full, arm_open = GRIPPER_OPEN_POS, 0.0398
    widest = grasp.landing_half_gap(MAX_GRASP_WIDTH)
    for jaw in (0.0, 0.0079, widest):
        assert real_arm.arm_jaw(jaw, arm_open) == jaw == real_arm.urdf_jaw(jaw, arm_open)
    assert real_arm.arm_jaw(full, arm_open) == pytest.approx(arm_open)
    travel = np.linspace(0.0, full, 40)
    mapped = [real_arm.arm_jaw(float(j), arm_open) for j in travel]
    assert (np.diff(mapped) > 0.0).all()
    assert [real_arm.urdf_jaw(j, arm_open) for j in mapped] == pytest.approx(list(travel))
    # On an arm with the URDF's travel the map does nothing.
    assert [real_arm.arm_jaw(float(j), full) for j in travel] == pytest.approx(list(travel))
    # A pressed jaw and one past the limit stay in the travel.
    assert (real_arm.urdf_jaw(-0.002, arm_open), real_arm.urdf_jaw(0.05, arm_open)) == (0.0, full)


class _Client:
    """``maker_arm_rs.DaemonClient`` as ``DaemonArm`` uses it, with a reply the test edits."""

    def __init__(self, **snap):
        self.snap = {
            "mode": "holding",
            "t": 3.0,
            "positions": [*HOME, 0.03],
            "velocities": [0.0] * 7,
            "torques": [0.5] * 7,
            "temperatures": [30.0] * 7,
            "fault": 0,
            "clamped": 4,
            "refused": 0,
            "digest": "00ff",
            "age": 0.004,
            "following": False,
            "slowed": 0,
            "error": None,
            **snap,
        }
        self.calls = []

    def snapshot(self):
        return dict(self.snap)

    def activate(self):
        self.calls.append("activate")
        self.snap |= {"mode": "following", "following": True}

    def deactivate(self):
        self.calls.append("deactivate")
        self.snap |= {"mode": "holding", "following": False}


def test_the_daemon_arm_starts_only_a_held_and_cool_arm():
    client = _Client()
    reading = real_arm.DaemonArm(client).start()
    assert client.calls == ["activate"] and reading.state == "enabled" and reading.alive
    assert reading.q == pytest.approx(HOME) and reading.gripper == 0.03
    silent = [math.nan] * 7
    for snap, why in (
        ({"mode": "released"}, "released"),
        ({"mode": "fault", "fault": 7}, "fault 7"),
        ({"temperatures": [30.0, 30.0, 45.0, 30.0, 30.0, 30.0, 30.0]}, "link_004_joint is at 45"),
        ({"temperatures": silent}, "nan C"),
    ):
        client = _Client(**snap)
        with pytest.raises(RuntimeError, match=why):
            real_arm.DaemonArm(client).start()
        assert client.calls == []


def test_the_daemon_arm_says_how_far_behind_its_due_time_a_row_is_played():
    """The loop record reads the picture age of a played row with it."""
    assert real_arm.DaemonArm.lead_s == real_arm.STREAM_LEAD_S == loop_record.LEAD_S
    assert not hasattr(real_arm.SdkArm, "lead_s")


def test_the_daemon_arm_reads_as_enabled_only_while_the_daemon_follows_a_cool_arm():
    client = _Client()
    arm = real_arm.DaemonArm(client)
    arm.start()
    client.snap["temperatures"] = [30.0, 59.9, math.nan, 30.0, 30.0, 30.0, 30.0]
    assert arm.read().state == "enabled"
    client.snap["temperatures"] = [30.0, 30.0, 60.0, 30.0, 30.0, 30.0, 30.0]
    hot = arm.read()
    assert hot.state == "hot" and "link_004_joint at 60.0 C" in hot.fault
    client.snap["temperatures"] = [30.0] * 7
    assert arm.telemetry()["hottest_c"] == 60.0 and arm.telemetry()["clamped"] == 4
    client.snap["age"] = 0.3
    assert not arm.read().alive
    client.snap |= {"age": 0.004, "following": False, "mode": "refused", "error": "refused a row"}
    assert (arm.read().state, arm.read().fault) == ("refused", "refused a row")


@contextlib.contextmanager
def _daemon(tmp_path):
    """``maker-arm-cli serve`` of the pinned revision on its simulator, with the files that
    ``export --sim`` writes from the vendored URDF."""
    files, socket = tmp_path / "files", tmp_path / "d.sock"
    files.mkdir()
    daemon_runs._run_cli(["export", "--sim", "--urdf", daemon_runs.URDF, "--out_dir", files])
    args = ["--interface", "sim", "--persist", "--socket", socket]
    args += ["--profile", files / "sim_profile.json", "--dynamics", files / "dynamics_urdf.json"]
    process = subprocess.Popen(
        [daemon_runs.cli(), "serve", *map(str, args)], stdout=subprocess.PIPE, text=True
    )
    try:
        assert "SERVE_READY" in process.stdout.readline()
        yield socket, files / "dynamics_urdf.json"
    finally:
        process.kill()  # a daemon that holds an arm ignores SIGTERM
        process.wait(timeout=10)


def test_the_daemon_arm_moves_holds_and_leaves_the_daemons_arm_held(tmp_path):
    with _daemon(tmp_path) as (socket, model):
        dm.from_model(model)  # the daemon's file reads as the loop's model
        arm = real_arm.DaemonArm.connect("can0", str(socket))
        assert arm.release_command == f"maker-arm-cli release --socket {socket}"
        first = arm.start()
        target = [q + 0.05 for q in first.q]
        period = 1.0 / 30.0
        for k in range(1, 16):
            row = [a + k / 15 * (b - a) for a, b in zip(first.q, target)]
            arm.push(arm.now() + period, period, [*row, 0.03])
            time.sleep(period)
        time.sleep(0.3)
        moved = arm.read()
        assert moved.state == "enabled" and moved.q == pytest.approx(target, abs=0.02)
        assert moved.gripper == pytest.approx(0.03, abs=0.005)
        arm.hold()
        assert arm.read().state == "holding"
        with pytest.raises(RuntimeError):
            arm.push(0.0, period, [*target, 0.03])
        arm.stop()
        del arm
        # The daemon outlives the client and still holds: the next one finds the arm there.
        again = real_arm.DaemonArm.connect("can0", str(socket)).read()
        assert again.state == "holding" and again.q == pytest.approx(target, abs=0.02)


def test_a_row_sent_one_period_ahead_never_lets_the_stream_run_dry():
    sent = []
    arm = real_arm.DaemonArm.__new__(real_arm.DaemonArm)
    arm.client = type("Client", (), {"push": lambda self, t0, dt, rows: sent.append(t0)})()
    period, late = 1.0 / 15.0, 0.009  # the rig's rows came up to 9 ms late
    for k in range(5):
        arm.push(k * period + period, period, [0.0] * 7)
    # The stream's frame just before row k + 1 comes reads the plan 20 ms ahead.
    assert all(sent[k] > (k + 1) * period + late + 0.020 for k in range(5))
