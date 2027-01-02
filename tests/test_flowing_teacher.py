"""The recorder's ``--flow`` and ``--wrist_max_deg``: a cycle whose legs overlap, and a wrist that
keeps to one side."""

import json
import math
import sys
from itertools import pairwise
from pathlib import Path

import pytest
import torch

from maker_arm_lab.core import oracle
from maker_arm_lab.core.global_ik import GlobalIK, GraspTarget
from maker_arm_lab.tasks.manager_based.lego_sort import oracle_runtime

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import mj_generate_batch

# fmt: off
RIG = [
    "--attempts", "1", "--num_envs", "1", "--run_seed", "100", "--layout_seed", "5100",
    "--heap_k", "3", "--sparse_gap", "0.035", "--gripper", "continuous", "--perceived", "--tray",
    "--desk_boxes", "4", "--tray_lean", "30", "--deep_tray", "--deep_box_floor", "--release_lean",
    "--carry_via", "--lift_hold_steps", "10", "--release_steps", "10", "--landing_steps", "15",
    "--close_steps", "25", "--end_at_done", "--noise_scale", "0", "--no_cameras", "--probe",
]
# fmt: on
"""Three parts on the real rig's scene, at the pace the demonstrations of its view were taken."""


def _walk(monkeypatch, tmp_path, *flags):
    """(the run's meta, [(phase, commanded joints, commanded grasp centre)]) of one episode."""
    rows = []
    actions = oracle_runtime.OracleRig.actions

    def logged(rig):
        goal = rig.goals[0]
        out = actions(rig)
        name = goal.phase.name if goal is not None else None
        rows.append((name, rig.q_cmd[0].clone(), rig.ik.fk(rig.q_cmd[0])[0]))
        return out

    monkeypatch.setattr(oracle_runtime.OracleRig, "actions", logged)
    argv = [*RIG, "--out_dir", str(tmp_path), "--shard_name", "s", *flags]
    ok, exported, _ = mj_generate_batch.run(mj_generate_batch.parse_args(argv))
    assert ok and exported == 1
    return json.loads((tmp_path / "s.meta.json").read_text()), rows


def _handovers(rows, phases):
    """m/s: the commanded tip speed at every change from one of ``phases`` to the next leg."""
    speeds = []
    for (name, _, before), (after, _, now) in pairwise(rows):
        if name in phases and after != name and after is not None:
            speeds.append(float((now - before).norm()) * 30.0)
    return speeds


def _largest_step_change(rows):
    """m: the largest second difference of the commanded tip once the arm has settled."""
    tips = torch.stack([tip for name, _, tip in rows if name != "SETTLE"])
    return float(tips.diff(n=2, dim=0).norm(dim=1).max())


def test_a_flowing_cycle_stops_only_at_the_jaws(monkeypatch, tmp_path):
    meta, rows = _walk(monkeypatch, tmp_path, "--flow", "--descend_speed", "2.5")
    motion = {"flow": True, "wrist_max_deg": None, "release_share": 0.0}
    assert meta["run_meta"]["teacher_motion"] == motion
    assert meta["run_stats"]["parts_stowed"] == 3
    # LIFT, and HOVER and RETREAT between two parts, hand over in motion.
    assert min(_handovers(rows, {"LIFT"})) > 0.05
    assert min(_handovers(rows, {"RETREAT"})) > 0.05
    assert min(_handovers(rows, {"HOVER"})) > 0.02
    # The jaws close and open with the arm at rest, on the leg's own target.
    assert max(_handovers(rows, {"CLOSE", "RELEASE"})) < 0.02
    # No step in the command: 2.5 mm a control step squared is 2.3 m/s2.
    assert _largest_step_change(rows) < 0.0025


def test_the_jaws_open_while_the_arm_still_walks(monkeypatch, tmp_path):
    flags = ("--flow", "--descend_speed", "2.5", "--release_share", "0.2", "--release_steps", "4")
    meta, rows = _walk(monkeypatch, tmp_path, *flags)
    assert meta["run_meta"]["teacher_motion"]["release_share"] == 0.2
    assert meta["run_stats"]["parts_stowed"] == 3
    assert min(_handovers(rows, {"EXTEND"})) > 0.02
    assert sum(name == "RELEASE" for name, _, _ in rows) == 3 * 4
    assert _largest_step_change(rows) < 0.0025


def test_without_the_switch_every_leg_ends_at_rest(monkeypatch, tmp_path):
    meta, rows = _walk(monkeypatch, tmp_path, "--descend_speed", "2.5")
    motion = {"flow": False, "wrist_max_deg": None, "release_share": 0.0}
    assert meta["run_meta"]["teacher_motion"] == motion
    assert meta["run_stats"]["parts_stowed"] == 3
    assert max(_handovers(rows, {"LIFT", "RETREAT", "CLOSE", "RELEASE"})) < 0.02
    # And the DESCEND begins with a step, its rung's pick offset against the HOVER's.
    assert _largest_step_change(rows) > 0.004


def test_the_wrist_keeps_under_its_limit_at_every_pick(monkeypatch, tmp_path):
    flags = ("--flow", "--descend_speed", "2.5", "--wrist_max_deg", "45")
    meta, rows = _walk(monkeypatch, tmp_path, *flags)
    assert meta["run_stats"]["parts_stowed"] == 3
    picks = [q for (name, q, _), (after, _, _) in pairwise(rows) if name != after == "CLOSE"]
    assert len(picks) >= 3
    assert max(math.degrees(float(q[-1])) for q in picks) <= 45.0


def test_a_wrist_limit_keeps_a_branch_for_every_heading():
    full, kept = GlobalIK(), GlobalIK(wrist_max=math.radians(45.0))
    assert float(kept.upper[-1]) == pytest.approx(math.radians(45.0))
    assert kept.upper[:-1].tolist() == full.upper[:-1].tolist()
    over = 0
    for deg in range(-90, 90, 15):
        target = GraspTarget(
            (0.22, 0.05, 0.14),
            oracle_runtime.GRASP_TILT_RAD,
            math.radians(deg),
            oracle_runtime.LEAN_AZIMUTH,
        )
        free, under = (ik.solve(target, restarts=24) for ik in (full, kept))
        assert under is not None and float(under.q[-1]) <= math.radians(45.0) + 1e-9
        over += float(free.q[-1]) > math.radians(45.0)
        # The same place and, up to a half turn, the same jaws.
        assert torch.allclose(full.fk(under.q)[0], full.fk(free.q)[0], atol=1e-3)
    assert over > 0


def test_a_window_under_a_half_turn_is_refused(capsys):
    argv = ["--out_dir", "/tmp/x", "--wrist_max_deg"]
    assert mj_generate_batch.parse_args([*argv, "26"]).wrist_max_deg == 26.0
    with pytest.raises(SystemExit):
        mj_generate_batch.parse_args([*argv, "20"])
    assert "BATCH_FAIL" in capsys.readouterr().out


@pytest.mark.parametrize("flags", [["--release_share", "0.2"], ["--flow", "--release_share", "1"]])
def test_a_release_share_that_cannot_be_walked_is_refused(capsys, flags):
    with pytest.raises(SystemExit):
        mj_generate_batch.parse_args(["--out_dir", "/tmp/x", *flags])
    assert "BATCH_FAIL" in capsys.readouterr().out


def test_extend_ends_at_rest_because_the_jaws_open_there():
    assert oracle.Phase.EXTEND not in oracle_runtime.FLOW_PHASES
    assert oracle.Phase.DESCEND not in oracle_runtime.FLOW_PHASES
