"""``scripts/real_fixed_set.py``: the two plans of the fixed trajectory set, checked as the
run will check them, and one token line on every exit path."""

import json
import os
import subprocess
import sys

import numpy as np

from helpers import ROOT, load_script
from maker_arm_lab.core import profile as core_profile
from maker_arm_lab.real import daemon_run, session

SCRIPT = ROOT / "scripts" / "real_fixed_set.py"
script = load_script(SCRIPT)
PROFILE = core_profile.load_profile()


def _main(tmp_path, capsys, *extra):
    profile = tmp_path / "profile.json"
    profile.write_text(json.dumps(PROFILE))
    code = script.main(["--profile", str(profile), "--out_dir", str(tmp_path / "set"), *extra])
    tokens = [x for x in capsys.readouterr().out.splitlines() if x.startswith("FIXED_SET_")]
    assert len(tokens) == 1
    name, body = tokens[0].split(" ", 1)
    return code, name, json.loads(body)


def test_the_two_plans_load_and_hold_the_set(tmp_path, capsys):
    code, name, body = _main(tmp_path, capsys)
    assert (code, name) == (0, "FIXED_SET_OK")
    out = tmp_path / "set"
    plans = {p: session.load_plan(out / p, PROFILE) for p in ("plan_a.json", "plan_b.json")}
    for segments in plans.values():
        for seg in segments:
            if seg["kind"] == "traj":
                daemon_run.check_ros_limits(seg["traj"], seg["label"])
    a = plans["plan_a.json"]
    labels = [s["label"] for s in a if s["kind"] == "traj"]
    # Each plan first walks to the pose: its holds are there, not at home.
    assert a[0]["label"] == "settle.npz" and a[1]["kind"] == "hold"
    assert np.allclose(a[0]["traj"]["q"], script.WORK)
    assert labels[1:5] == [f"tr_j{j}_{w}_0.npz" for j in (1, 2) for w in ("out", "back")]
    assert len(labels) == 13 and [s["record"] for s in a[-2:]] == ["push_free", "push_5n"]
    assert max(s["seconds"] for s in a if s["kind"] == "hold") == script.HOLD_S
    # Every transport comes back: the next file starts at the pose, with no walk.
    out_q, back_q = (np.load(out / f"tr_j2_{w}_1.npz")["q"] for w in ("out", "back"))
    assert np.allclose(out_q[0], script.WORK) and np.allclose(back_q[-1], script.WORK)
    assert np.allclose(out_q[-1], back_q[0])
    assert abs(out_q[-1, 1] - out_q[0, 1] + script.TRANSPORT_RAD) < 1e-12
    b = [s["label"] for s in plans["plan_b.json"] if s["kind"] == "traj"]
    assert b.pop(0) == "settle.npz"
    assert len(b) == 18 and all(x.startswith("slow_") for x in b)
    assert b[:3] == ["slow_j1_v005.npz", "slow_j1_v015.npz", "slow_j1_v025.npz"]
    q = np.load(out / "slow_j4_v015.npz")["q"]
    offset = q[:, 3] - script.WORK[3]
    assert np.ptp(np.delete(q, 3, axis=1), axis=0).max() == 0.0
    assert abs(offset.max() - 0.2) < 1e-9 and abs(offset.min() + 0.2) < 1e-9
    assert abs(offset[-1]) < 1e-9
    assert abs(np.abs(np.diff(offset)).max() / session.DT - 0.15) < 0.001  # whole ticks
    assert body["plans"]["plan_b.json"]["segments"] == 38
    assert body["plans"]["plan_a.json"]["seconds"] < 240 > body["plans"]["plan_b.json"]["seconds"]
    # Nothing is overwritten.
    code, name, body = _main(tmp_path, capsys)
    assert (code, name, body["reason"]) == (1, "FIXED_SET_FAIL", "exists")


def test_a_pose_at_a_joint_limit_writes_nothing(tmp_path, capsys):
    pose = [str(PROFILE["joints"][0]["q_hi"] - 0.2), "-0.95", "1.2", "-0.7", "-0.1", "0"]
    code, _, body = _main(tmp_path, capsys, "--pose", *pose)
    assert (code, body["reason"]) == (1, "traj") and "tr_j1_out_0.npz" in body["detail"]
    assert not (tmp_path / "set").exists()


def test_a_usage_error_prints_the_token():
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "AMENT_PREFIX_PATH")}
    out = subprocess.run(
        [sys.executable, str(SCRIPT)], capture_output=True, text=True, env=env, timeout=120,
        check=False,
    )  # fmt: skip
    tokens = [x for x in out.stdout.splitlines() if x.startswith("FIXED_SET_")]
    assert out.returncode == 2 and len(tokens) == 1
    assert json.loads(tokens[0].split(" ", 1)[1])["reason"] == "usage"
