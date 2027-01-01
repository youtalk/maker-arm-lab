"""The step scripts of a run on the real arm (``scripts/real_steps``), on the simulated arm."""

import importlib.util
import json
import os
import subprocess

import pytest

from daemon_runs import URDF, cli
from helpers import ROOT
from maker_arm_lab.real.rig import RigConfig

STEPS = ROOT / "scripts" / "real_steps"
REST = [0, -0.156, 0.149, 0, 0, 0]
START = [0, -1.766, 2.138, -1.237, -0.251, 0]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, STEPS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_where_names_the_places_that_the_steps_ask_for():
    place = _load("where").place
    halfway = [(a + b) / 2 for a, b in zip(REST, START, strict=True)]
    assert place(REST, REST, START) == "rest"
    assert place(START, REST, START) == "start"
    assert place(halfway, REST, START) == "between"
    assert place([1.0, *halfway[1:]], REST, START) == "other"


def test_the_gripper_map_keeps_its_two_corrections_apart():
    gripper = {"a": -0.05, "b_true": -0.004, "sim_under": 0.0015}
    m = _load("gripper_map").jaw_map({**gripper, "open_angle": -1.6, "shut_angle": -0.12})
    assert m["b"] == pytest.approx(-0.0055)
    assert m["open"] == pytest.approx((0.08 - 0.0055) / 2)  # one jaw: half the gap
    assert m["shut"] == pytest.approx((0.006 - 0.0055) / 2)


def test_look_says_why_the_shelf_is_not_ready():
    pytest.importorskip("cv2")
    faults = _load("look").faults
    rig = RigConfig(tray_centre=(0.195, 0.0), tray_interior=(0.14, 0.18))
    boxes = [(0.1, 0.2), (0.2, 0.2), (0.1, -0.2), (0.2, -0.2)]
    bricks = [(0.15, 0.0), (0.2, 0.05)]
    assert faults(boxes, bricks, [], 2, rig) == []
    assert faults(boxes[:3], bricks, [], 2, rig) == ["3 boxes, not two on each side"]
    assert faults([*boxes[:3], (0.3, -0.2)], bricks, [], 2, rig) == [
        "box out of its band [[300, -200]]"
    ]
    assert faults([*boxes[:3], (0.218, -0.176)], bricks, [], 2, rig) == []  # 3 mm are no fault
    assert faults(boxes, bricks, [], 0, rig) == [] and faults(boxes, [], [], 0, rig) == ["no brick"]
    assert faults(boxes, bricks[:1], [(0.273, 0.01)], 2, rig) == [
        "1 bricks, not 2",
        "OUTSIDE the picking area (x 125 to 265, y -90 to 90 mm): [[273, 10]]",
    ]


@pytest.fixture
def arm(tmp_path):
    """``arm.sh STEP`` on the simulated arm. Its daemon is gone at the end."""
    subprocess.run(
        [cli(), "export", "--sim", "--urdf", str(URDF), "--out_dir", str(tmp_path)], check=True
    )
    profile = json.loads((tmp_path / "sim_profile.json").read_text())
    profile["joints"][3]["q_lo"] = -1.6  # the start pose needs it
    (tmp_path / "profile.json").write_text(json.dumps(profile))
    (tmp_path / "rig.json").write_text("{}")
    (tmp_path / "arm.env").write_text(
        f"CLI={cli()}\nDYNAMICS=$ARM_DATA/dynamics_urdf.json\nSERVE_FLAGS=()\n"
    )
    env = {**os.environ, "ARM_DATA": str(tmp_path), "ARM_IF": "sim"}

    def step(*words, typed="", **more):
        return subprocess.run(
            ["bash", str(STEPS / "arm.sh"), *words],
            input=typed,
            capture_output=True,
            text=True,
            timeout=60,
            env={**env, **more},
            check=False,
        ).stdout

    yield step
    step("release", FORCE="1")
    step("stop")


def test_a_step_out_of_its_order_moves_nothing(arm):
    assert arm("walk") == "NO: no daemon runs, serve comes first\n"
    assert "41 C" in arm("serve", typed="yes\n", SIM_TEMP_C="41")
    assert arm("serve", typed="no\n").endswith("NO: nothing started\n")
    assert arm("serve", typed="yes\n").splitlines()[-1].endswith("refused: 0")
    assert "a daemon runs already" in arm("serve", typed="yes\n")
    # the simulated arm wakes up at zero, which is neither the rest nor the start pose
    assert "the arm is not at its rest" in arm("walk")
    assert "the arm is not at the start pose" in arm("jaws")
    assert "the arm would fall" in arm("release")
    assert "release comes first" in arm("stop")
    assert arm("release", FORCE="1") == "GOOD release: the motors are off\n"
    assert arm("stop") == "NO: no daemon runs\n"  # the simulator's ends with its torque
