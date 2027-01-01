"""The step scripts of a run on the real arm (``scripts/real_steps``), on the simulated arm."""

import importlib.util
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from daemon_runs import URDF, cli
from helpers import ROOT
from maker_arm_lab.real import shelf
from maker_arm_lab.real.rig import RigConfig

STEPS = ROOT / "scripts" / "real_steps"
REST = [0, -0.156, 0.149, 0, 0, 0]
START = [0, -1.766, 2.138, -1.237, -0.251, 0]
WAKES = "0,-1.57,1.57,0,0,0"
"""Where the simulated arm is when its daemon starts."""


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
    faults = shelf.faults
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


def test_look_says_when_the_camera_has_moved():
    assert shelf.camera_moved(1.0) == ("", "")
    why, remark = shelf.camera_moved(7.6)
    assert not why and "moved by 8 px" in remark
    for px, word in ((11.0, "THE CAMERA moved by 11 px"), (None, "the shelf's edges")):
        why, remark = shelf.camera_moved(px)
        assert why.startswith(word) and not remark
    assert shelf.verdict([], [(0.1, 0.2)], [(0.15, 0.0)]) == (
        "GOOD look: boxes [[100, 200]] bricks [[150, 0]] mm"
    )
    assert shelf.verdict(["no brick"], [], []) == "NO look: no brick | boxes [] bricks [] mm"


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


CLIENT = """import signal, sys, time
from pathlib import Path

def cut(*_):
    print('EVAL_FAIL {"reason": "interrupted"}', flush=True)
    sys.exit(1)

def wait_for(file):
    while not file.exists():
        time.sleep(0.02)

signal.signal(signal.SIGINT, cut)
call = Path(sys.argv[sys.argv.index("--wait_for") + 1])
print("CLIENT_WAITS", flush=True)
wait_for(call)
caller, bricks = call.read_text().split()
print("CAMERAS", bricks, Path(f"/proc/{caller}").exists(), flush=True)
wait_for(Path(f"{call}.arm"))
print("MOVES", flush=True)
time.sleep(0 if bricks == "1" else 60)
print("EVAL_OK {}", flush=True)
"""


@pytest.fixture
def stand_in(arm, tmp_path):
    """A client that only says how far it was called, for an arm.env with one line more.
    ``waits`` gives its process and its log, from the steps' own file."""
    fake = tmp_path / "client.py"
    fake.write_text(CLIENT)

    def use(line):
        with open(tmp_path / "arm.env", "a") as f:
            f.write(f"PYTHON={sys.executable}\nWRAP=({fake})\n{line}\n")

    def waits():
        pid, stem = (tmp_path / "runs" / "sim.waits").read_text().split()
        return Path(f"/proc/{pid}"), Path(f"{stem}.client.log")

    return use, waits


def test_the_client_loads_at_serve_and_takes_the_cameras_when_go_starts_to_walk(
    arm, stand_in, tmp_path
):
    use, waits = stand_in
    use(f"REST={WAKES}")
    assert arm("serve", typed="yes\n").splitlines()[-1].startswith("GOOD serve")
    client, log = waits()
    assert client.exists()
    out = arm("go", "1")
    assert log.read_text() == "CLIENT_WAITS\nCAMERAS 1 True\nMOVES\nEVAL_OK {}\n"
    words = ["GOOD walk", "GOOD jaws", "MOVES", "EVAL_OK", "GOOD back", "GOOD home"]
    at = [out.find(word) for word in words]
    assert -1 not in at and at == sorted(at)
    assert not client.exists() and not (tmp_path / "runs" / "sim.waits").exists()


def test_a_ctrl_c_reaches_the_client_and_the_arm_holds(arm, stand_in, tmp_path):
    """The signal goes to the step's process group, as from a terminal."""
    use, waits = stand_in
    use(f"START={WAKES}")
    arm("serve", typed="yes\n")
    client, log = waits()
    step = subprocess.Popen(
        ["bash", str(STEPS / "arm.sh"), "client"],
        stdout=subprocess.PIPE,
        text=True,
        env={**os.environ, "ARM_DATA": str(tmp_path), "ARM_IF": "sim"},
        start_new_session=True,
    )
    end = time.monotonic() + 20
    while "MOVES" not in log.read_text() and time.monotonic() < end:
        time.sleep(0.05)
    os.killpg(step.pid, signal.SIGINT)
    out, _ = step.communicate(timeout=20)
    assert 'EVAL_FAIL {"reason": "interrupted"}' in out and "THE ARM HOLDS" in out
    assert step.returncode == 3 and not client.exists()


def test_a_step_out_of_its_order_moves_nothing(arm):
    assert arm("walk") == "NO: no daemon runs, serve comes first\n"
    assert "41 C" in arm("serve", typed="yes\n", SIM_TEMP_C="41")
    assert arm("serve", typed="no\n").endswith("NO: nothing started\n")
    assert arm("serve", typed="yes\n").splitlines()[-1].endswith("refused: 0")
    assert "a daemon runs already" in arm("serve", typed="yes\n")
    # the simulated arm wakes up neither at its rest nor at the start pose
    assert "the arm is not at its rest" in arm("walk")
    assert "the arm is not at the start pose" in arm("jaws")
    assert "the arm would fall" in arm("release")
    assert "release comes first" in arm("stop")
    assert arm("release", FORCE="1") == "GOOD release: the motors are off\n"
    assert arm("stop") == "NO: no daemon runs\n"  # the simulator's ends with its torque
