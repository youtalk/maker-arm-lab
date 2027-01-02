"""The step scripts of a run on the real arm (``scripts/real_steps``), on the simulated arm."""

import importlib.util
import json
import os
import pty
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from daemon_runs import URDF, cli
from helpers import ROOT, load_script
from maker_arm_lab.real import shelf
from maker_arm_lab.real.rig import RigConfig
from maker_arm_lab.robots.frames import LOOK_JOINT_POS

STEPS = ROOT / "scripts" / "real_steps"
REST = [0, -0.156, 0.149, 0, 0, 0]
START = [-0.22, -1.54, 2.03, -1.385, -0.03, 0.05]
ZEROS = (0.0, -0.0236, -0.0883, -0.0632, 0.0309, 0.0)
"""rad: the first arm's joint zeros (its rig file). A motor's angle is the joint's less the zero."""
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


def test_the_arm_starts_from_the_look_pose():
    found = re.search(r"^START=([-0-9.,]+)", (STEPS / "arm.sh").read_text(), re.MULTILINE)[1]
    assert [float(v) for v in found.split(",")] == START
    joints = [v + zero for v, zero in zip(START, ZEROS, strict=True)]
    assert joints == pytest.approx(list(LOOK_JOINT_POS.values()), abs=2e-3)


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
        "PUSH the far right box, seen from the arm, 9 cm toward the arm"
    ]
    assert faults([(0.03, 0.24), *boxes[1:]], bricks, [], 2, rig) == [
        "PUSH the near left box, seen from the arm, 2 cm away from the arm and 2 cm inward"
    ]
    assert faults([*boxes[:3], (0.218, -0.176)], bricks, [], 2, rig) == []  # 3 mm are no fault
    assert faults(boxes, bricks, [], 0, rig) == [] and faults(boxes, [], [], 0, rig) == ["no brick"]
    assert faults(boxes, bricks[:1], [(0.273, 0.01)], 2, rig) == [
        "1 bricks, not 2",
        "OUTSIDE the picking area (x 125 to 265, y -90 to 90 mm): [[273, 10]]",
    ]


def test_look_says_that_the_arm_leaves_the_bricks_at_the_far_edge():
    """What the worker read before the run of 2027-01-01 11:59: the area's edge cut one brick, and the
    middle of another lay outside. At y -103 mm it reads a box's rim."""
    rig = RigConfig(tray_centre=(0.195, 0.0), tray_interior=(0.14, 0.18), parts=((0.0318, 0.0158),))
    reply = {
        "detections": [
            {"centre": [0.233, 0.058, 0.0], "size": [0.0318, 0.0158, 0.0096]},
            {"centre": [0.254, -0.011, 0.0], "size": [0.0238, 0.0078, 0.0096]},
            {"centre": [0.181, -0.041, 0.0], "size": [0.0798, 0.0318, 0.0096]},
        ],
        "outside": [[0.267, 0.051], [0.197, -0.103]],
    }
    far = shelf.far_edge(reply, rig)
    assert far == [[0.254, -0.011, 0.0], [0.267, 0.051]]
    words = shelf.pull(far, rig)
    assert "2 MORE at the far edge" in words and "pull them 3 cm toward the arm" in words
    assert shelf.pull([], rig) == "" and shelf.far_edge({"detections": []}, rig) == []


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


CLIENT = """import os, signal, sys, time
from pathlib import Path

def cut(*_):
    print('EVAL_FAIL {"reason": "interrupted"}', flush=True)
    sys.exit(1)

def wait_for(file):
    while not file.exists():
        time.sleep(0.02)

def pictures(when):
    if os.environ.get("DARK") == when:
        print('EVAL_FAIL {"reason": "camera", "detail": "THE WRIST CAMERA"}', flush=True)
        sys.exit(1)

signal.signal(signal.SIGINT, cut)
call = Path(sys.argv[sys.argv.index("--wait_for") + 1])
pictures("serve")
print("CLIENT_WAITS", flush=True)
wait_for(call)
caller, bricks = call.read_text().split()
pictures("go")
print("CLIENT_SEES", bricks, Path(f"/proc/{caller}").exists(), flush=True)
wait_for(Path(f"{call}.arm"))
print("MOVES", flush=True)
if os.environ.get("HOT"):
    print('EVAL_FAIL {"reason": "watchdog_hot"}', flush=True)
    sys.exit(1)
time.sleep(0 if bricks == "1" else 60)
print("EVAL_OK {}", flush=True)
"""
"""A client that only says how far it was called."""


@pytest.fixture
def arm(tmp_path):
    """``arm.sh STEP`` on the simulated arm, with the client above. Its daemon is gone at the end."""
    subprocess.run(
        [cli(), "export", "--sim", "--urdf", str(URDF), "--out_dir", str(tmp_path)], check=True
    )
    profile = json.loads((tmp_path / "sim_profile.json").read_text())
    profile["joints"][3]["q_lo"] = -1.6  # the start pose needs it
    (tmp_path / "profile.json").write_text(json.dumps(profile))
    (tmp_path / "rig.json").write_text("{}")
    (tmp_path / "client.py").write_text(CLIENT)
    (tmp_path / "arm.env").write_text(
        f"CLI={cli()}\nDYNAMICS=$ARM_DATA/dynamics_urdf.json\nSERVE_FLAGS=()\n"
        f"PYTHON={sys.executable}\nWRAP=($ARM_DATA/client.py)\n"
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


@pytest.fixture
def waits(tmp_path):
    """The process of the client that waits and its log, from the steps' own file."""

    def read():
        pid, stem = (tmp_path / "runs" / "sim.waits").read_text().split()
        return Path(f"/proc/{pid}"), Path(f"{stem}.client.log")

    return read


@pytest.fixture
def put(tmp_path):
    """One line more in arm.env."""

    def add(line):
        with open(tmp_path / "arm.env", "a") as f:
            f.write(f"{line}\n")

    return add


def test_the_client_loads_before_the_torque_and_the_torque_ends_at_the_rest(
    arm, put, waits, tmp_path
):
    put(f"REST={WAKES}")
    assert arm("serve", typed="yes\n").splitlines()[-1].startswith("GOOD serve")
    client, log = waits()
    assert client.exists()
    out = arm("go", "1")
    assert log.read_text() == "CLIENT_WAITS\nCLIENT_SEES 1 True\nMOVES\nEVAL_OK {}\n"
    words = ["walk", "jaws", "MOVES", "EVAL_OK", "back", "home", "release"]
    words = [word if word.isupper() else f"GOOD {word}" for word in words]
    at = [out.find(word) for word in words]
    assert -1 not in at and at == sorted(at)
    assert not client.exists() and not (tmp_path / "runs" / "sim.waits").exists()
    assert arm("status") == " no daemon\n"


def test_a_dark_camera_is_refused_before_the_torque_and_again_before_the_walk(arm, put, tmp_path):
    put(f"REST={WAKES}")
    out = arm("serve", typed="yes\n", DARK="serve")
    assert "THE WRIST CAMERA" in out and out.endswith("NO: nothing started, the torque is off\n")
    assert not (tmp_path / "runs" / "sim.waits").exists() and arm("status") == " no daemon\n"
    assert "GOOD serve" in arm("serve", typed="yes\n", DARK="go")
    out = arm("go", "1")
    assert "THE WRIST CAMERA" in out and "GOOD walk" not in out
    assert "GOOD release" in out and arm("status") == " no daemon\n"


def test_a_hot_motor_ends_the_episode_and_the_arm_folds_itself(arm, put):
    put(f"REST={WAKES}")
    arm("serve", typed="yes\n", HOT="1")
    out = arm("go", "2")
    assert "A motor is at its limit" in out and "GOOD back" in out and "GOOD release" in out


def test_the_steps_start_the_arm_up_to_the_client_s_limit():
    from maker_arm_lab.real.arm import START_TEMP_C, STOP_TEMP_C

    text = (STEPS / "arm.sh").read_text()
    limit = {k: int(text.split(f"{k}_MAX_C=")[1].split()[0]) for k in ("SERVE", "START", "HOME")}
    assert limit["SERVE"] < limit["START"] == START_TEMP_C < STOP_TEMP_C < limit["HOME"]


def test_a_ctrl_c_reaches_the_client_and_the_arm_holds(arm, put, waits, tmp_path):
    """The signal goes to the step's process group, as from a terminal."""
    put(f"START={WAKES}")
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


def _on_a_terminal(tmp_path, step):
    """``arm.sh STEP`` on a terminal of its own: the process and the terminal's other end."""
    ours, theirs = pty.openpty()
    run = subprocess.Popen(
        ["setsid", "--ctty", "bash", str(STEPS / "arm.sh"), step],
        stdin=theirs,
        stdout=theirs,
        stderr=theirs,
        env={**os.environ, "ARM_DATA": str(tmp_path), "ARM_IF": "sim"},
    )
    os.close(theirs)
    return run, ours


def test_conduits_buttons_take_the_arm_through_a_run(arm, put, tmp_path):
    """``real_buttons.py`` with this script: torque and motion only after ``confirm``, ``halt`` beside
    ``go``, and the way home."""
    put(f"REST={WAKES}")
    said, stop = [], threading.Event()
    env = {**os.environ, "ARM_DATA": str(tmp_path), "ARM_IF": "sim"}
    steps = load_script("real_buttons").Steps(
        ["bash", str(STEPS / "arm.sh")], env, tmp_path / "logs", said.append
    )

    def listen():
        while not stop.wait(0.05):
            steps.poll()

    def hears(text):
        end = time.monotonic() + 30
        while not any(text in line for line in said):
            assert time.monotonic() < end, (text, said)
            time.sleep(0.05)

    thread = threading.Thread(target=listen)
    thread.start()
    try:
        assert steps.press("serve")[0]
        hears("CONFIRM serve?")
        assert steps.press("status") == (True, "no daemon")
        assert steps.press("confirm")[0]
        hears("serve: ended (0)")
        assert steps.press("go")[0] and "holding" in steps.press("status")[1]
        assert steps.press("confirm")[0]
        hears("go: MOVES")
        assert steps.press("halt")[0]
        hears("go: ended (3)")
        assert any("THE ARM HOLDS" in line for line in said)
        assert steps.press("home")[0] and steps.press("confirm")[0]
        hears("home: ended (0)")
        assert steps.press("halt") == (True, "nothing moves the arm no daemon")
        assert steps.press("status") == (True, "no daemon")
    finally:
        stop.set()
        thread.join()


def test_the_client_stays_on_its_cores(arm, put, waits):
    core = min(os.sched_getaffinity(0))
    put(f"CORES={core}")
    arm("serve", typed="yes\n")
    assert os.sched_getaffinity(int(waits()[0].name)) == {core}


def test_a_closed_terminal_does_not_stop_the_way_home(arm, put, tmp_path):
    put(f"START={WAKES}")
    arm("serve", typed="yes\n")
    run, terminal = _on_a_terminal(tmp_path, "home")
    time.sleep(1.5)
    os.close(terminal)
    assert run.wait(timeout=40) == 0
    assert "GOOD release" in (tmp_path / "runs" / "sim.home.log").read_text()
    assert arm("status") == " no daemon\n"


def test_a_ctrl_c_on_the_way_home_holds_the_arm_and_says_so(arm, put, tmp_path):
    put(f"START={WAKES}")
    arm("serve", typed="yes\n")
    run, terminal = _on_a_terminal(tmp_path, "home")
    time.sleep(1.5)
    os.write(terminal, b"\x03")
    assert run.wait(timeout=20) == 3
    assert b"THE ARM HOLDS" in os.read(terminal, 1 << 16)
    os.close(terminal)
    assert "GOOD release" in arm("home")


def test_a_step_out_of_its_order_moves_nothing(arm, waits):
    assert arm("walk") == "NO: no daemon runs, serve comes first\n"
    out = arm("serve", typed="yes\n", SIM_TEMP_C="48")
    assert "48 C, and 45 C is the limit: wait about 5 minutes" in out and "torque" not in out
    assert arm("serve", typed="no\n").endswith("NO: nothing started\n")
    with pytest.raises(FileNotFoundError):
        waits()  # the client does not keep the cameras
    assert arm("serve", typed="yes\n").splitlines()[-1].endswith("refused: 0")
    assert "a daemon runs already" in arm("serve", typed="yes\n")
    # the simulated arm wakes up neither at its rest nor at the start pose
    assert "the arm is not at its rest" in arm("walk")
    assert "the arm is not at the start pose" in arm("jaws")
    assert "the arm would fall" in arm("release")
    assert "release comes first" in arm("stop")
    assert arm("release", FORCE="1") == "GOOD release: the motors are off\n"
    assert arm("stop") == "NO: no daemon runs\n"  # the simulator's ends with its torque
