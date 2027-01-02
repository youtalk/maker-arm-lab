"""The viewer's side door to the cameras (``real.view``, ``scripts/real_view.py``): it must never
cost the program that reads a camera anything."""

import json
import os
import signal
import subprocess
import sys
import threading
import time
import types
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

import maker_arm_lab.real
from helpers import load_script
from maker_arm_lab.core.parts import PART_CLASSES
from maker_arm_lab.core.perception import Detection
from maker_arm_lab.real import view
from maker_arm_lab.real.rig import RigConfig

cv2 = pytest.importorskip("cv2")
from maker_arm_lab.real.uvc import UvcReader

DEV = "/dev/video9"
FRAME = np.arange(1080 * 1920 * 3, dtype=np.uint8).reshape(1080, 1920, 3)


class Device:
    """A fake ``cv2.VideoCapture``. It does not open its first ``busy`` times."""

    def __init__(self, busy=0):
        self.busy, self.opened, self.open = busy, 0, False

    def __call__(self, device, backend):
        self.opened += 1
        self.open = self.opened > self.busy
        return self

    def isOpened(self):
        return self.open

    def set(self, key, value):
        pass

    def grab(self):
        return self.open

    def retrieve(self):
        return True, FRAME

    def read(self):
        time.sleep(0.005)
        return True, FRAME

    def release(self):
        self.open = False


@pytest.fixture
def device(monkeypatch):
    def install(**kw):
        dev = Device(**kw)
        monkeypatch.setattr(cv2, "VideoCapture", dev)
        return dev

    return install


def _until(done, timeout_s=3.0):
    end = time.monotonic() + timeout_s
    while not (got := done()) and time.monotonic() < end:
        time.sleep(0.002)
    assert got
    return got


def test_one_program_at_a_time_holds_a_camera(device):
    dev = device()
    first = UvcReader(DEV, (1920, 1080), lambda *a: None, name="overhead")
    assert view.claimed(DEV) and not view.claimed("/dev/video8")
    with pytest.raises(RuntimeError, match="another program reads /dev/video9"):
        UvcReader(DEV, (1920, 1080), lambda *a: None)
    assert dev.opened == 1 and dev.open  # the second one never reached the camera
    first.close()
    assert not view.claimed(DEV)


def test_the_lock_is_the_one_of_flock_and_ends_with_its_process():
    code = "import fcntl, sys; f = open(sys.argv[1], 'a'); fcntl.flock(f, 2); print(1, flush=True); input()"
    child = subprocess.Popen(
        [sys.executable, "-c", code, str(view.lock_path(DEV))],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE,
    )  # fmt: skip
    child.stdout.readline()
    assert view.claimed(DEV)
    os.kill(child.pid, signal.SIGKILL)
    child.communicate()
    assert not view.claimed(DEV)


def test_a_reader_waits_for_the_viewer_to_let_go_of_the_camera(device):
    dev = device(busy=2)
    UvcReader(DEV, (1920, 1080), lambda *a: None).close()
    assert dev.opened == 3


def test_a_reader_leaves_copies_only_for_a_viewer(device):
    device()
    seen = []
    reader = UvcReader(DEV, (1920, 1080), lambda *a: seen.append(a), name="overhead").start()
    _until(lambda: len(seen) > 5)
    assert not view.VIEW_DIR.exists()
    view.VIEW_DIR.mkdir()
    first, at = _until(lambda: view.get("overhead"))
    count = len(seen)
    _, again = _until(lambda: view.get("overhead", at))
    reader.close()
    assert np.array_equal(first, FRAME[::2, ::2])
    assert again - at >= 0.9 * view.PERIOD_NS and len(seen) - count > 5  # a copy of a few frames


def test_a_copy_that_cannot_be_written_is_dropped():
    view.VIEW_DIR.mkdir()
    (view.VIEW_DIR / "wrist.npy.tmp").mkdir()
    view.put("wrist", FRAME)
    assert view.get("wrist") is None


def test_the_viewer_gives_the_camera_to_a_program_and_shows_its_copies(device):
    dev, view_script = device(), load_script("real_view")
    view.VIEW_DIR.mkdir()
    view.put("overhead", FRAME[:480, :640])  # left by a program that is gone
    time.sleep(0.01)
    camera = view_script.Camera("overhead", DEV, (1920, 1080))
    assert camera.picture()[0].shape == FRAME.shape and dev.open
    with view.claim(DEV):
        assert camera.picture() is None and not dev.open
        view.put("overhead", FRAME)
        assert np.array_equal(camera.picture()[0], FRAME[::2, ::2])
        assert camera.picture() is None  # the same copy is not a new picture
    assert camera.picture()[0].shape == FRAME.shape and dev.open
    camera.close()


def test_the_folder_goes_although_a_reader_writes_into_it():
    view.VIEW_DIR.mkdir()
    view.put("wrist", FRAME)
    (view.VIEW_DIR / "overhead.npy.tmp").write_bytes(b"half a frame")
    view.VIEW_DIR.with_suffix(".old").mkdir()  # of a viewer that was killed
    view.remove_folder()
    assert not list(view.VIEW_DIR.parent.glob("copies*"))
    view.remove_folder()  # none is fine


def _viewer(monkeypatch, tmp_path, error=None):
    """``real_view``'s script with a fake router and no ROS, that router, and the arguments."""
    script = load_script("real_view")
    router = subprocess.Popen(["sleep", "60"])

    class Sender:
        def __init__(self, names):
            if error is not None:
                raise error

        def send(self, *_):
            pass

        send_scene = send

        def close(self):
            pass

    fake = types.ModuleType("maker_arm_lab.real.ros")
    fake.ViewSender = Sender
    monkeypatch.setitem(sys.modules, "maker_arm_lab.real.ros", fake)
    monkeypatch.setattr(maker_arm_lab.real, "ros", fake, raising=False)
    monkeypatch.setattr(script, "stand_aside", lambda rig: None)
    monkeypatch.setattr(script, "start_router", lambda *_: router)
    monkeypatch.setattr(script.signal, "signal", lambda *a: None)
    monkeypatch.setenv("ZENOH_CONFIG_OVERRIDE", "")
    monkeypatch.setenv("RMW_IMPLEMENTATION", "")
    rig = RigConfig(overhead_device=DEV, overhead_size=(1920, 1080), wrist_size=(640, 480))
    (tmp_path / "rig.json").write_text(rig.to_json())
    args = script.build_parser().parse_args(["--rig", str(tmp_path / "rig.json"), "--net", "lo"])
    return script, router, args


@pytest.mark.parametrize("fails", ["sender", "folder"])
def test_an_error_leaves_no_router_and_no_folder(monkeypatch, tmp_path, fails):
    error = RuntimeError("no session") if fails == "sender" else None
    script, router, args = _viewer(monkeypatch, tmp_path, error)
    if fails == "folder":
        view.VIEW_DIR.write_text("a file in its place")
    with pytest.raises((RuntimeError, FileExistsError)):
        script._run(args)
    assert router.poll() is not None and not view.VIEW_DIR.exists()


def test_a_new_address_ends_the_viewer_and_a_short_loss_of_the_network_does_not(
    monkeypatch, tmp_path, device
):
    """The router lets nobody in through an address that it did not see at its start."""
    device()
    script, router, args = _viewer(monkeypatch, tmp_path)
    monkeypatch.setattr(script, "ros_program", lambda *_: "true")
    seen = ["10.0.0.1", "10.0.0.1", None, "10.0.0.1", "10.0.0.2"]
    monkeypatch.setattr(script, "address", lambda net: seen.pop(0))
    token, code = script._run(args)
    assert code == 1 and "has a new address, 10.0.0.1 is gone" in token
    assert not seen and router.poll() is not None and not view.VIEW_DIR.exists()


def test_the_address_of_an_interface():
    address = load_script("real_view").address
    assert address("lo") == "127.0.0.1" and address("no_such_net") is None


def test_the_router_ends_with_a_killed_viewer():
    code = (
        "import importlib.util, subprocess, sys, time\n"
        "s = importlib.util.spec_from_file_location('v', 'scripts/real_view.py')\n"
        "v = importlib.util.module_from_spec(s); s.loader.exec_module(v)\n"
        "c = subprocess.Popen([*v.WITH_PARENT, 'sleep', '60'])\n"
        "print(c.pid, flush=True); time.sleep(60)"
    )
    viewer = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    child = Path("/proc", viewer.stdout.readline().strip(), "stat")
    assert child.exists()
    viewer.kill()
    viewer.communicate()

    def gone():
        try:
            return child.read_text().split()[2] == "Z"
        except (FileNotFoundError, ProcessLookupError):
            return True

    _until(gone)


def test_the_log_says_when_a_camera_is_lost_and_when_it_is_back(monkeypatch, capsys):
    script = load_script("real_view")
    monkeypatch.setattr(script, "LOST_S", 0.2)
    stop, began = threading.Event(), time.monotonic()

    class Hanging:
        name = "overhead"

        def picture(self):
            at = time.monotonic() - began
            if at > 0.8:
                stop.set()
            return None if at < 0.5 else (np.zeros((4, 4, 3), np.uint8), time.time_ns())

        def close(self):
            pass

    script.watch(Hanging(), lambda *_: None, stop, {"overhead": 0})
    lost, back = capsys.readouterr().out.splitlines()
    assert lost.endswith("the overhead camera gives no picture") and "is back after" in back


def test_the_viewer_sends_small_pictures():
    script = load_script("real_view")
    size = lambda jpeg: cv2.imdecode(np.frombuffer(jpeg, np.uint8), 1).shape
    assert size(script.encode(FRAME)) == (540, 960, 3)
    assert size(script.encode(FRAME[:480, :640])) == (480, 640, 3)


def test_a_usage_error_prints_the_fail_token():
    out = subprocess.run(
        [sys.executable, "scripts/real_view.py", "--bogus"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert out.returncode == 2 and out.stdout.startswith("VIEW_FAIL ")


def test_a_device_on_the_network_can_only_read():
    script = load_script("real_view")
    settings = dict(s.split("=", 1) for s in script.router_config(7448, "wlan0").split(";"))
    assert json.loads(settings["listen/endpoints"]) == ["tcp/0.0.0.0:7448"]
    access = json.loads(settings["access_control"])
    assert access["enabled"] and access["default_permission"] == "deny"
    rules = {r["id"]: r for r in access["rules"]}
    policy = next(p for p in access["policies"] if p["subjects"] == ["net"])
    assert rules["latched"]["key_exprs"] == ["**/@adv/**"]  # no service call gets through
    policy["rules"].remove("latched")
    sends = [
        m for r in policy["rules"] if "ingress" in rules[r]["flows"] for m in rules[r]["messages"]
    ]
    assert "declare_subscriber" in sends
    assert not {"put", "delete", "query", "reply", "declare_queryable"} & set(sends)


def test_the_network_presses_buttons_only_when_asked():
    script, rules = load_script("real_view"), {}
    for buttons in (False, True):
        config = script.router_config(7448, "wlan0", buttons).split("access_control=")[1]
        access = json.loads(config)
        policy = next(p for p in access["policies"] if p["subjects"] == ["net"])
        rules[buttons] = {r["id"]: r for r in access["rules"] if r["id"] in policy["rules"]}
    press, offer = rules[True].pop("press"), rules[True].pop("offer")
    assert rules[True] == rules[False]
    assert press["key_exprs"] == ["*/arm/**"]
    assert press["messages"] == ["query"] and press["flows"] == ["ingress"]
    assert offer["key_exprs"] == ["*/arm/**"] and offer["flows"] == ["egress"]


def test_the_scene_goes_from_the_perceiver_to_the_3d_panel():
    script = load_script("real_view")
    part = Detection((0.2, 0.05, 0.01), (1.0, 0.0, 0.0, 0.0), (0.0318, 0.0158, 0.0096), "wide", 0)
    view.put_scene([part], [(0.1, 0.2, 0.0)])
    assert view.get_scene() is None  # no viewer
    view.VIEW_DIR.mkdir()
    view.put_scene([part], [(0.1, 0.2, 0.0)])
    scene, at = view.get_scene()
    assert view.get_scene(at) is None
    drawn = script.shapes(RigConfig(), scene)
    assert [s["ns"] for s in drawn] == ["tray", "boxes", "labels", "parts", "labels"]
    assert tuple(drawn[3]["pos"]) == part.centre and tuple(drawn[3]["size"]) == part.size
    assert [s["text"] for s in drawn if "text" in s] == ["A", "wide"]
    assert set(script.CLASS_COLORS) == set(PART_CLASSES)


def test_the_status_comes_from_the_running_daemon_with_its_own_socket(tmp_path):
    command = lambda: load_script("real_view").status_command("can4", tmp_path)
    for pid, line in {
        "1": "zsh -c pgrep maker-arm-cli serve --interface can4",
        "2": "/opt/a/maker-arm-cli serve --interface sim --socket /s/sim",
        "3": "/opt/a/maker-arm-cli status --interface can4",
    }.items():
        (tmp_path / pid).mkdir()
        (tmp_path / pid / "cmdline").write_text(line.replace(" ", "\0") + "\0")
    (tmp_path / "4").mkdir()  # a process that just ended has no command line
    assert command() is None
    (tmp_path / "4" / "cmdline").write_text("maker-arm-cli\0serve\0--interface\0can4\0")
    exe = [f"{tmp_path}/4/exe", "status", "--interface", "can4"]
    assert command() == exe
    (tmp_path / "4" / "cmdline").write_text(
        "/opt/b/maker-arm-cli\0serve\0--rt\0--interface\0can4\0--socket\0/s/can4.sock\0"
    )
    assert command() == [*exe, "--socket", "/s/can4.sock"]


def test_the_arm_stays_in_the_panel_when_its_daemon_ends(monkeypatch):
    script, stop, sent = load_script("real_view"), threading.Event(), []
    monkeypatch.setattr(script, "STATUS_S", 0.0)
    monkeypatch.setattr(script, "NO_DAEMON_S", 0.0)
    says = lambda line: ["sh", "-c", f"echo '{line}'"]
    daemons = [None, says('STATUS {"q": [1, 1, 1, 1, 1, 1, 0.02]}'), ["false"], None]
    monkeypatch.setattr(script, "status_command", lambda can: daemons.pop(0))

    class Sender:
        def send_joints(self, names, q):
            sent.append(q)
            if len(sent) == 1:
                return
            # The running daemon's command is kept, so its end is one failed read.
            if len(sent) == 2:
                monkeypatch.setattr(
                    script.subprocess, "run", lambda *a, **k: types.SimpleNamespace(returncode=1)
                )
            if not daemons:
                stop.set()

    zeros = (0.0, 0.1, 0.0, 0.0, 0.0, 0.0)
    script.watch_arm(types.SimpleNamespace(can_interface="can4", zeros=zeros), Sender(), stop)
    assert sent[0] == pytest.approx([0, -0.056, 0.149, 0, 0, 0, 0])
    assert len(sent) >= 4
    assert all(q == pytest.approx([1, 1.1, 1, 1, 1, 1, 0.02]) for q in sent[1:])


def test_the_arm_is_drawn_at_its_true_angles():
    script = load_script("real_view")
    line = 'STATUS {"mode": "holding", "q": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.0398], "fault": 0}\n'
    q = script.joint_angles(line, (0.0, -0.01, 0.0, 0.0, 0.0, 0.02))
    assert q == pytest.approx([0.1, 0.19, 0.3, 0.4, 0.5, 0.62, 0.0398])


def test_the_robot_stands_on_a_desk_frame_and_names_meshes_that_exist(tmp_path):
    script = load_script("real_view")
    path = script.describe_robot(RigConfig(desk_z=-0.0437), tmp_path)
    urdf = json.loads(path.read_text())["robot_state_publisher"]["ros__parameters"]
    root = ET.fromstring(urdf["robot_description"])
    joint = next(j for j in root.iter("joint") if j.get("name") == "desk_joint")
    assert joint.find("parent").get("link") == "mount_link"
    assert joint.find("origin").get("xyz") == "0 0 -0.0437"
    assert all(Path(m.get("filename")).is_file() for m in root.iter("mesh"))
