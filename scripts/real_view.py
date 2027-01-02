"""Show the rig in Conduit: both cameras' pictures, the arm, and what the perception found.

    source /opt/ros/jazzy/setup.bash
    ROS_DOMAIN_ID=123 PYTHONPATH=$PWD/source:$PYTHONPATH \\
        .venv/bin/python scripts/real_view.py --rig rig.json --net wlP1p1s0

It must never cost the loop anything. While a program holds a camera (``real.uvc.UvcReader``), this
one sends the copies that the program leaves in memory (``real.view``). While nobody holds the
camera, it opens the camera itself, and it closes the camera within a second when a program asks for
it. It runs under SCHED_IDLE, so it gets only CPU time that nobody else wants, and off the core of
the arm's loop (``rt`` in the rig). Start it with ``taskset`` to keep it off more cores. It uses no
GPU and commands nothing.

It starts its own Zenoh router on ``--port``, the address for Conduit. The default is not 7447,
where other ROS nodes look for a router. Devices on the network interface ``--net`` can only read:
the router drops what they publish or call (``router_config``). It knows no other router, and it
ends with this program. ``--buttons`` also lets them call ``/arm/...``, the services of
``real_buttons.py``.

The topics are ``/view/overhead/image_raw/compressed`` and ``/view/wrist/image_raw/compressed``
(JPEG, up to 5 a second). ``/view/scene`` holds the tray, the boxes and the parts as the running
program perceived them last, for Conduit's 3D panel. ``/robot_description`` and ``/tf`` hold the
arm, through ``robot_state_publisher``. With ``--arm`` the arm moves while its serve daemon runs: the
viewer reads the daemon's status twice a second, as a monitor, which cannot command it.

It runs until SIGINT, SIGTERM, the end of the router, or a new IPv4 address of ``--net``: the router
knows only the addresses of its start, and a device that comes in through another one gets nothing.
It prints ``VIEW_READY`` and exactly one ``VIEW_OK {sent}`` or ``VIEW_FAIL {reason}`` line.
``scripts/real_view.service`` starts it with the Jetson and again after each end.
"""

import argparse
import fcntl
import itertools
import json
import math
import os
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))

REOPEN_S = 2.0
"""Between two tries to open a camera that did not open."""
LOST_S = 3.0
"""A camera with no picture for so long gets a line in the log, and one more when it is back."""
POLL_S = 0.05
"""Between two looks for a program's next copy."""
JPEG_QUALITY = 80
STATUS_S = 0.5
"""Between two reads of the daemon's status, and ``NO_DAEMON_S`` while there is none. Each read is a
process here and a new connection and thread in the daemon, so they stay rare."""
NO_DAEMON_S = 2.0
REST = 'STATUS {"q": [0, -0.156, 0.149, 0, 0, 0, 0]}'
"""What the daemon says at the arm's rest (``REST`` in ``real_steps/arm.sh``), shown before the first
read."""
DESK = "desk"
"""The frame of the scene: the arm's base frame, with its heights counted from the desk."""
CLASS_COLORS = {
    "slope": (0.90, 0.62, 0.00), "tall": (0.34, 0.71, 0.91), "narrow": (0.00, 0.62, 0.45),
    "wide": (0.94, 0.89, 0.26), "round": (0.00, 0.45, 0.70), "special": (0.84, 0.37, 0.00),
    "plate": (0.80, 0.47, 0.65), "tile": (0.60, 0.60, 0.60),
}  # fmt: skip


class TokenArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        print("VIEW_FAIL " + json.dumps({"reason": "usage", "detail": message}), flush=True)
        os._exit(2)


def build_parser() -> argparse.ArgumentParser:
    p = TokenArgumentParser(description=__doc__)
    p.add_argument("--rig", required=True)
    p.add_argument("--net", required=True, help="the network interface of the devices that watch")
    p.add_argument("--arm", action="store_true", help="move the arm as the serve daemon says")
    p.add_argument(
        "--buttons", action="store_true", help="let the network press real_buttons.py's buttons"
    )
    p.add_argument("--port", type=int, default=7448, help="of the Zenoh router")
    return p


def router_config(port: int, net: str, buttons: bool = False) -> str:
    """rmw_zenoh's ``ZENOH_CONFIG_OVERRIDE`` for the router: this host may do everything, a device on
    ``net`` may look for topics and receive them, and everything else is refused. With ``buttons``
    it may also call the services ``/arm/...`` (``real_buttons.py``)."""
    everything = ["put", "delete", "declare_subscriber", "query", "reply", "declare_queryable",
                  "liveliness_token", "liveliness_query", "declare_liveliness_subscriber"]  # fmt: skip
    asks = ["declare_subscriber", "liveliness_token", "liveliness_query",
            "declare_liveliness_subscriber"]  # fmt: skip
    # ``**`` leaves out names that begin with @: rmw_zenoh's graph, and its store of latched topics.
    # A service call is a query too, so the network gets no query but the store's.
    store = ["**/@adv/**"]
    keys = ["**", "@ros2_lv/**", *store]
    rule = lambda name, messages, *flows, keys=keys: {
        "id": name, "messages": messages, "flows": flows, "permission": "allow", "key_exprs": keys,
    }  # fmt: skip
    reads = ["ask", "latched", "receive"]
    access = {
        "enabled": True,
        "default_permission": "deny",
        "rules": [
            rule("all", everything, "ingress", "egress"),
            rule("ask", asks, "ingress"),
            rule("latched", ["query"], "ingress", keys=store),
            rule("receive", ["put", "delete", "reply", "liveliness_token"], "egress"),
            rule("press", ["query"], "ingress", keys=["*/arm/**"]),  # the * is the domain
            # A device that is not told of the service sends its first call and no other.
            rule("offer", ["declare_queryable"], "egress", keys=["*/arm/**"]),
        ],
        "subjects": [{"id": "host", "interfaces": ["lo"]}, {"id": "net", "interfaces": [net]}],
        "policies": [
            {"rules": ["all"], "subjects": ["host"]},
            {"rules": [*reads, "press", "offer"] if buttons else reads, "subjects": ["net"]},
        ],
    }
    return f'listen/endpoints=["tcp/0.0.0.0:{port}"];access_control={json.dumps(access)}'


WITH_PARENT = ("setpriv", "--pdeathsig", "TERM")
"""Before a child's command: it gets SIGTERM when this program ends in any way, SIGKILL too."""


def end(child: subprocess.Popen) -> None:
    child.terminate()
    try:
        child.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        child.kill()


def ros_program(package: str, name: str) -> Path:
    prefixes = os.environ["AMENT_PREFIX_PATH"].split(":")
    return next(p for d in prefixes if (p := Path(d, "lib", package, name)).exists())


def address(net: str) -> str | None:
    """The IPv4 address of the network interface ``net``, or None while it has none."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as any_socket:
        try:
            got = fcntl.ioctl(any_socket, 0x8915, struct.pack("256s", net.encode()))  # SIOCGIFADDR
        except OSError:
            return None
    return socket.inet_ntoa(got[20:24])


def start_router(port: int, net: str, buttons: bool = False) -> subprocess.Popen:
    """The router, once it listens. It inherits the scheduling and the cores of this process."""
    env = os.environ | {"ZENOH_CONFIG_OVERRIDE": router_config(port, net, buttons)}
    exe = ros_program("rmw_zenoh_cpp", "rmw_zenohd")
    router = subprocess.Popen([*WITH_PARENT, exe], env=env, stdout=sys.stderr)
    for _ in range(100):
        time.sleep(0.1)
        if router.poll() is not None:
            break
        with socket.socket() as probe:
            if probe.connect_ex(("127.0.0.1", port)) == 0:
                return router
    router.kill()
    raise RuntimeError(f"the Zenoh router does not listen on port {port}")


def describe_robot(rig, folder: Path) -> Path:
    """The parameter file of ``robot_state_publisher``: the Z-up URDF with a ``desk`` frame."""
    from maker_arm_lab.assets import urdf_prep

    urdf = urdf_prep.write_zup_urdf(urdf_prep.VENDORED_URDF, folder / "robot.urdf").read_text()
    desk = (
        f'<link name="{DESK}"/><joint name="desk_joint" type="fixed"><parent link="mount_link"/>'
        f'<child link="{DESK}"/><origin xyz="0 0 {rig.desk_z!r}" rpy="0 0 0"/></joint></robot>'
    )
    urdf = urdf.split("?>", 1)[-1].replace("</robot>", desk)
    params = {"robot_state_publisher": {"ros__parameters": {"robot_description": urdf}}}
    path = folder / "robot.yaml"
    path.write_text(json.dumps(params))  # JSON is YAML
    return path


def shapes(rig, scene: dict) -> list[dict]:
    """What the 3D panel draws, for ``ros.ViewSender.send_scene``: the tray, the perceived boxes as
    A to D, and the perceived parts in their class's colour."""
    (cx, cy), (lx, ly) = rig.tray_centre, (v / 2 for v in rig.tray_interior)
    ring = [(cx + a * lx, cy + b * ly) for a, b in ((1, 1), (-1, 1), (-1, -1), (1, -1), (1, 1))]
    label = lambda text, x, y, z: {
        "ns": "labels", "type": "TEXT_VIEW_FACING", "pos": (x, y, z), "size": (0, 0, 0.015),
        "color": (1, 1, 1, 1), "text": text,
    }  # fmt: skip
    out = [
        {"ns": "tray", "type": "LINE_STRIP", "pos": (0, 0, rig.tray_floor_z), "points": ring,
         "size": (0.003, 0, 0), "color": (1.0, 0.55, 0.0, 1.0)}
    ]  # fmt: skip
    width, depth, height = rig.box_interior
    for name, (x, y, yaw) in zip("ABCD", scene.get("boxes", ())):
        size = (width + 2 * rig.box_wall, depth + 2 * rig.box_wall, height)
        quat = (math.cos(yaw / 2), 0, 0, math.sin(yaw / 2))
        out.append({"ns": "boxes", "type": "CUBE", "pos": (x, y, height / 2), "quat": quat,
                    "size": size, "color": (1.0, 0.0, 1.0, 0.25)})  # fmt: skip
        out.append(label(name, x, y, height + 0.02))
    for part in scene.get("parts", ()):
        x, y, z = part["centre"]
        out.append({"ns": "parts", "type": "CUBE", "pos": (x, y, z), "quat": part["quat"],
                    "size": part["size"], "color": (*CLASS_COLORS[part["cls"]], 1.0)})  # fmt: skip
        out.append(label(part["cls"], x, y, z + 0.025))
    return out


def watch_scene(rig, sender, stop: threading.Event) -> None:
    """Send the scene at the start and whenever the running program perceived a new one."""
    from maker_arm_lab.real import view

    sender.send_scene(DESK, shapes(rig, {}))
    at = time.time_ns()
    while not stop.wait(0.5):
        got = view.get_scene(at)
        if got is not None:
            scene, at = got
            try:
                sender.send_scene(DESK, shapes(rig, scene))
            except Exception:  # noqa: BLE001 -- the next scene goes on
                traceback.print_exc()


def joint_angles(line: str, zeros) -> list[float]:
    """The six true joint angles and the jaw of ``maker-arm-cli status``'s line. The rig's zeros
    take the reported angles to the URDF's (``RigConfig.joint_zeros``)."""
    q = json.loads(line.removeprefix("STATUS "))["q"]
    return [a + b for a, b in zip(q, (*zeros, 0.0))]


def status_command(interface: str, proc: Path = Path("/proc")) -> list[str] | None:
    """The command that reads the status of the serve daemon on ``interface``, with that daemon's own
    binary and socket, or None while no such daemon runs."""
    for entry in proc.glob("[0-9]*"):
        try:
            argv = (entry / "cmdline").read_bytes().decode(errors="replace").split("\0")
        except OSError:  # it ended
            continue
        if Path(argv[0]).name != "maker-arm-cli" or argv[1:2] != ["serve"]:
            continue
        options = dict(itertools.pairwise(argv[2:]))
        if options.get("--interface") == interface:
            socket_path = ["--socket", options["--socket"]] if "--socket" in options else []
            binary = str((entry / "exe").resolve())
            return [binary, "status", "--interface", interface, *socket_path]
    return None


def watch_arm(rig, sender, stop: threading.Event) -> None:
    """Send the arm's joint angles. With no daemon they are the last ones, or its rest: a device that
    joins then still gets the whole arm. Nobody knows whether a hand moved it since."""
    from maker_arm_lab.assets.urdf_prep import ARM_JOINT_NAMES, GRIPPER_JOINT_NAMES

    names = (*ARM_JOINT_NAMES, GRIPPER_JOINT_NAMES[0])
    wait_s, command, q = 0.0, None, joint_angles(REST, rig.zeros)
    while not stop.wait(wait_s):
        wait_s = NO_DAEMON_S
        try:
            command = command or status_command(rig.can_interface)
            if command is not None:
                out = subprocess.run(
                    command, capture_output=True, text=True, timeout=2.0, check=False
                )
                if out.returncode == 0:
                    q, wait_s = joint_angles(out.stdout, rig.zeros), STATUS_S
                else:
                    command = None  # that daemon ended
            sender.send_joints(names, q)
        except Exception:  # noqa: BLE001 -- the next read goes on
            command = None
            traceback.print_exc()


class Camera:
    """The newest picture of one camera, from the program that reads it or from the device."""

    def __init__(self, name: str, device: str, size: tuple[int, int]):
        self.name, self.device, self.size = name, device, size
        self._cap = None
        self._sent_ns = time.time_ns()  # an older copy is a finished program's
        self._reopen = 0.0

    def picture(self):
        """(BGR frame, its ``time_ns``), or None when there is no new one."""
        from maker_arm_lab.real import view

        if view.claimed(self.device):
            self.close()
            got = view.get(self.name, self._sent_ns)
        else:
            got = self._own()
        if got is not None:
            self._sent_ns = got[1]
        return got

    def _own(self):
        import cv2

        from maker_arm_lab.real import uvc

        if self._cap is None:
            if time.monotonic() < self._reopen:
                return None
            cap = cv2.VideoCapture(self.device, cv2.CAP_V4L2)
            if not cap.isOpened():
                self._reopen = time.monotonic() + REOPEN_S
                return None
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter.fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.size[0])
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.size[1])
            cap.set(cv2.CAP_PROP_BUFFERSIZE, uvc.BUFFERS)
            self._cap = cap
        # The driver's buffers filled right after the last call, so they are old: skip them.
        if not all(self._cap.grab() for _ in range(uvc.BUFFERS + 1)):
            self.close()
            self._reopen = time.monotonic() + REOPEN_S
            return None
        at = time.time_ns()
        ok, bgr = self._cap.retrieve()
        return (bgr, at) if ok else None

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None


def encode(bgr) -> bytes:
    import cv2

    from maker_arm_lab.real import view

    if bgr.shape[1] > view.FULL_WIDTH:
        bgr = cv2.resize(bgr, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])[1].tobytes()


def watch(camera: Camera, send, stop: threading.Event, sent: dict) -> None:
    """Send the camera's pictures until ``stop``. An error costs one picture."""
    from maker_arm_lab.real import view

    wait_s, last, lost = 0.0, time.monotonic(), False
    say = lambda what: print(
        f"{time.strftime('%F %T')} the {camera.name} camera {what}", flush=True
    )
    try:
        while not stop.wait(wait_s):
            wait_s = POLL_S
            try:
                got = camera.picture()
                dark_s = time.monotonic() - last
                if got is None and not lost and dark_s > LOST_S:
                    lost = True
                    say("gives no picture")
                if got is not None:
                    if lost:
                        say(f"is back after {dark_s:.0f} s")
                    last, lost = time.monotonic(), False
                    wait_s = 0.75 * view.PERIOD_NS / 1e9  # the rest goes into the next frame
                    send(camera.name, encode(got[0]), got[1])
                    sent[camera.name] += 1
            except Exception:  # noqa: BLE001 -- the other camera and the next picture go on
                traceback.print_exc()
                camera.close()
    finally:
        camera.close()


def stand_aside(rig) -> None:
    """Take only idle CPU time, and none of the arm loop's core. Threads made later inherit it."""
    os.sched_setscheduler(0, os.SCHED_IDLE, os.sched_param(0))
    if rig.rt is not None:
        os.sched_setaffinity(0, os.sched_getaffinity(0) - {rig.rt[1]})


def _run(args) -> tuple[str, int]:
    os.environ.setdefault("OPENCV_VIDEOIO_V4L_SELECT_TIMEOUT", "1")  # s, of 10: a dead cable
    from maker_arm_lab.real import view
    from maker_arm_lab.real.rig import RigConfig

    rig = RigConfig.from_json(Path(args.rig).expanduser())
    if rig.overhead_device is None or rig.overhead_size is None or rig.wrist_size is None:
        reason = "the rig names no USB overhead camera, or no size of one of the cameras"
        return "VIEW_FAIL " + json.dumps({"reason": reason}), 1
    stand_aside(rig)
    import cv2

    os.environ["RMW_IMPLEMENTATION"] = "rmw_zenoh_cpp"  # rclpy's import loads the one named here
    from maker_arm_lab.real import ros

    cv2.setNumThreads(1)
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    sent = {"overhead": 0, "wrist": 0}
    cameras = [
        Camera("overhead", rig.overhead_device, rig.overhead_size),
        Camera("wrist", rig.wrist_device, rig.wrist_size),
    ]
    at = address(args.net)
    if at is None:
        raise ValueError(f"the network interface {args.net!r} has no IPv4 address")
    router = start_router(args.port, args.net, args.buttons)
    sender, threads, robot, reason = None, [], None, None
    try:
        os.environ["ZENOH_CONFIG_OVERRIDE"] = (
            f'mode="client";connect/endpoints=["tcp/127.0.0.1:{args.port}"]'
        )
        sender = ros.ViewSender(tuple(sent))
        view.VIEW_DIR.mkdir(exist_ok=True)  # from now on the readers leave their copies
        params = describe_robot(rig, view.VIEW_DIR)
        exe = ros_program("robot_state_publisher", "robot_state_publisher")
        robot = subprocess.Popen(
            [*WITH_PARENT, exe, "--ros-args", "--params-file", params], stdout=sys.stderr
        )
        jobs = [(watch, (camera, sender.send, stop, sent)) for camera in cameras]
        jobs.append((watch_scene, (rig, sender, stop)))
        if args.arm:
            jobs.append((watch_arm, (rig, sender, stop)))
        for target, arguments in jobs:
            threads.append(threading.Thread(target=target, args=arguments))
            threads[-1].start()
        print("VIEW_READY", flush=True)
        while reason is None and not stop.wait(1.0):
            if router.poll() is not None:
                reason = f"the router ended ({router.poll()})"
            elif address(args.net) not in (at, None):  # None: the Wi-Fi is away for a moment
                reason = f"{args.net} has a new address, {at} is gone"
    finally:  # an error too leaves no router and no folder behind
        stop.set()
        for t in threads:
            t.join(timeout=3.0)
        view.remove_folder()
        if sender is not None:
            sender.close()
        for child in (robot, router):
            if child is not None:
                end(child)
    if reason is not None:
        return "VIEW_FAIL " + json.dumps({"reason": reason, "sent": sent}), 1
    return "VIEW_OK " + json.dumps({"sent": sent}), 0


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        token, code = _run(args)
    except KeyboardInterrupt:
        token, code = "VIEW_FAIL " + json.dumps({"reason": "interrupted"}), 1
    except Exception as err:  # noqa: BLE001 -- any uncaught error must still print a token
        detail = f"{err}\n{traceback.format_exc()}"
        token, code = "VIEW_FAIL " + json.dumps({"reason": "exception", "detail": detail}), 1
    print(token, flush=True)
    return code


if __name__ == "__main__":
    os._exit(main())
