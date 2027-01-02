"""The Conduit stream into the loop process (MS5 design section 4.2): the only module under
``source/`` that imports rclpy.

The Conduit topic contract (Conduit design 2026-09-26-ar-aligned-depth, its section 5):
namespace ``/conduit``, frame ``camera_back_optical_frame``, four topics, and every message of
one ARKit frame carries that frame's capture stamp. ``ConduitSubscriber`` turns each message
into a ``real.frames`` record, stamped on arrival before anything else runs, and hands it to
the callback given for its topic, on the executor's own thread. It subscribes best effort,
which matches a reliable publisher as well as a best-effort one.

rclpy loads in the lab's uv venv (Python 3.12, numpy 2) with ROS 2 Jazzy sourced and PyYAML
installed (``uv sync --group real``); checked on the Jetson Thor 2026-09-26. The middleware is
the environment's ``RMW_IMPLEMENTATION``, which must match the Conduit build's transport. A
message whose conversion or callback raises is dropped (``real.frames.relay``): the executor
keeps spinning, ``failures`` counts it, ``error`` keeps the last one and ``on_error`` hears
of it, so a consumer that stops getting frames can name the cause. The CPU suite never
imports this module (``tests/test_real_ros_boundary.py``).
"""

from __future__ import annotations

import array
import threading
import time

import numpy as np
import rclpy
from geometry_msgs.msg import Point
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor, SingleThreadedExecutor
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import CameraInfo as CameraInfoMsg
from sensor_msgs.msg import CompressedImage, Image, JointState, Temperature
from std_msgs.msg import String
from std_srvs.srv import Trigger
from visualization_msgs.msg import Marker, MarkerArray

from maker_arm_lab.real.frames import Arrival, CameraInfo, DepthFrame, JpegFrame, relay

NAMESPACE = "/conduit"
TOPICS = {
    "jpeg": "camera/wide/image_raw/compressed",
    "info": "camera/wide/camera_info",
    "depth": "camera/wide/depth/image_raw",
    "depth_info": "camera/wide/depth/camera_info",
}
WRIST_TOPIC = "/wrist_camera/image_raw/compressed"
"""maker_arm_ros2's wrist camera node (``real.launch.py wrist_camera:=<device>``), outside the
Conduit namespace."""


def _arrival(header) -> Arrival:
    arrival_ns, mono_ns = time.time_ns(), time.monotonic_ns()
    stamp_ns = int(header.stamp.sec) * 1_000_000_000 + int(header.stamp.nanosec)
    return Arrival(stamp_ns, arrival_ns, mono_ns)


def _jpeg(msg) -> JpegFrame:
    at = _arrival(msg.header)
    return JpegFrame(at, bytes(msg.data), msg.header.frame_id)


def _depth(msg) -> DepthFrame:
    at = _arrival(msg.header)
    if msg.encoding != "16UC1":
        raise ValueError(f"depth encoding {msg.encoding!r}; the contract is 16UC1")
    raw = np.frombuffer(bytes(msg.data), dtype=">u2" if msg.is_bigendian else "<u2")
    depth = raw.reshape(msg.height, msg.step // 2)[:, : msg.width].astype(np.uint16)
    return DepthFrame(at, depth, msg.header.frame_id)


def _info(msg) -> CameraInfo:
    at = _arrival(msg.header)
    k = tuple(float(v) for v in msg.k)
    return CameraInfo(at, int(msg.width), int(msg.height), k, msg.header.frame_id)


class ConduitSubscriber:
    """Subscribes to each topic it has a callback for and spins them on a daemon thread.
    ``on_error(key, err)`` hears of every dropped message; it must not raise. With ``on_wrist``
    it also carries the arm's wrist camera from maker_arm_ros2, so one executor serves both."""

    def __init__(
        self,
        namespace: str = NAMESPACE,
        *,
        on_jpeg=None,
        on_info=None,
        on_depth=None,
        on_depth_info=None,
        on_wrist=None,
        wrist_topic: str = WRIST_TOPIC,
        on_error=None,
        node_name: str = "maker_arm_lab_conduit",
    ):
        self.failures = 0
        self.error: str | None = None
        self._on_error = on_error
        if not rclpy.ok():
            rclpy.init()
        self._node = rclpy.create_node(node_name)
        ns = namespace.rstrip("/")
        wiring = (
            ("jpeg", CompressedImage, on_jpeg, _jpeg),
            ("info", CameraInfoMsg, on_info, _info),
            ("depth", Image, on_depth, _depth),
            ("depth_info", CameraInfoMsg, on_depth_info, _info),
        )
        topics = {k: f"{ns}/{t}" for k, t in TOPICS.items()} | {"wrist": wrist_topic}
        wiring += (("wrist", CompressedImage, on_wrist, _jpeg),)
        for key, msg_type, callback, convert in wiring:
            if callback is not None:
                self._node.create_subscription(
                    msg_type,
                    topics[key],
                    relay(key, convert, callback, self._failed),
                    qos_profile_sensor_data,
                )
        self._executor = SingleThreadedExecutor()
        self._executor.add_node(self._node)
        self._thread = threading.Thread(target=self._executor.spin, name="conduit", daemon=True)

    def _failed(self, key: str, err: Exception) -> None:
        self.failures += 1
        self.error = f"{key}: {type(err).__name__}: {err}"
        if self._on_error is not None:
            self._on_error(key, err)

    def start(self) -> ConduitSubscriber:
        self._thread.start()
        return self

    def close(self) -> None:
        self._executor.shutdown()
        self._thread.join(timeout=2.0)
        self._node.destroy_node()
        rclpy.try_shutdown()


class ViewSender:
    """Publishes pictures for a person who watches in Conduit (``scripts/real_view.py``), as
    ``/view/<name>/image_raw/compressed``. Best effort with a queue of one: a slow network loses
    pictures and delays nobody. ``send_scene`` publishes shapes on ``/view/scene``, which a device
    that joins later gets too, and ``send_joints`` the arm's pose for ``robot_state_publisher``.
    ``send_temperatures`` publishes on ``/<motor>/temp``, one topic for each, because a plot names its
    lines by their topics. The caller handles the signals."""

    def __init__(self, names, motors=()):
        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
        self._node = rclpy.create_node("maker_arm_view")
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self._pubs = {
            name: self._node.create_publisher(
                CompressedImage, f"/view/{name}/image_raw/compressed", qos
            )
            for name in names
        }
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self._scene = self._node.create_publisher(MarkerArray, "/view/scene", latched)
        self._joints = self._node.create_publisher(JointState, "/joint_states", 1)
        self._temps = {
            motor: self._node.create_publisher(Temperature, f"/{motor}/temp", 1) for motor in motors
        }

    def send(self, name: str, jpeg: bytes, at_ns: int) -> None:
        msg = CompressedImage(format="jpeg", data=array.array("B", jpeg))
        msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(at_ns, 1_000_000_000)
        msg.header.frame_id = f"{name}_camera"
        self._pubs[name].publish(msg)

    def send_scene(self, frame_id: str, shapes: list[dict]) -> None:
        """``shapes`` replace the ones sent before: ``ns``, ``type`` (a ``Marker`` constant's
        name), ``pos``, ``quat`` (w, x, y, z), ``size``, ``color`` (r, g, b, a), ``text`` and
        ``points``."""
        msg = MarkerArray(markers=[Marker(action=Marker.DELETEALL)])
        for i, shape in enumerate(shapes):
            m = Marker(id=i, ns=shape["ns"], type=getattr(Marker, shape["type"]))
            m.header.frame_id = frame_id
            p, o = m.pose.position, m.pose.orientation
            p.x, p.y, p.z = map(float, shape["pos"])
            o.w, o.x, o.y, o.z = map(float, shape.get("quat", (1, 0, 0, 0)))
            m.scale.x, m.scale.y, m.scale.z = map(float, shape["size"])
            m.color.r, m.color.g, m.color.b, m.color.a = map(float, shape["color"])
            m.text = shape.get("text", "")
            m.points = [Point(x=float(x), y=float(y)) for x, y in shape.get("points", ())]
            msg.markers.append(m)
        self._scene.publish(msg)

    def send_joints(self, names, positions) -> None:
        msg = JointState(name=list(names), position=[float(q) for q in positions])
        msg.header.stamp = self._node.get_clock().now().to_msg()
        self._joints.publish(msg)

    def send_temperatures(self, celsius: dict[str, float]) -> None:
        stamp = self._node.get_clock().now().to_msg()
        for motor, value in celsius.items():
            msg = Temperature(temperature=float(value))
            msg.header.stamp = stamp
            self._temps[motor].publish(msg)

    def close(self) -> None:
        self._node.destroy_node()
        rclpy.try_shutdown()


class ButtonServer:
    """A ``std_srvs/Trigger`` service ``/arm/<name>`` for each of Conduit's buttons
    (``scripts/real_buttons.py``). ``press(name)`` gives (success, message), and several calls can
    run at once. ``say`` publishes a line with the time on ``/arm/state``, which a device that joins
    later gets too, and in the ROS log. ``beat`` sends the newest line again with the time now. The
    caller handles the signals."""

    def __init__(self, names, press):
        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
        self._node = rclpy.create_node("arm")  # short: Conduit's log shows it before each line
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self._state = self._node.create_publisher(String, "/arm/state", latched)
        self._line = ""
        group = ReentrantCallbackGroup()

        def serve(name):
            def answer(_, response):
                try:
                    response.success, response.message = press(name)
                except Exception as err:  # noqa: BLE001 -- the button shows it, the next press goes on
                    response.success, response.message = False, f"{type(err).__name__}: {err}"
                return response

            self._node.create_service(Trigger, f"/arm/{name}", answer, callback_group=group)

        for name in names:
            serve(name)
        self._executor = MultiThreadedExecutor(num_threads=4)
        self._executor.add_node(self._node)
        self._thread = threading.Thread(target=self._executor.spin, daemon=True)
        self._thread.start()

    def say(self, line: str) -> None:
        self._node.get_logger().info(line)
        self._line = line
        self.beat()

    def beat(self) -> None:
        self._state.publish(String(data=f"{time.strftime('%T')}  {self._line}"))

    def close(self) -> None:
        self._executor.shutdown(timeout_sec=5.0)
        self._thread.join(timeout=2.0)
        self._node.destroy_node()
        rclpy.try_shutdown()
