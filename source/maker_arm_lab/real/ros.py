"""The Conduit stream into the loop process (MS5 design section 4.2) and the trajectory
client of a run through the serve daemon: the only module under ``source/`` that imports
rclpy.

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

import threading
import time

import numpy as np
import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo as CameraInfoMsg
from sensor_msgs.msg import CompressedImage, Image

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


class TrajectoryClient:
    """The surface ``real.daemon_run`` plays a plan on: one ``FollowJointTrajectory`` goal at
    a time on ``arm_controller``, and the measured angles of ``joint_names`` from
    ``/joint_states``. Nothing spins on its own: the caller calls ``spin``. The ros2_control
    messages load here, so the Conduit path needs no ros2_control."""

    def __init__(
        self,
        joint_names,
        action: str = "/arm_controller/follow_joint_trajectory",
        node_name: str = "maker_arm_lab_daemon_run",
        wait_s: float = 10.0,
    ):
        from control_msgs.action import FollowJointTrajectory
        from rclpy.action import ActionClient
        from sensor_msgs.msg import JointState
        from trajectory_msgs.msg import JointTrajectoryPoint

        self._goal_type, self._point_type = FollowJointTrajectory.Goal, JointTrajectoryPoint
        self._names = list(joint_names)
        self._q: list[float] | None = None
        self._at = 0.0
        self._handle = self._result = None
        if not rclpy.ok():
            rclpy.init()
        self._node = rclpy.create_node(node_name)
        # A message without the arm's joints is dropped: stale angles then stop the run.
        self._node.create_subscription(
            JointState,
            "/joint_states",
            relay("joint_states", self._angles, self._keep, lambda _key, _err: None),
            10,
        )
        self._client = ActionClient(self._node, FollowJointTrajectory, action)
        if not self._client.wait_for_server(timeout_sec=wait_s):
            raise RuntimeError(f"no action server {action}")
        end = time.monotonic() + wait_s
        while self._q is None and time.monotonic() < end:
            self.spin(0.1)
        if self._q is None:
            raise RuntimeError("no /joint_states")

    def _angles(self, msg) -> list[float]:
        return [float(msg.position[msg.name.index(n)]) for n in self._names]

    def _keep(self, q: list[float]) -> None:
        self._q, self._at = q, time.monotonic()

    def spin(self, seconds: float) -> None:
        rclpy.spin_once(self._node, timeout_sec=seconds)

    def measured(self) -> tuple[list[float], float] | None:
        """The measured angles and their age in seconds, or None before the first message."""
        return None if self._q is None else (self._q, time.monotonic() - self._at)

    def send(self, t, q) -> None:
        """Send rows ``q`` (N, 6) at times ``t`` (N,) from 0, at rest at the last row. Raises
        RuntimeError when the controller does not accept the goal."""
        from rclpy.duration import Duration

        t, q = np.asarray(t, dtype=np.float64), np.asarray(q, dtype=np.float64)
        v = np.gradient(q, t, axis=0) if t.size > 1 else np.zeros_like(q)
        v[-1] = 0.0
        goal = self._goal_type()
        goal.trajectory.joint_names = self._names
        for ti, qi, vi in zip(t, q, v):
            point = self._point_type(positions=qi.tolist(), velocities=vi.tolist())
            # The lead lets the controller take the first row without a step.
            point.time_from_start = Duration(seconds=float(ti) + 0.05).to_msg()
            goal.trajectory.points.append(point)
        self._handle = self._result = None
        sent = self._client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self._node, sent, timeout_sec=5.0)
        handle = sent.result() if sent.done() else None
        if handle is None or not handle.accepted:
            raise RuntimeError("the controller did not accept the goal")
        self._handle, self._result = handle, handle.get_result_async()

    def result(self) -> int | None:
        """None while the goal runs (or before one), then its error code: 0 is success."""
        if self._result is None or not self._result.done():
            return None
        return int(self._result.result().result.error_code)

    def cancel(self) -> None:
        """Cancel a running goal: ``arm_controller`` then holds the arm where it is."""
        if self._handle is not None and self.result() is None:
            self._handle.cancel_goal_async()
            self.spin(0.2)

    def close(self) -> None:
        self._node.destroy_node()
        rclpy.try_shutdown()
