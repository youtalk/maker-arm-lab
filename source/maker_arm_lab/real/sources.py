"""The rig's image sources (MS5 design section 4.2 and P2): the latest frame of each camera,
kept by a background thread and warped to the view the policy was trained on.

``LatestFrame`` is the one-slot store a source writes and the env reads. ``ConduitOverhead``
takes the Conduit messages: ``real.ros.ConduitSubscriber`` calls it on its executor thread,
tests call it directly. The first camera info builds the overhead warp unless the rig gave a
calibrated camera; a later one that moves fx, fy, cx or cy past ``K_REBUILD_PX`` rebuilds
the warp, and every one records how far fx drifted (ARKit refocuses). Each JPEG is decoded at
the warp's DCT reduction and warped. ``on_image`` takes a USB camera's frame as it was read
instead (``real.uvc.UvcOverhead``): it is reduced by the same factor, warped through OpenCV, and
its JPEG is made only when a look asks for it (``LazyJpeg``); the look's stand fit then reads
the frame itself, and no JPEG is decoded for it. A JPEG or a frame before any
camera model, or of another
size than the camera's, is dropped (``dropped``, ``error``); so is a message whose
conversion or callback raised (``on_error``, which ``real.ros.ConduitSubscriber`` calls), so
the frame-age watchdog names the cause. ``bundle`` hands the worker the raw JPEG, the depth
frame of the same capture stamp (else the latest) and both cameras; the depth shares the RGB
frame's pose (one ARKit frame, one optical frame). ``UvcWrist`` reads a V4L2 camera with
OpenCV on its own thread and warps each frame to the simulated wrist view; ``WristFrames``
checks each frame against the camera first, and a frame of another size (a camera that
ignored the requested size) is dropped the same way. ``WristFrames.on_jpeg`` is the entry for
the ROS wrist topic (a decode error raises, so ``relay`` drops the message). A rig with
``wrist_dist`` undistorts each frame before the warp, and ``fast`` warps it through OpenCV
(``ViewWarp.apply_cv``). OpenCV comes from the ``real`` group and is imported only there.
"""

from __future__ import annotations

import io
import threading
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from PIL import Image

from maker_arm_lab.real import camera_model
from maker_arm_lab.real.camera_model import OverheadView, Pinhole, Pose, ViewWarp
from maker_arm_lab.real.frames import CameraInfo, DepthFrame, FrameBundle, ImageFrame, JpegFrame
from maker_arm_lab.real.perceive import camera_block
from maker_arm_lab.real.stand import StandReference
from maker_arm_lab.real.uvc import UvcReader, encode_jpeg

DEPTH_KEEP = 8
"""Depth frames kept to match a JPEG's stamp."""
K_REBUILD_PX = 0.5
"""A camera info whose fx, fy, cx or cy moves more than this many pixels rebuilds the warp."""


def grey_of_jpeg(data: bytes) -> np.ndarray:
    """A JPEG as a grey picture, (H, W) uint8."""
    return np.asarray(Image.open(io.BytesIO(data)).convert("L"))


class LazyJpeg:
    """The JPEG of a frame in OpenCV's channel order, encoded when ``bytes()`` first asks for
    it. The loop needs an overhead frame's JPEG only at a look, and a frame at every step.
    The frame is let go once its JPEG is made."""

    def __init__(self, bgr: np.ndarray, encode=encode_jpeg):
        self._bgr, self._encode = bgr, encode
        self._data: bytes | None = None
        self._lock = threading.Lock()

    def __bytes__(self) -> bytes:
        with self._lock:
            if self._data is None:
                self._data, self._bgr = self._encode(self._bgr), None
            return self._data

    def grey(self) -> np.ndarray:
        """The frame as a grey picture, (H, W) uint8: from the frame itself while it is held,
        with the weights a JPEG's decoding has, and from the JPEG after that."""
        import cv2

        with self._lock:
            if self._bgr is not None:
                return cv2.cvtColor(self._bgr, cv2.COLOR_BGR2GRAY)
            return grey_of_jpeg(self._data)


@dataclass(frozen=True)
class Latest:
    view: np.ndarray  # (224, 224, 3) uint8, what the policy reads
    # The camera's own frame. Overhead: its JPEG, as ``bytes(raw)`` gives it (bytes or a
    # ``LazyJpeg``). Wrist: (H, W, 3) uint8, undistorted with dist.
    raw: object
    arrival_mono_ns: int
    stamp_ns: int | None  # the capture stamp; None for a camera without one


class LatestFrame:
    def __init__(self):
        self._lock = threading.Lock()
        self._latest: Latest | None = None

    def put(self, latest: Latest) -> None:
        with self._lock:
            self._latest = latest

    def get(self) -> Latest | None:
        with self._lock:
            return self._latest


def decode_jpeg(data: bytes, reduce: int = 1) -> tuple[np.ndarray, tuple[int, int]]:
    """(H, W, 3) uint8 RGB of a JPEG decoded at 1/``reduce`` on the DCT, and the JPEG's full
    (width, height)."""
    image = Image.open(io.BytesIO(data))
    size = image.size
    if reduce > 1:
        image.draft("RGB", (size[0] // reduce, size[1] // reduce))
    return np.asarray(image.convert("RGB")), size


class ConduitOverhead:
    """``emulates`` is the view its frames are warped to, which the env reads for the marker and
    the context's camera row. None: the simulator's nominal view."""

    def __init__(
        self,
        pose: Pose,
        camera: Pinhole | None = None,
        plane_z: float = 0.0,
        emulates: OverheadView | None = None,
        stand: StandReference | None = None,
    ):
        self.pose, self.plane_z = pose, float(plane_z)
        self._stand, self._stands = stand, pose
        self.stand_moves: list[float | None] = []
        """Per look, how many pixels the view had moved since the calibration, or None where the
        look's picture did not show it. The look then uses the camera's last known place."""
        self.emulates = camera_model.sim_view() if emulates is None else emulates
        self._fixed = camera is not None
        self.rebuilds = 0
        """How many times a changed camera info rebuilt the warp."""
        self._first_fx: float | None = None
        self.frames = LatestFrame()
        self.camera: Pinhole | None = None
        self.warp: ViewWarp | None = None
        self.depth_camera: Pinhole | None = None
        self._depths: deque[DepthFrame] = deque(maxlen=DEPTH_KEEP)
        self.k_drift = 0.0
        """The largest relative change of fx a camera info showed against the first one."""
        self.dropped = 0
        self.error: str | None = None
        if camera is not None:
            self._use(camera)

    def _use(self, camera: Pinhole) -> None:
        self.camera = camera
        self.warp = camera_model.overhead_warp(camera, self.pose, self.plane_z, self.emulates)

    def on_info(self, info: CameraInfo) -> None:
        camera = Pinhole.from_ros_k(info.width, info.height, info.k)
        if self._first_fx is None:
            self._first_fx = camera.fx
        self.k_drift = max(self.k_drift, abs(camera.fx / self._first_fx - 1.0))
        if self.camera is None:
            self._use(camera)
        elif not self._fixed and self._moved(camera):
            self._use(camera)
            self.rebuilds += 1

    def _moved(self, camera: Pinhole) -> bool:
        old = self.camera
        return (
            max(
                abs(a - b)
                for a, b in zip(
                    (camera.fx, camera.fy, camera.cx, camera.cy), (old.fx, old.fy, old.cx, old.cy)
                )
            )
            > K_REBUILD_PX
        )

    def on_depth_info(self, info: CameraInfo) -> None:
        self.depth_camera = Pinhole.from_ros_k(info.width, info.height, info.k)

    def on_depth(self, frame: DepthFrame) -> None:
        self._depths.append(frame)

    def on_error(self, key: str, err: Exception) -> None:
        """A Conduit message dropped because its conversion or callback raised."""
        self.dropped += 1
        self.error = f"{key}: {type(err).__name__}: {err}"

    def on_jpeg(self, frame: JpegFrame) -> None:
        warp, camera = self.warp, self.camera
        if warp is None:
            self.dropped += 1
            return
        image, size = decode_jpeg(frame.data, warp.jpeg_reduce())
        if size != (camera.width, camera.height):
            self.dropped += 1
            self.error = f"a {size[0]}x{size[1]} JPEG for a {camera.width}x{camera.height} camera"
            return
        view = warp.apply(image)
        self.frames.put(Latest(view, frame.data, frame.at.arrival_mono_ns, frame.at.stamp_ns))

    def on_image(self, frame: ImageFrame) -> None:
        """A USB camera's frame with no JPEG on its way. The frame is reduced by the factor
        that ``on_jpeg`` decodes at, by the mean of each block, and warped through OpenCV. The
        view is ``on_jpeg``'s within the JPEG's own error."""
        import cv2

        warp, camera = self.warp, self.camera
        if warp is None:
            self.dropped += 1
            return
        h, w = frame.bgr.shape[:2]
        if (w, h) != (camera.width, camera.height):
            self.dropped += 1
            self.error = f"a {w}x{h} frame for a {camera.width}x{camera.height} camera"
            return
        reduce = warp.jpeg_reduce()
        small = frame.bgr
        if reduce > 1:  # the size of a JPEG's reduced decoding: rounded up
            size = (-(-w // reduce), -(-h // reduce))
            small = cv2.resize(small, size, interpolation=cv2.INTER_AREA)
        view = warp.apply_cv(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        raw = LazyJpeg(frame.bgr)
        self.frames.put(Latest(view, raw, frame.at.arrival_mono_ns, frame.at.stamp_ns))

    def bundle(self, latest: Latest) -> FrameBundle:
        # A frame that came with no JPEG on its way is read before its JPEG lets it go.
        direct = self._stand is not None and isinstance(latest.raw, LazyJpeg)
        grey = latest.raw.grey() if direct else None
        jpeg = bytes(latest.raw)
        stands = self._stands
        if self._stand is not None:
            grey = grey_of_jpeg(jpeg) if grey is None else grey
            fit = self._stand.fit(grey, self.camera, self.pose)
            self.stand_moves.append(None if fit is None else round(fit[1], 1))
            self._stands = stands = stands if fit is None else fit[0]
        pos, quat = stands.pos, stands.quat()
        header = {"camera": camera_block(self.camera, pos, quat), "depth_camera": None}
        arrays = {"rgb_jpeg": np.frombuffer(jpeg, dtype=np.uint8)}
        depths = list(self._depths)
        if depths and self.depth_camera is not None:
            depth = next((d for d in depths if d.at.stamp_ns == latest.stamp_ns), depths[-1])
            header["depth_camera"] = camera_block(self.depth_camera, pos, quat)
            arrays["depth"] = depth.depth_mm
        return FrameBundle(header, arrays)


class WristFrames:
    """The wrist camera's frames: ``camera`` is its raw frame's pinhole; ``warp`` None means
    the camera already serves the simulated 224x224 wrist view. A frame that is not
    ``camera``'s size, or whose warp raises, is dropped (``dropped``, ``error``). With ``dist``
    (OpenCV's coefficients for ``camera``'s K) each frame is undistorted, to the same K, before
    the warp; OpenCV is imported only then. ``fast`` warps through OpenCV too
    (``ViewWarp.apply_cv``): the same view within one level, in a fraction of the time."""

    def __init__(
        self,
        camera: Pinhole,
        warp: ViewWarp | None,
        dist: Sequence[float] | None = None,
        fast: bool = False,
    ):
        self.camera, self.warp, self.fast = camera, warp, bool(fast)
        self._maps: tuple[np.ndarray, np.ndarray] | None = None
        if dist is not None:
            import cv2

            k = np.array(camera.ros_k()).reshape(3, 3)
            self._maps = cv2.initUndistortRectifyMap(
                k,
                np.asarray(dist, np.float64),
                None,
                k,
                (camera.width, camera.height),
                cv2.CV_32FC1,
            )
            self._cv2 = cv2
        self.frames = LatestFrame()
        self.dropped = 0
        self.error: str | None = None

    def on_jpeg(self, frame: JpegFrame) -> None:
        """The ROS topic's entry: a decode error raises, so ``relay`` drops the message."""
        self.on_frame(decode_jpeg(frame.data)[0], frame.at.arrival_mono_ns)

    def on_frame(self, rgb: np.ndarray, arrival_mono_ns: int) -> None:
        want = (self.camera.height, self.camera.width, 3)
        if rgb.shape != want:
            self.dropped += 1
            self.error = (
                f"a {rgb.shape[1]}x{rgb.shape[0]} wrist frame for a "
                f"{self.camera.width}x{self.camera.height} camera"
            )
            return
        try:
            if self._maps is not None:
                rgb = self._cv2.remap(rgb, *self._maps, self._cv2.INTER_LINEAR)
            if self.warp is None:
                view = rgb
            else:
                view = self.warp.apply_cv(rgb) if self.fast else self.warp.apply(rgb)
        except Exception as err:  # noqa: BLE001 -- the capture thread must keep running
            self.dropped += 1
            self.error = f"wrist warp: {type(err).__name__}: {err}"
            return
        self.frames.put(Latest(view, rgb, arrival_mono_ns, None))


class UvcWrist(WristFrames):
    """A V4L2 wrist camera, read with OpenCV on its own thread."""

    def __init__(
        self,
        device: str,
        camera: Pinhole,
        warp: ViewWarp | None,
        dist: Sequence[float] | None = None,
        fast: bool = False,
    ):
        super().__init__(camera, warp, dist, fast)
        # MJPG: uncompressed frames leave a second camera on the same USB 2 hub no room.
        self._reader = UvcReader(
            device,
            (camera.width, camera.height),
            self._on_bgr,
            fourcc="MJPG",
            name="wrist",
        )

    def _on_bgr(self, bgr: np.ndarray, arrival_mono_ns: int) -> None:
        self.on_frame(np.ascontiguousarray(bgr[..., ::-1]), arrival_mono_ns)

    def start(self) -> UvcWrist:
        self._reader.start()
        return self

    def close(self) -> None:
        self._reader.close()
