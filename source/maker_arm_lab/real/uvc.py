"""USB cameras read with OpenCV: the arm's wrist camera and the overhead camera.

``UvcReader`` opens a V4L2 device and hands each frame to a callback on its own thread.
``UvcOverhead`` puts such a camera in the place of the Conduit stream: it has the callbacks of
``real.ros.ConduitSubscriber``, so ``real.sources.ConduitOverhead`` and the calibration scripts
read either camera without a change. It undistorts each frame to the calibrated K and hands it on
as a JPEG (``on_jpeg``), or as it is (``on_image``): the JPEG of a 1080p frame and its decoding
cost the loop more than the warp that follows. It has no depth and no capture stamp.
``overhead_stream`` picks the stream that the rig names: the device ``overhead_device``, or Conduit
when that is None.

OpenCV comes from the ``real`` group and is imported only inside the functions. ``real.ros`` is
imported only for Conduit, so a rig with a USB camera needs no ROS.
"""

from __future__ import annotations

import sys
import threading
import time
from collections.abc import Callable, Sequence

import numpy as np

from maker_arm_lab.real import view
from maker_arm_lab.real.camera_model import Pinhole
from maker_arm_lab.real.frames import Arrival, CameraInfo, ImageFrame, JpegFrame

BUFFERS = 2
"""Of the V4L2 driver. With one buffer the camera has nowhere to put a frame while the last one is
read, and the Jetson Thor then gets every second frame only (15 Hz of 30). A third one makes the
frames no fresher."""
DEAD_READS = 5
"""Reads in a row with no frame before the camera counts as gone. A read on a camera that left the
bus fails at once."""
REOPEN_S = 0.1
"""Between two tries to open a camera. On the real arm the wrist camera left the USB
bus and was back on it within a second (2026-12-30), under the same path."""
SETTLE_S = 1.0
"""What a reader drops from its first frame on. One of 28 openings of the overhead camera gave striped
pink frames, and the next one green frames for 0.9 s (2026-12-30). After a loss nothing is dropped:
the loop waits 2 s at most for a camera that returns."""
OPEN_TIMEOUT_S = 3.0
"""How long to try to open a camera: the viewer (``real.view``) lets go of it within a second."""
JPEG_QUALITY = 95
"""Of the undistorted overhead frames, OpenCV's scale."""
FRAME_ID = "overhead_camera"


def undistort_maps(camera: Pinhole, dist: Sequence[float]) -> tuple:
    """``cv2.remap``'s two maps that take the lens's distortion out of a frame of ``camera``, to
    the same K."""
    import cv2

    k = np.array(camera.ros_k()).reshape(3, 3)
    size = (camera.width, camera.height)
    return cv2.initUndistortRectifyMap(k, np.asarray(dist, np.float64), None, k, size, cv2.CV_16SC2)


def encode_jpeg(bgr: np.ndarray) -> bytes:
    """The JPEG of a frame in OpenCV's channel order, at ``JPEG_QUALITY``. ValueError when
    OpenCV does not encode it."""
    import cv2

    ok, jpeg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    if not ok:
        raise ValueError("OpenCV did not encode the frame")
    return jpeg.tobytes()


class UvcReader:
    """Reads ``device`` at ``size`` (width, height) and calls ``on_frame(bgr, arrival_mono_ns)``
    for each frame. The camera may ignore the size, so the callback checks it. ``fourcc`` asks for
    a pixel format; most USB cameras give their full size at a full rate only as "MJPG". It asks
    for ``BUFFERS`` buffers, because a longer queue makes every frame older when the callback is
    slower than the camera. It holds the device's lock (``real.view``) until ``close``, and leaves
    a few copies a second of the frames for the viewer.
    ``on_error`` hears of a callback that raised, and the reading goes on. ``error`` says that the
    camera gives no frame now, for example because its cable came off. The reader then opens
    ``device`` again until it is back or ``close`` is called. How long to wait for it is the
    caller's matter: it sees the age of the last frame. ``drops`` counts the losses, and stderr
    gets a line for each loss and each return."""

    def __init__(
        self,
        device: str,
        size: tuple[int, int],
        on_frame: Callable[[np.ndarray, int], None],
        fourcc: str | None = None,
        name: str = "camera",
        on_error: Callable[[str, Exception], None] | None = None,
    ):
        self._device, self._size, self._fourcc = device, size, fourcc
        self._lock = view.claim(device)
        end = time.monotonic() + OPEN_TIMEOUT_S
        while not self._open():
            if time.monotonic() > end:
                self._lock.close()
                raise RuntimeError(f"cannot open the {name} camera {device}")
            time.sleep(REOPEN_S)
        self._on_frame, self._on_error, self._name = on_frame, on_error, name
        self.error: str | None = None
        self.drops = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)

    def _open(self) -> bool:
        import cv2

        self._cap = cv2.VideoCapture(self._device, cv2.CAP_V4L2)
        if not self._cap.isOpened():
            return False
        if self._fourcc is not None:  # before the size: the driver offers other sizes per format
            self._cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter.fourcc(*self._fourcc))
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._size[0])
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._size[1])
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, BUFFERS)
        return True

    def start(self) -> UvcReader:
        self._thread.start()
        return self

    def _reopen(self) -> None:
        """Opens the camera again, until it is open or the reader closes."""
        self.drops += 1
        lost = time.monotonic()
        print(f"the {self._name} camera is gone (drop {self.drops})", file=sys.stderr, flush=True)
        self._cap.release()
        while not self._stop.wait(REOPEN_S):
            if self._open():
                back = time.monotonic() - lost
                print(
                    f"the {self._name} camera is open again after {back:.2f} s",
                    file=sys.stderr,
                    flush=True,
                )
                return

    def _run(self) -> None:
        copy_at = misses = 0
        settled = None
        while not self._stop.is_set():
            ok, bgr = self._cap.read()
            if not ok:
                self.error = f"the {self._name} camera gave no frame"
                misses += 1
                if misses >= DEAD_READS:
                    self._reopen()
                    misses = 0
                time.sleep(0.005)
                continue
            arrival, self.error, misses = time.monotonic_ns(), None, 0
            settled = settled or arrival + int(SETTLE_S * 1e9)
            if arrival < settled:
                continue
            try:
                self._on_frame(bgr, arrival)
            except Exception as err:
                if self._on_error is None:
                    raise
                self._on_error(self._name, err)
            if arrival >= copy_at:  # after the callback, so the loop's own frame comes first
                copy_at = arrival + view.PERIOD_NS
                view.put(self._name, bgr)

    def close(self) -> None:
        self._stop.set()
        if self._thread.ident is not None:
            self._thread.join(timeout=1.0)
        self._cap.release()
        self._lock.close()


class UvcOverhead:
    """The overhead stream of a USB camera. ``camera`` is the calibrated pinhole of its raw frame
    and ``dist`` OpenCV's distortion coefficients for it. ``on_info`` hears the camera once, at the
    start, and every frame, undistorted, goes to ``on_image`` as an ``ImageFrame`` and to
    ``on_jpeg`` as a ``JpegFrame``; the JPEG is made only for a caller that gave ``on_jpeg``. A
    frame of another size, or one whose callback raised, is dropped: ``failures``, ``error`` and
    ``on_error(key, err)``, as for Conduit."""

    def __init__(
        self,
        device: str,
        camera: Pinhole,
        dist: Sequence[float] | None = None,
        *,
        on_jpeg=None,
        on_image=None,
        on_info=None,
        on_error=None,
    ):
        import cv2

        self._cv2, self.camera = cv2, camera
        self.failures = 0
        self._last_failure: str | None = None
        self._on_jpeg, self._on_info, self._on_error = on_jpeg, on_info, on_error
        self._on_image = on_image
        self._maps = None if dist is None else undistort_maps(camera, dist)
        self._reader = UvcReader(
            device,
            (camera.width, camera.height),
            self.on_frame,
            fourcc="MJPG",
            name="overhead",
            on_error=self._failed,
        )

    def _failed(self, key: str, err: Exception) -> None:
        self.failures += 1
        self._last_failure = f"{key}: {type(err).__name__}: {err}"
        if self._on_error is not None:
            self._on_error(key, err)

    @property
    def error(self) -> str | None:
        return self._reader.error or self._last_failure

    def on_frame(self, bgr: np.ndarray, arrival_mono_ns: int) -> None:
        """One raw frame. ValueError for a frame of another size."""
        cv2, camera = self._cv2, self.camera
        h, w = bgr.shape[:2]
        if (w, h) != (camera.width, camera.height):
            raise ValueError(f"a {w}x{h} frame for a {camera.width}x{camera.height} camera")
        if self._maps is not None:
            bgr = cv2.remap(bgr, *self._maps, cv2.INTER_LINEAR)
        at = Arrival(None, time.time_ns(), arrival_mono_ns)
        if self._on_image is not None:
            self._on_image(ImageFrame(at, bgr, FRAME_ID))
        if self._on_jpeg is not None:
            self._on_jpeg(JpegFrame(at, encode_jpeg(bgr), FRAME_ID))

    def start(self) -> UvcOverhead:
        if self._on_info is not None:
            c = self.camera
            at = Arrival(None, time.time_ns(), time.monotonic_ns())
            self._on_info(CameraInfo(at, c.width, c.height, c.ros_k(), FRAME_ID))
        self._reader.start()
        return self

    def close(self) -> None:
        self._reader.close()


def overhead_stream(
    rig,
    namespace: str | None = None,
    *,
    on_jpeg=None,
    on_image=None,
    on_info=None,
    on_depth=None,
    on_depth_info=None,
    on_error=None,
):
    """The rig's overhead stream, not started: ``start``, ``close``, ``error`` and ``failures``.
    ValueError for a rig whose USB camera has no calibrated lens, and for ``on_image`` on a rig
    with the Conduit stream, whose frames arrive as JPEGs."""
    if rig.overhead_device is None:
        if on_image is not None:
            raise ValueError(
                "the rig has no overhead_device: the Conduit stream's frames arrive as JPEGs, "
                "with no direct path"
            )
        from maker_arm_lab.real import ros

        return ros.ConduitSubscriber(
            *([] if namespace is None else [namespace]),
            on_jpeg=on_jpeg,
            on_info=on_info,
            on_depth=on_depth,
            on_depth_info=on_depth_info,
            on_error=on_error,
        )
    if rig.overhead_k is None or rig.overhead_size is None:
        raise ValueError(
            "the rig has an overhead_device and no overhead_k or overhead_size: calibrate the lens "
            "first (real_wrist_intrinsics.py --camera overhead)"
        )
    return UvcOverhead(
        rig.overhead_device,
        Pinhole.from_ros_k(*rig.overhead_size, rig.overhead_k),
        rig.overhead_dist,
        on_jpeg=on_jpeg,
        on_image=on_image,
        on_info=on_info,
        on_error=on_error,
    )
