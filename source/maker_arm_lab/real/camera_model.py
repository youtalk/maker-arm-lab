"""Pinhole cameras and the warps to the views the policy was trained on (MS5 design section
4.3 and P2). numpy only.

Conventions. A camera pose is world from camera in the ROS optical frame (x right, y down,
z forward), as ``core.cameras.OVERHEAD_CAM_ROT`` is. Pixel coordinates are continuous with the
origin at the top-left corner of the image, ``core.overlay.project_point``'s and MuJoCo's: the
centre of pixel (0, 0) is (0.5, 0.5). A K from outside the lab (``CameraInfo``, OpenCV, the rig
JSON) puts that centre at (0, 0); ``Pinhole.from_ros_k`` is the one entry that converts it.

The policy saw 224x224 frames from the simulator's cameras. A real frame reaches it through a
``ViewWarp``: for every output pixel, the source pixel that shows the same thing, sampled
bilinearly and averaged over a supersampling grid. The overhead warp is the desk-plane
homography from the real camera to the simulator's nominal overhead camera: exact on the
plane ``z = plane_z``, off it by the parallax of a part's height between the two camera
centres, and good for any mount yaw and a small tilt. A policy adapted to the rig's own cameras
learned another overhead view (``rig_view``, ``stand_view``, ``left_view``, ``right_view``,
``shelf_view``), and the same homography brings the frame to that one: the real camera stands about
there, so little parallax is left. The wrist warp is the rotation
homography from the real wrist camera to the simulated one, exact at every depth when the two
share a centre. A view the source frame does not cover stays black; ``coverage`` says how
much of it the frame covers.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from maker_arm_lab.core import cameras
from maker_arm_lab.mj.stress import offset_rotation

SIM_SIZE = cameras.IMAGE_WIDTH
RIG_OVERHEAD_OFFSET = (-27.76, 0.0, 0.0, 0.4879, 0.0, 0.2371)
RIG_OVERHEAD_FOV_DELTA = -18.0
"""The overhead view of the rig-view demonstrations, ``--overhead_offset`` and
``--overhead_fov_delta`` of ``lerobot_stack/colab_rig_view.sh`` (a test pins the two): a phone on
a tripod at (0.65, 0, 0.95) m over the desk, cropped to 42 degrees."""
STAND_OVERHEAD_OFFSET = (-39.95, 0.0, 0.0, 0.4879, 0.0, -0.1159)
STAND_OVERHEAD_FOV_DELTA = -6.0
"""The same with ``OVERHEAD=stand``: the kit's USB camera on the kit's camera stand, its lens at
(0.65, 0, 0.597) m over the desk, turned in software to look at x = 0.15 m and cropped to 54
degrees. The stand's joints are fixed, so the height and the lens's own 42 degrees off the vertical
come from its parts."""
LEFT_OVERHEAD_OFFSET = (-6.65, 39.62, 4.25, 0.0879, 0.55, -0.1129)
RIGHT_OVERHEAD_OFFSET = (-6.65, -39.62, -4.25, 0.0879, -0.55, -0.1129)
SIDE_OVERHEAD_FOV_DELTA = -20.0
"""The same with ``OVERHEAD=left`` and ``right``: that camera and stand beside the arm, for a desk
with a wall ahead. The lens stands at (0.25, +-0.55, 0.6) m, turned in software to look at
(0.18, +-0.05) m and cropped to 40 degrees, with the base at the bottom as in the other views."""
SHELF_OVERHEAD_OFFSET = (-10.05, -40.03, -6.5, 0.1274, -0.5775, -0.0946)
"""The same with ``OVERHEAD=shelf``: the stand at the arm's right where it was clamped on
2026-12-30 and measured, the lens at (0.290, -0.578, 0.618) m over the desk, with the aim and the
crop of ``right``. A hand 150 mm over the desk shows 3.9 px of 224 off in the view of ``right`` and
where it belongs in this one."""


@dataclass(frozen=True)
class Pinhole:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float

    @classmethod
    def from_ros_k(cls, width: int, height: int, k: Sequence[float]) -> Pinhole:
        """From a row-major 3x3 zero-skew ``k`` in the ROS and OpenCV convention
        (``sensor_msgs/CameraInfo.k``): the principal point moves half a pixel."""
        k = [float(v) for v in k]
        if len(k) != 9 or k[1] != 0.0 or k[3] != 0.0 or k[6:] != [0.0, 0.0, 1.0]:
            raise ValueError(f"not a zero-skew pinhole K: {k}")
        return cls(int(width), int(height), k[0], k[4], k[2] + 0.5, k[5] + 0.5)

    def ros_k(self) -> tuple[float, ...]:
        """The inverse of ``from_ros_k``: a row-major 3x3 K in the ROS convention."""
        return (self.fx, 0.0, self.cx - 0.5, 0.0, self.fy, self.cy - 0.5, 0.0, 0.0, 1.0)

    @classmethod
    def sim(cls, fovy_deg: float, size: int = SIM_SIZE) -> Pinhole:
        """A MuJoCo camera's: square pixels, the principal point at the centre."""
        f = 0.5 * size / math.tan(math.radians(fovy_deg) / 2.0)
        return cls(size, size, f, f, 0.5 * size, 0.5 * size)

    def matrix(self) -> np.ndarray:
        return np.array([[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]])

    def fov_deg(self) -> tuple[float, float]:
        """(horizontal, vertical) field of view, degrees."""
        return (
            math.degrees(2.0 * math.atan(0.5 * self.width / self.fx)),
            math.degrees(2.0 * math.atan(0.5 * self.height / self.fy)),
        )


def quat_matrix(quat_wxyz) -> np.ndarray:
    """The (3, 3) rotation of a (w, x, y, z) quaternion, normalized first."""
    w, x, y, z = (float(v) for v in quat_wxyz)
    n = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def matrix_quat(rot) -> tuple[float, float, float, float]:
    """(w, x, y, z) with w >= 0 of a rotation matrix (Shepperd's method)."""
    m = np.asarray(rot, dtype=np.float64)
    t = float(np.trace(m))
    if t > 0.0:
        s = 2.0 * math.sqrt(t + 1.0)
        q = (0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s)
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2.0 * math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
        q = ((m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s)
    elif m[1, 1] > m[2, 2]:
        s = 2.0 * math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
        q = ((m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s)
    else:
        s = 2.0 * math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
        q = ((m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s)
    q = np.asarray(q) / np.linalg.norm(q)
    if q[0] < 0.0:
        q = -q
    return tuple(float(v) for v in q)


@dataclass(frozen=True)
class Pose:
    """World from camera: ``rot`` (3, 3), whose columns are the camera axes in the world, and
    ``pos`` (3,)."""

    rot: np.ndarray
    pos: np.ndarray

    @classmethod
    def from_pos_quat(cls, pos, quat_wxyz) -> Pose:
        return cls(quat_matrix(quat_wxyz), np.asarray(pos, dtype=np.float64))

    def to_camera(self, point) -> np.ndarray:
        return self.rot.T @ (np.asarray(point, dtype=np.float64) - self.pos)

    def quat(self) -> tuple[float, float, float, float]:
        return matrix_quat(self.rot)


def project(camera: Pinhole, pose: Pose, point) -> tuple[float, float] | None:
    """Pixel (u, v) of a world point, or None at or behind the camera."""
    x, y, z = pose.to_camera(point)
    if z <= 1e-6:
        return None
    return (camera.cx + camera.fx * x / z, camera.cy + camera.fy * y / z)


def sim_overhead(back_m: float = 0.0) -> tuple[Pinhole, Pose]:
    """The simulator's nominal overhead camera, its x ``back_m`` further back
    (``cameras.OVERHEAD_B2_BACK_M`` is the release lean's): the view a warped real frame
    emulates."""
    pos = (cameras.OVERHEAD_CAM_POS[0] - back_m, *cameras.OVERHEAD_CAM_POS[1:])
    pose = Pose.from_pos_quat(pos, cameras.OVERHEAD_CAM_ROT)
    return Pinhole.sim(cameras.OVERHEAD_FOV_DEG), pose


@dataclass(frozen=True)
class OverheadView:
    """An overhead view that a policy learned: its camera, that camera's pose over the desk, and
    the position that the context's camera row gave with it."""

    camera: Pinhole
    pose: Pose
    row_pos: tuple[float, float, float]


def sim_view(back_m: float = 0.0) -> OverheadView:
    """The view of the policies trained on the simulator's nominal cameras (``sim_overhead``)."""
    camera, pose = sim_overhead(back_m)
    return OverheadView(camera, pose, tuple(float(v) for v in pose.pos))


def _moved_view(offset: Sequence[float], fov_delta: float) -> OverheadView:
    """The view of demonstrations that the simulator recorded from a moved camera
    (``--native_view``). It left the nominal camera in the context row, the release lean's
    (``cameras.OVERHEAD_B2_BACK_M``)."""
    nominal = sim_view(cameras.OVERHEAD_B2_BACK_M).row_pos
    pose = Pose.from_pos_quat(
        np.add(nominal, offset[3:]), offset_rotation(cameras.OVERHEAD_CAM_ROT, *offset[:3])
    )
    return OverheadView(Pinhole.sim(cameras.OVERHEAD_FOV_DEG + fov_delta), pose, nominal)


def rig_view() -> OverheadView:
    """The view of the policies trained on the demonstrations of the phone on its tripod."""
    return _moved_view(RIG_OVERHEAD_OFFSET, RIG_OVERHEAD_FOV_DELTA)


def stand_view() -> OverheadView:
    """The view of the policies trained on the demonstrations of the kit's camera stand."""
    return _moved_view(STAND_OVERHEAD_OFFSET, STAND_OVERHEAD_FOV_DELTA)


def left_view() -> OverheadView:
    """The view of the kit's camera stand at the arm's left (+y)."""
    return _moved_view(LEFT_OVERHEAD_OFFSET, SIDE_OVERHEAD_FOV_DELTA)


def right_view() -> OverheadView:
    """The view of the kit's camera stand at the arm's right (-y)."""
    return _moved_view(RIGHT_OVERHEAD_OFFSET, SIDE_OVERHEAD_FOV_DELTA)


def shelf_view() -> OverheadView:
    """The view of the kit's camera stand as it stands at the arm's right since 2026-12-30."""
    return _moved_view(SHELF_OVERHEAD_OFFSET, SIDE_OVERHEAD_FOV_DELTA)


def _plane_to_image(camera: Pinhole, pose: Pose, plane_z: float) -> np.ndarray:
    """The 3x3 map from plane coordinates (a, b, 1), world point (a, b, plane_z), to pixels."""
    columns = np.column_stack(
        [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), np.array((0.0, 0.0, plane_z)) - pose.pos]
    )
    return camera.matrix() @ pose.rot.T @ columns


def plane_homography(
    src: Pinhole, src_pose: Pose, dst: Pinhole, dst_pose: Pose, plane_z: float = 0.0
) -> np.ndarray:
    """H with ``src_pixel ~ H @ dst_pixel`` for the points of the world plane z = plane_z."""
    return _plane_to_image(src, src_pose, plane_z) @ np.linalg.inv(
        _plane_to_image(dst, dst_pose, plane_z)
    )


def rotation_homography(src: Pinhole, dst: Pinhole, rot_src_from_dst=None) -> np.ndarray:
    """H with ``src_pixel ~ H @ dst_pixel`` for two cameras that share a centre;
    ``rot_src_from_dst`` turns dst camera axes into src camera axes (None: aligned)."""
    rot = np.eye(3) if rot_src_from_dst is None else np.asarray(rot_src_from_dst, dtype=float)
    return src.matrix() @ rot @ np.linalg.inv(dst.matrix())


class ViewWarp:
    """A ``size`` x ``size`` view of a ``source_size`` (width, height) frame through a
    homography, sampled at ``supersample`` x ``supersample`` points per output pixel."""

    def __init__(self, homography, source_size, size: int = SIM_SIZE, supersample: int = 2):
        self.h = np.asarray(homography, dtype=np.float64)
        self.source_size = (int(source_size[0]), int(source_size[1]))
        self.size, self.supersample = int(size), int(supersample)
        n = self.size * self.supersample
        centres = (np.arange(n) + 0.5) / self.supersample
        u, v = np.meshgrid(centres, centres)
        src = self.h @ np.stack([u.ravel(), v.ravel(), np.ones(n * n)])
        with np.errstate(divide="ignore", invalid="ignore"):
            su, sv = src[0] / src[2], src[1] / src[2]
        su[src[2] <= 0.0], sv[src[2] <= 0.0] = -1e9, -1e9
        self._su, self._sv = su.reshape(n, n), sv.reshape(n, n)
        w, h = self.source_size
        inside = (self._su >= 0) & (self._su <= w) & (self._sv >= 0) & (self._sv <= h)
        self.coverage = float(inside.mean())
        """The share of the view the source frame covers; the rest is black."""
        self.source_span = (
            float(max(np.ptp(self._su[inside]), np.ptp(self._sv[inside]))) if inside.any() else 0.0
        )
        """The view's extent in source pixels, the larger axis."""
        self._samples: dict[tuple[int, int], tuple] = {}  # per frame (height, width)
        self._cv_maps: dict[tuple[int, int], tuple] = {}  # ``apply_cv``'s, per frame size

    def jpeg_reduce(self) -> int:
        """The largest JPEG DCT reduction (1, 2, 4 or 8) that keeps at least one source pixel
        per sample point across the view."""
        need = self.size * self.supersample
        return next((r for r in (8, 4, 2) if self.source_span / r >= need), 1)

    def apply(self, image: np.ndarray) -> np.ndarray:
        """The (size, size, 3) uint8 view of an (H, W, 3) uint8 frame. ``image`` may be a
        uniformly reduced decode of the source frame (a JPEG draft): the sample points scale
        with its width. Raises ValueError on a frame that is not 3-channel or whose height
        does not follow its width by the source's aspect ratio (within the one pixel a
        reduced decode rounds), which would otherwise sample the wrong pixels silently."""
        h_img, w_img, scale = self._scale_of(image)
        if (h_img, w_img) not in self._samples:
            self._samples[h_img, w_img] = self._sample_points(h_img, w_img, scale)
        corners, fx, gx, fy, gy, invalid = self._samples[h_img, w_img]
        # uint8 times the float64 weights is the float64 bilinear blend, exactly as before.
        a, b, c, d = (np.take(image.reshape(-1, 3), i, axis=0) for i in corners)
        out = (a * gx + b * fx) * gy + (c * gx + d * fx) * fy
        out[invalid] = 0.0
        s, n = self.supersample, self.size
        out = out.reshape(n, s, n, s, -1).mean(axis=(1, 3))
        return np.clip(np.rint(out), 0, 255).astype(np.uint8)

    def _scale_of(self, image: np.ndarray) -> tuple[int, int, float]:
        """The frame's height and width and its scale against the source; ``apply``'s
        ValueError."""
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(f"expected an (H, W, 3) frame, got shape {image.shape}")
        h_img, w_img = image.shape[:2]
        scale = w_img / self.source_size[0]
        if abs(h_img - self.source_size[1] * scale) >= 1.0:
            raise ValueError(
                f"a {w_img}x{h_img} frame is not a uniform scale of the "
                f"{self.source_size[0]}x{self.source_size[1]} source"
            )
        return h_img, w_img, scale

    def apply_cv(self, image: np.ndarray) -> np.ndarray:
        """``apply`` through OpenCV (the ``real`` group), for the cameras' threads: the same
        sample points and the same rule at the frame's edge, blended by OpenCV's bilinear remap
        and averaged per output pixel, in under a millisecond where ``apply`` takes 20 ms and
        more. OpenCV reads a sample at a point rounded to 1/32 of a pixel and rounds every
        sample to a level. On a camera's picture a pixel so differs from ``apply``'s by one
        level at most; where neighbouring pixels differ widely it differs by up to about 2 % of
        their contrast (4 levels on noise). ``image`` is uint8, and the ValueError is
        ``apply``'s."""
        import cv2

        h_img, w_img, scale = self._scale_of(image)
        if (h_img, w_img) not in self._cv_maps:
            # ``_sample_points`` takes a sample up to half a pixel outside the frame from the
            # edge pixel and blacks out the rest. A coordinate held at the edge reads the
            # edge pixel too, and ``keep`` blacks out the same samples.
            x, y = self._su * scale - 0.5, self._sv * scale - 0.5
            valid = (x >= -0.5) & (x <= w_img - 0.5) & (y >= -0.5) & (y <= h_img - 0.5)
            maps = cv2.convertMaps(
                np.clip(x, 0.0, w_img - 1.0).astype(np.float32),
                np.clip(y, 0.0, h_img - 1.0).astype(np.float32),
                cv2.CV_16SC2,
            )
            keep = None if valid.all() else np.repeat(255 * valid.astype(np.uint8)[..., None], 3, 2)
            self._cv_maps[h_img, w_img] = (*maps, keep)
        map_xy, map_frac, keep = self._cv_maps[h_img, w_img]
        out = cv2.remap(np.ascontiguousarray(image), map_xy, map_frac, cv2.INTER_LINEAR)
        if keep is not None:
            cv2.bitwise_and(out, keep, dst=out)
        if self.supersample == 1:
            return out
        return cv2.resize(out, (self.size, self.size), interpolation=cv2.INTER_AREA)

    def _sample_points(self, h_img: int, w_img: int, scale: float) -> tuple:
        """``apply``'s gathers in an (h_img, w_img) frame, which depend only on the homography
        and the frame's size: the flat indices of the four bilinear corners, the weights fx,
        1 - fx, fy and 1 - fy, and the samples outside the frame."""
        x = self._su * scale - 0.5
        y = self._sv * scale - 0.5
        x0, y0 = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
        fx, fy = (x - x0)[..., None], (y - y0)[..., None]
        valid = (x >= -0.5) & (x <= w_img - 0.5) & (y >= -0.5) & (y <= h_img - 0.5)
        xa, xb = np.clip(x0, 0, w_img - 1), np.clip(x0 + 1, 0, w_img - 1)
        ya, yb = np.clip(y0, 0, h_img - 1), np.clip(y0 + 1, 0, h_img - 1)
        corners = [yy * w_img + xx for yy, xx in ((ya, xa), (ya, xb), (yb, xa), (yb, xb))]
        return corners, fx, 1.0 - fx, fy, 1.0 - fy, ~valid


def overhead_warp(
    camera: Pinhole, pose: Pose, plane_z: float = 0.0, view: OverheadView | None = None
) -> ViewWarp:
    """The real overhead frame to ``view`` (None: the simulator's nominal one), on the desk plane.
    The view's camera stands over the desk as in the simulator, so it follows ``plane_z``."""
    view = sim_view() if view is None else view
    over = Pose(view.pose.rot, view.pose.pos + np.array([0.0, 0.0, plane_z]))
    h = plane_homography(camera, pose, view.camera, over, plane_z)
    return ViewWarp(h, (camera.width, camera.height))


def wrist_warp(camera: Pinhole, rot_real_from_sim=None) -> ViewWarp:
    """The real wrist frame to the simulated wrist view (``core.cameras.WRIST_FOV_DEG``)."""
    h = rotation_homography(camera, Pinhole.sim(cameras.WRIST_FOV_DEG), rot_real_from_sim)
    return ViewWarp(h, (camera.width, camera.height))
