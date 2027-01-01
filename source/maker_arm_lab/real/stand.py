"""Where the overhead camera stands at a look, from edges that stand still to the arm.

The stand of the first arm's camera bends and slips. In the run of 2026-12-31 the view moved by 8 px
while the arm worked, and every place on the shelf was 5 to 12 mm off after it. The shelf's rim and
the arm's foot plate stand still to the arm. ``StandReference`` keeps short profiles of the picture
across such edges, from the picture of the calibration. ``fit`` finds them again in a new picture and
moves the camera's calibrated pose until they fall in place. ``scripts/real_stand_reference.py`` makes
the file."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from maker_arm_lab.real.camera_model import Pinhole, Pose

ALONG, ACROSS = np.arange(-2.0, 3.0), np.arange(-6.0, 7.0)
"""Pixels: a profile is ``ACROSS`` the edge, the mean of the lines ``ALONG`` it."""
SEARCH_PX = np.arange(-16.0, 16.01, 0.5)
MATCH_MIN = 0.85
"""The correlation of a profile with its reference under which the point is hidden or has changed."""
POINTS_MIN = 60  # INITIAL: 151 pictures of 2026-12-31 show 239 or more of 400
REST_MAX_PX = 1.0  # INITIAL: those pictures leave 0.5 px at most, one step of the search
EDGE_MIN = 60.0  # INITIAL: grey levels, as the 3 x 3 Sobel filter sums them
"""The step of the picture across an edge that a reference takes points from."""
STRONGEST = 1500
"""A reference draws the points of a band from this many of its strongest."""
DIRECTIONS_MIN = 0.05  # INITIAL: the first arm's shelf has 0.25, its long rim alone 0.03
"""The share of the points that has to hold the camera along the direction that holds it least. Edges
that all run one way let it slide along them."""
STAYS_PX, STAYS_MIN, LEFT_MAX = 2.5, 0.5, 0.15
"""``still`` keeps a point that lies within ``STAYS_PX`` of its place in at least ``STAYS_MIN`` of the
pictures, and farther off in at most ``LEFT_MAX`` of them."""
SMALL = np.array([1.8e-3] * 3 + [9e-4] * 3)
"""rad and m: a change of the pose that weighs as much as one point that is 1 px off. The edges lie
near one plane, so a turn and a shift of the camera look nearly alike. This picks the small one."""


def _pixels(camera: Pinhole, points: np.ndarray, rot: np.ndarray, pos: np.ndarray) -> np.ndarray:
    cam = (points - pos) @ rot
    k = np.array(camera.ros_k()).reshape(3, 3)
    return cam[:, :2] / cam[:, 2:] * k[[0, 1], [0, 1]] + k[:2, 2]


def _ground(camera: Pinhole, pixels: np.ndarray, pose: Pose, z: float) -> np.ndarray:
    """(N, 3): where the plane at height ``z`` lies under ``pixels``, the inverse of ``_pixels``."""
    k = np.array(camera.ros_k()).reshape(3, 3)
    ray = np.c_[(pixels - k[:2, 2]) / k[[0, 1], [0, 1]], np.ones(len(pixels))] @ pose.rot.T
    return pose.pos + ray * ((z - pose.pos[2]) / ray[:, 2:])


def _turn(v: np.ndarray) -> np.ndarray:
    """The rotation of a small rotation vector (Rodrigues)."""
    angle = float(np.linalg.norm(v))
    if angle < 1e-12:
        return np.eye(3)
    x, y, z = v / angle
    k = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + np.sin(angle) * k + (1.0 - np.cos(angle)) * k @ k


def _turn_vector(rot: np.ndarray) -> np.ndarray:
    """The inverse of ``_turn`` for a small turn."""
    return 0.5 * np.array([rot[2, 1] - rot[1, 2], rot[0, 2] - rot[2, 0], rot[1, 0] - rot[0, 1]])


def _profiles(grey, at: np.ndarray, normals: np.ndarray, shifts: np.ndarray) -> np.ndarray:
    """(S, N, 13): the normalized profiles at ``at`` moved by each of ``shifts`` along the normals.

    The profiles of neighbouring shifts share most of their places in the picture (65 shifts of
    13 places lie on 89 places across the edge), so each place is read from the picture once."""
    import cv2

    side = np.stack([-normals[:, 1], normals[:, 0]], axis=1)
    off = shifts[:, None] + ACROSS  # (S, 13)
    reach, place = np.unique(off, return_inverse=True)  # every distance across the edge, once
    xy = (
        at[:, None, None]
        + normals[:, None, None] * reach[None, None, :, None]
        + side[:, None, None] * ALONG[None, :, None, None]
    ).astype(np.float32)  # (N, 5, R, 2)
    flat = xy.reshape(len(at), -1, 2)
    strip = cv2.remap(grey, flat[..., 0], flat[..., 1], cv2.INTER_LINEAR)
    strip = strip.reshape(len(at), len(ALONG), len(reach)).mean(axis=1)  # (N, R)
    values = strip[:, place.reshape(off.shape)].transpose(1, 0, 2)  # (S, N, 13)
    values = values - values.mean(axis=2, keepdims=True)
    return values / (values.std(axis=2, keepdims=True) + 1e-3)


def _smooth(grey) -> np.ndarray:
    import cv2

    return cv2.GaussianBlur(np.asarray(grey, dtype=np.float32), (0, 0), 1.2)


def _check_hold(normals: np.ndarray) -> None:
    """ValueError where points with these edge ``normals`` cannot hold a camera."""
    if len(normals) < 2 * POINTS_MIN:
        raise ValueError(
            f"{len(normals)} points, and a look with half of them hidden needs {POINTS_MIN}"
        )
    if np.linalg.eigvalsh(normals.T @ normals / len(normals))[0] < DIRECTIONS_MIN:
        raise ValueError("the edges all run one way: add a band with an edge across them")


@dataclass(frozen=True)
class StandReference:
    """``points`` (N, 3) in the arm's base frame, their ``pixels`` (N, 2) and edge ``normals`` (N, 2)
    in the undistorted picture of the calibration, and the ``profiles`` (N, 13) there."""

    points: np.ndarray
    pixels: np.ndarray
    normals: np.ndarray
    profiles: np.ndarray

    @classmethod
    def take(cls, grey, points, pixels, normals) -> StandReference:
        args = [np.asarray(v, dtype=np.float64) for v in (points, pixels, normals)]
        return cls(*args, _profiles(_smooth(grey), args[1], args[2], np.zeros(1))[0])

    @classmethod
    def from_bands(
        cls,
        grey,
        camera: Pinhole,
        pose: Pose,
        bands: Sequence[Sequence[float]],
        per_band: int = 100,
    ) -> StandReference:
        """The reference of the undistorted picture ``grey``, which the camera took at ``pose``. Each of
        ``bands`` is (x0, x1, y0, y1, z): an area of the plane at height ``z`` in the base frame (m),
        and every edge in it has to stand still to the arm. Up to ``per_band`` points come from each.
        ValueError where a band shows no edge or the points cannot hold a camera."""
        import cv2

        smooth = _smooth(grey)
        slope = np.stack(
            [cv2.Sobel(smooth, cv2.CV_32F, 1, 0), cv2.Sobel(smooth, cv2.CV_32F, 0, 1)], 2
        )
        # a profile reaches this far from a point that the search moved
        edge = int(SEARCH_PX.max() + ACROSS.max()) + 1
        v, u = np.mgrid[edge : camera.height - edge : 2, edge : camera.width - edge : 2]
        pixels = np.c_[u.ravel(), v.ravel()].astype(np.float64)
        slope = slope[v, u].reshape(-1, 2)
        step = np.hypot(*slope.T)
        draw, points, at = np.random.default_rng(0), [], []
        for n, (x0, x1, y0, y1, z) in enumerate(bands):
            x, y = _ground(camera, pixels, pose, z)[:, :2].T
            inside = (x > x0) & (x < x1) & (y > y0) & (y < y1) & (step > EDGE_MIN)
            found = np.flatnonzero(inside)
            if not len(found):
                raise ValueError(f"band {n + 1} of {len(bands)} shows no edge")
            strongest = found[np.argsort(-step[found])][:STRONGEST]
            at.append(draw.permutation(strongest)[:per_band])
            points.append(_ground(camera, pixels[at[-1]], pose, z))
        at = np.concatenate(at)
        normals = slope[at] / step[at, None]
        _check_hold(normals)
        return cls.take(grey, np.concatenate(points), pixels[at], normals)

    def still(self, greys: Sequence, camera: Pinhole, pose: Pose) -> StandReference:
        """The points that still show their edge in ``greys``, undistorted pictures of the set-up as it
        is now. Nothing is measured anew, so the reference stays one of the calibrated ``pose``.

        Once the shelf is in use, things stand on its edges, and the points there find another edge
        beside their own. On 2027-01-01 those were 4 in 10 of the first arm's points. ``fit`` still found
        the right pose and refused it in 30 of 204 pictures. The 179 points of 400 that this kept pass
        in all of them, and in none of 816 pictures that were shuffled, moved or turned. A hidden point
        says nothing. ValueError where the points that stay cannot hold a camera."""
        stays, left = np.zeros(len(self.points)), np.zeros(len(self.points))
        for grey in greys:
            _, rest, seen = self._settle(grey, camera, pose)  # also where ``fit`` would say None
            stays += seen & (np.abs(rest) < STAYS_PX)
            left += seen & (np.abs(rest) >= STAYS_PX)
        keep = (stays >= STAYS_MIN * len(greys)) & (left <= LEFT_MAX * len(greys))
        _check_hold(self.normals[keep])
        return StandReference(*(v[keep] for v in self.__dict__.values()))

    @classmethod
    def load(cls, path: Path) -> StandReference:
        with np.load(path) as f:
            return cls(*(f[k] for k in ("points", "pixels", "normals", "profiles")))

    def save(self, path: Path) -> None:
        np.savez(path, **self.__dict__)

    def fit(self, grey, camera: Pinhole, pose: Pose) -> tuple[Pose, float] | None:
        """The camera's pose in the picture ``grey``, near its calibrated ``pose``, and the pixels
        that the points moved (median). None where too few points are seen or they do not agree."""
        found, rest, seen = self._settle(grey, camera, pose)
        good = seen & (np.abs(rest) < 3.0)
        if good.sum() < POINTS_MIN or np.median(np.abs(rest[seen])) > REST_MAX_PX:
            return None
        start, now = (_pixels(camera, self.points, p.rot, p.pos) for p in (pose, found))
        return found, float(np.median(np.linalg.norm(now - start, axis=1)[good]))

    def _settle(self, grey, camera: Pinhole, pose: Pose) -> tuple[Pose, np.ndarray, np.ndarray]:
        """The pose that most of the seen points agree on, how many pixels each point's edge lies
        beside its place there, and which points are seen."""
        grey = _smooth(grey)
        start = _pixels(camera, self.points, pose.rot, pose.pos)
        rot, pos = pose.rot, np.asarray(pose.pos, dtype=np.float64)
        rest, seen = np.zeros(0), np.zeros(0, dtype=bool)
        for scale in (8.0, 4.0, 2.0, 1.0, 1.0, 1.0):
            now = _pixels(camera, self.points, rot, pos)
            match = (
                _profiles(grey, self.pixels + now - start, self.normals, SEARCH_PX) * self.profiles
            ).mean(axis=2)
            best = match.argmax(axis=0)
            rest, seen = SEARCH_PX[best], match.max(axis=0) > MATCH_MIN
            weight = seen / (1.0 + (rest / scale) ** 2)
            step = np.zeros((len(self.points), 6))
            for j in range(6):
                d = np.zeros(6)
                d[j] = 1e-5
                there = _pixels(camera, self.points, rot @ _turn(d[:3]), pos + d[3:])
                step[:, j] = ((there - now) * self.normals).sum(axis=1) / 1e-5
            so_far = np.concatenate([_turn_vector(pose.rot.T @ rot), pos - pose.pos])
            normal = (step * weight[:, None]).T @ step + np.diag(SMALL**-2.0)
            x = np.linalg.solve(normal, step.T @ (weight * rest) - SMALL**-2.0 * so_far)
            rot, pos = rot @ _turn(x[:3]), pos + x[3:]
        return Pose(rot, pos), rest, seen
