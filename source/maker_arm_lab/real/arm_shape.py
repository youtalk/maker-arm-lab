"""Where the arm stands in the overhead picture, from its joint angles and the vendored meshes.

The segmenter cuts pieces of the arm out as bricks. In the first full pick and place on the rig
(2026-12-31) the picture for the second target was taken while the arm released over a box: four
of its five detections lay on the arm, and the loop served one of them for 35 s. The simulator's
perception reads the true poses, so it never shows this.

The open hand frames a piece of the desk between its jaws, and the segmenter cuts that out as a brick
too, with a score of 0.81 to 0.92 (runs 6 to 8). So the two jaws count as one shape with the gap
between them. A real part there stays where the last look saw it.
"""

from __future__ import annotations

from collections.abc import Callable

import mujoco
import numpy as np

from maker_arm_lab.assets.urdf_prep import ARM_JOINT_NAMES, GRIPPER_JOINT_NAMES
from maker_arm_lab.mj import scene
from maker_arm_lab.real.camera_model import Pinhole, Pose

MARGIN_M = 0.015
"""How far past its meshes the arm still counts. The loaded arm hangs about 10 mm under its FK, and
the meshes have no cable."""
_WAYS = 64
_a = 2.0 * np.pi * np.arange(_WAYS) / _WAYS
_WAY = np.stack([np.cos(_a), np.sin(_a)])  # (2, _WAYS): the picture directions of a mesh's outline
_FACES = 300


class ArmShape:
    """Each mesh counts as the convex outline of its points in the picture, and both jaws together as
    one."""

    def __init__(self):
        spec = mujoco.MjSpec.from_string(scene._urdf_with_compiler())
        spec.compiler.fusestatic = False
        spec.body("base_link").quat = scene._mount_quat()
        self._model = m = spec.compile()
        self._data = mujoco.MjData(m)
        names = (*ARM_JOINT_NAMES, *GRIPPER_JOINT_NAMES)
        self._qpos = [m.joint(n).qposadr[0] for n in names]
        way = np.random.default_rng(0).normal(size=(3, _FACES))
        self._points = []
        for g in np.flatnonzero(m.geom_type == mujoco.mjtGeom.mjGEOM_MESH):
            first = m.mesh_vertadr[m.geom_dataid[g]]
            v = m.mesh_vert[first : first + m.mesh_vertnum[m.geom_dataid[g]]]
            # the outermost points only: the outline needs no others
            self._points.append((g, v[np.unique((v @ way).argmax(0))]))
        self._jaws = {m.jnt_bodyid[m.joint(n).id] for n in GRIPPER_JOINT_NAMES}

    def outline(self, camera: Pinhole, pose: Pose, poses) -> Callable[[np.ndarray], np.ndarray]:
        """A test for points (N, 3) of the base frame, (N,) bool: does the arm hide them in the picture,
        at any of ``poses``, each the six true joint angles and both jaws' positions? The arm is drawn
        here, once. A look tests each detection, and to draw the arm for each took 0.1 to 0.2 s on a
        Jetson Thor, in which the hand ran out of commands."""
        f = np.array([camera.fx, camera.fy])

        def pixels(world):
            cam = (world - pose.pos) @ pose.rot
            depth = np.maximum(cam[:, 2:], 0.05)
            return cam[:, :2] / depth * f, depth

        edges = []
        for q in poses:
            self._data.qpos[self._qpos] = q
            mujoco.mj_kinematics(self._model, self._data)
            hand = np.full(_WAYS, -np.inf)
            for g, local in self._points:
                rot = self._data.geom_xmat[g].reshape(3, 3)
                px, depth = pixels(local @ rot.T + self._data.geom_xpos[g])
                edges.append((px @ _WAY).max(0) + MARGIN_M * f.max() / depth.min())
                if self._model.geom_bodyid[g] in self._jaws:
                    hand = np.maximum(hand, edges[-1])
            edges.append(hand)
        edges = np.array(edges).reshape(-1, _WAYS)  # no pose: nothing is hidden

        def covers(points):
            seen = pixels(np.asarray(points, dtype=np.float64))[0] @ _WAY
            return (seen[:, None] <= edges).all(axis=2).any(axis=1)

        return covers
