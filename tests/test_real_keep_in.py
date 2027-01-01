"""The rig key ``keep_in``: the hand's points against the vendored meshes, and the trip."""

import mujoco
import numpy as np
import pytest
import torch

from maker_arm_lab.assets.urdf_prep import GRIPPER_JOINT_NAMES
from maker_arm_lab.core.eval_loop import EvalFailure
from maker_arm_lab.mj import scene
from maker_arm_lab.real.env import HAND_POINTS_M
from maker_arm_lab.real.rig import RigConfig
from maker_arm_lab.robots.frames import GRIPPER_OPEN_POS
from real_fakes import HOME, make_env

HAND_BODIES = ("link_007", *(n.removesuffix("_joint") for n in GRIPPER_JOINT_NAMES))


def _hand_vertices() -> np.ndarray:
    """(N, 3) m: the mesh vertices of the hand in ``link_007``, jaws closed and fully open."""
    model = mujoco.MjSpec.from_string(scene._urdf_with_compiler()).compile()
    data = mujoco.MjData(model)
    wrist, out = model.body("link_007").id, []
    for opening in (0.0, GRIPPER_OPEN_POS):
        for name in GRIPPER_JOINT_NAMES:
            data.qpos[model.joint(name).qposadr[0]] = opening
        mujoco.mj_kinematics(model, data)
        for geom in range(model.ngeom):
            if model.body(model.geom_bodyid[geom]).name not in HAND_BODIES:
                continue
            mesh = model.geom_dataid[geom]
            first = model.mesh_vertadr[mesh]
            local = model.mesh_vert[first : first + model.mesh_vertnum[mesh]]
            world = local @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]
            out.append((world - data.xpos[wrist]) @ data.xmat[wrist].reshape(3, 3))
    return np.concatenate(out)


def test_the_hand_points_reach_as_far_as_the_meshes_in_every_direction():
    way = np.random.default_rng(0).normal(size=(3, 2000))
    way /= np.linalg.norm(way, axis=0)
    meshes, points = _hand_vertices() @ way, HAND_POINTS_M @ way
    short = meshes.max(0) - points.max(0)
    assert -0.002 < short.min() and short.max() < 0.005


def _action():
    return torch.tensor([[*HOME, 0.05]], dtype=torch.float32)


def _hand_xy(env) -> tuple[np.ndarray, np.ndarray]:
    pos, rot = (v.numpy() for v in env.ik.fk(torch.tensor(HOME, dtype=torch.float64)))
    hand = (pos + (HAND_POINTS_M - env._gc_in_wrist) @ rot.T)[:, :2]
    return hand.min(0), hand.max(0)


def test_a_hand_inside_keep_in_moves_and_one_outside_holds_before_the_row_goes_out():
    env, arm, _ = make_env()
    (x0, y0), (x1, y1) = _hand_xy(env)
    room = [x0 - 0.01, x1 + 0.01, y0 - 0.01, y1 + 0.01]
    env, arm, _ = make_env(rig=RigConfig(keep_in=tuple(room)))
    start = len(arm.pushes)
    env.step(_action())
    assert len(arm.pushes) == start + 1 and arm.holds == 0
    for side, inward in enumerate((0.02, -0.02, 0.02, -0.02)):
        wall = list(room)
        wall[side] += inward
        env, arm, _ = make_env(rig=RigConfig(keep_in=tuple(wall)))
        with pytest.raises(EvalFailure) as err:
            env.step(_action())
        assert err.value.reason == "watchdog_reach"
        assert arm.holds == 1 and len(arm.pushes) == start
