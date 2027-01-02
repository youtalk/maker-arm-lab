"""Heap mode of MjLegoSortEnv and the recorder's heap datasets (design sections 6, 8, 9)."""

import itertools
import json
import math
import random

import h5py
import mujoco
import numpy as np
import pytest
import torch

from maker_arm_lab.core import cameras, desk_boxes, layout, overlay, parts
from maker_arm_lab.core.heap_oracle import STOW_HALF_EXTENTS
from maker_arm_lab.core.layout import sample_run_draw
from maker_arm_lab.mj.context_names import CONTEXT_BOX_NAMES, CONTEXT_DIMS, CONTEXT_TARGET_NAMES
from maker_arm_lab.mj.env import MjLegoSortEnv
from maker_arm_lab.mj.recorder import ShardRecorder
from maker_arm_lab.mj.stress import Stress, draw_look

PARTS = [
    parts.make_part("brick", 2, 4),
    parts.make_part("plate", 1, 2),
    parts.make_part("tile", 1, 1),
    parts.make_part("slope", 1, 2),
    parts.make_part("brick", 1, 1),
    parts.make_part("plate", 2, 2),
]


def _draw(seed: int = 5):
    draw = sample_run_draw(random.Random(seed))
    draw["slot_colors"] = (0, 1, 2, 3)
    return draw


def _hold_action(env) -> torch.Tensor:
    q = env.scene["robot"].data.joint_pos[:, :6].clone().float()
    return torch.cat([q, torch.ones(env.num_envs, 1)], dim=1)


def _can_render() -> bool:
    try:
        model = mujoco.MjModel.from_xml_string("<mujoco><worldbody/></mujoco>")
        mujoco.Renderer(model, 8, 8).close()
        return True
    except Exception:  # noqa: BLE001
        return False


def test_the_recorder_writes_the_heap_datasets(tmp_path):
    rec = ShardRecorder(tmp_path / "s.hdf5", 1, export_all=True, cameras=True, depth=True)
    state = {
        "robot_joint_position": np.zeros(8, np.float32),
        "robot_joint_velocity": np.zeros(8, np.float32),
        "robot_root_pose": np.zeros(7, np.float32),
        "robot_root_velocity": np.zeros(6, np.float32),
        "brick_root_pose": np.zeros((2, 7), np.float32),
        "brick_root_velocity": np.zeros((2, 6), np.float32),
        "bin_layout": np.zeros(5, np.float32),
        "destination_bin": np.array([2], np.int64),
    }
    rec.begin(0, state, parts=["brick_2x4", "tile_1x1"])
    blank = np.zeros((224, 224, 3), np.uint8)
    for _ in range(3):
        rec.pre_step(
            0,
            np.zeros(8),
            np.zeros(7),
            1,
            0,
            blank,
            blank,
            context_camera=np.zeros(6),
            context_privileged=np.zeros(66),
            actor=1,
            depth=np.full((224, 224), 900, np.uint16),
            target_part=0,
            context_box=np.array([0.44, -0.07, 0.0], np.float32),
            context_target=np.arange(7, dtype=np.float32),
        )
        rec.post_step(0, np.zeros(8), False)
    assert rec.end(0, False)
    rec.close()
    with h5py.File(tmp_path / "s.hdf5", "r") as f:
        g = f["data/demo_0"]
        assert g["obs/images/overhead_depth"].shape == (3, 224, 224)
        assert g["obs/images/overhead_depth"].dtype == np.uint16
        assert int(g["obs/images/overhead_depth"][0, 10, 10]) == 900
        assert g["obs/target_part"][:].tolist() == [0, 0, 0]
        assert g["obs/target_part"].dtype == np.int16
        assert g["obs/context_box"].shape == (3, 3)
        assert json.loads(g["obs/context_box"].attrs["names"]) == list(CONTEXT_BOX_NAMES)
        assert g["obs/context_target"].shape == (3, 7)
        assert g["obs/context_target"][1].tolist() == list(range(7))
        assert json.loads(g["obs/context_target"].attrs["names"]) == list(CONTEXT_TARGET_NAMES)
        assert json.loads(g.attrs["parts"]) == ["brick_2x4", "tile_1x1"]
        assert g["initial_state/destination_bin"][:].tolist() == [2]
    assert CONTEXT_DIMS["camera_box"] == 9
    assert CONTEXT_DIMS["camera_box_target"] == 16


@pytest.fixture
def heap():
    e = MjLegoSortEnv(2, _draw(), parts=PARTS, cameras=False, episode_length_s=2.0)
    e.reset(seed=11)
    yield e
    e.close()


def test_a_heap_reset_drops_the_parts_in_reach_at_rest(heap):
    for i in range(2):
        for b in range(6):
            p = heap.scene[f"brick_{b}"].data.root_pos_w[i]
            v = heap.scene[f"brick_{b}"].data.root_lin_vel_w[i]
            # No dish holds them, so a bounce off a neighbor can carry a part a little out.
            assert layout.in_reach(float(p[0]), float(p[1]), heap.bin_layouts[i], -0.03), (i, b, p)
            assert p[2] < 0.05 and v.norm() < 0.05
    assert heap.cfg.num_bricks == 6 and heap.parts == tuple(PARTS)
    assert heap.destination_bins.shape == (2,) and set(heap.destination_bins.tolist()) <= {
        0,
        1,
        2,
        3,
    }
    assert torch.allclose(heap.stow_half_extents, torch.tensor(STOW_HALF_EXTENTS))
    assert heap.target_part.tolist() == [-1, -1]
    assert "overhead_depth" not in heap.obs_buf["images"]  # cameras off


def test_every_dropped_part_starts_in_reach_and_the_drop_uses_the_sides():
    draw = layout.sample_run_draw(random.Random(3))
    draw["slot_colors"] = (0, 1, 2, 3)
    parts_list = parts.sample_parts(random.Random(7), parts.catalog(), 12)
    env = MjLegoSortEnv(1, draw, num_bricks=12, parts=parts_list, cameras=False)
    env.reset(seed=5)
    ys = []
    for b in range(12):
        adr = env.handles.brick_qpos[b]
        x, y = float(env.datas[0].qpos[adr]), float(env.datas[0].qpos[adr + 1])
        assert layout.in_reach(x, y, env.bin_layouts[0], -0.03), (b, x, y)
        ys.append(y)
    # The parts spread over the six-brick zone, past the 0.088 m disc they were dumped on.
    assert max(abs(y) for y in ys) > layout.HEAP_RADIUS
    env.close()


def test_a_second_reset_keeps_the_one_destination_and_redraws_the_colors(heap):
    # MS6 rework section 6: heap mode has one bin, at destination 0, on every reset.
    seen_dest, seen_color = set(), set()
    for seed in range(12, 24):
        heap.reset(seed=seed)
        seen_dest.add(int(heap.destination_bins[0]))
        seen_color.add(tuple(heap.models[0].geom_rgba[heap.handles.brick_geoms[0]].round(2)))
    assert seen_dest == {0} and len(seen_color) > 1
    stud = heap.handles.body_geoms[0][1]
    assert (
        heap.models[0].geom_rgba[stud] == heap.models[0].geom_rgba[heap.handles.brick_geoms[0]]
    ).all()


def test_the_box_context_names_the_destination_bin(heap):
    for i in range(2):
        bl = heap.bin_layouts[i]
        dest = int(heap.destination_bins[i])
        assert heap.context_box[i].tolist() == pytest.approx([bl.bin_x, bl.bin_ys[dest], 0.0])
    e = MjLegoSortEnv(1, _draw(), parts=PARTS[:2], cameras=False, context="camera_box")
    e.reset(seed=1)
    ctx = e.obs_buf["context"].numpy()
    assert ctx.shape == (1, 9)
    assert np.allclose(ctx[0, :6], e.context_camera[0]) and np.allclose(
        ctx[0, 6:], e.context_box[0]
    )
    e.close()


def test_the_target_channel_is_served_after_the_box_and_zeroed_by_a_reset():
    e = MjLegoSortEnv(2, _draw(), parts=PARTS[:2], cameras=False, context="camera_box_target")
    e.reset(seed=1)
    ctx = e.obs_buf["context"].numpy()
    assert ctx.shape == (2, 16)
    assert np.allclose(ctx[0, :9], e.context_camera_box[0]) and not ctx[:, 9:].any()
    # The heap loop writes the row at selection; the rig's stash is copied on the envs it
    # drives (actor None or positive), and never onto a policy-driven env.
    e.context_target[1] = np.arange(7, dtype=np.float32)
    assert e.obs_buf["context"].numpy()[1, 9:].tolist() == list(range(7))
    e.oracle_cycle_brick = torch.tensor([1, 0], dtype=torch.int8)
    e.oracle_cycle_target = torch.full((2, 7), 0.5)
    e._update_target_parts(torch.tensor([1, 0], dtype=torch.int16))
    assert e.context_target[0].tolist() == [0.5] * 7 and int(e.target_part[0]) == 1
    assert e.context_target[1].tolist() == list(range(7))
    # The marker follows the rig's marker id when there is one (the next part through
    # RETREAT); the cycle id stays the accounting id.
    e.oracle_marker_part = torch.tensor([0, 1], dtype=torch.int8)
    e._update_target_parts(torch.tensor([1, 0], dtype=torch.int16))
    assert int(e.target_part[0]) == 0 and int(e.oracle_cycle_brick[0]) == 1
    e.reset(seed=2, env_ids=torch.tensor([0]))
    assert not e.obs_buf["context"].numpy()[0, 9:].any()
    e.close()
    with pytest.raises(ValueError, match="target"):
        MjLegoSortEnv(1, _draw(), num_bricks=2, cameras=False, context="camera_box_target")


def test_a_takeover_with_a_marked_part_and_no_grasp_keeps_the_loops_row():
    e = MjLegoSortEnv(2, _draw(), parts=PARTS[:2], cameras=False, context="camera_box_target")
    e.reset(seed=1)
    loop_row = np.arange(1, 8, dtype=np.float32)
    e.context_target[:] = loop_row
    e.oracle_cycle_brick = torch.tensor([1, 1], dtype=torch.int8)
    e.oracle_marker_part = torch.tensor([1, -1], dtype=torch.int8)
    e.oracle_cycle_target = torch.zeros((2, 7))  # a resumed LIFT: a part, no grasp yet
    e._update_target_parts(torch.tensor([1, 1], dtype=torch.int16))
    assert e.context_target[0].tolist() == loop_row.tolist() and int(e.target_part[0]) == 1
    assert not e.context_target[1].any()  # no marked part: the zero row is the rig's
    e.oracle_cycle_target[0] = 0.5  # REOPEN's regrasp: the rig's row is copied again
    e._update_target_parts(torch.tensor([1, 1], dtype=torch.int16))
    assert e.context_target[0].tolist() == [0.5] * 7
    e.oracle_cycle_target[0] = 0.0  # the teacher's own batch (actor None) copies zeros
    e._update_target_parts(None)
    assert not e.context_target[0].any()
    e.close()


def test_the_privileged_channel_is_refused_on_a_heap():
    with pytest.raises(ValueError, match="privileged"):
        MjLegoSortEnv(1, _draw(), parts=PARTS, cameras=False, context="privileged")


def test_success_grades_every_part_against_the_destination(heap):
    i = 0
    dest = int(heap.destination_bins[i])
    centers = layout.bin_interior_centers(heap.bin_layouts[i])
    h, d = heap.handles, heap.datas[i]
    for b, adr in enumerate(h.brick_qpos):
        z = -layout.BIN_INTERIOR[2] / 2 + 0.006 + 0.012 * b
        d.qpos[adr : adr + 3] = centers[dest].numpy() + np.array([0.0, 0.0, z])
        d.qpos[adr + 3 : adr + 7] = (1.0, 0.0, 0.0, 0.0)
        d.qvel[h.brick_dof[b] : h.brick_dof[b] + 6] = 0.0
    mujoco.mj_forward(heap.models[i], d)
    mujoco.mj_step(heap.models[i], d, nstep=120)
    heap._refresh([i], images=False)
    _, _, terminated, _, _ = heap.step(_hold_action(heap))
    assert bool(terminated[0]) and not bool(terminated[1])


def test_the_legacy_env_has_no_heap_members():
    e = MjLegoSortEnv(1, _draw(), num_bricks=2, cameras=False)
    assert e.parts is None
    assert not hasattr(e, "destination_bins") and not hasattr(e, "target_part")
    e.close()


@pytest.mark.skipif(not _can_render(), reason="no MuJoCo GL context on this host")
def test_the_marker_lands_on_the_targets_projection_and_depth_is_rendered():
    e = MjLegoSortEnv(1, _draw(), parts=PARTS[:3], cameras=True, episode_length_s=1.0)
    e.reset(seed=3)
    before = e.obs_buf["images"]["overhead_rgb"][0].numpy().copy()
    e.target_part[0] = 1
    e.stamp_markers()
    d, h, c = e.datas[0], e.handles, e._cam_overhead
    u, v = overlay.project_point(
        d.cam_xpos[c],
        d.cam_xmat[c],
        float(e.models[0].cam_fovy[c]),
        224,
        224,
        d.xpos[h.brick_bodies[1]],
    )
    image = e.obs_buf["images"]["overhead_rgb"][0].numpy()
    assert tuple(image[round(v), round(u)]) == (255, 255, 255)
    assert (image != before).any()
    depth = e.obs_buf["images"]["overhead_depth"][0].numpy()
    assert depth.dtype == np.uint16 and depth.shape == (224, 224)
    # The arm's home pose intrudes into the overhead frame at about 268mm (measured across
    # seeds 0-9), so the lower bound guards against a units error, not against the arm being
    # in view. A depth image in centimetres would read about 27 here, and one in metres would
    # collapse onto the hole sentinel (0); 200 still catches both.
    assert depth.max() > 500 and depth[depth > 0].min() > 200
    e.close()


def test_a_marker_point_is_nan_until_set_and_again_after_its_envs_reset():
    e = MjLegoSortEnv(2, _draw(), parts=PARTS[:3], cameras=False, episode_length_s=1.0)
    assert e.marker_points.shape == (2, 3) and e.marker_points.isnan().all()
    e.reset(seed=3)
    e.marker_points[:] = torch.tensor([0.2, 0.0, 0.01])
    e.reset(env_ids=torch.tensor([1]))
    assert e.marker_points[0].isfinite().all() and e.marker_points[1].isnan().all()
    e.close()


@pytest.mark.skipif(not _can_render(), reason="no MuJoCo GL context on this host")
def test_a_finite_marker_point_is_stamped_instead_of_the_live_part():
    e = MjLegoSortEnv(1, _draw(), parts=PARTS[:3], cameras=True, episode_length_s=1.0)
    e.reset(seed=3)
    before = e.obs_buf["images"]["overhead_rgb"][0].numpy().copy()
    d, h, c = e.datas[0], e.handles, e._cam_overhead

    def pixel(point):
        u, v = overlay.project_point(
            d.cam_xpos[c], d.cam_xmat[c], float(e.models[0].cam_fovy[c]), 224, 224, point
        )
        return round(v), round(u)

    live = d.xpos[h.brick_bodies[1]].copy()
    frozen = live + np.array([0.06, 0.0, 0.0])
    e.target_part[0] = 1
    e.marker_points[0] = torch.from_numpy(frozen)
    e.stamp_markers()
    image = e.obs_buf["images"]["overhead_rgb"][0].numpy()
    ring = overlay.MARKER_RADIUS_PX + overlay.MARKER_RING_PX
    assert np.hypot(*np.subtract(pixel(frozen), pixel(live))) > 2 * ring
    assert tuple(image[pixel(frozen)]) == (255, 255, 255)
    assert (image[pixel(live)] == before[pixel(live)]).all()
    e.close()


@pytest.mark.skipif(not _can_render(), reason="no MuJoCo GL context on this host")
def test_a_heap_shard_carries_the_new_datasets(tmp_path):
    e = MjLegoSortEnv(
        1,
        _draw(),
        parts=PARTS[:2],
        cameras=True,
        episode_length_s=1.0,
        export_dir=tmp_path,
        export_all=True,
    )
    e.reset(seed=3)
    e.oracle_cycle_phase = torch.tensor([1], dtype=torch.int8)
    e.oracle_cycle_brick = torch.tensor([1], dtype=torch.int8)
    action = _hold_action(e)
    for _ in range(30):
        e.step(action)
    assert int(e.target_part[0]) == 1
    assert e.recorder_manager.exported_episode_count == 1  # time out, exported by export_all
    e.close()
    with h5py.File(tmp_path / "shard.hdf5", "r") as f:
        g = f["data/demo_0"]
        assert g["obs/images/overhead_depth"].shape == (30, 224, 224)
        assert g["obs/images/overhead_depth"].dtype == np.uint16
        assert g["obs/target_part"][:].tolist() == [1] * 30
        assert g["obs/context_box"].shape == (30, 3)
        assert json.loads(g.attrs["parts"]) == ["brick_2x4", "plate_1x2"]
        assert g["initial_state/destination_bin"].shape == (1,)
        assert g["obs/images/overhead_rgb"][5].max() == 255  # the marker is in the frame


def test_heap_mode_builds_one_bin_and_grades_against_it():
    draw = layout.sample_run_draw(random.Random(4))
    draw["slot_colors"] = (0, 1, 2, 3)
    parts_list = parts.sample_parts(random.Random(9), parts.catalog(), 3)
    env = MjLegoSortEnv(1, draw, num_bricks=3, parts=parts_list, cameras=False)
    env.reset(seed=2)
    assert int(env.destination_bins[0]) == 0
    assert env.bin_layouts[0].bin_ys == (0.0, 0.0, 0.0, 0.0)
    names = [
        mujoco.mj_id2name(env.models[0], mujoco.mjtObj.mjOBJ_GEOM, g)
        for g in range(env.models[0].ngeom)
    ]
    assert sum(1 for n in names if n and n.startswith("heap_bin_")) == 5
    assert not any(n and n.startswith("bin_") for n in names)
    env.close()


def test_a_tray_env_builds_the_walls_and_drops_every_part_inside_them():
    """MS7a design, the tray: a 50-part held-out heap settles inside the four walls."""
    draw = layout.sample_run_draw(random.Random(4))
    draw["slot_colors"] = (0, 1, 2, 3)
    _, heldout = parts.split(parts.catalog(), 20260915)
    parts_list = parts.sample_parts(random.Random(9), heldout, 50)
    env = MjLegoSortEnv(1, draw, num_bricks=50, parts=parts_list, cameras=False, tray=True)
    env.reset(seed=2)
    names = {
        mujoco.mj_id2name(env.models[0], mujoco.mjtObj.mjOBJ_GEOM, g)
        for g in range(env.models[0].ngeom)
    }
    assert {name for name, _, _ in layout.tray_static_boxes()} <= names
    (x0, x1), (y0, y1) = layout.tray_bounds()
    for b in range(50):
        x, y, z = env.scene[f"brick_{b}"].data.root_pos_w[0].tolist()
        assert x0 <= x <= x1 and y0 <= y <= y1 and z < layout.TRAY_WALL_HEIGHT * 3, (b, x, y, z)
        assert env.scene[f"brick_{b}"].data.root_lin_vel_w[0].norm() < 0.05
    env.close()


def test_the_tray_is_off_by_default_and_needs_a_heap():
    draw = layout.sample_run_draw(random.Random(4))
    draw["slot_colors"] = (0, 1, 2, 3)
    env = MjLegoSortEnv(1, draw, num_bricks=2, parts=PARTS[:2], cameras=False)
    names = {
        mujoco.mj_id2name(env.models[0], mujoco.mjtObj.mjOBJ_GEOM, g)
        for g in range(env.models[0].ngeom)
    }
    assert env.tray is False and not any(n and n.startswith("tray_") for n in names)
    env.close()
    with pytest.raises(ValueError, match="tray"):
        MjLegoSortEnv(1, draw, cameras=False, tray=True)


def test_a_leaning_tray_builds_tilted_walls_and_keeps_the_heap_inside():
    draw = layout.sample_run_draw(random.Random(4))
    draw["slot_colors"] = (0, 1, 2, 3)
    _, heldout = parts.split(parts.catalog(), 20260915)
    parts_list = parts.sample_parts(random.Random(9), heldout, 30)
    env = MjLegoSortEnv(
        1, draw, num_bricks=30, parts=parts_list, cameras=False, tray=True, tray_lean_deg=45.0
    )
    env.reset(seed=2)
    m = env.models[0]
    quat = m.geom_quat[m.geom("tray_wall_left").id]
    assert abs(quat[0]) < 0.99  # tilted, not the identity
    (x0, x1), (y0, y1) = layout.tray_bounds()
    grow = layout.TRAY_WALL_HEIGHT  # tan 45
    for b in range(30):
        x, y, _ = env.scene[f"brick_{b}"].data.root_pos_w[0].tolist()
        assert x0 - grow <= x <= x1 + grow and y0 - grow <= y <= y1 + grow, (b, x, y)
    env.close()
    with pytest.raises(ValueError, match="tray_lean_deg"):
        MjLegoSortEnv(1, draw, num_bricks=2, parts=PARTS[:2], cameras=False, tray_lean_deg=30.0)


@pytest.mark.skipif(not _can_render(), reason="no MuJoCo GL context on this host")
def test_the_narrow_view_looks_at_its_point_and_changes_no_later_frame_or_draw():
    """MS7f design section 6.3, view 1: the overhead camera turns onto the point at the narrow
    angle from where it stands, and a twin env that never took the view renders and draws the
    same afterwards."""

    def make():
        e = MjLegoSortEnv(
            1, _draw(), parts=PARTS[:3], cameras=True, frame_jitter=True, episode_length_s=1.0
        )
        e.reset(seed=3)
        return e

    a, b = make(), make()
    c, r = a._cam_overhead, a.renderers[0]
    point = a.datas[0].xpos[a.handles.brick_bodies[1]].copy()
    eye = a.datas[0].cam_xpos[c].copy()
    seen, real = [], r.update_scene

    def spy(d, camera):
        seen.append((d.cam_xpos[c].copy(), d.cam_xmat[c].reshape(3, 3).copy()))
        seen.append(float(a.models[0].cam_fovy[c]))
        return real(d, camera=camera)

    r.update_scene = spy
    frame = a.narrow_overhead(0, point)
    r.update_scene = real
    (at, rot), fovy = seen
    want = (point - at) / np.linalg.norm(point - at)
    assert np.allclose(at, eye) and np.allclose(-rot[:, 2], want, atol=1e-9)
    assert fovy == cameras.NARROW_FOV_DEG
    assert frame.shape == (224, 224, 3) and frame.dtype == np.uint8
    assert (frame != a.obs_buf["images"]["overhead_rgb"][0].numpy()).any()
    for _ in range(3):
        a.step(_hold_action(a))
        b.step(_hold_action(b))
        for key in ("wrist_rgb", "overhead_rgb", "overhead_depth"):
            assert torch.equal(a.obs_buf["images"][key], b.obs_buf["images"][key]), key
    assert a._rng.getstate() == b._rng.getstate()
    assert a._np_rng.bit_generator.state == b._np_rng.bit_generator.state
    a.close()
    b.close()


@pytest.mark.parametrize("deep", [False, True])
def test_a_sparse_reset_leaves_ten_upright_parts_apart_in_the_tray(deep):
    draw = layout.sample_run_draw(random.Random(4))
    draw["slot_colors"] = (0, 1, 2, 3)
    ten = parts.sample_parts(random.Random(0), parts.split(parts.catalog(), 20260915)[0], 10)
    ten[-1] = parts.make_part("slope", 1, 2)  # a hull that is not centred on its box
    env = MjLegoSortEnv(
        1,
        draw,
        num_bricks=10,
        parts=ten,
        cameras=False,
        tray=True,
        deep_tray=deep,
        stress=Stress(sparse_gap=0.035),
    )
    env.reset(seed=4)
    xy = []
    for b in range(10):
        data = env.scene[f"brick_{b}"].data
        xy.append(data.root_pos_w[0, :2])
        assert env._in_tray(data.root_pos_w[0].tolist())
        assert data.root_pos_w[0, 2] > 0.003, b  # nothing sank through the floor
        _, x, y, _ = data.root_quat_w[0].tolist()
        assert 1.0 - 2.0 * (x * x + y * y) > math.cos(math.radians(10.0)), b
    for a, b in itertools.combinations(xy, 2):
        assert float((a - b).norm()) >= 0.035 - 0.003
    env.close()


def _sparse(**knobs):
    ten = [parts.make_part("brick", 2, 4)] * 8 + [parts.make_part("slope", 1, 2)] * 2
    env = MjLegoSortEnv(
        1,
        _draw(),
        num_bricks=10,
        parts=ten,
        cameras=False,
        tray=True,
        stress=Stress(sparse_gap=0.035, **knobs),
    )
    env.reset(seed=4)
    up = [env.scene[f"brick_{b}"].data.root_quat_w[0].tolist() for b in range(10)]
    up = np.array([1.0 - 2.0 * (x * x + y * y) for _, x, y, _ in up])
    return env, up, env.models[0].geom_rgba.copy()


def test_sparse_bricks_lie_on_their_top_or_their_side_when_asked():
    env, up, _ = _sparse(sparse_turned=1.0)
    lies = np.round(up).astype(int)
    assert np.abs(up - lies).max() < 0.02  # each lies flat on one of its faces
    assert set(lies[:8]) == {-1, 0} and set(lies[8:]) == {1}  # a slope never turns
    half = {-1: 0.0096 / 2, 0: 0.0158 / 2}
    for b in range(8):
        z = float(env.scene[f"brick_{b}"].data.root_pos_w[0, 2])
        assert z == pytest.approx(half[lies[b]], abs=0.001)
    env.close()


@pytest.fixture
def area(monkeypatch):
    """Put back after the test what ``use_wide_area`` and ``use_flat_tray`` set."""
    for name in ("TRAY_CENTER", "TRAY_INTERIOR", "TRAY_WALL_HEIGHT", "X_LIMIT_MARGIN"):
        monkeypatch.setattr(layout, name, getattr(layout, name))
    for name in ("SCATTER_MAX_RADIUS", "REACH_WEDGE_RADIUS"):
        monkeypatch.setattr(layout, name, getattr(layout, name))
    for name in ("BAND_X", "BAND_Y", "MAX_YAW", "INTERIOR_MANY"):
        name = f"DESK_BOX_{name}"
        monkeypatch.setattr(desk_boxes, name, getattr(desk_boxes, name))


def _beyond_the_tray(env, old, band) -> int:
    """How many of the bricks of three scenes lie outside the floor ``old``. Each is in reach."""
    (x0, x1), (y0, y1) = old
    beyond = 0
    for seed in range(3):
        env.reset(seed=seed)
        for b in range(10):
            x, y, z = env.scene[f"brick_{b}"].data.root_pos_w[0].tolist()
            assert math.hypot(x, y) <= layout.WIDE_MAX_RADIUS + 0.001
            assert layout.in_tray((x, y, z)) and layout.in_reach(
                x, y, layout.DEFAULT_BIN_LAYOUT, -0.001
            )
            beyond += not (x0 <= x <= x1 and y0 <= y <= y1)
        for _, y, _ in env.desk_box_poses[0]:
            assert band[0] <= abs(y) <= band[1]
    return beyond


def test_the_wide_area_lays_the_bricks_beyond_the_trays_floor(area):
    old = layout.tray_bounds()
    desk_boxes.use_wide_area()
    assert np.allclose(layout.tray_bounds(), layout.WIDE_AREA)
    env = MjLegoSortEnv(
        1,
        _draw(),
        num_bricks=10,
        parts=[parts.make_part("brick", 2, 4)] * 10,
        cameras=False,
        desk_boxes=4,
        stress=Stress(sparse_gap=0.035, wide_area=True),
    )
    assert _beyond_the_tray(env, old, desk_boxes.WIDE_BAND_Y) >= 8
    env.close()


def test_the_flat_tray_is_larger_and_lower_and_takes_a_colour_an_episode(area):
    old = layout.tray_bounds()
    desk_boxes.use_flat_tray()
    assert np.allclose(layout.tray_bounds(), layout.FLAT_TRAY)
    env = MjLegoSortEnv(
        1,
        _draw(),
        num_bricks=10,
        parts=[parts.make_part("brick", 2, 4)] * 10,
        cameras=False,
        desk_boxes=4,
        tray=True,
        tray_lean_deg=layout.FLAT_TRAY_LEAN_DEG,
        stress=Stress(sparse_gap=0.035, flat_tray=True),
    )
    assert _beyond_the_tray(env, old, desk_boxes.FLAT_TRAY_BAND_Y) >= 4
    model = env.models[0]
    walls = [model.geom(f"tray_wall_{side}") for side in layout.TRAY_WALL_OUTWARD_DEG]
    rim = max(float(g.pos[2]) for g in walls)
    assert rim < layout.FLAT_TRAY_WALL_HEIGHT < env.desk_box_sizes[0][0][2]
    floor = model.geom("tray_floor")
    assert not floor.contype[0] and not floor.conaffinity[0]  # the desk carries the parts
    colours = []
    for seed in range(4):
        env.reset(seed=seed)
        colours.append(tuple(floor.rgba[:3]))
        assert all(tuple(g.rgba[:3]) == colours[-1] for g in walls)
    assert len(set(colours)) == 4
    env.close()


def test_the_looks_draw_any_colour_and_a_shaded_hollow_over_the_same_scene():
    (plain, _, four), (env, _, wide) = _sparse(), _sparse(part_looks=True)
    assert np.array_equal(plain.datas[0].qpos, env.datas[0].qpos)
    names = [env.models[0].geom(g).name for g in range(env.models[0].ngeom)]
    assert not any("_under_" in plain.models[0].geom(g).name for g in range(len(four)))
    under = [n for n in names if n.startswith("brick_0_under_")]
    assert len(under) == 1 + 2 * 3 and not any(n.startswith("brick_9_under_") for n in names)
    shades = []
    for b in range(8):
        body, hollow = (wide[names.index(f"brick_{b}_{n}")] for n in ("geom", "under_hollow"))
        shade = hollow[:3] / body[:3]
        np.testing.assert_allclose(shade, shade[0], rtol=1e-5)
        np.testing.assert_allclose(wide[names.index(f"brick_{b}_under_1_tube")], body)
        np.testing.assert_allclose(wide[names.index(f"brick_{b}_under_1_hole")], hollow)
        shades.append(float(shade[0]))
    assert 0.3 <= min(shades) < max(shades) <= 0.8  # a draw for each part
    bodies = np.array([wide[names.index(f"brick_{b}_geom")] for b in range(10)])
    known = np.array(list(layout.BRICK_RGBA.values()))
    assert np.abs(bodies[:, None] - known[None]).max(-1).min() > 0.0
    for g, name in enumerate(names):
        if "_under_" in name:
            assert env.models[0].geom_contype[g] == env.models[0].geom_conaffinity[g] == 0
    np.testing.assert_array_equal(plain.models[0].body_mass, env.models[0].body_mass)
    plain.close()
    env.close()


def test_the_looks_have_white_and_clear_parts():
    rng = random.Random(0)
    looks = np.array([draw_look(rng) for _ in range(2000)])
    assert looks.min() >= 0.0 and looks.max() <= 1.0
    clear = looks[:, 3] < 1.0
    white = ~clear & (np.ptp(looks[:, :3], axis=1) <= 0.12 * looks[:, :3].max(1) + 1e-9)
    assert clear.mean() == pytest.approx(0.15, abs=0.03)
    assert white.mean() == pytest.approx(0.20, abs=0.04)


def test_a_desk_drop_lifts_the_arm_over_the_same_heap():
    def build(drop):
        e = MjLegoSortEnv(1, _draw(), parts=PARTS[:3], cameras=False, stress=Stress(desk_drop=drop))
        e.reset(seed=3)
        return e

    level, low = build(0.0), build(0.04)
    tool = level.handles.tool_body
    lift = low.datas[0].xpos[tool] - level.datas[0].xpos[tool]
    np.testing.assert_allclose(lift, (0.0, 0.0, 0.04), atol=1e-9)
    for b in range(3):
        name = f"brick_{b}"
        assert torch.equal(low.scene[name].data.root_pos_w, level.scene[name].data.root_pos_w)
    np.testing.assert_array_equal(low.context_camera, level.context_camera)  # the base frame's
    row = np.arange(1.0, 8.0, dtype=np.float32)
    assert level.served_rows(row) is row and not low.served_rows(np.zeros(7)).any()
    np.testing.assert_allclose(low.served_rows(row) - row, (0, 0, -0.04, 0, 0, 0, 0), atol=1e-6)
    level.close()
    low.close()
    with pytest.raises(ValueError, match="desk_drop needs parts"):
        MjLegoSortEnv(1, _draw(), cameras=False, stress=Stress(desk_drop=0.04))
