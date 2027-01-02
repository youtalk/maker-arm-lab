"""MS5 design section 4.2: the perception worker's geometry, numpy and the stdlib only."""

import ast
import math
import random
import sys

import mujoco
import numpy as np
import pytest

from helpers import ROOT, load_script
from maker_arm_lab.core import cameras, parts, perception
from maker_arm_lab.core.layout import sample_run_draw
from maker_arm_lab.core.quat import quat_mul
from maker_arm_lab.mj.env import MjLegoSortEnv
from maker_arm_lab.mj.stress import Stress
from maker_arm_lab.real.camera_model import Pinhole, quat_matrix
from maker_arm_lab.real.rig import PART_SIZE_TOL_M

RULES = ROOT / "perception_stack" / "rules.py"
rules = load_script(RULES)
proto = load_script(ROOT / "perception_stack" / "perception_protocol.py")

CAM = Pinhole(640, 480, 415.7, 415.7, 320.0, 240.0)
K = (CAM.fx, 0.0, CAM.cx, 0.0, CAM.fy, CAM.cy, 0.0, 0.0, 1.0)
POS = np.array([0.20, 0.0, 0.80])
ROT = quat_matrix(cameras.OVERHEAD_CAM_ROT)


def rotated_rect_points(length, width, yaw, centre=(0.0, 0.0), n=15):
    a = np.linspace(-0.5, 0.5, n)
    gx, gy = np.meshgrid(a * length, a * width)
    c, s = math.cos(yaw), math.sin(yaw)
    return np.stack([gx.ravel() * c - gy.ravel() * s, gx.ravel() * s + gy.ravel() * c], 1) + centre


def scene(objects, base_mm=800):
    """A planar depth of a desk at z = 0 with flat-topped ``objects`` (height, (cx, cy, yaw,
    length, width)) applied in order, seen from POS looking down."""
    depth = np.full((480, 640), base_mm, np.uint16)
    ray = rules.deproject(np.full((480, 640), 1000, np.uint16), K, ROT, POS)[..., :2] - POS[:2]
    for height, (cx, cy, yaw, length, width) in objects:
        d = 0.8 - height
        dx, dy = POS[0] + ray[..., 0] * d - cx, POS[1] + ray[..., 1] * d - cy
        c, s = math.cos(yaw), math.sin(yaw)
        hit = (np.abs(dx * c + dy * s) <= length / 2) & (np.abs(dy * c - dx * s) <= width / 2)
        depth[hit] = round(d * 1000)
    return depth


def test_the_classes_are_the_protocols():
    assert rules.PART_CLASSES == proto.PART_CLASSES


def test_the_mask_footprint_limits_are_the_largest_and_the_narrowest_base_class_part():
    base = [p for p in parts._replayable() if parts.part_class(p) in parts.BASE_CLASSES]
    longest = max(max(p.size[:2]) for p in base)
    widest = max(min(p.size[:2]) for p in base)
    assert rules.PART_MAX_FOOTPRINT_M == pytest.approx((longest, widest))
    assert rules.PART_MIN_SIDE_M == pytest.approx(min(min(p.size[:2]) for p in base))
    assert all(rules.is_part((max(p.size[:2]), min(p.size[:2]), 0.0096)) for p in base)
    assert not rules.is_part((0.0048, 0.0048, 0.0096))  # a stud
    assert not rules.is_part((0.12, 0.02, 0.0096)) and not rules.is_part((0.08, 0.05, 0.0096))


def test_deprojecting_a_flat_desk_gives_z_zero():
    depth = scene([])
    depth[10, 10] = 0
    world = rules.deproject(depth, K, ROT, POS)
    assert world.shape == (480, 640, 3) and world.dtype == np.float32
    assert np.isnan(world[10, 10]).all()
    z = np.delete(world[..., 2].ravel(), 10 * 640 + 10)
    assert np.abs(z).max() < 1e-4
    # the principal pixel looks straight down at the camera's xy
    assert world[240, 320, :2] == pytest.approx(POS[:2], abs=0.002)
    # project is deproject's inverse, in the lab's half-pixel convention
    pix = rules.project(world[100:102, 200, :].astype(float), K, ROT, POS)
    assert pix == pytest.approx(np.array([[200.5, 100.5], [200.5, 101.5]]), abs=0.01)


def test_one_blob_per_part_and_none_for_the_floor():
    objects = [(0.0096, (0.15, -0.03, 0.3, 0.032, 0.016)), (0.0096, (0.25, 0.04, 0, 0.016, 0.016))]
    world = rules.deproject(scene(objects), K, ROT, POS)
    region = (0.05, 0.35, -0.1, 0.1)
    assert len(rules.blobs_above(world, 0.0, region, 0.003, 3)) == 2
    assert len(rules.blobs_above(world, 0.0, (0.05, 0.2, -0.1, 0.0), 0.003, 3)) == 1  # it clips
    assert rules.blobs_above(rules.deproject(scene([]), K, ROT, POS), 0.0, region, 0.003, 3) == []


@pytest.mark.parametrize("yaw", [0.0, 0.4, math.pi / 4])
def test_every_place_of_the_smallest_part_gets_a_prompt(yaw):
    region = (0.13, 0.26, -0.09, 0.09)
    points = rules.floor_prompts(region, 0.0048)
    assert (points[:, 2] == 0.0048).all()
    assert (points[:, :2] > [region[0], region[2]]).all()
    assert (points[:, :2] < [region[1], region[3]]).all()
    # where the phone sees any of a 1x1: its top at the height of the prompts, and its near side
    rot, pos = phone_view()
    for x, y in np.random.default_rng(0).uniform((0.14, -0.08), (0.25, 0.08), (40, 2)):
        seen = outline(rot, pos, (x, y, yaw), (0.0078, 0.0078, 0.0096), cam=PHONE_CAM)
        px = np.floor(rules.project(points, PHONE_CAM.matrix().ravel(), rot, pos)).astype(int)
        assert set(map(tuple, px[:, ::-1])) & set(map(tuple, seen))


def test_the_rectangle_of_a_turned_1x4_gives_its_yaw_and_extents():
    cx, cy, yaw, length, width = rules.min_area_rect(rotated_rect_points(0.032, 0.008, 0.6))
    assert yaw == pytest.approx(0.6, abs=0.02) and length == pytest.approx(0.032, abs=0.001)
    assert width == pytest.approx(0.008, abs=0.001) and (cx, cy) == pytest.approx((0, 0), abs=1e-6)


@pytest.mark.parametrize("yaw", [-1.4, -0.2, 0.0, 1.2, math.pi / 2])
def test_the_yaw_stays_in_the_half_open_range(yaw):
    out = rules.min_area_rect(rotated_rect_points(0.032, 0.008, yaw, (0.1, 0.2)))[2]
    assert -math.pi / 2 < out <= math.pi / 2
    assert math.sin(out - yaw) == pytest.approx(0.0, abs=0.02)


def mask_of(truth):
    """The (n, 2) (row, col) pixels that see the flat top (cx, cy, yaw, length, width) of a brick."""
    return np.argwhere(scene([(rules.BRICK_HEIGHT_M, truth)]) != 800)


@pytest.mark.parametrize(("width", "cls"), [(0.008, "narrow"), (0.016, "wide")])
def test_a_detection_carries_pose_size_and_class(width, cls):
    d = rules.part_detection(mask_of((0.2, 0.05, 0.6, 0.032, width)), K, ROT, POS, 0.0)
    assert d["quat"] == pytest.approx([math.cos(0.3), 0, 0, math.sin(0.3)], abs=0.02)
    assert d["size"] == pytest.approx([0.032, width, rules.BRICK_HEIGHT_M], abs=0.0025)
    assert d["centre"] == pytest.approx([0.2, 0.05, rules.BRICK_HEIGHT_M / 2], abs=0.001)
    assert d["cls"] == cls


WRIST_CAM = Pinhole(640, 480, 304.0, 304.0, 320.0, 240.0)
WRIST_K = WRIST_CAM.matrix().ravel().tolist()
PHONE_CAM = Pinhole(1920, 1440, 1397.0, 1397.0, 960.0, 720.0)
BRICK = (0.0318, 0.0158, 0.0096)


def wrist_view(at, height=0.15, tilt=0.35, turn=0.0):
    """(rot, pos) of a camera ``height`` over the desk that looks at the desk point ``at``, ``tilt``
    off straight down, from the side ``turn`` of it."""
    c, s = math.cos(tilt), math.sin(tilt)
    ahead = np.array([-s * math.cos(turn), -s * math.sin(turn), -c])
    right = np.array([-math.sin(turn), math.cos(turn), 0.0])
    pos = np.array([*at, 0.0]) - ahead * (height / c)
    return np.column_stack([right, np.cross(ahead, right), ahead]), pos


def outline(rot, pos, part, size=BRICK, foot=0.0, cam=WRIST_CAM):
    """The (n, 2) (row, col) pixels in which ``cam`` sees the box ``part`` (cx, cy, yaw)."""
    cx, cy, yaw = part
    c, s = math.cos(yaw), math.sin(yaw)
    box = [(a, b, z) for a in (-0.5, 0.5) for b in (-0.5, 0.5) for z in (-0.5, 0.5)]
    corners = [
        (cx + c * a - s * b, cy + s * a + c * b, foot + size[2] / 2 + z)
        for a, b, z in np.array(box) * size
    ]
    hull = rules._hull(rules.project(np.array(corners), cam.matrix().ravel(), rot, pos))
    v, u = np.mgrid[0 : cam.height, 0 : cam.width] + 0.5
    inside = np.ones(u.shape, bool)
    for a, b in zip(hull, np.roll(hull, -1, axis=0), strict=True):
        inside &= (b[0] - a[0]) * (v - a[1]) - (b[1] - a[1]) * (u - a[0]) >= 0
    return np.argwhere(inside)


PHONE_POS = np.array([0.65, 0.0, 0.95])


def phone_view():
    """(rot, pos) of the phone on its tripod, looking back at the desk 0.15 m ahead of the base."""
    ahead = np.array([0.15, 0.0, 0.0]) - PHONE_POS
    ahead /= np.linalg.norm(ahead)
    right = np.array([0.0, 1.0, 0.0])
    return np.column_stack([right, np.cross(ahead, right), ahead]), PHONE_POS


@pytest.mark.parametrize("yaw", [-1.2, -0.4, 0.0, 0.8, 1.5])
def test_a_part_seen_from_the_side_keeps_its_size_and_place(yaw):
    """The phone sees the brick's near sides too: 5 mm of them at its 28 degrees off vertical."""
    rot, pos = phone_view()
    pixels = outline(rot, pos, (0.20, 0.03, yaw), cam=PHONE_CAM)
    d = rules.part_detection(pixels, PHONE_CAM.matrix().ravel(), rot, pos, 0.0)
    assert d["size"] == pytest.approx(BRICK, abs=0.002)
    assert d["centre"][:2] == pytest.approx([0.20, 0.03], abs=0.001)
    assert d["cls"] == "wide" and rules.is_part(d["size"])


def test_the_near_face_of_a_brick_alone_is_no_part():
    rot, pos = phone_view()
    k = PHONE_CAM.matrix().ravel()
    whole = outline(rot, pos, (0.20, 0.0, math.pi / 2), cam=PHONE_CAM)
    x = rules._plane_xy(whole[:, 1] + 0.5, whole[:, 0] + 0.5, k, rot, pos, BRICK[2])[:, 0]
    face = whole[x > 0.20 + BRICK[1] / 2]  # past the top's near edge
    assert len(face) > 100
    assert not rules.is_part(rules.part_detection(face, k, rot, pos, 0.0)["size"])


STAND_CAM = Pinhole(1920, 1080, 685.3, 685.6, 945.9, 563.7)  # the kit's stand at the arm's right
STAND_POS = np.array([0.289, -0.578, 0.574])
DESK_Z = -0.0437
BOX_IN, WALL = (0.075, 0.075, 0.075), 0.0015
BOX_OUT = (0.078, 0.078, 0.075)
BOXES = [(0.07, 0.185, 0.0), (0.07, -0.185, 0.05), (0.19, 0.185, 0.6), (0.21, -0.22, -0.4)]


def stand_view():
    """(rot, pos) of the camera on its stand, 44 degrees off straight down, along the desk (+y)."""
    c, s = math.cos(math.radians(44.2)), math.sin(math.radians(44.2))
    ahead, right = np.array([0.0, s, -c]), np.array([1.0, 0.0, 0.0])
    return np.column_stack([right, np.cross(ahead, right), ahead]), STAND_POS


def stand_mask(*boxes, size=BOX_OUT):
    """The pixels in which the camera on its stand sees the ``boxes`` as one mask."""
    rot, pos = stand_view()
    views = [outline(rot, pos, b, size=size, foot=DESK_Z, cam=STAND_CAM) for b in boxes]
    return np.unique(np.concatenate(views), axis=0)


def stand_box(pixels, interior=BOX_IN, wall_m=WALL):
    rot, pos = stand_view()
    k = STAND_CAM.matrix().ravel()
    return rules.box_from_mask(pixels, k, rot, pos, DESK_Z, interior, wall_m)


@pytest.mark.parametrize("box", BOXES)
def test_a_whole_box_is_centred_on_its_walls_not_on_its_parallax(box):
    """The mask holds the walls that the camera sees from the side: up to 78 mm of them."""
    misfit, found = stand_box(stand_mask(box))
    assert misfit < 0.003 and math.dist(found[:2], box[:2]) < 0.003
    assert abs(math.degrees(math.remainder(found[2] - box[2], math.pi / 2))) < 2


def test_a_mask_that_is_no_whole_box_is_none():
    near, far = BOXES[1], (0.19, -0.185, 0.0)
    whole = stand_mask(near)
    assert stand_box(stand_mask(near, far)) is None  # two boxes in one mask
    for axis in (0, 1):  # a box of which something hides a half
        middle = np.median(whole[:, axis])
        assert stand_box(whole[whole[:, axis] < middle]) is None
        assert stand_box(whole[whole[:, axis] > middle]) is None
    assert stand_box(stand_mask(near, size=(0.032, 0.016, 0.0096))) is None  # a brick
    assert stand_box(np.zeros((0, 2), int)) is None
    assert stand_box(whole, wall_m=0.02) is None  # the rig's walls set the size


def silhouette(rot, pos, part, size=BRICK):
    """The (H, W) mask of an upright part on the desk in the stand camera's picture."""
    pixels = outline(rot, pos, part, size=size, cam=STAND_CAM)
    mask = np.zeros((STAND_CAM.height, STAND_CAM.width), bool)
    mask[pixels[:, 0], pixels[:, 1]] = True
    return mask


@pytest.mark.parametrize("yaw", [0.0, 0.4, 0.8, 1.2, 1.57, 2.0, 2.7])
def test_a_brick_fills_its_outline_and_the_shadow_along_two_of_its_sides_does_not(yaw):
    """The model takes such a shadow for a part of its own."""
    rot, pos = stand_view()
    brick = silhouette(rot, pos, (0.2, 0.03, yaw))
    assert rules.mask_fill(brick) > 0.85
    c, s, d = math.cos(yaw), math.sin(yaw), 0.005  # the light falls along the brick's diagonal
    shadow = silhouette(rot, pos, (0.2 + d * (c - s), 0.03 + d * (s + c), yaw)) & ~brick
    assert rules.mask_fill(shadow) < rules.MASK_FILL_MIN


def test_a_brick_that_another_covers_at_a_corner_is_full_enough():
    rot, pos = stand_view()
    brick = silhouette(rot, pos, (0.2, 0.0, 0.0))
    other = silhouette(rot, pos, (0.217, 0.010, 0.8))
    left = brick & ~other
    assert 0.5 * brick.sum() < left.sum() < 0.9 * brick.sum()
    assert rules.mask_fill(left) >= rules.MASK_FILL_MIN


def test_the_row_ends_of_a_mask_give_the_same_box():
    pixels = stand_mask(BOXES[2])
    mask = np.zeros((STAND_CAM.height, STAND_CAM.width), bool)
    mask[pixels[:, 0], pixels[:, 1]] = True
    ends = rules.row_ends(mask)
    assert len(ends) < len(pixels) / 20
    assert stand_box(ends)[1] == pytest.approx(stand_box(pixels)[1], abs=1e-9)


def test_one_box_per_place_from_the_mask_of_the_best_size():
    a, near_a, b = [0.07, 0.185, 0.0], [0.075, 0.18, 0.1], [0.19, 0.185, 0.0]
    found = [(0.008, near_a), None, (0.004, b), (0.001, a)]
    assert rules.distinct_boxes(found, 0.075) == [a, b]
    assert rules.distinct_boxes([None], 0.075) == []


def test_the_box_prompts_reach_every_box_of_the_band_on_both_planes():
    region = rules.grown_band((0.05, 0.21, 0.18, 0.22), BOX_IN, WALL)
    assert region == pytest.approx((0.011, 0.249, 0.141, 0.259))
    points = rules.box_prompts(region, DESK_Z, BOX_IN)
    assert sorted(set(points[:, 2])) == pytest.approx([DESK_Z, DESK_Z + BOX_IN[2]])
    for x in (0.05, 0.13, 0.21):
        for y in (0.18, 0.22):
            inside = (np.abs(points[:, :2] - [x, y]) < BOX_IN[0] / 2).all(axis=1)
            assert inside.sum() >= 4


def test_the_wrist_reach_is_the_loops_association_radius():
    assert rules.WRIST_REACH_M == perception.ASSOCIATION_RADIUS_M


@pytest.mark.parametrize("tilt", [0.1, 0.35, 0.6])
def test_a_wrist_look_reads_the_part_under_its_side_faces(tilt):
    """The mask holds the side faces that the camera sees, and the look is the part's own centre."""
    for turn in (0.0, 0.8, 2.1, 4.0):
        for foot in (0.0, -0.044):
            part = (0.203, 0.028, 0.5)
            rot, pos = wrist_view(part[:2], tilt=tilt, turn=turn)
            pos = pos + [0.0, 0.0, foot]
            prior = [0.199, 0.031, foot + BRICK[2] / 2]
            mask = outline(rot, pos, part, foot=foot)
            look = rules.wrist_look([mask], WRIST_K, rot, pos, prior, BRICK)
            assert look is not None
            assert math.dist(look[:2], part[:2]) < 0.0010
            assert abs(math.remainder(look[2] - part[2], math.pi)) < math.radians(4.0)


def test_a_wrist_look_takes_the_nearest_mask_of_the_parts_size():
    part, beside = (0.200, 0.030, 0.0), (0.200, 0.050, 0.0)
    rot, pos = wrist_view(part[:2])
    prior = [0.203, 0.034, BRICK[2] / 2]
    near, far = outline(rot, pos, part), outline(rot, pos, beside)
    none = np.zeros((0, 2), int)
    pair = np.unique(np.concatenate([near, far]), axis=0)  # two parts in one mask
    half = near[near[:, 1] < np.median(near[:, 1])]  # a part that something hides

    def look(*masks):
        return rules.wrist_look(masks, WRIST_K, rot, pos, prior, BRICK)

    assert math.dist(look(far, near, none)[:2], part[:2]) < 0.001
    assert look(pair) is None and look(half) is None and look(none) is None and look() is None
    prior[1] -= 0.020  # both parts are out of reach
    assert look(far, near) is None


def test_the_wrist_prompts_stand_on_the_parts_top():
    points = rules.wrist_prompts([0.2, 0.03, -0.0392], BRICK)
    assert points[0] == pytest.approx([0.2, 0.03, -0.0344]) and len(points) == 5
    off = np.linalg.norm(points[1:] - points[0], axis=1)
    assert off == pytest.approx([rules.WRIST_PROMPT_M] * 4)


def test_the_rules_import_only_numpy_and_the_stdlib():
    tree = ast.parse(RULES.read_text())
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            names.add(node.module.split(".")[0])
    assert names <= set(sys.stdlib_module_names) | {"numpy"}


def _can_render() -> bool:
    try:
        model = mujoco.MjModel.from_xml_string("<mujoco><worldbody/></mujoco>")
        mujoco.Renderer(model, 8, 8).close()
        return True
    except Exception:  # noqa: BLE001
        return False


@pytest.mark.skipif(not _can_render(), reason="no MuJoCo GL context on this host")
def test_rendered_parts_are_detected_within_the_nominal_knobs():
    draw = sample_run_draw(random.Random(5))
    draw["slot_colors"] = (0, 1, 2, 3)
    catalog = [
        parts.make_part("brick", 1, 4),
        parts.make_part("brick", 2, 3),
        parts.make_part("brick", 2, 4),
        parts.make_part("slope", 1, 2),
        parts.make_part("brick", 1, 2),
    ]
    env = MjLegoSortEnv(
        1,
        draw,
        parts=catalog,
        cameras=True,
        tray=True,
        episode_length_s=1.0,
        stress=Stress(sparse_gap=0.035),
    )
    env.reset(seed=5)
    m, d, h = env.models[0], env.datas[0], env.handles
    cam = m.camera("overhead").id
    m.cam_pos[cam] = POS
    m.cam_quat[cam] = quat_mul(cameras.OVERHEAD_CAM_ROT, cameras.ROS_TO_MUJOCO_CAM)
    m.cam_fovy[cam] = math.degrees(2 * math.atan(240 / CAM.fy))
    # The arm's home pose hides the tray from this camera. Render the arm into an unseen group.
    arm = {m.body(n).id for n in ("base_link", "link_002", "link_003", "link_004", "link_005")}
    arm |= {m.body(n).id for n in ("link_006", "link_007", "gripper_left", "gripper_right")}
    arm |= {m.body("grasp_center").id}
    for g in np.flatnonzero(np.isin(m.geom_bodyid, list(arm))):
        m.geom_group[g] = 5
    mujoco.mj_forward(m, d)
    r = mujoco.Renderer(m, 480, 640)
    r.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0  # a mirrored part is not a mask
    r.update_scene(d, camera=cam)
    r.enable_segmentation_rendering()
    r.update_scene(d, camera=cam)
    seg = r.render().copy()
    r.close()
    ones = np.ones((*seg.shape[:2], 3))
    geom = seg[..., 0] * (seg[..., 1] == mujoco.mjtObj.mjOBJ_GEOM)
    checked = 0
    for b, part in enumerate(catalog):
        w, x, y, z = env.scene[f"brick_{b}"].data.root_quat_w[0].tolist()
        if 1.0 - 2.0 * (x * x + y * y) < math.cos(math.radians(10.0)):
            continue  # a part on its side or edge is a different shape from above
        checked += 1
        # the segmentation has a few stray edge pixels: the part is its largest blob
        mask = np.where(np.isin(geom, list(h.body_geoms[b]))[..., None], ones, np.nan)
        blobs = rules.blobs_above(mask, 0.0, (0, 2, 0, 2), 0.5, 20)
        assert blobs, part.name
        det = rules.part_detection(max(blobs, key=len), K, ROT, POS, 0.0)
        pos = env.scene[f"brick_{b}"].data.root_pos_w[0].numpy()
        truth = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        assert math.dist(det["centre"][:2], pos[:2]) < 0.003, part.name
        fold = math.pi / 2 if part.nx == part.ny else math.pi
        got = 2 * math.atan2(det["quat"][3], det["quat"][0])
        err = (got - truth + fold / 2) % fold - fold / 2
        assert abs(math.degrees(err)) < 4, part.name
        if parts.part_class(part) in ("narrow", "wide"):
            assert det["cls"] == parts.part_class(part), part.name
    assert checked >= 3


def test_the_footprints_are_the_catalogues_without_the_ones_that_no_real_brick_has():
    base = [p for p in parts._replayable() if parts.part_class(p) in parts.BASE_CLASSES]
    catalogue = {tuple(round(float(v), 4) for v in sorted(p.size[:2], reverse=True)) for p in base}
    ours = {tuple(round(v, 4) for v in f) for f in rules.FOOTPRINTS_M}
    assert ours <= catalogue
    assert {round((f[0] + 0.0002) / 0.008) for f in catalogue - ours} == {5, 7}


@pytest.mark.parametrize(
    ("read", "true"),
    [
        ((0.0308, 0.0154), (0.0318, 0.0158)),  # the run of 2026-12-31 whose shadow is cut
        ((0.0382, 0.0205), (0.0318, 0.0158)),
        ((0.0290, 0.0152), (0.0318, 0.0158)),
        ((0.0255, 0.0170), (0.0238, 0.0158)),
        ((0.0090, 0.0085), (0.0078, 0.0078)),
    ],
)
def test_a_size_snaps_to_the_nearest_brick(read, true):
    assert rules.catalogue_size([*read, 0.0096]) == pytest.approx([*true, 0.0096])


def test_a_size_far_from_every_brick_is_no_part():
    assert rules.catalogue_size([0.101, 0.041, 0.0096]) is None  # a box's shadow, 2026-12-31


SHELF = (102, 94, 86)


@pytest.mark.parametrize("colour", [(25, 80, 190), (200, 50, 50), (190, 100, 30)])
def test_a_mask_loses_the_shadow_and_keeps_the_brick(colour):
    rgb = np.full((60, 80, 3), SHELF, np.uint8)
    rgb[20:36, 15:25] = np.array(SHELF) // 3  # the shadow at the brick's end
    rgb[20:36, 25:57] = colour
    rgb[20:36, 40:57] = np.array(colour) // 2  # the brick's own dark side
    mask = np.argwhere(np.ones((16, 42), bool)) + [20, 15]
    kept = rules.without_shadow(mask, rgb)
    assert (kept.min(0), kept.max(0)) == (pytest.approx([20, 25]), pytest.approx([35, 56]))
    assert len(kept) == 16 * 32


def lies_on_the_shelf(*layers):
    """(pixels of all layers, picture): ``(part, size, colour)`` each, the later ones on top."""
    rot, pos = stand_view()
    rgb = np.full((STAND_CAM.height, STAND_CAM.width, 3), SHELF, np.uint8)
    masks = [silhouette(rot, pos, part, size) for part, size, _ in layers]
    for mask, (_, _, colour) in zip(masks, layers, strict=True):
        rgb[mask] = colour
    return np.argwhere(np.any(masks, axis=0)), rgb


TWO_BY_FOUR = BRICK[:2]


def cut(pixels, rgb, parts=(TWO_BY_FOUR,)):
    rot, pos = stand_view()
    k = STAND_CAM.matrix().ravel()
    det = rules.cut_detection(pixels, rgb, k, rot, pos, 0.0, parts)
    return det["centre"][:2], rules.catalogue_size(det["size"])[:2]


@pytest.mark.parametrize("yaw", [0.0, 0.7, 1.4])
def test_a_brick_with_its_underside_up_keeps_its_rim(yaw):
    """Run of 2027-01-01, 14:40: the dark hollow has the most tint, and the pale rim was cut off as
    a shadow. The purple brick read 27 by 11 mm and was left."""
    at = (0.21, -0.02, yaw)
    rim, hollow = (118, 92, 124), (45, 18, 62)
    pixels, rgb = lies_on_the_shelf((at, BRICK, rim), (at, (0.0268, 0.0108, 0.0096), hollow))
    assert cut(pixels, rgb, parts=())[1] != pytest.approx(TWO_BY_FOUR)
    centre, size = cut(pixels, rgb)
    assert size == pytest.approx(TWO_BY_FOUR)
    assert math.dist(centre, at[:2]) < 0.002


def test_a_brick_beside_its_shadow_keeps_the_strong_cut():
    at = (0.21, -0.02, 0.0)
    shadow = (0.221, -0.02, 0.0)
    pixels, rgb = lies_on_the_shelf((shadow, BRICK, (60, 52, 46)), (at, BRICK, (200, 50, 50)))
    centre, size = cut(pixels, rgb)
    assert size == pytest.approx(TWO_BY_FOUR)
    assert math.dist(centre, at[:2]) < 0.002


def test_a_mask_that_is_no_listed_part_reads_as_without_a_list():
    at = (0.21, -0.02, 0.3)
    pixels, rgb = lies_on_the_shelf((at, (0.0638, 0.0158, 0.0096), (200, 50, 50)))
    assert cut(pixels, rgb) == cut(pixels, rgb, parts=())


WHITE_FLOOR = (154, 160, 166)
PURPLE, BROWN, RED = (49, 38, 85), (39, 26, 28), (200, 50, 50)


def found(pixels, rgb, parts=(TWO_BY_FOUR,)):
    """[(centre, yaw, footprint)] that the rules read from one mask on the stand camera's picture."""
    rot, pos = stand_view()
    k = STAND_CAM.matrix().ravel()
    return [
        (d["centre"][:2], 2 * math.atan2(d["quat"][3], d["quat"][0]), d["size"][:2])
        for d in rules.mask_detections(pixels, rgb, k, rot, pos, 0.0, parts)
    ]


def touching(yaw, turn, colours, apart):
    """The mask and the picture of two 2x4 bricks that touch, with their places. ``turn`` is from the
    long side of each to the axis that joins them, ``apart`` the distance of their centres."""
    step = np.array([math.cos(yaw + turn), math.sin(yaw + turn)]) * apart / 2
    places = [(0.2 + s * step[0], -0.01 + s * step[1], yaw) for s in (-1, 1)]
    layers = [(p, BRICK, c) for p, c in zip(places, colours, strict=True)]
    camera = stand_view()[1][:2]
    layers.sort(
        key=lambda layer: -math.dist(layer[0][:2], camera)
    )  # the nearer one hides the other
    return *lies_on_the_shelf(*layers), places


@pytest.mark.parametrize("yaw", [0.0, 0.5, 1.2, -0.8])
@pytest.mark.parametrize(
    ("turn", "apart", "colours"),
    [
        (0.0, 0.032, (PURPLE, BROWN)),  # end to end, as in run 19 of 2027-01-01
        (0.0, 0.032, (RED, RED)),
        (math.pi / 2, 0.016, (PURPLE, BROWN)),  # side by side
        (math.pi / 2, 0.016, (RED, (25, 80, 190))),
    ],
)
def test_two_bricks_that_touch_are_two_detections(yaw, turn, apart, colours):
    pixels, rgb, places = touching(yaw, turn, colours, apart)
    both = found(pixels, rgb)
    assert len(both) == 2
    for place in places:
        centre, lies, size = min(both, key=lambda b: math.dist(b[0], place[:2]))
        assert math.dist(centre, place[:2]) < 0.004
        assert abs(math.sin(lies - yaw)) < 0.1
        assert size == pytest.approx(TWO_BY_FOUR)


def test_a_pair_is_read_only_where_the_rig_names_its_parts_and_shows_how_they_lie():
    pixels, rgb, _ = touching(0.3, 0.0, (PURPLE, BROWN), 0.032)
    assert len(found(pixels, rgb, parts=())) == 1
    pixels, rgb, _ = touching(0.3, math.pi / 2, (RED, RED), 0.016)  # a 4x4 looks the same
    assert len(found(pixels, rgb)) == 1
    strip = (
        (0.2, -0.01, 0.3),
        (0.0638, 0.0158, 0.0096),
        (70, 65, 59),
    )  # a shadow of the shelf's tint
    assert len(found(*lies_on_the_shelf(strip))) == 1


@pytest.mark.parametrize("yaw", [0.0, 0.7])
def test_a_white_brick_on_a_white_floor_loses_its_shadow(yaw):
    """Run 19 of 2027-01-01: the shadow at the brick's end made it 48 mm long, a 2x6."""
    at = np.array([0.2, -0.01])
    end = at + np.array([math.cos(yaw), math.sin(yaw)]) * 0.010
    shadow, brick = tuple(int(0.6 * v) for v in WHITE_FLOOR), (164, 176, 184)
    pixels, rgb = lies_on_the_shelf(((*end, yaw), BRICK, shadow), ((*at, yaw), BRICK, brick))
    rgb[(rgb == SHELF).all(axis=-1)] = WHITE_FLOOR
    assert cut(pixels, rgb)[1] != pytest.approx(TWO_BY_FOUR)
    ((centre, _, size),) = found(pixels, rgb)
    assert rules.catalogue_size([*size, 0.0096])[:2] == pytest.approx(TWO_BY_FOUR)
    assert math.dist(centre, at) < 0.003


def test_a_black_brick_keeps_its_dark():
    pixels, rgb = lies_on_the_shelf(((0.2, 0.0, 0.0), BRICK, (12, 12, 13)))
    assert len(rules.without_dark(pixels, rgb)) == len(pixels)


def test_the_size_tolerance_is_the_rigs():
    assert rules.PART_SIZE_TOL_M == PART_SIZE_TOL_M


def test_a_black_brick_keeps_its_mask():
    rgb = np.full((60, 80, 3), SHELF, np.uint8)
    rgb[20:36, 25:57] = (12, 12, 13)
    mask = np.argwhere(np.ones((16, 32), bool)) + [20, 25]
    assert len(rules.without_shadow(mask, rgb)) == len(mask)
