"""MS5 design section 4.2: the perception worker, served with a fake segmenter."""

import ast
import io
import json
import math
import subprocess
import sys

import numpy as np
import pytest
from PIL import Image

from helpers import ROOT, load_script
from maker_arm_lab.core import cameras
from maker_arm_lab.real.camera_model import Pinhole, quat_matrix
from maker_arm_lab.real.perceive import camera_block
from maker_arm_lab.real.rig import RigConfig

WORKER = ROOT / "perception_stack" / "worker.py"
worker = load_script(WORKER)
proto = load_script(ROOT / "perception_stack" / "perception_protocol.py")

RGB_CAM = Pinhole(640, 480, 415.7, 415.7, 320.0, 240.0)
DEPTH_CAM = Pinhole(320, 240, 207.85, 207.85, 160.0, 120.0)
POS = np.array([0.20, 0.0, 0.80])
QUAT = tuple(cameras.OVERHEAD_CAM_ROT)
ROT = quat_matrix(QUAT)
RIG = {
    "tray_centre": [0.20, 0.0],
    "tray_interior": [0.13, 0.20],
    "tray_floor_z": 0.0,
    "desk_z": 0.0,
    "box_interior": [0.09, 0.09, 0.04],
    "tray_lean_deg": 30.0,
}
PARTS = [(0.20, -0.04, 0.3, 0.032, 0.016), (0.20, 0.04, -0.4, 0.032, 0.016)]
BOX = (0.15, 0.20, 0.3, 0.095, 0.095)  # 0.09 interior plus two 5 mm walls
RIM_Z = 0.04


class FakeSegmenter:
    """One mask per prompt: the bright pixels in a window around the point."""

    def masks(self, rgb, points):
        out = np.zeros((len(points), *rgb.shape[:2]), bool)
        for i, (x, y) in enumerate(points):
            r, c = int(y), int(x)
            window = np.zeros(rgb.shape[:2], bool)
            window[max(r - 18, 0) : r + 18, max(c - 18, 0) : c + 18] = True
            out[i] = window & (rgb[..., 1] > 200)
        return out


def footprint(cam, obj, plane_z):
    """The pixels of ``cam`` where the ray meets the plane inside the (cx, cy, yaw, l, w) box."""
    cx, cy, yaw, length, width = obj
    v, u = np.mgrid[0 : cam.height, 0 : cam.width] + 0.5
    ray = np.stack([(u - cam.cx) / cam.fx, (v - cam.cy) / cam.fy, np.ones(u.shape)], -1) @ ROT.T
    t = (plane_z - POS[2]) / ray[..., 2]
    dx, dy = POS[0] + ray[..., 0] * t - cx, POS[1] + ray[..., 1] * t - cy
    c, s = math.cos(yaw), math.sin(yaw)
    return (np.abs(dx * c + dy * s) <= length / 2) & (np.abs(dy * c - dx * s) <= width / 2)


def frame(with_box=True, wall=0.005):
    rgb = np.full((480, 640, 3), 120, np.uint8)
    depth = np.full((240, 320), 800, np.uint16)
    for part in PARTS:
        rgb[footprint(RGB_CAM, part, 0.0096)] = 255
        depth[footprint(DEPTH_CAM, part, 0.0096)] = 790
    if with_box:
        box = (*BOX[:3], 0.09 + 2 * wall, 0.09 + 2 * wall)
        rgb[footprint(RGB_CAM, box, RIM_Z)] = 30
        depth[footprint(DEPTH_CAM, box, RIM_Z)] = 760
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, "JPEG", quality=95)
    return np.frombuffer(buf.getvalue(), np.uint8), depth


def call(kind, jpeg, depth, rig=RIG, pos=POS):
    cam = camera_block(RGB_CAM, pos, QUAT)
    dcam = None if depth is None else camera_block(DEPTH_CAM, pos, QUAT)
    arrays = {"rgb_jpeg": jpeg} | ({} if depth is None else {"depth": depth})
    header = {"type": kind, "camera": cam, "depth_camera": dcam}
    return worker.Worker(FakeSegmenter(), rig).handle(header, arrays)


def test_parts_returns_one_valid_detection_per_part():
    jpeg, depth = frame()
    reply, _ = call("parts", jpeg, depth)
    assert reply["type"] == "parts" and len(reply["detections"]) == 2
    for d in reply["detections"]:
        proto.validate_detection(d)
    found = sorted((d["centre"][:2] for d in reply["detections"]), key=lambda c: c[1])
    for got, part in zip(found, sorted(PARTS, key=lambda p: p[1]), strict=True):
        assert math.dist(got, part[:2]) < 0.006
    scores = [d["score"] for d in reply["detections"]]
    assert scores == sorted(scores, reverse=True)


def test_a_score_is_the_share_of_a_parts_cells_with_a_depth():
    jpeg, depth = frame()
    on = np.argwhere(depth[:, :] < 795)
    holes = depth.copy()
    holes[tuple(on[::2].T)] = 0
    full, half = (call("parts", jpeg, d)[0]["detections"] for d in (depth, holes))
    assert [d["score"] for d in full] == [1.0, 1.0]
    assert all(0.3 < d["score"] < 0.7 for d in half) and len(half) == 2


def test_a_desk_under_the_base_moves_the_detections_down_with_it():
    jpeg, depth = frame()
    level = call("parts", jpeg, depth)[0]["detections"]
    # the same frame: the desk, the tray and the camera all stand 44 mm lower in the base frame
    low = call("parts", jpeg, depth, RIG | {"desk_z": -0.044}, POS - [0.0, 0.0, 0.044])
    low = low[0]["detections"]
    assert len(low) == len(level) == 2
    for a, b in zip(level, low, strict=True):
        assert b["centre"] == pytest.approx([*a["centre"][:2], a["centre"][2] - 0.044], abs=1e-6)
        assert b["size"] == pytest.approx(a["size"], abs=1e-6)


@pytest.mark.parametrize("bias_mm", [-20, -6, 6, 20])
def test_a_depth_bias_is_taken_off_with_the_bare_desk(bias_mm):
    jpeg, depth = frame()
    true = call("parts", jpeg, depth)[0]["detections"]
    off = call("parts", jpeg, (depth.astype(int) + bias_mm).astype(np.uint16))[0]["detections"]
    assert len(off) == len(true) == 2
    for a, b in zip(true, off, strict=True):
        assert b["centre"] == pytest.approx(a["centre"], abs=2e-4)
        assert b["size"] == pytest.approx(a["size"], abs=5e-4) and b["cls"] == a["cls"]


def test_boxes_returns_the_boxes_in_the_bands():
    jpeg, depth = frame()
    for depth_in in (depth, None):
        reply, _ = call("boxes", jpeg, depth_in)
        assert reply["type"] == "boxes" and len(reply["poses"]) == 1
        assert math.dist(reply["poses"][0][:2], BOX[:2]) < 0.006


def test_the_rig_wall_sets_the_box_size_the_worker_wants():
    jpeg, depth = frame(wall=0.0015)
    reply, _ = call("boxes", jpeg, depth, RIG | {"box_wall": 0.0015})
    assert len(reply["poses"]) == 1
    jpeg, depth = frame()  # a 0.1 m outer box against walls of 0.02 m: 0.13 m wanted
    assert call("boxes", jpeg, depth, RIG | {"box_wall": 0.02})[0]["poses"] == []


def test_parts_without_depth_replies_an_error_not_a_crash():
    reply, _ = call("parts", frame()[0], None)
    assert reply["type"] == "error"


def test_hello_and_shutdown_answer_and_an_unsupported_call_replies_an_error():
    w = worker.Worker(FakeSegmenter(), RIG)
    reply, _ = w.handle({"type": "hello", "protocol": proto.PROTOCOL_VERSION}, {})
    assert reply["type"] == "hello_ack" and reply["worker_id"]
    assert reply["serves"] == ["parts", "boxes", "wrist"]
    assert w.handle({"type": "shutdown"}, {})[0]["type"] == "shutdown_ack"
    for kind in ("parts", "boxes", "wrist", "lift"):
        reply, _ = w.handle({"type": kind}, {})  # an empty request: a served call fails on it
        assert reply["type"] == "error"
        assert (reply["error"] == "unsupported") == (kind not in worker.SERVES)


WRIST_CAM = Pinhole(640, 480, 304.0, 304.0, 320.0, 240.0)
WRIST_POS = np.array([0.20, 0.03, 0.15])


def wrist_call(bricks, prior, size=(0.0318, 0.0158, 0.0096), pos=WRIST_POS):
    """A ``wrist`` call on a drawn frame from a camera that looks straight down: each brick's top
    in its own grey, without the side faces, which hardly show near the frame's middle."""
    rgb = np.full((480, 640, 3), LEVELS[0], np.uint8)
    quat = cameras.OVERHEAD_CAM_ROT
    rot = quat_matrix(quat)
    v, u = np.mgrid[0:480, 0:640] + 0.5
    xy = worker.rules._plane_xy(u, v, WRIST_CAM.matrix().ravel(), rot, pos, size[2])
    for level, (cx, cy, yaw) in zip(LEVELS[1:], bricks):
        c, s = math.cos(yaw), math.sin(yaw)
        dx, dy = xy[..., 0] - cx, xy[..., 1] - cy
        on = (np.abs(dx * c + dy * s) <= size[0] / 2) & (np.abs(dy * c - dx * s) <= size[1] / 2)
        rgb[on] = level
    header = {
        "type": "wrist",
        "camera": camera_block(WRIST_CAM, pos, quat),
        "prior": list(prior),
        "size": list(size),
    }
    seg = LabelSegmenter()
    reply, _ = worker.Worker(seg, RIG).handle(header, {"wrist_rgb": rgb})
    assert reply["type"] == "wrist", reply
    return reply["look"], seg


def test_wrist_finds_the_target_again_beside_another_part():
    target, beside = (0.200, 0.030, 0.3), (0.188, 0.051, 0.3)
    for prior in ((0.200, 0.030), (0.205, 0.027), (0.197, 0.037)):
        look, seg = wrist_call([target, beside], (*prior, 0.0048))
        assert math.dist(look[:2], target[:2]) < 0.0015 and look[2] == pytest.approx(0.3, abs=0.05)
        assert len(seg.labels) == 5


def test_wrist_returns_null_where_the_target_is_not():
    prior = (0.200, 0.030, 0.0048)
    assert wrist_call([], prior)[0] is None  # every prompt returns the desk
    assert wrist_call([(0.200, 0.055, 0.0)], prior)[0] is None  # another part
    behind = np.array([0.2, 0.03, 0.002])  # the camera under the part's top
    assert wrist_call([(0.2, 0.03, 0.0)], prior, pos=behind)[0] is None
    look, seg = wrist_call([(0.2, 0.03, 0.0)], (0.6, 0.03, 0.0048))
    assert look is None and seg.labels == []  # the prior is out of the frame


def test_wrist_ignores_a_part_that_the_frame_cuts():
    pos, plate = np.array([0.2, 0.03, 0.15]), (0.0318, 0.0158, 0.0010)  # flat: no side face to draw
    edge = 0.03 + (320 / 304) * (0.15 - 0.0010)  # y of the frame's edge
    inside, cut = (0.2, edge - 0.010, 0.0), (0.2, edge - 0.006, 0.0)
    look, _ = wrist_call([inside], (*inside[:2], 0.0005), plate, pos)
    assert math.dist(look[:2], inside[:2]) < 0.001
    assert wrist_call([cut], (*cut[:2], 0.0005), plate, pos)[0] is None


def test_the_worker_module_imports_no_torch_at_top_level():
    tree = ast.parse(WORKER.read_text())
    names = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            names += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            names.append(node.module or "")
    assert names and not [n for n in names if n.split(".")[0] in ("torch", "sam2")]
    assert "maker_arm_lab" not in WORKER.read_text()


def test_a_usage_error_prints_one_worker_fail_line():
    out = subprocess.run(
        [sys.executable, str(WORKER), "--no_such_flag"], capture_output=True, text=True, check=False
    )
    lines = [x for x in out.stdout.splitlines() if x.startswith("WORKER_")]
    assert out.returncode != 0 and len(lines) == 1 and lines[0].startswith("WORKER_FAIL ")
    assert "reason" in json.loads(lines[0].split(" ", 1)[1])


def test_the_rig_config_carries_the_box_wall_and_loads_an_older_rig_without_it(tmp_path):
    path = tmp_path / "rig.json"
    path.write_text(RigConfig(box_wall=0.0015).to_json())
    assert RigConfig.from_json(path).box_wall == 0.0015
    old = json.loads(RigConfig().to_json())
    del old["box_wall"]
    path.write_text(json.dumps(old))
    assert RigConfig.from_json(path).box_wall == pytest.approx(0.005)


IPHONE_RGB = Pinhole(1920, 1440, 1450.0, 1450.0, 960.0, 720.0)
IPHONE_DEPTH = Pinhole(256, 192, 1450.0 * 256 / 1920, 1450.0 * 256 / 1920, 128.0, 96.0)
CLUSTER = [  # three parts in one depth blob, 1 to 1.5 mm apart
    (0.20, -0.017, 0.0, 0.032, 0.016),
    (0.20, 0.0, 0.0, 0.032, 0.016),
    (0.2215, 0.0, math.pi / 2, 0.032, 0.008),
]
LEVELS = (120, 160, 200, 240)  # the desk, then each part's grey


class LabelSegmenter:
    """SAM as the cluster test needs it: the part under the point, or for a point in a gap the
    whole background. It keeps the label of every prompt."""

    def __init__(self):
        self.labels = []

    def masks(self, rgb, points):
        label = np.abs(rgb[..., 1:2].astype(int) - np.array(LEVELS)).argmin(axis=-1)
        out = np.zeros((len(points), *rgb.shape[:2]), bool)
        for i, (x, y) in enumerate(points):
            self.labels.append(int(label[int(y), int(x)]))
            out[i] = label == self.labels[-1]
        return out


def test_touching_parts_in_one_depth_blob_each_give_one_detection():
    rgb = np.full((1440, 1920, 3), LEVELS[0], np.uint8)
    depth = np.full((192, 256), 800, np.uint16)
    for level, (*pose, length, width) in zip(LEVELS[1:], CLUSTER, strict=True):
        rgb[footprint(IPHONE_RGB, (*pose, length, width), 0.0096)] = level
        # the LiDAR's coarse cells bridge the gaps: one blob
        depth[footprint(IPHONE_DEPTH, (*pose, length + 0.003, width + 0.003), 0.0096)] = 790
    world = worker.rules.deproject(depth, IPHONE_DEPTH.ros_k(), ROT, POS)
    assert len(worker.rules.blobs_above(world, 0.0, (0.135, 0.265, -0.1, 0.1))) == 1
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, "JPEG", quality=95)
    seg = LabelSegmenter()
    header = {
        "type": "parts",
        "camera": camera_block(IPHONE_RGB, POS, QUAT),
        "depth_camera": camera_block(IPHONE_DEPTH, POS, QUAT),
    }
    arrays = {"rgb_jpeg": np.frombuffer(buf.getvalue(), np.uint8), "depth": depth}
    reply, _ = worker.Worker(seg, RIG).handle(header, arrays)
    assert reply["type"] == "parts", reply
    assert sorted(set(seg.labels)) == [0, 1, 2, 3]  # every part was prompted, and a gap
    found = [d["centre"][:2] for d in reply["detections"]]
    assert len(found) == len(CLUSTER), found
    for part in CLUSTER:
        assert min(math.dist(f, part[:2]) for f in found) < 0.003
