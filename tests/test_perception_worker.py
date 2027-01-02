"""MS5 design section 4.2: the perception worker, served with a fake segmenter."""

import ast
import io
import json
import math
import subprocess
import sys

import numpy as np
import pytest
import torch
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
    """One mask per prompt: the bright part or the dark box under the point, or the whole floor for a
    point beside them. The model is as sure of every mask as ``sure`` says."""

    def __init__(self, sure=0.95):
        self.sure = sure

    def masks(self, rgb, points, each=1, min_score=0.0):
        bright, dark = rgb[..., 1] > 200, rgb[..., 1] < 60
        out = np.repeat(~(bright | dark)[None], len(points), axis=0)
        for i, (x, y) in enumerate(points):
            r, c = int(y), int(x)
            if bright[r, c]:
                window = np.zeros(rgb.shape[:2], bool)
                window[max(r - 22, 0) : r + 22, max(c - 22, 0) : c + 22] = True
                out[i] = window & bright
            elif dark[r, c]:
                out[i] = dark
        n = len(points) if self.sure >= min_score else 0
        return out[:n], np.full(n, self.sure)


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
    """A JPEG, and a depth frame that shows the box but not the parts, as the phone's does not."""
    rgb = np.full((480, 640, 3), 120, np.uint8)
    depth = np.full((240, 320), 800, np.uint16)
    for part in PARTS:
        rgb[footprint(RGB_CAM, part, 0.0096)] = 255
    if with_box:
        box = (*BOX[:3], 0.09 + 2 * wall, 0.09 + 2 * wall)
        rgb[footprint(RGB_CAM, box, RIM_Z)] = 30
        depth[footprint(DEPTH_CAM, box, RIM_Z)] = 760
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, "JPEG", quality=95)
    return np.frombuffer(buf.getvalue(), np.uint8), depth


def call(kind, jpeg, depth, rig=RIG, pos=POS, segmenter=None):
    cam = camera_block(RGB_CAM, pos, QUAT)
    dcam = None if depth is None else camera_block(DEPTH_CAM, pos, QUAT)
    arrays = {"rgb_jpeg": jpeg} | ({} if depth is None else {"depth": depth})
    header = {"type": kind, "camera": cam, "depth_camera": dcam}
    return worker.Worker(segmenter or FakeSegmenter(), rig).handle(header, arrays)


def test_parts_returns_one_valid_detection_per_part():
    jpeg, depth = frame()
    reply, _ = call("parts", jpeg, depth)
    assert reply["type"] == "parts" and len(reply["detections"]) == 2
    for d in reply["detections"]:
        proto.validate_detection(d)
        assert d["score"] == 0.95
    found = sorted((d["centre"][:2] for d in reply["detections"]), key=lambda c: c[1])
    for got, part in zip(found, sorted(PARTS, key=lambda p: p[1]), strict=True):
        assert math.dist(got, part[:2]) < 0.006
    assert call("parts", jpeg, None)[0] == reply  # the depth is not read


def test_parts_drops_a_mask_that_the_model_is_not_sure_of():
    jpeg, _ = frame()
    assert call("parts", jpeg, None, segmenter=FakeSegmenter(0.7))[0]["detections"] == []


class ShadowSegmenter(FakeSegmenter):
    """The model as it is on the real shelf: a brick's mask takes the shadow beside it too."""

    def masks(self, rgb, points, each=1, min_score=0.0):
        masks, sure = super().masks(rgb, points, each, min_score)
        for mask, (x, y) in zip(masks, points, strict=True):
            if rgb[int(y), int(x), 1] > 200:
                mask |= rgb[..., 1] < 60
        return masks, sure


@pytest.mark.parametrize("segmenter", [FakeSegmenter, ShadowSegmenter])
def test_parts_finds_a_brick_without_the_shadow_beside_it(segmenter):
    """The model gives the L of shadow along two sides of a brick a mask of its own."""
    rgb = np.full((480, 640, 3), 120, np.uint8)
    brick, d = PARTS[1], 0.006
    c, s = math.cos(brick[2]), math.sin(brick[2])
    cast = (brick[0] + d * (c - s), brick[1] + d * (s + c), *brick[2:])
    rgb[footprint(RGB_CAM, cast, 0.0)] = 30
    rgb[footprint(RGB_CAM, brick, 0.0096)] = 255
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, "JPEG", quality=95)
    jpeg = np.frombuffer(buf.getvalue(), np.uint8)
    (found,) = call("parts", jpeg, None, segmenter=segmenter())[0]["detections"]
    assert math.dist(found["centre"][:2], brick[:2]) < 0.0025
    assert found["size"][:2] == pytest.approx(brick[3:], abs=0.003)


class MergingSegmenter(FakeSegmenter):
    """The model where two bricks touch: one mask for both, and ``alone`` one for the yellow brick."""

    def __init__(self, alone):
        super().__init__()
        self.alone = alone

    def masks(self, rgb, points, each=1, min_score=0.0):
        masks, sure = super().masks(rgb, points, each, min_score)
        bright = rgb[..., 1] > 200
        yellow = bright & (rgb[..., 0] > 150)
        yellow[:, : np.argmax(yellow.any(axis=0)) + 2] = (
            False  # under half of both, so it is distinct
        )
        for mask, (x, y) in zip(masks, points, strict=True):
            if bright[int(y), int(x)]:
                mask[:] = yellow if self.alone and yellow[int(y), int(x)] else bright
        return masks, sure


@pytest.mark.parametrize("alone", [False, True])
def test_parts_reads_two_bricks_that_touch(alone):
    rgb = np.full((480, 640, 3), 120, np.uint8)
    yaw = 0.3
    c, s = 0.0164 * math.cos(yaw), 0.0164 * math.sin(yaw)
    pair = [(0.20 + n * c, n * s, yaw, 0.032, 0.016) for n in (-1, 1)]
    for part, colour in zip(pair, [(230, 215, 40), (40, 230, 60)], strict=True):
        rgb[footprint(RGB_CAM, part, 0.0096)] = colour
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, "JPEG", quality=95, subsampling=0)
    jpeg = np.frombuffer(buf.getvalue(), np.uint8)
    rig = RIG | {"parts": [[0.0318, 0.0158]]}
    found = call("parts", jpeg, None, rig=rig, segmenter=MergingSegmenter(alone))[0]["detections"]
    assert len(found) == 2
    for part in pair:
        assert min(math.dist(d["centre"][:2], part[:2]) for d in found) < 0.003
    # without the list of parts the pair is one long brick
    assert len(call("parts", jpeg, None, segmenter=MergingSegmenter(False))[0]["detections"]) == 1


def test_parts_drops_what_lies_outside_the_tray():
    """A box wall behind the tray region gets prompts of the region, but its centre lies outside."""
    jpeg, _ = frame()
    inside = [d["centre"][:2] for d in call("parts", jpeg, None)[0]["detections"]]
    assert len(inside) == 2
    small = RIG | {"tray_interior": [0.13, 0.07]}  # its edge, y = +-0.035, crosses both parts
    assert call("parts", jpeg, None, small)[0]["detections"] == []


def test_parts_without_the_tray_in_view_replies_an_error():
    jpeg, _ = frame()
    away = RIG | {"tray_centre": [3.0, 0.0]}
    reply, _ = call("parts", jpeg, None, away)
    assert reply["type"] == "error" and reply["error"] == "no_tray"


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


def test_the_rig_s_smallest_part_sets_how_many_prompts_it_takes():
    class Counting(FakeSegmenter):
        def masks(self, rgb, points, *args, **more):
            self.prompts = len(points)
            return super().masks(rgb, points, *args, **more)

    jpeg, _ = frame()
    prompts, found = [], []
    for more in (
        {},
        {"parts": [[0.0318, 0.0158]]},
        {"parts": [[0.0318, 0.0158], [0.0158, 0.0078]]},
    ):
        seg = Counting()
        found.append(call("parts", jpeg, None, RIG | more, segmenter=seg)[0]["detections"])
        prompts.append(seg.prompts)
    assert prompts[1] < 0.6 * prompts[0] and prompts[2] == prompts[0]  # 11.2 mm for 8 mm
    assert [len(f) for f in found] == [2, 2, 2]


def test_a_mask_that_the_model_is_not_sure_of_is_not_copied():
    """The batches go through the two halves of ``SAM2ImagePredictor.predict``."""

    class Predictor:
        def set_image(self, rgb):
            self.shape = rgb.shape[:2]

        def _prep_prompts(self, coords, labels, box, mask, normalize):
            return None, torch.as_tensor(coords), torch.as_tensor(labels), None

        def _predict(self, xy, labels, multimask_output):
            k = 3 if multimask_output else 1
            n, x = len(xy), xy[:, 0, 0]
            masks = torch.zeros(n, k, *self.shape, dtype=torch.bool)
            masks[torch.arange(n), :, 0, x.long()] = True
            return masks, (x / 10)[:, None] - 0.1 * torch.arange(k), None

    seg = worker.Segmenter.__new__(worker.Segmenter)
    seg._torch, seg._predictor, seg._device, seg.BATCH = torch, Predictor(), "cpu", 2
    rgb, points = np.zeros((4, 10, 3), np.uint8), [(x, 0) for x in (9, 3, 8)]
    masks, scores = seg.masks(rgb, points, min_score=0.8)
    assert masks.shape == (2, 4, 10) and masks.dtype == bool
    assert masks[:, 0].argmax(axis=1).tolist() == [9, 8]
    assert scores.dtype == np.float64 and scores == pytest.approx([0.9, 0.8])
    masks, scores = seg.masks(rgb, points, each=3)
    assert len(masks) == 9 and scores[:3] == pytest.approx([0.9, 0.8, 0.7])
    assert seg.masks(rgb, [])[0].shape == (0, 4, 10)


def test_boxes_returns_the_boxes_in_the_bands():
    jpeg, depth = frame()
    for depth_in in (depth, None):
        reply, _ = call("boxes", jpeg, depth_in)
        assert reply["type"] == "boxes" and len(reply["poses"]) == 1
        assert math.dist(reply["poses"][0][:2], BOX[:2]) < 0.006
    unsure = call("boxes", jpeg, None, segmenter=FakeSegmenter(0.7))[0]
    assert unsure["poses"] == []


def test_a_box_sized_mask_beside_the_bands_is_no_box(monkeypatch):
    jpeg, _ = frame()
    monkeypatch.setattr(worker, "BOX_BANDS", ((0.15, 0.17, 0.26, 0.28),))  # its prompts reach BOX
    assert call("boxes", jpeg, None)[0]["poses"] == []


def test_boxes_without_a_band_in_view_finds_none():
    jpeg, _ = frame()
    reply, _ = call("boxes", jpeg, None, pos=POS + [3.0, 0.0, 0.0])
    assert reply == {"type": "boxes", "poses": []}


def test_the_rig_wall_sets_the_box_size_the_worker_wants():
    jpeg, depth = frame(wall=0.0015)
    reply, _ = call("boxes", jpeg, depth, RIG | {"box_wall": 0.0015})
    assert len(reply["poses"]) == 1
    jpeg, depth = frame()  # a 0.1 m outer box against walls of 0.02 m: 0.13 m wanted
    assert call("boxes", jpeg, depth, RIG | {"box_wall": 0.02})[0]["poses"] == []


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
CLUSTER = [  # three parts, 1 to 1.5 mm apart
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

    def masks(self, rgb, points, each=1, min_score=0.0):
        label = np.abs(rgb[..., 1:2].astype(int) - np.array(LEVELS)).argmin(axis=-1)
        out = np.zeros((len(points), *rgb.shape[:2]), bool)
        for i, (x, y) in enumerate(points):
            self.labels.append(int(label[int(y), int(x)]))
            out[i] = label == self.labels[-1]
        return out, np.full(len(points), 0.95)


def _cluster_parts(seg, rig, **more):
    rgb = np.full((1440, 1920, 3), LEVELS[0], np.uint8)
    for level, (*pose, length, width) in zip(LEVELS[1:], CLUSTER, strict=True):
        rgb[footprint(IPHONE_RGB, (*pose, length, width), 0.0096)] = level
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, "JPEG", quality=95)
    camera = camera_block(IPHONE_RGB, POS, QUAT)
    header = {"type": "parts", "camera": camera, "depth_camera": None, **more}
    arrays = {"rgb_jpeg": np.frombuffer(buf.getvalue(), np.uint8)}
    reply, _ = worker.Worker(seg, rig).handle(header, arrays)
    assert reply["type"] == "parts", reply
    return reply


def test_a_part_outside_the_picking_area_is_named_and_not_served():
    (cx, cy), (lx, ly) = RIG["tray_centre"], RIG["tray_interior"]
    cut = cx + lx / 2 - 0.218  # the area ends 3.5 mm short of the third part's middle
    rig = {**RIG, "tray_centre": [cx - cut / 2, cy], "tray_interior": [lx - cut, ly]}
    assert _cluster_parts(LabelSegmenter(), rig)["outside"] == []  # no prompt there
    reply = _cluster_parts(LabelSegmenter(), rig, margin=0.03)
    assert len(reply["detections"]) == 2 and len(reply["outside"]) == 1
    assert reply["outside"][0] == pytest.approx(CLUSTER[2][:2], abs=0.003)


def test_touching_parts_each_give_one_detection():
    seg = LabelSegmenter()
    reply = _cluster_parts(seg, RIG)
    assert reply["outside"] == []
    assert sorted(set(seg.labels)) == [0, 1, 2, 3]  # every part was prompted, and a gap
    found = [d["centre"][:2] for d in reply["detections"]]
    assert len(found) == len(CLUSTER), found
    for part in CLUSTER:
        assert min(math.dist(f, part[:2]) for f in found) < 0.003
