"""The perception worker (MS5 design section 4.2): parts and boxes from one overhead frame.

It serves ``perception_protocol``'s wire on a REP socket. ``parts`` finds the parts in the RGB frame
alone, for the phone's depth does not show them. It prompts SAM 2.1, in batches on a crop of the
frame, with one point per ``rules.PROMPT_GRID_M`` square of the tray floor, so touching parts each
get a prompt. A rig that names its ``parts`` gets a wider grid if they are all wide. It keeps the
distinct masks that the model is sure of (``rules.distinct_masks``), turns
each into a detection with ``rules`` and drops a mask that is no base-class part's size (a prompt in
a gap returns the background), that does not fill its own outline (the shadow beside a part) or that
lies outside the tray's interior (a tall box shows its wall there). ``boxes`` prompts the model over
the two side bands and keeps the masks of a whole box's size, for a black box beside the black arm
has no outline of its own in the brightness. ``wrist`` finds one part again in
a frame of the wrist camera: it prompts the model on a crop around the place where the overhead
camera saw the part, and ``rules.wrist_look`` picks the mask of that part's size. ``lift`` replies
``unsupported``: ``scripts/real_eval_heap.py --without lift`` runs the loop without it. With
``--reader`` the trained network of ``reader.py`` answers ``parts`` in the segmenter's place.

    perception_stack/.venv/bin/python perception_stack/worker.py --rig rig.json

Prints ``WORKER_READY {worker_id, model}`` once the model is loaded, and ``WORKER_OK {calls}``
after ``shutdown``. Any error prints ``WORKER_FAIL {reason}``. Exits through ``os._exit``.
This file imports torch and ``sam2`` only inside ``Segmenter``, so the lab's CPU suite loads it
by path with a fake segmenter. The rig is the lab's rig JSON; this file never imports the lab.
"""

import argparse
import importlib.util
import io
import json
import math
import os
import sys
import traceback
from pathlib import Path

import numpy as np
from PIL import Image


def _sibling(name: str):
    path = Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


rules = _sibling("rules")
proto = _sibling("perception_protocol")
reader = _sibling("reader")

CROP_MARGIN_PX = 20
BOX_CROP_MARGIN_PX = 90  # INITIAL: the box read measures it
"""What the crop of a side band shows around its prompts. With 40 the model lost a box that the
gripper hides in part."""
WRIST_CROP_MARGIN_M = 0.020  # INITIAL: the wrist read measures it
"""What a wrist look's crop shows around the part, m. The model sees a small image scaled up, so a
tight crop gives the outline more of its pixels."""
BOX_BANDS = ((0.05, 0.21, 0.18, 0.22), (0.05, 0.21, -0.22, -0.18))
"""(x_min, x_max, y_min, y_max) of the two box side bands (MS5 design section 4.1)."""
READER_SEEN_MIN = 0.5  # INITIAL: the reader's first read on the rig measures it
"""The share of a part that the camera must see for the trained reader's place to count."""
WORKER_ID = "perception-worker-1"
SERVES = ("parts", "boxes", "wrist")
"""The image calls that ``Worker.handle`` answers, as the ``hello_ack`` lists them."""


class Segmenter:
    """Prompted SAM 2.1: one mask per point prompt, in batches, bfloat16 autocast."""

    BATCH = 128

    def __init__(self, model_id: str = "facebook/sam2.1-hiera-small", device: str = "cuda"):
        import torch
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        self._torch = torch
        self._predictor = SAM2ImagePredictor.from_pretrained(model_id, device=device)
        self._device = device

    def masks(
        self, rgb: np.ndarray, points: np.ndarray, each: int = 1, min_score: float = 0.0
    ) -> tuple[np.ndarray, np.ndarray]:
        """(N, H, W) bool masks of an (H, W, 3) uint8 image and the (N,) IoU that the model predicts
        for each: one mask per (x, y) point, or with ``each`` 3 the model's three (the whole thing,
        a part of it, a part of that). A mask that scores under ``min_score`` is not returned, and it
        stays on the GPU: the copy of a mask costs more than its making."""
        coords = np.asarray(points, np.float32).reshape(-1, 1, 2)
        masks, scores = [np.zeros((0, *rgb.shape[:2]), bool)], [np.zeros(0)]
        with (
            self._torch.inference_mode(),
            self._torch.autocast(self._device, dtype=self._torch.bfloat16),
        ):
            if len(coords):
                self._predictor.set_image(rgb)
            for i in range(0, len(coords), self.BATCH):
                some = coords[i : i + self.BATCH]
                # the two halves of ``predict``, which copies every mask before one can look at its score
                _, xy, labels, _ = self._predictor._prep_prompts(
                    some, np.ones((len(some), 1), np.int32), None, None, True
                )
                m, iou, _ = self._predictor._predict(xy, labels, multimask_output=each > 1)
                m, iou = m.flatten(0, 1), iou.flatten().float()
                good = iou >= min_score
                masks.append(m[good].cpu().numpy())
                scores.append(iou[good].cpu().numpy().astype(np.float64))
        return np.concatenate(masks), np.concatenate(scores)


def _quat_matrix(q) -> np.ndarray:
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def _camera(block: dict):
    """(k, rot, pos) of a wire camera block."""
    pose = block["pose"]
    return block["k"], _quat_matrix(pose["quat"]), np.array(pose["pos"], float)


def _crop(rgb: np.ndarray, points: np.ndarray, margin: int):
    """The part of ``rgb`` around the (x, y) ``points`` that lie in it, with ``margin`` px beside
    them, those points in it, and its corner (x, y)."""
    h, w = rgb.shape[:2]
    points = points[((points >= 0) & (points < [w, h])).all(axis=1)]
    if not len(points):
        return rgb[:0, :0], points, (0, 0)
    x0, y0 = np.maximum(np.floor(points.min(0)) - margin, 0).astype(int)
    x1, y1 = np.ceil(points.max(0)).astype(int) + margin
    return np.ascontiguousarray(rgb[y0:y1, x0:x1]), points - [x0, y0], (x0, y0)


def _error(error: str, message: str) -> tuple[dict, dict]:
    return {"type": "error", "error": error, "message": message}, {}


class Worker:
    def __init__(self, segmenter, rig: dict, reader=None):
        self.segmenter = segmenter
        self.reader = reader
        self.rig = rig
        self.calls = 0

    def handle(self, header: dict, arrays: dict) -> tuple[dict, dict]:
        kind = header.get("type")
        self.calls += kind != "hello"  # the handshake is not a call
        try:
            if kind == "hello":
                if header.get("protocol") != proto.PROTOCOL_VERSION:
                    return _error("protocol", f"worker speaks protocol {proto.PROTOCOL_VERSION}")
                return {
                    "type": "hello_ack",
                    "protocol": proto.PROTOCOL_VERSION,
                    "worker_id": WORKER_ID,
                    "serves": list(SERVES),
                }, {}
            if kind == "shutdown":
                return {"type": "shutdown_ack"}, {}
            if kind == "parts":
                return self._parts(header, arrays)
            if kind == "boxes":
                return self._boxes(header, arrays)
            if kind == "wrist":
                return self._wrist(header, arrays)
            return _error("unsupported", f"{kind!r} is not served in MS5")
        except Exception as err:  # noqa: BLE001  a bad request must not stop the worker
            return _error("failed", f"{type(err).__name__}: {err}")

    def _boxes(self, header, arrays):
        rig, desk_z, interior = self.rig, self.rig["desk_z"], self.rig["box_interior"]
        wall_m = rig.get("box_wall", rules.BOX_WALL_M)
        rgb = np.asarray(Image.open(io.BytesIO(arrays["rgb_jpeg"].tobytes())).convert("RGB"))
        k, rot, pos = _camera(header["camera"])
        poses = []
        for band in BOX_BANDS:
            region = rules.grown_band(band, interior, wall_m)
            points = rules.project(rules.box_prompts(region, desk_z, interior), k, rot, pos)
            crop, points, (x0, y0) = _crop(rgb, points, BOX_CROP_MARGIN_PX)
            masks, scores = self.segmenter.masks(crop, points, each=3)
            found = [
                rules.box_from_mask(
                    rules.row_ends(mask) + [y0, x0], k, rot, pos, desk_z, interior, wall_m
                )
                for mask in masks[scores >= rules.MASK_SCORE_MIN]
            ]
            # the arm's base plate, beside the band, can have the size of a box
            boxes = rules.distinct_boxes(found, min(interior[:2]))
            poses += [b for b in boxes if rules.in_region(b, region)]
        return {"type": "boxes", "poses": poses}, {}

    def _parts(self, header, arrays):
        rig = self.rig
        floor_z = rig["desk_z"] + rig["tray_floor_z"]  # ``RigConfig.floor_z``, in the base frame
        rgb = np.asarray(Image.open(io.BytesIO(arrays["rgb_jpeg"].tobytes())).convert("RGB"))
        k, rot, pos = _camera(header["camera"])
        # ponytail: the tray region is its axis-aligned interior and the floor one plane, so
        # tray_lean_deg is unread. Model the leaned floor if the tray read needs it (task 9).
        cx, cy = rig["tray_centre"]
        hx, hy = rig["tray_interior"][0] / 2, rig["tray_interior"][1] / 2
        region = (cx - hx, cx + hx, cy - hy, cy + hy)
        # ``look`` asks for the parts beside the region too, to say that they lie outside. The loop does
        # not: each prompt takes time.
        m = float(header.get("margin", 0.0))
        wide = (region[0] - m, region[1] + m, region[2] - m, region[3] + m)
        if self.reader is not None:
            found = self.reader.parts(rgb, k, rot, pos, floor_z)
            return self._read(found, region, wide), {}
        corners = np.array(
            [(x, y, z) for x in wide[:2] for y in wide[2:] for z in (floor_z, floor_z + 0.03)]
        )
        px = rules.project(corners, k, rot, pos)
        h, w = rgb.shape[:2]
        x0, y0 = np.maximum(np.floor(px.min(0)) - CROP_MARGIN_PX, 0).astype(int)
        x1 = min(int(np.ceil(px[:, 0].max())) + CROP_MARGIN_PX, w)
        y1 = min(int(np.ceil(px[:, 1].max())) + CROP_MARGIN_PX, h)
        # a brick of width w holds a point of a grid of w / sqrt(2) at every angle
        width = min((w for _, w in rig.get("parts") or ()), default=0.0)
        cell = max(rules.PROMPT_GRID_M, width / 2**0.5)
        prompts = rules.floor_prompts(wide, floor_z + rules.BRICK_HEIGHT_M / 2, cell)
        points = rules.project(prompts, k, rot, pos) - [x0, y0]
        points = points[((points >= 0) & (points < [x1 - x0, y1 - y0])).all(axis=1)]
        if not len(points):
            return _error("no_tray", "the frame does not show the tray")
        masks, scores = self.segmenter.masks(
            rgb[y0:y1, x0:x1], points, min_score=rules.MASK_SCORE_MIN
        )
        detections, outside = [], []
        distinct = rules.distinct_masks(masks, scores)
        # the shadow beside a part, or a part that another one covers. A brick's own mask often takes
        # its shadow too, which moves the brick by 6 mm
        sliver = np.zeros(masks.shape[1:], bool)
        full = [i for i in distinct if rules.mask_fill(masks[i]) >= rules.MASK_FILL_MIN]
        for i in set(distinct) - set(full):
            sliver |= masks[i]
        for i in full:
            pixels = np.argwhere(masks[i] & ~sliver) + [y0, x0]
            if not len(pixels):
                continue
            det = rules.cut_detection(pixels, rgb, k, rot, pos, floor_z, rig.get("parts") or ())
            # a tall box, or the arm, that stands behind the tray region in the picture gets prompts
            # too: what is found there projects outside the region
            size = rules.catalogue_size(det["size"])
            if size and rules.is_part(det["size"]):
                if not rules.in_region(det["centre"], region):
                    outside.append([float(v) for v in det["centre"][:2]])
                    continue
                det |= {"size": size, "cls": rules.classify(size)}
                detections.append(det | {"score": min(float(scores[i]), 1.0)})
        return {"type": "parts", "detections": detections, "outside": outside}, {}

    def _read(self, found: list[dict], region, wide) -> dict:
        """The ``parts`` reply from the trained reader's ``found`` (``reader.Reader``). A part that
        the camera sees less than half of is ``buried``: no place to take it by yet, and a later look
        sees more of it. One that is read as leaning counts as level, as with the segmenter: the
        network read 3 of 4 bricks on their side so on the first arm's rig, and the arm took all
        four. The rig has a box for each of ``proto.PART_CLASSES``, and a part of another kind goes
        by its outline."""
        detections, outside, buried = [], [], []
        for p in found:
            xy, size = p["centre"][:2], p["size"]
            if not rules.in_region(xy, wide):
                continue
            if not rules.in_region(xy, region):
                outside.append(xy)
            elif p["seen"] < READER_SEEN_MIN:
                buried.append(xy)
            else:
                half = p["yaw"] / 2
                cls = p["kind"] if p["kind"] in proto.PART_CLASSES else rules.classify(size)
                det = {"centre": p["centre"], "quat": [math.cos(half), 0.0, 0.0, math.sin(half)]}
                detections.append(det | {"size": size, "cls": cls, "score": p["score"]})
        return {"type": "parts", "detections": detections, "outside": outside, "buried": buried}

    def _wrist(self, header, arrays):
        rgb = arrays["wrist_rgb"]
        k, rot, pos = _camera(header["camera"])
        prior, size = header["prior"], header["size"]
        h, w = rgb.shape[:2]
        reach = max(size[0], size[1]) / 2 + WRIST_CROP_MARGIN_M
        prompts = rules.wrist_prompts(prior, size)
        ends = (-reach, reach)
        ring = [(prior[0] + a, prior[1] + b, prompts[0, 2]) for a in ends for b in ends]
        world = np.concatenate([prompts, ring])
        if ((world - pos) @ rot[:, 2]).min() <= 0:  # behind the camera
            return {"type": "wrist", "look": None}, {}
        px = rules.project(world, k, rot, pos)
        points, ring = px[: len(prompts)], px[len(prompts) :]
        points = points[((points >= 0) & (points < [w, h])).all(axis=1)]
        if not len(points):
            return {"type": "wrist", "look": None}, {}
        x0, y0 = np.clip(np.floor(ring.min(0)), 0, [w - 1, h - 1]).astype(int)
        x1, y1 = np.clip(np.ceil(ring.max(0)), 1, [w, h]).astype(int)
        crop = np.ascontiguousarray(rgb[y0:y1, x0:x1])
        cells = []
        for mask in self.segmenter.masks(crop, points - [x0, y0])[0]:
            rows, cols = np.nonzero(mask)
            # a mask that reaches the crop's edge is the desk, or a part that is only half in view
            if len(rows) and not (mask[[0, -1]].any() or mask[:, [0, -1]].any()):
                cells.append(np.stack([rows + y0, cols + x0], axis=-1))
        look = rules.wrist_look(cells, k, rot, pos, prior, size)
        return {"type": "wrist", "look": look}, {}


class TokenArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        print("WORKER_FAIL " + json.dumps({"reason": f"usage: {message}"}), flush=True)
        os._exit(2)


def main(argv=None) -> int:
    import zmq

    parser = TokenArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", default="tcp://127.0.0.1:5600")
    parser.add_argument("--rig", required=True, help="the rig JSON")
    parser.add_argument("--model", default="facebook/sam2.1-hiera-small")
    parser.add_argument(
        "--reader",
        nargs="+",
        help="weights of train_reader.py: the trained reader answers ``parts``, from the mean of "
        "the networks when there are more than one",
    )
    args = parser.parse_args(argv)
    try:
        rig = json.loads(Path(args.rig).read_text())
        trained = reader.Reader(args.reader) if args.reader else None
        worker = Worker(Segmenter(args.model), rig, trained)
        socket = zmq.Context.instance().socket(zmq.REP)
        socket.bind(args.endpoint)
        print(
            "WORKER_READY " + json.dumps({"worker_id": WORKER_ID, "model": args.model}), flush=True
        )
        while True:
            header, arrays = proto.recv_message(socket)
            reply, out = worker.handle(header, arrays)
            proto.send_message(socket, reply, out)
            if header.get("type") == "shutdown":
                break
        print("WORKER_OK " + json.dumps({"calls": worker.calls}), flush=True)
        return 0
    except BaseException as err:  # noqa: BLE001  includes Ctrl-C: the token line is the contract
        traceback.print_exc(file=sys.stderr)
        reason = (
            "interrupted" if isinstance(err, KeyboardInterrupt) else f"{type(err).__name__}: {err}"
        )
        print("WORKER_FAIL " + json.dumps({"reason": reason}), flush=True)
        return 1


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    os._exit(code)
