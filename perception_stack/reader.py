"""The brick reader: one picture of the picking area in, every part that lies there out.

It takes the place of the prompted segmenter and the size rules of ``worker.py`` for the overhead
look. Those read one brick kind well, lose two bricks that touch and a white one on white, and
cannot tell a height. The reader learns all of that from simulated pictures
(``scripts/mj_reader_set.py``).

``rectify`` maps the camera's picture onto the floor plane first, so the network sees every camera
pose alike: ``REGION`` of the base frame at ``PX_M`` a pixel, the far side on top and +y on the
left. A part's top stands off its foot there, away from the camera, and the network learns that
shift with the part's height. The network answers on a grid of ``STRIDE`` pixels, a cell for the
middle of each part, and ``decode`` turns the cells into parts.

numpy alone at import. torch and torchvision are loaded by ``Net`` and ``decode``, so that the
simulator's client can use the view and the labels without them.
"""

from __future__ import annotations

import math

import numpy as np

REGION = (0.04, 0.36, -0.16, 0.16)
"""(x_min, x_max, y_min, y_max) of the view, m in the base frame: the printed trays and their
rims."""
PX_M = 0.000625
SIZE = 512
STRIDE = 4
GRID = SIZE // STRIDE

KINDS = ("slope", "tall", "narrow", "wide", "special", "plate", "tile", "joint", "minifig")
"""What a part is: the classes of ``core.parts.part_class``, with the special ones by their
family."""
STATES = ("up", "down", "side", "tilted")
"""How it lies: on its base, with its underside up, on a side, or leaning on something."""
LEVEL_COS = math.cos(math.radians(8.0))
"""A part within this angle of one of its own axes lies flat on that axis."""

HEADS = {"heat": 1, "xy": 2, "z": 1, "size": 3, "turn": 2, "seen": 1}
HEADS |= {"kind": len(KINDS), "state": len(STATES)}
"""The channels of each output. ``xy`` is the way in mm from the cell's own middle to the part's
centre over the floor, ``z`` that centre's height in mm, ``size`` (length, width, height) as it lies
in mm, ``turn`` the cosine and sine of twice the heading of its length, ``seen`` the share of it
that the camera sees."""
MM_SCALE = 10.0
"""The lengths are learned in units of this many mm."""


def view_homography(k, rot, pos, floor_z: float) -> np.ndarray:
    """H with ``image_pixel ~ H @ view_pixel`` for the points of the floor z = ``floor_z``, in
    continuous pixels (the middle of the first one is 0.5). ``k`` is the picture's row-major 3x3 K
    in that convention, and ``rot`` and ``pos`` its camera's pose, world from camera, z forward."""
    k = np.asarray(k, dtype=np.float64).reshape(3, 3)
    rot, pos = np.asarray(rot, dtype=np.float64), np.asarray(pos, dtype=np.float64)
    plane = np.column_stack([(1.0, 0, 0), (0, 1.0, 0), np.array((0.0, 0.0, floor_z)) - pos])
    world = np.array([[0.0, -PX_M, REGION[1]], [-PX_M, 0.0, REGION[3]], [0.0, 0.0, 1.0]])
    return k @ rot.T @ plane @ world


def rectify(rgb: np.ndarray, homography: np.ndarray, size: int = SIZE) -> np.ndarray:
    """The (size, size, 3) uint8 view of the (H, W, 3) uint8 ``rgb``, bilinear, black beside it."""
    h, w = rgb.shape[:2]
    u, v = np.meshgrid(np.arange(size) + 0.5, np.arange(size) + 0.5)
    src = homography @ np.stack([u.ravel(), v.ravel(), np.ones(size * size)])
    x, y = src[0] / src[2] - 0.5, src[1] / src[2] - 0.5
    inside = (src[2] * np.sign(src[2].sum()) > 0) & (x >= 0) & (y >= 0) & (x < w - 1) & (y < h - 1)
    x, y = np.where(inside, x, 0.0), np.where(inside, y, 0.0)
    x0, y0 = x.astype(np.intp), y.astype(np.intp)
    fx, fy = (x - x0)[:, None].astype(np.float32), (y - y0)[:, None].astype(np.float32)
    flat, at = rgb.reshape(-1, 3), y0 * w + x0
    top = flat[at] * (1 - fx) + flat[np.minimum(at + 1, h * w - 1)] * fx
    low = np.minimum(at + w, h * w - 1)
    bottom = flat[low] * (1 - fx) + flat[np.minimum(low + 1, h * w - 1)] * fx
    out = np.where(inside[:, None], top * (1 - fy) + bottom * fy, 0.0)
    return np.round(out).astype(np.uint8).reshape(size, size, 3)


def to_view(xy) -> np.ndarray:
    """View pixels (u, v) of (..., 2) points of the floor in the base frame."""
    xy = np.asarray(xy, dtype=np.float64)
    return np.stack([(REGION[3] - xy[..., 1]) / PX_M, (REGION[1] - xy[..., 0]) / PX_M], axis=-1)


def to_base(uv) -> np.ndarray:
    """The inverse of ``to_view``."""
    uv = np.asarray(uv, dtype=np.float64)
    return np.stack([REGION[1] - uv[..., 1] * PX_M, REGION[3] - uv[..., 0] * PX_M], axis=-1)


def lying(rot, size) -> tuple[str, list[float], float]:
    """(state, (length, width, height) as it lies, heading of the length) of a part of the body
    extents ``size`` at the orientation ``rot`` (3, 3). A leaning part keeps its body extents, the
    one nearest to the vertical as its height."""
    rot = np.asarray(rot, dtype=np.float64)
    a = int(np.abs(rot[2]).argmax())
    if abs(rot[2, a]) < LEVEL_COS:
        state = "tilted"
    else:
        state = "side" if a != 2 else ("up" if rot[2, 2] > 0 else "down")
    flat = sorted((i for i in range(3) if i != a), key=lambda i: -size[i])
    heading = math.atan2(rot[1, flat[0]], rot[0, flat[0]])
    return state, [float(size[flat[0]]), float(size[flat[1]]), float(size[a])], heading


def middle_in_view(centre, camera_pos) -> np.ndarray:
    """The view pixel where a camera at ``camera_pos`` sees the point ``centre``, both with z over
    the floor."""
    centre, eye = np.asarray(centre, dtype=np.float64), np.asarray(camera_pos, dtype=np.float64)
    return to_view(eye[:2] + (centre[:2] - eye[:2]) * eye[2] / (eye[2] - centre[2]))


def net(pretrained: bool = True):
    """The network: an ImageNet ResNet-34 whose last three stages are brought back to ``STRIDE``,
    and one 1x1 head per entry of ``HEADS``. (N, 3, SIZE, SIZE) in 0..1 to a dict of (N, C, GRID,
    GRID)."""
    import torch
    from torch import nn
    from torchvision.models import ResNet34_Weights, resnet34

    class Up(nn.Module):
        def __init__(self, deep, skip, out):
            super().__init__()
            self.mix = nn.Sequential(
                nn.Conv2d(deep + skip, out, 3, padding=1, bias=False),
                nn.BatchNorm2d(out),
                nn.ReLU(inplace=True),
                nn.Conv2d(out, out, 3, padding=1, bias=False),
                nn.BatchNorm2d(out),
                nn.ReLU(inplace=True),
            )

        def forward(self, x, skip):
            x = nn.functional.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)
            return self.mix(torch.cat([x, skip], dim=1))

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            b = resnet34(weights=ResNet34_Weights.IMAGENET1K_V1 if pretrained else None)
            self.stem = nn.Sequential(b.conv1, b.bn1, b.relu, b.maxpool)
            self.stages = nn.ModuleList([b.layer1, b.layer2, b.layer3, b.layer4])
            self.ups = nn.ModuleList([Up(512, 256, 256), Up(256, 128, 128), Up(128, 64, 128)])
            self.trunk = nn.Sequential(nn.Conv2d(128, 128, 3, padding=1), nn.ReLU(inplace=True))
            self.head = nn.Conv2d(128, sum(HEADS.values()), 1)
            nn.init.zeros_(self.head.bias)
            self.head.bias.data[0] = -4.0  # few cells hold a part
            self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
            self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        def forward(self, x):
            x = self.stem((x - self.mean) / self.std)
            maps = []
            for stage in self.stages:
                x = stage(x)
                maps.append(x)
            for up, skip in zip(self.ups, maps[-2::-1]):
                x = up(x, skip)
            return dict(zip(HEADS, self.head(self.trunk(x)).split(list(HEADS.values()), dim=1)))

    return Net()


def decode(out: dict, score_min: float = 0.35, most: int = 80) -> list[list[dict]]:
    """The parts of each picture of a batch of the network's outputs, the surest first. A part is
    the cell that no neighbour beats: {centre (x, y, z over the floor), size, yaw, kind, state,
    lean, seen, score}, in m and radians. ``lean`` is how sure the network is that it is tilted."""
    import torch

    heat = out["heat"].float().sigmoid()
    peak = heat * (torch.nn.functional.max_pool2d(heat, 3, 1, 1) == heat)
    score, at = peak.flatten(1).topk(most)
    rows = {k: v.float().flatten(2) for k, v in out.items()}
    pictures = []
    for n in range(len(score)):
        keep = score[n] >= score_min
        cells, scores = at[n][keep], score[n][keep].tolist()
        v = {k: r[n][:, cells].cpu().numpy() for k, r in rows.items()}
        cells = cells.cpu().numpy()
        uv = np.stack([cells % GRID + 0.5, cells // GRID + 0.5], axis=-1) * STRIDE
        xy = to_base(uv) + v["xy"].T * MM_SCALE * 1e-3
        parts = []
        for i, s in enumerate(scores):
            size = [float(max(a, 0.1)) * MM_SCALE * 1e-3 for a in v["size"][:, i]]
            parts.append(
                {
                    "centre": [float(xy[i, 0]), float(xy[i, 1]), float(v["z"][0, i]) * 0.01],
                    "size": size,
                    "yaw": 0.5 * math.atan2(v["turn"][1, i], v["turn"][0, i]),
                    "kind": KINDS[int(v["kind"][:, i].argmax())],
                    "state": STATES[int(v["state"][:, i].argmax())],
                    "lean": _share(v["state"][:, i], STATES.index("tilted")),
                    "seen": float(np.clip(v["seen"][0, i], 0.0, 1.0)),
                    "score": float(s),
                }
            )
        pictures.append(parts)
    return pictures


def _share(logits: np.ndarray, i: int) -> float:
    """The softmax of ``logits`` at ``i``."""
    up = np.exp(logits - logits.max())
    return float(up[i] / up.sum())


STUD_M, CLEARANCE_M, LAYER_M = 0.008, 0.0002, 0.0096
SNAP_M = 0.003
"""How far a size may be from a brick's to be taken for it: all three sides together."""
_LENGTHS = (1, 2, 3, 4, 6, 8)  # no brick is 5 or 7 studs long
_BRICKS = [(n, w, h) for w in (1, 2, 4) for n in _LENGTHS if n >= w for h in (1 / 3, 1, 2, 3, 5)]
BRICKS_M = np.array(
    [(n * STUD_M - CLEARANCE_M, w * STUD_M - CLEARANCE_M, h * LAYER_M) for n, w, h in _BRICKS]
)
"""(length, width, height) of the plates and the box bricks on their base."""
SCORE_MIN = 0.5
"""The least score of a part on the rig. In 16 looks at 77 bricks on the first arm's rig the mean of
two networks found 74 of them within 10 mm, and two that were not there (2027-01-02)."""
SETTLE_M = 0.008
"""How far off half its height a part's middle may be read and still be taken to lie on the floor. On
the first arm's rig 7 of 82 answers were read 4 to 8 mm too high (2027-01-02), all of them of bricks
on the floor. A brick on another one has its middle 9.6 mm higher. A plate under a brick lifts it by
3.2 mm, and a hand that is that much too low still closes on it."""


def snap(size) -> list[float]:
    """The true (length, width, height) of the brick that a read size is nearest to, in the order it
    lies, or the read size where none is near. The policy learned true sizes: the jaws close to the
    served one."""
    size = np.asarray(size, dtype=np.float64)
    best, off = size, SNAP_M
    for turn in ((0, 1, 2), (0, 2, 1), (1, 2, 0)):  # on its base, on its long side, on its end
        lying = BRICKS_M[:, turn]
        lying = np.column_stack([np.sort(lying[:, :2], axis=1)[:, ::-1], lying[:, 2]])
        far = np.linalg.norm(lying - size, axis=1)
        if far.min() < off:
            best, off = lying[far.argmin()], far.min()
    return [float(v) for v in best]


TWO_WIDE_M = (0.0158, 0.0096)
"""The width and the height of a brick two studs wide that lies flat."""


def laid_flat(size) -> list[float]:
    """The size of a brick two studs wide as if it lay flat, also where it is read on its side or in
    between, and any other size as it is.

    The rig's soft pictures do not tell the two apart: the two networks read 5 of 8 bricks on their
    side right there, and some flat ones in between (2027-01-02). So the jaws come down open for the
    wider of the two, and the loop's ``close_on`` shuts them further on a brick on its side. All five
    grips that were surely of such a brick in the last runs of 2027-01-01 held that way."""
    length, width, height = size
    if not 0.0086 < min(width, height) <= max(width, height) < 0.0172:
        return list(size)  # one stud wide, a plate, a tall or a four wide brick
    if abs(width + height - sum(TWO_WIDE_M)) > SNAP_M or length < TWO_WIDE_M[0] - SNAP_M:
        return list(size)
    return [length, *TWO_WIDE_M]


def settle(part: dict, eye) -> None:
    """Give a part of ``decode`` its true size, and put it on the floor if it is read near it. ``eye``
    is the camera's place, its z over the floor too. The part moves along the camera's ray: the
    network sees well where a part is in the picture, so one that it reads 7 mm too high is about
    6 mm beside its place as well."""
    part["size"] = snap(laid_flat(part["size"]))
    centre, half = part["centre"], part["size"][2] / 2
    if abs(centre[2] - half) < SETTLE_M:
        share = (centre[2] - half) / (eye[2] - centre[2])
        part["centre"] = [c - float(e - c) * share for c, e in zip(centre[:2], eye)] + [half]


def mean(outs: list[dict]) -> dict:
    """The mean of the outputs of several networks for one batch: one network misses a part, or sees
    one that is not there, where another one does not."""
    return {k: sum(o[k].float() for o in outs) / len(outs) for k in HEADS}


class Reader:
    """The trained networks behind one call: a picture and its camera in, the parts out. With more
    than one of ``paths`` the parts are read from the ``mean`` of their outputs."""

    def __init__(self, paths, device: str = "cuda", score_min: float = SCORE_MIN):
        import torch

        self.nets, self.device, self.score_min = [], device, score_min
        for path in paths:
            saved = torch.load(path, map_location=device, weights_only=True)
            if saved["heads"] != HEADS:
                raise ValueError(f"{path} was trained for other heads: {saved['heads']}")
            one = net(pretrained=False)
            one.load_state_dict(saved["net"])
            self.nets.append(one.to(device).eval())

    def parts(self, rgb: np.ndarray, k, rot, pos, floor_z: float) -> list[dict]:
        """``decode``'s parts of the (H, W, 3) uint8 ``rgb``, their sizes snapped and their centres
        in the base frame. A part that is read near the floor lies on it."""
        import torch

        view = rectify(rgb, view_homography(k, rot, pos, floor_z))
        x = torch.from_numpy(view).to(self.device).permute(2, 0, 1)[None].float() / 255
        with (
            torch.inference_mode(),
            torch.autocast(self.device, torch.bfloat16, enabled=self.device == "cuda"),
        ):
            found = decode(mean([one(x) for one in self.nets]), self.score_min)[0]
        eye = (pos[0], pos[1], pos[2] - floor_z)
        for p in found:
            settle(p, eye)
            p["centre"][2] += floor_z
        return found
