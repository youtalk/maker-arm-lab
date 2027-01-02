"""The brick reader's view, labels, targets and decoding (perception_stack/reader.py and
train_reader.py), and the scenes of its training set (scripts/mj_reader_set.py)."""

import importlib.util
import json
import math
import random
from pathlib import Path

import mujoco
import numpy as np
import pytest
import torch

from maker_arm_lab.core import layout

ROOT = Path(__file__).resolve().parents[1]


def _load(path):
    spec = importlib.util.spec_from_file_location(Path(path).stem, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


reader = _load("perception_stack/reader.py")
trainer = _load("perception_stack/train_reader.py")
EYE = (0.29, -0.58, 0.615)


def _camera():
    """A camera at ``EYE`` that looks at the middle of the view: (K, rot, pos)."""
    pos = np.array(EYE)
    z = np.array([0.2, 0.0, 0.0]) - pos
    z /= np.linalg.norm(z)
    x = np.cross(z, (0.0, 0.0, 1.0))
    x /= np.linalg.norm(x)
    k = np.array([[700.0, 0, 320.0], [0, 700.0, 240.0], [0, 0, 1.0]])
    return k, np.column_stack([x, np.cross(z, x), z]), pos


def _part(x, y, yaw=0.3, size=(0.032, 0.016, 0.0096), z=None, seen=1.0, kind="wide", state="up"):
    z = size[2] / 2 if z is None else z
    part = {"centre": [x, y, z], "size": list(size), "yaw": yaw, "seen": seen}
    return part | {"kind": kind, "state": state, "name": "brick"}


def _perfect(row):
    """The network's outputs that say exactly what the targets ask for."""
    want, g = trainer.targets(row), reader.GRID
    out = {k: torch.zeros(1, c, g * g) for k, c in reader.HEADS.items()}
    heat = torch.from_numpy(want["heat"]).clamp(1e-4, 1 - 1e-4)
    out["heat"][0, 0] = torch.logit(heat).flatten()
    cells, real = want["cells"], torch.from_numpy(want["real"]).T
    for name, rows in (("xy", (0, 2)), ("z", (2, 3)), ("size", (3, 6)), ("turn", (6, 8))):
        out[name][0][:, cells] = real[slice(*rows)]
    out["seen"][0][:, cells] = real[8:9]
    for name in ("kind", "state"):
        out[name][0][want[name], cells] = 5.0
    return {k: v.reshape(1, -1, g, g) for k, v in out.items()}


def test_the_view_shows_the_floor_where_it_lies():
    k, rot, pos = _camera()
    h = reader.view_homography(k, rot, pos, -0.03)
    for xy in ((0.2, 0.0), (0.12, 0.09), (0.3, -0.1)):
        cam = rot.T @ (np.array([*xy, -0.03]) - pos)
        want = (k @ (cam / cam[2]))[:2]
        u, v = reader.to_view(xy)
        got = h @ (u, v, 1.0)
        assert got[:2] / got[2] == pytest.approx(want)
        assert reader.to_base((u, v)) == pytest.approx(xy)


def test_rectify_samples_the_picture():
    k, rot, pos = _camera()
    rgb = np.zeros((480, 640, 3), np.uint8)
    v, u = np.mgrid[0:480, 0:640]
    rgb[..., 0], rgb[..., 1] = u * 255 / 640, v * 255 / 480
    h = reader.view_homography(k, rot, pos, 0.0)
    view = reader.rectify(rgb, h)
    for col, line in ((256, 256), (200, 300), (300, 220)):
        x, y, w = h @ (col + 0.5, line + 0.5, 1.0)
        assert view[line, col, 0] == pytest.approx(x / w * 255 / 640, abs=1.5)
        assert view[line, col, 1] == pytest.approx(y / w * 255 / 480, abs=1.5)
    far = reader.view_homography(k, rot, pos + [1.0, 0, 0], 0.0)
    assert not reader.rectify(rgb, far).any()  # beside the picture


@pytest.mark.parametrize(
    ("turn", "state", "size", "heading"),
    [
        (np.eye(3), "up", (0.032, 0.016, 0.0096), math.pi / 2),
        (np.diag([1.0, -1.0, -1.0]), "down", (0.032, 0.016, 0.0096), math.pi / 2),
        (np.array([[0, 0, 1.0], [0, 1, 0], [-1, 0, 0]]), "side", (0.032, 0.0096, 0.016), None),
    ],
)
def test_lying_tells_the_side(turn, state, size, heading):
    got = reader.lying(turn, (0.016, 0.032, 0.0096))  # the long side is body y, as in core.parts
    assert got[0] == state and got[1] == pytest.approx(size)
    if heading is not None:
        assert abs(math.sin(got[2] - heading)) < 1e-9
    c, s = math.cos(0.4), math.sin(0.4)
    leaning = np.array([[1.0, 0, 0], [0, c, -s], [0, s, c]]) @ turn
    assert reader.lying(leaning, (0.016, 0.032, 0.0096))[0] == "tilted"


def test_a_perfect_answer_is_read_back():
    parts = [
        _part(0.15, 0.05),
        _part(
            0.15 + 0.0162 * math.cos(0.3 + math.pi / 2), 0.05 + 0.0162 * math.sin(0.3 + math.pi / 2)
        ),
        _part(0.25, -0.05, yaw=-1.2, size=(0.016, 0.016, 0.0192), kind="tall", state="down"),
        _part(0.2, -0.09, size=(0.008, 0.008, 0.0096), kind="narrow"),
        _part(0.22, 0.1, z=0.02, size=(0.064, 0.016, 0.0096), state="tilted"),
    ]
    row = {"camera": EYE, "parts": [*parts, _part(0.1, -0.1, seen=0.1)]}
    found = reader.decode(_perfect(row))[0]
    assert len(found) == len(parts)
    got = trainer.score([(found, row)])
    assert got["recall"] == got["precision"] == got["footprint"] == got["kind"] == 1.0
    assert got["state"] == 1.0
    assert got["place_mm"] < 0.01 and got["size_mm"] < 0.01 and got["turn_deg"] < 0.01
    for part, f in trainer.match(found, row)[: len(parts)]:
        assert f["centre"] == pytest.approx(part["centre"], abs=1e-5)


def test_a_square_part_may_answer_either_heading():
    row = {"camera": EYE, "parts": [_part(0.2, 0.0, yaw=0.2, size=(0.0162, 0.016, 0.0096))]}
    want = trainer.targets(row)
    other = want["other"][0]
    assert other[3:6] == pytest.approx([1.6, 1.62, 0.96])
    assert other[6:8] == pytest.approx([-math.cos(0.4), -math.sin(0.4)], abs=1e-6)
    want = {k: torch.from_numpy(np.asarray(v)) for k, v in want.items()}
    want |= {k: want[k][None] for k in ("heat", "mask")}
    want["of"] = torch.zeros(len(want["cells"]), dtype=torch.long)
    out = _perfect(row)
    loss = trainer.loss_of(out, want)[1]["numbers"]
    swapped = want["other"].T
    flat = {k: v.reshape(1, v.shape[1], -1) for k, v in out.items()}
    flat["size"][0][:, want["cells"]], flat["turn"][0][:, want["cells"]] = (
        swapped[3:6],
        swapped[6:8],
    )
    assert loss < 1e-6 and trainer.loss_of(out, want)[1]["numbers"] < 1e-6


def test_lay_puts_parts_flush_and_none_into_another(monkeypatch):
    monkeypatch.setattr(layout, "TRAY_INTERIOR", (0.16, 0.2))
    maker = _load("scripts/mj_reader_set.py")
    rng = random.Random(4)
    sizes = [(0.016, 0.032)] * 12 + [(0.008, 0.008)] * 4
    poses = maker.lay(rng, sizes, 0.9)
    boxes = [maker._corners(*pose, size) for pose, size in zip(poses, sizes)]
    (x0, x1), (y0, y1) = layout.tray_bounds()
    assert all(x0 < x < x1 and y0 < y < y1 for box in boxes for x, y in box)
    near = 0
    for i, a in enumerate(boxes):
        for b in boxes[i + 1 :]:
            assert maker._apart(a, b)
            near += layout._rect_gap(a, b) < 1.3e-3
    assert near >= 8
    with pytest.raises(ValueError, match="no room"):
        maker.lay(rng, [(0.1, 0.1)] * 9, 0.5)


def test_the_network_answers_on_the_grid():
    pytest.importorskip("torchvision")
    net = reader.net(pretrained=False).eval()
    with torch.inference_mode():
        out = net(torch.zeros(1, 3, reader.SIZE, reader.SIZE))
    assert {k: tuple(v.shape[1:]) for k, v in out.items()} == {
        k: (c, reader.GRID, reader.GRID) for k, c in reader.HEADS.items()
    }


def test_snap_gives_the_bricks_true_size():
    assert reader.snap((0.0305, 0.0168, 0.0088)) == pytest.approx([0.0318, 0.0158, 0.0096])
    assert reader.snap((0.031, 0.0102, 0.0149)) == pytest.approx([0.0318, 0.0096, 0.0158])  # a side
    plate = reader.snap((0.0325, 0.0151, 0.0040))
    assert plate == pytest.approx([0.0318, 0.0158, 0.0032])
    five = [0.0398, 0.0158, 0.0096]  # no such brick: as it was read
    assert reader.snap(five) == five


@pytest.mark.parametrize(
    "read",
    [(0.0315, 0.0158, 0.0095), (0.0311, 0.0094, 0.0155), (0.0305, 0.0115, 0.0125)],
    ids=["flat", "side", "between"],
)
def test_a_two_wide_brick_is_served_as_a_flat_one(read):
    part = {"centre": [0.2, 0.0, 0.0060], "size": list(read)}
    reader.settle(part, EYE)
    assert part["size"] == pytest.approx([0.0318, 0.0158, 0.0096])
    assert part["centre"][2] == pytest.approx(0.0048)


def test_a_part_read_too_high_moves_back_along_the_ray():
    eye, true = np.array(EYE), np.array((0.20, 0.05, 0.0048))
    high = eye + (true - eye) * (eye[2] - 0.0120) / (eye[2] - true[2])
    assert math.dist(high[:2], true[:2]) > 0.006
    part = {"centre": high.tolist(), "size": [0.0318, 0.0158, 0.0096]}
    reader.settle(part, EYE)
    assert part["centre"] == pytest.approx(true.tolist())


@pytest.mark.parametrize(
    "size",
    [(0.0318, 0.0078, 0.0096), (0.0318, 0.0096, 0.0078), (0.0318, 0.0158, 0.0032)]
    + [(0.0318, 0.0158, 0.0288), (0.0158, 0.0078, 0.0096), (0.0318, 0.0318, 0.0096)]
    + [(0.0158, 0.0096, 0.0318), (0.0158, 0.0078, 0.0192)],
)
def test_another_brick_keeps_its_size(size):
    assert reader.laid_flat(size) == list(size)


def test_a_level_part_lies_on_the_floor_or_on_another():
    near = {"centre": [0.2, 0.0, 0.0075], "size": [0.0305, 0.0168, 0.0088]}
    reader.settle(near, EYE)
    assert near["centre"][2] == pytest.approx(0.0048)
    assert near["size"] == pytest.approx([0.0318, 0.0158, 0.0096])
    upper = {"centre": [0.2, 0.0, 0.0140], "size": [0.0318, 0.0158, 0.0096]}
    reader.settle(upper, EYE)
    assert upper["centre"][2] == 0.0140


def test_the_reader_reads_its_saved_weights(tmp_path):
    pytest.importorskip("torchvision")
    net = reader.net(pretrained=False)
    torch.save({"net": net.half().state_dict(), "heads": reader.HEADS}, tmp_path / "r.pt")
    k, rot, pos = _camera()
    found = reader.Reader([tmp_path / "r.pt"] * 2, "cpu").parts(
        np.zeros((480, 640, 3), np.uint8), k, rot, pos, 0.0
    )
    assert isinstance(found, list)
    torch.save({"net": net.state_dict(), "heads": {"heat": 1}}, tmp_path / "old.pt")
    with pytest.raises(ValueError, match="other heads"):
        reader.Reader([tmp_path / "old.pt"], "cpu")


def test_two_networks_outvote_one_that_is_unsure():
    outs = [
        {k: torch.zeros(1, c, reader.GRID, reader.GRID) for k, c in reader.HEADS.items()}
        for _ in range(2)
    ]
    for out in outs:
        out["heat"] -= 6.0
    outs[0]["heat"][0, 0, 40, 40], outs[1]["heat"][0, 0, 40, 40] = 3.0, -1.0  # one misses it
    outs[0]["heat"][0, 0, 90, 90], outs[1]["heat"][0, 0, 90, 90] = 0.5, -3.0  # one makes it up
    assert len(reader.decode(outs[0], reader.SCORE_MIN)[0]) == 2
    (part,) = reader.decode(reader.mean(outs), reader.SCORE_MIN)[0]
    assert part["centre"][:2] == pytest.approx(reader.to_base((162.0, 162.0)).tolist())


def test_an_empty_line_in_a_set_is_no_picture(tmp_path):
    row = {"picture": "1_00000.jpg", "parts": []}
    (tmp_path / "1.jsonl").write_text("\n" + json.dumps(row) + "\n\n")
    assert [r for _, r in trainer.Pictures([tmp_path]).rows] == [row]


def test_a_lamp_shines_where_it_is_drawn():
    maker = _load("scripts/mj_reader_set.py")
    lights = '<light name="dome"/><light name="sun" type="directional"/>'
    m = mujoco.MjModel.from_xml_string(f"<mujoco><worldbody>{lights}</worldbody></mujoco>")
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    rng, s = random.Random(0), m.light("sun").id
    lamps = [lamp for _ in range(20) for lamp in maker.light(m, rng)]
    assert min(lamp[2] for lamp in lamps) < -0.8 < -0.5 < max(lamp[2] for lamp in lamps)
    for lamp in lamps:
        maker.aim(m, d, 2.0 * lamp)
        assert np.allclose(d.light_xdir[s], lamp, atol=1e-5)
        foot = d.light_xpos[s] - d.light_xpos[s][2] / lamp[2] * lamp
        assert np.allclose(foot, (0.2, 0.0, 0.0), atol=1e-5)
    for lamp in (maker.light(m, rng, rig=True)[0] for _ in range(20)):  # a low one, towards +y
        assert lamp[1] > 0.6 and -0.75 < lamp[2] < -0.2
