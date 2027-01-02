"""The brick reader's view, labels and decoding (perception_stack/reader.py), and the scenes of its
training set (scripts/mj_reader_set.py)."""

import importlib.util
import math
import random
from pathlib import Path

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
    assert reader.snap((0.0318, 0.0158, 0.0032)) == pytest.approx(
        [0.0318, 0.0158, 0.0032]
    )  # a plate


def test_the_reader_reads_its_saved_weights(tmp_path):
    pytest.importorskip("torchvision")
    net = reader.net(pretrained=False)
    torch.save({"net": net.half().state_dict(), "heads": reader.HEADS}, tmp_path / "r.pt")
    k, rot, pos = _camera()
    found = reader.Reader(tmp_path / "r.pt", "cpu").parts(
        np.zeros((480, 640, 3), np.uint8), k, rot, pos, 0.0
    )
    assert isinstance(found, list)
    torch.save({"net": net.state_dict(), "heads": {"heat": 1}}, tmp_path / "old.pt")
    with pytest.raises(ValueError, match="other heads"):
        reader.Reader(tmp_path / "old.pt", "cpu")
