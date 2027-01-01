"""The overhead camera's place at a look, from edges that stand still to the arm (``real.stand``)."""

import json
import subprocess
import sys
from dataclasses import replace

import numpy as np
import pytest

from helpers import ROOT, load_script
from maker_arm_lab.real import stand
from maker_arm_lab.real.camera_model import Pinhole, Pose
from maker_arm_lab.real.rig import RigConfig
from maker_arm_lab.real.stand import StandReference, _pixels, _turn

cv2 = pytest.importorskip("cv2")  # of the group `real`

CAMERA = Pinhole(1920, 1080, 685.3, 685.6, 946.4, 564.2)
POSE = Pose.from_pos_quat((0.289, -0.578, 0.584), (0.376445, -0.926385, -0.005257, 0.00856))
SHELF_Z = -0.034
BRICKS = np.array([[0.18, 0.05, SHELF_Z], [0.20, -0.03, SHELF_Z], [0.21, -0.18, SHELF_Z]])
CORNERS = [(-0.05, -0.45), (0.40, -0.45), (0.40, 0.40), (-0.05, 0.40)]


def picture(pose, hide=None):
    """The shelf, a bright plate with a dark one on it, from ``pose``, and a box over ``hide``."""
    grey = np.full((1080, 1920), 40, np.uint8)
    for corners, light in ((CORNERS, 170), ([(0.05, -0.2), (0.3, -0.2), (0.3, 0.2)], 90)):
        world = np.array([[x, y, SHELF_Z] for x, y in corners])
        px = _pixels(CAMERA, world, pose.rot, pose.pos)
        cv2.fillPoly(grey, [np.round(px * 16).astype(np.int32)], light, cv2.LINE_AA, 4)
    if hide is not None:
        cv2.rectangle(grey, hide[:2], hide[2:], 0, -1)
    return grey


@pytest.fixture(scope="module")
def reference():
    points, normals = [], []
    for a, b in zip(CORNERS, CORNERS[1:] + CORNERS[:1]):
        t = np.linspace(0.05, 0.95, 60)[:, None]
        edge = np.hstack([np.array(a) * (1 - t) + np.array(b) * t, np.full((60, 1), SHELF_Z)])
        px = _pixels(CAMERA, edge, POSE.rot, POSE.pos)
        along = px[-1] - px[0]
        points.append(edge)
        normals.append(np.tile([-along[1], along[0]] / np.linalg.norm(along), (60, 1)))
    points = np.concatenate(points)
    pixels = _pixels(CAMERA, points, POSE.rot, POSE.pos)
    seen = ((pixels > 30) & (pixels < [1890, 1050])).all(axis=1)
    return StandReference.take(
        picture(POSE), points[seen], pixels[seen], np.concatenate(normals)[seen]
    )


def off_mm(pose, true):
    """How far places on the shelf that ``true`` sees are off when ``pose`` reads them."""
    px = _pixels(CAMERA, BRICKS, true.rot, true.pos)
    k = np.array(CAMERA.ros_k()).reshape(3, 3)
    ray = np.c_[(px - k[:2, 2]) / k[[0, 1], [0, 1]], np.ones(len(px))] @ pose.rot.T
    read = pose.pos + ray * ((SHELF_Z - pose.pos[2]) / ray[:, 2:])
    return 1000 * np.abs(read - BRICKS).max()


BENT = Pose(POSE.rot @ _turn(np.array([0.006, -0.007, 0.004])), POSE.pos + [0.003, -0.002, 0.001])


def test_a_bent_stand_is_found_again(reference):
    assert off_mm(POSE, BENT) > 6.0
    pose, moved = reference.fit(picture(BENT), CAMERA, POSE)
    assert off_mm(pose, BENT) < 1.0 and 4.0 < moved < 12.0


def test_a_still_camera_stays(reference):
    pose, moved = reference.fit(picture(POSE), CAMERA, POSE)
    assert off_mm(pose, POSE) < 0.1 and moved < 0.1


def test_the_arm_over_a_part_of_the_edges_does_not_pull(reference):
    pose, _ = reference.fit(picture(BENT, hide=(300, 300, 800, 700)), CAMERA, POSE)
    assert off_mm(pose, BENT) < 1.5


def _changed(reference, share):
    """``reference`` with other things at ``share`` of its points since the calibration: the edge that
    a picture shows there lies 5 to 14 px beside its own. Also which points these are."""
    rng = np.random.default_rng(0)
    n = len(reference.points)
    other = np.zeros(n, bool)
    other[rng.permutation(n)[: round(share * n)]] = True
    off = other * rng.uniform(5.0, 14.0, n) * rng.choice([-1, 1], n)
    return replace(reference, pixels=reference.pixels + off[:, None] * reference.normals), other


def test_the_points_that_stay_take_the_picture_that_all_of_them_refuse(reference):
    twice = StandReference(*(np.concatenate([v, v]) for v in vars(reference).values()))
    worn, other = _changed(twice, 0.52)
    assert worn.fit(picture(BENT), CAMERA, POSE) is None
    half = worn.still([picture(POSE), picture(BENT)], CAMERA, POSE)
    assert 0.9 * (~other).sum() < len(half.points) <= (~other).sum()
    assert np.isin(half.pixels[:, 0], worn.pixels[~other, 0]).all()
    pose, _ = half.fit(picture(BENT), CAMERA, POSE)
    assert off_mm(pose, BENT) < 1.0


def test_a_hidden_point_is_no_reason_to_drop_it(reference):
    hidden = picture(POSE, hide=(300, 300, 800, 700))
    assert len(reference.still([hidden], CAMERA, POSE).points) < len(reference.points)
    kept = reference.still([picture(POSE), hidden, hidden], CAMERA, POSE)
    again = reference.still([picture(POSE), picture(POSE), hidden], CAMERA, POSE)
    assert len(kept.points) < 0.9 * len(reference.points) < 0.98 * len(again.points)


def test_too_few_points_that_stay_make_no_reference(reference):
    with pytest.raises(ValueError, match="points, and a look"):
        _changed(reference, 0.7)[0].still([picture(POSE)], CAMERA, POSE)


def test_a_picture_without_the_edges_gives_nothing(reference):
    assert reference.fit(np.full((1080, 1920), 90, np.uint8), CAMERA, POSE) is None


def test_the_file_keeps_the_reference(reference, tmp_path):
    reference.save(tmp_path / "ref.npz")
    again = StandReference.load(tmp_path / "ref.npz")
    assert np.array_equal(again.profiles, reference.profiles)


BANDS = ["--band=-0.1,0.45,-0.5,-0.4", "--band=0.35,0.45,-0.4,0.35", "--band=-0.1,0,-0.4,0.35"]
"""Three rims of the drawn shelf. The dark plate on it may move, so no band has it."""


def _script(tmp_path, *args):
    """The token line of ``scripts/real_stand_reference.py`` on the drawn shelf, and its exit code."""
    rig = RigConfig(
        overhead_k=CAMERA.ros_k(),
        overhead_size=(CAMERA.width, CAMERA.height),
        overhead_pos=tuple(POSE.pos),
        overhead_quat=POSE.quat(),
        desk_z=SHELF_Z,
    )
    (tmp_path / "rig.json").write_text(rig.to_json())
    for name, pose in (("still", POSE), ("bent", BENT)):
        cv2.imwrite(str(tmp_path / f"{name}.png"), picture(pose))
    out = subprocess.run(
        [sys.executable, str(ROOT / "scripts/real_stand_reference.py"), "--rig", "rig.json", *args],
        cwd=tmp_path, capture_output=True, text=True, timeout=120, check=False,
    )  # fmt: skip
    (line,) = out.stdout.strip().splitlines()
    return line.split(" ", 1), out.returncode


def test_the_script_makes_a_reference_that_finds_a_bent_stand(tmp_path):
    (token, result), code = _script(
        tmp_path, "--picture", "still.png", "--out", "ref.npz", *BANDS,
        "--check", "still.png", "bent.png",
    )  # fmt: skip
    assert (token, code) == ("STAND_REF_OK", 0)
    checks = json.loads(result)["checks"]
    assert checks["still.png"] == 0.0 and 4.0 < checks["bent.png"] < 12.0
    reference = StandReference.load(tmp_path / "ref.npz")
    # Each point lies at a rim. One pixel is up to 3.1 mm of the shelf at its far end.
    edges = [np.abs(reference.points[:, 0] - x) for x in (-0.05, 0.40)]
    edges += [np.abs(reference.points[:, 1] - y) for y in (-0.45, 0.40)]
    assert np.min(edges, axis=0).max() < 0.007
    pose, _ = reference.fit(picture(BENT), CAMERA, POSE)
    assert off_mm(pose, BENT) < 1.0


def test_the_script_keeps_the_points_that_stay(tmp_path):
    _script(tmp_path, "--picture", "still.png", "--out", "ref.npz", *BANDS)
    (token, result), code = _script(
        tmp_path, "--still", "ref.npz", "--check", "still.png", "bent.png", "--out", "kept.npz"
    )
    assert (token, code) == ("STAND_REF_OK", 0) and json.loads(result)["checks"]["still.png"] == 0.0
    kept, first = (StandReference.load(tmp_path / name) for name in ("kept.npz", "ref.npz"))
    assert len(kept.points) == json.loads(result)["points"] > 0.8 * len(first.points)


@pytest.mark.parametrize(
    ("args", "code", "reason"),
    [
        (["--picture", "still.png", "--out", "ref.npz"], 2, "usage"),
        (["--picture", "still.png", "--out", "ref.npz", "--band=0.4,0.3,0,1"], 2, "usage"),
        (["--picture", "none.png", "--out", "ref.npz", *BANDS], 1, "none.png is no picture"),
        (["--picture", "still.png", "--out", "rig.json", *BANDS], 1, "output"),
        (["--out", "ref.npz", *BANDS], 1, "rig"),  # no picture and no camera
        (["--still", "old.npz", "--out", "ref.npz", *BANDS], 2, "usage"),
        (["--still", "old.npz", "--out", "ref.npz"], 1, "pictures"),
        (["--picture", "still.png", "--out", "ref.npz", "--band=0.1,0.2,0.3,0.35"], 1, "no edge"),
        # One rim alone: the camera could slide along it.
        (["--picture", "still.png", "--out", "ref.npz", "--per_band", "400", "--band=0.35,0.45,-0.4,0.35"], 1, "one way"),
    ],
)  # fmt: skip
def test_the_script_says_why_it_made_no_reference(tmp_path, args, code, reason):
    (token, result), exit_code = _script(tmp_path, *args)
    assert (token, exit_code) == ("STAND_REF_FAIL", code) and reason in result
    assert not (tmp_path / "ref.npz").exists()


def test_the_script_takes_the_picture_from_the_rigs_camera(tmp_path, monkeypatch):
    from maker_arm_lab.real import uvc

    class Camera:
        def __init__(self, device, size, on_frame, fourcc, name):
            assert (device, size) == ("/dev/the_camera", (CAMERA.width, CAMERA.height))
            self.on_frame = on_frame

        def start(self):
            self.on_frame(cv2.cvtColor(picture(POSE), cv2.COLOR_GRAY2BGR), 0)

        def close(self):
            pass

    monkeypatch.setattr(uvc, "UvcReader", Camera)
    _script(tmp_path)  # writes the rig; the call itself ends with a usage error
    rig = json.loads((tmp_path / "rig.json").read_text()) | {"overhead_device": "/dev/the_camera"}
    (tmp_path / "rig.json").write_text(json.dumps(rig))
    script = load_script("real_stand_reference")
    args = ["--rig", str(tmp_path / "rig.json"), "--out", str(tmp_path / "ref.npz"), *BANDS]
    assert script.main(args) == 0
    assert (tmp_path / "ref.npz").exists() and (tmp_path / "ref.jpg").exists()


def test_a_profile_is_what_its_own_places_in_the_picture_give():
    """The fit reads each place across an edge once for all shifts. Every profile is still the one
    that reading its own shift alone gives."""
    rng = np.random.default_rng(0)
    grey = cv2.GaussianBlur(rng.uniform(0, 255, (200, 300)).astype(np.float32), (0, 0), 2.0)
    at = rng.uniform(60, 140, (20, 2))
    angle = rng.uniform(0, 2 * np.pi, 20)
    normals = np.c_[np.cos(angle), np.sin(angle)]
    together = stand._profiles(grey, at, normals, stand.SEARCH_PX)
    assert together.shape == (len(stand.SEARCH_PX), 20, len(stand.ACROSS))
    for s in (0, 17, len(stand.SEARCH_PX) - 1):
        alone = stand._profiles(grey, at, normals, stand.SEARCH_PX[s : s + 1])[0]
        np.testing.assert_allclose(together[s], alone, atol=1e-3)
