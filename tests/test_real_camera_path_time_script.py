"""real_camera_path_time.py on a small made-up rig: the two paths, the bars, the token."""

import json
import subprocess
import sys

import numpy as np
import pytest

from helpers import ROOT, load_script
from maker_arm_lab.real.rig import RigConfig

cv2 = pytest.importorskip("cv2")

SCRIPT = ROOT / "scripts" / "real_camera_path_time.py"
path_time = load_script(SCRIPT)

K = (300.0, 0.0, 319.5, 0.0, 300.0, 239.5, 0.0, 0.0, 1.0)


@pytest.fixture
def rig(tmp_path):
    """A rig with two calibrated 640x480 cameras: fast enough for a test."""
    config = RigConfig(
        overhead_device="/dev/video9",
        overhead_size=(640, 480),
        overhead_k=K,
        overhead_dist=(-0.1, 0.01, 0.0, 0.0, 0.0),
        wrist_size=(640, 480),
        wrist_k=K,
        wrist_dist=(-0.1, 0.01, 0.0, 0.0, 0.0),
    )
    path = tmp_path / "rig.json"
    path.write_text(json.dumps({k: v for k, v in vars(config).items() if v is not None}))
    return str(path)


def args(*argv):
    return path_time.build_parser().parse_args(argv)


def test_both_paths_are_timed_and_their_views_compared(rig):
    summary = path_time.run(args("--rig", rig, "--frames", "3"))
    over, wrist = summary["overhead"], summary["wrist"]
    assert summary["pass"] and over["camera"] == [640, 480] and not over["made_up_camera"]
    assert set(over["ms"]) >= {"jpeg_path", "direct_path", "undistort", "encode", "look_jpeg"}
    assert set(wrist["ms"]) == {"numpy_path", "opencv_path"}
    assert all(t["p50"] > 0.0 for t in (*over["ms"].values(), *wrist["ms"].values()))
    # The made-up picture has sharp blocks and noise: a few levels at most.
    assert over["view_levels"]["mean"] < 1.5 and wrist["view_levels"]["mean"] < 0.8
    assert over["jpeg_own_levels"]["max"] >= over["view_levels"]["max"] // 4


def test_a_rig_without_calibrated_lenses_is_timed_with_made_up_ones(monkeypatch):
    monkeypatch.setattr(path_time, "SIZE", (320, 240))
    summary = path_time.run(args("--frames", "2"))
    assert summary["overhead"]["made_up_camera"] and summary["wrist"]["made_up_camera"]
    assert summary["overhead"]["camera"] == [320, 240]


def test_a_look_s_picture_takes_the_made_up_ones_place(rig, tmp_path):
    frame = tmp_path / "look.jpg"
    cv2.imwrite(str(frame), path_time.picture((640, 480), 5))
    summary = path_time.run(args("--rig", rig, "--frames", "2", "--overhead_frame", str(frame)))
    assert summary["overhead"]["frame"] == str(frame) and summary["wrist"]["frame"] == "made up"
    small = tmp_path / "small.png"
    cv2.imwrite(str(small), np.zeros((240, 320, 3), np.uint8))
    with pytest.raises(ValueError, match="320x240, the camera 640x480"):
        path_time.run(args("--rig", rig, "--frames", "2", "--wrist_frame", str(small)))
    (tmp_path / "text.jpg").write_text("no picture")
    with pytest.raises(ValueError, match="no image file"):
        path_time.run(args("--rig", rig, "--overhead_frame", str(tmp_path / "text.jpg")))


def test_the_bars_hold_the_direct_path_and_the_views(rig):
    summary = path_time.run(
        args("--rig", rig, "--frames", "2", "--bar_ms", "0.001", "--bar_levels", "0")
    )
    assert not summary["pass"] and len(summary["fails"]) == 3
    assert "direct overhead path" in summary["fails"][0] and "wrist views" in summary["fails"][2]
    summary = path_time.run(
        args("--rig", rig, "--frames", "2", "--bar_ms", "10000", "--bar_levels", "5")
    )
    assert summary["pass"]


def test_the_script_honours_the_token_contract():
    text = SCRIPT.read_text()
    assert "CAMPATH_OK " in text and "CAMPATH_FAIL " in text and "os._exit(main())" in text


def _run(*argv):
    out = subprocess.run(
        [sys.executable, str(SCRIPT), *argv],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    return out.returncode, [x for x in out.stdout.splitlines() if x.startswith("CAMPATH_")]


@pytest.mark.parametrize("argv", [["--frames", "0"], ["--frames", "x"], ["--nothing"]])
def test_a_usage_error_prints_one_failing_token(argv):
    code, lines = _run(*argv)
    assert code == 2 and len(lines) == 1
    assert json.loads(lines[0].partition(" ")[2])["reason"].startswith("usage: ")


def test_each_exit_path_prints_one_token(rig, tmp_path):
    out = tmp_path / "deep" / "path.json"
    code, lines = _run("--rig", rig, "--frames", "2", "--out", str(out))
    assert code == 0 and len(lines) == 1 and lines[0].startswith("CAMPATH_OK ")
    assert json.loads(out.read_text()) == json.loads(lines[0].partition(" ")[2])
    code, lines = _run("--rig", rig, "--frames", "2", "--bar_levels", "0")
    assert code == 1 and len(lines) == 1 and lines[0].startswith("CAMPATH_FAIL ")
    code, lines = _run("--rig", str(tmp_path / "missing.json"))
    assert code == 1 and len(lines) == 1
    assert "FileNotFoundError" in json.loads(lines[0].partition(" ")[2])["reason"]
    code, lines = _run("--rig", rig, "--view", "no_view")
    assert code == 1 and len(lines) == 1 and "AttributeError" in lines[0]
