"""real_camera_stamps.py: the arithmetic of the stamps and the token contract. No camera."""

import ast
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from helpers import ROOT, load_script

SCRIPT = ROOT / "scripts" / "real_camera_stamps.py"
stamps = load_script(SCRIPT)


def frames(n=301, period_ms=1000 / 30, wait_ms=4.0, decode_ms=9.0, start_ms=50_000.0):
    kernel = start_ms + period_ms * np.arange(n)
    grabbed = (kernel + wait_ms) * 1e6
    return kernel, grabbed, grabbed + decode_ms * 1e6


def test_the_age_is_the_wait_plus_the_decode():
    out = stamps.summarise(*frames(), 30.0)
    assert out["frames"] == 301 and out["clock_ok"] and out["lost"] == 0
    assert out["rate_hz"] == 30.0
    assert out["wait_ms"]["p50"] == 4.0 and out["decode_ms"]["p50"] == 9.0
    assert out["age_ms"] == {"p50": 13.0, "p90": 13.0, "p99": 13.0, "max": 13.0}
    assert out["interval_ms"]["p50"] == pytest.approx(33.33, abs=0.01)


def test_a_gap_of_over_one_and_a_half_periods_counts_as_a_lost_frame():
    kernel, grabbed, arrival = frames()
    keep = np.ones(len(kernel), bool)
    keep[[100, 200, 201]] = False  # one frame lost, then two in a row: two gaps
    out = stamps.summarise(kernel[keep], grabbed[keep], arrival[keep], 30.0)
    assert out["lost"] == 2 and out["interval_ms"]["max"] == pytest.approx(100.0, abs=0.01)


def test_stamps_on_another_clock_give_no_age():
    kernel, grabbed, arrival = frames()
    out = stamps.summarise(kernel + 1.8e12, grabbed, arrival, 30.0)  # the wall clock, in ms
    assert not out["clock_ok"] and "age_ms" not in out and "wait_ms" not in out
    assert out["rate_hz"] == 30.0 and out["decode_ms"]["p50"] == 9.0  # from the arrivals


def test_stamps_of_zero_give_no_age():
    _, grabbed, arrival = frames()
    out = stamps.summarise(np.zeros(len(grabbed)), grabbed, arrival, 30.0)
    assert not out["clock_ok"] and "age_ms" not in out


def test_fewer_than_two_frames_are_no_frames():
    assert stamps.summarise([], [], [], 30.0) == {
        "frames": 0,
        "nominal_hz": 30.0,
        "clock_ok": False,
    }


def test_the_size_reads_width_and_height():
    assert stamps.size("1920x1080") == (1920, 1080)
    with pytest.raises(Exception, match="WIDTHxHEIGHT"):
        stamps.size("1080p")


def test_the_script_honours_the_token_contract_in_its_text():
    text = SCRIPT.read_text()
    assert "STAMPS_OK " in text and "STAMPS_FAIL " in text and "os._exit(main())" in text
    body = ast.parse(text).body
    top = {a.name for n in body if isinstance(n, ast.Import) for a in n.names}
    top |= {n.module for n in body if isinstance(n, ast.ImportFrom) and n.module}
    assert "cv2" not in top and not any(m.startswith("maker_arm_lab") for m in top)


def _run(*args):
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    out = subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
        check=False,
    )
    return out.returncode, [x for x in out.stdout.splitlines() if x.startswith("STAMPS_")]


@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["--device", "/dev/video0", "--size", "big"],
        ["--device", "/dev/video0", "--seconds", "0"],
        ["--device", "/dev/video0", "--fourcc", "MJPEG"],
    ],
)
def test_a_usage_error_prints_one_failing_token(argv):
    code, lines = _run(*argv)
    assert code == 2 and len(lines) == 1
    assert json.loads(lines[0].partition(" ")[2])["reason"].startswith("usage: ")


def test_a_camera_that_is_not_there_prints_one_failing_token(tmp_path):
    code, lines = _run("--device", str(tmp_path / "video9"), "--seconds", "0.1")
    assert code == 1 and len(lines) == 1 and lines[0].startswith("STAMPS_FAIL ")


def test_a_camera_that_opens_at_the_third_try_is_read(monkeypatch, tmp_path):
    """The viewer holds the camera until it sees the claim: the first opens fail."""
    import time

    cv2 = pytest.importorskip("cv2")
    pytest.importorskip("maker_arm_lab.real.uvc")
    from maker_arm_lab.real import view

    opens = []

    class Capture:
        def __init__(self, device, backend):
            opens.append(device)
            self.open = len(opens) >= 3

        def isOpened(self):
            return self.open

        def release(self):
            self.open = False

        def set(self, prop, value):
            return True

        def grab(self):
            time.sleep(0.002)
            return True

        def get(self, prop):
            return time.monotonic() * 1000.0

        def retrieve(self):
            return True, np.zeros((4, 6, 3), np.uint8)

    class Lock:
        def close(self):
            pass

    monkeypatch.setattr(cv2, "VideoCapture", Capture)
    monkeypatch.setattr(view, "claim", lambda device: Lock())
    monkeypatch.setattr(stamps, "SETTLE_S", 0.05)
    kernel, _, arrival, got = stamps.read_frames("/dev/video9", (6, 4), None, 0.1)
    assert len(opens) == 3 and got == (6, 4) and len(kernel) == len(arrival) > 5
