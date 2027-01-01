"""The USB overhead camera in the place of the Conduit stream (``real.uvc``), with a fake device."""

import dataclasses
import sys
import threading
import time
import types

import numpy as np
import pytest

import maker_arm_lab.real
from helpers import load_script
from maker_arm_lab.real.camera_model import Pinhole, Pose
from maker_arm_lab.real.rig import RigConfig
from maker_arm_lab.real.sources import ConduitOverhead, decode_jpeg
from maker_arm_lab.real.tags import FrameTap

cv2 = pytest.importorskip("cv2")
from maker_arm_lab.real import uvc

SIZE = (320, 240)
K = (300.0, 0.0, 159.5, 0.0, 300.0, 119.5, 0.0, 0.0, 1.0)
DIST = (-0.3, 0.05, 0.0, 0.0, 0.0)
RIG = RigConfig(overhead_device="/dev/video9", overhead_size=SIZE, overhead_k=K, overhead_dist=DIST)


def _picture(size=SIZE):
    """A smooth BGR picture whose channels differ, so a swapped order shows."""
    w, h = size
    x, y = np.meshgrid(np.linspace(0, 1, w), np.linspace(0, 1, h))
    return (np.stack([200 * x, 60 + 100 * y, 220 - 150 * x], axis=-1)).astype(np.uint8)


class Device:
    """What the fake ``cv2.VideoCapture`` serves: ``frames`` in turn, then none."""

    def __init__(self, frames=(), opens=True):
        self.frames, self.opens = list(frames), opens
        self.settings, self.opened, self.released = [], [], threading.Event()

    def __call__(self, device, backend):
        self.opened.append((device, backend))
        return self

    def isOpened(self):
        return self.opens

    def set(self, key, value):
        self.settings.append((key, value))

    def read(self):
        return (True, self.frames.pop(0)) if self.frames else (False, None)

    def release(self):
        self.released.set()


class Endless(Device):
    """Gives ``picture`` every few ms for ``last`` seconds after its first read, then none."""

    def __init__(self, picture, last):
        super().__init__()
        self.picture, self.last, self.first = picture, last, None

    def read(self):
        now = time.monotonic_ns()
        self.first = self.first or now
        time.sleep(0.002)
        return (True, self.picture) if now - self.first < self.last * 1e9 else (False, None)


@pytest.fixture(autouse=True)
def settled(monkeypatch):
    """The fake cameras give a few frames only, so none of them may go to the settling."""
    monkeypatch.setattr(uvc, "SETTLE_S", 0.0)


@pytest.fixture
def device(monkeypatch):
    def install(*args, **kw):
        dev = Device(*args, **kw)
        monkeypatch.setattr(cv2, "VideoCapture", dev)
        return dev

    return install


def _until(done, timeout_s=3.0):
    end = time.monotonic() + timeout_s
    while not done() and time.monotonic() < end:
        time.sleep(0.002)
    assert done()


def test_a_usb_frame_becomes_the_overhead_view_through_the_unchanged_source(device):
    dev = device([_picture()])
    rig = dataclasses.replace(RIG, overhead_dist=None)
    src = ConduitOverhead(Pose.from_pos_quat(rig.overhead_pos, rig.overhead_quat))
    stream = uvc.overhead_stream(
        rig, "/conduit", on_jpeg=src.on_jpeg, on_info=src.on_info, on_error=src.on_error,
        on_depth=src.on_depth, on_depth_info=src.on_depth_info,
    ).start()  # fmt: skip
    _until(lambda: src.frames.get() is not None)
    stream.close()
    latest = src.frames.get()
    assert src.camera == Pinhole.from_ros_k(*SIZE, K) and latest.stamp_ns is None
    rgb, size = decode_jpeg(latest.raw)
    assert size == SIZE and np.abs(rgb.astype(int) - _picture()[..., ::-1]).max() <= 6
    assert "depth" not in src.bundle(latest).arrays and dev.released.is_set()
    assert dev.opened == [("/dev/video9", cv2.CAP_V4L2)]


def test_a_usb_frame_reaches_the_source_with_no_jpeg_on_its_way(device, monkeypatch):
    dev = device([_picture()])
    monkeypatch.setattr(uvc, "encode_jpeg", lambda bgr: pytest.fail("a JPEG was made"))
    rig = dataclasses.replace(RIG, overhead_dist=None)
    src = ConduitOverhead(Pose.from_pos_quat(rig.overhead_pos, rig.overhead_quat))
    stream = uvc.overhead_stream(
        rig, on_image=src.on_image, on_info=src.on_info, on_error=src.on_error
    ).start()
    _until(lambda: src.frames.get() is not None)
    stream.close()
    latest = src.frames.get()
    assert src.dropped == 0 and latest.stamp_ns is None and dev.released.is_set()
    assert latest.view.shape == (224, 224, 3) and src.camera == Pinhole.from_ros_k(*SIZE, K)
    # The look's JPEG is made from the frame as it was read.
    rgb, size = decode_jpeg(bytes(latest.raw))
    assert size == SIZE and np.abs(rgb.astype(int) - _picture()[..., ::-1]).max() <= 6


def test_the_direct_view_is_the_jpeg_paths_within_the_jpegs_error(device):
    views = {}
    for path in ("jpeg", "image"):
        device([_picture()])
        src = ConduitOverhead(Pose.from_pos_quat(RIG.overhead_pos, RIG.overhead_quat))
        stream = uvc.overhead_stream(
            RIG, **{f"on_{path}": getattr(src, f"on_{path}")}, on_info=src.on_info
        ).start()
        _until(lambda src=src: src.frames.get() is not None)
        stream.close()
        views[path] = src.frames.get().view.astype(int)
        # The look's JPEG is the undistorted frame on either path.
        assert decode_jpeg(bytes(src.frames.get().raw))[1] == SIZE
    diff = np.abs(views["image"] - views["jpeg"])
    assert diff.mean() < 1.0 and diff.max() <= 6, (diff.mean(), diff.max())


def test_both_callbacks_hear_the_same_undistorted_frame(device):
    device([_picture()])
    jpegs, images = [], []
    stream = uvc.overhead_stream(RIG, on_jpeg=jpegs.append, on_image=images.append).start()
    _until(lambda: jpegs and images)
    stream.close()
    assert images[0].at is jpegs[0].at and images[0].frame_id == uvc.FRAME_ID
    assert images[0].bgr.shape == (SIZE[1], SIZE[0], 3)
    rgb = decode_jpeg(jpegs[0].data)[0]
    assert np.abs(rgb.astype(int) - images[0].bgr[..., ::-1]).max() <= 6
    assert np.abs(images[0].bgr.astype(int) - _picture()).max() > 6  # undistorted, so moved


def test_the_conduit_stream_has_no_direct_path():
    with pytest.raises(ValueError, match="no direct path"):
        uvc.overhead_stream(RigConfig(), on_image=len)


def test_the_camera_runs_compressed_at_its_calibrated_size_with_one_buffer(device):
    dev = device()
    uvc.overhead_stream(RIG).close()  # never started
    keys = [k for k, _ in dev.settings]
    assert dict(dev.settings) == {
        cv2.CAP_PROP_FOURCC: cv2.VideoWriter.fourcc(*"MJPG"),
        cv2.CAP_PROP_FRAME_WIDTH: 320,
        cv2.CAP_PROP_FRAME_HEIGHT: 240,
        cv2.CAP_PROP_BUFFERSIZE: 2,
    }
    assert keys[0] == cv2.CAP_PROP_FOURCC and dev.released.is_set()


def test_the_frames_are_undistorted_to_the_calibrated_k(device):
    """A dot drawn where the lens puts a ray lands where the pinhole puts it."""
    ray = np.array([[[0.35, -0.25, 1.0]]])
    k = np.array(K).reshape(3, 3)
    bent = cv2.projectPoints(ray, np.zeros(3), np.zeros(3), k, np.array(DIST))[0].ravel()
    straight = (k @ ray.ravel())[:2]
    frame = np.zeros((SIZE[1], SIZE[0], 3), np.uint8)
    cv2.circle(frame, tuple(round(float(v)) for v in bent), 4, (255, 255, 255), -1)
    device([frame])
    tap = FrameTap()
    tap.start()
    stream = uvc.overhead_stream(RIG, on_jpeg=tap.on_jpeg, on_info=tap.on_info).start()
    _until(lambda: tap.frames)
    stream.close()
    ys, xs = np.nonzero(decode_jpeg(tap.frames[0].data)[0][..., 0] > 128)
    assert np.hypot(*(bent - straight)) > 5.0
    assert (xs.mean(), ys.mean()) == pytest.approx(tuple(straight), abs=0.8)


def test_a_frame_of_another_size_is_dropped_and_the_reading_goes_on(device):
    device([_picture((640, 480)), _picture()])
    tap, errors = FrameTap(), []
    tap.start()
    stream = uvc.overhead_stream(
        RIG, on_jpeg=tap.on_jpeg, on_error=lambda key, err: errors.append((key, str(err)))
    ).start()
    _until(lambda: tap.frames)
    assert errors == [("overhead", "a 640x480 frame for a 320x240 camera")]
    assert stream.failures == 1
    _until(lambda: stream.error == "the overhead camera gave no frame")  # the cable came off
    stream.close()


def test_the_first_second_of_a_camera_is_dropped_but_not_after_a_return(monkeypatch):
    """The camera can start with broken colours. After a loss in a run every frame counts."""
    monkeypatch.setattr(uvc, "SETTLE_S", 0.2)
    monkeypatch.setattr(uvc, "REOPEN_S", 0.01)
    start = Endless(_picture(), last=0.4)
    again = Endless(_picture(), last=60.0)
    handles = iter([start, again])
    monkeypatch.setattr(cv2, "VideoCapture", lambda *a: next(handles)(*a))
    arrivals = []
    reader = uvc.UvcReader("/dev/video9", SIZE, lambda bgr, t: arrivals.append(t)).start()
    _until(lambda: again.first and arrivals[-1] > again.first)
    reader.close()
    assert arrivals[0] - start.first >= 0.2e9
    assert min(t for t in arrivals if t > again.first) - again.first < 0.1e9


def test_a_camera_that_leaves_the_bus_is_opened_again(monkeypatch, capsys):
    """The handle dies after two frames, two tries find no device, then a new one gives frames."""
    old = Device([_picture()] * 2)
    new = Device([_picture()] * 3)
    gone = Device(opens=False)
    handles = iter([old, gone, gone, new])
    monkeypatch.setattr(cv2, "VideoCapture", lambda *a: next(handles, gone)(*a))
    monkeypatch.setattr(uvc, "REOPEN_S", 0.01)
    arrivals = []
    reader = uvc.UvcReader("/dev/video9", SIZE, lambda bgr, t: arrivals.append(t), fourcc="MJPG")
    before = time.monotonic_ns()
    reader.start()
    _until(lambda: len(arrivals) == 5)
    assert old.released.is_set() and reader.drops == 1
    assert new.settings == old.settings and new.opened == old.opened
    assert arrivals == sorted(arrivals) and arrivals[0] >= before  # stamped at their own arrival
    reader.close()
    err = capsys.readouterr().err
    assert "is gone (drop 1)" in err and "is open again after" in err


def test_a_reader_closes_while_its_camera_is_gone(monkeypatch):
    first = Device([_picture()])
    handles = iter([first])
    monkeypatch.setattr(cv2, "VideoCapture", lambda *a: next(handles, Device(opens=False))(*a))
    reader = uvc.UvcReader("/dev/video9", SIZE, lambda bgr, t: None).start()
    _until(lambda: reader.drops == 1)
    assert reader.error is not None
    reader.close()
    assert not reader._thread.is_alive()


def test_a_device_that_does_not_open_is_named(device, monkeypatch):
    monkeypatch.setattr(uvc, "OPEN_TIMEOUT_S", 0.0)
    device(opens=False)
    with pytest.raises(RuntimeError, match="cannot open the overhead camera /dev/video9"):
        uvc.overhead_stream(RIG)


@pytest.mark.parametrize("missing", ["overhead_k", "overhead_size"])
def test_a_usb_camera_without_a_calibrated_lens_is_refused(missing):
    with pytest.raises(ValueError, match="calibrate the lens"):
        uvc.overhead_stream(dataclasses.replace(RIG, **{missing: None}))


def test_a_rig_without_a_device_reads_conduit(monkeypatch):
    calls = []
    fake = types.ModuleType("maker_arm_lab.real.ros")
    fake.ConduitSubscriber = lambda *a, **kw: calls.append((a, kw))
    monkeypatch.setitem(sys.modules, "maker_arm_lab.real.ros", fake)
    monkeypatch.setattr(maker_arm_lab.real, "ros", fake, raising=False)
    uvc.overhead_stream(RigConfig(), "/phone", on_jpeg=len)
    uvc.overhead_stream(RigConfig(), on_info=len)
    assert [a for a, _ in calls] == [("/phone",), ()]
    assert calls[0][1]["on_jpeg"] is len and calls[1][1]["on_info"] is len


def test_the_device_and_the_distortion_survive_the_rig_file(tmp_path):
    (tmp_path / "rig.json").write_text(RIG.to_json())
    assert RigConfig.from_json(tmp_path / "rig.json") == RIG


@pytest.mark.parametrize("usb", [True, False])
def test_the_pose_calibration_keeps_a_usb_cameras_k(tmp_path, monkeypatch, device, usb):
    """Conduit's K follows its camera info, so the rig drops it. A USB camera has no other K."""
    from maker_arm_lab.real import tags

    pose = Pose.from_pos_quat(RIG.overhead_pos, RIG.overhead_quat)
    result = types.SimpleNamespace(
        pose=pose, plane_rms_mm=1.0, check_rms_px=1.0, check_rms_mm=1.0,
        report={"check_pairs": [((0.2, 0.0, 0.0), (0.201, 0.0, 0.0))]},
    )  # fmt: skip
    monkeypatch.setattr(tags, "calibrate", lambda *a: result)
    monkeypatch.setattr(
        tags, "detect_in_jpeg", lambda *a: {i: np.zeros((4, 2)) for i in tags.IPAD_BOARD.tags}
    )
    monkeypatch.setattr("builtins.input", lambda: "")
    dev = device()
    dev.read = lambda: (True, _picture())
    if not usb:
        stream = uvc.UvcOverhead("/dev/video9", Pinhole.from_ros_k(*SIZE, K))
        fake = types.ModuleType("maker_arm_lab.real.ros")

        def subscriber(on_jpeg, on_info, **kw):
            stream._on_jpeg, stream._on_info = on_jpeg, on_info
            return stream

        fake.ConduitSubscriber = subscriber
        monkeypatch.setitem(sys.modules, "maker_arm_lab.real.ros", fake)
        monkeypatch.setattr(maker_arm_lab.real, "ros", fake, raising=False)
    rig = RIG if usb else dataclasses.replace(RIG, overhead_device=None, overhead_dist=None)
    (tmp_path / "rig.json").write_text(rig.to_json())
    script = load_script("real_calibrate_overhead")
    args = ["--rig", str(tmp_path / "rig.json"), "--rig_out", str(tmp_path / "cal.json")]
    args += ["--report", str(tmp_path / "report.json"), "--frames", "2", "--timeout_s", "5"]
    token, code = script._run(script.build_parser().parse_args(args))
    assert code == 0, token
    out = RigConfig.from_json(tmp_path / "cal.json")
    assert out.overhead_size == SIZE and out.overhead_k == (K if usb else None)
    assert out.overhead_device == rig.overhead_device and out.overhead_dist == rig.overhead_dist
