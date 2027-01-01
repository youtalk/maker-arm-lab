"""MS5 design section 4.2 and P2: the overhead source on Conduit messages, fed directly."""

import ast
import io
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from maker_arm_lab.core.cameras import WRIST_FOV_DEG
from maker_arm_lab.real import sources
from maker_arm_lab.real.camera_model import (
    Pinhole,
    overhead_warp,
    rig_view,
    sim_overhead,
    sim_view,
    wrist_warp,
)
from maker_arm_lab.real.frames import (
    Arrival,
    CameraInfo,
    DepthFrame,
    ImageFrame,
    JpegFrame,
    relay,
)
from maker_arm_lab.real.sources import (
    ConduitOverhead,
    Latest,
    LatestFrame,
    WristFrames,
    decode_jpeg,
)

REAL = Pinhole(640, 480, 312.8, 312.8, 320.0, 240.0)
POSE = sim_overhead()[1]
FRAME_ID = "camera_back_optical_frame"


def _jpeg(image) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(image).save(buf, format="JPEG", quality=95)
    return buf.getvalue()


def _image(seed=0, shape=(480, 640, 3)):
    return np.random.default_rng(seed).integers(0, 256, shape, dtype=np.uint8)


def _info(camera):
    k = camera.ros_k()
    return CameraInfo(Arrival(0, 0, 0), camera.width, camera.height, k, FRAME_ID)


def _frame(data, stamp=1):
    return JpegFrame(Arrival(stamp, stamp, time.monotonic_ns()), data, FRAME_ID)


def test_the_latest_frame_keeps_only_the_last_put():
    store = LatestFrame()
    assert store.get() is None
    first, second = (Latest(np.zeros((1,)), b"", k, None) for k in (1, 2))
    store.put(first)
    store.put(second)
    assert store.get() is second


def test_a_jpeg_before_any_camera_model_is_dropped():
    src = ConduitOverhead(POSE)
    src.on_jpeg(_frame(_jpeg(_image())))
    assert src.frames.get() is None and src.dropped == 1


def test_the_first_camera_info_builds_the_warp_and_a_jpeg_becomes_the_view():
    src = ConduitOverhead(POSE)
    src.on_info(_info(REAL))
    data = _jpeg(_image())
    src.on_jpeg(_frame(data, stamp=5))
    latest = src.frames.get()
    decoded, size = decode_jpeg(data)
    want = overhead_warp(REAL, POSE).apply(decoded)
    assert size == (640, 480) and latest.view.shape == (224, 224, 3)
    assert np.array_equal(latest.view, want) and latest.raw == data and latest.stamp_ns == 5


def test_the_source_warps_to_the_view_it_emulates():
    view, data = rig_view(), _jpeg(_image())
    src = ConduitOverhead(view.pose, REAL, emulates=view)
    src.on_jpeg(_frame(data))
    want = overhead_warp(REAL, view.pose, 0.0, view)
    assert np.array_equal(src.frames.get().view, want.apply(decode_jpeg(data)[0]))
    default = ConduitOverhead(POSE).emulates
    assert src.emulates is view and default.camera == sim_view().camera
    assert np.array_equal(default.pose.pos, POSE.pos) and default.row_pos == tuple(POSE.pos)


def test_a_changed_camera_info_rebuilds_the_warp_and_counts_it():
    src = ConduitOverhead(POSE)
    src.on_info(_info(replace(REAL, fx=1326.0)))
    first = src.warp
    src.on_info(_info(replace(REAL, fx=1336.0)))
    assert src.warp is not first and src.rebuilds == 1
    assert src.k_drift == pytest.approx(10.0 / 1326.0)
    src.on_info(_info(replace(REAL, fx=1336.2)))  # under K_REBUILD_PX
    assert src.rebuilds == 1


def test_a_calibrated_camera_wins_over_camera_info():
    src = ConduitOverhead(POSE, camera=REAL)
    src.on_info(_info(replace(REAL, fx=400.0, fy=400.0)))
    assert src.camera == REAL and src.warp is not None


def test_each_look_takes_the_cameras_place_from_its_stand_and_keeps_the_last_one():
    bent = replace(POSE, pos=POSE.pos + [0.0, 0.004, 0.0])
    fits = iter([(bent, 4.44), None])

    class Stand:
        def fit(self, grey, camera, pose):
            assert grey.shape == (480, 640) and camera == REAL and pose is POSE
            return next(fits)

    src = ConduitOverhead(POSE, camera=REAL, stand=Stand())
    src.on_jpeg(_frame(_jpeg(_image())))
    for _ in range(2):  # the second picture does not show the edges
        look = src.bundle(src.frames.get()).header["camera"]["pose"]["pos"]
        assert look == pytest.approx(bent.pos.tolist())
    assert src.stand_moves == [4.4, None]


def test_a_frame_of_another_size_is_dropped_with_an_error():
    src = ConduitOverhead(POSE, camera=REAL)
    src.on_jpeg(_frame(_jpeg(_image(shape=(300, 400, 3)))))
    assert src.frames.get() is None and "400x300" in src.error


def test_a_corrupt_message_is_dropped_with_its_cause_and_the_next_frame_still_lands():
    """MS5 final review M3: through ``frames.relay``, as ``real.ros`` wires it, a JPEG that
    does not decode is counted and named; the executor thread would keep spinning."""
    src = ConduitOverhead(POSE, camera=REAL)
    call = relay("jpeg", lambda msg: msg, src.on_jpeg, src.on_error)
    call(_frame(b"\xff\xd8 not a jpeg"))
    assert src.frames.get() is None and src.dropped == 1
    assert src.error.startswith("jpeg: UnidentifiedImageError")
    call(_frame(_jpeg(_image()), stamp=9))
    assert src.frames.get().stamp_ns == 9


def test_a_wrist_frame_of_the_camera_size_is_warped_to_the_view():
    camera = Pinhole(640, 480, 400.0, 400.0, 320.0, 240.0)
    warp = wrist_warp(camera)
    src = WristFrames(camera, warp)
    rgb = _image()
    src.on_frame(rgb, 7)
    latest = src.frames.get()
    assert np.array_equal(latest.view, warp.apply(rgb)) and latest.raw is rgb
    assert latest.arrival_mono_ns == 7 and src.dropped == 0


@pytest.mark.parametrize("warped", [False, True])
def test_a_wrist_frame_of_another_size_is_dropped_with_an_error(warped):
    """MS5 final review M2: a UVC camera that ignored the requested size."""
    camera = Pinhole(640, 480, 400.0, 400.0, 320.0, 240.0) if warped else Pinhole.sim(WRIST_FOV_DEG)
    src = WristFrames(camera, wrist_warp(camera) if warped else None)
    src.on_frame(_image(shape=(720, 1280, 3)), 1)
    assert src.frames.get() is None and src.dropped == 1
    assert f"1280x720 wrist frame for a {camera.width}x{camera.height}" in src.error


def test_the_bundle_carries_the_jpeg_the_depth_of_its_stamp_and_both_cameras():
    src = ConduitOverhead(POSE, camera=REAL)
    src.on_depth_info(_info(Pinhole(256, 192, 200.0, 200.0, 128.0, 96.0)))
    for stamp, mm in ((7, 700), (8, 800)):
        src.on_depth(
            DepthFrame(Arrival(stamp, stamp, 0), np.full((192, 256), mm, np.uint16), FRAME_ID)
        )
    data = _jpeg(_image())
    src.on_jpeg(_frame(data, stamp=7))
    bundle = src.bundle(src.frames.get())
    assert bundle.arrays["rgb_jpeg"].tobytes() == data and int(bundle.arrays["depth"][0, 0]) == 700
    assert bundle.header["camera"]["size"] == [640, 480]
    assert bundle.header["depth_camera"]["size"] == [256, 192]
    assert bundle.header["camera"]["pose"]["quat"] == pytest.approx(list(POSE.quat()))


def _smooth(shape=(480, 640, 3)):
    """A picture a JPEG keeps well: slow waves, each channel its own."""
    rows, cols = np.mgrid[0 : shape[0], 0 : shape[1]]
    waves = [np.sin(cols / p) * np.cos(rows / q) for p, q in ((40, 31), (23, 57), (61, 19))]
    return (120 + 90 * np.stack(waves, axis=-1)).astype(np.uint8)


def _image_frame(bgr, stamp=1):
    return ImageFrame(Arrival(None, stamp, time.monotonic_ns()), bgr, FRAME_ID)


def test_a_frame_with_no_jpeg_on_its_way_gives_the_jpegs_view():
    pytest.importorskip("cv2")
    rgb = _smooth()
    bgr = np.ascontiguousarray(rgb[..., ::-1])
    by_jpeg, direct = ConduitOverhead(POSE, camera=REAL), ConduitOverhead(POSE, camera=REAL)
    by_jpeg.on_jpeg(_frame(_jpeg(rgb)))
    direct.on_image(_image_frame(bgr))
    want, got = by_jpeg.frames.get().view, direct.frames.get()
    diff = np.abs(got.view.astype(int) - want.astype(int))
    assert diff.mean() < 1.0 and diff.max() <= 8, (diff.mean(), diff.max())
    assert got.stamp_ns is None and direct.dropped == 0
    assert np.abs(got.view[..., 0].astype(int) - got.view[..., 2]).max() > 50  # RGB, not BGR


def test_the_direct_frame_is_reduced_as_its_jpeg_is_decoded(monkeypatch):
    pytest.importorskip("cv2")
    real = Pinhole(1920, 1440, 938.4, 938.4, 960.0, 720.0)
    rgb = _smooth((1440, 1920, 3))
    by_jpeg, direct = ConduitOverhead(POSE, camera=real), ConduitOverhead(POSE, camera=real)
    assert direct.warp.jpeg_reduce() == 2
    seen = []
    apply_cv = direct.warp.apply_cv
    monkeypatch.setattr(
        direct.warp, "apply_cv", lambda image: seen.append(image) or apply_cv(image)
    )
    by_jpeg.on_jpeg(_frame(_jpeg(rgb)))
    direct.on_image(_image_frame(np.ascontiguousarray(rgb[..., ::-1])))
    assert seen[0].shape == (720, 960, 3)
    diff = np.abs(direct.frames.get().view.astype(int) - by_jpeg.frames.get().view)
    assert diff.mean() < 1.0 and diff.max() <= 8, (diff.mean(), diff.max())


def test_the_direct_frames_jpeg_is_made_once_and_only_when_asked_for(monkeypatch):
    pytest.importorskip("cv2")
    encoded = []
    encode = sources.encode_jpeg
    monkeypatch.setattr(sources, "encode_jpeg", lambda bgr: encoded.append(1) or encode(bgr))
    lazy = sources.LazyJpeg(np.zeros((8, 8, 3), np.uint8), sources.encode_jpeg)
    assert encoded == []
    first, second = bytes(lazy), bytes(lazy)
    assert first is second and encoded == [1]
    src = ConduitOverhead(POSE, camera=REAL)
    rgb = _smooth()
    for _ in range(3):
        src.on_image(_image_frame(np.ascontiguousarray(rgb[..., ::-1])))
    latest = src.frames.get()
    assert isinstance(latest.raw, sources.LazyJpeg)
    bundle = src.bundle(latest)
    again = src.bundle(latest)
    assert bundle.arrays["rgb_jpeg"].tobytes() == again.arrays["rgb_jpeg"].tobytes()
    decoded, size = decode_jpeg(bundle.arrays["rgb_jpeg"].tobytes())
    assert size == (640, 480) and np.abs(decoded.astype(int) - rgb).max() <= 8


def test_a_look_fits_the_stand_on_the_direct_frame_itself_with_no_jpeg_decoded(monkeypatch):
    pytest.importorskip("cv2")
    rgb = _smooth()
    want = sources.grey_of_jpeg(_jpeg(rgb))
    seen = []

    class Stand:
        def fit(self, grey, camera, pose):
            seen.append(grey)

    src = ConduitOverhead(POSE, camera=REAL, stand=Stand())
    src.on_image(_image_frame(np.ascontiguousarray(rgb[..., ::-1])))
    latest = src.frames.get()
    decoded = []
    decode = sources.grey_of_jpeg
    monkeypatch.setattr(sources, "grey_of_jpeg", lambda data: decoded.append(1) or decode(data))
    first = src.bundle(latest)
    assert decoded == [] and seen[0].shape == (480, 640) and seen[0].dtype == np.uint8
    # The same picture as the JPEG's, within the JPEG's own error.
    diff = np.abs(seen[0].astype(int) - want)
    assert diff.mean() < 1.0 and diff.max() <= 8, (diff.mean(), diff.max())
    # The frame is let go with its JPEG: a second look at it reads the JPEG.
    again = src.bundle(latest)
    assert decoded == [1] and np.abs(seen[1].astype(int) - seen[0]).max() <= 8
    assert first.arrays["rgb_jpeg"].tobytes() == again.arrays["rgb_jpeg"].tobytes()
    # A frame that came as a JPEG is decoded, as before.
    src.on_jpeg(_frame(_jpeg(rgb)))
    src.bundle(src.frames.get())
    assert decoded == [1, 1] and np.array_equal(seen[2], want)


def test_a_direct_frame_before_a_camera_model_or_of_another_size_is_dropped():
    pytest.importorskip("cv2")
    src = ConduitOverhead(POSE)
    src.on_image(_image_frame(np.zeros((480, 640, 3), np.uint8)))
    assert src.frames.get() is None and src.dropped == 1
    src = ConduitOverhead(POSE, camera=REAL)
    src.on_image(_image_frame(np.zeros((240, 320, 3), np.uint8)))
    assert src.frames.get() is None and src.dropped == 1
    assert src.error == "a 320x240 frame for a 640x480 camera"


def test_a_fast_wrist_source_warps_to_the_same_view_within_a_level():
    pytest.importorskip("cv2")
    camera = Pinhole(640, 480, 400.0, 400.0, 320.0, 240.0)
    warp = wrist_warp(camera)
    slow, fast = WristFrames(camera, warp), WristFrames(camera, warp, fast=True)
    rgb = _smooth()
    slow.on_frame(rgb, 7)
    fast.on_frame(rgb, 7)
    diff = np.abs(fast.frames.get().view.astype(int) - slow.frames.get().view)
    assert diff.max() <= 1 and fast.frames.get().raw is rgb and fast.dropped == 0
    assert WristFrames(Pinhole.sim(WRIST_FOV_DEG), None, fast=True).warp is None


def test_without_depth_the_bundle_says_so():
    src = ConduitOverhead(POSE, camera=REAL)
    src.on_jpeg(_frame(_jpeg(_image())))
    bundle = src.bundle(src.frames.get())
    assert bundle.header["depth_camera"] is None and "depth" not in bundle.arrays


def test_opencv_loads_only_inside_the_wrist_source():
    path = Path(__file__).resolve().parents[1] / "source/maker_arm_lab/real/sources.py"
    body = ast.parse(path.read_text()).body
    names = {a.name for n in body if isinstance(n, ast.Import) for a in n.names}
    names |= {n.module for n in body if isinstance(n, ast.ImportFrom) and n.module}
    assert "cv2" not in names


K_640 = (500.0, 0, 319.5, 0, 500.0, 239.5, 0, 0, 1)


def test_a_wrist_jpeg_becomes_the_latest_wrist_frame():
    rgb = np.zeros((480, 640, 3), np.uint8)
    rgb[:, :320] = (200, 40, 40)
    src = WristFrames(Pinhole.from_ros_k(640, 480, K_640), None)
    src.on_jpeg(JpegFrame(Arrival(1, 2, 3), _jpeg(rgb), "wrist_camera"))
    latest = src.frames.get()
    assert latest.raw.shape == (480, 640, 3) and latest.arrival_mono_ns == 3
    assert np.abs(latest.raw.astype(int) - rgb).mean() < 3.0 and src.dropped == 0


def test_a_wrong_size_wrist_jpeg_is_dropped_and_named():
    src = WristFrames(Pinhole.from_ros_k(640, 480, K_640), None)
    src.on_jpeg(JpegFrame(Arrival(1, 2, 3), _jpeg(np.zeros((240, 320, 3), np.uint8)), "w"))
    assert src.frames.get() is None and src.dropped == 1 and "320x240" in src.error


def test_a_wrist_jpeg_is_undistorted_when_the_source_has_dist():
    pytest.importorskip("cv2")
    rgb = np.zeros((480, 640, 3), np.uint8)
    rgb[:, 100:110] = 255  # a straight vertical line; barrel undistortion bends it
    camera = Pinhole.from_ros_k(640, 480, K_640)
    plain, fixed = WristFrames(camera, None), WristFrames(camera, None, (-0.3, 0, 0, 0, 0))
    for src in (plain, fixed):
        src.on_jpeg(JpegFrame(Arrival(1, 2, 3), _jpeg(rgb), "wrist_camera"))
    assert fixed.frames.get().raw.shape == (480, 640, 3)
    assert np.abs(fixed.frames.get().raw.astype(int) - plain.frames.get().raw).mean() > 1.0
