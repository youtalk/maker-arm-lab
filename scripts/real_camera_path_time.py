"""What the two camera paths of the real loop cost per frame, and how far their views differ.

    PYTHONPATH=$PWD/source .venv/bin/python scripts/real_camera_path_time.py \\
        --rig ~/data/maker-arm-rig-view/rig.json --view right_view --frames 100

No camera, no arm and no GPU: it runs the loop's own frame code on one picture, on the CPU.
For the overhead camera it times a frame from the undistortion to the view on the path of
``real_eval_heap.py --camera_path jpeg`` (undistort, JPEG, reduced decoding, numpy warp) and of
``--camera_path direct`` (undistort, reduction, OpenCV warp), and for the wrist camera the
numpy warp against the OpenCV warp. It then compares the views of the two paths on the same
picture, in levels of 255. The camera's own MJPG decoding is before either path and not in
these times.

The picture is made up (slow waves, sharp blocks, sensor noise) unless ``--overhead_frame`` or
``--wrist_frame`` names an image file of the camera's size, for example the JPEG of a look. The
cameras come from ``--rig``; a rig with no calibrated lens is timed at 1920x1080 with a made-up
one. ``--view`` is the overhead view that the served policy reads (a function of
``real.camera_model``, ``sim_view`` by default).

Prints CAMPATH_OK or CAMPATH_FAIL with a JSON summary on every exit path and exits through
os._exit. With ``--bar_ms`` the direct overhead path's 99th percentile must not be over it, and
with ``--bar_levels`` the mean difference of no view.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import traceback
from pathlib import Path

SIZE = (1920, 1080)
"""Of a camera the rig has no calibrated lens for."""


class TokenArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        print("CAMPATH_FAIL " + json.dumps({"reason": f"usage: {message}"}), flush=True)
        os._exit(2)


def build_parser() -> argparse.ArgumentParser:
    parser = TokenArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rig", default="", help="the rig's JSON; default a made-up 1080p rig")
    parser.add_argument("--view", default="sim_view", help="the policy's overhead view")
    parser.add_argument("--frames", type=int, default=100)
    parser.add_argument("--overhead_frame", default="", help="an image file of the camera's size")
    parser.add_argument("--wrist_frame", default="")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--bar_ms", type=float, default=None)
    parser.add_argument("--bar_levels", type=float, default=None)
    parser.add_argument("--out", default=None)
    return parser


def picture(size: tuple[int, int], seed: int):
    """A made-up BGR frame of ``size`` (width, height): slow waves, sharp blocks and noise."""
    import numpy as np

    rng = np.random.default_rng(seed)
    w, h = size
    rows, cols = np.mgrid[0:h, 0:w]
    waves = [np.sin(cols / p) * np.cos(rows / q) for p, q in ((300, 200), (170, 410), (90, 130))]
    frame = 120.0 + 40.0 * np.stack(waves, axis=-1)
    for _ in range(60):
        x, y = int(rng.integers(0, w - w // 20)), int(rng.integers(0, h - h // 12))
        frame[
            y : y + int(rng.integers(h // 50, h // 12)), x : x + int(rng.integers(w // 90, w // 20))
        ] = rng.integers(0, 256, 3)
    return np.clip(frame + rng.normal(0.0, 3.0, frame.shape), 0, 255).astype(np.uint8)


def load(path: str, size: tuple[int, int]):
    import cv2

    frame = cv2.imread(str(Path(path).expanduser()), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError(f"{path} is no image file")
    if (frame.shape[1], frame.shape[0]) != size:
        raise ValueError(
            f"{path} is {frame.shape[1]}x{frame.shape[0]}, the camera {size[0]}x{size[1]}"
        )
    return frame


def timed(step, frames: int) -> dict:
    """ms per call of ``step`` over ``frames`` calls, after one that builds its caches."""
    step()
    ms = []
    for _ in range(frames):
        start = time.perf_counter()
        step()
        ms.append(1e3 * (time.perf_counter() - start))
    ms.sort()
    return {
        "p50": round(ms[len(ms) // 2], 2),
        "p99": round(ms[min(len(ms) - 1, int(0.99 * len(ms)))], 2),
        "max": round(ms[-1], 2),
    }


def levels(a, b) -> dict:
    import numpy as np

    diff = np.abs(a.astype(np.int16) - b.astype(np.int16))
    return {
        "mean": round(float(diff.mean()), 3),
        "p99": int(np.percentile(diff, 99)),
        "max": int(diff.max()),
    }


def overhead(args, rig) -> dict:
    import cv2
    import numpy as np

    from maker_arm_lab.real import camera_model, uvc
    from maker_arm_lab.real.camera_model import Pinhole, Pose
    from maker_arm_lab.real.frames import Arrival, ImageFrame, JpegFrame
    from maker_arm_lab.real.sources import ConduitOverhead

    made_up = rig.overhead_k is None or rig.overhead_size is None
    if made_up:
        camera = Pinhole(*SIZE, 1400.0, 1400.0, SIZE[0] / 2.0, SIZE[1] / 2.0)
        dist = (-0.05, 0.01, 0.0, 0.0, 0.0)
    else:
        camera = Pinhole.from_ros_k(*rig.overhead_size, rig.overhead_k)
        dist = rig.overhead_dist
    size = (camera.width, camera.height)
    raw = load(args.overhead_frame, size) if args.overhead_frame else picture(size, args.seed)
    pose = Pose.from_pos_quat(rig.overhead_pos, rig.overhead_quat)
    view = getattr(camera_model, args.view)()
    by_jpeg = ConduitOverhead(pose, camera, rig.desk_z, view)
    direct = ConduitOverhead(pose, camera, rig.desk_z, view)
    maps = None if dist is None else uvc.undistort_maps(camera, dist)
    at = Arrival(None, 0, 0)

    def undistorted():
        return raw if maps is None else cv2.remap(raw, *maps, cv2.INTER_LINEAR)

    def jpeg_path():
        by_jpeg.on_jpeg(JpegFrame(at, uvc.encode_jpeg(undistorted()), uvc.FRAME_ID))

    def direct_path():
        direct.on_image(ImageFrame(at, undistorted(), uvc.FRAME_ID))

    frame = undistorted()
    data = uvc.encode_jpeg(frame)
    times = {
        "jpeg_path": timed(jpeg_path, args.frames),
        "direct_path": timed(direct_path, args.frames),
        "undistort": timed(undistorted, args.frames),
        "encode": timed(lambda: uvc.encode_jpeg(frame), args.frames),
        "decode_and_numpy_warp": timed(
            lambda: by_jpeg.on_jpeg(JpegFrame(at, data, uvc.FRAME_ID)), args.frames
        ),
        "reduce_and_opencv_warp": timed(
            lambda: direct.on_image(ImageFrame(at, frame, uvc.FRAME_ID)), args.frames
        ),
        "look_jpeg": timed(lambda: bytes(type(direct.frames.get().raw)(frame)), args.frames),
    }
    if by_jpeg.dropped or direct.dropped:
        raise ValueError(f"a path dropped its frame: {by_jpeg.error or direct.error}")
    a, b = by_jpeg.frames.get().view, direct.frames.get().view
    # What the JPEG alone does to the view: the numpy warp with and without it, at full size.
    rgb = np.ascontiguousarray(frame[..., ::-1])
    own = levels(
        by_jpeg.warp.apply(
            np.ascontiguousarray(cv2.imdecode(np.frombuffer(data, np.uint8), 1)[..., ::-1])
        ),
        by_jpeg.warp.apply(rgb),
    )
    return {
        "camera": [*size],
        "made_up_camera": made_up,
        "frame": args.overhead_frame or "made up",
        "view": args.view,
        "coverage": round(by_jpeg.warp.coverage, 3),
        "reduce": by_jpeg.warp.jpeg_reduce(),
        "ms": times,
        "view_levels": levels(a, b),
        "jpeg_own_levels": own,
    }


def wrist(args, rig) -> dict:
    import numpy as np

    from maker_arm_lab.real.camera_model import Pinhole, quat_matrix, wrist_warp
    from maker_arm_lab.real.sources import WristFrames

    made_up = rig.wrist_k is None or rig.wrist_size is None
    if made_up:
        camera = Pinhole(*SIZE, 1100.0, 1100.0, SIZE[0] / 2.0, SIZE[1] / 2.0)
        warp, dist = wrist_warp(camera), (-0.05, 0.01, 0.0, 0.0, 0.0)
    else:
        camera = Pinhole.from_ros_k(*rig.wrist_size, rig.wrist_k)
        warp, dist = wrist_warp(camera, quat_matrix(rig.wrist_rot).T), rig.wrist_dist
    size = (camera.width, camera.height)
    raw = load(args.wrist_frame, size) if args.wrist_frame else picture(size, args.seed + 1)
    slow, fast = WristFrames(camera, warp, dist), WristFrames(camera, warp, dist, fast=True)

    def path(source):
        # As ``UvcWrist`` hands its frame on: OpenCV's channel order turned round.
        return lambda: source.on_frame(np.ascontiguousarray(raw[..., ::-1]), 0)

    times = {
        "numpy_path": timed(path(slow), args.frames),
        "opencv_path": timed(path(fast), args.frames),
    }
    if slow.dropped or fast.dropped:
        raise ValueError(f"a path dropped its frame: {slow.error or fast.error}")
    return {
        "camera": [*size],
        "made_up_camera": made_up,
        "frame": args.wrist_frame or "made up",
        "coverage": round(warp.coverage, 3),
        "ms": times,
        "view_levels": levels(slow.frames.get().view, fast.frames.get().view),
    }


def run(args) -> dict:
    from maker_arm_lab.real.rig import RigConfig

    rig = RigConfig.from_json(Path(args.rig).expanduser()) if args.rig else RigConfig()
    summary = {"frames": args.frames, "overhead": overhead(args, rig), "wrist": wrist(args, rig)}
    fails = []
    p99 = summary["overhead"]["ms"]["direct_path"]["p99"]
    if args.bar_ms is not None and p99 > args.bar_ms:
        fails.append(f"the direct overhead path takes {p99} ms at p99, over {args.bar_ms} ms")
    for name in ("overhead", "wrist"):
        mean = summary[name]["view_levels"]["mean"]
        if args.bar_levels is not None and mean > args.bar_levels:
            fails.append(f"the {name} views differ by {mean} levels, over {args.bar_levels}")
    summary["bars"] = {"ms": args.bar_ms, "levels": args.bar_levels}
    summary["fails"], summary["pass"] = fails, not fails
    return summary


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.frames < 1:
        parser.error("--frames must be at least 1")
    try:
        summary = run(args)
        if args.out:
            out = Path(args.out).expanduser()
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(summary, indent=2))
        token = "CAMPATH_OK " if summary["pass"] else "CAMPATH_FAIL "
        print(token + json.dumps(summary), flush=True)
        return 0 if summary["pass"] else 1
    except KeyboardInterrupt:
        print("CAMPATH_FAIL " + json.dumps({"reason": "interrupted"}), flush=True)
        return 1
    except Exception as exc:  # noqa: BLE001 -- every failure must still print a token
        print("CAMPATH_FAIL " + json.dumps({"reason": f"{type(exc).__name__}: {exc}"}), flush=True)
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    os._exit(main())
