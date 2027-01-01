"""Make the file of the rig key ``overhead_ref``: the edges that stand still to the arm, by which each
look corrects the place of an overhead camera on a stand that bends (``real.stand``).

    PYTHONPATH=$PWD/source:$PYTHONPATH .venv/bin/python scripts/real_stand_reference.py \\
        --rig rig.json --picture calibration.jpg --out stand_ref.npz \\
        --band=0.33,0.47,-0.45,0.42 --band=-0.12,0.10,-0.16,-0.03,0.018 [--check later.jpg ...]

Take the picture with the camera where the rig's ``overhead_pos`` and ``overhead_quat`` say, best the
one that they were calibrated on, and make the file again after each new calibration. Without
``--picture`` the script takes one from the rig's ``overhead_device`` and writes it beside ``--out``.

Each ``--band`` is an area in the arm's base frame, x0,x1,y0,y1 in m, on the desk or, with a fifth
number, that high over it. Every edge in it has to stand still to the arm: the rim of the shelf or the
arm's foot plate, but no box, no cable and no shadow. Take edges of two directions. Write ``--band=...``
with the equals sign, for a number can start with a minus.

Once things stand on the edges, for example a box at the shelf's rim, keep the points that still show
their edge, and name pictures of the shelf as it is now, 10 or more with the arm in several places:

    ... --rig rig.json --still stand_ref.npz --check look1.jpg look2.jpg ... --out stand_ref2.npz

Prints exactly one ``STAND_REF_OK {points, checks}`` or ``STAND_REF_FAIL {reason}`` line and
leaves through ``os._exit``. ``checks`` has the pixels that the view moved in each picture of
``--check``, null where the edges are not found.
"""

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))

CAMERA_WAIT_S = 5.0


class TokenArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        print("STAND_REF_FAIL " + json.dumps({"reason": "usage", "detail": message}), flush=True)
        os._exit(2)


def _band(text: str) -> tuple[float, ...]:
    values = tuple(float(v) for v in text.split(","))
    if len(values) not in (4, 5) or not np.isfinite(values).all():
        raise argparse.ArgumentTypeError(f"{text!r} is not x0,x1,y0,y1 or x0,x1,y0,y1,height")
    if values[0] >= values[1] or values[2] >= values[3]:
        raise argparse.ArgumentTypeError(f"{text!r} is empty: x0 < x1 and y0 < y1")
    return (*values[:4], values[4] if len(values) == 5 else 0.0)


def build_parser() -> argparse.ArgumentParser:
    p = TokenArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--rig", required=True)
    p.add_argument("--picture", help="as the camera gave it, not undistorted; default: take one")
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--band", type=_band, action="append", metavar="X0,X1,Y0,Y1[,H]")
    source.add_argument("--still", metavar="NPZ", help="keep its points that stay in --check")
    p.add_argument("--per_band", type=int, default=100, help="the most points of each band")
    p.add_argument("--out", required=True, help="the npz to create")
    p.add_argument("--check", nargs="*", default=[], help="pictures to find the edges in again")
    return p


def _take(rig) -> np.ndarray:
    """One frame of the rig's overhead camera."""
    from maker_arm_lab.real.uvc import UvcReader

    frames: list[np.ndarray] = []  # the reader drops those of the first second itself
    reader = UvcReader(
        rig.overhead_device,
        rig.overhead_size,
        lambda bgr, _: frames.append(bgr),
        "MJPG",
        "overhead",
    )
    reader.start()
    end = time.monotonic() + CAMERA_WAIT_S
    while not frames and time.monotonic() < end:
        time.sleep(0.02)
    reader.close()
    if not frames:
        raise ValueError(f"the overhead camera gave no picture in {CAMERA_WAIT_S:.0f} s")
    return frames[-1]


def _run(args) -> tuple[str, int]:
    import cv2

    from maker_arm_lab.real.camera_model import Pinhole, Pose
    from maker_arm_lab.real.rig import RigConfig
    from maker_arm_lab.real.stand import StandReference

    out = Path(args.out).expanduser()
    if out.suffix != ".npz" or out.exists() or not out.parent.is_dir():
        detail = f"{out} exists, is no .npz or has no folder"
        return "STAND_REF_FAIL " + json.dumps({"reason": "output", "detail": detail}), 1
    rig = RigConfig.from_json(Path(args.rig).expanduser())
    if rig.overhead_k is None or rig.overhead_size is None:
        detail = "the rig has no overhead_k or overhead_size: scripts/real_wrist_intrinsics.py"
        return "STAND_REF_FAIL " + json.dumps({"reason": "rig", "detail": detail}), 1
    if args.still and not args.check:
        detail = "--still needs the pictures of --check"
        return "STAND_REF_FAIL " + json.dumps({"reason": "pictures", "detail": detail}), 1
    if args.band and not args.picture and rig.overhead_device is None:
        detail = "no --picture, and the rig has no overhead_device"
        return "STAND_REF_FAIL " + json.dumps({"reason": "rig", "detail": detail}), 1
    k = np.array(rig.overhead_k).reshape(3, 3)
    dist = np.array(rig.overhead_dist or [0.0] * 5)
    camera = Pinhole.from_ros_k(*rig.overhead_size, rig.overhead_k)
    pose = Pose.from_pos_quat(rig.overhead_pos, rig.overhead_quat)

    def flat(raw, name) -> np.ndarray:
        if raw is None or raw.shape[1::-1] != tuple(rig.overhead_size):
            raise ValueError(f"{name} is no picture of {rig.overhead_size} pixels")
        return cv2.cvtColor(cv2.undistort(raw, k, dist, None, k), cv2.COLOR_BGR2GRAY)

    def read(path) -> np.ndarray:
        return flat(cv2.imread(str(Path(path).expanduser())), path)

    raw = None
    try:
        if args.still:
            old = StandReference.load(Path(args.still).expanduser())
            ref = old.still([read(path) for path in args.check], camera, pose)
        else:
            bands = [(*b[:4], rig.desk_z + b[4]) for b in args.band]
            raw = None if args.picture else _take(rig)
            grey = read(args.picture) if args.picture else flat(raw, "the camera's frame")
            ref = StandReference.from_bands(grey, camera, pose, bands, args.per_band)
            if ref.fit(grey, camera, pose) is None:
                raise ValueError("the edges are not found again in their own picture")
        checks = {str(path): ref.fit(read(path), camera, pose) for path in args.check}
    except (ValueError, RuntimeError) as err:
        return "STAND_REF_FAIL " + json.dumps({"reason": str(err)}), 1
    ref.save(out)
    if raw is not None:
        cv2.imwrite(str(out.with_suffix(".jpg")), raw, [cv2.IMWRITE_JPEG_QUALITY, 95])
    result = {
        "points": len(ref.points),
        "checks": {name: None if fit is None else round(fit[1], 1) for name, fit in checks.items()},
    }
    return "STAND_REF_OK " + json.dumps(result), 0


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        token, code = _run(args)
    except KeyboardInterrupt:
        token, code = "STAND_REF_FAIL " + json.dumps({"reason": "interrupted"}), 1
    except Exception as err:  # noqa: BLE001 -- any uncaught error must still print a token
        detail = f"{err}\n{traceback.format_exc()}"
        token, code = "STAND_REF_FAIL " + json.dumps({"reason": "exception", "detail": detail}), 1
    print(token, flush=True)
    return code


if __name__ == "__main__":
    os._exit(main())
