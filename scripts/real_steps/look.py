"""Is the shelf ready for a run? One overhead picture and the perception worker's answer to it, and
whether the wrist camera gives pictures. It moves nothing.

    python look.py --rig RIG.json --out PICTURE.jpg --bricks N [--worker ADDRESS] [--image FILE]

The last line is ``GOOD look: ...`` or ``NO look: ...`` with the reasons. The raw picture goes to
``--out``; ``--image`` reads a stored one in place of the camera. With the rig's ``overhead_ref`` it
takes the camera's place from the picture, as the client does at each look, and says how far the
camera has moved.
"""

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from maker_arm_lab.real import camera_model as cm
from maker_arm_lab.real.perceive import BOX_LOOKS, WorkerClient, add_boxes, camera_block
from maker_arm_lab.real.rig import NUM_BOXES, RigConfig
from maker_arm_lab.real.stand import StandReference
from maker_arm_lab.real.uvc import UvcReader

MOVED_PX, MOVED_MAX_PX = 2.0, 10.0
"""From the first on a remark, past the second a NO. One pixel is about 0.9 mm on the shelf. The places
are corrected, but the policy sees the picture as from the calibrated place."""

WRIST_PICTURES, WRIST_WAIT_S = 10, 3.0
SETTLE_PICTURES, EVERY, OVERHEAD_WAIT_S = 20, 5, 5.0
"""The exposure settles first, then every fifth picture is kept."""

BOX_X_M, BOX_Y_M = (0.045, 0.215), (0.175, 0.225)
"""Where a box's middle lies in the policy's demonstrations, y to each side."""
BOX_OFF_M = 0.010
"""How far outside that a box may stand. In two tries of 2027-01-01 a box 3 mm outside stopped the run."""

BESIDE_M = 0.03
"""How far beside the picking area a brick is looked for, to say that it lies outside."""


def wrist_gives_pictures(rig: RigConfig) -> bool:
    """A camera that hangs still opens. The client would find out with the arm at its start pose, and
    the arm then waits there with its torque on (2026-12-31)."""
    got = []
    try:
        reader = UvcReader(
            rig.wrist_device, rig.wrist_size, lambda *_: got.append(1), "MJPG", "wrist"
        ).start()
    except RuntimeError as err:
        print(err, file=sys.stderr)
        return False
    end = time.monotonic() + WRIST_WAIT_S
    while len(got) < WRIST_PICTURES and time.monotonic() < end:
        time.sleep(0.02)
    reader.close()
    return len(got) >= WRIST_PICTURES


def overhead_pictures(rig: RigConfig) -> list[np.ndarray]:
    """Up to ``BOX_LOOKS`` pictures. The client's own reader: its lock makes a running viewer
    (``scripts/real_view.py``) let go of the camera."""
    seen, kept = [0], []

    def keep(bgr, _):
        seen[0] += 1
        if seen[0] >= SETTLE_PICTURES and seen[0] % EVERY == 0:
            kept.append(bgr)

    reader = UvcReader(rig.overhead_device, rig.overhead_size, keep, "MJPG", "overhead").start()
    end = time.monotonic() + OVERHEAD_WAIT_S
    while len(kept) < BOX_LOOKS and time.monotonic() < end:
        time.sleep(0.02)
    reader.close()
    if not kept:
        raise RuntimeError(
            f"the overhead camera gave {seen[0]} pictures in {OVERHEAD_WAIT_S:.0f} s"
        )
    return kept[:BOX_LOOKS]


def flatten(raw: np.ndarray, rig: RigConfig) -> tuple[np.ndarray, dict]:
    """The undistorted picture, and the worker's arrays of it."""
    k = np.array(rig.overhead_k).reshape(3, 3)
    flat = cv2.undistort(raw, k, np.array(rig.overhead_dist), None, k)
    jpeg = cv2.imencode(".jpg", flat, [cv2.IMWRITE_JPEG_QUALITY, 95])[1]
    return flat, {"rgb_jpeg": np.frombuffer(jpeg.tobytes(), np.uint8)}


def camera_place(flat: np.ndarray, rig: RigConfig, lens) -> tuple[cm.Pose, str, str]:
    """The overhead camera's pose, a reason for a NO or "", and a remark or ""."""
    pose = cm.Pose.from_pos_quat(rig.overhead_pos, rig.overhead_quat)
    if not rig.overhead_ref:
        return pose, "", ""
    ref = StandReference.load(Path(rig.overhead_ref).expanduser())
    fit = ref.fit(cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY), lens, pose)
    if fit is None:
        return (
            pose,
            "the shelf's edges are not where the calibration saw them: measure it again",
            "",
        )
    pose, px = fit
    moved = f"moved by {px:.0f} px since its calibration"
    if px > MOVED_MAX_PX:
        return pose, f"THE CAMERA {moved}: measure it again", ""
    return pose, "", f" | the camera {moved}, corrected" if px > MOVED_PX else ""


def mm(points) -> list[list[int]]:
    return [[round(1000 * v) for v in p[:2]] for p in points]


def faults(boxes: list, bricks: list, outside: list, want: int, rig: RigConfig) -> list[str]:
    """Why the shelf is not ready: boxes, bricks and what lies beside the picking area, in m. ``want``
    is the number of bricks, or 0 for one or more."""
    why = []
    if len(boxes) != NUM_BOXES or sum(b[1] > 0 for b in boxes) != NUM_BOXES // 2:
        why.append(f"{len(boxes)} boxes, not two on each side")
    (x0, x1), (y0, y1) = ((lo - BOX_OFF_M, hi + BOX_OFF_M) for lo, hi in (BOX_X_M, BOX_Y_M))
    if out := [b for b in boxes if not (x0 <= b[0] <= x1 and y0 <= abs(b[1]) <= y1)]:
        why.append(f"box out of its band {mm(out)}")
    if len(bricks) != want if want else not bricks:
        why.append(f"{len(bricks)} bricks, not {want}" if want else "no brick")
        if outside:  # the second brick of a run lay 8 mm outside, and nothing said so (2026-12-31)
            (cx, cy), (lx, ly) = rig.tray_centre, rig.tray_interior
            (ax0, ay0), (ax1, ay1) = mm([(cx - lx / 2, cy - ly / 2), (cx + lx / 2, cy + ly / 2)])
            why.append(
                f"OUTSIDE the picking area (x {ax0} to {ax1}, y {ay0} to {ay1} mm): {mm(outside)}"
            )
    return why


def look(args) -> tuple[bool, str]:
    rig = RigConfig.from_json(args.rig)
    if not wrist_gives_pictures(rig):
        return False, "THE WRIST CAMERA GIVES NO PICTURE: pull its USB plug and put it back in"
    if args.image:
        raws = [cv2.imread(str(args.image))]
    else:
        raws = overhead_pictures(rig)
        cv2.imwrite(str(args.out), raws[0], [cv2.IMWRITE_JPEG_QUALITY, 95])
    flat, arrays = flatten(raws[0], rig)
    lens = cm.Pinhole.from_ros_k(*rig.overhead_size, rig.overhead_k)
    pose, moved, remark = camera_place(flat, rig, lens)
    header = {"camera": camera_block(lens, pose.pos, pose.quat())}
    worker = WorkerClient(args.worker, 20000)
    reply = worker.call("parts", {**header, "margin": BESIDE_M}, arrays)[0]
    # of the sizes that the rig names, as the client takes them
    bricks = [d["centre"] for d in reply["detections"] if rig.may_lie(d["size"])]
    boxes = []
    for raw in raws:  # the arm half hides a box, and some pictures miss it
        boxes = add_boxes(boxes, worker.call("boxes", header, flatten(raw, rig)[1])[0]["poses"])
        if len(boxes) >= NUM_BOXES:
            break
    why = [moved] if moved else []
    why += faults(boxes, bricks, reply.get("outside", []), args.bricks, rig)
    found = f"boxes {sorted(mm(boxes))} bricks {mm(bricks)} mm{remark}"
    return not why, " | ".join(filter(None, ["; ".join(why), found]))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rig", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--bricks", type=int, default=0, help="how many; 0: one or more")
    ap.add_argument("--worker", default="tcp://127.0.0.1:5611")
    ap.add_argument("--image", type=Path)
    try:
        good, text = look(ap.parse_args())
    except (RuntimeError, OSError, ValueError) as err:
        good, text = False, str(err)
    print(f"{'GOOD' if good else 'NO'} look: {text}", flush=True)
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
