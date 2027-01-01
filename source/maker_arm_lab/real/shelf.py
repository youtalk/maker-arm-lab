"""Whether the shelf is ready for a run. The step ``look`` and the client's warm-up judge it by the
same rules, from what the perception worker found in an overhead picture. Standard library only, and
lengths in m."""

import math

from maker_arm_lab.real.rig import NUM_BOXES, RigConfig

BOX_X_M, BOX_Y_M = (0.045, 0.215), (0.175, 0.225)
"""Where a box's middle lies in the policy's demonstrations, y to each side."""
BOX_OFF_M = 0.010
"""How far outside that a box may stand. In two tries of 2027-01-01 a box 3 mm outside stopped the run."""

BESIDE_M = 0.03
"""How far beside the picking area a brick is looked for, to say that it lies outside."""

MOVED_PX, MOVED_MAX_PX = 2.0, 10.0
"""From the first on a remark, past the second a NO. One pixel is about 0.9 mm on the shelf. The places
are corrected, but the policy sees the picture as from the calibrated place."""


def mm(points) -> list[list[int]]:
    return [[round(1000 * v) for v in p[:2]] for p in points]


def push(box, boxes: list) -> str:
    """Which of ``boxes`` stands outside, and how far to push it, in whole centimetres."""
    x, y = box[0], abs(box[1])
    row = [b[0] for b in boxes if (b[1] > 0) == (box[1] > 0)]
    ways = [
        (BOX_X_M[0] - x, "away from the arm"),
        (x - BOX_X_M[1], "toward the arm"),
        (BOX_Y_M[0] - y, "outward"),
        (y - BOX_Y_M[1], "inward"),
    ]
    which = f"{'far' if x == max(row) else 'near'} {'left' if box[1] > 0 else 'right'} box"
    how = " and ".join(f"{math.ceil(round(100 * off, 1))} cm {way}" for off, way in ways if off > 0)
    return f"PUSH the {which}, seen from the arm, {how}"


def faults(boxes: list, bricks: list, outside: list, want: int, rig: RigConfig) -> list[str]:
    """Why the shelf is not ready: boxes, bricks and what lies beside the picking area. ``want`` is
    the number of bricks, or 0 for one or more."""
    why = []
    if len(boxes) != NUM_BOXES or sum(b[1] > 0 for b in boxes) != NUM_BOXES // 2:
        why.append(f"{len(boxes)} boxes, not two on each side")
    (x0, x1), (y0, y1) = ((lo - BOX_OFF_M, hi + BOX_OFF_M) for lo, hi in (BOX_X_M, BOX_Y_M))
    if out := [b for b in boxes if not (x0 <= b[0] <= x1 and y0 <= abs(b[1]) <= y1)]:
        why += [push(b, boxes) for b in out]
    if len(bricks) != want if want else not bricks:
        why.append(f"{len(bricks)} bricks, not {want}" if want else "no brick")
        if outside:  # the second brick of a run lay 8 mm outside, and nothing said so (2026-12-31)
            (cx, cy), (lx, ly) = rig.tray_centre, rig.tray_interior
            (ax0, ay0), (ax1, ay1) = mm([(cx - lx / 2, cy - ly / 2), (cx + lx / 2, cy + ly / 2)])
            why.append(
                f"OUTSIDE the picking area (x {ax0} to {ax1}, y {ay0} to {ay1} mm): {mm(outside)}"
            )
    return why


def camera_moved(px: float | None) -> tuple[str, str]:
    """A reason for a NO or "", and a remark or "". ``px``: how far the overhead view has moved since
    the camera's calibration, or None where the picture does not show it."""
    if px is None:
        return "the shelf's edges are not where the calibration saw them: measure it again", ""
    moved = f"moved by {px:.0f} px since its calibration"
    if px > MOVED_MAX_PX:
        return f"THE CAMERA {moved}: measure it again", ""
    return "", f" | the camera {moved}, corrected" if px > MOVED_PX else ""


def verdict(why: list[str], boxes: list, bricks: list, remark: str = "") -> str:
    """The line that the operator reads: ``GOOD look`` or ``NO look`` and what was seen."""
    found = f"boxes {sorted(mm(boxes))} bricks {mm(bricks)} mm{remark}"
    return f"NO look: {'; '.join(why)} | {found}" if why else f"GOOD look: {found}"
