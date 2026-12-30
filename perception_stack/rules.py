"""The perception worker's geometry (MS5 design section 4.2): numpy and the stdlib only.

Depth to world points, blobs above the tray floor, the minimum-area rectangle, a part
detection, the class rule and the box rule. No model and no camera driver lives here, so the
lab's CPU suite tests it (``tests/test_perception_rules.py`` loads it by path).

Cameras are the wire's camera block: ``k`` is row-major 3x3 in the lab convention (the centre
of pixel (0, 0) is (0.5, 0.5)), ``rot`` and ``pos`` are the world from the ROS optical frame
(x right, y down, z forward), and depth is metres along z.
"""

import math
from collections import deque
from collections.abc import Sequence

import numpy as np

PART_CLASSES = ("slope", "tall", "narrow", "wide")
"""``perception_protocol.PART_CLASSES``, pinned by tests/test_perception_rules.py."""

MIN_PART_HEIGHT_M = 0.003  # INITIAL: plan task 9 (the sparse read) measures it
MIN_PART_CELLS = 3  # INITIAL: plan task 9 (the sparse read) measures it
BRICK_HEIGHT_M = 0.0096  # INITIAL: plan task 9 (the sparse read) measures it
TALL_MIN_M = 0.0116  # INITIAL: plan task 9 (the sparse read) measures it
NARROW_MAX_M = 0.012  # INITIAL: plan task 9 (the sparse read) measures it
SLOPE_MIN = 0.5  # INITIAL: plan task 9 (the sparse read) measures it
SLOPE_LEAD = 0.4  # INITIAL: plan task 9 (the sparse read) measures it
"""How much better the slope score of an edge must be than the opposite edge's."""
BOX_MIN_HEIGHT_M = 0.02  # INITIAL: plan task 9 (the sparse read) measures it
BOX_SIZE_TOL_M = 0.015  # INITIAL: plan task 9 (the sparse read) measures it
BOX_DARK_MAX = 80  # INITIAL: plan task 9 (the sparse read) measures it
BOX_WALL_M = (
    0.005  # INITIAL: plan task 9 (the sparse read) measures it; the real boxes have 1-2 mm walls
)
BOX_DEPTH_MIN_CELLS = 3  # INITIAL: plan task 9 (the sparse read) measures it
"""Valid depth cells a box component needs before its depth rim is checked."""
PROMPT_GRID_M = 0.008  # INITIAL: plan task 9 (the cluster read) measures it
"""The xy grid of SAM prompts over a depth blob: one prompt per square it covers."""
PART_MAX_FOOTPRINT_M = (0.0958, 0.0318)
"""The longest and the widest footprint side of a base-class part the layouts accept
(``core.parts.by_name``: brick_1x12 and brick_4x4), pinned by tests/test_perception_rules.py."""
DESK_WINDOW_M = 0.040  # INITIAL: plan task 9 (the empty read) measures it
"""How far from the rig's desk height a cell may read and still be the desk."""
DESK_MIN_CELLS = 100  # INITIAL: plan task 9 (the empty read) measures it
EDGE_M = 0.002  # INITIAL: plan task 9 (the sparse read) measures it
"""How far inside a part's edge its top starts to count, for the noise puts a side face there."""
DEPTH_NOISE_M = 0.002  # INITIAL: plan task 9 (the sparse read) measures it
"""What a depth point may be off: a ramp must explain the points better than a flat top by this."""
SQUARE_TOL_M = 0.004  # INITIAL: plan task 9 (the sparse read) measures it
"""A footprint whose sides differ by less than this is square: its slope can go down either way."""
MASK_FOOTPRINT_MARGIN_M = 0.010  # INITIAL: plan task 9 (the cluster read) measures it
MASK_IOU_MAX = 0.5  # INITIAL: plan task 9 (the cluster read) measures it
"""Two masks overlapping by more than this IoU are one part."""
WRIST_PROMPT_M = 0.006  # INITIAL: the wrist read measures it
"""A wrist look prompts the target's top at its prior centre and this far from it, along x and y:
the prior is off by the overhead camera's error, and a narrow part is 8 mm wide."""
WRIST_REACH_M = 0.015
"""A part whose centre lies further than this from the prior is not the target. It is the radius in
which the loop takes two detections for one part (``core.perception.ASSOCIATION_RADIUS_M``), pinned
by tests/test_perception_rules.py."""
WRIST_SIZE_TOL_M = 0.004  # INITIAL: the wrist read measures it
"""How far each footprint side may be from the overhead camera's. A mask that lost an edge, to a
neighbour or a jaw, or took one too many moves the centre by half of what the side is off, so this
bounds that error at 2 mm."""


def _intrinsics(k):
    k = np.asarray(k, dtype=np.float64).reshape(3, 3)
    return k[0, 0], k[1, 1], k[0, 2], k[1, 2]


def deproject(depth_mm: np.ndarray, k, rot: np.ndarray, pos: np.ndarray) -> np.ndarray:
    """(H, W, 3) float32 world points of a (H, W) depth in millimetres; NaN where it is 0."""
    fx, fy, cx, cy = _intrinsics(k)
    h, w = depth_mm.shape
    z = depth_mm.astype(np.float64) / 1000.0
    u = np.arange(w)[None, :] + 0.5
    v = np.arange(h)[:, None] + 0.5
    cam = np.stack([(u - cx) / fx * z, (v - cy) / fy * z, z], axis=-1)
    world = cam @ np.asarray(rot, dtype=np.float64).T + np.asarray(pos, dtype=np.float64)
    world[depth_mm == 0] = np.nan
    return world.astype(np.float32)


def project(points: np.ndarray, k, rot, pos) -> np.ndarray:
    """(N, 2) pixels (u, v) of (N, 3) world points."""
    fx, fy, cx, cy = _intrinsics(k)
    cam = (np.asarray(points, dtype=np.float64) - np.asarray(pos)) @ np.asarray(rot)
    return np.stack([cx + fx * cam[:, 0] / cam[:, 2], cy + fy * cam[:, 1] / cam[:, 2]], axis=-1)


def _plane_xy(u, v, k, rot, pos, plane_z) -> np.ndarray:
    """(..., 2) world xy where the rays through pixel positions (u, v) (lab convention, a pixel's
    centre is at +0.5) meet the plane z = ``plane_z``."""
    fx, fy, cx, cy = _intrinsics(k)
    ray = np.stack([(u - cx) / fx, (v - cy) / fy, np.ones(np.shape(u))], axis=-1)
    ray = ray @ np.asarray(rot, dtype=np.float64).T
    pos = np.asarray(pos, dtype=np.float64)
    return pos[:2] + ray[..., :2] * ((plane_z - pos[2]) / ray[..., 2:3])


def desk_error(world: np.ndarray, desk_z: float, region: Sequence[float]) -> float:
    """m: how far above ``desk_z`` the (H, W, 3) ``world`` points of a depth frame put the desk, from
    its cells in the bare xy ``region`` (x_min, x_max, y_min, y_max).

    A depth bias and an error of the camera's height both lift or sink the whole frame, and 2 mm of
    it is enough to read a brick as tall or the floor as a part. The median over the cells within
    ``DESK_WINDOW_M`` of the desk drops what stands on it. 0 with under ``DESK_MIN_CELLS`` cells."""
    x, y, z = world[..., 0], world[..., 1], world[..., 2]
    x0, x1, y0, y1 = region
    with np.errstate(invalid="ignore"):
        off = z[
            (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1) & (np.abs(z - desk_z) < DESK_WINDOW_M)
        ]
    return float(np.median(off)) - desk_z if off.size >= DESK_MIN_CELLS else 0.0


def level(world: np.ndarray, rot, pos, desk_z: float, region: Sequence[float]) -> np.ndarray:
    """The (H, W, 3) ``world`` points of a depth frame with ``desk_error`` taken off.

    The error is read as one bias of the depth, so each point moves along its own ray by the same
    depth. The points stay on the pixels that they came from, and a bias of 20 mm leaves no tilt
    between the desk ahead and the tray."""
    axis = np.asarray(rot, dtype=np.float64)[:, 2]
    desk = np.array([(region[0] + region[1]) / 2, (region[2] + region[3]) / 2, desk_z]) - pos
    bias = desk_error(world, desk_z, region) * (desk @ axis) / desk[2]
    rays = world - pos
    return world - bias * rays / (rays @ axis)[..., None]


def blobs_above(
    world: np.ndarray,
    floor_z: float,
    region: tuple[float, float, float, float],
    min_height: float = MIN_PART_HEIGHT_M,
    min_cells: int = MIN_PART_CELLS,
) -> list[np.ndarray]:
    """The 4-connected groups of cells more than ``min_height`` above ``floor_z`` inside the xy
    ``region`` (x_min, x_max, y_min, y_max), each as an (n, 2) array of (row, col)."""
    x, y, z = world[..., 0], world[..., 1], world[..., 2]
    x0, x1, y0, y1 = region
    with np.errstate(invalid="ignore"):
        mask = (z - floor_z > min_height) & (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
    h, w = mask.shape
    todo = {int(i) for i in np.flatnonzero(mask)}
    blobs = []
    # ponytail: Python BFS on a 256x192 grid, about 30 ms; a vectorized labeling if the perceive
    # bar binds
    while todo:
        seed = todo.pop()
        cells, queue = [seed], deque([seed])
        while queue:
            r, c = divmod(queue.popleft(), w)
            for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                if 0 <= nr < h and 0 <= nc < w and (n := nr * w + nc) in todo:
                    todo.remove(n)
                    cells.append(n)
                    queue.append(n)
        if len(cells) >= min_cells:
            idx = np.array(cells)
            blobs.append(np.stack([idx // w, idx % w], axis=-1))
    return blobs


def grid_prompts(points: np.ndarray, cell_m: float = PROMPT_GRID_M) -> np.ndarray:
    """(m, 3) prompt points of a blob's (n, 3) world points: in each ``cell_m`` square of the xy
    grid that the blob covers, the blob point nearest the mean of its points in that square. A
    blob point stands on a part, where the mean of two touching parts can fall in their gap."""
    keys = np.floor(points[:, :2] / cell_m).astype(np.int64)
    _, group = np.unique(keys, axis=0, return_inverse=True)
    group = group.ravel()
    out = []
    for g in range(group.max() + 1):
        pts = points[group == g]
        out.append(pts[np.argmin(((pts[:, :2] - pts[:, :2].mean(axis=0)) ** 2).sum(axis=1))])
    return np.array(out)


def distinct_masks(masks: np.ndarray, scores: Sequence[float], iou_max: float = MASK_IOU_MAX):
    """Indices of the (N, H, W) ``masks`` that are distinct parts: in order of score (on a tie
    the smaller mask, so a lone part outranks a merged pair), a mask is kept unless its IoU with
    a kept mask is over ``iou_max``. Empty masks are dropped."""
    areas = masks.reshape(len(masks), -1).sum(axis=1)
    boxes = []
    for m in masks:
        rows, cols = np.nonzero(m.any(axis=1))[0], np.nonzero(m.any(axis=0))[0]
        boxes.append((rows[0], rows[-1] + 1, cols[0], cols[-1] + 1) if len(rows) else None)
    kept: list[int] = []
    for i in sorted(range(len(masks)), key=lambda i: (-scores[i], areas[i])):
        if boxes[i] is None:
            continue
        for j in kept:
            r0, r1 = max(boxes[i][0], boxes[j][0]), min(boxes[i][1], boxes[j][1])
            c0, c1 = max(boxes[i][2], boxes[j][2]), min(boxes[i][3], boxes[j][3])
            if r0 >= r1 or c0 >= c1:
                continue
            inter = np.count_nonzero(masks[i, r0:r1, c0:c1] & masks[j, r0:r1, c0:c1])
            if inter / (areas[i] + areas[j] - inter) > iou_max:
                break
        else:
            kept.append(i)
    return kept


def _hull(points: np.ndarray) -> np.ndarray:
    """The convex hull of (N, 2) points, counter-clockwise (Andrew's monotone chain)."""
    pts = sorted({(float(a), float(b)) for a, b in points})
    if len(pts) < 3:
        return np.array(pts)

    def half(seq):
        out = []
        for p in seq:
            while (
                len(out) >= 2
                and (out[-1][0] - out[-2][0]) * (p[1] - out[-2][1])
                - (out[-1][1] - out[-2][1]) * (p[0] - out[-2][0])
                <= 0
            ):
                out.pop()
            out.append(p)
        return out[:-1]

    return np.array(half(pts) + half(pts[::-1]))


def min_area_rect(xy: np.ndarray) -> tuple[float, float, float, float, float]:
    """(centre x, centre y, yaw of the long side in (-pi/2, pi/2], length, width), length >=
    width, of the smallest rectangle around (N, 2) points."""
    hull = _hull(np.asarray(xy, dtype=np.float64))
    best = None
    for i in range(len(hull)):
        d = hull[(i + 1) % len(hull)] - hull[i]
        if not d.any():  # a lone point
            d = np.array([1.0, 0.0])
        a = math.atan2(d[1], d[0])
        c, s = math.cos(a), math.sin(a)
        u, v = hull @ [c, s], hull @ [-s, c]
        e1, e2 = np.ptp(u), np.ptp(v)
        if best is None or e1 * e2 < best[0] - 1e-15:
            best = (e1 * e2, a, c, s, (u.min() + u.max()) / 2, (v.min() + v.max()) / 2, e1, e2)
    _, a, c, s, mu, mv, e1, e2 = best
    yaw = a if e1 >= e2 else a + math.pi / 2
    yaw = (yaw + math.pi / 2) % math.pi - math.pi / 2
    if yaw <= -math.pi / 2 + 1e-12:  # the half-open end: (-pi/2, pi/2]
        yaw = math.pi / 2
    return (mu * c - mv * s, mu * s + mv * c, yaw, max(e1, e2), min(e1, e2))


def _height(heights: np.ndarray) -> float:
    """The height of a part's top: the median of the points near the 90th percentile, which alone
    the depth noise lifts and which the sides and a ramp do not reach."""
    if not len(heights):
        return BRICK_HEIGHT_M
    return float(np.median(heights[heights >= 0.75 * np.percentile(heights, 90)]))


def slope_score(inside: np.ndarray, heights: np.ndarray, height: float) -> float:
    """How much better a 45-degree ramp up from an edge explains the ``heights`` than a flat top at
    ``height`` does, for points ``inside`` that edge by so much: 1 for a ramp, 0 for a flat top, 0.5
    where both are equally wrong. The first ``EDGE_M`` say nothing: a side face lies there too."""
    zone = (inside > EDGE_M) & (inside < height)
    if not zone.any():
        return 0.0
    # At most half the height each, so a floor point at the mask's edge does not decide alone.
    ramp = np.mean(np.minimum(np.abs(heights[zone] - inside[zone]), height / 2) ** 2)
    flat = np.mean(np.minimum(np.abs(heights[zone] - height), height / 2) ** 2)
    return float(flat / (flat + ramp + DEPTH_NOISE_M**2))


def classify(size, slope_score: float) -> str:
    """One of ``PART_CLASSES`` from (length, width, height) and the slope score."""
    if slope_score >= SLOPE_MIN:
        return "slope"
    if size[2] >= TALL_MIN_M:
        return "tall"
    return "narrow" if size[1] <= NARROW_MAX_M else "wide"


def _footprint(xy_top: np.ndarray, xy_foot: np.ndarray, nadir) -> tuple[float, ...]:
    """(centre x, centre y, yaw, length, width) of an upright box shape, a desk box or a part, from
    its image points, each projected onto the plane of its top (``xy_top``) and onto the plane it
    stands on (``xy_foot``).

    The fit on the top plane gives the shape's frame. The camera also sees each side that faces its
    ``nadir`` (its xy), and on the top plane that side falls short of the top's edge towards the
    nadir. So each edge that faces the nadir is taken from the lower plane, where the side meets it,
    and each edge that faces away from the nadir from the top plane, where the top is the outline."""
    cx, cy, yaw, _, _ = min_area_rect(xy_top)
    centre = np.array([cx, cy])
    axes = np.array([[math.cos(yaw), math.sin(yaw)], [-math.sin(yaw), math.cos(yaw)]])
    top, foot = (xy_top - centre) @ axes.T, (xy_foot - centre) @ axes.T
    to_nadir = (np.asarray(nadir, dtype=np.float64) - centre) @ axes.T
    hi = np.where(to_nadir > top.max(axis=0), foot.max(axis=0), top.max(axis=0))
    lo = np.where(to_nadir < top.min(axis=0), foot.min(axis=0), top.min(axis=0))
    centre = centre + ((hi + lo) / 2) @ axes
    length, width = hi - lo
    if width > length:  # the yaw is the long side's, in (-pi/2, pi/2] as min_area_rect's
        yaw = yaw - math.pi / 2 if yaw > 0 else yaw + math.pi / 2
        length, width = width, length
    return (float(centre[0]), float(centre[1]), yaw, float(length), float(width))


def _ramp(rect, xy_foot: np.ndarray, points: np.ndarray, height: float, nadir):
    """(rect, slope score, which points lie on the top) of the part with ``_footprint``'s ``rect``,
    from the best ramp down to one of its edges. ``points`` are (x, y, height) on the part.

    A slope goes down along its long side, or along either side of a square one, and to one edge
    only: soft depth rounds a flat top off at every edge. Where it goes down away from the camera,
    its far edge lies on the floor and not at the top's height, so that edge is taken from the lower
    plane too. The camera sees such a ramp over about one depth cell, so there the outline must
    agree and come out square."""
    centre, yaw, sides = np.array(rect[:2]), rect[2], np.array(rect[3:])
    axes = np.array([[math.cos(yaw), math.sin(yaw)], [-math.sin(yaw), math.cos(yaw)]])
    at, foot = (points[:, :2] - centre) @ axes.T, (xy_foot - centre) @ axes.T
    to_nadir = (np.asarray(nadir, dtype=np.float64) - centre) @ axes.T
    # Not the faces towards the camera: along a side, those have every height at every place.
    top = (at * np.sign(to_nadir) < sides / 2 - EDGE_M).all(axis=1)
    best = 0.0
    if height >= TALL_MIN_M:
        return rect, best, top  # a slope is one brick high
    for i, sign in ((0, 1), (0, -1), (1, 1), (1, -1)):
        half = edge = sides[i] / 2
        if sign * to_nadir[i] < edge:
            edge = max(edge, (sign * foot[:, i]).max())
        moved = sides.copy()
        moved[i] = edge + half
        far = edge - half > EDGE_M
        if (i == 1 or far) and abs(moved[0] - moved[1]) >= SQUARE_TOL_M:
            continue
        score = slope_score(edge - sign * at[top, i], points[top, 2], height)
        other = slope_score(half + sign * at[top, i], points[top, 2], height)
        if score < max(SLOPE_MIN, other + SLOPE_LEAD) or score <= best:
            continue
        best = score
        cx, cy = centre + sign * (edge - half) / 2 * axes[i]
        length, width, turned = float(moved[0]), float(moved[1]), yaw
        if width > length:  # the yaw is the long side's, as ``_footprint``'s
            turned = yaw - math.pi / 2 if yaw > 0 else yaw + math.pi / 2
            length, width = width, length
        rect = (float(cx), float(cy), turned, length, width)
    return rect, best, top


def part_detection(pixels: np.ndarray, points: np.ndarray, k, rot, pos, floor_z: float) -> dict:
    """A wire detection, without its score, from a part's mask: its (N, 2) (row, col) ``pixels`` and
    the (M, 3) world ``points`` that the depth gives inside it. With no point it is a brick high, and
    at least ``MIN_PART_HEIGHT_M``, so a noisy mask never gives a flat part.

    The part is taken to stand on the floor. ``_footprint`` keeps the sides that an oblique camera
    sees out of the footprint."""
    points = points - [0.0, 0.0, floor_z]
    height = max(_height(points[:, 2]), MIN_PART_HEIGHT_M)
    u, v = pixels[:, 1] + 0.5, pixels[:, 0] + 0.5
    top = _plane_xy(u, v, k, rot, pos, floor_z + height)
    foot = _plane_xy(u, v, k, rot, pos, floor_z)
    rect, slope, on_top = _ramp(_footprint(top, foot, pos[:2]), foot, points, height, pos[:2])
    on_top &= points[:, 2] > height / 2  # not the floor at the mask's edge
    if slope < SLOPE_MIN and on_top.any():
        height = max(float(np.median(points[on_top, 2])), MIN_PART_HEIGHT_M)
    cx, cy, yaw, length, width = rect
    size = (length, width, height)
    return {
        "centre": [cx, cy, floor_z + height / 2],
        "quat": [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)],
        "size": list(size),
        "cls": classify(size, slope),
    }


def box_detections(
    rgb_luma: np.ndarray,
    k,
    rot: np.ndarray,
    pos: np.ndarray,
    desk_z: float,
    bands: Sequence[tuple[float, float, float, float]],
    interior: tuple[float, float, float],
    depth_world: np.ndarray | None = None,
    wall_m: float = BOX_WALL_M,
    step: int = 4,
) -> list[list[float]]:
    """(x, y, yaw) of each box: the dark outline in the (H, W) luma frame, against the desk.

    The frame is block-averaged by ``step`` for speed. Dark blocks (at most ``BOX_DARK_MAX``)
    form 4-connected components inside a side band (x_min, x_max, y_min, y_max): a block is in
    the band when its projection onto the desk or onto the rim plane, z = ``desk_z`` +
    ``interior[2]``, is (a box's far rim projects onto the desk past the band). ``_footprint``
    fits the outer walls. It is a box when its outer size is the interior plus two ``wall_m``
    walls within ``BOX_SIZE_TOL_M``. ``depth_world`` (the ``deproject`` output, optional) is only
    a check: with at least ``BOX_DEPTH_MIN_CELLS`` valid cells in the component, the highest
    must rise more than ``BOX_MIN_HEIGHT_M`` above the desk (the rim is a thin part of the
    component, so the median would read the box floor). With no valid depth the box stands on
    the outline alone. Looking only at the bands keeps a dark part in the tray from reading as
    a box."""
    h, w = (rgb_luma.shape[0] // step) * step, (rgb_luma.shape[1] // step) * step
    blocks = rgb_luma[:h, :w].astype(np.float64).reshape(h // step, step, w // step, step)
    dark = blocks.mean(axis=(1, 3)) <= BOX_DARK_MAX
    v, u = np.mgrid[0 : h // step, 0 : w // step] * step + step / 2
    desk = _plane_xy(u, v, k, rot, pos, desk_z)
    rim = _plane_xy(u, v, k, rot, pos, desk_z + interior[2])
    want = sorted((interior[0] + 2 * wall_m, interior[1] + 2 * wall_m), reverse=True)
    everywhere = (-np.inf, np.inf, -np.inf, np.inf)
    out = []
    for x0, x1, y0, y1 in bands:
        inside = [
            (xy[..., 0] >= x0) & (xy[..., 0] <= x1) & (xy[..., 1] >= y0) & (xy[..., 1] <= y1)
            for xy in (desk, rim)
        ]
        flag = np.where(dark & (inside[0] | inside[1]), 1.0, np.nan)
        grid = np.concatenate([desk, flag[..., None]], axis=-1)
        for cells in blobs_above(grid, 0.0, everywhere, 0.5, min_cells=MIN_PART_CELLS):
            r, c = cells[:, 0], cells[:, 1]
            cx, cy, yaw, length, width = _footprint(rim[r, c], desk[r, c], pos[:2])
            if max(abs(length - want[0]), abs(width - want[1])) > BOX_SIZE_TOL_M:
                continue
            if depth_world is not None:
                z = depth_world[(r * step + step // 2), (c * step + step // 2), 2]
                z = z[np.isfinite(z)]
                if len(z) >= BOX_DEPTH_MIN_CELLS and z.max() - desk_z <= BOX_MIN_HEIGHT_M:
                    continue
            out.append([cx, cy, yaw])
    return out


def wrist_prompts(prior, size) -> np.ndarray:
    """(5, 3) world points on the top of the part that the overhead camera put at ``prior`` (its
    centre) with ``size``: over the centre, and ``WRIST_PROMPT_M`` off it both ways along x and y."""
    x, y, z = prior
    top, d = z + size[2] / 2, WRIST_PROMPT_M
    return np.array([(x + a, y + b, top) for a, b in ((0, 0), (d, 0), (-d, 0), (0, d), (0, -d))])


def wrist_look(masks: Sequence[np.ndarray], k, rot, pos, prior, size) -> list[float] | None:
    """[x, y, yaw] of the part at ``prior`` from ``masks``, each the (n, 2) (row, col) pixels of one
    wrist camera mask, or None where no mask is that part.

    The wrist camera has no depth, so the overhead camera's ``prior`` and ``size`` give the heights:
    the part's top and what it stands on. A mask is the part when its footprint has the sides of
    ``size`` within ``WRIST_SIZE_TOL_M`` and its centre is within ``WRIST_REACH_M`` of the prior. The
    nearest one wins. The yaw is the long side's, as a detection's is."""
    top, foot = prior[2] + size[2] / 2, prior[2] - size[2] / 2
    best, reach = None, WRIST_REACH_M
    for pixels in masks:
        if not len(pixels):
            continue
        u, v = pixels[:, 1] + 0.5, pixels[:, 0] + 0.5
        cx, cy, yaw, length, width = _footprint(
            _plane_xy(u, v, k, rot, pos, top), _plane_xy(u, v, k, rot, pos, foot), pos[:2]
        )
        if max(abs(length - size[0]), abs(width - size[1])) > WRIST_SIZE_TOL_M:
            continue
        off = math.hypot(cx - prior[0], cy - prior[1])
        if off <= reach:
            best, reach = [cx, cy, yaw], off
    return best
