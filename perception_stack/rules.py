"""The perception worker's geometry (MS5 design section 4.2): numpy and the stdlib only.

Depth to world points, prompts over the tray floor, the minimum-area rectangle, a part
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

BRICK_HEIGHT_M = 0.0096
"""One brick, the height that every detection gets. The phone's depth does not show a part: a 9.6 mm
brick on the tray floor read 0 mm (docs/ms5-production-desk.md section 8.1)."""
NARROW_MAX_M = 0.012  # INITIAL: plan task 9 (the sparse read) measures it
PART_SIZE_TOL_M = 0.001
"""``real.rig.PART_SIZE_TOL_M``, pinned by tests/test_perception_rules.py."""
BOX_SIZE_TOL_M = 0.015  # INITIAL: plan task 9 (the sparse read) measures it
BOX_WALL_M = (
    0.005  # INITIAL: plan task 9 (the sparse read) measures it; the real boxes have 1-2 mm walls
)
BOX_PROMPT_M = 0.030  # INITIAL: the box read measures it
"""The grid of the box prompts, on the rim plane and on the desk plane. A box, 78 mm wide, gets
several on each."""
PROMPT_GRID_M = 0.008  # INITIAL: plan task 9 (the cluster read) measures it
"""The xy grid of SAM prompts over the tray floor: a 1x1 brick, 7.8 mm wide, gets one at least."""
MASK_SCORE_MIN = 0.8  # INITIAL: plan task 9 (the sparse read) measures it
"""The IoU that the model predicts for a mask must reach this, or the mask is no part."""
PART_MIN_SIDE_M = 0.0078
"""The shortest footprint side of a base-class part, pinned by tests/test_perception_rules.py."""
PART_MIN_MARGIN_M = 0.002  # INITIAL: plan task 9 (the sparse read) measures it
"""How far a side may fall short of ``PART_MIN_SIDE_M``: a stud, and a brick's near face alone, whose
footprint has no width, are no parts."""
PART_MAX_FOOTPRINT_M = (0.0958, 0.0318)
"""The longest and the widest footprint side of a base-class part the layouts accept
(``core.parts.by_name``: brick_1x12 and brick_4x4), pinned by tests/test_perception_rules.py."""
FOOTPRINTS_M = tuple(
    (0.008 * n - 0.0002, 0.008 * m - 0.0002)
    for m, lengths in (
        (1, (1, 2, 3, 4, 6, 8, 10, 12)),
        (2, (2, 3, 4, 6, 8, 10)),
        (4, (4, 6, 8, 10)),
    )
    for n in lengths
)
"""(length, width) of the bricks that LEGO makes, pinned by tests/test_perception_rules.py. The
simulator's heaps also have 5 and 7 studs, which no real brick has."""
MASK_GROWTH_M = 0.0005
"""How much longer and wider than the brick its mask reads after ``without_shadow``: 23 bricks of 31.8 by
15.8 mm in nine pictures of the rig read 3 mm less to 5 mm more."""
FOOTPRINT_OFF_M = 0.008  # INITIAL: those bricks are 5 mm off at most, and a stud is 8 mm
"""A mask further than this from every footprint is no brick."""
MASK_FOOTPRINT_MARGIN_M = 0.010  # INITIAL: plan task 9 (the cluster read) measures it
MASK_IOU_MAX = 0.5  # INITIAL: plan task 9 (the cluster read) measures it
"""Two masks overlapping by more than this IoU are one part."""
MASK_FILL_MIN = 0.7  # INITIAL: 26 pictures of three bricks and five simulated heaps
"""A part fills its own outline (``mask_fill``). The shadow along two sides of a brick, which the model
takes for a part, is an L. On the real shelf ten such shadows were 0.43 to 0.57 full and 71 bricks
0.88 or more. In the simulated heaps it drops 4 of 52 parts, each with another part across it: they
come back when that part is gone. A shadow along one side alone is a plain stripe, and one much wider
than 6 mm fills its outline: the rule keeps both. It reads no brightness, so a black part counts as
any other."""
TINT_MIN = 0.10  # INITIAL: on the rig's shelf a black part has 0.04, orange 0.13, red 0.34
"""How far a part's shares of red, green and blue must be from the shelf's for ``without_shadow``."""
TINT_CUTS = (0.5, 0.25, None)  # INITIAL: the masks of seven runs of 2027-01-01 set them
"""The shares of a part's own tint at which ``cut_detection`` cuts a shadow off, None for no cut. A
shadow has -0.2 to 0.15 of it. The rim and the lit side of a brick with its underside up have 0.1 to
0.7, since the dark hollow has the most."""
DARK_CUT = 0.75  # INITIAL: run 19 of 2027-01-01, a white brick on a white tray
"""The share of the floor's brightness under which ``without_dark`` takes a pixel for shadow. There the
shadow had 0.53 to 0.79 of it, and the brick 0.86 to 1.22."""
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


def blobs_above(
    world: np.ndarray,
    floor_z: float,
    region: tuple[float, float, float, float],
    min_height: float,
    min_cells: int,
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


def floor_prompts(region: Sequence[float], z: float, cell_m: float = PROMPT_GRID_M) -> np.ndarray:
    """(m, 3) prompt points at height ``z`` over the xy ``region`` (x_min, x_max, y_min, y_max): the
    centres of a grid of equal cells of at most ``cell_m`` a side that fills it."""
    x0, x1, y0, y1 = region
    nx, ny = math.ceil((x1 - x0) / cell_m - 1e-9), math.ceil((y1 - y0) / cell_m - 1e-9)
    x = x0 + (np.arange(nx) + 0.5) * (x1 - x0) / nx
    y = y0 + (np.arange(ny) + 0.5) * (y1 - y0) / ny
    gx, gy = np.meshgrid(x, y, indexing="ij")
    return np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, z)], axis=-1)


def distinct_masks(masks: np.ndarray, scores: Sequence[float], iou_max: float = MASK_IOU_MAX):
    """Indices of the (N, H, W) ``masks`` that are distinct parts: in order of score (on a tie
    the smaller mask, so a lone part outranks a merged pair), a mask is kept unless its IoU with
    a kept mask is over ``iou_max``. Empty masks are dropped."""
    areas = masks.sum(axis=(1, 2))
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


def _around(pixels: np.ndarray, rgb: np.ndarray) -> np.ndarray:
    """The (N, 3) colours of the picture ``rgb`` within 10 pixels of a mask's ``pixels``."""
    (r0, c0), (r1, c1) = np.maximum(pixels.min(0) - 10, 0), pixels.max(0) + 11
    around = np.ones(rgb.shape[:2], bool)[r0:r1, c0:c1]
    around[tuple((pixels - [r0, c0]).T)] = False
    return rgb[r0:r1, c0:c1][around]


def _own_tint(pixels: np.ndarray, rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(how far the tint of each of a mask's ``pixels`` is from the shelf's around the mask, that of
    its most tinted part)."""

    def tint(light):
        light = light.astype(np.float64) + 1.0
        return light / light.sum(axis=-1, keepdims=True)

    around = _around(pixels, rgb)
    if not len(around):
        return np.zeros((len(pixels), 3)), np.zeros(3)
    off = tint(rgb[tuple(pixels.T)]) - tint(np.median(around, axis=0))
    far = np.linalg.norm(off, axis=1)
    return off, np.median(off[far >= np.percentile(far, 60)], axis=0)


def without_shadow(pixels: np.ndarray, rgb: np.ndarray, cut: float = TINT_CUTS[0]) -> np.ndarray:
    """The (N, 2) (row, col) ``pixels`` of a part's mask in the picture ``rgb`` without the shadow
    that the mask took along. A shadow has the tint of the shelf around the mask, the part has its
    own, and the edge between them is half way, or at the share ``cut`` of the part's tint. A part
    with no tint of its own keeps its mask."""
    off, own = _own_tint(pixels, rgb)
    if np.linalg.norm(own) < TINT_MIN:
        return pixels
    return pixels[off @ own > cut * (own @ own)]


def without_dark(pixels: np.ndarray, rgb: np.ndarray) -> np.ndarray:
    """``without_shadow`` for a part with no tint of its own, a white one: its ``pixels`` without the
    ones under ``DARK_CUT`` of the brightness around the mask. A mask that is for the most part darker
    than that, a black brick's, is kept as it is."""
    around = _around(pixels, rgb)
    if not len(around):
        return pixels
    light = rgb[tuple(pixels.T)].mean(axis=-1)
    lit = light >= DARK_CUT * np.median(around.mean(axis=-1))
    return pixels[lit] if lit.mean() >= 0.5 else pixels


def classify(size) -> str:
    """``narrow`` or ``wide`` from (length, width, height). The other two of ``PART_CLASSES``, a slope
    and a tall part, look the same in outline, and the wrist camera must tell them apart."""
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


def part_detection(pixels: np.ndarray, k, rot, pos, floor_z: float) -> dict:
    """A wire detection, without its score, from the (N, 2) (row, col) ``pixels`` of a part's mask.

    The part is taken to be one brick high and to stand on the floor. ``_footprint`` keeps the sides
    that an oblique camera sees out of the footprint."""
    u, v = pixels[:, 1] + 0.5, pixels[:, 0] + 0.5
    top = _plane_xy(u, v, k, rot, pos, floor_z + BRICK_HEIGHT_M)
    foot = _plane_xy(u, v, k, rot, pos, floor_z)
    cx, cy, yaw, length, width = _footprint(top, foot, pos[:2])
    size = [length, width, BRICK_HEIGHT_M]
    return {
        "centre": [cx, cy, floor_z + BRICK_HEIGHT_M / 2],
        "quat": [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)],
        "size": size,
        "cls": classify(size),
    }


def named_part(size, parts) -> bool:
    """Whether a detection's ``size`` is, after ``catalogue_size``, one of ``parts``."""
    size = catalogue_size(size)
    return bool(size) and any(math.dist(size[:2], part) <= PART_SIZE_TOL_M for part in parts)


def cut_detection(pixels: np.ndarray, rgb: np.ndarray, k, rot, pos, floor_z: float, parts=()):
    """``part_detection`` of a mask's ``pixels`` without its shadow. ``parts`` are the footprints
    (length, width) that can lie there. Of ``TINT_CUTS`` the first that leaves one of them counts,
    and where none does, the first. So a brick with a broad shadow keeps the strong cut, and one
    with its underside up is not cut down to its hollow."""
    first = None
    for cut in TINT_CUTS if parts else TINT_CUTS[:1]:
        kept = pixels if cut is None else without_shadow(pixels, rgb, cut)
        det = part_detection(kept, k, rot, pos, floor_z)
        if named_part(det["size"], parts):
            return det
        first = first or det
    return first


def pair_edge(along: np.ndarray, tints: np.ndarray, reach: float) -> tuple[float, float]:
    """(place, gap) of the line that parts a pair of bricks best by their colours: ``along`` are the
    places (m) of its pixels on the axis that joins the two, ``tints`` their tints, and the line lies
    within ``reach`` of 0. ``gap`` is how far apart the mean tints of its two sides are."""
    best = (0.0, 0.0, 0.0)
    for at in np.arange(-reach, reach + 1e-9, 0.001):
        low = along < at
        n = float(low.mean())
        if 0.0 < n < 1.0:
            gap = float(np.linalg.norm(tints[low].mean(axis=0) - tints[~low].mean(axis=0)))
            best = max(best, (n * (1.0 - n) * gap**2, float(at), gap))
    return best[1:]


def pair_detections(pixels: np.ndarray, rgb: np.ndarray, k, rot, pos, floor_z: float, parts):
    """The two detections of a mask that holds two equal bricks of ``parts`` end to end or side by
    side, or [] for any other mask. Two bricks that touch show no floor between them, and the
    segmenter takes them for one part.

    The line between the two is where their tints part (``pair_edge``), and each brick's centre lies
    half its own side from it. Two bricks of one colour end to end part in the middle. Side by side
    two of one colour look like a wider brick, which does not show how they lie, and stay unread. So
    does a mask with no tint of its own: a strip of light or of shadow has any size."""
    off, own = _own_tint(pixels, rgb)
    if np.linalg.norm(own) < TINT_MIN:
        return []
    for cut in TINT_CUTS[:-1]:  # never the whole mask: its shadow can be as long as a brick
        # the two have tints of their own, so a pixel counts by how much tint it has, not by whose
        inside = np.linalg.norm(off, axis=1) > max(cut * np.linalg.norm(own), TINT_MIN / 2)
        kept, tints = pixels[inside], off[inside]
        if len(kept) < 3:
            continue
        whole = part_detection(kept, k, rot, pos, floor_z)
        centre, sides = np.array(whole["centre"]), np.array(whole["size"][:2]) - MASK_GROWTH_M
        yaw = 2 * math.atan2(whole["quat"][3], whole["quat"][0])
        u, v = kept[:, 1] + 0.5, kept[:, 0] + 0.5
        xy = _plane_xy(u, v, k, rot, pos, floor_z + BRICK_HEIGHT_M) - centre[:2]
        best = None
        for turn, (along, across) in ((0.0, sides), (math.pi / 2, sides[::-1])):
            axis = np.array([math.cos(yaw + turn), math.sin(yaw + turn), 0.0])
            for part in parts:
                for side, other in (part, part[::-1]):
                    if math.dist((along, across), (2 * side, other)) > FOOTPRINT_OFF_M:
                        continue
                    at, gap = pair_edge(xy @ axis[:2], tints, side / 3)
                    if gap < TINT_MIN:
                        if side < other:
                            continue
                        at, gap = 0.0, 0.0
                    if best is None or gap > best[0]:
                        lies = yaw + turn + (0.0 if side >= other else math.pi / 2)
                        best = (gap, at, axis, side, sorted(part)[::-1], lies)
        if best is None:
            continue
        _, at, axis, side, footprint, lies = best
        lies = math.pi / 2 - (math.pi / 2 - lies) % math.pi  # in (-pi/2, pi/2]
        size = [*footprint, BRICK_HEIGHT_M]
        return [
            {
                "centre": [float(v) for v in centre + (at + half) * axis],
                "quat": [math.cos(lies / 2), 0.0, 0.0, math.sin(lies / 2)],
                "size": size,
                "cls": classify(size),
            }
            for half in (-side / 2, side / 2)
        ]
    return []


def mask_detections(pixels: np.ndarray, rgb: np.ndarray, k, rot, pos, floor_z: float, parts=()):
    """The detections of one mask: ``cut_detection``'s, or where the rig names the ``parts`` that can
    lie there, the pair in the mask, or the mask without its dark end if only that is one of them."""
    det = cut_detection(pixels, rgb, k, rot, pos, floor_z, parts)
    if not parts or det["size"][0] > 3 * max(length for length, _ in parts):  # the whole floor
        return [det]
    # first the pair: the cut at one brick's tint can leave that brick alone and lose the other
    pair = pair_detections(pixels, rgb, k, rot, pos, floor_z, parts)
    if pair or named_part(det["size"], parts):
        return pair or [det]
    lit = part_detection(without_dark(pixels, rgb), k, rot, pos, floor_z)
    return [lit if named_part(lit["size"], parts) else det]


def catalogue_size(size) -> list[float] | None:
    """The (length, width, height) of the brick whose footprint is nearest to a detection's, or None
    where none is near. The policy learned true sizes: the jaws close to the served one, and a wrist
    look must agree with it (``WRIST_SIZE_TOL_M``)."""
    near = [math.dist((size[0] - MASK_GROWTH_M, size[1] - MASK_GROWTH_M), f) for f in FOOTPRINTS_M]
    best = min(range(len(near)), key=near.__getitem__)
    return [*FOOTPRINTS_M[best], size[2]] if near[best] <= FOOTPRINT_OFF_M else None


def is_part(size) -> bool:
    """Whether (length, width, height) can be the footprint of a base-class part."""
    longest, widest = (side + MASK_FOOTPRINT_MARGIN_M for side in PART_MAX_FOOTPRINT_M)
    return PART_MIN_SIDE_M - PART_MIN_MARGIN_M <= size[1] <= widest and size[0] <= longest


def in_region(xy: Sequence[float], region: Sequence[float]) -> bool:
    """Whether the point ``xy`` lies in the xy ``region`` (x_min, x_max, y_min, y_max)."""
    return region[0] <= xy[0] <= region[1] and region[2] <= xy[1] <= region[3]


def grown_band(band: Sequence[float], interior, wall_m: float) -> tuple[float, ...]:
    """The desk that the boxes with their centres in the side ``band`` (x_min, x_max, y_min, y_max)
    cover: the band grown by half a box."""
    hx, hy = interior[0] / 2 + wall_m, interior[1] / 2 + wall_m
    return band[0] - hx, band[1] + hx, band[2] - hy, band[3] + hy


def box_prompts(region: Sequence[float], desk_z: float, interior) -> np.ndarray:
    """(m, 3) prompt points for the boxes in the ``grown_band`` ``region``: a grid over it on the rim
    plane and on the desk plane."""
    planes = (desk_z + interior[2], desk_z)
    return np.concatenate([floor_prompts(region, z, BOX_PROMPT_M) for z in planes])


def row_ends(mask: np.ndarray) -> np.ndarray:
    """The (n, 2) (row, col) first and last pixel of each row of the (H, W) bool ``mask``. They have
    the mask's hull, which is all that ``_footprint`` reads, and are 100 times fewer."""
    rows = np.flatnonzero(mask.any(axis=1))
    first = mask[rows].argmax(axis=1)
    last = mask.shape[1] - 1 - mask[rows, ::-1].argmax(axis=1)
    return np.stack([np.tile(rows, 2), np.concatenate([first, last])], axis=-1)


def mask_fill(mask: np.ndarray) -> float:
    """The share of its convex outline that the (H, W) bool ``mask`` covers: near 1 for any part that
    nothing covers, for all of them are convex."""
    ends = row_ends(mask)
    hull = _hull(np.concatenate([ends + corner for corner in ([0, 0], [1, 0], [0, 1], [1, 1])]))
    r, c = hull.T
    return 2 * np.count_nonzero(mask) / abs(np.dot(r, np.roll(c, -1)) - np.dot(c, np.roll(r, -1)))


def box_from_mask(
    pixels: np.ndarray, k, rot, pos, desk_z: float, interior, wall_m: float
) -> tuple[float, list[float]] | None:
    """(misfit, [x, y, yaw]) of the desk box whose mask is the (n, 2) (row, col) ``pixels``, or None
    when the mask is no whole box: both outer sides, the interior plus two walls, must fit within
    ``BOX_SIZE_TOL_M``. So two boxes in one mask, or a box that something hides, are no box. The
    misfit is what the worse side is off, m."""
    if not len(pixels):
        return None
    u, v = pixels[:, 1] + 0.5, pixels[:, 0] + 0.5
    rim = _plane_xy(u, v, k, rot, pos, desk_z + interior[2])
    cx, cy, yaw, length, width = _footprint(rim, _plane_xy(u, v, k, rot, pos, desk_z), pos[:2])
    want = sorted((interior[0] + 2 * wall_m, interior[1] + 2 * wall_m), reverse=True)
    misfit = max(abs(length - want[0]), abs(width - want[1]))
    return None if misfit > BOX_SIZE_TOL_M else (misfit, [cx, cy, yaw])


def distinct_boxes(found: Sequence, apart_m: float) -> list[list[float]]:
    """The poses of the distinct boxes among the ``box_from_mask`` results ``found``, a None skipped.
    A pose nearer than ``apart_m`` to a kept one is the same box, for two boxes cannot stand in one
    another. The mask of the best size stands for its box: the model is as sure of a mask that took
    a bit of the shadow, which moves the box by 6 mm."""
    kept: list[list[float]] = []
    for _, pose in sorted(f for f in found if f is not None):
        if all(math.dist(pose[:2], b[:2]) >= apart_m for b in kept):
            kept.append(pose)
    return kept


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
