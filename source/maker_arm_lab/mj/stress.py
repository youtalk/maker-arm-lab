"""MS7j stress block: the real-arm conditions the readiness suite turns on, all off by default.
MS7k adds two knobs: ``track_lag_ms`` and ``couple_overhead``. Two more record and read in the
view of a rig whose cameras stand elsewhere: ``native_view`` and ``camera_spread``. Two are a desk
under the arm's base: ``desk_drop`` and ``desk_row``. The last two widen what a brick looks like:
``part_looks`` and ``sparse_turned``.

``Stress.block()`` names only the knobs off their default, so a run with every knob off writes no
``stress`` key and stays byte-identical to main. ``scripts/run_gate_eval.py`` keeps a stdlib copy
of ``STRESS_KNOBS`` and ``stress_block``, and a test pins it to this module."""

from __future__ import annotations

import colorsys
import math
from dataclasses import dataclass, fields

from maker_arm_lab.core import layout
from maker_arm_lab.core.quat import quat_mul

WARP_SOURCE_PX = 448
"""Under ``--warp_back``, a moved camera renders at this size, and ``ViewWarp`` with
``supersample=2`` takes it back to the 224 px nominal view."""

SPREAD_DEG = 2.0
SPREAD_OVERHEAD_M = 0.02
SPREAD_WRIST_M = 0.005
"""``--camera_spread 1``: the half ranges of the uniform turn and shift, per axis, that each
episode adds to the pose of each camera. INITIAL: the camera calibration of the assembled arm
measures them. The old arm's joint zeros were off by up to 5.1 degrees, so a run may want 2."""

LOOK_WHITE, LOOK_CLEAR = 0.20, 0.15
"""``--part_looks``: the shares of parts that are white to grey, and of clear ones."""
HOLLOW_SHADE = (0.3, 0.8)
"""``--part_looks``: the range of the hollow's brightness, of the brick's own colour. In the wrist
camera of the first real arm it was 0.83 for a white brick, 0.47 for a blue and 0.26 for a purple
one (2027-01-01)."""
SIDE_SHARE = 1 / 3
"""``--sparse_turned``: of the turned bricks, the share that lies on its long side."""


def offset_rotation(rot_wxyz, rx: float, ry: float, rz: float) -> tuple[float, ...]:
    """``R @ Rx(rx) @ Ry(ry) @ Rz(rz)``: ``rot_wxyz``, a ROS optical camera rotation (x right,
    y down, z forward), turned about its own axes by degrees. rx > 0 tilts the view up, ry > 0
    turns it right, and rz > 0 rolls it clockwise as seen from behind the camera."""
    out = tuple(rot_wxyz)
    for axis, deg in enumerate((rx, ry, rz)):
        half = math.radians(deg) / 2.0
        turn = [math.cos(half), 0.0, 0.0, 0.0]
        turn[1 + axis] = math.sin(half)
        out = quat_mul(out, turn)
    return out


def draw_look(rng) -> tuple[float, float, float, float]:
    """A part's colour under ``part_looks``: white, clear, or any other, dark ones too. A white part
    may be grey here: the scene's light takes a colour to twice its value and more, and a part that
    is white already shows no hollow there."""
    u, hue = rng.random(), rng.random()
    if u < LOOK_WHITE:
        return *colorsys.hsv_to_rgb(hue, rng.uniform(0.0, 0.12), rng.uniform(0.35, 1.0)), 1.0
    if u < LOOK_WHITE + LOOK_CLEAR:
        pale = colorsys.hsv_to_rgb(hue, rng.uniform(0.0, 0.5), rng.uniform(0.7, 1.0))
        return *pale, rng.uniform(0.3, 0.6)
    return *colorsys.hsv_to_rgb(hue, rng.uniform(0.35, 1.0), rng.uniform(0.12, 1.0)), 1.0


FILAMENTS = ((1.0, 1.0, 1.0), (0.76, 0.18, 0.12), (0.04, 0.16, 0.54), (0.0, 0.68, 0.26))
"""White, red, blue and green, the colours the flat tray can be printed in here."""


def draw_tray_colour(rng) -> tuple[float, float, float]:
    """The colour of the flat tray: half of the time one of FILAMENTS, else a grey from near black
    on, or any other. The shade covers the room's light."""
    u, hue, shade = rng.random(), rng.random(), rng.uniform(0.35, 1.0)
    if u < 0.5:
        return tuple(shade * c for c in FILAMENTS[int(hue * len(FILAMENTS))])
    if u < 0.8:
        return (rng.uniform(0.03, 0.8),) * 3
    return colorsys.hsv_to_rgb(hue, rng.uniform(0.35, 1.0), shade)


def draw_turn(rng, part, turned: float) -> tuple[float, float, float, float]:
    """How a sparse part lies under ``sparse_turned``, as a quaternion (w, x, y, z): on its base,
    with its underside up, or on its long side. Only a box brick turns, since a slope or a round
    part rolls on, and one that is flatter than half its width does not stand on its side."""
    u = rng.random()
    if u >= turned or not part.boxy:
        return (1.0, 0.0, 0.0, 0.0)
    if u < turned * SIDE_SHARE and part.size[2] >= 0.5 * part.size[1]:
        half = math.sqrt(0.5)
        return (half, half if rng.random() < 0.5 else -half, 0.0, 0.0)
    return (0.0, 1.0, 0.0, 0.0)


@dataclass(frozen=True)
class Stress:
    sparse_gap: float = 0.0  # m, 0 = the normal heap drop
    obs_delay: int = 0  # control steps of camera delay
    # (rx, ry, rz deg, dx, dy, dz m), () = off. The angles are offset_rotation's. The overhead
    # shift is in the world (dx forward, dy lateral, dz up), the wrist shift in the nominal
    # camera's optical frame (dx right, dy down, dz forward along the view).
    overhead_offset: tuple[float, ...] = ()
    wrist_offset: tuple[float, ...] = ()
    overhead_fov_delta: float = 0.0  # deg added to the rendered fovy
    wrist_fov_delta: float = 0.0
    warp_back: bool = False
    jpeg_quality: int = 0  # 0 = off, else 1..100
    blur_sigma: float = 0.0  # px at 224
    exposure_stops: float = 0.0
    hard_light: bool = False
    # MS7k: the six arm targets pass through a first-order lag of this time constant before the
    # actuators, at every physics substep (``MjLegoSortEnv.step``). 0 = off.
    track_lag_ms: float = 0.0
    # MS7k: a calibration error. The overhead camera sits at its nominal pose plus the shift d of
    # ``overhead_offset``, and perception believes the nominal pose. A camera moved by +d reports
    # a world point p at p - d, so every part and box position that perception derives from the
    # overhead camera moves by -d (``perceived_shift``). The gripper marker's look moves too, so
    # ``--marker_bias`` measures the shift and takes it off the parts, but not off the boxes.
    # Shifts only: the three angles of ``overhead_offset`` must be zero.
    couple_overhead: bool = False
    # The moved cameras are the rig's own, and the rig knows their poses: the frames stay as
    # rendered, with no warp to the nominal view, and the target marker is projected through the
    # moved overhead camera. The context row keeps the nominal pose, which the corpus statistics
    # cover, so only the pixels tell a policy where the camera stands.
    native_view: bool = False
    # Each episode turns and shifts both cameras by ``draw_spread``, on top of the offsets. The
    # draws come from an rng of their own, so the same seeds give the same scenes at any spread.
    camera_spread: float = 0.0
    # m, how far the desk lies under the arm base's origin. The simulator's desk is level with it,
    # and a real arm on its own plate stands 0.034 to 0.044 m higher. The scene keeps its frame
    # (desk top at z = 0) and the arm rises with the overhead camera, whose pose is calibrated
    # against the arm. The served and recorded rows stay in the arm's base frame, where the target
    # part's z then falls by the drop.
    desk_drop: float = 0.0
    # Under ``desk_drop``, the target row's z counts from the desk instead, as in a corpus
    # recorded on a level desk.
    desk_row: bool = False
    # Each part takes a colour from ``draw_look`` in place of one of the four of the six-brick task,
    # and a box brick shows the hollow of its underside. The first real arm's policy held a white
    # brick with its underside up and did not lift it (docs/ms5-first-sorting-runs.md section 10).
    part_looks: bool = False
    # The share of the sparse scene's box bricks that do not lie on their base (``draw_turn``).
    sparse_turned: float = 0.0
    # The sparse scene on the bare desk over about twice the tray's floor, with the boxes further
    # out (``desk_boxes.use_wide_area``, which the client calls).
    wide_area: bool = False
    # The tray printed for the first real arm: a larger floor, low walls that lean out, and both in
    # one colour drawn per episode (``desk_boxes.use_flat_tray``, which the client calls).
    flat_tray: bool = False

    def draw_spread(self, rng) -> tuple[tuple[float, ...], tuple[float, ...]]:
        """One episode's (overhead, wrist) spread in the units of the offsets. With the knob off
        it is zero and draws nothing."""
        if not self.camera_spread:
            return (0.0,) * 6, (0.0,) * 6
        s = self.camera_spread
        return tuple(
            tuple(rng.uniform(-r, r) * s for r in (SPREAD_DEG,) * 3 + (shift,) * 3)
            for shift in (SPREAD_OVERHEAD_M, SPREAD_WRIST_M)
        )

    def block(self) -> dict:
        """The knobs off their default as JSON values, ``{}`` when all are off."""
        out = {}
        for f in fields(self):
            value = getattr(self, f.name)
            if value != f.default and value != ():
                out[f.name] = [float(v) for v in value] if isinstance(value, tuple) else value
        return out

    def overhead_camera_on(self) -> bool:
        return bool(self.overhead_offset or self.overhead_fov_delta or self.camera_spread)

    def wrist_camera_on(self) -> bool:
        return bool(self.wrist_offset or self.wrist_fov_delta or self.camera_spread)

    def perceived_shift(self) -> tuple[float, float, float]:
        """m, world (x, y, z): what ``couple_overhead`` adds to every perceived overhead
        position, -d. Zero with the knob off."""
        if not self.couple_overhead:
            return (0.0, 0.0, 0.0)
        return tuple(-v for v in self.overhead_offset[3:])


STRESS_KNOBS: tuple[str, ...] = tuple(f.name for f in fields(Stress))


def degrade(image, s: Stress):
    """Exposure, blur and JPEG on a uint8 RGB frame, in the camera's own order. With the three
    knobs off it returns ``image`` itself. ``blur_sigma`` is in 224 px units, so a wider frame
    scales it by width / 224."""
    if not (s.exposure_stops or s.blur_sigma or s.jpeg_quality):
        return image
    import io

    import numpy as np
    from PIL import Image, ImageFilter

    if s.exposure_stops:
        c = image / 255.0
        lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
        lin = np.clip(lin * 2.0**s.exposure_stops, 0.0, 1.0)
        c = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * lin ** (1 / 2.4) - 0.055)
        image = np.round(255.0 * c).astype(np.uint8)
    pil = Image.fromarray(image)
    if s.blur_sigma:
        pil = pil.filter(ImageFilter.GaussianBlur(s.blur_sigma * image.shape[1] / 224.0))
    if s.jpeg_quality:
        buf = io.BytesIO()
        pil.save(buf, "JPEG", quality=s.jpeg_quality)
        pil = Image.open(buf)
    return np.asarray(pil.convert("RGB")).copy()


def add_stress_arguments(parser) -> None:
    parser.add_argument("--sparse_gap", type=float, default=0.0, help="MS7j: sparse heap, in m")
    parser.add_argument("--obs_delay", type=int, default=0, help="MS7j: camera delay, in steps")
    for name in ("overhead_offset", "wrist_offset"):
        parser.add_argument(
            f"--{name}", type=str, default="", help="MS7j: rx,ry,rz (deg),dx,dy,dz (m)"
        )
    parser.add_argument("--overhead_fov_delta", type=float, default=0.0, help="MS7j: deg")
    parser.add_argument("--wrist_fov_delta", type=float, default=0.0, help="MS7j: deg")
    parser.add_argument("--warp_back", action="store_true", help="MS7j: warp to the sim view")
    parser.add_argument("--jpeg_quality", type=int, default=0, help="MS7j: 0 off, else 1..100")
    parser.add_argument("--blur_sigma", type=float, default=0.0, help="MS7j: px at 224")
    parser.add_argument("--exposure_stops", type=float, default=0.0, help="MS7j: exposure, stops")
    parser.add_argument("--hard_light", action="store_true", help="MS7j: hard light rig")
    parser.add_argument("--track_lag_ms", type=float, default=0.0, help="MS7k: arm lag, in ms")
    parser.add_argument(
        "--couple_overhead",
        action="store_true",
        help="MS7k: the overhead shift also moves every perceived position by -d",
    )
    parser.add_argument(
        "--native_view",
        action="store_true",
        help="the moved cameras are the rig's own: no warp back, the marker in the moved view",
    )
    parser.add_argument(
        "--camera_spread",
        type=float,
        default=0.0,
        help=f"each episode moves both cameras by up to this many times {SPREAD_DEG:g} deg, "
        f"{SPREAD_OVERHEAD_M:g} m (overhead) and {SPREAD_WRIST_M:g} m (wrist) an axis",
    )
    parser.add_argument(
        "--desk_drop", type=float, default=0.0, help="m, the desk under the arm base's origin"
    )
    parser.add_argument(
        "--desk_row", action="store_true", help="--desk_drop: the target row's z from the desk"
    )
    parser.add_argument(
        "--part_looks",
        action="store_true",
        help="each part in any colour, white and clear too, with a hollow underside",
    )
    parser.add_argument(
        "--sparse_turned",
        type=float,
        default=0.0,
        help="--sparse_gap: the share of bricks with the underside up or on the long side",
    )
    parser.add_argument(
        "--wide_area",
        action="store_true",
        help="--sparse_gap: no tray, bricks over twice its floor, the boxes further out",
    )
    parser.add_argument(
        "--flat_tray",
        action="store_true",
        help="--tray --tray_lean 45: the printed tray's larger floor and low walls, in any colour",
    )


def _offset(text: str, name: str) -> tuple[float, ...]:
    if not text:
        return ()
    values = tuple(float(v) for v in text.split(","))
    if len(values) != 6:
        raise ValueError(f"--{name} needs exactly six numbers, got {len(values)}")
    return values


def stress_from_args(args) -> Stress:
    """The parsed ``Stress``. Raises ``ValueError`` on a bad combination."""
    stress = Stress(
        **{
            name: getattr(args, name, default)
            for name, default in (
                ("sparse_gap", 0.0),
                ("obs_delay", 0),
                ("overhead_fov_delta", 0.0),
                ("wrist_fov_delta", 0.0),
                ("warp_back", False),
                ("jpeg_quality", 0),
                ("blur_sigma", 0.0),
                ("exposure_stops", 0.0),
                ("hard_light", False),
                ("track_lag_ms", 0.0),
                ("couple_overhead", False),
                ("native_view", False),
                ("camera_spread", 0.0),
                ("desk_drop", 0.0),
                ("desk_row", False),
                ("part_looks", False),
                ("sparse_turned", 0.0),
                ("wide_area", False),
                ("flat_tray", False),
            )
        },
        overhead_offset=_offset(getattr(args, "overhead_offset", ""), "overhead_offset"),
        wrist_offset=_offset(getattr(args, "wrist_offset", ""), "wrist_offset"),
    )
    fov = stress.overhead_fov_delta != 0.0 or stress.wrist_fov_delta != 0.0
    if fov and not (stress.warp_back or stress.native_view):
        raise ValueError(
            "a fov delta needs --warp_back, the real path to the sim view, or --native_view"
        )
    if stress.warp_back and not (stress.overhead_offset or stress.wrist_offset or fov):
        raise ValueError("--warp_back needs a camera offset or a fov delta")
    if stress.warp_back and (stress.native_view or stress.camera_spread):
        raise ValueError("--warp_back refuses --native_view and --camera_spread")
    if stress.native_view and not (stress.overhead_camera_on() or stress.wrist_camera_on()):
        raise ValueError("--native_view needs a camera offset, a fov delta or --camera_spread")
    if not 0 <= stress.jpeg_quality <= 100:
        raise ValueError("--jpeg_quality must lie in 0 to 100")
    floats = (stress.sparse_gap, stress.overhead_fov_delta, stress.wrist_fov_delta)
    floats += (stress.blur_sigma, stress.exposure_stops, *stress.overhead_offset)
    floats += (stress.track_lag_ms, stress.camera_spread, stress.desk_drop)
    if not all(math.isfinite(v) for v in floats + stress.wrist_offset):
        raise ValueError("the stress knobs must be finite")
    if stress.sparse_gap < 0 or stress.blur_sigma < 0 or stress.obs_delay < 0:
        raise ValueError("--sparse_gap, --blur_sigma and --obs_delay must not be negative")
    if stress.track_lag_ms < 0:
        raise ValueError("--track_lag_ms must not be negative")
    if stress.camera_spread < 0:
        raise ValueError("--camera_spread must not be negative")
    if stress.desk_drop < 0:
        raise ValueError("--desk_drop must not be negative")
    if stress.desk_row and not stress.desk_drop:
        raise ValueError("--desk_row needs --desk_drop")
    if not 0.0 <= stress.sparse_turned <= 1.0:
        raise ValueError("--sparse_turned must lie in 0 to 1")
    if stress.sparse_turned and not stress.sparse_gap:
        raise ValueError("--sparse_turned needs --sparse_gap")
    if stress.couple_overhead:
        o = stress.overhead_offset
        if not o or any(o[:3]) or not any(o[3:]):
            raise ValueError("--couple_overhead needs an --overhead_offset shift and no angle")
        if stress.warp_back:
            raise ValueError("--couple_overhead refuses --warp_back: the error is uncorrected")
        if stress.native_view or stress.camera_spread:
            raise ValueError("--couple_overhead refuses --native_view and --camera_spread")
        if not getattr(args, "perceived", False):
            raise ValueError("--couple_overhead moves the perceived state: it needs --perceived")
        if getattr(args, "classifier", ""):
            # The classifier's narrow view aims the moved camera at the shifted centre, so its
            # crop would miss the part by the shift, unlike a crop around the real detection.
            raise ValueError("--couple_overhead refuses --classifier")
    if stress.obs_delay and (getattr(args, "dagger_dir", "") or getattr(args, "record_all", False)):
        # The recorder would save the delayed frame next to the current state and depth.
        raise ValueError("--obs_delay refuses --dagger_dir and --record_all")
    if stress.overhead_camera_on() and getattr(args, "frame_jitter", False):
        raise ValueError("overhead camera knobs refuse --frame_jitter, which rewrites the pose")
    if stress.wide_area:
        if not stress.sparse_gap or getattr(args, "tray", False):
            raise ValueError("--wide_area needs --sparse_gap and refuses --tray")
        if getattr(args, "desk_boxes", 0) != 4 or getattr(args, "box_draw", 0):
            raise ValueError("--wide_area has four boxes of its own: it needs --desk_boxes 4")
    if stress.flat_tray:
        lean = getattr(args, "tray_lean", 0.0) if getattr(args, "tray", False) else 0.0
        if lean != layout.FLAT_TRAY_LEAN_DEG or getattr(args, "deep_tray", False):
            raise ValueError("--flat_tray needs --tray --tray_lean 45 and refuses --deep_tray")
        if getattr(args, "desk_boxes", 0) != 4 or getattr(args, "box_draw", 0):
            raise ValueError("--flat_tray moves the four boxes: it needs --desk_boxes 4")
    if stress.sparse_gap:
        if not getattr(args, "tray", False) and not stress.wide_area:
            raise ValueError("--sparse_gap needs --tray or --wide_area")
        if getattr(args, "tray_refill", False):
            raise ValueError("--sparse_gap refuses --tray_refill")
    return stress
