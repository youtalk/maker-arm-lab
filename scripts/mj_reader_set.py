"""The brick reader's training set: simulated pictures of parts in a tray, each with every part's
place.

One picture is one scene of 1 to ``MOST`` parts. Half of the scenes are laid by ``lay``: flat on one
of their sides, many flush against a neighbour, which the segmenter reads as one brick. The other
half is poured and comes to rest on a heap. The tray's size, walls and colour, the desk, the boxes,
the parts' colours, the room's light and the arm's pose are drawn per scene, and the camera stands
near the first real arm's, whose lens the pictures have. ``perception_stack/reader.py`` owns the
view and the meaning of the labels.

    MUJOCO_GL=egl PYTHONPATH=$PWD/source .venv/bin/python scripts/mj_reader_set.py \\
        --out_dir /tmp/reader/0 --seed 0 --pictures 200

One process renders about one picture a second on a CPU alone (``MUJOCO_GL=osmesa``, or ``egl`` with
Mesa), so a set is many processes with seeds of their own. Writes ``<out_dir>/<seed>_<n>.jpg`` (the
view, SIZE px) and one line of JSON per picture into ``<out_dir>/<seed>.jsonl``: the scene, the
camera's place and, for each part, its name, kind, state, centre, size, yaw and the share of it that
the camera sees. Prints exactly one ``READER_SET_OK`` or ``READER_SET_FAIL`` line on every exit path
and exits through ``os._exit``. """

from __future__ import annotations

import argparse
import colorsys
import gc
import importlib.util
import io
import itertools
import json
import math
import os
import random
import sys
import time
import traceback
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
from PIL import Image, ImageFilter

from maker_arm_lab.core import cameras, desk_boxes, layout, parts
from maker_arm_lab.core.layout import quat_mul
from maker_arm_lab.mj import scene
from maker_arm_lab.mj.env import MjLegoSortEnv
from maker_arm_lab.mj.stress import HOLLOW_SHADE, Stress, draw_look, draw_tray_colour
from maker_arm_lab.real.camera_model import matrix_quat
from maker_arm_lab.robots.frames import ARM_JOINT_NAMES, GRIPPER_OPEN_POS, LOOK_JOINT_POS

_spec = importlib.util.spec_from_file_location(
    "reader", Path(__file__).resolve().parents[1] / "perception_stack" / "reader.py"
)
reader = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(reader)

MOST = 40
FAMILIES = ("ldraw", "flat", "joint", "minifig")
"""The families beside bricks and slopes that half of the scenes draw from too."""
LENS = (0.2896, -0.5775, 0.6153)
"""m, the first real arm's overhead lens over the white tray's floor (2027-01-01)."""
LENS_SPREAD_M = 0.04
FOCAL_PX = 685.5
"""That camera's focal length at 1920x1080."""
BASE_OVER_DESK_M = 0.034
TRAY_X, TRAY_Y = (0.11, 0.21), (0.13, 0.225)
"""m, the ranges of the tray's inner sides."""
RIG_TRAY = (0.130, 0.160)
"""m, the inner sides of the white tray on the first real arm's shelf."""
RIG_LAMP = (math.radians(63.0), math.radians(90.0))
"""That room's lamp in the evening, from the shadows of 14 bricks: how far off straight down it
shines, and which way over the shelf (towards +y)."""
LAMP_FRAMES = 6
"""How many renders one picture is the mean of. They share the room's lamps, and a lamp stands a
little elsewhere in each: it is broad, and its shadow has a soft edge."""
LAMP_M, SHADOW_HALF_M = 1.5, 0.6
"""m, a lamp's distance and half the side of its shadow map: the view, the arm and the boxes."""
# fmt: off
LEGO = (
    "f4f4f4", "f4f4f4", "a0a5a9", "6c6e68", "05131d", "c91a09", "720e0f", "0055bf",
    "0a3463", "36aebf", "9fc3e9", "237841", "184632", "bbe90b", "4b9f4a", "f2cd37",
    "f8bb3d", "fe8a18", "e4cd9e", "958a73", "582a12", "3f3691", "ac78ba", "e4adc8",
    "923978", "078bc9",
)
# fmt: on
"""The makers' usual colours, white twice."""


class _TokenEmittingParser(argparse.ArgumentParser):
    def error(self, message: str):
        self.print_usage(sys.stderr)
        print("READER_SET_FAIL " + json.dumps({"reason": "usage", "detail": message}), flush=True)
        os._exit(2)


def parse_args(argv=None) -> argparse.Namespace:
    parser = _TokenEmittingParser(description=__doc__)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--pictures", type=int, default=200)
    parser.add_argument(
        "--rig_like",
        type=float,
        default=0.0,
        help="the share of the pictures with the first real arm's tray, lamp and lens, each nearly",
    )
    parser.add_argument("--most", type=int, default=MOST, help="the most parts in one scene")
    args = parser.parse_args(argv)
    if args.pictures <= 0 or args.most <= 0:
        parser.error("--pictures and --most must be positive")
    if not 0.0 <= args.rig_like <= 1.0:
        parser.error("--rig_like is a share")
    return args


def _corners(x: float, y: float, yaw: float, size) -> list[tuple[float, float]]:
    c, s, hx, hy = math.cos(yaw), math.sin(yaw), size[0] / 2, size[1] / 2
    ends = ((hx, hy), (-hx, hy), (-hx, -hy), (hx, -hy))
    return [(x + c * a - s * b, y + s * a + c * b) for a, b in ends]


def _apart(a, b) -> bool:
    """Whether two rectangles, as corners, share no point: one of their sides separates them."""
    for one, other in ((a, b), (b, a)):
        for i in range(2):
            nx, ny = one[i + 1][0] - one[i][0], one[i + 1][1] - one[i][1]
            p = [nx * x + ny * y for x, y in one]
            q = [nx * x + ny * y for x, y in other]
            if max(p) < min(q) or max(q) < min(p):
                return True
    return False


def lay(rng: random.Random, sizes, gap: float, radius: float = math.inf) -> list[tuple]:
    """``layout.sample_sparse_poses`` for parts that may touch: an (x, y, yaw) in the tray for each
    footprint. At the chance ``gap`` a part lies flush against one that lies already, 0 to 1.2 mm
    off it. Raises ``ValueError`` where the parts find no room."""
    (x0, x1), (y0, y1) = layout.tray_bounds()
    placed, boxes = {}, []
    for k in sorted(range(len(sizes)), key=lambda k: -sizes[k][0] * sizes[k][1]):
        for _ in range(300):
            if placed and rng.random() < gap:
                j = rng.choice(list(placed))
                ox, oy, oyaw = placed[j]
                turn = rng.choice((0, 1))
                mine = sizes[k][::-1] if turn else sizes[k]
                axis, sign = rng.choice((0, 1)), rng.choice((-1, 1))
                way = [0.0, 0.0]
                way[axis] = sign * ((sizes[j][axis] + mine[axis]) / 2 + rng.uniform(1e-4, 1.2e-3))
                way[1 - axis] = rng.uniform(-0.45, 0.45) * (sizes[j][1 - axis] + mine[1 - axis])
                if rng.random() < 0.4:  # as people put them: their ends in one line
                    way[1 - axis] = rng.choice((-1, 1)) * (sizes[j][1 - axis] - mine[1 - axis]) / 2
                c, s = math.cos(oyaw), math.sin(oyaw)
                x, y = ox + c * way[0] - s * way[1], oy + s * way[0] + c * way[1]
                yaw = oyaw + turn * math.pi / 2
            else:
                x, y, yaw = rng.uniform(x0, x1), rng.uniform(y0, y1), rng.uniform(-math.pi, math.pi)
            box = _corners(x, y, yaw, sizes[k])
            if all(x0 < a < x1 and y0 < b < y1 for a, b in box) and all(
                _apart(box, other) for other in boxes
            ):
                placed[k] = (x, y, yaw)
                boxes.append(box)
                break
        else:
            raise ValueError(f"no room for {len(sizes)} parts")
    return [placed[k] for k in range(len(sizes))]


def build(rng: random.Random, most: int, rig: bool = False) -> tuple[MjLegoSortEnv, dict]:
    """One scene at rest: its env, and what it is. With ``rig`` in the real arm's tray, with more
    parts on their sides."""
    count = rng.randint(1, most if rng.random() < 0.7 else min(8, most))
    families = FAMILIES if rng.random() < 0.5 else ()
    kinds = parts.catalog(families)
    if rng.random() < 0.25:  # a heap of a few kinds, as a tray of 2x4s is
        kinds = rng.sample(kinds, 3)
    laid, tray = rng.random() < (0.7 if rig else 0.5), rig or rng.random() < 0.9
    sides = (rng.uniform(*TRAY_X), rng.uniform(*TRAY_Y))
    if rig:
        sides = tuple(v + rng.uniform(-0.004, 0.004) for v in RIG_TRAY)
    # the parts must find room on the floor, where they lie flat
    room = (0.45 if laid else 1.6) * sides[0] * sides[1]
    drawn = [rng.choice(kinds) for _ in range(count)]
    while len(drawn) > 1 and sum(p.size[0] * p.size[1] for p in drawn) > room:
        drawn.pop()
    layout.TRAY_INTERIOR = sides
    layout.TRAY_CENTER = (
        rng.uniform(0.09 + sides[0] / 2, 0.30 - sides[0] / 2),
        rng.uniform(-0.01, 0.01),
    )
    layout.TRAY_WALL_HEIGHT = 0.012 if rig else rng.uniform(0.008, 0.03)
    draw = layout.sample_run_draw(rng)
    draw["slot_colors"] = (0, 1, 2, 3)
    env = MjLegoSortEnv(
        1,
        draw,
        num_bricks=len(drawn),
        parts=drawn,
        desk_boxes=4,
        tray=tray,
        tray_lean_deg=rng.choice((45.0, 45.0 if rig else rng.uniform(1.0, 45.0))) if tray else 0.0,
        class_names=parts.PART_CLASSES,
        stress=Stress(
            part_looks=True,
            flat_tray=tray,
            desk_drop=BASE_OVER_DESK_M,
            sparse_gap=rng.uniform(0.05, 0.95) if laid else 0.0,  # ``lay`` reads it as a chance
            sparse_turned=(rng.uniform(0.3, 0.9) if rig else rng.uniform(0.0, 0.7))
            if laid
            else 0.0,
        ),
    )
    env.cameras = False  # no policy frames
    env.reset(seed=rng.randrange(2**31))
    return env, {"laid": laid, "tray": tray, "families": bool(families), "rig": rig}


def pose_arm(env, rng: random.Random) -> str:
    """Where the arm stands while the picture is taken: mostly in the waiting pose of the real
    one."""
    d, h = env.datas[0], env.handles
    u = rng.random()
    spread = (0.04,) * 6 if u < 0.75 else (0.6, 0.25, 0.25, 0.25, 0.3, 1.5)
    for k, name in enumerate(ARM_JOINT_NAMES):
        d.qpos[h.joint_qpos[k]] = LOOK_JOINT_POS[name] + rng.uniform(-1, 1) * spread[k]
    for adr in h.joint_qpos[6:]:
        d.qpos[adr] = rng.uniform(0.0, GRIPPER_OPEN_POS)
    d.qvel[:] = 0.0
    mujoco.mj_forward(env.models[0], d)
    return "waiting" if u < 0.75 else "anywhere"


def _near(rgb, rng: random.Random) -> list[float]:
    """A colour as good as ``rgb``."""
    return [min(max(c + rng.gauss(0, 0.02), 0.01), 1.0) for c in rgb]


def paint(env, rng: random.Random, rig: bool = False) -> None:
    """Colours for everything in the scene. In a third of the scenes half of the parts have the
    tray's own colour, as a white brick in a white tray."""
    m, h = env.models[0], env.handles
    white = _near([rng.uniform(0.6, 1.0)] * 3, rng)
    floor = white if rig or rng.random() < 0.45 else draw_tray_colour(rng)
    m.geom_rgba[env._tray_geoms, :3] = floor
    alike = 0.5 if rng.random() < 0.33 else 0.0
    for geoms in h.body_geoms:
        u = rng.random()
        if u < alike:
            shade = rng.uniform(0.85, 1.15)
            rgba = (*_near([shade * c for c in floor], rng), 1.0)
        elif u < alike + 0.7 * (1 - alike):
            code, shade = rng.choice(LEGO), rng.uniform(0.75, 1.1)
            rgba = (*_near([int(code[i : i + 2], 16) / 255 * shade for i in (0, 2, 4)], rng), 1.0)
        else:
            rgba = draw_look(rng)
        dark = rng.uniform(*HOLLOW_SHADE)
        hollow = (*(dark * c for c in rgba[:3]), rgba[3])
        for g in geoms:
            m.geom_rgba[g] = hollow if g in env._hollow_geoms else rgba
    wood = colorsys.hsv_to_rgb(rng.uniform(0.05, 0.12), rng.uniform(0.0, 0.5), rng.uniform(0.2, 1))
    grey = (rng.uniform(0.05, 1.0),) * 3
    m.geom_rgba[h.desk_geom, :3] = rng.choice((wood, grey))
    boxes = (rng.uniform(0.02, 0.12),) * 3 if rng.random() < 0.7 else rng.choice((wood, grey))
    for g in range(m.ngeom):
        if m.geom(g).name.startswith("desk_box_"):
            m.geom_rgba[g, :3] = boxes


def light(m, rng: random.Random, rig: bool = False) -> list[np.ndarray]:
    """Draw the room's light, and return the directions of its 0 to 3 lamps, often low ones: the
    real room's stands 30 degrees high. The lamps cast the shadows. The rest comes from everywhere
    and is often colder. ``level`` is what the floor gets from both together. With ``rig`` there is
    one lamp, near where the real one is, and a shadow has about 0.55 of the floor's light."""
    level, share = rng.uniform(0.5, 1.15), rng.uniform(0.1, 0.75)
    warm, cold = sorted(rng.uniform(2700.0, 9000.0) for _ in range(2))
    lamps = [np.array(_down(rng, 68.0)) for _ in range(rng.choice((0, 1, 1, 1, 1, 2, 3)))]
    if rig:
        tilt, turn = RIG_LAMP[0] + rng.gauss(0, 0.07), RIG_LAMP[1] + rng.gauss(0, 0.17)
        side, share = math.sin(tilt), rng.uniform(0.36, 0.60)
        lamps = [np.array([side * math.cos(turn), side * math.sin(turn), -math.cos(tilt)])]
    if not lamps:
        share = 0.0
    ambient, rest = rng.uniform(0.25, 0.8), (1 - share) * level * scene.dome_tint(cold)
    dome, s = m.light("dome").id, m.light("sun").id
    m.light_ambient[dome] = ambient * rest
    m.light_diffuse[dome] = (1 - ambient) * rest
    m.light_specular[dome] = rng.uniform(0.0, 0.3)
    m.light_dir[dome] = _down(rng, 30.0)
    m.light_diffuse[s] = share * level * scene.dome_tint(warm)
    m.light_specular[s] = share * level * rng.uniform(0.0, 0.5)
    return lamps


def aim(m, d, lamp: np.ndarray) -> None:
    """Shine the sun along ``lamp`` at the view's middle. A narrow shadow map around it has no
    stray dots on the floor."""
    s, (x0, x1, y0, y1) = m.light("sun").id, reader.REGION
    m.light_dir[s] = lamp / np.linalg.norm(lamp)
    m.light_pos[s] = np.array([(x0 + x1) / 2, (y0 + y1) / 2, 0.0]) - LAMP_M * m.light_dir[s]
    m.vis.map.shadowclip = SHADOW_HALF_M / m.stat.extent
    mujoco.mj_camlight(m, d)


def _down(rng: random.Random, tilt_max_deg: float) -> list[float]:
    """A unit vector up to ``tilt_max_deg`` off straight down, evenly over that disc."""
    tilt, turn = math.radians(tilt_max_deg * math.sqrt(rng.random())), rng.uniform(0, 2 * math.pi)
    side = math.sin(tilt)
    return [side * math.cos(turn), side * math.sin(turn), -math.cos(tilt)]


def place_camera(
    m, cam: int, rng: random.Random, spread: float = LENS_SPREAD_M
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Put the camera ``cam`` up to ``spread`` beside the real lens and turn it so that its square picture just holds
    the reader's view, at the real camera's pixels per angle. (K, rot, pos, its pixels)."""
    pos = np.array([v + rng.uniform(-1, 1) * spread for v in LENS])
    x0, x1, y0, y1 = reader.REGION
    rays = np.array([(x, y, 0.0) for x in (x0, x1) for y in (y0, y1)]) - pos
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    z = rays.sum(0) / np.linalg.norm(rays.sum(0))
    x = np.cross(z, (0.0, 0.0, 1.0))
    x /= np.linalg.norm(x)
    rot = np.column_stack([x, np.cross(z, x), z])
    at = rays @ rot
    reach = 1.02 * float(np.abs(at[:, :2] / at[:, 2:]).max())
    focal = FOCAL_PX * rng.uniform(0.85, 1.3)
    size = math.ceil(2 * reach * focal)
    m.cam_pos[cam] = pos
    m.cam_quat[cam] = quat_mul(matrix_quat(rot), cameras.ROS_TO_MUJOCO_CAM)
    m.cam_fovy[cam] = math.degrees(2 * math.atan(size / 2 / focal))
    return np.array([[focal, 0, size / 2], [0, focal, size / 2], [0, 0, 1.0]]), rot, pos, size


def shoot(env, cam: int, size: int, rng: random.Random, rig: bool = False) -> np.ndarray:
    """The camera's picture: the mean over a broad light's directions, a soft lens, the sensor's
    noise and the stream's JPEG."""
    m, d = env.models[0], env.datas[0]
    lamps = light(m, rng, rig)
    s, full = m.light("sun").id, m.light_diffuse[m.light("sun").id].copy()
    broad = rng.choice((rng.uniform(0.0, 0.04), rng.uniform(0.04, 0.18)))
    if rig:  # its shadows have an edge
        broad = rng.uniform(0.0, 0.05)
    m.vis.global_.offwidth = m.vis.global_.offheight = size
    frames = []
    with mujoco.Renderer(m, size, size) as r:
        for i in range(LAMP_FRAMES if lamps else 1):
            if lamps:
                lamp = lamps[i % len(lamps)]
                m.light_diffuse[s] = full / -lamp[2]  # a low lamp lights an upright face more
                aim(m, d, lamp + [broad * rng.uniform(-1, 1) for _ in range(3)])
            r.update_scene(d, camera=cam)
            frames.append(r.render().astype(np.float32))
    image = np.mean(frames, axis=0)
    noise = np.random.default_rng(rng.randrange(2**31))
    image = image + noise.normal(0.0, rng.uniform(0.0, 6.0), image.shape)
    pil = Image.fromarray(np.clip(np.round(image), 0, 255).astype(np.uint8))
    pil = pil.filter(ImageFilter.GaussianBlur(rng.uniform(0.0, 1.0)))
    buf = io.BytesIO()
    pil.save(buf, "JPEG", quality=rng.randint(50, 95))
    return np.asarray(Image.open(buf).convert("RGB"))


def seen_share(m, d, eye, body: int, size) -> float:
    """Of 27 points in the part, those whose ray from ``eye`` meets that part first, over those
    whose ray would meet it with nothing else in the scene."""
    own = np.flatnonzero(m.geom_bodyid == body)
    groups = m.geom_group[own].copy()
    alone, first, geom = 0, 0, np.zeros(1, np.int32)
    only = np.array([0, 0, 0, 0, 0, 1], np.uint8)
    centre, rot = d.xpos[body], d.xmat[body].reshape(3, 3)
    for grid in itertools.product((-0.4, 0.0, 0.4), repeat=3):
        ray = centre + rot @ (np.array(grid) * size) - eye
        m.geom_group[own] = 5
        mujoco.mj_ray(m, d, eye, ray, only, 1, -1, geom)
        m.geom_group[own] = groups
        if geom[0] < 0:
            continue
        alone += 1
        mujoco.mj_ray(m, d, eye, ray, None, 1, -1, geom)
        first += geom[0] >= 0 and m.geom_bodyid[geom[0]] == body
    return first / max(alone, 1)


def kind_of(part) -> str:
    """The reader's kind of a part: its class, and of a special part its family."""
    cls = parts.part_class(part)
    if cls in reader.KINDS and cls != "special":
        return cls
    return part.family if part.family in reader.KINDS else "special"


def label(env, eye) -> list[dict]:
    """Every part whose centre lies in the view."""
    m, d = env.models[0], env.datas[0]
    x0, x1, y0, y1 = reader.REGION
    rows = []
    for part, body in zip(env.parts, env.handles.brick_bodies):
        centre = [float(v) for v in d.xpos[body]]
        if not (x0 < centre[0] < x1 and y0 < centre[1] < y1 and 0.0 < centre[2] < 0.1):
            continue
        state, size, yaw = reader.lying(d.xmat[body].reshape(3, 3), part.size)
        rows.append(
            {
                "name": part.name,
                "kind": kind_of(part),
                "state": state,
                "centre": [round(v, 5) for v in centre],
                "size": [round(v, 5) for v in size],
                "yaw": round(yaw, 4),
                "seen": round(seen_share(m, d, eye, body, part.size), 3),
            }
        )
    return rows


def render(args) -> dict:
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    desk_boxes.use_flat_tray()  # the boxes beside the widest tray, and its reach
    layout.sample_sparse_poses = lay
    rng = random.Random(f"reader:{args.seed}")
    done = total = refused = 0
    with open(out / f"{args.seed}.jsonl", "w") as rows:
        while done < args.pictures:
            rig = args.rig_like > 0 and rng.random() < args.rig_like
            try:
                env, what = build(rng, args.most, rig)
            except ValueError:  # no room for the draw
                refused += 1
                if refused > 50 + 5 * args.pictures:
                    raise
                continue
            what["arm"] = pose_arm(env, rng)
            paint(env, rng, rig)
            m = env.models[0]
            k, rot, pos, size = place_camera(
                m, env._cam_overhead, rng, 0.015 if rig else LENS_SPREAD_M
            )
            mujoco.mj_forward(m, env.datas[0])
            found = label(env, pos)
            image = shoot(env, env._cam_overhead, size, rng, rig)
            view = reader.rectify(image, reader.view_homography(k, rot, pos, 0.0))
            name = f"{args.seed}_{done:05d}.jpg"
            Image.fromarray(view).save(out / name, quality=92)
            row = {"picture": name, "camera": [round(float(v), 5) for v in pos], **what}
            rows.write(json.dumps(row | {"parts": found}) + "\n")
            env.close()
            del env, m
            gc.collect()  # the models sit in reference cycles, 11 MB a scene
            done, total = done + 1, total + len(found)
    return {"pictures": done, "parts": total, "refused": refused}


def main(argv=None) -> None:
    code = 1
    try:
        started = time.monotonic()
        result = render(parse_args(argv))
        result["seconds"] = round(time.monotonic() - started, 1)
        print("READER_SET_OK " + json.dumps(result), flush=True)
        code = 0
    except Exception as err:  # noqa: BLE001  one token on every path
        traceback.print_exc()
        reason = {"reason": type(err).__name__, "detail": str(err)}
        print("READER_SET_FAIL " + json.dumps(reason), flush=True)
    finally:
        sys.stdout.flush()
        os._exit(code)


if __name__ == "__main__":
    main()
