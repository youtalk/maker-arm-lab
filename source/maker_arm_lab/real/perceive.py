"""The real perception backend (MS5 design section 4.3 and P2): what ``core.loop`` calls
under ``perceived`` when the env is a rig, backed by the perception worker over ZMQ.

``RealPerception`` has ``core.loop.SimPerception``'s seven members. The loop builds its models
from it per env and hands them what ``overhead``, ``wrist_look`` and ``lift_class`` return;
here those reads take the rig's frames, not the simulator's truth:

- ``overhead`` takes the frame the policy last saw (JPEG, depth, both cameras) and the FK pick
  point, or under ``ahead`` the look that ``look_ahead`` took while the arm carried.
  ``RealPerceiver.perceive`` sends it to the worker and puts the detections in the loop's slots, the
  first ``num_slots`` in the worker's order.
- ``RealPerceiver.reset_episode`` perceives the boxes and labels them
  (``real.rig.label_boxes``); anything but two boxes a side holds the arm.
- ``RealMarker`` finds the gripper tag in the frame the last perceive call sent, in this
  process, and keeps the running mean of look minus FK point, as ``perception.MarkerBias`` does.
  It compares the tag's centre, in x and y only, and only while the arm stands still.
- ``wrist_look`` returns the frozen marker point, the selection's perceived centre, as the
  look's prior; ``RealWrist.look`` finds the part of the target's size near it in the wrist frame.
- ``lift_class`` classifies the part between the jaws in the wrist frame observed at the
  step; the perceiver's ``classify`` returns that class as it is. ``RealClassViews.view``
  classifies the newest wrist frame for the third view (``env.wrist_frame(latest=True)``,
  age-checked, so a stale frame holds the arm), not the frame the lift call used. With
  ``read_lift`` off there is no call and no class, so the box of the selection stays.

The worker works in the arm's base frame. The loop counts heights from the desk, ``env.base_z``
under the base, so ``perceive`` and ``RealMarker.look`` add it to the z of every point.

No noise is drawn: the knob scales the loop passes are not read, and the caller runs the loop
at ``all=0`` so that ``core.torque.ForceSensor`` adds none either. The truth metrics
(``Detection.sim_index`` against the truth, ``MarkerBias.error_mm``) have no truth to read: a
slot is only a slot, and the error reads NaN. Every worker call tags the tick
(``TickLog.note_perception``); a timeout, a worker error or a malformed reply holds the arm
through ``env.trip``.
"""

from __future__ import annotations

import importlib.util
import math
import sys
import threading
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import zmq

from maker_arm_lab.core import desk_boxes
from maker_arm_lab.core.perception import Detection, MarkerBias, PerceivedState
from maker_arm_lab.real import tags, view
from maker_arm_lab.real.arm_shape import ArmShape
from maker_arm_lab.real.camera_model import Pinhole, Pose, quat_matrix
from maker_arm_lab.real.rig import NUM_BOXES, fold_box_yaw, label_boxes

PERCEPTION_STACK = Path(__file__).resolve().parents[3] / "perception_stack"
WARM_UP_TIMEOUT_MS = 10_000
"""How long ``RealPerception.warm_up`` waits. No tick runs yet and the arm holds its pose."""
WORKER_TIMEOUT_MS = 3000
"""A worker call with no reply within this holds the arm. The perception tick cap (2 s) does
not cut a call short: ``RealEnv.step`` checks it only after the tick's calls return, so a
hung worker blocks the loop for up to this long per call (and a tick can carry parts, wrist and
lift calls) while the arm plays its last ``Tracking`` row, which holds still but is not the SDK's
hold."""
MARKER_MAX_M = 0.030
"""m: a gripper tag that reads further than this from its FK point ends the run. The phone or the
base has moved, or the rig is another arm's, and the parts are as far off as the tag."""


BOX_LOOKS = 6
"""How many pictures the warm-up takes at most to find the four boxes. The arm at its start pose
half hides one, and the worker missed that one in 3 to 4 of 10 pictures (2026-12-31)."""
SAME_BOX_M = 0.050
"""Two looks at a box less than this apart are one box."""
SAME_PART_M = 0.020
"""Two looks at a part less than this apart, in x and y, are one part."""


def _load_protocol():
    """``perception_stack/perception_protocol.py``, loaded by path: it lives outside the
    package so the worker's venv can take the file alone."""
    name = "perception_protocol"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, PERCEPTION_STACK / "perception_protocol.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


proto = _load_protocol()


def _finite(values, n: int) -> bool:
    """Whether ``values`` is an ``n``-long sequence of finite numbers: a marker point or a
    wrist look that fails this is a malformed reply, not a miss."""
    return (
        isinstance(values, list | tuple)
        and len(values) == n
        and all(isinstance(v, int | float) and math.isfinite(v) for v in values)
    )


def camera_block(camera, pos, quat) -> dict:
    """The wire's camera block for a ``camera_model.Pinhole`` at ``pos`` and ``quat``."""
    k = (camera.fx, 0.0, camera.cx, 0.0, camera.fy, camera.cy, 0.0, 0.0, 1.0)
    return proto.camera_header(k, (camera.width, camera.height), pos, quat)


class WorkerError(RuntimeError):
    pass


class WorkerClient:
    """A REQ socket to the worker; ``call`` returns the reply or raises ``WorkerError``."""

    def __init__(self, endpoint: str, timeout_ms: int = WORKER_TIMEOUT_MS):
        self._timeout_ms = int(timeout_ms)
        self._socket = zmq.Context.instance().socket(zmq.REQ)
        self._socket.setsockopt(zmq.LINGER, 0)
        self._socket.connect(endpoint)
        self._busy = threading.Lock()
        header, _ = self.call("hello", {"protocol": proto.PROTOCOL_VERSION})
        self.worker_id = str(header.get("worker_id", ""))
        self.serves = tuple(header.get("serves", ()))
        """The image calls that the worker answers."""

    def call(
        self,
        kind: str,
        header: dict | None = None,
        arrays: dict | None = None,
        timeout_ms: int | None = None,
    ):
        """``timeout_ms`` replaces the client's own for this one call."""
        with self._busy:
            self._socket.setsockopt(zmq.RCVTIMEO, int(timeout_ms or self._timeout_ms))
            proto.send_message(self._socket, {"type": kind, **(header or {})}, arrays)
            try:
                reply, out = proto.recv_message(self._socket)
            except zmq.Again as err:
                raise WorkerError(f"{kind}: no reply within the timeout") from err
            except ValueError as err:
                raise WorkerError(f"{kind}: malformed reply frame: {err}") from err
            expected = {"hello": "hello_ack", "shutdown": "shutdown_ack"}.get(kind, kind)
            if reply.get("type") != expected:
                raise WorkerError(f"{kind}: {reply}")
        return reply, out

    def close(self) -> None:
        """A call on another thread ends first: zmq aborts the process when its socket is closed under a
        call, and a Ctrl-C during a late look then cost the run's records."""
        with self._busy:
            self._socket.close(0)


FEW_HIDDEN = 5
"""Of the 49 points of ``Hidden.area``. A call to the worker holds the arm for 1.1 s. So with no part
left the loop goes on without one while the arm still hides more than these of what no look saw."""
ONE_PLACE = 1
"""Of the same points, 23 by 30 mm apart: one that no look saw does not keep the run going. The hand
over the shelf hides one for seconds, and a part that any look saw is remembered under the arm."""
SKIPS_MAX = 6
"""The most looks that are put off so: 2 s at ``real.env.LOOK_AGAIN_EVERY`` and half pace."""


@dataclass(frozen=True)
class OverheadLook:
    """One perceive call's input: the frame bundle and the FK pick point. A look taken ahead gets its
    bundle with the answer (``RealPerception._take``)."""

    header: dict | None
    arrays: dict | None
    pick: tuple[float, float, float]
    arm: list[np.ndarray] | None = None
    """The arm in the frame (``RealEnv.overhead_arm``) of a look taken during a carry, None for the
    last step's."""
    reply: Future | None = None
    """The worker's answer to a look taken ahead, which may still be on its way, or to the warm-up's."""


def add_boxes(known, seen) -> list:
    """``known`` and the poses of ``seen`` that stand at none of them. Pure."""
    return [*known, *(p for p in seen if all(math.dist(p[:2], b[:2]) > SAME_BOX_M for b in known))]


def _near(d: Detection, places) -> bool:
    """Whether ``d`` lies at one of ``places``. A NaN place is none."""
    return any(math.dist(d.centre[:2], p[:2]) < SAME_PART_M for p in places)


class Hidden:
    """What the arm hides of the picking area in one overhead picture."""

    def __init__(self, backend: RealPerception, look: OverheadLook):
        env, cam = backend.env, look.header["camera"]
        k, (width, height) = cam["k"], cam["size"]
        camera = Pinhole(width, height, k[0], k[4], k[2], k[5])
        pose = Pose.from_pos_quat(cam["pose"]["pos"], cam["pose"]["quat"])
        self._down = np.array([0.0, 0.0, env.base_z])
        poses = env.overhead_arm() if look.arm is None else look.arm
        covers = backend.arm_shape.outline(camera, pose, poses)
        self._covers = lambda p: covers(p - self._down)
        (cx, cy), (lx, ly) = env.rig.tray_centre, env.rig.tray_interior
        area = Detection((cx, cy, 0.0), (1.0, 0.0, 0.0, 0.0), (lx, ly, 0.0), "", -1)
        self.area = np.asarray(self._covers(self._grid(area)), bool)
        """Which points of the area's grid the arm hides."""
        self.any = bool(self.area.any())

    @staticmethod
    def _grid(d: Detection) -> np.ndarray:
        """(49, 3): points spread over the footprint of ``d``, over the desk."""
        u = (np.arange(7) - 3.0) / 6.0
        local = np.stack([*(g.ravel() for g in np.meshgrid(u, u)), np.zeros(49)], axis=1)
        return local * d.size @ quat_matrix(d.quat).T + d.centre

    def __call__(self, d: Detection) -> bool:
        """Whether most of the place of ``d`` is behind the arm."""
        return self.any and bool(self._covers(self._grid(d)).mean() > 0.5)


class RealPerceiver:
    """``perception.Perceiver``'s surface on the worker."""

    def __init__(self, backend: RealPerception):
        self.backend = backend
        self.views = None  # the loop sets ``class_views``' model here
        self._box_poses: tuple[tuple[float, float, float], ...] = ()
        self.last_look: OverheadLook | None = None
        self.sizes: list[tuple[float, float, float]] = []
        """The size in each slot of the last perceive call. The loop perceives only to select, so
        through a cycle these are the ones its target was selected from."""
        self._seen: list[Detection] = []
        self._kept: list[Detection] = []
        """Those of ``_seen`` that the last look did not show, because the arm hid their places."""
        self._unseen = np.True_
        """The points of the area (``Hidden.area``) that no look has seen since something may have come
        to lie there. A place that a look saw empty stays empty while the last cycle let go of its part
        over a box (``put``) and no other part went out of plain view. In run 8 of the first arm
        (2026-12-31) the hand hovered over the empty shelf, hid another piece of it each time, and the
        loop looked six times more, for 12 s."""
        self._skips = 0
        self.blind = False
        """Whether the arm hid more than ``FEW_HIDDEN`` points of the area in the last look."""
        self.took = self.put = False
        """Whether the last cycle lifted its target, and whether it let go of it over a box. The loop
        sets both before each look."""
        self.not_parts = 0
        """How many detections lay on the arm, or had a size that the rig does not name."""

    @property
    def box_poses(self) -> tuple[tuple[float, float, float], ...]:
        return self._box_poses

    @property
    def bias(self) -> tuple[float, float, float]:
        """No truth on a rig: the camera's bias is unknown."""
        return (math.nan, math.nan, math.nan)

    @property
    def box_sizes(self) -> tuple[tuple[float, float, float], ...]:
        """The rig's boxes are the MS7a box (``desk_boxes.interior``): no size is perceived."""
        return desk_boxes.interiors(len(self._box_poses))

    def reset_episode(self, true_boxes, true_sizes=()) -> None:
        """Perceive and label the four boxes in the current frame. ``true_boxes`` is the
        env's blind (NaN) poses and ``true_sizes`` the MS7e box draw's sizes; neither is read.
        The first episode takes the boxes that the warm-up found."""
        found, self.backend.boxes = self.backend.boxes, []
        if not found:
            frame = self.backend.env.overhead_frame()
            reply, _ = self.backend.request("boxes", frame.header, frame.arrays)
            found = reply.get("poses", [])
        try:
            poses = [(x, y, fold_box_yaw(yaw)) for x, y, yaw in found]
            self._box_poses = tuple(label_boxes(poses))
        except ValueError as err:
            self.backend.env.trip("boxes", str(err))
        view.put_scene((), self._box_poses)

    def forget(self, tried: bool) -> bool:
        """The wrist camera found nothing at the target's place. True: the part is taken for gone, and
        the next look reads every place again. So it is when that place came from memory, because the
        arm hid it in the last look, or when the jaws closed there before (``tried``). A part in plain
        view stays: the wrist look misses one in 25. On 2027-01-01 the hand pushed a brick aside and
        then went down at its old place five times in two tries, while the wrist camera found nothing
        six times."""
        place = self.backend.env.marker_points[0].tolist()
        plain = [d for d in self._seen if not _near(d, [k.centre for k in self._kept])]
        if not tried and any(_near(d, [place]) for d in plain):
            return False
        self._seen = [d for d in self._seen if not _near(d, [place])]
        self._unseen = np.True_
        return True

    def put_off(self) -> bool:
        """Put the next look off if the arm still hides most of what no look of the streak saw. It
        takes the arm's place of this step and the camera's of the last look, and no picture."""
        if self._seen or not np.ndim(self._unseen) or self._skips >= SKIPS_MAX:
            return False
        hidden = self.backend.hidden(replace(self.last_look, arm=None))
        off = bool((self._unseen & hidden.area).sum() > FEW_HIDDEN)
        self._skips += off
        return off

    def perceive(self, look: OverheadLook | None) -> PerceivedState:
        """What ``look`` shows. None is a look that was put off (``RealPerception.overhead``)."""
        if look is None:
            return PerceivedState([], self._box_poses, covered=True)
        if look.reply is None:
            reply, _ = self.backend.request("parts", look.header, look.arrays)
        else:
            frame, (reply, _) = self.backend.answer(look.reply)
            look = replace(look, header=frame.header, arrays=frame.arrays)
        hidden = self.backend.hidden(look)
        self.last_look, self.blind = look, bool(hidden.area.sum() > FEW_HIDDEN)
        self.backend.drop_fresh_look()
        named, others = self._parts(reply)
        self.not_parts += others
        seen = [d for d in named if not hidden(d)]
        # A part under the arm is unknown, not gone: it stays where the last look saw it, unless
        # it was the target (the frozen marker, or where the wrist camera found it) of a cycle that
        # lifted it.
        gone = self.backend.target_places() if self.took else []
        self._keep(seen, hidden, gone)
        seen += self._kept
        self.not_parts += sum(hidden(d) for d in named)
        detections = [replace(d, sim_index=j) for j, d in enumerate(seen[: self.backend.num_slots])]
        empty = not detections and not self._seen
        places = [*gone, *(d.centre for d in detections)]
        if any(not hidden(d) and not _near(d, places) for d in self._seen):
            # A part went out of plain view. The hand pushed it, or the segmenter missed it: one more
            # look at every place.
            self._unseen = np.ones_like(hidden.area)
        else:
            self._unseen = self._unseen & hidden.area if empty or self.put else hidden.area
        self._skips = self._skips if empty else 0
        self._seen, self.backend.wrist_place = detections, None
        self.sizes = [d.size for d in detections]
        view.put_scene(detections, self._box_poses)
        unseen = hidden.area if detections else self._unseen
        return PerceivedState(detections, self._box_poses, covered=bool(unseen.sum() > ONE_PLACE))

    def refresh(self, look: OverheadLook) -> None:
        """Bring the memory up to date with a look that no selection waits for
        (``RealPerception.fresh_look``). The cycle's target and the sizes stay those of its
        selection."""
        frame, (reply, _) = self.backend.answer(look.reply)
        hidden = self.backend.hidden(replace(look, header=frame.header, arrays=frame.arrays))
        seen = [d for d in self._parts(reply)[0] if not hidden(d)]
        self._keep(seen, hidden, [])
        self._seen, self._unseen = seen + self._kept, hidden.area
        view.put_scene(self._seen, self._box_poses)

    def _parts(self, reply: dict) -> tuple[list[Detection], int]:
        """The detections of a ``parts`` reply that have a size the rig names, and the number of the
        others."""
        found = []
        for d in reply.get("detections", []):
            try:
                proto.validate_detection(d)
            except ValueError as err:
                self.backend.env.trip("perception", str(err))
            found.append(
                Detection(
                    centre=self.backend.over_desk(d["centre"]),
                    quat=tuple(float(v) for v in d["quat"]),
                    size=tuple(float(v) for v in d["size"]),
                    cls=d["cls"],
                    sim_index=-1,
                )
            )
        named = [d for d in found if self.backend.env.rig.may_lie(d.size)]
        return named, len(found) - len(named)

    def _keep(self, seen: list[Detection], hidden: Hidden, gone: list) -> None:
        """Keep the known parts whose places the arm hides in a look that shows ``seen``."""
        places = [*gone, *(s.centre for s in seen)]
        self._kept = [d for d in self._seen if hidden(d) and not _near(d, places)]

    def classify(self, true_cls: str, part: int | None = None) -> str:
        """The wrist class ``lift_class`` measured, as it is."""
        return true_cls


class RealMarker:
    """``perception.MarkerBias``'s surface: the gripper tag, looked for in the frame of the
    last perceive call.

    A look is where the overhead camera shows the tag's centre, less where the FK puts it
    (``RealEnv.gripper_tag``). ``scripts/real_register_base.py`` made that zero on average, so the
    estimate is what has changed since: the phone moved on its tripod, or the base moved. The
    calls differ from the simulator's marker in two ways:

    - x and y only. The camera's ray is met with the height that the FK gives the tag, and the
      estimate's z stays 0. The worker takes a part's z from the rig's floor and not from the
      camera's pose, so a z estimate would add an error.
    - No look while the arm moves. The frame is older than the joint angles by its age and by its
      way from the phone, which nothing here measures. Such a call is a miss, as is a frame that
      does not show the tag, and the estimate stays.
    """

    def __init__(self, backend: RealPerception, perceiver: RealPerceiver):
        self.backend, self.perceiver = backend, perceiver
        self.looks = 0
        self.misses = 0
        self._sum = (0.0, 0.0, 0.0)

    @property
    def estimate(self) -> tuple[float, float, float]:
        return tuple(s / max(self.looks, 1) for s in self._sum)

    def look(self, fk_point) -> None:
        """``fk_point``, the pick point, is ``MarkerBias``'s and is not read: the tag has its own."""
        env, last = self.backend.env, self.perceiver.last_look
        env.ticks.note_perception()
        # The arm was on its way in a look taken during a carry, and the FK below is the last step's.
        fk = env.gripper_tag() if last.arm is None else None
        seen = None if fk is None else self._find(last, float(fk[2]))
        if seen is None:
            self.misses += 1
            return
        dx, dy = float(seen[0] - fk[0]), float(seen[1] - fk[1])
        if math.hypot(dx, dy) > MARKER_MAX_M:
            env.trip(
                "marker",
                f"the overhead camera shows the gripper tag {1e3 * math.hypot(dx, dy):.0f} mm from "
                "where the arm holds it; register the base again (scripts/real_register_base.py)",
            )
        self._sum = (self._sum[0] + dx, self._sum[1] + dy, 0.0)
        self.looks += 1

    def _find(self, last: OverheadLook, z: float):
        """The tag's centre in the base frame at height ``z``, or None where the frame does not
        show the tag."""
        env, cam = self.backend.env, last.header["camera"]
        k, (width, height) = cam["k"], cam["size"]
        camera = Pinhole(width, height, k[0], k[4], k[2], k[5])
        try:
            corners = tags.detect_in_jpeg(camera, last.arrays["rgb_jpeg"].tobytes())
        except (ValueError, OSError) as err:
            env.trip("perception", f"the overhead frame: {err}")
        if env.rig.tag_id not in corners:
            return None
        pose = Pose.from_pos_quat(cam["pose"]["pos"], cam["pose"]["quat"])
        return tags.tag_on_plane(camera, pose, corners[env.rig.tag_id], z)

    correct = MarkerBias.correct

    def error_mm(self) -> float:
        return math.nan


@dataclass
class LateLook:
    """A wrist look on its way (``RealWrist.ask``). Its picture is taken, and the worker reads it from
    ``go`` on."""

    send: Callable[[], Future]
    read: Callable[[Future], tuple | None]
    call: Future | None = None

    @property
    def sent(self) -> bool:
        return self.call is not None

    def go(self) -> None:
        if not self.sent:
            self.call = self.send()

    def done(self) -> bool:
        return self.sent and self.call.done()

    def result(self) -> tuple | None:
        self.go()
        return self.read(self.call)


class RealWrist:
    """``perception.WristCamera``'s surface: the target near the prior in the wrist frame.

    The look takes out the overhead camera's error, and most of an error of the arm's own angles: the
    camera sees the part from the tool, and the jaws close by the same FK a few centimetres lower.
    With the first arm's joint zeros 20 % wrong, 1.4 mm of 8.5 mm remain (rms, a calculation over 40
    poses). It needs the camera's place on the gripper (``rig.wrist_pos`` and ``wrist_rot``) and the
    frame's own time (``rig.wrist_latency_s``)."""

    def __init__(self, backend: RealPerception):
        self.backend = backend

    def look(self, xy, yaw: float, hidden: bool):
        """``xy`` is the prior's, and the backend has its z and the target's size
        (``RealPerception.wrist_look``, which the loop calls right before)."""
        return self._read(self.backend.request("wrist", *self._picture(xy)))

    def ask(self, xy, yaw: float, hidden: bool) -> LateLook:
        """``look``, answered while the arm goes on. The picture and its camera's place are this
        step's, also when the worker gets them later (``LateLook.go``). In run 8 of the first arm
        (2026-12-31) a look of 0.1 to 0.16 s stopped the hand 32 mm over the shelf."""
        picture = self._picture(xy)
        return LateLook(
            lambda: self.backend.submit("wrist", *picture),
            lambda call: self._read(self.backend.answer(call)),
        )

    def _picture(self, xy) -> tuple[dict, dict]:
        env, (z, size) = self.backend.env, self.backend.wrist_target
        header = {
            "camera": env.wrist_camera_header(),
            "prior": [float(xy[0]), float(xy[1]), z],
            "size": list(size),
        }
        return header, {"wrist_rgb": env.wrist_frame()}

    def _read(self, answer):
        env, (reply, _) = self.backend.env, answer
        look = reply.get("look")
        if look is None:
            return None
        if not _finite(look, 3):
            env.trip("perception", f"wrist look {look!r}")
            return None
        look = tuple(float(v) for v in look)
        self.backend.wrist_place = look[:2]
        return look


class RealClassViews:
    """``perception.ClassViews``' surface: a third view is a classification of the newest
    wrist frame. The lift call classified the frame observed at the step; the loop asks for
    the third view in the same iteration, so reading that frame again would repeat the lift's
    class and the vote would never override it (MS7d L5)."""

    def __init__(self, backend: RealPerception):
        self.backend = backend

    def view(self, part: int, true_cls: str, rng=None) -> str:
        env = self.backend.env
        cls, _ = self.backend.classify_wrist(env, env.wrist_frame(latest=True))
        return true_cls if cls is None else cls


class RealPerception:
    """The loop's perception backend on a rig (``core.loop.backend_of``)."""

    def __init__(
        self,
        env,
        client: WorkerClient,
        num_slots: int,
        read_lift: bool = True,
        ahead: bool = False,
        late: bool = False,
        fresh: bool = False,
    ):
        self.env, self.client, self.num_slots = env, client, int(num_slots)
        self.read_lift = read_lift
        self.ahead = ahead
        """Whether the next selection's picture is taken while the arm carries (``look_ahead``)."""
        self.late = late
        """Whether the arm goes on while the look after a stow is read (``ask_look``)."""
        self.fresh = fresh
        """Whether a look that the arm spoiled is followed by one that no selection waits for
        (``fresh_look``)."""
        self._pool = ThreadPoolExecutor(1)
        self._ahead: OverheadLook | None = None
        self._fresh: OverheadLook | None = None
        self._call: Future | None = None
        self.arm_shape = ArmShape()
        self.boxes: list[list[float]] = []
        """The poses that ``warm_up`` found, for the first episode."""
        self.last_marker: RealMarker | None = None
        """The episode's marker, for the payload."""
        self.last_perceiver: RealPerceiver | None = None
        self.wrist_target: tuple[float, tuple[float, float, float]] = (math.nan, (math.nan,) * 3)
        """The z (in the arm's base frame) and the size of the wrist look's target."""
        self.wrist_place: tuple[float, float] | None = None
        """Where the cycle's last wrist look found its target, in x and y."""

    def hidden(self, look: OverheadLook) -> Hidden:
        return Hidden(self, look)

    def over_desk(self, point) -> tuple[float, float, float]:
        """A point of the arm's base frame with its z counted from the desk."""
        x, y, z = (float(v) for v in point)
        return x, y, z + self.env.base_z

    def perceiver(self, run_seed: int, i: int, scales: dict, class_names=()) -> RealPerceiver:
        self.last_perceiver = RealPerceiver(self)
        return self.last_perceiver

    def marker(self, perceiver, run_seed: int, i: int) -> RealMarker:
        self.last_marker = RealMarker(self, perceiver)
        return self.last_marker

    def class_views(
        self, run_seed: int, i: int, scales: dict, k: int, class_names=()
    ) -> RealClassViews:
        return RealClassViews(self)

    def wrist(self, run_seed: int, i: int, scales: dict) -> RealWrist:
        return RealWrist(self)

    def overhead(self, env, rig, i: int) -> OverheadLook | None:
        """The look taken ahead if there is one, else the last step's frame, or None when the
        perceiver puts the look off. That has to come before the picture is read: its camera's place
        is found in it (``real.stand``), which takes 0.16 s on a Jetson Thor, and a step without a call
        to the worker has 0.1 s. Run 9 of the first arm (2027-01-01) stopped there."""
        if self._ahead is not None:
            look, self._ahead = self._ahead, None
            return look
        if self.last_perceiver is not None and self.last_perceiver.put_off():
            return None
        return self._picture(env, rig, i)

    def _picture(self, env, rig, i: int) -> OverheadLook:
        frame = env.overhead_frame()
        return OverheadLook(frame.header, frame.arrays, tuple(rig.pick_point(i).tolist()))

    def look_ahead(self, env, rig, i: int) -> None:
        """Take the next selection's picture now and let the worker read it while the arm goes on.
        The loop calls this at every step of a carry. A look at the release holds the arm for
        1.2 s and more. The first step with the tool outside the picking area takes the picture:
        nothing moves on the desk from there to the release, and a part that the arm still hides
        stays where the last look saw it."""
        if not self.ahead or self._ahead is not None:
            return
        pick = rig.pick_point(i).tolist()
        if all(
            abs(p - c) <= side / 2
            for p, c, side in zip(pick, env.rig.tray_centre, env.rig.tray_interior)
        ):
            return
        self._ahead = self._take(env, rig, i)

    def _take(self, env, rig, i: int) -> OverheadLook:
        """Take the picture of a look now, with the arm's place in it, and let the worker read
        it while the arm goes on. Its JPEG and its camera's place are made on the call's thread too. On
        the loop's own they took the step to 93 ms, and the arm, which was moving, slowed down from
        0.77 to 0.45 rad/s (33 looks in the rehearsal of 2027-01-02)."""
        bundle = env.overhead_frame(later=True)

        def read():
            frame = bundle()
            return frame, self.client.call("parts", frame.header, frame.arrays)

        pick = tuple(rig.pick_point(i).tolist())
        return OverheadLook(None, None, pick, env.overhead_arm(), self._start(read))

    def ask_look(self, env, rig, i: int, clear: bool = False) -> bool:
        """Whether the next look can be taken without a wait. The loop asks at each step from the
        release on. The first time the picture goes out, and then the hand goes on until the answer is
        in. In run 12 of the first arm (2027-01-01) the hand stood over the box for it, 1.2 s.

        With ``clear``, on the retreat of the rig's own carry, the picture waits until the arm hides
        ``FEW_HIDDEN`` points of the area or fewer. Until then no look is out. If the retreat ends
        before, the selection takes its own."""
        if self.late and self._ahead is None:
            if clear and self._arm_hides() > FEW_HIDDEN:
                return True
            self.env.ticks.note_perception()
            self._ahead = self._take(env, rig, i)
        return self._ahead is None or self._ahead.reply.done()

    def fresh_look(self, env, rig, i: int, may: bool) -> bool:
        """Whether a look that only brings the memory up to date is out. The loop asks at each step and
        says whether one ``may`` be taken: no jaws have closed since the selection, so that nothing
        moved, and the GPU is free.

        At the policy's own release the arm hides 42 to 46 of the area's 49 points, so the look there
        shows next to nothing, and 9 of 18 targets of runs 19 to 20s came from memory, which was up to
        three bricks old. On its way to the next brick the hand uncovers the area 2.7 to 3.5 s after the
        release and closes its jaws 4.5 s after that at the earliest (10 releases)."""
        if self._fresh is None:
            due = self.fresh and may and self.last_perceiver.blind
            if not due or self._arm_hides() > FEW_HIDDEN:
                return False
            self.last_perceiver.blind = False
            self.env.ticks.note_perception()
            self._fresh = self._take(env, rig, i)
        elif self._fresh.reply.done():
            look, self._fresh = self._fresh, None
            self.last_perceiver.refresh(look)
        return self._fresh is not None

    def drop_fresh_look(self) -> None:
        """A selection's look is newer than one that is still out."""
        self._fresh = None

    def target_places(self) -> list:
        """Where the cycle's target lay: the frozen marker point, and where the wrist camera found it. A
        fresh look remembers a brick that was pushed where it lies now, which the marker does not
        know."""
        return [
            self.env.marker_points[0].tolist(),
            *([self.wrist_place] if self.wrist_place else []),
        ]

    def _arm_hides(self) -> int:
        """How many of the 49 points of ``Hidden.area`` the arm hides at this step, from the camera's
        place in the last look. It takes no picture."""
        return int(self.hidden(replace(self.last_perceiver.last_look, arm=None)).area.sum())

    def drop_look(self) -> None:
        """Forget the look taken ahead: the carry lost its part, which now lies somewhere else."""
        self._ahead = None

    def wrist_look(self, env, rig, i: int, b: int):
        """The prior of the look: the frozen marker point, not a truth read. ``b`` is the target's
        slot, whose size the worker looks for."""
        x, y, z = env.marker_points[i].tolist()
        self.wrist_target = (z - env.base_z, self.last_perceiver.sizes[b])
        self.wrist_place = None
        return x, y, math.nan, False

    def lift_class(self, env, i: int):
        if not self.read_lift:
            return None, -1
        return self.classify_wrist(env, env.wrist_frame())

    def classify_wrist(self, env, frame):
        """The ``lift`` call on one wrist frame: (class, 0), or (None, -1) on a miss. The
        camera pose is the last step's FK; the arm holds its last row meanwhile."""
        header = {"camera": env.wrist_camera_header()}
        reply, _ = self.request("lift", header, {"wrist_rgb": frame})
        cls = reply.get("cls")
        if cls is None:
            return None, -1
        if cls not in proto.PART_CLASSES:
            # The loop maps the class to a box (class_to_box[cls]); an unknown one would
            # raise there, mid-carry, instead of holding the arm here.
            self.env.trip("perception", f"lift class {cls!r}")
        return str(cls), 0

    def warm_up(self, margin: float = 0.0) -> tuple[list, dict]:
        """Before the first tick: one ``parts`` call, and the boxes, each kept from the first picture
        that shows it. The first call of a freshly started worker took 1.3 s (2026-12-30), over the
        cap of a perception tick. Nothing moves from here to the first look, which takes this answer.

        Returns the places of the parts, and the worker's reply with what lies up to ``margin`` beside
        the picking area. With 3 cm of it the worker takes 2.0 s and not 1.2 (2027-01-01)."""
        frame = self.env.overhead_frame()
        header = {**frame.header, "margin": margin} if margin else frame.header
        try:
            answer = self.client.call("parts", header, frame.arrays, WARM_UP_TIMEOUT_MS)
            for _ in range(BOX_LOOKS):
                latest = self.env.overhead_frame(latest=True)
                reply, _ = self.client.call(
                    "boxes", latest.header, latest.arrays, WARM_UP_TIMEOUT_MS
                )
                self.boxes = add_boxes(self.boxes, reply.get("poses", []))
                if len(self.boxes) >= NUM_BOXES:
                    break
        except WorkerError as err:
            self.env.trip("perception", f"the warm-up: {err}")
        call = Future()
        call.set_result((frame, answer))
        self._ahead = OverheadLook(None, None, (math.nan,) * 3, reply=call)
        seen = answer[0]
        parts = [d["centre"] for d in seen["detections"] if self.env.rig.may_lie(d["size"])]
        return parts, seen

    def answer(self, reply: Future):
        """The worker's answer to a look taken ahead. The arm holds while it is on its way."""
        self.env.ticks.note_perception()
        try:
            return reply.result()
        except WorkerError as err:
            self.env.trip("perception", str(err))

    def submit(self, kind: str, header: dict, arrays: dict) -> Future:
        """``request`` on a thread of its own. The arrays are read there, so nothing may change them."""
        return self._start(self.client.call, kind, header, arrays)

    def _start(self, call: Callable, *args) -> Future:
        self._settle()
        self._call = self._pool.submit(call, *args)
        return self._call

    def _settle(self) -> None:
        """Wait for a call that is still out: the worker answers one at a time."""
        if self._call is not None:
            call, self._call = self._call, None
            self.answer(call)

    def request(self, kind: str, header: dict, arrays: dict):
        self._settle()
        self.env.ticks.note_perception()
        try:
            return self.client.call(kind, header, arrays)
        except WorkerError as err:
            self.env.trip("perception", str(err))
