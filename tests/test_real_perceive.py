"""MS5 design section 4.3 and P2: the real perception backend on a fake worker."""

import dataclasses
import io
import math
import time
import types
from collections import Counter

import mujoco
import numpy as np
import pytest
import torch
from PIL import Image

from maker_arm_lab.core import desk_boxes, loop
from maker_arm_lab.core.eval_loop import EvalFailure
from maker_arm_lab.core.parts import make_part
from maker_arm_lab.core.perception import PARKED_CENTRE
from maker_arm_lab.real import tags
from maker_arm_lab.real.frames import FrameBundle
from maker_arm_lab.real.pacing import TickLog
from maker_arm_lab.real.perceive import BOX_LOOKS, SKIPS_MAX, RealPerception, WorkerClient, proto
from maker_arm_lab.real.rig import RigConfig, episode_sheet
from maker_arm_lab.robots.frames import LOOK_JOINT_POS
from real_fakes import FakeWorker, make_env, tag_corners

CAMERA = proto.camera_header(
    (300.0, 0.0, 320.0, 0.0, 300.0, 240.0, 0.0, 0.0, 1.0), (640, 480), (0.3, 0.0, 0.7), (0, 1, 0, 0)
)
SIZE = list(make_part("brick", 2, 4).size)


def det(x, y, cls="wide"):
    return {
        "centre": [x, y, SIZE[2] / 2],
        "quat": [1.0, 0.0, 0.0, 0.0],
        "size": SIZE,
        "cls": cls,
        "score": 0.9,
    }


class _StubEnv:
    def __init__(self):
        self.ticks = TickLog()
        self.holds = 0
        self.base_z = 0.0
        self.marker_points = torch.full((1, 3), math.nan)
        self.rig = RigConfig(tag_id=7, tag_offset=(0.0, 0.05, 0.03))
        self.tag = np.array([0.22, 0.03, 0.09])
        self.camera, self.arm = CAMERA, []
        self.picture_s = 0.0  # what a look's JPEG and its camera's place take

    def gripper_tag(self):
        return self.tag

    def trip(self, reason, detail):
        self.holds += 1
        raise EvalFailure(f"watchdog_{reason}", detail)

    def overhead_frame(self, latest=False, later=False):
        jpeg, camera = np.frombuffer(b"\xff\xd8\xff\xd9", dtype=np.uint8), self.camera

        def bundle():
            time.sleep(self.picture_s)
            return FrameBundle({"camera": camera, "depth_camera": None}, {"rgb_jpeg": jpeg})

        return bundle if later else bundle()

    def overhead_arm(self):
        return self.arm

    def wrist_frame(self, latest=False):
        return np.full((224, 224, 3), 200 if latest else 0, dtype=np.uint8)

    def wrist_camera_header(self):
        return CAMERA


class _Rig:
    def pick_point(self, i):
        return torch.tensor([0.2, 0.0, 0.1])


@pytest.fixture()
def rig_parts():
    made = []

    def make(slots=4, timeout_ms=2000, **worker_kwargs):
        worker = FakeWorker(**worker_kwargs)
        env = _StubEnv()
        backend = RealPerception(env, WorkerClient(worker.endpoint, timeout_ms=timeout_ms), slots)
        made.append((worker, backend))
        return worker, env, backend

    yield make
    for worker, backend in made:
        backend.client.close()
        worker.close()


def test_the_backend_has_every_member_the_loop_calls():
    members = {
        "perceiver",
        "marker",
        "class_views",
        "wrist",
        "overhead",
        "wrist_look",
        "lift_class",
    }
    assert members <= set(dir(RealPerception)) and members <= set(dir(loop.SimPerception))


def test_the_client_says_hello(rig_parts):
    _, _, backend = rig_parts()
    assert backend.client.worker_id == "fake"
    assert backend.client.serves == ("parts", "boxes", "wrist", "lift")


def test_reset_episode_perceives_and_labels_the_boxes(rig_parts):
    sheet = episode_sheet(20265000, 0)
    turned = [
        [x, y, yaw + math.pi / 2] for x, y, yaw in (sheet["box_poses"][k] for k in (3, 0, 2, 1))
    ]
    worker, env, backend = rig_parts(boxes=turned)
    perceiver = backend.perceiver(1, 0, {})
    perceiver.reset_episode(np.full((4, 3), np.nan))
    assert np.array(perceiver.box_poses) == pytest.approx(np.array(sheet["box_poses"]))
    assert perceiver.box_sizes == desk_boxes.interiors(4)
    assert worker.kinds()[-1] == "boxes" and env.ticks.close(0.1).perception


def test_anything_but_two_boxes_a_side_holds_the_arm(rig_parts):
    _, env, backend = rig_parts(boxes=[[0.1, 0.2, 0.0], [0.2, 0.2, 0.0], [0.1, -0.2, 0.0]])
    with pytest.raises(EvalFailure) as err:
        backend.perceiver(1, 0, {}).reset_episode(None)
    assert err.value.reason == "watchdog_boxes" and env.holds == 1


def test_a_box_pose_that_is_not_three_numbers_holds_the_arm(rig_parts):
    bad = [[0.1, 0.2], [0.2, 0.2, 0.0], [0.1, -0.2, 0.0], [0.2, -0.2, 0.0]]
    _, env, backend = rig_parts(boxes=bad)
    with pytest.raises(EvalFailure) as err:
        backend.perceiver(1, 0, {}).reset_episode(None)
    assert err.value.reason == "watchdog_boxes" and env.holds == 1


def test_detections_past_the_slots_are_dropped_in_worker_order(rig_parts):
    _, env, backend = rig_parts(slots=3, detections=[det(0.16 + 0.01 * k, 0.0) for k in range(5)])
    perceiver = backend.perceiver(1, 0, {})
    state = perceiver.perceive(backend.overhead(env, _Rig(), 0))
    assert [d.sim_index for d in state.detections] == [0, 1, 2]
    assert [d.centre[0] for d in state.detections] == pytest.approx([0.16, 0.17, 0.18])
    assert state.box_poses == perceiver.box_poses


def test_no_detection_is_an_empty_scene(rig_parts):
    _, env, backend = rig_parts(slots=3, detections=[])
    state = backend.perceiver(1, 0, {}).perceive(backend.overhead(env, _Rig(), 0))
    scene = state.scene(3, torch.tensor([0.2, 0.0, 0.1]))
    assert state.detections == []
    assert torch.allclose(scene.brick_pos, torch.tensor([PARKED_CENTRE] * 3))


def test_a_malformed_detection_holds_the_arm(rig_parts):
    _, env, backend = rig_parts(detections=[det(0.2, 0.0, cls="blue")])
    with pytest.raises(EvalFailure) as err:
        backend.perceiver(1, 0, {}).perceive(backend.overhead(env, _Rig(), 0))
    assert err.value.reason == "watchdog_perception" and env.holds == 1


@pytest.fixture()
def marker(rig_parts, monkeypatch):
    """A marker look at a gripper tag that the camera shows at ``seen`` and the arm holds at
    ``env.tag``, on a desk 44 mm under the base."""
    _, env, backend = rig_parts(detections=[det(0.2, 0.0)])
    env.base_z = 0.044
    perceiver = backend.perceiver(1, 0, {})
    look = backend.marker(perceiver, 1, 0)
    state = perceiver.perceive(backend.overhead(env, _Rig(), 0))

    def at(seen, tag_id=7):
        found = {} if seen is None else {tag_id: tag_corners(CAMERA, seen)}
        monkeypatch.setattr(tags, "detect_in_jpeg", lambda camera, data: found)
        look.look([0.2, 0.0, 0.1])

    return env, backend, look, state, at


def test_the_marker_keeps_the_mean_of_look_minus_fk_and_corrects_the_centres(marker):
    env, backend, look, state, at = marker
    x, y, z = env.tag
    at((x + 0.012, y + 0.02, z))
    at((x + 0.008, y + 0.02, z))
    assert look.estimate == pytest.approx((0.01, 0.02, 0.0))
    assert (look.looks, look.misses, backend.last_marker) == (2, 0, look)
    before, after = state.detections[0].centre, look.correct(state).detections[0].centre
    assert after == pytest.approx((before[0] - 0.01, before[1] - 0.02, before[2]))
    assert math.isnan(look.error_mm())


def test_a_tag_that_is_not_seen_or_moves_leaves_the_estimate(marker):
    env, _, look, _, at = marker
    at(None)
    at(env.tag, tag_id=8)  # another tag in the view
    tag, env.tag = env.tag, None  # the arm moves
    at(tag)
    assert (look.looks, look.misses, look.estimate) == (0, 3, (0.0, 0.0, 0.0))


def test_a_tag_far_from_its_fk_point_ends_the_run(marker):
    env, _, look, _, at = marker
    x, y, z = env.tag
    at((x + 0.029, y, z))
    with pytest.raises(EvalFailure) as err:
        at((x + 0.031, y, z))
    assert err.value.reason == "watchdog_marker" and env.holds == 1
    assert "31 mm" in err.value.detail and look.looks == 1


def test_a_frame_that_is_no_jpeg_holds_the_arm(rig_parts):
    _, env, backend = rig_parts()
    perceiver = backend.perceiver(1, 0, {})
    look = backend.marker(perceiver, 1, 0)
    perceiver.perceive(backend.overhead(env, _Rig(), 0))
    with pytest.raises(EvalFailure) as err:
        look.look([0.2, 0.0, 0.1])
    assert err.value.reason == "watchdog_perception" and env.holds == 1


def test_the_marker_reads_a_rendered_tag(rig_parts, monkeypatch):
    """The whole look on pixels: a 30 mm tag, leaning, 0.85 m from the phone's camera."""
    cv2 = pytest.importorskip("cv2")
    camera = proto.camera_header(
        (1500.0, 0.0, 960.0, 0.0, 1500.0, 720.0, 0.0, 0.0, 1.0),
        (1920, 1440),
        (0.3, 0.0, 0.9),
        (0, 1, 0, 0),
    )
    _, env, backend = rig_parts()
    x, y, z = env.tag
    cells = cv2.aruco.generateImageMarker(
        cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11), 7, 320, borderBits=1
    )
    page = cv2.copyMakeBorder(cells, 80, 80, 80, 80, cv2.BORDER_CONSTANT, value=255)
    src = np.array([[80, 80], [400, 80], [400, 400], [80, 400]], np.float32) - 0.5
    dst = (tag_corners(camera, (x + 0.004, y - 0.003, z)) * 4 - 0.5).astype(np.float32)
    big = cv2.warpPerspective(
        page, cv2.getPerspectiveTransform(src, dst), (7680, 5760), borderValue=255
    )
    grey = cv2.resize(big, (1920, 1440), interpolation=cv2.INTER_AREA)
    jpeg = io.BytesIO()
    Image.fromarray(grey).convert("RGB").save(jpeg, "JPEG", quality=90)
    raw = np.frombuffer(jpeg.getvalue(), np.uint8)
    bundle = FrameBundle({"camera": camera, "depth_camera": None}, {"rgb_jpeg": raw})
    monkeypatch.setattr(env, "overhead_frame", lambda: bundle)
    perceiver = backend.perceiver(1, 0, {})
    look = backend.marker(perceiver, 1, 0)
    perceiver.perceive(backend.overhead(env, _Rig(), 0))
    look.look([0.2, 0.0, 0.1])
    assert look.looks == 1
    assert look.estimate == pytest.approx((0.004, -0.003, 0.0), abs=2e-4)


def test_the_workers_heights_are_lifted_from_the_arms_base_to_the_desk(rig_parts):
    """The worker works in the base frame, where the parts on a lower desk lie at negative z."""
    low = det(0.20, 0.01)
    low["centre"][2] -= 0.044
    _, env, backend = rig_parts(detections=[low])
    env.base_z = 0.044
    state = backend.perceiver(1, 0, {}).perceive(backend.overhead(env, _Rig(), 0))
    assert state.detections[0].centre == pytest.approx((0.20, 0.01, SIZE[2] / 2))


def test_the_wrist_look_is_found_near_the_frozen_marker(rig_parts):
    found = [det(0.1, 0.0), {**det(0.2, 0.03), "size": [0.024, 0.008, 0.0096]}]
    worker, env, backend = rig_parts(wrist=[0.203, 0.031, 0.4], detections=found)
    env.base_z = 0.044
    backend.perceiver(1, 0, {}).perceive(backend.overhead(env, _Rig(), 0))
    env.marker_points[0] = torch.tensor([0.2, 0.03, 0.0057])  # from the desk
    x, y, yaw, covered = backend.wrist_look(env, _Rig(), 0, 1)
    assert (x, y) == pytest.approx((0.2, 0.03)) and covered is False and math.isnan(yaw)
    assert backend.wrist(1, 0, {}).look((x, y), yaw, covered) == pytest.approx((0.203, 0.031, 0.4))
    kind, header, arrays = worker.requests[-1]
    assert kind == "wrist" and header["prior"] == pytest.approx([0.2, 0.03, 0.0057 - 0.044])
    assert header["size"] == [0.024, 0.008, 0.0096]  # the target's slot
    assert arrays["wrist_rgb"].shape == (224, 224, 3)


def test_a_wrist_miss_is_none(rig_parts):
    _, _, backend = rig_parts(wrist=None)
    assert backend.wrist(1, 0, {}).look((0.2, 0.03), math.nan, False) is None


def test_a_late_wrist_look_answers_while_the_arm_goes_on(rig_parts):
    worker, env, backend = rig_parts(wrist=[0.203, 0.031, 0.4], delay_s=0.15)
    late = backend.wrist(1, 0, {}).ask((0.2, 0.03), math.nan, False)
    assert not late.done() and not env.ticks.close(0.1).perception
    for _ in range(100):
        if late.done():
            break
        time.sleep(0.01)
    assert late.result() == pytest.approx((0.203, 0.031, 0.4))
    # The next call waits for one that is still out, and its own answer stays its own.
    late = backend.wrist(1, 0, {}).ask((0.2, 0.03), math.nan, False)
    backend.request("parts", {}, {})
    assert late.result() == pytest.approx((0.203, 0.031, 0.4))
    worker.wrist = [0.2, 0.03]
    late = backend.wrist(1, 0, {}).ask((0.2, 0.03), math.nan, False)
    with pytest.raises(EvalFailure):
        late.result()


def test_a_wrist_look_waits_for_the_forward_with_the_picture_it_has(rig_parts):
    """The policy's forward and the wrist camera's network share one GPU. The picture is the one of the
    step at which the hand came near, and the worker gets it at the forward's end."""
    worker, env, backend = rig_parts(detections=[det(0.2, 0.03)], wrist=[0.203, 0.031, 0.4])
    backend.perceiver(1, 0, {}).perceive(backend.overhead(env, _Rig(), 0))
    env.marker_points[0] = torch.tensor([0.2, 0.03, 0.0048])
    env.perception_backend = backend
    cycle = loop.Cycle(ordinal=1, target=0, start_step=0, stowed_before=set())
    wrist = backend.wrist(1, 0, {})
    st = types.SimpleNamespace(cycle=cycle, wrist=wrist, counts=Counter(), perceiver=None)
    row, pick = [0.2, 0.03, 0.0048, 1.0, 0.0, 0.0318, 0.0048], (0.2, 0.03, 0.03)
    env.wrist_frame = lambda: np.full((224, 224, 3), 7, np.uint8)
    for _ in range(3):
        loop._wrist_look(st, env, _Rig(), 0, pick, row, late=True, busy=True)
        env.wrist_frame = lambda: np.zeros((224, 224, 3), np.uint8)
    assert cycle.asked is not None and worker.requests[-1][0] == "parts"
    loop._wrist_look(st, env, _Rig(), 0, pick, row, late=True)
    for _ in range(100):  # a forward that starts later does not hold up the answer
        loop._wrist_look(st, env, _Rig(), 0, pick, row, late=True, busy=True)
        if cycle.asked is None:
            break
        time.sleep(0.01)
    assert cycle.serving_row[:2] == pytest.approx([0.203, 0.031])
    kind, _, arrays = worker.requests[-1]
    assert kind == "wrist" and (arrays["wrist_rgb"] == 7).all()
    assert st.counts["wrist_held_steps"] == 3 and st.counts["wrist_looks"] == 1


def test_a_close_waits_for_a_look_that_is_still_out(rig_parts):
    """zmq aborts the process else (run 15's rehearsal: a Ctrl-C while the hand played on)."""
    _, _, backend = rig_parts(wrist=[0.203, 0.031, 0.4], delay_s=0.15)
    late = backend.wrist(1, 0, {}).ask((0.2, 0.03), math.nan, False)
    late.go()
    time.sleep(0.05)
    began = time.monotonic()
    backend.client.close()
    assert time.monotonic() - began > 0.05
    assert late.result() == pytest.approx((0.203, 0.031, 0.4))


class _LateWrist:
    """A wrist camera whose answer comes when the test says so."""

    def __init__(self, look):
        self.found, self.there, self.asked = look, False, 0

    def ask(self, xy, yaw, hidden):
        self.asked += 1
        return types.SimpleNamespace(
            sent=True, go=lambda: None, done=lambda: self.there, result=lambda: self.found
        )

    def look(self, xy, yaw, hidden):
        return self.found


@pytest.mark.parametrize("found", [(0.203, 0.031, 0.4), None])
def test_the_loop_takes_a_late_look_when_it_is_there(rig_parts, found):
    _, env, backend = rig_parts(detections=[det(0.2, 0.03)])
    backend.perceiver(1, 0, {}).perceive(backend.overhead(env, _Rig(), 0))
    env.marker_points[0] = torch.tensor([0.2, 0.03, 0.0048])
    env.perception_backend = backend
    wrist = _LateWrist(found)
    cycle = loop.Cycle(ordinal=1, target=0, start_step=0, stowed_before=set())
    st = types.SimpleNamespace(cycle=cycle, wrist=wrist, counts=Counter(), perceiver=None)
    row, pick = [0.2, 0.03, 0.0048, 1.0, 0.0, 0.0318, 0.0048], (0.2, 0.03, 0.03)
    for _ in range(3):
        loop._wrist_look(st, env, _Rig(), 0, pick, row, late=True)
        assert wrist.asked == 1 and cycle.asked is not None and cycle.serving_row is None
    wrist.there = True
    loop._wrist_look(st, env, _Rig(), 0, pick, row, late=True)
    assert cycle.asked is None and st.counts["wrist_looks"] == 1
    assert (cycle.serving_row is None) == (found is None)
    assert st.counts["wrist_misses"] == (found is None)
    loop._wrist_look(st, env, _Rig(), 0, pick, row, late=True)
    assert wrist.asked == 1  # one look a stay


@pytest.mark.parametrize("closed_at", [None, 30])
def test_a_rigs_target_that_the_wrist_camera_does_not_find_may_be_gone(rig_parts, closed_at):
    """The perceiver says so, here for a part in plain view that the jaws closed on before."""
    _, env, backend = rig_parts(detections=[det(0.2, 0.03)])
    perceiver = backend.perceiver(1, 0, {})
    perceiver.perceive(backend.overhead(env, _Rig(), 0))
    env.marker_points[0] = torch.tensor([0.2, 0.03, 0.0048])
    env.perception_backend = backend
    cycle = loop.Cycle(ordinal=1, target=0, start_step=0, stowed_before=set())
    cycle.first_close_at = closed_at
    st = types.SimpleNamespace(
        cycle=cycle, wrist=_LateWrist(None), counts=Counter(), perceiver=perceiver
    )
    row = [0.2, 0.03, 0.0048, 1.0, 0.0, 0.0318, 0.0048]
    loop._wrist_look(st, env, _Rig(), 0, (0.2, 0.03, 0.03), row)
    assert cycle.not_there == (closed_at is not None)


@pytest.mark.parametrize("bad_look", [[0.2, math.nan, 0.4], [0.2, 0.03]])
def test_a_malformed_wrist_reply_holds_the_arm(rig_parts, bad_look):
    _, env, backend = rig_parts(wrist=bad_look)
    with pytest.raises(EvalFailure) as err:
        backend.wrist(1, 0, {}).look((0.2, 0.03), math.nan, False)
    assert err.value.reason == "watchdog_perception" and env.holds == 1


def test_the_lift_class_and_the_third_view_come_from_the_wrist_frame(rig_parts):
    worker, env, backend = rig_parts(lift_cls="tall")
    views = backend.class_views(1, 0, {}, 4)
    assert backend.lift_class(env, 0) == ("tall", 0)
    assert views.view(0, "wide") == "tall"
    assert backend.perceiver(1, 0, {}).classify("tall", part=0) == "tall"
    worker.lift_cls = None
    assert backend.lift_class(env, 0) == (None, -1) and views.view(0, "wide") == "wide"


def test_without_the_lift_read_no_lift_call_goes_out_and_no_class_comes_back(rig_parts):
    worker, env, backend = rig_parts(serves=("parts", "boxes"))
    with pytest.raises(EvalFailure):
        backend.lift_class(env, 0)
    assert env.holds == 1 and worker.kinds() == ["hello", "lift"]
    off = RealPerception(env, backend.client, 4, read_lift=False)
    assert off.lift_class(env, 0) == (None, -1)
    assert env.holds == 1 and worker.kinds() == ["hello", "lift"]


def test_the_third_view_classifies_a_newer_wrist_frame_than_the_lift():
    """MS5 final review I2: the lift call reads the frame observed at the step; the third view
    reads the newest frame under the same age check, so the L5 vote is a second look."""
    env, arm, _ = make_env()
    worker = FakeWorker(lift_cls="tall")
    backend = RealPerception(env, WorkerClient(worker.endpoint), env.cfg.num_bricks)
    try:
        wrist = env.wrist_source
        assert backend.lift_class(env, 0) == ("tall", 0)
        wrist.raw = np.full((224, 224, 3), 200, dtype=np.uint8)  # a frame arrives meanwhile
        worker.lift_cls = "narrow"
        assert backend.class_views(1, 0, {}, 4).view(0, "wide") == "narrow"
        lifts = [arrays["wrist_rgb"] for kind, _, arrays in worker.requests if kind == "lift"]
        assert [int(a[0, 0, 0]) for a in lifts] == [60, 200]
        wrist.age_s = 0.5
        with pytest.raises(EvalFailure) as err:
            backend.class_views(1, 0, {}, 4).view(0, "wide")
        assert err.value.reason == "watchdog_frame" and arm.holds == 1
        assert worker.kinds().count("lift") == 2
    finally:
        backend.client.close()
        worker.close()


def test_an_unknown_lift_class_holds_the_arm(rig_parts):
    _, env, backend = rig_parts(lift_cls="round")
    with pytest.raises(EvalFailure) as err:
        backend.lift_class(env, 0)
    assert err.value.reason == "watchdog_perception" and env.holds == 1


def test_the_warm_up_waits_longer_than_a_tick_and_is_none(rig_parts):
    worker, env, backend = rig_parts(timeout_ms=100, delay_s=0.3)
    assert len(backend.warm_up()[0]) == len(worker.detections)
    asked = [kind for kind, *_ in worker.requests if kind != "hello"]
    assert asked == ["parts", *["boxes"] * BOX_LOOKS]  # this worker sees no box
    assert env.holds == 0 and not env.ticks.close(0.0).perception
    with pytest.raises(EvalFailure):  # the client's own timeout is back
        backend.perceiver(1, 0, {}).reset_episode(None)


def test_the_first_look_takes_the_warm_ups_answer(rig_parts):
    worker, env, backend = rig_parts(detections=[det(0.2, 0.03)])
    places, seen = backend.warm_up()
    assert (
        places
        == [d["centre"] for d in worker.detections]
        == [d["centre"] for d in seen["detections"]]
    )
    assert all("margin" not in header for kind, header, *_ in worker.requests if kind == "parts")
    perceiver = backend.perceiver(1, 0, {})
    for looks in (1, 2):  # the next look asks again
        state = perceiver.perceive(backend.overhead(env, _Rig(), 0))
        assert [d.centre[:2] for d in state.detections] == [(0.2, 0.03)]
        assert worker.kinds().count("parts") == looks
    backend.warm_up(0.03)
    assert [h for kind, h, *_ in worker.requests if kind == "parts"][-1]["margin"] == 0.03


def test_the_warm_up_looks_until_each_box_was_seen_once(rig_parts):
    a, b, c, d = episode_sheet(20265000, 0)["box_poses"]
    moved = [d[0] + 0.004, d[1], d[2]]  # the next picture gives a box a little elsewhere
    worker, env, backend = rig_parts()
    looks = [[b, c, d], [moved, b], [a, b, c, moved]]
    worker.next_boxes = iter(looks)
    backend.warm_up()
    assert worker.kinds().count("boxes") == len(looks)
    perceiver = backend.perceiver(1, 0, {})
    perceiver.reset_episode(None)
    assert np.array(perceiver.box_poses) == pytest.approx(np.array([a, b, c, d]))
    assert worker.kinds().count("boxes") == len(looks) and env.holds == 0
    worker.boxes = [a, b, c, d]
    perceiver.reset_episode(None)  # a later episode looks again
    assert worker.kinds()[-1] == "boxes"


def test_a_warm_up_that_fails_holds_the_arm(rig_parts):
    worker, env, backend = rig_parts()
    worker.malformed_reply = True
    with pytest.raises(EvalFailure) as err:
        backend.warm_up()
    assert err.value.reason == "watchdog_perception" and "warm-up" in err.value.detail
    assert env.holds == 1


def test_a_worker_timeout_holds_the_arm(rig_parts):
    _, env, backend = rig_parts(timeout_ms=100, delay_s=0.5)
    with pytest.raises(EvalFailure) as err:
        backend.perceiver(1, 0, {}).reset_episode(None)
    assert err.value.reason == "watchdog_perception" and env.holds == 1


def test_an_unparseable_reply_frame_holds_the_arm(rig_parts):
    worker, env, backend = rig_parts()
    worker.malformed_reply = True
    with pytest.raises(EvalFailure) as err:
        backend.perceiver(1, 0, {}).reset_episode(None)
    assert err.value.reason == "watchdog_perception" and env.holds == 1


# The first full pick and place on the rig, 2026-12-31: its overhead camera, the arm at the start
# pose and at the release over a box, and what the worker found in the picture of the release.
RUN4_CAMERA = proto.camera_header(
    (685.284, 0.0, 945.883, 0.0, 685.634, 563.689, 0.0, 0.0, 1.0),
    (1920, 1080),
    (0.289, -0.57826, 0.58415),
    (0.376445, -0.926385, -0.005257, 0.00856),
)
RUN4_ZEROS = np.array([0.0, -0.0236, -0.0883, -0.0632, 0.0309, 0.0])
START = [
    *(np.array([-0.001, -1.7395, 2.1281, -1.2304, -0.2388, 0.0205]) + RUN4_ZEROS),
    0.019,
    0.019,
]
RELEASE = [
    *(np.array([0.7789, -1.5197, 1.4967, -0.8276, -0.0224, -0.0251]) + RUN4_ZEROS),
    0.02,
    0.02,
]
BLUE, RED = (0.2136, -0.0373), (0.2583, 0.0124)
ON_THE_ARM = [(0.1654, 0.0808), (0.1532, -0.062), (0.1796, -0.0138), (0.1271, -0.0826)]


@pytest.fixture()
def run4(rig_parts):
    """The perceiver after its first look, the env and a function that takes the next look."""
    worker, env, backend = rig_parts(slots=8, detections=[det(*BLUE), det(*RED)])
    env.camera, env.arm, env.base_z = RUN4_CAMERA, [START], 0.0337
    backend.worker = worker
    perceiver = backend.perceiver(1, 0, {})

    def look(arm, places):
        env.arm, worker.detections = [arm], [det(*p) for p in places]
        for d in worker.detections:
            d["centre"][2] -= env.base_z
        return perceiver.perceive(backend.overhead(env, _Rig(), 0))

    first = look(START, [BLUE, RED])
    assert _places(first) == [BLUE, RED] and not first.covered
    return perceiver, env, look


def test_a_look_draws_the_arm_once(run4, monkeypatch):
    """To draw it for each detection held the hand for 0.2 s while it played on (run 15's rehearsal)."""
    _, _, look = run4
    drawn, kinematics = [], mujoco.mj_kinematics
    monkeypatch.setattr(mujoco, "mj_kinematics", lambda *a: (drawn.append(1), kinematics(*a)))
    look(RELEASE, [*ON_THE_ARM, RED])
    assert len(drawn) == 1


@pytest.fixture()
def worker_calls(run4):
    """How many pictures the worker of ``run4`` was asked about."""
    client, n = run4[0].backend.client, [1]
    ask = client.call

    def call(*args, **kwargs):
        n[0] += 1
        return ask(*args, **kwargs)

    client.call = call
    return lambda: n[0]


def _places(state):
    assert [d.sim_index for d in state.detections] == list(range(len(state.detections)))
    return [d.centre[:2] for d in state.detections]


def test_a_detection_on_the_arm_is_no_part(run4):
    perceiver, env, look = run4
    env.marker_points, perceiver.took = torch.tensor([[*BLUE, 0.005]]), True
    state = look(RELEASE, [ON_THE_ARM[0], ON_THE_ARM[1], RED, *ON_THE_ARM[2:]])
    assert _places(state) == [RED] and state.covered and perceiver.not_parts == 4
    assert len(perceiver.sizes) == 1


def test_a_shadow_as_large_as_another_brick_is_no_part(run4):
    """Run 10: a strip of shadow beside a box, in plain view at the first look and under the hand at the
    later ones, read as a brick of 4 by 10 studs."""
    perceiver, env, _ = run4
    worker_det, strip = det(*BLUE), det(0.181, -0.041)
    strip["size"] = list(make_part("brick", 4, 10).size)
    perceiver.backend.request = lambda *_: ({"detections": [strip, worker_det]}, {})
    env.arm = [START]
    look = perceiver.backend.overhead(env, _Rig(), 0)
    assert len(perceiver.perceive(look).detections) == 2  # the rig names no sizes
    env.rig = dataclasses.replace(env.rig, parts=((0.0318, 0.0158),))
    before = perceiver.not_parts
    assert _places(perceiver.perceive(look)) == [BLUE] and perceiver.not_parts == before + 1


def test_a_part_under_the_arm_stays_and_one_missing_in_plain_view_is_gone(run4):
    perceiver, env, look = run4
    env.marker_points, perceiver.took = torch.tensor([[*RED, 0.005]]), True
    under = look(RELEASE, [])  # the arm hides the blue part's place, and the red one is the target
    assert _places(under) == [BLUE] and under.covered
    assert _places(look(RELEASE, [])) == [BLUE]
    gone = look(START, [])
    assert _places(gone) == [] and gone.covered  # one more look makes sure
    assert not look(START, []).covered


# The looks after the last release of run 8, 2026-12-31: over the box, on the way back, over the shelf.
OVER_BOX, ON_THE_WAY, OVER_SHELF = (
    [*q, 0.019, 0.019]
    for q in (
        (0.7881, -1.5705, 1.4283, -0.8962, -0.0054, 0.0201),
        (0.698, -1.3388, 1.2603, -0.9545, -0.0475, 0.1322),
        (0.0896, -0.9729, 1.126, -1.202, -0.018, -0.2948),
    )
)


@pytest.mark.parametrize("centre, size", [(0.188, (0.20, 0.216)), (0.195, (0.14, 0.18))])
def test_from_the_look_pose_the_arm_hides_nothing_of_the_area(run4, centre, size):
    """``robots.frames.LOOK_JOINT_POS``, with the jaws open, on the flat tray's floor and on the
    area of the first runs."""
    perceiver, env, _ = run4
    env.rig = dataclasses.replace(env.rig, tray_centre=(centre, 0.0), tray_interior=size)
    hidden = {}
    for name, arm in (("look", [*LOOK_JOINT_POS.values(), 0.0524, 0.0524]), ("box", OVER_BOX)):
        env.arm = [arm]
        hidden[name] = perceiver.backend.hidden(perceiver.last_look).area.sum()
    assert hidden["look"] == 0 and hidden["box"] > 24, hidden


def test_an_empty_shelf_is_empty_once_every_place_was_seen(run4, worker_calls):
    perceiver, env, look = run4
    env.marker_points, perceiver.took = torch.tensor([[*RED, 0.005]]), True
    assert look(START, [BLUE]).detections
    env.marker_points = torch.tensor([[*BLUE, 0.005]])
    assert look(OVER_BOX, []).covered and worker_calls() == 3
    # The arm hides most of what no look saw: the loop goes on, and the worker is not asked.
    assert look(OVER_BOX, []).covered and look(ON_THE_WAY, []).covered and worker_calls() == 3
    # Here the arm hides one place that no look saw, and one is not enough to go on for.
    last = look(OVER_SHELF, [])
    assert worker_calls() == 4 and not last.detections and not last.covered


@pytest.mark.parametrize("put", [True, False], ids=["over a box", "on the way"])
def test_a_place_seen_empty_stays_empty_unless_a_part_fell(run4, worker_calls, put):
    """At the last release the arm hides 37 of 49 places. The look before had each in plain view."""
    perceiver, env, look = run4
    env.marker_points, perceiver.took, perceiver.put = torch.tensor([[*RED, 0.005]]), True, True
    assert _places(look(START, [BLUE])) == [BLUE]
    env.marker_points, perceiver.put = torch.tensor([[*BLUE, 0.005]]), put
    state = look(OVER_BOX, [])
    assert not state.detections and worker_calls() == 3
    assert state.covered == (not put)


@pytest.mark.parametrize(("pose", "gap"), [("box", (0.160, -0.066)), ("way", (0.129, 0.0))])
def test_the_desk_between_the_open_jaws_is_no_part(run4, pose, gap):
    """Both places were served by the worker as bricks with the hand open after a release, in runs 6 and
    8. A part that lay there before stays where it was."""
    _, _, look = run4
    q = [*{"box": OVER_BOX, "way": ON_THE_WAY}[pose][:6], 0.0524, 0.0524]
    look(START, [RED])
    assert _places(look(q, [RED, gap])) == [RED]
    look(START, [gap])
    assert _places(look(q, [(gap[0] + 0.005, gap[1])])) == [gap]


def test_a_part_that_the_hand_pushed_away_may_lie_at_any_hidden_place(run4):
    perceiver, env, look = run4
    env.marker_points, perceiver.took, perceiver.put = torch.tensor([[*BLUE, 0.005]]), True, True
    state = look(OVER_BOX, [])  # red lay in plain view of this pose and is not there any more
    assert not state.detections and state.covered


def test_a_part_that_one_picture_misses_gets_one_more_look(run4):
    """With the arm out of the way no place is hidden, and the picture's answer alone ends a run."""
    perceiver, _, look = run4
    assert perceiver.put is False
    look(START, [BLUE])
    assert look(START, []).covered and not look(START, []).covered
    look(START, [BLUE])
    assert look(START, []).covered and _places(look(START, [BLUE])) == [BLUE]


def test_a_look_that_is_put_off_reads_no_picture(run4, worker_calls):
    perceiver, env, look = run4
    env.marker_points, perceiver.took = torch.tensor([[*BLUE, 0.005]]), True
    look(START, [BLUE])
    look(OVER_BOX, [])
    pictures, read = [], env.overhead_frame
    env.overhead_frame = lambda *args, **kwargs: pictures.append(1) or read(*args, **kwargs)
    asked = worker_calls()
    assert look(OVER_BOX, []).covered and worker_calls() == asked and not pictures
    assert not look(OVER_SHELF, []).covered and worker_calls() == asked + 1 and pictures


def test_on_the_rigs_retreat_the_look_waits_until_the_arm_hides_little(run4, worker_calls):
    """``clear``: over the box the arm hides most of the area (40 of its 49 points in the rehearsal of
    2027-01-02). A picture from there shows no part, and the next target then comes from memory."""
    perceiver, env, _ = run4
    backend, rig, asked = perceiver.backend, _Rig(), worker_calls()
    backend.late = True
    for over in (RELEASE, OVER_BOX):
        env.arm = [over]
        assert backend.ask_look(env, rig, 0, clear=True)
        assert backend._ahead is None and worker_calls() == asked
    env.arm = [START]
    while not backend.ask_look(env, rig, 0, clear=True):
        env.arm = [RELEASE]  # taken already: where the arm goes on to does not count
    assert backend.overhead(env, rig, 0).arm == [START] and worker_calls() == asked + 1
    env.arm = [RELEASE]  # the policy's own release does not wait
    backend.ask_look(env, rig, 0)
    assert backend._ahead is not None


def _fresh(perceiver, env, places, may=True):
    """A fresh look from the arm's pose ``env.arm``, which shows ``places``. Whether one was taken."""
    backend, worker = perceiver.backend, perceiver.backend.worker
    worker.detections = [det(*p) for p in places]
    for d in worker.detections:
        d["centre"][2] -= env.base_z
    taken = backend.fresh_look(env, _Rig(), 0, may)
    while backend.fresh_look(env, _Rig(), 0, False):
        time.sleep(0.005)
    return taken


def test_a_look_that_no_selection_waits_for_follows_one_that_the_arm_spoiled(run4, worker_calls):
    """It is taken once, when the arm hides little, and only while nothing may have moved."""
    perceiver, env, look = run4
    backend, asked = perceiver.backend, worker_calls()
    env.arm = [START]
    assert not _fresh(perceiver, env, [BLUE])  # the switch is off
    backend.fresh = True
    assert not _fresh(perceiver, env, [BLUE])  # the last look had a free view
    look(RELEASE, [])
    assert not _fresh(perceiver, env, [BLUE])  # the arm is still over the area
    env.arm = [START]
    assert not _fresh(perceiver, env, [BLUE], may=False) and worker_calls() == asked + 1
    sizes = perceiver.sizes
    assert _fresh(perceiver, env, [BLUE, RED]) and worker_calls() == asked + 2
    assert not _fresh(perceiver, env, [BLUE]) and perceiver.sizes is sizes


PUSHED = (0.1836, -0.0373)
"""Blue, 30 mm nearer to the arm. Over the box the arm hides this place too, and red lies in the open."""


@pytest.mark.parametrize("found", [True, False])
def test_the_memory_is_a_fresh_looks_and_the_brick_in_the_hand_leaves_it(run4, found):
    """The target was chosen from memory and then seen 30 mm beside it. The wrist camera finds it there,
    the hand takes it, and the next look from over the box shows only the other brick."""
    perceiver, env, look = run4
    backend, env.marker_points = perceiver.backend, torch.tensor([[*BLUE, 0.005]])
    backend.fresh = True
    look(RELEASE, [])
    env.arm = [START]
    assert _fresh(perceiver, env, [PUSHED, RED])
    backend.wrist_look(env, _Rig(), 0, 0)
    if found:
        backend.client.call = lambda *_: ({"look": [*PUSHED, 0.0]}, {})
        assert backend.wrist(1, 0, {}).look(BLUE, 0.0, False)[:2] == PUSHED
        del backend.client.call
    perceiver.took = True
    assert _places(look(RELEASE, [RED])) == ([RED] if found else [RED, PUSHED])
    assert backend.wrist_place is None


def test_a_target_that_a_fresh_look_does_not_show_is_forgotten_at_the_wrist_look(run4):
    """The wrist camera misses one brick in 25, so a miss counts only where no look shows a brick."""
    perceiver, env, look = run4
    env.marker_points, perceiver.backend.fresh = torch.tensor([[*BLUE, 0.005]]), True
    for places, gone in (([BLUE, RED], False), ([PUSHED, RED], True)):
        look(START, [BLUE, RED])
        look(RELEASE, [])
        env.arm = [START]
        assert _fresh(perceiver, env, places) and perceiver.forget(tried=False) is gone


def test_a_selections_look_overtakes_a_fresh_one(run4):
    perceiver, env, look = run4
    backend = perceiver.backend
    backend.fresh = True
    look(RELEASE, [RED])
    env.arm = [START]
    assert backend.fresh_look(env, _Rig(), 0, True)  # it shows red alone
    assert _places(look(START, [BLUE, RED])) == [BLUE, RED]
    assert not backend.fresh_look(env, _Rig(), 0, False)
    assert _places(look(RELEASE, [RED])) == [RED, BLUE]


def test_looks_are_put_off_only_for_a_while_and_a_found_part_starts_anew(run4, worker_calls):
    perceiver, env, look = run4
    env.marker_points, perceiver.took = torch.tensor([[*BLUE, 0.005]]), True
    look(START, [BLUE])
    look(OVER_BOX, [])
    for _ in range(SKIPS_MAX):
        assert look(OVER_BOX, []).covered and worker_calls() == 3
    assert look(OVER_BOX, []).covered and worker_calls() == 4
    assert _places(look(OVER_SHELF, [BLUE])) == [BLUE]
    env.marker_points = torch.tensor([[0.5, 0.5, 0.005]])
    assert _places(look(OVER_BOX, [])) == [BLUE]


@pytest.mark.parametrize(("hidden", "tried"), [(True, False), (False, True), (False, False)])
def test_a_place_where_the_wrist_camera_finds_nothing_is_forgotten(
    run4, worker_calls, hidden, tried
):
    """Run 14: a brick that the hand had pushed aside stayed in memory under the arm, and the hand went
    down at its old place five times. A part that the last look saw stays, unless the jaws closed there."""
    perceiver, env, look = run4
    env.marker_points = torch.tensor([[*BLUE, 0.005]])
    assert BLUE in _places(look(RELEASE if hidden else START, [] if hidden else [BLUE, RED]))
    gone = perceiver.forget(tried)
    assert gone == (hidden or tried)
    asked = worker_calls()
    after = look(RELEASE, [])
    assert (BLUE in _places(after)) == (not gone) and after.covered and worker_calls() == asked + 1


@pytest.mark.parametrize("took", [True, False])
def test_the_target_under_the_arm_stays_unless_the_arm_lifted_it(run4, took):
    perceiver, env, look = run4
    env.marker_points, perceiver.took = torch.tensor([[*BLUE, 0.005]]), took
    state = look(RELEASE, [])
    assert (BLUE in _places(state)) == (not took) and state.covered


def _ahead(rig_parts, **worker):
    """The backend with the background look on, its rig's pick point and the worker."""
    worker, env, backend = rig_parts(detections=[det(0.2, 0.0)], **worker)
    backend.ahead = True
    cx, cy = env.rig.tray_centre
    places = {"tray": (cx, cy, 0.1), "box": (cx, cy - env.rig.tray_interior[1], 0.1)}
    rig = types.SimpleNamespace(pick_point=lambda i: torch.tensor(places[rig.at]), at="tray")
    return worker, env, backend, rig


def _looks(worker):
    return [kind for kind, *_ in worker.requests].count("parts")


def test_the_look_taken_during_the_carry_is_the_selections(rig_parts):
    worker, env, backend, rig = _ahead(rig_parts, delay_s=0.2)
    perceiver = backend.perceiver(1, 0, {})
    backend.look_ahead(env, rig, 0)  # the arm still hides the parts
    assert backend._ahead is None
    rig.at, env.arm = "box", ["the arm over the box"]
    started = time.monotonic()
    backend.look_ahead(env, rig, 0)
    assert time.monotonic() - started < 0.1  # the worker reads, the arm goes on
    env.arm = ["the arm at the release"]
    backend.look_ahead(env, rig, 0)
    look = backend.overhead(env, rig, 0)
    assert look.arm == ["the arm over the box"] and backend._ahead is None
    env.arm = []
    state = perceiver.perceive(dataclasses.replace(look, arm=[]))
    assert _places(state) == [(0.2, 0.0)] and _looks(worker) == 1
    # Without a new carry the next selection takes its own picture.
    worker.delay_s = 0.0
    assert perceiver.perceive(backend.overhead(env, rig, 0)).detections and _looks(worker) == 2


def test_a_look_of_a_moving_arm_leaves_the_marker_alone(rig_parts):
    _worker, env, backend, rig = _ahead(rig_parts)
    perceiver = backend.perceiver(1, 0, {})
    marker, rig.at = backend.marker(perceiver, 1, 0), "box"
    backend.look_ahead(env, rig, 0)
    perceiver.perceive(backend.overhead(env, rig, 0))
    marker.look((0.0, 0.0, 0.0))
    assert (marker.looks, marker.misses) == (0, 1)


def test_a_lost_part_takes_a_new_look_after_the_one_on_its_way(rig_parts):
    worker, env, backend, rig = _ahead(rig_parts, delay_s=0.1)
    perceiver, rig.at = backend.perceiver(1, 0, {}), "box"
    backend.look_ahead(env, rig, 0)
    backend.drop_look()
    worker.detections = [det(0.25, 0.05)]
    assert _places(perceiver.perceive(backend.overhead(env, rig, 0))) == [(0.25, 0.05)]
    assert _looks(worker) == 2


def test_a_look_ahead_that_fails_holds_the_arm_at_the_selection(rig_parts):
    _worker, env, backend, rig = _ahead(rig_parts, delay_s=0.5, timeout_ms=100)
    perceiver, rig.at = backend.perceiver(1, 0, {}), "box"
    backend.look_ahead(env, rig, 0)
    assert env.holds == 0
    with pytest.raises(EvalFailure):
        perceiver.perceive(backend.overhead(env, rig, 0))
    assert env.holds == 1


def test_the_hand_goes_on_while_the_look_after_a_stow_is_read(rig_parts):
    """Also while its picture is made: on the loop's thread that slowed a moving arm down."""
    worker, env, backend, rig = _ahead(rig_parts, delay_s=0.2)
    env.picture_s = 0.15
    assert backend.ask_look(env, rig, 0) and _looks(worker) == 0  # off: the selection takes it
    perceiver, backend.late, rig.at = backend.perceiver(1, 0, {}), True, "box"
    env.arm, started = ["the arm at the release"], time.monotonic()
    assert not backend.ask_look(env, rig, 0) and time.monotonic() - started < 0.1
    env.arm = ["the arm on its way"]
    while not backend.ask_look(env, rig, 0):
        time.sleep(0.01)
    assert time.monotonic() - started > 0.35 and env.holds == 0
    look = backend.overhead(env, rig, 0)
    assert look.arm == ["the arm at the release"] and _looks(worker) == 1
    assert _places(perceiver.perceive(dataclasses.replace(look, arm=[]))) == [(0.2, 0.0)]
    assert _looks(worker) == 1 and backend._ahead is None


def test_without_the_switch_no_look_is_taken_ahead(rig_parts):
    worker, env, backend, rig = _ahead(rig_parts)
    backend.ahead, rig.at = False, "box"
    backend.look_ahead(env, rig, 0)
    assert backend._ahead is None and _looks(worker) == 0
