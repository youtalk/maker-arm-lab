"""MS5 design section 10: the unchanged heap loop runs on RealEnv under the MS7d served
switches, and no decision on the rig reads a truth accessor."""

import math
import random

import numpy as np
import pytest
import torch

from helpers import load_script
from maker_arm_lab.core import loop, oracle, perception
from maker_arm_lab.core.global_ik import GlobalIK
from maker_arm_lab.core.parts import BASE_CLASSES, make_part
from maker_arm_lab.real import tags
from maker_arm_lab.real.env import LOOK_AGAIN_EVERY, LOOK_AGAIN_STEPS
from maker_arm_lab.real.perceive import SKIPS_MAX, RealPerception, WorkerClient
from maker_arm_lab.real.rig import RigConfig, episode_sheet
from maker_arm_lab.tasks.manager_based.lego_sort.oracle_runtime import OracleRig
from real_fakes import FakeWorker, make_env, tag_corners
from test_perceived_loop import (
    TRUTH_DECISION_READS,
    _garbage_reads,
    _raises,
    _Still,
    _TruthlessEnv,
)

real_eval_heap = load_script("real_eval_heap")

BUDGET = 3
SERVED = real_eval_heap.SERVED_SWITCHES
"""The switches the rig serves: the eval client's one definition (``SERVED_SWITCHES``)."""
SIZE = make_part("brick", 2, 4).size
SPREAD = [(0.195, -0.045, 0.3), (0.195, 0.0, -0.8), (0.195, 0.045, 1.2)]
SHEET = episode_sheet(20265000, 0)


DROP = 0.044


def _detections(desk_z=0.0):
    return [
        {
            "centre": [x, y, SIZE[2] / 2 + desk_z],
            "quat": [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)],
            "size": list(SIZE),
            "cls": "wide",
            "score": 0.9,
        }
        for x, y, yaw in SPREAD
    ]


@pytest.fixture()
def workers():
    made = []

    def make(**kwargs):
        made.append(FakeWorker(**kwargs))
        return made[-1]

    yield make
    for worker in made:
        worker.close()


def _real_rollout(
    monkeypatch,
    workers,
    poison=False,
    detections=None,
    desk_z=0.0,
    policy=None,
    switches=SERVED,
    read_lift=True,
    phone_moved=(0.0, 0.0),
    arm_in_view=False,
    tray_walls=True,
    picture_s=0.0,
    **worker_kwargs,
):
    torch.manual_seed(0)
    monkeypatch.setattr(loop, "CYCLE_STEP_BUDGET", 60)
    env, arm, clock = make_env(
        class_to_box=SHEET["class_to_box"],
        episode_length_s=loop.episode_length_s(BUDGET),
        rig=RigConfig(desk_z=desk_z, tag_id=7, tag_offset=(0.0, 0.05, 0.03), tray_walls=tray_walls),
    )

    if not arm_in_view:  # the nominal camera stands over the tray, and the start pose hides it
        env.overhead_arm = list
    read = env.overhead_frame

    def overhead_frame(*args, **kwargs):
        clock.sleep(picture_s)  # the camera's place is found in each picture that is read
        return read(*args, **kwargs)

    env.overhead_frame = overhead_frame

    def show_tag(camera, data):
        """The gripper tag, seen ``phone_moved`` from where the arm holds it."""
        tag = env.gripper_tag()
        seen = (tag[0] + phone_moved[0], tag[1] + phone_moved[1], tag[2])
        return {7: tag_corners(env.overhead_frame().header["camera"], seen)}

    monkeypatch.setattr(tags, "detect_in_jpeg", show_tag)
    worker = workers(
        boxes=SHEET["box_poses"],
        detections=_detections(desk_z) if detections is None else detections,
        **worker_kwargs,
    )
    client = WorkerClient(worker.endpoint)
    env.perception_backend = RealPerception(env, client, env.cfg.num_bricks, read_lift)
    rng = random.Random(1)

    built = []

    def factory(*draw):
        built.append(real_eval_heap.selector(env, rng, BUDGET)(*draw))
        return built[-1]

    rig = OracleRig(env, env.cfg.bin_layout, oracle.OracleNoise(), rng, oracle_factory=factory)
    served = []
    stepped = env.step

    def step(action):
        served.append(
            (
                env.context_target[0].copy(),
                env.context_box[0].copy(),
                env.marker_points[0].clone(),
                action[0].clone(),
            )
        )
        return stepped(action)

    env.step = step
    target = env
    if poison:
        gen = torch.Generator().manual_seed(7)
        monkeypatch.setattr(
            loop, "truth_reads", lambda e, per_part: _garbage_reads(e, per_part, gen)
        )
        for name in (*TRUTH_DECISION_READS, "perception_truth", "wrist_class", "wrist_look_truth"):
            monkeypatch.setattr(loop, name, _raises(name))
        rig.snapshot = _raises("rig.snapshot")
        target = _TruthlessEnv(env)
    payload = loop.rollout(
        target,
        rig,
        policy or _Still(),
        run_seed=1,
        layout_seed=0,
        permutation=(0, 1, 2, 3),
        cycle_budget=BUDGET,
        max_wall_minutes=5.0,
        perceived=True,
        noise_scales=perception.parse_scales("all=0"),
        level_desk=env.base_z,
        **switches,
    )
    client.close()
    # Its own carry does not stand over the box for the simulator's 20 steps.
    assert {o.release_steps for o in built} == {real_eval_heap.SERVED_RELEASE_STEPS}
    return payload, served, env, arm, worker


def test_the_heap_loop_runs_on_the_rig_to_its_cycle_budget(monkeypatch, workers):
    payload, served, env, arm, worker = _real_rollout(monkeypatch, workers)
    ep = payload["episodes"][0]
    assert ep["cycles"] == BUDGET and ep["done_reason"] == "cycle_budget", ep
    seen = payload["perception"]
    assert seen["selections"] == BUDGET and seen["marker_looks"] >= BUDGET, seen
    kinds = worker.kinds()
    assert kinds.count("boxes") == 1 and kinds.count("parts") >= BUDGET
    assert env.perception_backend.last_marker.looks >= BUDGET
    assert len(arm.pushes) == len(served) == len(env.ticks.ticks) > 0
    assert sum(t.perception for t in env.ticks.ticks) >= BUDGET


def test_the_loop_runs_on_the_rig_with_the_switches_of_pi05(monkeypatch, workers):
    retries = []

    class Pi05(_Still):
        def step(self, *args, retry=None, **kwargs):
            retries.append(retry)
            return super().step(*args, **kwargs)

    switches = real_eval_heap.POLICIES["pi05_rig"].switches
    payload, served, *_ = _real_rollout(monkeypatch, workers, policy=Pi05(), switches=switches)
    assert payload["episodes"][0]["done_reason"] == "cycle_budget"
    assert payload["inference"]["loop"]["retry_noise_at"] == 20
    assert payload["inference"]["loop"]["guard_margin"] == 0.020
    assert len(retries) == len(served) and all(r.shape == (1,) for r in retries)


def test_the_loop_runs_on_a_worker_that_serves_only_parts_and_boxes(monkeypatch, workers):
    args = real_eval_heap.parse_args(
        ["--sheet", "s", "--heap_k", "3", "--dilation", "1", "--without", "marker,wrist,lift"]
    )
    payload, _, _, arm, worker = _real_rollout(
        monkeypatch,
        workers,
        switches=real_eval_heap.loop_switches(args),
        read_lift=False,
        serves=("parts", "boxes"),
    )
    assert payload["episodes"][0]["done_reason"] == "cycle_budget"
    assert set(worker.kinds()) == {"hello", "parts", "boxes"} and arm.holds == 0


def test_each_cycle_serves_its_detection_its_marker_and_its_class_box(monkeypatch, workers):
    _, served, _, _, _ = _real_rollout(monkeypatch, workers)
    wide_box = SHEET["box_poses"][SHEET["class_to_box"][BASE_CLASSES.index("wide")]]
    centres = {tuple(round(v, 4) for v in d["centre"]) for d in _detections()}
    marked = [(row, box, marker) for row, box, marker, _ in served if not marker.isnan().any()]
    assert marked
    for row, box, marker in marked:
        assert tuple(round(v, 4) for v in marker.tolist()) in centres
        assert np.allclose(row[:3], marker.numpy(), atol=1e-6)
        assert np.allclose(box, wide_box, atol=1e-6)


def test_the_gripper_tag_takes_a_moved_phone_out_of_the_target(monkeypatch, workers):
    """The camera shows everything 6 mm off: the parts as the gripper tag."""
    moved = _detections()
    for d in moved:
        d["centre"][0] += 0.006
    _, served, env, _, _ = _real_rollout(
        monkeypatch, workers, detections=moved, phone_moved=(0.006, 0.0)
    )
    marker = env.perception_backend.last_marker
    assert marker.estimate == pytest.approx((0.006, 0.0, 0.0), abs=1e-6)
    centres = {tuple(round(v, 4) for v in d["centre"]) for d in _detections()}
    marked = [point for _, _, point, _ in served if not point.isnan().any()]
    assert marked and all(tuple(round(v, 4) for v in p.tolist()) in centres for p in marked)


class _Reader(_Still):
    """Keeps what the policy reads, and lowers the tool from home, where the lift has no room."""

    def __init__(self):
        super().__init__()
        self.ik, self.rows, self.states = GlobalIK(), [], []

    def step(self, state, wrist, overhead, context=None, anchor=None, replan=None):
        self.rows.append(context[0].copy())
        self.states.append(state[0].copy())
        action = super().step(state, wrist, overhead, context, anchor, replan)
        if len(self.rows) <= 40:
            action[0, :6] = loop.snapped_arm(self.ik, action[0, :6], (0.0, 0.0, -0.003)).numpy()
        return action


def test_over_a_lower_desk_the_policy_reads_the_level_desks_targets(monkeypatch, workers):
    reader = _Reader()
    payload, served, env, arm, _ = _real_rollout(monkeypatch, workers, policy=reader, desk_z=-DROP)
    assert payload["inference"]["loop"]["level_desk"] == DROP
    assert payload["level_desk_unsolved"] == 0
    # The worker's points lie under the arm's base, and the loop's marker on the desk's parts.
    centres = {tuple(round(v, 4) for v in d["centre"]) for d in _detections()}
    markers = {
        tuple(round(v, 4) for v in marker.tolist())
        for _, _, marker, _ in served
        if not marker.isnan().any()
    }
    assert markers and markers <= centres
    rows = np.array([row for row in reader.rows if row[9:].any()])
    assert len(rows) and rows[:, 11] == pytest.approx(SIZE[2] / 2, abs=1e-6)
    # The policy reads the tool as high over its own desk as the arm holds it over the real one.
    q = torch.tensor(reader.states[-1][:6], dtype=torch.float64)
    seen = float(loop.commanded_pick(GlobalIK(), q)[2])
    held = float(loop.commanded_pick(env.ik, torch.tensor(arm.q, dtype=torch.float64))[2])
    assert seen == pytest.approx(held, abs=1e-3)


def test_no_decision_on_the_rig_reads_a_truth_accessor(monkeypatch, workers):
    first, served, _, arm, _ = _real_rollout(monkeypatch, workers)
    second, blind, _, blind_arm, _ = _real_rollout(monkeypatch, workers, poison=True)
    assert len(served) == len(blind) > 0
    for s, (a, b) in enumerate(zip(served, blind)):
        assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]), s
        assert torch.equal(a[2].nan_to_num(), b[2].nan_to_num()), s
        assert torch.equal(a[3], b[3]), s
    assert [p[2] for p in arm.pushes] == [p[2] for p in blind_arm.pushes]
    for key in ("cycle_reasons", "cycle_targets", "cycle_steps", "done_reason"):
        assert first["episodes"][0][key] == second["episodes"][0][key], key


@pytest.mark.parametrize("walls", [True, False])
def test_a_brick_beside_a_wall_is_no_target_only_where_the_tray_stands(monkeypatch, workers, walls):
    """The red brick of the first arm's runs on 2026-12-31, on a shelf without a tray."""
    red = _detections()[:1]
    red[0] |= {"centre": [0.2559, 0.0026, SIZE[2] / 2], "quat": [0.8902, 0.0, 0.0, -0.4556]}
    switches = {**SERVED, "scripted_rake": False}
    payload, *_ = _real_rollout(
        monkeypatch, workers, detections=red, switches=switches, tray_walls=walls
    )
    assert (payload["episodes"][0]["cycles"] > 0) == (not walls)


def test_an_empty_scene_ends_the_episode_no_candidate(monkeypatch, workers):
    """Controller ruling 1 / Review Focus 2: with no detections the rig's tool starts at HOME,
    clear of the tray (``loop.tool_clear_of_tray``), so the first selection with nothing to pick
    ends the episode ``no_candidate`` at once, the same rule as the simulator's."""
    payload, _, _, _, worker = _real_rollout(monkeypatch, workers, detections=[])
    ep = payload["episodes"][0]
    assert ep["cycles"] == 0 and ep["done_reason"] == "no_candidate", ep
    assert "parts" in worker.kinds()


def test_with_the_arm_over_every_part_the_loop_looks_again_now_and_then(monkeypatch, workers):
    """No detection on the arm is a target. The loop asks again every ``LOOK_AGAIN_EVERY`` steps
    for ``LOOK_AGAIN_STEPS``, and not at each step: a look holds the rig for a second. It puts the
    first ones off, for the arm hides the area in them. A step that puts one off has the time of a
    plain step, and a picture takes 0.16 s on the rig: in run 9 (2027-01-01) the loop stopped there.
    The marker looks at the picture too and has the time of a look, so it is off here as on the rig."""
    args = real_eval_heap.parse_args(
        ["--sheet", "s", "--heap_k", "3", "--dilation", "1", "--without", "marker,wrist,lift"]
    )
    payload, _, env, _, worker = _real_rollout(
        monkeypatch,
        workers,
        switches=real_eval_heap.loop_switches(args),
        read_lift=False,
        arm_in_view=True,
        picture_s=0.16,
    )
    assert payload["perception"]["selections"] == 0
    assert payload["episodes"][0]["done_reason"] == "no_candidate"
    assert env.perception_backend.last_perceiver.not_parts == 3 * worker.kinds().count("parts")
    assert worker.kinds().count("parts") == LOOK_AGAIN_STEPS / LOOK_AGAIN_EVERY + 1 - SKIPS_MAX
    assert payload["steps_run"] == LOOK_AGAIN_STEPS + 1
