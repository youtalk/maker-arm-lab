"""MS5 design sections 7 and 8: the real eval client's token contract, its hold and release."""

import ast
import dataclasses
import io
import json
import math
import os
import re
import shlex
import signal
import subprocess
import sys
import threading
import time
import types
from types import SimpleNamespace

import pytest

from helpers import ROOT, load_script
from maker_arm_lab.core.eval_loop import EvalFailure
from maker_arm_lab.real import camera_model, shelf
from maker_arm_lab.real.rig import RigConfig, episode_sheet
from real_fakes import HOME, FakeArm, FakeClock, make_env
from test_perceived_loop import MS7D_ON

SCRIPT = ROOT / "scripts" / "real_eval_heap.py"
real_eval_heap = load_script(SCRIPT)
ARGS = ["--sheet", "s.json", "--heap_k", "3", "--dilation", "0.5"]


def _run(*args):
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "AMENT_PREFIX_PATH")}
    out = subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
        stdin=subprocess.DEVNULL,
        check=False,
    )
    return out.returncode, out.stdout.strip().splitlines()


def _tokens(text):
    return [line for line in text.splitlines() if line.startswith(("EVAL_OK", "EVAL_FAIL"))]


class _Unread:
    """An input that fails the test if anything reads it."""

    def readline(self):
        raise AssertionError("release read the input")


class _Operator:
    """The operator at the prompt: presses Ctrl-C (a real SIGINT) before typing each line, and
    records how often the arm was stopped when each line was read."""

    def __init__(self, arm, lines):
        self.arm, self.lines, self.stops_seen = arm, list(lines), []

    def readline(self):
        os.kill(os.getpid(), signal.SIGINT)
        self.stops_seen.append(self.arm.stops)
        return self.lines.pop(0) if self.lines else ""


def _fake_world(monkeypatch, rollout, closer=None, config=None):
    env, arm, _ = make_env()
    closed = []

    def build(args, world):
        world.update(
            arm=arm,
            env=env,
            rig=object(),
            policy=object(),
            budget=3,
            sheet={"class_to_box": [0, 1, 2, 3]},
            config=config or RigConfig(),
            worker_id="fake",
            closers=[lambda: closed.append(1), *([closer] if closer else [])],
        )

    monkeypatch.setattr(real_eval_heap, "build_world", build)
    monkeypatch.setattr("maker_arm_lab.core.loop.rollout", rollout)
    return env, arm, closed


def test_the_token_contract_is_in_the_text():
    text = SCRIPT.read_text()
    assert "EVAL_OK " in text and "EVAL_FAIL " in text and "os._exit(main())" in text
    body = ast.parse(text).body
    top = {n.module for n in body if isinstance(n, ast.ImportFrom) and n.module}
    assert not top & {"maker_arm_lab.real.env", "maker_arm_lab.real.arm", "maker_arm_lab.real.ros"}


def test_the_served_switches_are_the_ms7e_reads():
    switches = real_eval_heap.SERVED_SWITCHES
    assert set(MS7D_ON) <= set(switches) and all(switches.values())
    assert {"select_at_release", "replan_on_switch", "scripted_rake", "pick_snap"} <= set(switches)
    assert switches["thin_snap"] and switches["snap_closed"]
    assert real_eval_heap.SERVED_ORACLE == {"wall_band_cont": True}


OLD_22 = dict.fromkeys(
    [
        "select_at_release",
        "replan_on_switch",
        "squeeze_floor",
        "square_wrist",
        "scripted_rake",
        "part_failures",
        "pick_snap",
        "dwell_close",
        "adopt_held",
        "park_done",
        "rake_turn",
        "box_filter_xy",
        "release_gap",
        "rearm_hold",
        "box_walls",
        "marker_bias",
        "wrist_fix",
        "class_views",
        "hold_force",
        "force_cap",
        "thin_snap",
        "snap_closed",
    ],
    True,
)


def test_the_served_switches_are_s_without_the_image_classifier():
    script = real_eval_heap
    assert script.SERVED_SWITCHES == {
        **OLD_22,
        "carry_guard": True,
        "overhang_guard": True,
        "missed_lift": True,
        "cell_failure_cap": 5,
    }
    assert script.SERVED_RIG == {"release_lean": True, "carry_via": True, "passenger_check": True}
    assert script.SERVED_ORACLE == {"wall_band_cont": True}
    assert script.SERVED_INFERENCE == {"n_action_steps": 50, "action_warp": 1.5}
    assert not {"classifier", "cls_flip", "vote_weights", "categories"} & set(
        script.SERVED_SWITCHES
    )


class _Server:
    def __init__(self, n_action_steps=50, inference=None):
        self.n_action_steps, self.inference = n_action_steps, inference or {}


@pytest.mark.parametrize(
    "server",
    [
        _Server(inference={"action_warp": 1.0}),
        _Server(inference={}),
        _Server(1),
        _Server(inference={"action_warp": 1.5, "infer_delay": 1}),  # an emulated delay
        _Server(inference={"action_warp": 1.5, "infer_delay": 6, "rtc": 25}),
        _Server(inference={"action_warp": 1.5, "rtc": 25}),
        _Server(inference={"action_warp": 1.5, "infer_delay_jitter": 1}),  # MS7k
    ],
)
def test_the_client_refuses_another_serving_or_an_emulated_delay(monkeypatch, capsys, server):
    env, arm, _ = make_env()

    def build(args, world):
        world.update(arm=arm, env=env, closers=[])
        real_eval_heap.check_served_inference(server)

    monkeypatch.setattr(real_eval_heap, "build_world", build)
    code = real_eval_heap.main([*ARGS, "--release", "now"])
    tokens = _tokens(capsys.readouterr().out)
    assert code == 1 and len(tokens) == 1 and '"served_inference"' in tokens[0]
    assert arm.holds == 1


def test_the_client_accepts_the_served_inference():
    act = {"n_action_steps": 50, "temporal_ensemble_coeff": None, "chunk_size": 100}
    real_eval_heap.check_served_inference(_Server(inference={**act, "action_warp": 1.5}))
    real_eval_heap.check_served_inference(_Server(inference={"action_warp": 1.5}))


PI05 = real_eval_heap.SERVED_PI05_INFERENCE


def test_each_policy_refuses_the_others_server():
    pi05 = _Server(25, {**PI05, "temporal_ensemble_coeff": None, "chunk_size": 50})
    real_eval_heap.check_served_inference(pi05, PI05)
    plain = {"n_action_steps": 50, "action_warp": 1.5, "num_inference_steps": 10}
    for server, need in (
        (pi05, real_eval_heap.SERVED_INFERENCE),
        (_Server(50, plain), real_eval_heap.SERVED_INFERENCE),  # a pi0.5 server at S's chunking
        (_Server(inference={"action_warp": 1.5}), PI05),
        (_Server(50, pi05.inference), PI05),
        (_Server(25, {**PI05, "infer_delay": 6}), PI05),
        (_Server(25, {k: v for k, v in PI05.items() if k != "jaw_latch"}), PI05),
    ):
        with pytest.raises(EvalFailure) as err:
            real_eval_heap.check_served_inference(server, need)
        assert err.value.reason == "served_inference"


def test_pi05_is_served_as_its_reads_were():
    """``lerobot_stack/colab_rig_view.sh`` read the adapted policies with these settings."""
    text = (ROOT / "lerobot_stack" / "colab_rig_view.sh").read_text()
    call = text[text.index('"${args[@]}" --pi05') :].split("--checkpoint")[0]
    words = shlex.split(call.replace("\\\n", " "))[2:]
    flags = {k.removeprefix("--pi05_").strip("-"): float(v) for k, v in zip(*[iter(words)] * 2)}
    server = (ROOT / "lerobot_stack" / "pi05_server.py").read_text()
    for name in ("still_rad", "still_open"):  # the reads kept the server's defaults
        flags[name] = float(re.search(rf"^{name.upper()} = (.*)$", server, re.MULTILINE)[1])
    assert flags == {k: v for k, v in PI05.items() if k != "num_inference_steps"}

    client = shlex.split(re.search(r'"(--retry_noise_at .*?)"', text)[1])
    added = {k.strip("-"): float(v) for k, v in zip(*[iter(client)] * 2)}
    pi05 = real_eval_heap.POLICIES["pi05_rig"]
    # since the rig's first runs, 2026-12-31
    rig = {"lift_budget": 300, "lift_limit": 45, "up_limit": 120, "carry_limit": 450}
    rig |= {"close_on": True, "grip_guard": True, "look_pose": True, "failed_last": True}
    rig |= {"square_above": 0.080, "scripted_rake": False}
    assert pi05.switches == {**real_eval_heap.SERVED_SWITCHES, **added, **rig}
    assert pi05.view == "rig_view"
    for place in ("stand", "left", "right"):
        served = real_eval_heap.POLICIES[f"pi05_{place}"]
        assert served == dataclasses.replace(pi05, view=f"{place}_view")
    moving = {**served.inference, "n_action_steps": 50, "infer_delay": 12, "rtc": 25}
    moving |= {"background": True, "eager": True}
    assert real_eval_heap.POLICIES["pi05_right_moving"] == dataclasses.replace(
        served,
        inference=moving,
        switches={
            **served.switches,
            "blend": 1.5,
            "snap_measured": True,
            "glide": True,
            "close_gate": True,
            "clear_enough": 0.020,
        },
    )
    assert real_eval_heap.POLICIES["pi05_flow"] == dataclasses.replace(
        real_eval_heap.POLICIES["pi05_right_moving"],
        inference={**moving, "infer_delay": 6, "num_inference_steps": 5, "vision_autocast": True},
        view="shelf_view",
    )
    flow = real_eval_heap.POLICIES["pi05_flow"]
    graph = {"infer_delay": 4, "play_rows": 7, "rtc_closed": True, "cuda_graph": True}
    assert real_eval_heap.POLICIES["pi05_flow_4_graph"] == dataclasses.replace(
        flow, inference={**flow.inference, **graph}
    )
    act = real_eval_heap.POLICIES["act_s"]
    assert act == real_eval_heap.Served(
        real_eval_heap.SERVED_INFERENCE, real_eval_heap.SERVED_SWITCHES, "", 0.0
    )


def test_the_policy_flag_picks_the_loops_switches(monkeypatch, capsys):
    seen = []

    def finished(env, *args, **kwargs):
        seen.append(kwargs)
        return {"episodes": [], "steps_run": 0}

    for flags in ([], ["--policy", "pi05_rig"]):
        _fake_world(monkeypatch, finished)
        assert real_eval_heap.main([*ARGS, *flags, "--release", "now"]) == 0
    act, pi05 = seen
    assert "retry_noise_at" not in act and "guard_margin" not in act
    pi05_only = {
        "retry_noise_at": 20,
        "guard_margin": 0.020,
        "lift_budget": 300,
        "lift_limit": 45,
        "up_limit": 120,
        "carry_limit": 450,
        "close_on": True,
        "grip_guard": True,
        "look_pose": True,
        "failed_last": True,
        "square_above": 0.080,
        "scripted_rake": False,
    }
    assert pi05 == {**act, **pi05_only}
    payloads = [json.loads(t.split(" ", 1)[1]) for t in _tokens(capsys.readouterr().out)]
    assert [p["real"]["policy"] for p in payloads] == ["act_s", "pi05_rig"]
    assert [p["real"]["lift_budget"] for p in payloads] == [0, 300]


def test_without_turns_off_the_switches_of_the_calls_the_worker_lacks(monkeypatch, capsys):
    seen = []

    def finished(env, *args, **kwargs):
        seen.append(kwargs)
        return {"episodes": [], "steps_run": 0}

    for flags in ([], ["--without", "lift"], ["--without", "marker,wrist,lift"]):
        _fake_world(monkeypatch, finished)
        assert real_eval_heap.main([*ARGS, *flags, "--release", "now"]) == 0
    full, no_lift, bare = seen
    assert no_lift == {**full, "class_views": False}
    assert bare == {**full, "marker_bias": False, "wrist_fix": False, "class_views": False}
    payloads = [json.loads(t.split(" ", 1)[1]) for t in _tokens(capsys.readouterr().out)]
    assert [p["real"]["without"] for p in payloads] == [[], ["lift"], ["marker", "wrist", "lift"]]


def test_a_worker_that_lacks_a_needed_call_is_refused():
    check = real_eval_heap.check_worker_calls
    bare = ("parts", "boxes")
    check((*bare, "wrist", "lift"), [])
    check((*bare, "wrist", "lift"), ["marker"])
    check(bare, ["marker", "wrist", "lift"])
    check(bare, ["wrist", "lift"])  # the client finds the gripper tag itself
    for serves, without in (
        (bare, []),
        (bare, ["marker", "wrist"]),
        (("parts",), ["lift"]),
        ((), []),
    ):
        with pytest.raises(EvalFailure) as err:
            check(serves, without)
        assert err.value.reason == "worker_calls"


def test_a_rig_without_the_gripper_tag_is_refused_unless_the_loop_runs_without_it(monkeypatch):
    check, offset = real_eval_heap.check_tag, (0.0, 0.05, 0.03)
    check(RigConfig(), ["marker", "wrist"])
    for config in (RigConfig(), RigConfig(tag_id=7), RigConfig(tag_offset=offset)):
        with pytest.raises(EvalFailure) as err:
            check(config, ["wrist", "lift"])
        assert err.value.reason == "tag"
    monkeypatch.setattr(real_eval_heap.importlib.util, "find_spec", lambda name: object())
    check(RigConfig(tag_id=7, tag_offset=offset), [])
    monkeypatch.setattr(real_eval_heap.importlib.util, "find_spec", lambda name: None)
    with pytest.raises(EvalFailure) as err:
        check(RigConfig(tag_id=7, tag_offset=offset), [])
    assert err.value.reason == "tag" and "OpenCV" in err.value.detail


def test_a_rig_without_the_wrist_cameras_calibration_is_refused_unless_the_loop_runs_without_it():
    check, k, pos = (
        real_eval_heap.check_wrist,
        (300.0, 0, 320.0, 0, 300.0, 240.0, 0, 0, 1),
        (0, 0, 0),
    )
    check(RigConfig(), ["wrist"])
    check(RigConfig(wrist_k=k, wrist_pos=pos), [])
    for config, lacks in (
        (RigConfig(), "wrist_k and wrist_pos"),
        (RigConfig(wrist_k=k), "wrist_pos"),
        (RigConfig(wrist_pos=pos), "wrist_k"),
    ):
        with pytest.raises(EvalFailure) as err:
            check(config, ["marker", "lift"])
        assert err.value.reason == "wrist" and err.value.detail.startswith(f"{lacks} not")


def test_the_payload_says_how_far_the_gripper_tag_read_from_the_arm():
    env, _, _ = make_env()
    assert real_eval_heap.marker_block(env) is None
    marker = types.SimpleNamespace(looks=3, misses=2, estimate=(0.0041, -0.0019, 0.0))
    env.perception_backend = types.SimpleNamespace(last_marker=marker)
    block = {"looks": 3, "misses": 2, "estimate_mm": [4.1, -1.9]}
    assert real_eval_heap.marker_block(env) == block


@pytest.mark.parametrize("desk_z", [0.0, -0.044])
def test_the_overhead_camera_must_stand_about_where_the_policy_learned_it(desk_z):
    view, check = camera_model.rig_view(), real_eval_heap.check_overhead_place
    check(RigConfig(overhead_pos=(0.65, 0.0, 0.95 + desk_z), desk_z=desk_z), view)
    check(RigConfig(overhead_pos=(0.70, -0.05, 0.90 + desk_z), desk_z=desk_z), view)
    for pos in (
        RigConfig().overhead_pos,  # nominal: nothing was calibrated
        (0.65, 0.08, 0.95 + desk_z),
        (0.65, 0.0, 1.03 + desk_z),
        (math.nan, 0.0, 0.95 + desk_z),
    ):
        with pytest.raises(EvalFailure) as err:
            check(RigConfig(overhead_pos=pos, desk_z=desk_z), view)
        assert err.value.reason == "overhead_view"


def test_a_frame_that_leaves_the_learned_view_black_is_refused():
    real_eval_heap.check_overhead_coverage(1.0)
    for coverage in (0.9, math.nan):
        with pytest.raises(EvalFailure) as err:
            real_eval_heap.check_overhead_coverage(coverage)
        assert err.value.reason == "overhead_view"


def test_build_world_checks_and_warms_the_server_before_it_connects_the_arm():
    """The refusal tests above stub build_world, so the real calls are pinned in its text. The
    build ends on what would trip the first ticks' cap: a full garbage collection, and the
    time of the build itself."""
    tree = ast.parse(SCRIPT.read_text())
    build = next(n for n in tree.body if getattr(n, "name", None) == "build_world")
    body = [ast.unparse(statement) for statement in build.body]
    check = body.index("check_served_inference(server, served.inference)")
    connect = next(i for i, text in enumerate(body) if "connect_arm(" in text)
    assert check < body.index("server.warm_up()") < connect
    assert body.index("check_worker_calls(client.serves, args.without)") < connect
    assert any("env.perception_backend.warm_up()" in text for text in body)
    assert body[-4:] == [
        "world['policy'] = TimedPolicy(server, env.ticks, env.trip, env.record)",
        "gc.collect()",
        "gc.freeze()",
        "env.pacer.restart()",
    ]


def test_the_client_has_its_pictures_before_it_waits_and_takes_the_arm_at_the_call(
    tmp_path, capsys, monkeypatch
):
    tree = ast.parse(SCRIPT.read_text())
    build = next(n for n in tree.body if getattr(n, "name", None) == "build_world")
    body = [ast.unparse(statement) for statement in build.body]
    words = ("server.warm_up()", "open_sources(", "new_pictures(", "stand_by(", ".arm')")
    order = [next(i for i, text in enumerate(body) if word in text) for word in words]
    assert "new_pictures(" in body[order[-1]].split(".arm')")[1]  # and again at the call
    assert order == sorted(order)
    assert order[-1] < next(i for i, text in enumerate(body) if "connect_arm(" in text)
    assert real_eval_heap.parse_args(ARGS).wait_for == ""  # as every run so far

    watched, told = [], []
    monkeypatch.setattr(real_eval_heap, "end_with", watched.append)
    call = tmp_path / "call"
    thread = threading.Thread(target=lambda: told.append(real_eval_heap.stand_by(call)))
    thread.start()
    thread.join(0.3)
    assert thread.is_alive()
    (tmp_path / "new").write_text("4321 2\n")
    (tmp_path / "new").replace(call)
    thread.join(30)
    assert told == [2] and watched == [4321]
    assert capsys.readouterr().out == f"CLIENT_WAITS {call}\n"


def test_the_episode_ends_when_its_caller_is_gone():
    # A shell starts a background job with SIGINT ignored, and Python leaves it so. The client sets
    # its own handler.
    ours = signal.signal(signal.SIGINT, signal.default_int_handler)
    caller = subprocess.Popen(["sleep", "0.3"])
    threading.Thread(target=caller.wait, daemon=True).start()
    start = time.monotonic()
    try:
        with pytest.raises(KeyboardInterrupt):
            real_eval_heap.end_with(caller.pid)
            time.sleep(1)
    finally:
        signal.signal(signal.SIGINT, ours)
    assert time.monotonic() - start >= 0.3


def test_a_camera_without_a_picture_is_refused_before_the_arm_is_taken():
    def camera(frame):
        return SimpleNamespace(frames=SimpleNamespace(get=lambda: frame), error="no frame")

    live = SimpleNamespace(
        frames=SimpleNamespace(get=lambda: SimpleNamespace(arrival_mono_ns=time.monotonic_ns())),
        error=None,
    )
    hung = SimpleNamespace(arrival_mono_ns=time.monotonic_ns())
    real_eval_heap.new_pictures(1.0, overhead=live, wrist=live)
    for frame in (None, hung):  # it opened and sent nothing, or stopped since its last picture
        with pytest.raises(EvalFailure) as err:
            real_eval_heap.new_pictures(0.0, overhead=live, wrist=camera(frame))
        assert err.value.reason == "camera" and "THE WRIST CAMERA" in err.value.detail


def test_the_client_looks_at_the_shelf_before_it_moves(capsys):
    boxes = [(0.1, 0.2, 0.0), (0.2, 0.2, 0.0), (0.1, -0.2, 0.0), (0.2, -0.2, 0.0)]
    nothing = {"detections": []}
    beyond = {"detections": [], "outside": [[0.267, 0.051]]}
    answers = iter([([(0.15, 0.0)], nothing), ([(0.15, 0.0), (0.2, 0.05)], beyond)])
    moves, margins = [], []

    def warm_up(margin):
        margins.append(margin)
        moves.extend([3.0, None])
        return next(answers)

    backend = SimpleNamespace(boxes=boxes, warm_up=warm_up)
    env = SimpleNamespace(
        perception_backend=backend,
        overhead_source=SimpleNamespace(stand_moves=moves),
        rig=RigConfig(tray_centre=(0.195, 0.0), tray_interior=(0.14, 0.18)),
    )
    real_eval_heap.look(env, 2)  # the second picture shows both bricks
    first, second = capsys.readouterr().out.splitlines()
    assert first.startswith("NO look: 1 bricks, not 2") and second.startswith("GOOD look")
    assert "the camera moved by 3 px since its calibration, corrected" in second
    assert second.endswith("pull them 3 cm toward the arm") and "1 MORE" in second
    assert margins == [0.0, shelf.BESIDE_M]  # the slower question only after a NO
    backend.warm_up = lambda margin: ([], nothing)
    with pytest.raises(EvalFailure) as err:
        real_eval_heap.look(env, 0)
    assert err.value.reason == "look" and "no brick" in err.value.detail


@pytest.mark.parametrize("desk_z", [0.03, -44.0, math.nan])
def test_a_desk_over_the_base_or_in_mm_is_refused(desk_z):
    with pytest.raises(EvalFailure) as err:
        real_eval_heap.check_desk(RigConfig(desk_z=desk_z))
    assert err.value.reason == "desk_z"
    real_eval_heap.check_desk(RigConfig(desk_z=-0.044))
    real_eval_heap.check_desk(RigConfig())


def test_build_world_checks_the_desk_before_it_connects_the_arm():
    tree = ast.parse(SCRIPT.read_text())
    build = next(n for n in tree.body if getattr(n, "name", None) == "build_world")
    body = [ast.unparse(statement) for statement in build.body]
    connect = next(i for i, text in enumerate(body) if "connect_arm(" in text)
    assert body.index("check_desk(config)") < connect
    assert body.index("dynamics = load_model(args)") < connect


@pytest.mark.parametrize("floor, reach", [((0.14, 0.18), 0.28), ((0.20, 0.216), 0.31)])
def test_a_tray_beyond_the_old_reach_widens_it(monkeypatch, floor, reach):
    from maker_arm_lab.core import layout

    for name in ("SCATTER_MAX_RADIUS", "REACH_WEDGE_RADIUS", "X_LIMIT_MARGIN"):
        monkeypatch.setattr(layout, name, getattr(layout, name))
    far = (0.285, 0.1)
    assert not layout.in_reach(*far, layout.DEFAULT_BIN_LAYOUT)
    real_eval_heap.reach_the_tray(RigConfig(tray_centre=(0.195, 0.0), tray_interior=floor))
    assert layout.SCATTER_MAX_RADIUS == reach
    assert layout.in_reach(*far, layout.DEFAULT_BIN_LAYOUT) == (reach > 0.3)


def test_the_row_grid_is_a_switch_that_is_off_and_reaches_the_env():
    parse = real_eval_heap.parse_args
    assert parse(ARGS).row_grid is False  # as every run so far
    assert parse([*ARGS, "--row_grid"]).row_grid is True
    tree = ast.parse(SCRIPT.read_text())
    build = next(n for n in tree.body if getattr(n, "name", None) == "build_world")
    env = next(
        node
        for node in ast.walk(build)
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "RealEnv"
    )
    handed = {keyword.arg: ast.unparse(keyword.value) for keyword in env.keywords}
    assert handed["row_grid"] == "args.row_grid"


def test_the_direct_camera_path_needs_a_usb_overhead_camera():
    parse = real_eval_heap.parse_args
    usb = RigConfig(overhead_device="/dev/video9")
    assert parse(ARGS).camera_path == "jpeg"  # as every run so far
    real_eval_heap.check_camera_path(parse(ARGS), RigConfig())
    real_eval_heap.check_camera_path(parse([*ARGS, "--camera_path", "direct"]), usb)
    with pytest.raises(EvalFailure) as err:
        real_eval_heap.check_camera_path(parse([*ARGS, "--camera_path", "direct"]), RigConfig())
    assert err.value.reason == "camera_path" and "overhead_device" in err.value.detail
    tree = ast.parse(SCRIPT.read_text())
    build = next(n for n in tree.body if getattr(n, "name", None) == "build_world")
    body = [ast.unparse(statement) for statement in build.body]
    connect = next(i for i, text in enumerate(body) if "connect_arm(" in text)
    assert body.index("check_camera_path(args, config)") < connect


@pytest.mark.parametrize("direct", [False, True])
def test_the_camera_path_picks_the_overhead_callback_and_both_warps(monkeypatch, direct):
    from maker_arm_lab.real import sources, uvc

    heard = {}

    class Stream:
        def start(self):
            return self

        def close(self):
            pass

    def stream(rig, namespace, **callbacks):
        heard["overhead"] = sorted(name for name, call in callbacks.items() if call is not None)
        return Stream()

    def wrist(device, camera, warp, dist, fast=False):
        heard["wrist_fast"] = fast
        return Stream()

    monkeypatch.setattr(uvc, "overhead_stream", stream)
    monkeypatch.setattr(sources, "UvcWrist", wrist)
    closers = []
    rig = RigConfig(overhead_device="/dev/video9", wrist_device="/dev/video8")
    real_eval_heap.open_sources(rig, "/conduit", closers, None, direct)
    frames = "on_image" if direct else "on_jpeg"
    assert heard["overhead"] == sorted([frames, "on_info", "on_depth", "on_depth_info", "on_error"])
    assert heard["wrist_fast"] is direct and len(closers) == 2


def test_a_daemons_arm_needs_its_jaw_opening():
    args = real_eval_heap.parse_args(ARGS)
    for jaw_open in (None, 0.0, 39.8, math.nan):
        with pytest.raises(EvalFailure) as err:
            real_eval_heap.check_jaw(args, RigConfig(jaw_open=jaw_open))
        assert err.value.reason == "jaw_open"
    real_eval_heap.check_jaw(args, RigConfig(jaw_open=0.0398))
    real_eval_heap.check_jaw(real_eval_heap.parse_args([*ARGS, "--arm", "sim"]), RigConfig())


def test_a_daemons_arm_needs_its_model_file(tmp_path):
    parse = real_eval_heap.parse_args
    with pytest.raises(EvalFailure) as err:
        real_eval_heap.load_model(parse(ARGS))
    assert err.value.reason == "model" and "--model" in err.value.detail
    with pytest.raises(EvalFailure) as err:
        real_eval_heap.load_model(parse([*ARGS, "--model", str(tmp_path / "none.json")]))
    assert err.value.reason == "model"
    assert real_eval_heap.load_model(parse([*ARGS, "--arm", "sim"])).gravity(HOME)


def test_only_the_simulator_runs_without_a_daemon(tmp_path):
    """No interface name opens a bus: it only picks the daemon's socket."""
    args = real_eval_heap.parse_args([*ARGS, "--arm", "can0", "--socket", str(tmp_path / "no")])
    with pytest.raises(EvalFailure) as err:
        real_eval_heap.connect_arm(args, RigConfig(), None)
    assert err.value.reason == "daemon" and "no daemon on" in err.value.detail


class _HeldArm(FakeArm):
    """An arm that a daemon holds: this process cannot disable its motors."""

    jaw_in_m, release_command = True, "maker-arm-cli release --interface can0"
    started = False

    def start(self):
        self.started = True


def test_an_arm_away_from_the_start_pose_is_refused_before_it_is_taken():
    arm = _HeldArm(FakeClock())
    real_eval_heap.start_arm(arm, (0.0,) * 6)
    assert arm.started
    for q in ([0.0, -0.156, 0.149, 0.0, 0.0, 0.0], [math.nan, *HOME[1:]]):
        arm = _HeldArm(FakeClock(), q=q)
        with pytest.raises(EvalFailure) as err:
            real_eval_heap.start_arm(arm, (0.0,) * 6)
        assert err.value.reason == "start_pose" and not arm.started
    # The rig's zeros count: this arm reports 0.3 rad off and stands 0.4 rad off.
    with pytest.raises(EvalFailure):
        real_eval_heap.start_arm(_HeldArm(FakeClock(), q=[*HOME[:2], HOME[2] + 0.3, *HOME[3:]]),
                                 (0.0, 0.0, 0.1, 0.0, 0.0, 0.0))  # fmt: skip
    # The arm's own J4 cannot reach the simulator's start pose.
    real_eval_heap.check_start_pose([*HOME[:3], -1.03, *HOME[4:]])


def test_a_daemons_arm_stays_held_and_the_operator_reads_how_to_release_it(capsys):
    arm = _HeldArm(FakeClock())
    real_eval_heap.release(arm, "prompt", stdin=_Unread())
    assert "maker-arm-cli release --interface can0" in capsys.readouterr().err


@pytest.mark.parametrize("desk_z, want", [(0.0, 0.0), (-0.044, 0.044)])
def test_the_loop_takes_the_desks_drop_out_for_the_policy(monkeypatch, capsys, desk_z, want):
    seen = {}

    def finished(env, *args, **kwargs):
        seen.update(kwargs)
        return {"episodes": [], "steps_run": 0}

    _fake_world(monkeypatch, finished, config=RigConfig(desk_z=desk_z))
    assert real_eval_heap.main([*ARGS, "--release", "now"]) == 0
    assert seen["level_desk"] == want
    capsys.readouterr()


@pytest.mark.parametrize(
    "args",
    [["--heap_k", "10"], [*ARGS[:4], "--dilation", "1.5"], [*ARGS, "--without", "marker,parts"]],
)
def test_a_usage_error_prints_the_fail_token(args):
    code, lines = _run(*args)
    assert code == 2 and lines[-1].startswith("EVAL_FAIL ") and "usage" in lines[-1]


def test_release_waits_for_the_typed_word_or_eof():
    arm = FakeArm(FakeClock())
    stdin = io.StringIO("no\nrelease\nRELEASE\nlater\n")
    real_eval_heap.release(arm, "prompt", stdin=stdin)
    assert arm.stops == 1 and stdin.read() == "later\n"
    arm = FakeArm(FakeClock())
    real_eval_heap.release(arm, "prompt", stdin=io.StringIO(""))
    assert arm.stops == 1
    arm = FakeArm(FakeClock())
    real_eval_heap.release(arm, "now", stdin=_Unread())
    assert arm.stops == 1 and arm.holds == 0
    # No arm connected: nothing to disable, so no prompt reads the input.
    assert real_eval_heap.release(None, "now", stdin=_Unread()) is None
    assert real_eval_heap.release(None, "prompt", stdin=_Unread()) is None


@pytest.mark.parametrize("how", ["raised", "signalled"])
def test_an_interrupt_holds_prints_one_token_and_releases_on_typed_release(
    monkeypatch, capsys, how
):
    def interrupted(*args, **kwargs):
        if how == "signalled":
            os.kill(os.getpid(), signal.SIGINT)
        raise KeyboardInterrupt

    _, arm, closed = _fake_world(monkeypatch, interrupted)
    monkeypatch.setattr(sys, "stdin", io.StringIO("RELEASE\n"))
    code = real_eval_heap.main(ARGS)
    tokens = _tokens(capsys.readouterr().out)
    assert code == 1 and len(tokens) == 1 and '"interrupted"' in tokens[0]
    assert arm.holds == 1 and arm.stops == 1 and closed == [1]


def test_a_watchdog_trip_holds_once(monkeypatch, capsys):
    def tripped(env, *args, **kwargs):
        env.trip("tick", "a late tick")

    _, arm, _ = _fake_world(monkeypatch, tripped)
    code = real_eval_heap.main([*ARGS, "--release", "now"])
    tokens = _tokens(capsys.readouterr().out)
    assert code == 1 and len(tokens) == 1 and '"watchdog_tick"' in tokens[0]
    assert arm.holds == 1 and arm.stops == 1


def test_a_finished_episode_prints_ok_with_the_real_block_and_releases(
    monkeypatch, capsys, tmp_path
):
    def finished(env, *args, **kwargs):
        # A blind scene's marker error is NaN; the token and --out must still carry it.
        return {"episodes": [], "steps_run": 0, "perception": {"marker_error_mm": math.nan}}

    _, arm, _ = _fake_world(monkeypatch, finished)
    out = tmp_path / "e.json"
    code = real_eval_heap.main([*ARGS, "--release", "now", "--out", str(out)])
    tokens = _tokens(capsys.readouterr().out)
    assert code == 0 and len(tokens) == 1 and tokens[0].startswith("EVAL_OK ")
    payload = json.loads(tokens[0][len("EVAL_OK ") :])
    assert payload["real"]["graded"] is False and "plain_ms" in payload["real"]["ticks"]
    assert payload["real"]["camera_path"] == "jpeg"
    assert payload["real"]["row_grid"] is False
    written = json.loads(out.read_text())
    assert math.isnan(payload["perception"].pop("marker_error_mm"))
    assert math.isnan(written["perception"].pop("marker_error_mm"))
    assert written == payload
    assert arm.holds == 0 and arm.stops == 1


@pytest.mark.parametrize("ends", ["finished", "tripped"])
def test_the_loop_record_is_written_on_every_exit_path(monkeypatch, capsys, tmp_path, ends):
    def rollout(env, *args, **kwargs):
        env.record.called(1, 2, 0.01, 0)
        if ends == "tripped":
            env.trip("tick", "a late tick")
        return {"episodes": [], "steps_run": 0, "perception": {}}

    _fake_world(monkeypatch, rollout)
    path = tmp_path / "deep" / "loop.jsonl"
    code = real_eval_heap.main([*ARGS, "--release", "now", "--loop_record", str(path)])
    assert code == (0 if ends == "finished" else 1) and len(_tokens(capsys.readouterr().out)) == 1
    header, row = (json.loads(line) for line in path.read_text().splitlines())
    assert header["type"] == "loop_record" and row["obs_calls"] == 0


def test_a_loop_record_that_cannot_be_written_costs_no_token(monkeypatch, capsys, tmp_path):
    _fake_world(monkeypatch, lambda env, *a, **k: {"episodes": [], "steps_run": 0})
    (tmp_path / "file").write_text("")
    path = tmp_path / "file" / "loop.jsonl"  # under a file: no directory can be made
    code = real_eval_heap.main([*ARGS, "--release", "now", "--loop_record", str(path)])
    tokens = _tokens(capsys.readouterr().out)
    assert code == 0 and len(tokens) == 1 and tokens[0].startswith("EVAL_OK ")


class _InterruptedOnClear(list):
    """``episode``: a Ctrl-C lands as the inner ``finally`` clears it, after the EVAL_OK
    assignment (the narrow window of MS5 final review M1)."""

    def __setitem__(self, index, value):
        super().__setitem__(index, value)
        raise KeyboardInterrupt


def test_a_ctrl_c_after_the_ok_assignment_exits_1_with_the_fail_token(
    monkeypatch, capsys, tmp_path
):
    def finished(env, *args, **kwargs):
        return {"episodes": [], "steps_run": 0}

    _, arm, closed = _fake_world(monkeypatch, finished)
    out = tmp_path / "e.json"
    args = real_eval_heap.parse_args([*ARGS, "--release", "now", "--out", str(out)])
    code = real_eval_heap._run(args, {}, _InterruptedOnClear([True]))
    tokens = _tokens(capsys.readouterr().out)
    assert code == 1 and len(tokens) == 1 and '"interrupted"' in tokens[0]
    assert not out.exists() and arm.holds == 1 and arm.stops == 1 and closed == [1]


def test_the_sigint_handler_writes_its_note_with_os_write():
    """A print to sys.stderr inside the handler can re-enter an interrupted stderr write."""
    handler = next(
        n
        for n in ast.walk(ast.parse(SCRIPT.read_text()))
        if isinstance(n, ast.FunctionDef) and n.name == "on_sigint"
    )
    calls = {ast.unparse(n.func) for n in ast.walk(handler) if isinstance(n, ast.Call)}
    assert "os.write" in calls and "print" not in calls


@pytest.mark.parametrize("finish", ["tripped", "finished"])
def test_a_ctrl_c_after_the_episode_keeps_the_arm_held_until_the_typed_release(
    monkeypatch, capfd, finish
):
    """Review Focus 3: a Ctrl-C in the teardown (here in a closer, then at the prompt) neither
    costs the token nor disables the motors; only the typed RELEASE does."""

    def tripped(env, *args, **kwargs):
        env.trip("tick", "a late tick")

    def finished(env, *args, **kwargs):
        return {"episodes": [], "steps_run": 0}

    def interrupting_closer():
        os.kill(os.getpid(), signal.SIGINT)
        closed.append("after the Ctrl-C")

    rollout = tripped if finish == "tripped" else finished
    _, arm, closed = _fake_world(monkeypatch, rollout, closer=interrupting_closer)
    operator = _Operator(arm, ["no\n", "RELEASE\n", "later\n"])
    monkeypatch.setattr(sys, "stdin", operator)
    before = signal.getsignal(signal.SIGINT)
    code = real_eval_heap.main(ARGS)
    captured = capfd.readouterr()
    tokens = _tokens(captured.out)
    assert len(tokens) == 1 and closed == ["after the Ctrl-C", 1]
    if finish == "tripped":
        assert code == 1 and '"watchdog_tick"' in tokens[0] and arm.holds == 1
    else:
        assert code == 0 and tokens[0].startswith("EVAL_OK ") and arm.holds == 0
    assert operator.stops_seen == [0, 0] and operator.lines == ["later\n"]
    assert arm.stops == 1 and "the arm still holds" in captured.err
    assert signal.getsignal(signal.SIGINT) is before


def test_on_the_sdk_simulator_without_a_stream_a_run_fails_with_one_token(tmp_path):
    sheet = tmp_path / "s.json"
    sheet.write_text(json.dumps(episode_sheet(20265000, 0)))
    code, lines = _run(
        "--arm",
        "sim",
        "--sheet",
        str(sheet),
        "--heap_k",
        "3",
        "--dilation",
        "0.5",
        "--release",
        "now",
    )
    assert code == 1 and lines[-1].startswith("EVAL_FAIL ")
    assert len([line for line in lines if line.startswith(("EVAL_OK", "EVAL_FAIL"))]) == 1
