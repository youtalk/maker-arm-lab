import argparse
import random

import numpy as np
import pytest

from maker_arm_lab.mj.stress import (
    SPREAD_DEG,
    SPREAD_OVERHEAD_M,
    SPREAD_WRIST_M,
    Stress,
    add_stress_arguments,
    degrade,
    stress_from_args,
)


def parse(flags):
    parser = argparse.ArgumentParser()
    add_stress_arguments(parser)
    parser.add_argument("--frame_jitter", action="store_true")
    parser.add_argument("--tray", action="store_true")
    parser.add_argument("--tray_lean", type=float, default=0.0)
    parser.add_argument("--deep_tray", action="store_true")
    parser.add_argument("--tray_refill", action="store_true")
    parser.add_argument("--dagger_dir", default="")
    parser.add_argument("--record_all", action="store_true")
    parser.add_argument("--perceived", action="store_true")
    parser.add_argument("--classifier", default="")
    parser.add_argument("--desk_boxes", type=int, default=0)
    return parser.parse_args(flags)


def test_all_off_is_the_empty_block():
    assert Stress().block() == {} and stress_from_args(parse([])) == Stress()


def test_the_block_names_only_the_knobs_that_are_on():
    s = stress_from_args(parse(["--overhead_offset", "0,3,0,0,0,0", "--jpeg_quality", "85"]))
    assert s.block() == {"overhead_offset": [0.0, 3.0, 0.0, 0.0, 0.0, 0.0], "jpeg_quality": 85}
    assert s.overhead_camera_on() and not Stress(wrist_offset=(0.0,) * 6).overhead_camera_on()


@pytest.mark.parametrize(
    "flags",
    [
        ["--overhead_fov_delta", "2"],
        ["--warp_back"],
        ["--overhead_offset", "1,2,3"],
        ["--jpeg_quality", "101"],
        ["--blur_sigma=-1"],
        ["--obs_delay=-1"],
        ["--overhead_fov_delta", "2", "--warp_back", "--frame_jitter"],
        ["--sparse_gap", "0.05"],
        ["--sparse_gap", "0.05", "--tray", "--tray_refill"],
        ["--sparse_gap=-0.05", "--tray"],
        ["--sparse_gap", "nan", "--tray"],
        ["--sparse_gap", "inf", "--tray"],
        ["--sparse_turned", "0.5", "--tray"],  # no sparse scene
        ["--wide_area", "--desk_boxes", "4"],
        ["--wide_area", "--sparse_gap", "0.05", "--desk_boxes", "4", "--tray"],
        ["--wide_area", "--sparse_gap", "0.05", "--desk_boxes", "1"],
        ["--flat_tray", "--tray", "--desk_boxes", "4"],  # upright walls
        ["--flat_tray", "--tray", "--tray_lean", "45", "--desk_boxes", "4", "--deep_tray"],
        ["--flat_tray", "--tray", "--tray_lean", "45", "--desk_boxes", "1"],
        ["--sparse_turned", "1.5", "--sparse_gap", "0.05", "--tray"],
        ["--blur_sigma", "nan"],
        ["--exposure_stops", "inf"],
        ["--overhead_fov_delta", "inf", "--warp_back"],
        ["--wrist_offset", "0,0,0,0,0,nan", "--warp_back"],
        ["--obs_delay", "2", "--dagger_dir", "d"],
        ["--obs_delay", "2", "--record_all"],
        ["--track_lag_ms=-1"],
        ["--track_lag_ms", "nan"],
        ["--couple_overhead", "--perceived"],  # no shift
        ["--couple_overhead", "--perceived", "--overhead_offset", "0,0,0,0,0,0"],
        ["--couple_overhead", "--perceived", "--overhead_offset", "1,0,0,0.01,0,0"],  # an angle
        ["--couple_overhead", "--overhead_offset", "0,0,0,0.01,0,0"],  # no perceived state
        ["--couple_overhead", "--perceived", "--overhead_offset", "0,0,0,0.01,0,0", "--warp_back"],
        [
            "--couple_overhead",
            "--perceived",
            "--overhead_offset",
            "0,0,0,0.01,0,0",
            "--classifier",
            "c",
        ],
        ["--native_view"],  # nothing moved
        ["--native_view", "--warp_back", "--overhead_offset", "1,0,0,0,0,0"],
        ["--camera_spread", "1", "--warp_back", "--overhead_offset", "1,0,0,0,0,0"],
        ["--camera_spread=-1"],
        ["--camera_spread", "nan"],
        ["--camera_spread", "1", "--frame_jitter"],
        ["--couple_overhead", "--perceived", "--overhead_offset", "0,0,0,0.01,0,0"]
        + ["--camera_spread", "1"],
        ["--desk_drop=-0.01"],
        ["--desk_drop", "nan"],
        ["--desk_row"],  # a level desk
    ],
)
def test_bad_combinations_are_refused(flags):
    with pytest.raises(ValueError):
        stress_from_args(parse(flags))


def test_the_heap_client_reports_a_bad_stress_flag_as_a_usage_failure(capsys):
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / "mj_eval_heap.py"
    spec = importlib.util.spec_from_file_location("mj_eval_heap_stress", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    with pytest.raises(SystemExit):
        mod.parse_args(["--heap_k", "5", "--warp_back"])
    assert 'EVAL_FAIL {"reason": "usage"' in capsys.readouterr().out


def test_the_ms7k_knobs_are_recorded_only_when_on():
    flags = ["--track_lag_ms", "33", "--overhead_offset", "0,0,0,0.01,-0.02,0.005"]
    s = stress_from_args(parse([*flags, "--couple_overhead", "--perceived"]))
    assert s.block() == {
        "overhead_offset": [0.0, 0.0, 0.0, 0.01, -0.02, 0.005],
        "track_lag_ms": 33.0,
        "couple_overhead": True,
    }
    # A camera moved by +d but believed nominal reports a world point p at p - d.
    assert s.perceived_shift() == (-0.01, 0.02, -0.005)
    uncoupled = stress_from_args(parse(flags))
    assert "couple_overhead" not in uncoupled.block()
    assert uncoupled.perceived_shift() == Stress().perceived_shift() == (0.0, 0.0, 0.0)


def test_the_rig_view_knobs_are_recorded_only_when_on():
    s = stress_from_args(parse(["--native_view", "--overhead_fov_delta=-18", "--camera_spread=2"]))
    assert s.block() == {"overhead_fov_delta": -18.0, "native_view": True, "camera_spread": 2.0}
    assert s.overhead_camera_on() and s.wrist_camera_on()
    assert not Stress().overhead_camera_on() and not Stress().wrist_camera_on()


def test_the_desk_knobs_are_recorded_only_when_on():
    assert stress_from_args(parse(["--desk_drop=0.04"])).block() == {"desk_drop": 0.04}
    s = stress_from_args(parse(["--desk_drop", "0.04", "--desk_row"]))
    assert s.block() == {"desk_drop": 0.04, "desk_row": True}


def test_the_spread_scales_with_the_knob_and_draws_nothing_when_off():
    rng = random.Random(0)
    state = rng.getstate()
    assert Stress().draw_spread(rng) == ((0.0,) * 6, (0.0,) * 6) and rng.getstate() == state
    draws = [Stress(camera_spread=2.0).draw_spread(rng) for _ in range(500)]
    for camera, shift in enumerate((SPREAD_OVERHEAD_M, SPREAD_WRIST_M)):
        top = np.abs([d[camera] for d in draws]).max(axis=0)
        half = 2.0 * np.array([SPREAD_DEG] * 3 + [shift] * 3)
        assert (top <= half).all() and (top > 0.95 * half).all()


def _textured():
    return np.random.default_rng(0).integers(0, 256, (224, 224, 3), dtype=np.uint8)


def test_degrade_with_the_knobs_off_is_the_same_object():
    img = np.zeros((224, 224, 3), np.uint8)
    assert degrade(img, Stress()) is img


def test_one_stop_up_brightens_mid_grey_to_about_175():
    out = degrade(np.full((8, 8, 3), 128, np.uint8), Stress(exposure_stops=1.0))
    assert 170 <= int(out[0, 0, 0]) <= 180


def test_jpeg_and_blur_change_a_textured_frame_a_little():
    img = _textured()
    for s in (Stress(jpeg_quality=85), Stress(blur_sigma=1.0)):
        out = degrade(img, s)
        assert out.shape == img.shape and out.dtype == np.uint8
        assert 0 < np.abs(out.astype(int) - img).mean() < 80


def test_blur_sigma_scales_with_the_frame_width():
    big = np.kron(_textured(), np.ones((2, 2, 1), np.uint8))
    small = degrade(_textured(), Stress(blur_sigma=1.0)).astype(int)
    out = degrade(big, Stress(blur_sigma=1.0)).astype(int)
    # sigma 2 at 448 px is the same blur as sigma 1 at 224 px, up to resampling
    assert np.abs(out[::2, ::2] - small).mean() < 12
