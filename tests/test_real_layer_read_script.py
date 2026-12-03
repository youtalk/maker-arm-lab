"""``scripts/real_layer_read.py``: the revised A/B rule of ``docs/ms5-foundations.md`` section
7.15 on the motion reads of five sets, and its one token line on every exit path."""

import json
import os
import subprocess
import sys

import pytest

from helpers import ROOT, load_script

SCRIPT = ROOT / "scripts" / "real_layer_read.py"
script = load_script(SCRIPT)
TARGETS = {
    "targets": {"slow_pulse": 0.0045, "stop_sway": 0.001},
    "bars": {"yield_free_max_mm": 0.5, "yield_push_min_mm": 2.0},
}
SLOT = 1800.0
"""s: the start of a set after the one before it."""


def _metric(joints=None, tip=None):
    return {"joints": joints, "tip": tip, "count": 1, "excluded": 0}


def a_set(slot, *, tracking=1.8, stop=0.4, pulse=0.004, slow=0.004, residual=0.12, free=0.0,
          push=16.0, labels=("slow_j4_v005.npz", "tr_j1_out_0.npz"), clock="unix"):  # fmt: skip
    """The motion read of one set that starts ``slot`` sets into the session: run A, then
    run B with one slow sweep of j4 whose swept joint tracks within ``slow`` rad. Every run
    has its own clock from 0 s, as a session log has, and a unix offset."""
    t0 = 1.7e9 + slot * SLOT
    sweep = {"slow_pulse": _metric([None, None, None, pulse, None, None]),
             "tracking_rms": _metric([0.0, 0.0, 0.0, slow, 0.0, 0.0], 1.0)}  # fmt: skip
    return {
        "schema": "maker-arm-lab/motion-read/4",
        "metrics": {
            "tracking_rms": _metric([0.001] * 6, tracking),
            "stop_sway": _metric([0.0007] * 6, stop),
            "slow_pulse": _metric([None, None, None, pulse, None, None]),
            "free_residual_rms": _metric([residual] * 6),
            "yield_free_mm": _metric([0.0] * 6, free),
            "yield_push_mm": _metric([0.0] * 6, push),
        },
        "segments": [
            {"kind": "traj", "label": labels[1], "log": 0, "start_t": 14.0, "end_t": 214.0,
             "reads": {"tracking_rms": _metric([0.001] * 6, 1.0)}},
            {"kind": "traj", "label": labels[0], "log": 1, "start_t": 14.0, "end_t": 214.0,
             "reads": sweep},
        ],
        "unix_offset_s": [t0 - 14.0, t0 + 886.0] if clock == "unix" else [None, None],
    }  # fmt: skip


def read(
    tmp_path, capsys, reference, layer, aim="slow_tracking", targets=TARGETS, others=(), more=()
):
    files = []
    for k, data in enumerate([*reference, *layer, *others]):
        files.append(tmp_path / f"set{k}.json")
        files[-1].write_text(json.dumps(data))
    (tmp_path / "targets.json").write_text(json.dumps(targets))
    out = tmp_path / "verdict.json"
    out.unlink(missing_ok=True)
    more = [*more, *(["--session", *map(str, files[5:])] if others else [])]
    code = script.main(["--reference", *map(str, files[:3]), "--layer", *map(str, files[3:5]),
                        "--aim", aim, "--targets", str(tmp_path / "targets.json"),
                        "--out", str(out), *more])  # fmt: skip
    token = capsys.readouterr().out.strip()
    body = json.loads(out.read_text()) if out.exists() else None
    return code, token, body


def reference(**changes):
    return [a_set(slot, **changes) for slot in (0, 2, 4)]


def layer(**changes):
    return [a_set(slot, **changes) for slot in (1, 3)]


def failed(token):
    return json.loads(token.split(" ", 1)[1])["failed"]


def test_a_layer_that_is_better_on_its_aim_and_harms_nothing_is_adopted(tmp_path, capsys):
    code, token, body = read(tmp_path, capsys, reference(), layer(slow=0.003))
    assert code == 0 and token.startswith("LAYER_READ_OK ") and body["adopted"] is True
    m = body["metrics"]["slow_tracking"]
    assert m["reference"] == pytest.approx(0.004) and m["layer"] == pytest.approx(0.003)
    assert m["tolerance"] == pytest.approx(0.13 * 0.004) and m["outcome"] == "better"
    assert body["session"]["order"] == list(script.ORDER)
    assert body["session"]["largest_pause_s"] == pytest.approx(700.0)


def test_the_aim_needs_more_than_the_tolerance(tmp_path, capsys):
    """A gain of 10 % is inside the 13 % of ``slow_tracking``: the same, so not adopted."""
    _, token, body = read(tmp_path, capsys, reference(), layer(slow=0.0036))
    assert body["adopted"] is False and failed(token) == ["aim:slow_tracking"]
    assert body["metrics"]["slow_tracking"]["outcome"] == "same"


def test_the_tolerance_is_the_range_of_the_reference_when_that_is_larger(tmp_path, capsys):
    ref = [a_set(0, slow=0.0030), a_set(2, slow=0.0040), a_set(4, slow=0.0050)]
    _, _, body = read(tmp_path, capsys, ref, layer(slow=0.0025))
    m = body["metrics"]["slow_tracking"]
    assert m["tolerance"] == pytest.approx(0.002) and m["outcome"] == "same"


def test_a_guard_that_is_worse_and_a_missed_target_fail(tmp_path, capsys):
    """The stop sway rises by 25 % (the floor is 10 %); the pulse of 0.0046 and 0.0045 rad
    is the same as the reference but its mean is over the target."""
    lay = [a_set(1, slow=0.003, stop=0.5, pulse=0.0046), a_set(3, slow=0.003, stop=0.5,
                                                              pulse=0.0045)]  # fmt: skip
    _, token, body = read(tmp_path, capsys, reference(), lay)
    assert failed(token) == ["guard:stop_sway", "target:slow_pulse"]
    assert body["metrics"]["slow_pulse"]["outcome"] == "same"


def test_one_sweep_over_the_target_does_not_fail_when_the_mean_meets_it(tmp_path, capsys):
    lay = [a_set(1, slow=0.003, pulse=0.0046), a_set(3, slow=0.003, pulse=0.0040)]
    assert read(tmp_path, capsys, reference(), lay)[2]["adopted"] is True


def test_the_bars_hold_in_every_set_and_a_missing_value_fails(tmp_path, capsys):
    lay = [a_set(1, slow=0.003, push=1.5), a_set(3, slow=0.003, free=0.6)]
    assert failed(read(tmp_path, capsys, reference(), lay)[1]) == [
        "free_yield:yield_free_mm",
        "push_yield:yield_push_mm",
    ]
    lay = layer(slow=0.003)
    lay[0]["metrics"]["tracking_rms"]["tip"] = None
    _, token, body = read(tmp_path, capsys, reference(), lay)
    assert failed(token) == ["guard:tracking_rms"]
    assert [c["reason"] for c in body["checks"] if not c["pass"]] == ["missing"]


def test_a_session_with_no_push_leaves_the_push_bar_out(tmp_path, capsys):
    lay = layer(slow=0.003, push=0.0)
    assert failed(read(tmp_path, capsys, reference(), lay)[1]) == ["push_yield:yield_push_mm"]
    _, _, body = read(tmp_path, capsys, reference(), lay, more=["--no_push"])
    assert body["adopted"] is True and body["push"] == "not read"
    assert "push_yield" not in {c["check"] for c in body["checks"]}


def test_the_residual_aim_reads_the_rms_over_the_joints(tmp_path, capsys):
    _, _, body = read(tmp_path, capsys, reference(), layer(residual=0.10), "free_residual_rms")
    assert body["adopted"] is True and body["metrics"]["free_residual_rms"]["outcome"] == "better"


def test_a_session_out_of_order_or_with_a_long_pause_is_refused(tmp_path, capsys):
    short_form = [a_set(0), a_set(1), a_set(3)], [a_set(2), a_set(4)]
    code, token, body = read(tmp_path, capsys, *short_form)
    assert code == 1 and body is None and "LAYER_READ_FAIL" in token and "order" in token
    late = [a_set(0), a_set(2), a_set(8)], layer()
    assert "pause" in read(tmp_path, capsys, *late)[1]
    assert (
        "labels" in read(tmp_path, capsys, reference(), layer(labels=("slow_j4_v005.npz", "x")))[1]
    )
    assert "unix" in read(tmp_path, capsys, reference(), layer(clock="sdk"))[1]


def test_the_sets_of_a_second_layer_count_for_the_pause_only(tmp_path, capsys):
    """Seven sets, reference, layer, other, reference, layer, other, reference: without the
    other sets the session has a pause of over an hour."""
    ref = [a_set(0), a_set(6), a_set(12)]
    lay = [a_set(2, slow=0.003), a_set(8, slow=0.003)]
    others = [a_set(4, slow=0.001), a_set(10, slow=0.001)]
    assert "pause" in read(tmp_path, capsys, ref, lay)[1]
    code, _, body = read(tmp_path, capsys, ref, lay, others=others)
    assert code == 0 and body["adopted"] is True
    assert body["session"]["order"] == list(script.ORDER)
    assert body["metrics"]["slow_tracking"]["layer"] == pytest.approx(0.003)


def test_the_script_never_overwrites_and_keeps_its_token_on_a_usage_error(tmp_path, capsys):
    assert read(tmp_path, capsys, reference(), layer(slow=0.003))[0] == 0
    files = [str(tmp_path / f"set{k}.json") for k in range(5)]
    argv = ["--reference", *files[:3], "--layer", *files[3:], "--aim", "slow_tracking",
            "--targets", str(tmp_path / "targets.json"), "--out", str(tmp_path / "verdict.json")]  # fmt: skip
    assert script.main(argv) == 1
    assert json.loads(capsys.readouterr().out.strip().split(" ", 1)[1])["reason"] == "exists"
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "AMENT_PREFIX_PATH")}
    usage = subprocess.run(
        [sys.executable, str(SCRIPT), "--aim", "tracking_rms"], capture_output=True, text=True,
        env=env, timeout=120, check=False,
    )  # fmt: skip
    assert usage.returncode == 2 and usage.stdout.startswith("LAYER_READ_FAIL ")
