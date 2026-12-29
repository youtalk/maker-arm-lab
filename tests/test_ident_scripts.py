"""MS5 control plan task 7: ``scripts/real_gripper_map.py``, its files and its one
token line on every exit path. (The identification command moved to ``maker-arm-cli ident`` and
the excitation design to ``maker-arm-cli excite`` of maker-arm-rs.)"""

import json
import os
import subprocess
import sys
import time

import pytest

from helpers import ROOT, load_script
from maker_arm_lab.core import profile as core_profile

GRIPPER = ROOT / "scripts" / "real_gripper_map.py"
TOKENS = ("GRIPPER_MAP_OK", "GRIPPER_MAP_FAIL")


def _run(script, args, timeout=300):
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "AMENT_PREFIX_PATH")}
    out = subprocess.run(
        [sys.executable, str(script), *map(str, args)],
        capture_output=True,
        text=True,
        env=env,
        timeout=timeout,
        check=False,
    )
    tokens = [line for line in out.stdout.splitlines() if line.startswith(TOKENS)]
    return out.returncode, tokens, out.stderr


def _payload(token):
    return json.loads(token.split(" ", 1)[1])


def _rig(tmp_path, **fields):
    path = tmp_path / "rig.json"
    path.write_text(json.dumps({"rt": None, **fields}))
    return path


def test_the_script_prints_one_fail_line_on_a_usage_error():
    code, tokens, _ = _run(GRIPPER, ["--no_such_flag"])
    assert code == 2 and len(tokens) == 1 and tokens[0].startswith("GRIPPER_MAP_FAIL")
    assert _payload(tokens[0])["reason"] == "usage"


def _gripper_run(tmp_path, answer, extra=(), rig_out="rig_out.json", **rig_fields):
    """Run the gripper map script on the simulator; ``answer(angle_rad, n_asked)`` is the text
    typed for each prompt, written once the prompt has printed."""
    import re

    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "AMENT_PREFIX_PATH")}
    args = ["--rig", _rig(tmp_path, **rig_fields), "--angles", 4, "--interface", "sim"]
    args += ["--rig_out", tmp_path / rig_out, "--release", "now", *extra]
    proc = subprocess.Popen(
        [sys.executable, str(GRIPPER), *map(str, args)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    asked, angle, err = 0, None, []
    try:
        proc.stdin.write("1000\n")  # typed ahead of the first question: dropped
        proc.stdin.flush()
        while True:
            line = proc.stderr.readline()
            if not line:
                break
            err.append(line)
            found = re.search(r"angle (-?\d+\.\d+) rad", line)
            if found:
                angle = float(found.group(1))
            if "then Enter" in line:
                asked += 1
                proc.stdin.write(answer(angle, asked) + "\n")
                proc.stdin.flush()
        proc.wait(timeout=60)
    finally:
        if proc.poll() is None:
            proc.kill()
    tokens = [x for x in proc.stdout.read().splitlines() if x.startswith(TOKENS)]
    return proc.returncode, tokens, "".join(err), asked


def test_the_gripper_map_script_fits_the_caliper_line_and_writes_the_rig(tmp_path):
    a, b = -0.050667, -0.001733  # m per rad, m: the map measured on the arm, 83 mm at q_lo

    def caliper(angle, n):
        return {2: "abc", 3: "5000"}.get(n) or f"{1000.0 * (a * angle + b):.3f}"

    code, tokens, err, asked = _gripper_run(tmp_path, caliper, calibration=None)
    assert code == 0 and len(tokens) == 1 and tokens[0].startswith("GRIPPER_MAP_OK"), err
    assert asked == 6  # four angles, "abc" and a typo past the maximum ask again
    out = _payload(tokens[0])
    assert out["a"] == pytest.approx(a, rel=1e-3) and out["b"] == pytest.approx(b, rel=1e-3)
    assert out["rms_mm"] < 0.01
    q_open = core_profile.gripper_open_limit(core_profile.load_profile())
    assert out["full_gap_mm"] == pytest.approx(1000.0 * (a * q_open + b), rel=1e-3)
    written = json.loads((tmp_path / "rig_out.json").read_text())
    assert written["gripper_map"] == pytest.approx([out["a"], out["b"]])
    assert json.loads((tmp_path / "rig.json").read_text()).get("gripper_map") is None


def test_the_gripper_map_script_never_overwrites_a_rig(tmp_path):
    (tmp_path / "rig_out.json").write_text("{}")
    code, tokens, err, asked = _gripper_run(tmp_path, lambda angle, n: "50")
    assert code == 1 and len(tokens) == 1 and tokens[0].startswith("GRIPPER_MAP_FAIL"), err
    assert _payload(tokens[0])["reason"] == "rig_out_exists" and asked == 0
    assert (tmp_path / "rig_out.json").read_text() == "{}"


def test_the_gripper_map_script_fails_on_a_line_that_does_not_open(tmp_path):
    code, tokens, err, _ = _gripper_run(tmp_path, lambda angle, n: "50")  # a flat line
    assert code == 1 and len(tokens) == 1 and tokens[0].startswith("GRIPPER_MAP_FAIL"), err
    assert _payload(tokens[0])["reason"] == "fit"
    assert not (tmp_path / "rig_out.json").exists()


def test_the_gripper_map_script_ends_with_the_input_holding_the_arm(tmp_path):
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "AMENT_PREFIX_PATH")}
    args = ["--rig", _rig(tmp_path), "--angles", 3, "--interface", "sim"]
    args += ["--rig_out", tmp_path / "o.json"]
    out = subprocess.run(
        [sys.executable, str(GRIPPER), *map(str, args)],
        capture_output=True, text=True, env=env, input="", timeout=120, check=False,
    )  # fmt: skip
    tokens = [x for x in out.stdout.splitlines() if x.startswith(TOKENS)]
    assert out.returncode == 1 and len(tokens) == 1, out.stderr
    assert _payload(tokens[0])["reason"] == "end_of_input"


def test_the_gripper_map_script_refuses_a_real_interface_before_connect(tmp_path):
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "AMENT_PREFIX_PATH")}
    args = ["--rig", _rig(tmp_path), "--angles", 3, "--interface", "vcan0"]
    args += ["--rig_out", tmp_path / "o.json", "--release", "now"]
    out = subprocess.run(
        [sys.executable, str(GRIPPER), *map(str, args)],
        capture_output=True, text=True, env=env, input="", timeout=120, check=False,
    )  # fmt: skip
    tokens = [x for x in out.stdout.splitlines() if x.startswith(TOKENS)]
    assert out.returncode == 1 and len(tokens) == 1, out.stderr
    payload = _payload(tokens[0])
    assert payload["reason"] == "joint_frame" and "motor frame" in payload["detail"]
    assert not (tmp_path / "o.json").exists()


def test_the_gripper_map_script_runs_the_scaled_error_clamp(tmp_path, monkeypatch):
    gripper = load_script(GRIPPER)
    rig = _rig(tmp_path, caps={"kp": [0.5] * 7})
    args = gripper.build_parser().parse_args(
        ["--rig", str(rig), "--angles", "3", "--interface", "sim", "--rig_out", "x.json"]
    )
    assert gripper.prepare(args)["params"]["e_max"] == pytest.approx([0.06] * 6)


def test_sigterm_at_a_gripper_question_holds_the_arm_and_prints_one_token(tmp_path):
    import signal

    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "AMENT_PREFIX_PATH")}
    args = ["--rig", _rig(tmp_path), "--angles", 3, "--interface", "sim"]
    args += ["--rig_out", tmp_path / "o.json"]
    proc = subprocess.Popen(
        [sys.executable, str(GRIPPER), *map(str, args)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    try:
        err = []
        while True:
            line = proc.stderr.readline()
            assert line, "".join(err)
            err.append(line)
            if "then Enter" in line:
                break
        proc.send_signal(signal.SIGTERM)
        line = proc.stdout.readline()
        assert line.startswith("GRIPPER_MAP_FAIL"), "".join(err)
        assert _payload(line)["reason"] == "interrupted" and "SIGTERM" in _payload(line)["detail"]
        time.sleep(0.3)
        assert proc.poll() is None  # the arm holds until the operator types RELEASE
        proc.stdin.write("RELEASE\n")
        proc.stdin.flush()
        assert proc.wait(timeout=30) == 1
    finally:
        if proc.poll() is None:
            proc.kill()
    assert [x for x in proc.stdout.read().splitlines() if x.startswith(TOKENS)] == []
