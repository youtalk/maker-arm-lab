"""``real.ripple`` and ``scripts/real_ripple_fit.py``: the motors' torque ripple lines from
slow sweeps, on synthetic session logs."""

import json
import os
import subprocess
import sys

import numpy as np
import pytest

from helpers import ROOT, load_script
from maker_arm_lab.real import motion, ripple
from maker_arm_lab.real.telemetry import TelemetryLog

SCRIPT = ROOT / "scripts" / "real_ripple_fit.py"
script = load_script(SCRIPT)
fixed_set = load_script(ROOT / "scripts" / "real_fixed_set.py")
DT = 0.005
POSE = np.asarray(fixed_set.WORK)
TRUTH = {1: [(108.5, 0.20, -0.05), (186.0, 0.0, 0.03)], 3: [(140.0, -0.25, 0.10)]}
"""joint index -> (cycles per joint turn, sin, cos), N m."""


def write_log(path, sweeps, noise=0.0, seed=0, friction=lambda joint, speed: 0.3):
    """A session log of slow sweeps (joint index, speed): the reference is the sweep of the
    fixed set, the arm follows it, and the motor torque is a slope in the angle, a friction
    along the motion (``friction(joint, speed)``, N m) and the joint's ``TRUTH`` lines."""
    rng = np.random.default_rng(seed)
    t0, cols, segs = 0.0, {"t": [], "q": [], "tau": []}, []
    for joint, speed in sweeps:
        offsets = fixed_set.sweep_offsets(speed, DT)
        t = t0 + np.arange(offsets.size) * DT
        q = np.tile(POSE, (offsets.size, 1))
        q[:, joint] += offsets
        tau = rng.normal(0.0, noise, q.shape)
        x = q[:, joint]
        tau[:, joint] += 1.5 * x + friction(joint, speed) * np.sign(np.gradient(x))
        tau[:, joint] += sum(
            s * np.sin(n * x) + c * np.cos(n * x) for n, s, c in TRUTH.get(joint, [])
        )
        for key, value in (("t", t), ("q", q), ("tau", tau)):
            cols[key].append(value)
        segs.append((t[0], t[-1] + DT, "traj", f"slow_j{joint + 1}_v{round(100 * speed):03d}.npz"))
        t0 = t[-1] + DT
    t, q, tau = (np.concatenate(cols[k]) for k in ("t", "q", "tau"))
    n = t.size

    def seven(a):
        return np.concatenate([a, np.zeros((n, 1))], axis=1)

    ticks = {
        "t": t, "tick": np.arange(n), "clamped": np.zeros(n, dtype=bool), "q": seven(q),
        "dq": np.zeros((n, 7)), "tau": seven(tau), "temp": np.full((n, 7), 30.0),
        "fault_bits": np.zeros((n, 7), dtype=np.uint16), "feedback_age": np.zeros((n, 7)),
        "cmd_pos": seven(q), "cmd_vel": np.zeros((n, 7)), "cmd_kp": np.zeros((n, 7)),
        "cmd_kd": np.zeros((n, 7)), "cmd_tau": np.zeros((n, 7)),
    }  # fmt: skip
    tracking = {
        "tick_t": t, "gate": np.ones(n), "r": np.zeros((n, 6)), "offset": np.zeros((n, 6)),
        "q_r": q, "tau_ff": np.zeros((n, 6)),
    }  # fmt: skip
    with TelemetryLog(path, {"lab_revision": "test"}) as log:
        log.append(ticks, tracking, mono_ns=0)
        for seg in segs:
            log.add_segment(*seg)
    return path


def test_the_fit_recovers_the_lines_from_the_slow_legs_only(tmp_path):
    """The 0.25 rad/s sweep of joint 5 is too fast to enter, so joint 5 gets no line."""
    log = write_log(tmp_path / "b.h5", [(1, 0.05), (3, 0.05), (1, 0.15), (4, 0.25)])
    params, report = ripple.fit([log])
    assert params["ripple_lead"] == ripple.LEAD_S and set(report) == {"j2", "j4"}
    for joint, lines in TRUTH.items():
        got = {n: (s, c) for n, s, c in params["ripple"][joint] if n}
        assert set(got) == {n for n, _, _ in lines}  # a line under MIN_AMP is left out
        for n, s, c in lines:
            assert got[n] == pytest.approx((s, c), abs=2e-3)
    assert params["ripple"][4] == [[0.0, 0.0, 0.0]] * 4
    j2 = report["j2"]
    assert j2["legs"] == 3 and j2["rms_after"] < 0.01 * j2["rms_before"]
    assert j2["lines"] == pytest.approx(motion.ripple_lines(1))


def test_a_held_out_log_reports_the_share_the_lines_explain(tmp_path):
    fit_log = write_log(tmp_path / "a.h5", [(1, 0.05)], noise=0.02, seed=1)
    held = write_log(tmp_path / "b.h5", [(1, 0.05)], noise=0.02, seed=2)
    _, report = ripple.fit([fit_log], [held])
    explained = report["j2"]["heldout_explained"]
    assert len(explained) == 3 and min(explained) > 0.95


def test_a_ripple_over_the_cap_and_logs_without_a_slow_sweep_are_refused(tmp_path, monkeypatch):
    fast = write_log(tmp_path / "f.h5", [(1, 0.15)])
    with pytest.raises(ValueError, match="no slow sweep"):
        ripple.fit([fast])
    monkeypatch.setitem(TRUTH, 1, [(108.5, 0.4, 0.0), (186.0, 0.0, 0.2)])
    with pytest.raises(ValueError, match="j2: the line amplitudes sum to 0.600"):
        ripple.fit([write_log(tmp_path / "b.h5", [(1, 0.05)])])


def test_the_script_adds_the_lines_to_the_base_parameters(tmp_path, capsys):
    log = write_log(tmp_path / "b.h5", [(1, 0.05), (3, 0.05)])
    base = tmp_path / "arm1.json"
    base.write_text(json.dumps({"k_o": 10.0, "ripple_lead": 0.0}))
    out = tmp_path / "arm1r.json"
    argv = ["--logs", str(log), "--base", str(base), "--out", str(out)]
    assert script.main(argv) == 0
    token = capsys.readouterr().out.strip()
    assert token.startswith("RIPPLE_FIT_OK ") and set(json.loads(token[14:])["joints"]) == {
        "j2",
        "j4",
    }
    params = json.loads(out.read_text())
    assert params["k_o"] == 10.0 and params["ripple_lead"] == ripple.LEAD_S
    assert params["ripple"][3][0] == pytest.approx([140.0, -0.25, 0.10], abs=2e-3)
    assert script.main(argv) == 1  # the output exists
    assert json.loads(capsys.readouterr().out.strip().split(" ", 1)[1])["reason"] == "exists"
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "AMENT_PREFIX_PATH")}
    usage = subprocess.run(
        [sys.executable, str(SCRIPT)], capture_output=True, text=True, env=env, timeout=120,
        check=False,
    )  # fmt: skip
    assert usage.returncode == 2 and usage.stdout.startswith("RIPPLE_FIT_FAIL ")
