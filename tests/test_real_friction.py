"""``real.friction`` and ``scripts/real_friction_fit.py``: the low-speed term of the friction
law from slow sweeps, on synthetic session logs."""

import json
import os
import subprocess
import sys

import h5py
import numpy as np
import pytest

from helpers import ROOT, load_script
from maker_arm_lab.core import dynamics_model
from maker_arm_lab.real import friction
from test_real_ripple import write_log

SCRIPT = ROOT / "scripts" / "real_friction_fit.py"
script = load_script(SCRIPT)
IDENT = [0.07, 0.3, 0.05, 0.07, 0.02]
"""An identified tuple: ``static`` at ``coulomb``, so the law has no low-speed term."""
TRUTH = [0.07, 0.3, 0.05, 0.22, 0.15]
SPEEDS = (0.05, 0.15, 0.25)


def sweeps(tmp_path, joint, truth=TRUTH, name="b.h5"):
    return write_log(
        tmp_path / name,
        [(joint, v) for v in SPEEDS],
        noise=0.02,
        friction=lambda _, speed: float(friction.law(speed, truth)),
    )


def test_the_law_is_the_sdk_s():
    law = [IDENT, TRUTH, [0.1, 0.0, 0.02, 0.3, 0.4], IDENT, TRUTH, IDENT]
    sdk = dynamics_model.dynamics(dynamics_model.urdf_bodies(), law)
    for v in (-0.4, -0.03, 0.0, 0.01, 0.12, 1.5):
        ours = [float(friction.law(v, f)) for f in law]
        assert sdk.friction([v] * 6) == pytest.approx(ours, abs=1e-12)


def test_the_fit_recovers_the_friction_at_the_swept_speeds(tmp_path):
    """Joint 2 is swept, so the other joints keep their tuples."""
    fitted, report = friction.fit([sweeps(tmp_path, 1)], [IDENT] * 6)
    assert set(report) == {"j2"} and fitted[0] == IDENT and fitted[1][:3] == IDENT[:3]
    j2 = report["j2"]
    truth = friction.law(SPEEDS, TRUTH)
    assert j2["speed"] == pytest.approx(SPEEDS, rel=0.02)
    assert j2["seen"] == pytest.approx(truth, abs=3e-3)
    assert j2["law_after"] == pytest.approx(truth, abs=6e-3)
    assert max(abs(np.subtract(j2["law_before"], truth))) > 0.04
    assert fitted[1][3] == pytest.approx(TRUTH[3], abs=0.02)


def test_the_fit_reads_the_torque_less_the_ripple_feed_forward(tmp_path):
    """A feed-forward with a mean along the motion is not friction."""
    log = sweeps(tmp_path, 1)
    with h5py.File(log, "r+") as f:
        way = np.sign(np.gradient(f["trk/q_r"][:, 1]))
        rip = np.zeros((way.size, 6))
        rip[:, 1] = 0.08 * way
        f["tau"][:, 1] += rip[:, 1]
        f["trk"].create_dataset("tau_rip", data=rip)
    _, report = friction.fit([log], [IDENT] * 6)
    assert report["j2"]["seen"] == pytest.approx(friction.law(SPEEDS, TRUTH), abs=3e-3)


def test_the_term_only_adds_and_has_a_bound(tmp_path):
    under = sweeps(tmp_path, 3, [0.02, 0.0, 0.05, 0.02, 0.02], "under.h5")
    assert friction.fit([under], [IDENT] * 6)[0][3][3] == IDENT[0]
    over = sweeps(tmp_path, 3, [0.07, 0.3, 0.05, 0.9, 0.5], "over.h5")
    assert friction.fit([over], [IDENT] * 6)[0][3][3] == pytest.approx(
        IDENT[0] + friction.STATIC_EXTRA_MAX
    )


def test_logs_without_a_slow_sweep_and_a_short_tuple_are_refused(tmp_path):
    log = sweeps(tmp_path, 1)
    with pytest.raises(ValueError, match="six"):
        friction.fit([log], [IDENT[:3]] * 6)
    with pytest.raises(ValueError, match="no slow sweep"):
        friction.fit([], [IDENT] * 6)


def test_the_script_writes_the_dynamics_file_with_the_fit(tmp_path, capsys):
    log = sweeps(tmp_path, 1)
    dynamics = tmp_path / "dynamics.json"
    dynamics.write_text(
        json.dumps({"links": [], "friction": [IDENT] * 6, "provenance": {"source": "ident"}})
    )
    out = tmp_path / "friction.json"
    argv = ["--logs", str(log), "--dynamics", str(dynamics), "--out", str(out)]
    assert script.main(argv) == 0
    token = capsys.readouterr().out.strip()
    assert token.startswith("FRICTION_FIT_OK ") and set(json.loads(token[16:])["joints"]) == {"j2"}
    made = json.loads(out.read_text())
    assert made["links"] == [] and made["friction"][0] == IDENT
    assert made["friction"][1][3] == pytest.approx(TRUTH[3], abs=0.02)
    assert made["provenance"]["source"] == "ident"
    assert made["provenance"]["low_speed_friction"]["logs"] == [str(log)]
    assert script.main(argv) == 1  # the output exists
    assert json.loads(capsys.readouterr().out.strip().split(" ", 1)[1])["reason"] == "exists"
    out.unlink()
    assert script.main([*argv[:3], str(tmp_path / "none.json"), *argv[4:]]) == 1
    assert json.loads(capsys.readouterr().out.strip().split(" ", 1)[1])["reason"] == "dynamics"
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "AMENT_PREFIX_PATH")}
    usage = subprocess.run(
        [sys.executable, str(SCRIPT)], capture_output=True, text=True, env=env, timeout=120,
        check=False,
    )  # fmt: skip
    assert usage.returncode == 2 and usage.stdout.startswith("FRICTION_FIT_FAIL ")
