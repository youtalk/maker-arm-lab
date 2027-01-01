"""A run through the serve daemon as a session log: ``real.daemon_log`` and
``scripts/real_daemon_log.py``, with its one token line on every exit path."""

import json
import os
import subprocess
import sys

import h5py
import numpy as np
import pytest

from helpers import ROOT
from maker_arm_lab.real import daemon_log, motion

SCRIPT = ROOT / "scripts" / "real_daemon_log.py"
TOKENS = ("DLOG_OK", "DLOG_FAIL")
PERIOD = 0.0056  # the real loop's mean tick, not the nominal 5 ms
UNIX0 = 1_800_000_000.0  # unix seconds at the daemon's t = 0


def _write(tmp_path, ticks=600, cut_tail=False, dropped=0, name="run", gap_at=None, loop=None):
    """A telemetry file of ``ticks`` loop ticks (two per drain) and its marks: a traj over
    1.0 to 2.0 s named ``exc_00`` and a hold over 2.0 to 3.0 s. ``loop(k, t)`` gives more keys
    for the end of loop row ``k``."""
    lines = [
        json.dumps(
            {
                "k": "header",
                "version": 1,
                "maker_arm_cli": "0.1.0",
                "interface": "can0",
                "digest": "00ab",
                "profile": {"control_rate_hz": 200.0, "joints": []},
                "params": {"k_o": 10.0},
                "dynamics_path": "/x/dynamics_urdf.json",
                "dynamics_provenance": {"source": "urdf"},
                "residual_path": None,
                "rt": False,
            }
        ),
        json.dumps({"k": "m", "mode": "holding", "unix_ns": int(UNIX0 * 1e9)}),
    ]
    t = 0.0
    for k in range(ticks):
        t += PERIOD * (4.0 if k == gap_at else 1.0)
        seven = [0.01 * j + 0.001 * k for j in range(7)]
        lines.append(
            json.dumps(
                {
                    "k": "l",
                    "t": t,
                    "tick": k + 1,
                    "clamped": k == 5,
                    "q": seven,
                    "dq": seven,
                    "tau": seven,
                    "temp": [30.0] * 7,
                    "fault_bits": [0, 0, 0x80000002, 0, 0, 0, 0],
                    "feedback_age": [None] + [0.001] * 6,
                    "cmd_pos": seven[:6],
                    "cmd_vel": seven,
                    "cmd_kp": [30.0] * 7,
                    "cmd_kd": [2.0] * 7,
                    "cmd_tau": seven,
                    **(loop(k, t) if loop else {}),
                }
            )
        )
        if k >= 20:  # the tracking controller starts later than the loop
            lines.append(
                json.dumps(
                    {
                        "k": "t",
                        "tick_t": t,
                        "gate": 1.0,
                        "r": [0.1] * 6,
                        "offset": [0.0] * 6,
                        "q_r": seven[:6],
                        "tau_ff": [0.0] * 6,
                        "tau_dob": [0.0] * 6,
                        "tau_res": [0.0] * 6,
                        "tau_rip": [0.02] * 6,
                        "residual_skips": 0,
                    }
                )
            )
        if k % 2 == 1:
            late = 0.004 if k % 50 == 1 else 0.012  # the pair is written after its drain
            lines.append(
                json.dumps(
                    {
                        "k": "d",
                        "unix_ns": int((UNIX0 + t + late) * 1e9),
                        "t": t,
                        "dropped_loop": dropped if k == 101 else 0,
                        "dropped_trk": 0,
                    }
                )
            )
    text = "\n".join(lines) + "\n"
    if cut_tail:
        text += '{"k": "l", "t": 9.9, "tick"'
    telemetry = tmp_path / f"{name}.jsonl"
    telemetry.write_text(text)
    offset = UNIX0 + 0.004
    marks = {
        "schema": "maker-arm-lab/daemon-marks/1",
        "plan": "plans/x/plan.json",
        "interface": "can0",
        "segments": [
            {
                "kind": "traj",
                "label": "exc_00",
                "start_unix_ns": int((offset + 1.0) * 1e9),
                "end_unix_ns": int((offset + 2.0) * 1e9),
            },
            {
                "kind": "hold",
                "label": "",
                "start_unix_ns": int((offset + 2.0) * 1e9),
                "end_unix_ns": int((offset + 3.0) * 1e9),
            },
        ],
        "records": {"push": "5 N"},
        "cut": None,
    }
    marks_path = tmp_path / f"{name}.marks.json"
    marks_path.write_text(json.dumps(marks))
    return telemetry, marks_path


def test_the_log_holds_every_tick_and_the_segments_on_the_daemon_clock(tmp_path):
    telemetry, marks = _write(tmp_path, dropped=3)
    out = tmp_path / "s.h5"
    summary = daemon_log.convert(telemetry, marks, out, attrs={"lab_revision": "test"})
    assert summary["ticks"] == 600 and summary["trk"] == 580 and summary["segments"] == 2
    assert summary["dropped"] == 3 and summary["cut"] is None
    assert summary["clock_spread_s"] == pytest.approx(0.008, abs=1e-4)
    with h5py.File(out) as f:
        assert f["t"].shape == (600,) and f["q"].shape == (600, 7)
        assert f["trk/tick_t"].shape == (580,) and f["trk/tau_rip"].shape == (580, 6)
        # A null and a released gripper's missing command are NaN; the fault word fits uint16.
        assert np.isnan(f["feedback_age"][0, 0]) and np.isnan(f["cmd_pos"][0, 6])
        assert f["fault_bits"][0, 2] == 2 and bool(f["clamped"][5]) and not bool(f["clamped"][6])
        seg = f["segments"][:]
        assert [s["kind"].decode() for s in seg] == ["traj", "hold"]
        assert seg[0]["label"].decode() == "exc_00"
        assert seg[0]["start_t"] == pytest.approx(1.0, abs=1e-3)
        assert seg[1]["end_t"] == pytest.approx(3.0, abs=1e-3)
        assert f.attrs["clock"] == "unix" and f.attrs["source"] == "daemon"
        assert f.attrs["lab_revision"] == "test" and f.attrs["dynamics"] == "urdf"
        assert json.loads(f.attrs["tracking_params"]) == {"k_o": 10.0}
        assert json.loads(f.attrs["records"]) == {"push": "5 N"}
        assert f["clock_pairs"].shape[0] == 3  # one pair per 200 ticks


def test_the_times_of_a_tick_and_of_each_reply_are_logged(tmp_path):
    def times(k, t):
        return {
            "late": None if k == 0 else 1e-6 * k,
            "work": 0.0031,
            "reply": [0.0004] * 6 + [None],
            # Seconds since the first reply, to the microsecond (``serve --stamps``).
            "reply_hw": [None] + [1000.0 + t] * 6,
        }

    telemetry, marks = _write(tmp_path, loop=times)
    daemon_log.convert(telemetry, marks, tmp_path / "s.h5")
    with h5py.File(tmp_path / "s.h5") as f:
        assert f["late"].shape == f["work"].shape == (600,)
        assert np.isnan(f["late"][0]) and f["late"][599] == pytest.approx(599e-6)
        assert f["work"][7] == 0.0031
        assert f["reply"].shape == (600, 7)
        assert f["reply"][3, 5] == 0.0004 and np.isnan(f["reply"][3, 6])
        assert np.isnan(f["reply_hw"][9, 0]) and f["reply_hw"][9, 1] == 1000.0 + f["t"][9]


def test_the_motion_read_loads_a_converted_log(tmp_path):
    telemetry, marks = _write(tmp_path)
    out = tmp_path / "s.h5"
    daemon_log.convert(telemetry, marks, out)
    log = motion.load_log(out)
    assert log.tracked.sum() == 580 and log.raw_segments[1][2] == "hold"
    assert np.isfinite(log.q_r[log.tracked]).all()


def test_a_line_the_exit_cut_is_dropped_and_a_bad_line_is_named(tmp_path):
    telemetry, marks = _write(tmp_path, cut_tail=True)
    assert daemon_log.convert(telemetry, marks, tmp_path / "s.h5")["ticks"] == 600
    lines = telemetry.read_text().splitlines()
    lines[10] = "{not json"
    telemetry.write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError, match="line 11"):
        daemon_log.convert(telemetry, marks, tmp_path / "t.h5")


def test_rows_after_the_last_drain_are_kept(tmp_path):
    telemetry, marks = _write(tmp_path, ticks=601)  # an odd count: the last tick has no drain
    assert daemon_log.convert(telemetry, marks, tmp_path / "s.h5")["ticks"] == 601


def test_a_long_step_counts_as_a_late_tick(tmp_path):
    telemetry, marks = _write(tmp_path, gap_at=300)
    summary = daemon_log.convert(telemetry, marks, tmp_path / "s.h5")
    assert summary["late_ticks"] == 1
    assert summary["max_interval_s"] == pytest.approx(4 * PERIOD)


def test_marks_of_another_run_and_an_existing_log_are_refused(tmp_path):
    telemetry, marks = _write(tmp_path)
    other = json.loads(marks.read_text())
    for seg in other["segments"]:
        seg["start_unix_ns"] += int(600e9)
        seg["end_unix_ns"] += int(600e9)
    wrong = tmp_path / "wrong.marks.json"
    wrong.write_text(json.dumps(other))
    with pytest.raises(ValueError, match="not this telemetry"):
        daemon_log.convert(telemetry, wrong, tmp_path / "s.h5")
    out = tmp_path / "kept.h5"
    out.write_text("kept")
    with pytest.raises(FileExistsError):
        daemon_log.convert(telemetry, marks, out)
    assert out.read_text() == "kept"


def _run(args):
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "AMENT_PREFIX_PATH")}
    out = subprocess.run(
        [sys.executable, str(SCRIPT), *map(str, args)],
        capture_output=True, text=True, env=env, timeout=120, check=False,
    )  # fmt: skip
    tokens = [line for line in out.stdout.splitlines() if line.startswith(TOKENS)]
    return out.returncode, tokens


def test_the_script_prints_one_token_on_every_exit_path(tmp_path):
    telemetry, marks = _write(tmp_path)
    out = tmp_path / "s.h5"
    code, tokens = _run(["--telemetry", telemetry, "--marks", marks, "--out", out])
    assert code == 0 and len(tokens) == 1 and tokens[0].startswith("DLOG_OK ")
    body = json.loads(tokens[0].split(" ", 1)[1])
    assert body["ticks"] == 600 and body["segments"] == 2
    with h5py.File(out) as f:
        assert f.attrs["lab_revision"]
    code, tokens = _run(["--telemetry", telemetry, "--marks", marks, "--out", out])
    assert code == 1 and len(tokens) == 1
    assert json.loads(tokens[0].split(" ", 1)[1])["reason"] == "log_exists"
    code, tokens = _run(["--telemetry", tmp_path / "none.jsonl", "--marks", marks, "--out", out])
    assert code == 1 and json.loads(tokens[0].split(" ", 1)[1])["reason"] == "input"
    code, tokens = _run(["--marks", marks])
    assert code == 2 and len(tokens) == 1
    assert json.loads(tokens[0].split(" ", 1)[1])["reason"] == "usage"
