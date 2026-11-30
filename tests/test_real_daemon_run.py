"""A plan played through the serve daemon: ``real.daemon_run`` on a fake trajectory client
and ``scripts/real_daemon_run.py``, with its one token line on every exit path."""

import io
import json
import os
import subprocess
import sys
import time

import numpy as np
import pytest

from helpers import ROOT, load_script
from maker_arm_lab.core import profile as core_profile
from maker_arm_lab.real import daemon_log, daemon_run, session

SCRIPT = ROOT / "scripts" / "real_daemon_run.py"
script = load_script(SCRIPT)
PROFILE = core_profile.load_profile()
MID = [0.5 * (j["q_lo"] + j["q_hi"]) for j in PROFILE["joints"]]
OK_STATUS = {"mode": "following", "temp_c": [30.0, 41.5, None], "fault": None}


class FakeClient:
    """An arm that reaches the last row of every goal at once."""

    def __init__(self, q=MID[:6], code=0, age=0.0):
        self.q, self.code, self.age = list(q), code, age
        self.goals, self.cancelled, self.closed = [], 0, False

    def measured(self):
        return self.q, self.age

    def send(self, t, q):
        self.goals.append((np.asarray(t), np.asarray(q)))
        self.q = list(q[-1])

    def result(self):
        return self.code if self.goals else None

    def cancel(self):
        self.cancelled += 1

    def spin(self, seconds):
        time.sleep(min(seconds, 0.001))

    def close(self):
        self.closed = True


def _traj(tmp_path, name, start, amp=0.1, seconds=0.5):
    """A file that swings joint 0 by ``amp`` from ``start`` and comes back, at rest at both ends."""
    n = round(seconds * session.CONTROL_HZ) + 1
    t = np.arange(n) * session.DT
    q = np.tile(np.asarray(start, dtype=np.float64), (n, 1))
    q[:, 0] += amp * 0.5 * (1.0 - np.cos(2.0 * np.pi * t / seconds))
    np.savez(tmp_path / name, t=t, q=q, grip=np.full(n, MID[6]))
    return name


def _plan(tmp_path, segments):
    path = tmp_path / "plan.json"
    path.write_text(json.dumps({"segments": segments}))
    return path


def _play(tmp_path, segments, client, status=lambda: OK_STATUS, stdin="", **kwargs):
    plan = _plan(tmp_path, segments)
    marks = daemon_run.Marks(tmp_path / "run.marks.json", plan, "can0", PROFILE)
    lines = session.Lines(io.StringIO(stdin))
    out = io.StringIO()
    loaded = session.load_plan(plan, PROFILE)
    return daemon_run.run_plan(client, loaded, marks, status, lines, out=out, **kwargs), marks


def test_a_plan_becomes_goals_and_marks(tmp_path):
    away = [MID[0] + 0.2, *MID[1:6]]
    segments = [
        {"hold": 0.05},
        {"traj": _traj(tmp_path, "exc_00.npz", away)},
        {"traj": _traj(tmp_path, "exc_01.npz", away)},
        {"prompt": "push the tip down", "record": "push"},
    ]
    client = FakeClient()
    summary, marks = _play(tmp_path, segments, client, stdin="5 N\n")
    saved = json.loads(marks.path.read_text())
    rows = [(s["kind"], s["label"]) for s in saved["segments"]]
    # The second file starts where the first ended: no walk.
    assert rows == [
        ("hold", ""), ("approach", "exc_00.npz"), ("traj", "exc_00.npz"), ("traj", "exc_01.npz"),
        ("prompt", "push"),
    ]  # fmt: skip
    assert summary == {"segments": 5} and saved["records"] == {"push": "5 N"}
    assert saved["schema"] == daemon_run.MARKS_SCHEMA and saved["profile"] == PROFILE
    assert saved["cut"] is None and client.cancelled == 0
    times = [t for s in saved["segments"] for t in (s["start_unix_ns"], s["end_unix_ns"])]
    assert times == sorted(times)
    walk, first, _ = client.goals
    assert walk[1][0] == pytest.approx(MID[:6]) and walk[1][-1] == pytest.approx(away)
    assert np.abs(np.gradient(walk[1], walk[0], axis=0)).max() == pytest.approx(0.3, rel=0.02)
    assert np.diff(first[0]) == pytest.approx(0.01) and first[0][-1] == pytest.approx(0.5)


class SaggingClient(FakeClient):
    """An arm that holds every pose with a static error: it stops ``SAG`` short on joint 1."""

    SAG = 0.02

    def send(self, t, q):
        super().send(t, q)
        self.q[1] -= self.SAG


def test_a_walk_starts_from_the_last_command_not_from_the_sagged_pose(tmp_path):
    assert SaggingClient.SAG > daemon_run.AT_START_RAD
    away, far = [MID[0] + 0.2, *MID[1:6]], [MID[0] - 0.2, *MID[1:6]]
    segments = [
        {"traj": _traj(tmp_path, "exc_00.npz", away)},
        {"traj": _traj(tmp_path, "exc_01.npz", away)},
        {"traj": _traj(tmp_path, "exc_02.npz", far)},
    ]
    client = SaggingClient()
    _, marks = _play(tmp_path, segments, client)
    rows = [(s["kind"], s["label"]) for s in json.loads(marks.path.read_text())["segments"]]
    # The controller holds its last command. The second file starts at that command, so the
    # sag is no reason to walk. The walk to the third file starts at that command too.
    assert rows == [
        ("approach", "exc_00.npz"), ("traj", "exc_00.npz"), ("traj", "exc_01.npz"),
        ("approach", "exc_02.npz"), ("traj", "exc_02.npz"),
    ]  # fmt: skip
    first_walk, _, _, walk, _ = client.goals
    assert first_walk[1][0] == pytest.approx(MID[:6])  # no command yet: the measured pose
    assert walk[1][0] == pytest.approx(away) and walk[1][-1] == pytest.approx(far)


def test_the_goal_rows_keep_the_last_row_and_the_ros_limits_hold():
    q = np.arange(8.0)[:, None] * np.ones((1, 6))
    t, rows = daemon_run.goal_rows(q)
    assert t == pytest.approx([0.0, 0.01, 0.02, 0.03, 0.035]) and rows[-1, 0] == 7.0
    n = 201
    t = np.arange(n) * session.DT
    fast = {"t": t, "q": np.outer(2.5 * t, np.ones(6))}
    with pytest.raises(ValueError, match="x.npz: peak 2.50 rad/s"):
        daemon_run.check_ros_limits(fast, "x.npz")
    daemon_run.check_ros_limits({"t": t, "q": np.outer(1.9 * t, np.ones(6))})


@pytest.mark.parametrize(
    ("status", "client", "reason"),
    [
        ({"mode": "following", "temp_c": [30.0, 60.0]}, FakeClient(), "temperature"),
        ({"mode": "fault", "temp_c": [30.0], "fault": "j3"}, FakeClient(), "daemon"),
        (OK_STATUS, FakeClient(age=2.0), "ros"),
        (OK_STATUS, FakeClient(code=-4), "ros"),
    ],
)
def test_a_failure_cancels_the_goal_and_cuts_the_marks(tmp_path, status, client, reason):
    away = [MID[0] + 0.2, *MID[1:6]]
    segments = [{"traj": _traj(tmp_path, "exc_00.npz", away)}, {"hold": 0.05}]
    plan = _plan(tmp_path, segments)
    marks = daemon_run.Marks(tmp_path / "run.marks.json", plan, "can0", PROFILE)
    with pytest.raises(daemon_run.RunFailure) as err:
        daemon_run.run_plan(
            client, session.load_plan(plan, PROFILE), marks, lambda: status,
            session.Lines(io.StringIO("")), out=io.StringIO(),
        )  # fmt: skip
    saved = json.loads(marks.path.read_text())
    assert err.value.reason == reason and saved["cut"]["reason"] == reason
    # The fake arm ends the walk at once, so the walk is whole; the file's rows never are.
    assert client.cancelled == 1
    assert "traj" not in [s["kind"] for s in saved["segments"]]


def test_the_run_parks_at_its_end_and_after_a_temperature_cut(tmp_path):
    park = [MID[0] - 0.3, *MID[1:6]]
    client = FakeClient()
    _, marks = _play(tmp_path, [{"hold": 0.05}], client, park=park)
    last = json.loads(marks.path.read_text())["segments"][-1]
    assert (last["kind"], last["label"]) == ("approach", "park") and client.q == park
    marks.path.rename(tmp_path / "first.marks.json")
    hot, client = {"mode": "following", "temp_c": [61.0]}, FakeClient()
    with pytest.raises(daemon_run.RunFailure, match="temperature"):
        _play(tmp_path, [{"hold": 5.0}], client, status=lambda: hot, park=park)
    saved = json.loads((tmp_path / "run.marks.json").read_text())
    assert saved["cut"]["reason"] == "temperature" and client.q == park
    assert [s["label"] for s in saved["segments"]] == ["park"]
    # Any other cut holds the arm where it is.
    (tmp_path / "run.marks.json").rename(tmp_path / "second.marks.json")
    client = FakeClient()
    with pytest.raises(daemon_run.RunFailure, match="interrupted"):
        _play(tmp_path, [{"hold": 5.0}], client, park=park, interrupted=lambda: "SIGINT")
    assert client.q == MID[:6] and not client.goals


def test_a_signal_flag_and_the_end_of_input_stop_the_run(tmp_path):
    with pytest.raises(daemon_run.RunFailure, match="interrupted: SIGTERM"):
        _play(tmp_path, [{"hold": 5.0}], FakeClient(), interrupted=lambda: "SIGTERM")
    (tmp_path / "run.marks.json").rename(tmp_path / "first.marks.json")
    with pytest.raises(daemon_run.RunFailure, match="end_of_input"):
        _play(tmp_path, [{"prompt": "push", "record": "push"}], FakeClient())


def test_the_marks_of_a_run_convert_with_the_daemon_profile_only(tmp_path):
    """``real.daemon_log`` refuses marks whose profile is not the telemetry header's."""
    _, marks = _play(tmp_path, [{"hold": 0.05}], FakeClient())
    start = json.loads(marks.path.read_text())["segments"][0]["start_unix_ns"] * 1e-9
    rows = [{"k": "header", "profile": {**PROFILE, "max_velocity": 1.0}}]
    for k in range(40):
        t = 0.005 * (k + 1)
        rows.append({"k": "l", "t": t, "tick": k, "clamped": False, "q": [0.0] * 7})
        rows.append({"k": "d", "unix_ns": int((start - 0.05 + t) * 1e9), "t": t})
    telemetry = tmp_path / "run.jsonl"
    telemetry.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    with pytest.raises(ValueError, match="another profile"):
        daemon_log.convert(telemetry, marks.path, tmp_path / "a.h5")
    rows[0]["profile"] = PROFILE
    telemetry.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    assert daemon_log.convert(telemetry, marks.path, tmp_path / "b.h5")["segments"] == 1


def _main(tmp_path, capsys, segments, status=OK_STATUS, client=None, extra=()):
    profile = tmp_path / "profile.json"
    profile.write_text(json.dumps(PROFILE))
    client = client or FakeClient()
    argv = ["--plan", str(_plan(tmp_path, segments)), "--profile", str(profile),
            "--marks", str(tmp_path / "run.marks.json"), "--yes", *extra]  # fmt: skip
    code = script.main(argv, client_factory=lambda: client, status=lambda: status)
    tokens = [x for x in capsys.readouterr().out.splitlines() if x.startswith("DRUN_")]
    assert len(tokens) == 1
    name, body = tokens[0].split(" ", 1)
    return code, name, json.loads(body), client


def test_the_script_checks_everything_before_the_first_goal(tmp_path, capsys):
    code, name, body, client = _main(tmp_path, capsys, [{"hold": 0.05}])
    assert (code, name, body["segments"]) == (0, "DRUN_OK", 1) and client.closed
    code, name, body, client = _main(tmp_path, capsys, [{"hold": 0.05}])
    assert (code, name, body["reason"]) == (1, "DRUN_FAIL", "marks") and not client.goals
    (tmp_path / "run.marks.json").unlink()
    hot = {"mode": "holding", "temp_c": [45.0]}
    code, name, body, _ = _main(tmp_path, capsys, [{"hold": 0.05}], status=hot)
    assert body["reason"] == "temperature" and not (tmp_path / "run.marks.json").exists()
    code, name, body, _ = _main(tmp_path, capsys, [{"hold": 0.05}], status=hot,
                                extra=["--start_temp", "50"])  # fmt: skip
    assert name == "DRUN_OK"
    (tmp_path / "run.marks.json").unlink()
    released = {"mode": "released", "temp_c": [30.0]}
    assert _main(tmp_path, capsys, [{"hold": 0.05}], status=released)[2]["reason"] == "daemon"
    # 2.4 rad/s passes the profile's 5 rad/s and not the ROS limit.
    fast = _traj(tmp_path, "fast.npz", MID[:6], amp=0.38)
    code, name, body, client = _main(tmp_path, capsys, [{"traj": fast}])
    assert body["reason"] == "plan" and "fast.npz" in body["detail"] and not client.goals
    outside = [str(PROFILE["joints"][0]["q_hi"]), *map(str, MID[1:6])]
    body = _main(tmp_path, capsys, [{"hold": 0.05}], extra=["--park", *outside])[2]
    assert body["reason"] == "plan" and "--park" in body["detail"]


def test_a_usage_error_prints_the_token():
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "AMENT_PREFIX_PATH")}
    out = subprocess.run(
        [sys.executable, str(SCRIPT), "--plan", "x.json"],
        capture_output=True, text=True, env=env, timeout=120, check=False,
    )  # fmt: skip
    tokens = [x for x in out.stdout.splitlines() if x.startswith("DRUN_")]
    assert out.returncode == 2 and len(tokens) == 1
    assert json.loads(tokens[0].split(" ", 1)[1])["reason"] == "usage"
