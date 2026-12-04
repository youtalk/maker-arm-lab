"""Daemon runs for the tests: the telemetry and marks files that ``maker-arm-cli`` reads, and the
CLI's ``samples`` and ``ident`` on them.

The lab keeps no copy of the free-motion rule or of the hold model. Every test that needs them
goes through the ``maker-arm-cli`` of the pinned maker-arm-rs revision, which ``MAKER_ARM_CLI``
names, else ``PATH``. A test without it fails: it never skips.

The excitation generators are test data only, moved from the lab's former ``ident/excitation.py``.
``maker-arm-cli excite`` checks every plan against the arm's ceilings (2 rad/s, 4 rad/s^2), and
the bench excitations pass them on purpose.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
from collections.abc import Sequence
from pathlib import Path

import maker_arm_rs
import numpy as np
import pytest

from helpers import ROOT
from maker_arm_lab.core import dynamics_model
from maker_arm_lab.core import profile as _profile
from maker_arm_lab.mj import bench

OFFSET_S = 1000.0
"""Unix time less the daemon clock, s, in every written run."""
URDF = ROOT / "assets" / "vendor" / "maker_arm_description" / "robot.urdf"


def _pin() -> str:
    text = (ROOT / "pyproject.toml").read_text()
    return re.search(r'maker-arm-rs = \{[^}]*rev = "([0-9a-f]{40})"', text).group(1)


def cli() -> str:
    """The path of ``maker-arm-cli``: ``MAKER_ARM_CLI`` if set, else the one on ``PATH``."""
    path = os.environ.get("MAKER_ARM_CLI") or shutil.which("maker-arm-cli")
    if not (path and os.path.isfile(path) and os.access(path, os.X_OK)):
        pytest.fail(
            "the tests need maker-arm-cli of the pinned maker-arm-rs: cargo install --locked "
            f"--git https://github.com/youtalk/maker-arm-rs --rev {_pin()} --root "
            "~/opt/maker-arm-cli-pin maker-arm-cli, then MAKER_ARM_CLI="
            "~/opt/maker-arm-cli-pin/bin/maker-arm-cli"
        )
    return path


def _run_cli(args: Sequence) -> None:
    out = subprocess.run(
        [cli(), *map(str, args)], capture_output=True, text=True, timeout=600, check=False
    )
    if out.returncode != 0:
        pytest.fail(f"maker-arm-cli {args[0]} failed: {out.stderr.strip()}")


def _list(row, last=None) -> list:
    """A JSON list of ``row`` (and ``last``): a non-finite value is null, as the daemon writes."""
    values = [*np.asarray(row, dtype=np.float64).tolist(), *([] if last is None else [last])]
    return [float(v) if math.isfinite(v) else None for v in values]


def write_run(
    directory: Path,
    name: str,
    t,
    q,
    dq,
    tau,
    *,
    gate=None,
    clamped=None,
    temp=None,
    segments: Sequence[tuple[str, str, float, float]] = (),
    grip: float = 0.0,
    q_r=None,
    tau_rip=None,
    kp=None,
    kd=None,
) -> Path:
    """Writes ``NAME.jsonl`` and ``NAME.marks.json`` in ``directory`` and returns the first.
    ``q``, ``dq``, ``tau`` and ``temp`` are (N, 6), ``kp`` and ``kd`` the commanded gains (six,
    zero by default). Every tick has its tracking row with ``gate`` (ones by default), ``q_r``
    (``q``) and ``tau_rip`` (zeros). ``segments`` are ``(kind, label, start_t, end_t)`` on the
    daemon clock."""
    t = np.asarray(t, dtype=np.float64)
    n = t.shape[0]
    gate = np.ones(n) if gate is None else np.asarray(gate, dtype=np.float64)
    clamped = np.zeros(n, dtype=bool) if clamped is None else np.asarray(clamped, dtype=bool)
    temp = np.full((n, 6), 30.0) if temp is None else np.asarray(temp, dtype=np.float64)
    q_r = q if q_r is None else q_r
    tau_rip = np.zeros((n, 6)) if tau_rip is None else tau_rip
    kp = np.zeros(6) if kp is None else kp
    kd = np.zeros(6) if kd is None else kd
    zero6, zero7 = [0.0] * 6, [0.0] * 7

    def ns(s):
        return round((float(s) + OFFSET_S) * 1e9)

    lines = [{"k": "header", "version": 1}, {"k": "m", "mode": "following", "unix_ns": ns(t[0])}]
    for k in range(n):
        lines.append(
            {
                "k": "l",
                "t": float(t[k]),
                "tick": k,
                "clamped": bool(clamped[k]),
                "q": _list(q[k], grip),
                "dq": _list(dq[k], 0.0),
                "tau": _list(tau[k], 0.0),
                "temp": _list(temp[k], 30.0),
                "fault_bits": [0] * 7,
                "feedback_age": zero7,
                "cmd_pos": _list(q[k], grip),
                "cmd_vel": zero7,
                "cmd_kp": _list(kp, 0.0),
                "cmd_kd": _list(kd, 0.0),
                "cmd_tau": zero7,
            }
        )
        lines.append(
            {
                "k": "t",
                "tick_t": float(t[k]),
                "gate": float(gate[k]),
                "r": zero6,
                "offset": zero6,
                "q_r": _list(q_r[k]),
                "tau_ff": zero6,
                "tau_dob": zero6,
                "tau_res": zero6,
                "tau_rip": _list(tau_rip[k]),
                "residual_skips": 0,
            }
        )
        if k % 2 == 1 or k == n - 1:
            lines.append({"k": "d", "unix_ns": ns(t[k]), "t": float(t[k])})
    path = Path(directory) / f"{name}.jsonl"
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))
    marks = {
        "schema": "maker-arm-lab/daemon-marks/1",
        "segments": [
            {"kind": kind, "label": label, "start_unix_ns": ns(a), "end_unix_ns": ns(b)}
            for kind, label, a, b in segments
        ],
    }
    path.with_suffix(".marks.json").write_text(json.dumps(marks))
    return path


def _hold_steps(hold_steps: int | None) -> str:
    return "none" if hold_steps is None else str(hold_steps)


def samples(runs: Sequence[Path], hold_steps: int | None, out: Path) -> Path:
    """``maker-arm-cli samples`` of ``runs`` into ``out``."""
    _run_cli(["samples", "--logs", *runs, "--hold-steps", _hold_steps(hold_steps), "--out", out])
    return Path(out)


def ident(
    runs: Sequence[Path], heldout: Sequence[Path], hold_steps: int | None, out_dir: Path
) -> tuple[dict, dict]:
    """``maker-arm-cli ident`` of ``runs`` against ``heldout``: the ident file and the report."""
    out, report = Path(out_dir) / "ident.json", Path(out_dir) / "ident_report.json"
    _run_cli(
        ["ident", "--urdf", URDF, "--logs", *runs, "--heldout", *heldout, "--hold-steps"]
        + [_hold_steps(hold_steps), "--out", out, "--report", report]
    )
    return json.loads(out.read_text()), json.loads(report.read_text())


# --- the excitation generators (moved from ident/excitation.py) ---------------------------

DT = 0.005
"""200 Hz, the session's row period (``real.session.DT``)."""
ARM_DOF = 6
EXCITE_CENTER = (0.0, -1.6, 2.2, 0.4, 0.0, 0.0)  # INITIAL: session 3
"""The pose the excitations swing about, in URDF joint coordinates: the upper arm near
vertical, the forearm folded forward. Swung by ``EXCITE_AMPLITUDE_RAD`` on every joint, every
moving link origin stays at least 0.15 m above the desk on the bench plant (the bench's reach
pose, by contrast, already holds the fingertip at desk height)."""
EXCITE_AMPLITUDE_RAD = 0.5  # INITIAL: session 3
"""The farthest any joint swings from the center."""
REST_TOL = 1e-9
FILL = 1.0 - 1e-6
"""A joint fills its window or its velocity cap to this fraction, so rounding never crosses one."""


def rest_coefficients(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The nearest (least squares, per joint) coefficients that start and end at rest:
    ``a`` loses its mean over the harmonics, ``b`` its component along ``l``."""
    a = np.array(a, dtype=np.float64)
    b = np.array(b, dtype=np.float64)
    harm = np.arange(1, a.shape[1] + 1, dtype=np.float64)
    a -= a.mean(axis=1, keepdims=True)
    b -= np.outer(b @ harm / (harm @ harm), harm)
    return a, b


def fourier_trajectory(
    q0: Sequence[float],
    a: np.ndarray,
    b: np.ndarray,
    wf_hz: float,
    duration_s: float,
    dt: float = DT,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """``t`` (n,) from 0 to ``duration_s`` inclusive, and ``q``, ``dq``, ``ddq`` (n, 6). ``a``
    and ``b`` are (6, N). Raises ValueError unless the coefficients rest at both ends and
    ``duration_s`` is a whole number of periods."""
    q0 = np.asarray(q0, dtype=np.float64)
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if q0.shape != (ARM_DOF,) or a.ndim != 2 or a.shape[0] != ARM_DOF or a.shape != b.shape:
        raise ValueError(f"need q0 (6,) and a, b (6, N), got {q0.shape}, {a.shape}, {b.shape}")
    if not (wf_hz > 0.0 and duration_s > 0.0 and dt > 0.0):
        raise ValueError("wf_hz, duration_s and dt must be positive")
    harm = np.arange(1, a.shape[1] + 1, dtype=np.float64)
    scale = max(float(np.abs(a).max()), float(np.abs(b).max()), 1.0)
    if np.abs(a.sum(axis=1)).max() > REST_TOL * scale or np.abs(b @ harm).max() > (
        REST_TOL * scale * harm.sum()
    ):
        raise ValueError(
            "the coefficients do not start at rest: need sum_l a_jl = 0 and sum_l l b_jl = 0 "
            "(rest_coefficients)"
        )
    periods = duration_s * wf_hz
    if abs(periods - round(periods)) > 1e-9 or round(periods) < 1:
        raise ValueError(
            f"duration_s {duration_s} is not a whole number of periods of {wf_hz} Hz: the "
            "trajectory would not end at rest"
        )
    n = round(duration_s / dt) + 1
    t = np.arange(n, dtype=np.float64) * dt
    w = 2.0 * math.pi * wf_hz
    wl = w * harm  # (N,)
    s, c = np.sin(np.outer(t, wl)), np.cos(np.outer(t, wl))  # (n, N)
    q = q0 + s @ (a / wl).T - (c - 1.0) @ (b / wl).T
    dq = c @ a.T + s @ b.T
    ddq = -s @ (a * wl).T + c @ (b * wl).T
    return t, q, dq, ddq


def _windows(profile: dict, q_center, margin_rad: float, amplitude_rad) -> np.ndarray:
    """(6,) half widths: how far each joint may swing either side of the center."""
    out = []
    for j, joint in enumerate(profile["joints"][:ARM_DOF]):
        lo, hi = float(joint["q_lo"]) + margin_rad, float(joint["q_hi"]) - margin_rad
        c = float(q_center[j])
        half = min(c - lo, hi - c)
        if amplitude_rad is not None:
            half = min(half, float(amplitude_rad))
        if not half > 0.0:
            raise ValueError(
                f"{joint['name']}: the center {c:.4f} rad is not inside [{lo:.4f}, {hi:.4f}] "
                f"(the soft limits less {margin_rad} rad)"
            )
        out.append(half)
    return np.asarray(out)


def design_excitation(
    rng: np.random.Generator,
    profile: dict,
    q_center: Sequence[float],
    count: int = 10,
    wf_hz: float = 0.1,
    harmonics: int = 5,
    margin_rad: float = 0.1,
    v_scale: float = 0.5,
    *,
    duration_s: float = 20.0,
    amplitude_rad: float | None = EXCITE_AMPLITUDE_RAD,
    v_max: float | None = None,
    a_max: float | None = None,
) -> list[dict]:
    """``count`` excitations about ``q_center``, each a dict of ``t``, ``q``, ``dq``, ``ddq``,
    ``grip`` (the gripper held at the model's lumped opening), ``a``, ``b`` and ``q0``. Every
    joint is scaled to fill the smallest of its window (``_windows``), ``v_scale`` of the
    profile's ``max_velocity``, ``v_max`` (rad/s) and ``a_max`` (rad/s^2), where given; the
    swing is centred on ``q_center``. ``amplitude_rad`` None swings to the soft limits less
    ``margin_rad``."""
    if count < 1 or harmonics < 2:
        raise ValueError("need count >= 1 and harmonics >= 2 (one harmonic cannot rest)")
    if not 0.0 < v_scale <= 1.0:
        raise ValueError(f"v_scale must be in (0, 1], got {v_scale}")
    q_center = np.asarray(q_center, dtype=np.float64)
    half = _windows(profile, q_center, margin_rad, amplitude_rad)
    v_cap = v_scale * float(profile["max_velocity"])
    if v_max is not None:
        v_cap = min(v_cap, float(v_max))
    grip = _profile.gripper_angle(profile, dynamics_model.JAW_FRACTION)
    zero = np.zeros(ARM_DOF)
    out = []
    for _ in range(count):
        a, b = rest_coefficients(
            rng.normal(0.0, 1.0, (ARM_DOF, harmonics)), rng.normal(0.0, 1.0, (ARM_DOF, harmonics))
        )
        _, f, df, ddf = fourier_trajectory(zero, a, b, wf_hz, duration_s)
        hi, lo = f.max(axis=0), f.min(axis=0)
        k = np.minimum(half / (0.5 * (hi - lo)), v_cap / np.abs(df).max(axis=0))
        if a_max is not None:
            k = np.minimum(k, float(a_max) / np.abs(ddf).max(axis=0))
        k = FILL * k
        a, b = a * k[:, None], b * k[:, None]
        q0 = q_center - k * 0.5 * (hi + lo)
        t, q, dq, ddq = fourier_trajectory(q0, a, b, wf_hz, duration_s)
        out.append(
            {
                "t": t,
                "q": q,
                "dq": dq,
                "ddq": ddq,
                "grip": np.full(t.shape, grip),
                "a": a,
                "b": b,
                "q0": q0,
                "wf_hz": float(wf_hz),
            }
        )
    return out


# --- the bench plant as daemon runs (moved from tests/test_ident.py) ----------------------

SIM = _profile.sim_profile()
BENCH_GAINS = {k: [float(j[k]) for j in SIM["joints"][:6]] for k in ("kp", "kd")}
"""Rung A commands the profile's gains (the clamp's caps) on every tick."""
BENCH_HOLD = bench.STEPS_PER_TICK
"""The bench's hold model: five 1 ms physics steps per held command."""


def bench_log(directory: Path, name: str, trace, grip: float, segments=()) -> Path:
    """The bench trace as a daemon run. ``Trace.tau[k]`` is the reply of tick k's first physics
    step: the torque applied from the state at the end of tick k - 1 (``Trace.q[k - 1]``), so
    the run pairs that state with that torque, as the real arm's reply pairs them."""
    return write_run(
        directory,
        name,
        trace.t[:-1],
        trace.q[:-1],
        trace.dq[:-1],
        trace.tau[1:],
        gate=trace.gate[1:],
        grip=grip,
        segments=segments,
        **BENCH_GAINS,
    )


def bench_runs(root: Path, seed: int, count: int, *, static_s: float = 0.0) -> list[Path]:
    """``count`` 20 s excitations on the bench plant, rung A, URDF model, as daemon runs, each
    in a ``traj`` segment ``exc_KK``. A ``static_s`` over 0 holds the end pose for that long
    after the excitation, in a ``traj`` segment ``static_KK``. Deviations from the excitation
    defaults, recorded: they swing to the soft limits (the bench has no desk) at a 0.3 Hz
    fundamental and up to the full velocity cap. At the defaults (0.1 Hz, half the cap) the
    joints stay slow and the 0.2 N m torque noise swamps the 0.02 N m s/rad viscous term."""
    trajs = design_excitation(
        np.random.default_rng(seed),
        SIM,
        EXCITE_CENTER,
        count=count,
        wf_hz=0.3,
        v_scale=1.0,
        amplitude_rad=None,
    )
    plant = bench.build_plant()
    exact = dynamics_model.dynamics(dynamics_model.urdf_bodies())
    runs = []
    for k, traj in enumerate(trajs):
        tracking = maker_arm_rs.Tracking(exact, params={"contact": True}, profile=SIM)
        q = traj["q"]
        end = traj["t"][-1]
        rest = round(static_s / DT)
        if rest:
            q = np.concatenate([q, np.repeat(q[-1:], rest, axis=0)])
        grip = np.full(q.shape[0], traj["grip"][0])
        rows = np.concatenate([q, grip[:, None]], axis=1).tolist()
        duration = end + rest * DT
        trace = bench.run(
            plant, "A", list(q[0]), [(0.0, 0.0, DT, rows)], duration, tracking=tracking, seed=k
        )
        segments = [("traj", f"exc_{k:02d}", -DT / 2, end + DT / 2)]
        if rest:
            segments.append(("traj", f"static_{k:02d}", end + DT / 2, duration + DT / 2))
        name = f"s{seed}_exc_{k:02d}"
        runs.append(bench_log(root, name, trace, float(grip[0]), segments))
    return runs
