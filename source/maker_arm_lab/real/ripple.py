"""The torque ripple lines of the motors, fitted from slow sweeps (``docs/ms5-foundations.md``
section 7.8).

A motor's torque has a ripple that is fixed in the joint angle: lines at a whole number of
cycles per rotor turn times the gear ratio (``real.motion.RIPPLE_CPR`` and
``RIPPLE_HARMONICS``). The tracking controller of maker-arm-rs feeds the lines forward at the
measured angle (``TrackingParams.ripple``, per joint up to four ``[cycles per joint turn, sin,
cos]``). This module fits them.

On a slow constant-speed leg the motor torque follows the ripple almost statically: the
torque is gravity plus friction plus the torque that cancels the ripple. So the part of the
measured torque that repeats with the joint angle is the feed-forward the command must
carry. That holds in a run with the feed-forward on as well: the motor supplies that torque
whether the feed-forward or the PD law asks for it. So the fit reads the measured torque as
it is, never less ``trk/tau_rip``.

Only legs at ``MAX_SPEED`` or slower enter: at 0.15 rad/s the first line sits on the arm's 3
to 4 Hz mode, and the torque no longer follows the ripple statically. Per joint the fit is a
cubic in the angle per leg (``real.motion.ripple_design``) plus the lines, shared by the legs.

numpy and ``maker_arm_lab.real.motion`` only.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from maker_arm_lab.real import motion

MAX_SPEED = 0.06
"""rad/s: the fastest leg the fit reads."""
LEAD_S = 0.008  # INITIAL: MS5 daemon amendment
"""``ripple_lead``: 1.5 loop periods, one from the angle to its command and half for the
hold of the command."""
MIN_AMP = 0.01
"""N m: a line under this amplitude is left out (the daemon reads it as no line)."""
RIPPLE_MAX = 0.5
"""N m: maker-arm-rs refuses a joint whose line amplitudes sum to more."""


def sweep_legs(logs: Sequence, max_speed: float = MAX_SPEED) -> dict[int, list[tuple]]:
    """joint -> ``[(angle, motor torque)]``, one pair of arrays per leg of the slow sweeps
    (``traj`` segments whose label starts with ``real.motion.SLOW_PREFIX``) of ``logs`` at
    ``max_speed`` or slower."""
    out: dict[int, list[tuple]] = {}
    for path in logs:
        log = motion.load_log(path)
        if log.tau is None:
            raise ValueError(f"{path} has no tau column")
        for seg in motion.segments(log):
            if seg.kind != "traj" or not seg.label.startswith(motion.SLOW_PREFIX):
                continue
            j, speed, legs = motion.sweep_legs(log, seg)
            if j < 0 or speed > max_speed:
                continue
            for leg in legs:
                if motion.long_enough(log.q[leg, j], j):
                    out.setdefault(j, []).append((log.q[leg, j], log.tau[leg, j]))
    return out


def _solve(legs: Sequence[tuple], lines: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The least-squares system of ``legs``: each leg has its own cubic, the lines are
    shared. Returns the coefficients (the 2 L line ones first) and the residual."""
    k = 2 * lines.size
    a = np.zeros((sum(x.size for x, _ in legs), k + 4 * len(legs)))
    row = 0
    for i, (x, _) in enumerate(legs):
        design = motion.ripple_design(x, lines)
        a[row : row + x.size, :k] = design[:, 4:]
        a[row : row + x.size, k + 4 * i : k + 4 * i + 4] = design[:, :4]
        row += x.size
    y = np.concatenate([tau for _, tau in legs])
    coef, *_ = np.linalg.lstsq(a, y, rcond=None)
    return coef, y - a @ coef


def fit(logs: Sequence, heldout: Sequence = (), min_amp: float = MIN_AMP) -> tuple[dict, dict]:
    """``(params, report)`` from the slow sweeps of ``logs``. ``params`` is ``{"ripple",
    "ripple_lead"}`` as maker-arm-rs reads them; a joint with no slow leg gets no line.
    ``report`` holds per fitted joint the lines, their amplitudes (N m), the leg count, the
    torque RMS about the cubics without and with the lines and, with ``heldout`` logs, the
    share of their torque about its cubic that the lines explain, per leg.

    Raises ValueError when no joint has a slow leg, and when a joint's amplitudes sum past
    ``RIPPLE_MAX``."""
    train, test = sweep_legs(logs), sweep_legs(heldout)
    if not train:
        raise ValueError(f"no slow sweep at {MAX_SPEED} rad/s or slower in {len(logs)} logs")
    none = [[0.0, 0.0, 0.0] for _ in motion.RIPPLE_HARMONICS]
    ripple, report = [list(none) for _ in range(motion.ARM_DOF)], {}
    for j, legs in sorted(train.items()):
        lines = motion.ripple_lines(j)
        coef, resid = _solve(legs, lines)
        _, bare = _solve(legs, lines[:0])
        pairs = coef[: 2 * lines.size].reshape(-1, 2)
        amp = np.hypot(pairs[:, 0], pairs[:, 1])
        kept = amp >= min_amp
        if float(amp[kept].sum()) > RIPPLE_MAX:
            raise ValueError(
                f"j{j + 1}: the line amplitudes sum to {amp[kept].sum():.3f} N m, over the "
                f"{RIPPLE_MAX} N m that maker-arm-rs accepts"
            )
        ripple[j] = [
            [float(n), round(float(s), 5), round(float(c), 5)] if keep else [0.0, 0.0, 0.0]
            for n, (s, c), keep in zip(lines, pairs, kept)
        ]
        explained = []
        for x, tau in test.get(j, []):
            _, base = _solve([(x, tau)], lines[:0])
            pred = sum(s * np.sin(n * x) + c * np.cos(n * x) for n, s, c in ripple[j])
            _, left = _solve([(x, tau - pred)], lines[:0])
            explained.append(1.0 - float(np.var(left) / np.var(base)))
        report[f"j{j + 1}"] = {
            "lines": lines.tolist(),
            "amp": amp.tolist(),
            "legs": len(legs),
            "rms_before": float(np.sqrt(np.mean(bare**2))),
            "rms_after": float(np.sqrt(np.mean(resid**2))),
            "heldout_explained": explained,
        }
    return {"ripple": ripple, "ripple_lead": LEAD_S}, report
