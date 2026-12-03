"""The low-speed term of the friction law, fitted from slow sweeps (``docs/ms5-foundations.md``
section 7.14).

The friction law of maker-arm-rs is ``(coulomb + (static - coulomb) exp(-(v / stribeck_v)^2))
tanh(v / eps) + viscous v``. The identification fits ``coulomb`` and ``viscous`` on fast
excitations and leaves ``static`` at ``coulomb``, so the law gives too little under about
0.25 rad/s. This module fits ``static`` and ``stribeck_v`` and keeps the other three.

On a slow sweep the joint passes the same angles in both directions at one speed. The motor
torque there is a function of the angle (gravity) plus the friction along the motion. So
half the gap between the two directions is the friction at that speed, with no model of the
arm. The controller reads the law at the reference velocity, and so does this fit.

The torque is ``ident.fit.free_motion_ticks``': the motor torque less the ripple feed-forward
(``trk/tau_rip``). A joint moves slower where its ripple holds it back, so over time that
feed-forward has a mean along the motion (0.06 to 0.09 N m on j4 at 0.15 rad/s). The lines
give that torque already, and the friction law must not give it again.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from maker_arm_lab.ident import fit as ident_fit
from maker_arm_lab.real import motion

STATIC_EXTRA_MAX = 0.3
"""N m: the largest ``static - coulomb`` the fit gives. The term never adds more torque than
that, so this is the bound of the layer."""
STATIC_STEP = 0.005
"""N m: the grid step of ``static``."""
STRIBECK_V = np.geomspace(0.02, 1.0, 40)
"""rad/s: the grid of ``stribeck_v``."""


def law(v, f: Sequence[float]) -> np.ndarray:
    """The friction torque of maker-arm-rs at the velocity ``v`` for ``f = (coulomb, viscous,
    eps, static, stribeck_v)``, N m."""
    coulomb, viscous, eps, static, stribeck_v = f
    v = np.asarray(v, dtype=np.float64)
    dry = coulomb + (static - coulomb) * np.exp(-((v / stribeck_v) ** 2))
    return dry * np.tanh(v / eps) + viscous * v


def seen(logs: Sequence) -> dict[int, list[tuple[float, float, int]]]:
    """joint -> ``[(cruise speed, friction, rows)]``, one entry per slow sweep of ``logs``
    that has free cruise rows in both directions. The friction is the coefficient of the
    direction of the motion in a least-squares fit of the torque (the module docstring),
    next to a cubic in the angle that both directions share."""
    out: dict[int, list[tuple[float, float, int]]] = {}
    for path in logs:
        log = motion.load_log(path)
        ticks = ident_fit.free_motion_ticks(path)
        for seg in motion.segments(log):
            if seg.kind != "traj" or not seg.label.startswith(motion.SLOW_PREFIX):
                continue
            j, speed, legs = motion.sweep_legs(log, seg)
            legs = [leg[ticks["free"][leg]] for leg in legs]
            legs = [leg for leg in legs if leg.size >= motion.SLOW_MIN_ROWS]
            way = [np.sign(log.q_r[leg[-1], j] - log.q_r[leg[0], j]) for leg in legs]
            if j < 0 or {1.0, -1.0} - set(way):
                continue
            rows = np.concatenate(legs)
            a = np.concatenate(
                [
                    motion.ripple_design(log.q[rows, j], [])[:, :4],
                    np.concatenate([np.full(leg.size, s) for leg, s in zip(legs, way)])[:, None],
                ],
                axis=1,
            )
            coef, *_ = np.linalg.lstsq(a, ticks["tau"][rows, j], rcond=None)
            out.setdefault(j, []).append((speed, float(coef[4]), int(rows.size)))
    return out


def fit_joint(points: Sequence[tuple[float, float, int]], f: Sequence[float]) -> list[float]:
    """``f`` with the ``static`` and the ``stribeck_v`` that bring the law closest to
    ``points`` (speed, friction, rows), weighted by the rows. ``static`` stays between
    ``coulomb`` and ``coulomb + STATIC_EXTRA_MAX``: the term only adds, and at most that."""
    speed, torque, rows = (np.asarray(c, dtype=np.float64) for c in zip(*points))
    # ponytail: a grid of 61 x 40 laws, exact enough for two numbers and three speeds
    static = f[0] + np.arange(0.0, STATIC_EXTRA_MAX + 1e-9, STATIC_STEP)
    grid = [[f[0], f[1], f[2], s, v] for s in static for v in STRIBECK_V]
    cost = [float(rows @ (law(speed, g) - torque) ** 2) for g in grid]
    return [float(x) for x in grid[int(np.argmin(cost))]]


def fit(logs: Sequence, friction: Sequence[Sequence[float]]) -> tuple[list, dict]:
    """``(friction, report)``: the six 5-tuples ``friction`` with the low-speed term fitted
    on the slow sweeps of ``logs``, and per fitted joint the speeds, the friction seen there
    and the law before and after. A joint with no slow sweep keeps its tuple.

    Raises ValueError when no joint has a slow sweep, and for a tuple that is not five
    values."""
    if len(friction) != motion.ARM_DOF or any(len(f) != 5 for f in friction):
        raise ValueError("friction needs six (coulomb, viscous, eps, static, stribeck_v)")
    points = seen(logs)
    if not points:
        raise ValueError(f"no slow sweep with both directions in {len(logs)} logs")
    out, report = [[float(x) for x in f] for f in friction], {}
    for j, pts in sorted(points.items()):
        speed = [p[0] for p in pts]
        before = law(speed, out[j]).tolist()
        out[j] = fit_joint(pts, out[j])
        report[f"j{j + 1}"] = {
            "speed": speed,
            "seen": [p[1] for p in pts],
            "law_before": before,
            "law_after": law(speed, out[j]).tolist(),
            "static": out[j][3],
            "stribeck_v": out[j][4],
        }
    return out, report
