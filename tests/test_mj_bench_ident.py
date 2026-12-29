"""MS5 control plan task 7 on the MuJoCo bench plant: the bench itself, and the identification
of ``maker-arm-cli ident`` on bench runs (moved from ``tests/test_ident.py``, bars unchanged)."""

import math

import numpy as np
import pytest

from daemon_runs import BENCH_HOLD, SIM, bench_runs, ident
from maker_arm_lab.mj import bench
from maker_arm_lab.robots.frames import ARM_ARMATURE

PROFILE_COULOMB = [bench.COULOMB_NM[j["model"]] for j in SIM["joints"][:6]]
BENCH_SEEDS = (1, 2, 3)
"""Fixed before reading any result of this configuration. The first round's single seed
(20261016) was the one the excitation knobs were tuned on; the review asked for several."""
STATIC_S = 2.0
"""s: the held pose at the end of a held-out run. The CLI's held-out rule reads a static group
at rest, which the fit runs do not need."""


def test_the_bench_trace_carries_the_measured_torque():
    plant = bench.build_plant()
    trace = bench.run(plant, "B0", [0.0, -1.2, 0.6, -0.5, 0.0, 0.0], [], 0.2, seed=1)
    assert trace.tau.shape == (40, 6) and np.isfinite(trace.tau).all()
    assert np.abs(trace.tau).max() > 0.0


def test_extra_coulomb_adds_to_every_joints_friction_loss():
    base, more = bench.build_plant(), bench.build_plant(extra_coulomb=0.15)
    lost = more.model.dof_frictionloss[more.dof] - base.model.dof_frictionloss[base.dof]
    assert np.allclose(lost, 0.15)
    assert np.allclose(base.model.dof_frictionloss[base.dof], PROFILE_COULOMB)


def _fit_and_held(root, seed, fit_count, held_count):
    """The first ``fit_count`` excitations of ``seed`` to fit, and the next ``held_count`` with
    the held pose at their end, held out. The draws are those of one design of all of them."""
    count = fit_count + held_count
    fit = bench_runs(root / "fit", seed, count)[:fit_count]
    held = bench_runs(root / "held", seed, count, static_s=STATIC_S)[fit_count:]
    return fit, held


@pytest.fixture(scope="module", params=BENCH_SEEDS, ids=lambda s: f"seed{s}")
def bench_seed(request, tmp_path_factory):
    """The realistic bench plant (COULOMB_NM, VISCOUS_NMS, ARM_ARMATURE): four fit and two
    held-out excitations of one seed, and the CLI's ident file and report."""
    root = tmp_path_factory.mktemp("bench")
    (root / "fit").mkdir()
    (root / "held").mkdir()
    fit, held = _fit_and_held(root, request.param, 4, 2)
    return ident(fit, held, BENCH_HOLD, root)


def test_the_fit_recovers_the_bench_plants_armature(bench_seed):
    res, report = bench_seed
    assert all(abs(a - ARM_ARMATURE) / ARM_ARMATURE < 0.15 for a in res["armature"]), res
    # the measurement noise is the bench's: the fit explains everything else
    sigma = res["torque_sigma"]
    assert all(s < 1.5 * bench.TAU_NOISE_SIGMA for s in sigma), sigma
    assert math.isfinite(report["reads"][str(BENCH_HOLD)]["fit"]["cond"])


def test_the_identified_model_beats_the_urdf_model_on_held_out_bench_data(bench_seed):
    _, report = bench_seed
    group = report["groups"]["trajectories"]
    assert len(group["rms_ident"]) == len(group["rms_urdf"]) == 6
    assert all(i < u for i, u in zip(group["rms_ident"], group["rms_urdf"])), group


def test_the_fit_recovers_viscous_friction_on_a_plant_whose_friction_is_the_models(
    tmp_path_factory,
):
    """The realistic plant's MuJoCo friction loss eases in below 0.1 rad/s, a curve the rs law
    cannot draw, and the fit reads part of it as viscous friction (up to +40 % on one seed).
    With no dry friction in the plant the law is exact; the 0.2 N m noise still leaves one
    seed's viscous term 15 to 50 % off, so the bar is read on the three seeds pooled. The one
    held-out run only serves the CLI's held-out rule."""
    root = tmp_path_factory.mktemp("viscous")
    fit, held = [], []
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(bench, "COULOMB_NM", {k: 0.0 for k in bench.COULOMB_NM})
        for seed in BENCH_SEEDS:
            (root / f"{seed}").mkdir()
            (root / f"{seed}" / "fit").mkdir()
            (root / f"{seed}" / "held").mkdir()
            f, h = _fit_and_held(root / f"{seed}", seed, 4, 1 if seed == BENCH_SEEDS[0] else 0)
            fit += f
            held += h
    res, _ = ident(fit, held, BENCH_HOLD, root)
    viscous = [f[1] for f in res["friction"]]
    assert all(abs(v - bench.VISCOUS_NMS) / bench.VISCOUS_NMS < 0.30 for v in viscous), viscous
    armature = res["armature"]
    assert all(abs(a - ARM_ARMATURE) / ARM_ARMATURE < 0.10 for a in armature), armature
