"""MS5 design sections 4.3 and 8: the step clock, the tick classes and their caps."""

import time

import numpy as np
import pytest

from maker_arm_lab.core.eval_loop import EvalFailure
from maker_arm_lab.real import loop_record, pacing
from real_fakes import FakeClock

PERIOD = 1.0 / 30.0


def test_an_on_time_tick_sleeps_to_the_deadline_and_keeps_the_grid():
    clock = FakeClock()
    pacer = pacing.Pacer(PERIOD, clock, clock.sleep)
    clock.advance(0.010)
    assert pacer.wait() == pytest.approx(PERIOD)
    assert clock.sleeps == [pytest.approx(PERIOD - 0.010)]
    assert pacer.wait() == pytest.approx(PERIOD)


def test_a_late_tick_does_not_sleep_and_the_next_one_is_a_full_period():
    clock = FakeClock()
    pacer = pacing.Pacer(PERIOD, clock, clock.sleep)
    clock.advance(0.080)
    assert pacer.wait() == pytest.approx(0.080) and clock.sleeps == []
    assert pacer.wait() == pytest.approx(PERIOD)


def test_a_restart_starts_a_fresh_tick_after_a_pause():
    clock = FakeClock()
    pacer = pacing.Pacer(PERIOD, clock, clock.sleep)
    clock.advance(1.5)
    pacer.restart()
    clock.advance(0.010)
    assert pacer.wait() == pytest.approx(PERIOD)


def test_the_tick_log_tags_one_tick_and_starts_the_next_clean():
    log = pacing.TickLog()
    log.note_perception()
    log.note_policy(12.5)
    first = log.close(0.04)
    second = log.close(0.03)
    assert (first.perception, first.policy_ms) == (True, 12.5)
    assert (second.perception, second.policy_ms) == (False, None)
    assert log.ticks == [first, second]


def test_the_caps_split_by_perception():
    assert pacing.over_cap(pacing.Tick(0.099, False, None)) is None
    assert "100 ms" in pacing.over_cap(pacing.Tick(0.101, False, None))
    assert pacing.over_cap(pacing.Tick(1.9, True, None)) is None
    assert "perception" in pacing.over_cap(pacing.Tick(2.1, True, None))


def test_a_forward_tick_gets_the_policys_allowance():
    forward, pop = 150.0, 0.01
    assert "tick of 200 ms over 100 ms" == pacing.over_cap(pacing.Tick(0.2, False, forward))
    assert pacing.over_cap(pacing.Tick(0.49, False, forward), 0.4) is None
    over = pacing.over_cap(pacing.Tick(0.51, False, forward), 0.4)
    assert over == "forward tick of 510 ms over 500 ms"
    assert pacing.over_cap(pacing.Tick(2.3, True, forward), 0.4) is None
    assert "2400 ms" in pacing.over_cap(pacing.Tick(2.5, True, forward), 0.4)
    for policy_ms in (pop, None):  # no forward ran: the caps stay
        assert "over 100 ms" in pacing.over_cap(pacing.Tick(0.2, False, policy_ms), 0.4)
        assert "over 2000 ms" in pacing.over_cap(pacing.Tick(2.1, True, policy_ms), 0.4)


def test_the_summary_reads_plain_perception_and_forward_ticks_apart():
    ticks = [pacing.Tick(0.0333, False, 0.01)] * 98 + [
        pacing.Tick(0.045, False, 20.0),
        pacing.Tick(0.4, True, 0.01),
    ]
    out = pacing.tick_summary(ticks)
    assert out["plain_ms"]["n"] == 99 and out["perception_ms"]["n"] == 1
    assert out["forward_ms"]["n"] == 1 and out["forward_ms"]["max"] == 45.0
    assert out["plain_over_100ms"] == 0 and out["plain_ms"]["p50"] == pytest.approx(33.3)


class _Policy:
    context_dim = 16

    def __init__(self, fail=False):
        self.fail, self.last_policy_ms = fail, None

    def step(self, *args, **kwargs):
        if self.fail:
            raise TimeoutError("no reply")
        self.last_policy_ms = 7.5
        return "action"


def test_the_timed_policy_tags_the_tick_and_passes_the_rest_through():
    log = pacing.TickLog()
    policy = pacing.TimedPolicy(_Policy(), log, trip=None)
    assert policy.context_dim == 16 and policy.step("obs") == "action"
    assert log.close(0.03).policy_ms == 7.5


def test_the_timed_policy_notes_each_call_that_came_back_in_the_loop_record():
    record = loop_record.LoopRecord(1 / 15)
    inner = _Policy()
    policy = pacing.TimedPolicy(inner, pacing.TickLog(), trip=None, record=record)
    record.seen(11, 12)
    before = time.monotonic_ns()
    policy.step("obs")  # a server that does not say how old the observation is
    inner.last_obs_calls = [7]
    policy.step("obs")
    first, second = record.rows
    assert before <= first["start_ns"] <= first["end_ns"] <= second["start_ns"]
    assert (first["obs_calls"], second["obs_calls"]) == (None, 7)
    assert (second["overhead_ns"], second["wrist_ns"], second["policy_ms"]) == (11, 12, 7.5)
    inner.fail = True
    with pytest.raises(TimeoutError):
        pacing.TimedPolicy(inner, pacing.TickLog(), lambda *a: None, record).step("obs")
    assert len(record.rows) == 2  # a call that raised is no row


def test_a_failed_policy_step_trips():
    def trip(reason, detail):
        raise EvalFailure(f"watchdog_{reason}", detail)

    with pytest.raises(EvalFailure) as err:
        pacing.TimedPolicy(_Policy(fail=True), pacing.TickLog(), trip).step("obs")
    assert err.value.reason == "watchdog_policy" and "TimeoutError" in err.value.detail


def _rows(asked, dt=0.08):
    x, v, out = np.asarray(asked[0], float), np.zeros(6), []
    for target in asked:
        x, v = pacing.eased(x, v, target, dt)
        out.append(x)
    return np.array(out)


def test_a_gentle_move_goes_out_as_it_is():
    t = np.arange(0, 3, 0.08)[:, None]
    asked = 0.2 * (1 - np.cos(2.0 * t)) * np.array([1, -1, 0.5, 0.2, 0, 2])  # 0.4 rad/s on J1
    assert np.abs(_rows(asked) - asked).max() < 1e-9


def test_a_jump_and_a_swing_go_out_within_the_limit_and_stop_at_the_target():
    asked = np.zeros((60, 6))
    asked[5:20], asked[20:30], asked[30:] = 0.4, -0.3, 0.1
    asked[:, 1] *= 2
    rows = _rows(asked)
    accel = np.diff(rows, 2, axis=0) / 0.08**2
    assert (np.abs(accel).max(0) <= np.array(pacing.ROW_ACCEL_MAX) + 1e-6).all()
    assert np.abs(rows[-1] - asked[-1]).max() < 1e-6
    assert rows[:20].max() <= 0.8 + 1e-6  # never past what was asked
    assert np.ptp(rows[5:12, 0] / rows[5:12, 1]) < 1e-6  # the joints share one time law
